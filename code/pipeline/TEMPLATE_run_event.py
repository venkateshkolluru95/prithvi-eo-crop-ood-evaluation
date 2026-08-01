# Config-driven END-TO-END crop pipeline runner (v4: dates+bbox from CONFIG,
# auto-dispatch validation US->CDL / Canada->AAFC / else MapBiomas).
# Derived from scripts/CROP_600M_pipeline_v2_val_new.ipynb. Earthdata -> ~/.netrc.

# ============================================================================
#  EDIT ONLY THIS CONFIG, THEN RUN:  conda activate r2o_crop && python run_event.py
#  Inference runs in r2o_crop; validation AUTO-DISPATCHES by country
#  (US->CDL, Canada->AAFC, else MapBiomas) in env r2o. Dates + bbox come from
#  CONFIG (single source of truth) -- nothing is hardcoded below.
# ============================================================================
CONFIG = {
    "event_name":  "crop_pipeline_output_CHANGE_ME",          # output folder name
    "output_base": "/path/to/r2o/crop_paper/examples",          # parent dir for the event folder
    "bbox":        [-100.0, 40.0, -99.0, 41.0],   # [West, South, East, North] (EPSG:4326)
    "dates":       ['2024-05-01', '2024-07-15', '2024-09-15'],   # 3 dates: early, mid, late (YYYY-MM-DD)
    "ref_year":    2024,                 # reference year (match prediction; MapBiomas/used as hint)
    "region":      "auto",                 # "auto" recommended (GAUL auto-detect)
    "mapbiomas_collection": "10.1",          # Brazil collection tag (ignored elsewhere)
    "run_validation": True,                  # False = inference only
}
# ============================================================================

# Chunk 1: Imports and Setup
import os
import json
import numpy as np
import rasterio
import xarray as xr
import rioxarray as rxr
import requests
import leafmap
import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.patches as mpatches
from rasterio.merge import merge
from rasterio.windows import Window
from rasterio.mask import mask
from rasterio.warp import reproject, calculate_default_transform
from tqdm import tqdm
from pystac_client import Client
from getpass import getpass
import pandas as pd
import torch
from pathlib import Path
import terratorch  # Must import before model loading to register UNetDecoder
from terratorch.tasks import SemanticSegmentationTask
import time
import datetime
import glob
import shutil
from cmr import GranuleQuery
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import ipywidgets as widgets
from IPython.display import display
import re

print("All libraries imported successfully")

# ============================================================
# NASA Earthdata Authentication
# ============================================================
print("Setting up NASA Earthdata authentication...")
import netrc as _nrc
_a = _nrc.netrc().authenticators("urs.earthdata.nasa.gov")
EARTHDATA_USERNAME = _a[0]
EARTHDATA_PASSWORD = _a[2]
print("Earthdata auth via ~/.netrc as", EARTHDATA_USERNAME)

session = requests.Session()
session.auth = (EARTHDATA_USERNAME, EARTHDATA_PASSWORD)
session.get("https://urs.earthdata.nasa.gov")

home_dir = os.path.expanduser("~")
netrc_file = os.path.join(home_dir, ".netrc")
if not os.path.exists(netrc_file) or 'urs.earthdata.nasa.gov' not in open(netrc_file).read():
    with open(netrc_file, 'a') as f:
        f.write(f"\nmachine urs.earthdata.nasa.gov login {EARTHDATA_USERNAME} password {EARTHDATA_PASSWORD}\n")
    os.chmod(netrc_file, 0o600)

# ============================================================
# Crop Model Configuration
# ============================================================
CHECKPOINT_PATH = "/path/to/r2o/r2o_crop/scripts/best-epoch=117_ep120.ckpt"

data_mean = [494.905781, 815.239594, 924.335066, 2968.881459, 2634.621962, 1739.579917]
data_std = [284.925432, 357.84876, 575.566823, 896.601013, 951.900334, 921.407808]

BAND_NAMES = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]

CROP_CLASSES = {
    0: "Natural Vegetation", 1: "Forest", 2: "Corn", 3: "Soybeans",
    4: "Wetlands", 5: "Developed/Barren", 6: "Open Water", 7: "Winter Wheat",
    8: "Alfalfa", 9: "Fallow/Idle", 10: "Cotton", 11: "Sorghum", 12: "Other"
}

NUM_CLASSES = 13
NUM_FRAMES = 3
CHIP_SIZE = 224

model_args = {
    "backbone": 'prithvi_eo_v2_600_tl', "backbone_pretrained": False,
    "backbone_num_frames": 3,
    "backbone_bands": ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"],
    "backbone_coords_encoding": [],
    "necks": [{"name": "SelectIndices", "indices": [7, 15, 23, 31]},
              {"name": "ReshapeTokensToImage", "effective_time_dim": 3},
              {"name": "LearnedInterpolateToPyramidal"}],
    "decoder": "UNetDecoder", "decoder_channels": [512, 256, 128, 64],
    "head_dropout": 0.1, "num_classes": NUM_CLASSES,
}

MODEL_BENCHMARK = {
    'name': 'Prithvi-EO-V2-600-TL-MultiTemporalCrop',
    'training_dataset': 'MultiTemporalCropClassification',
    'num_classes': NUM_CLASSES, 'num_frames': NUM_FRAMES,
    'input_resolution': 30, 'pixel_area_m2': 900,
    'pixel_area_km2': 0.0009, 'pixel_area_ha': 0.09,
    'chip_size': CHIP_SIZE, 'bands': BAND_NAMES,
}

output_dir = os.path.join(CONFIG["output_base"], CONFIG["event_name"])
os.makedirs(output_dir, exist_ok=True)

print(f"Model: {MODEL_BENCHMARK['name']}")
print(f"Classes: {NUM_CLASSES}, Frames: {NUM_FRAMES}, Chip: {CHIP_SIZE}x{CHIP_SIZE}")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Output: {output_dir}")
print("Setup complete")

# Chunk 2: HLS Query, Cloud/Spatial Filtering, Date Selection, and BB Coverage Check
# Supports two modes:
#   Mode 1 (range):    query_hls_with_filtering()  — auto-selects 3 best dates from a range
#   Mode 2 (specific): query_hls_specific_dates()  — finds closest HLS scene to each of 3 user dates
# After download: check_bbox_coverage() validates that data covers the full bounding box

def get_band_mapping(collection):
    """Return band mapping for HLS collection."""
    if collection == "HLSS30":
        return {"COASTAL_AEROSOL": "B01", "BLUE": "B02", "GREEN": "B03",
                "RED": "B04", "RED_EDGE_1": "B05", "RED_EDGE_2": "B06",
                "RED_EDGE_3": "B07", "NIR_BROAD": "B08", "NIR_NARROW": "B8A",
                "WATER_VAPOR": "B09", "CIRRUS": "B10", "SWIR_1": "B11", "SWIR_2": "B12",
                "QA": "Fmask", "SZA": "SZA", "SAA": "SAA", "VZA": "VZA", "VAA": "VAA"}
    else:
        return {"COASTAL_AEROSOL": "B01", "BLUE": "B02", "GREEN": "B03",
                "RED": "B04", "NIR_BROAD": "B05", "SWIR_1": "B06", "SWIR_2": "B07",
                "THERMAL_1": "B10", "THERMAL_2": "B11",
                "QA": "Fmask", "SZA": "SZA", "SAA": "SAA", "VZA": "VZA", "VAA": "VAA"}


def _parse_cmr_granules(results, band_mapping):
    """Parse CMR results into a list of granule metadata dicts (shared by both query modes)."""
    granule_metadata = []
    for item in results:
        item_id = item.get('producer_granule_id', item.get('title', 'unknown'))
        date_match = re.search(r'\.(\d{4})(\d{3})T', item_id)
        if not date_match:
            continue

        date_str = f"{date_match.group(1)}{date_match.group(2)}"
        cal_date = datetime.datetime(int(date_match.group(1)), 1, 1) + \
                   datetime.timedelta(days=int(date_match.group(2)) - 1)

        cloud_cover, spatial_cover = None, None
        if 'umm' in item and 'AdditionalAttributes' in item['umm']:
            for attr in item['umm']['AdditionalAttributes']:
                name, vals = attr.get('Name', ''), attr.get('Values', [])
                if name == 'CLOUD_COVERAGE' and vals:
                    try: cloud_cover = float(vals[0])
                    except: pass
                elif name == 'SPATIAL_COVERAGE' and vals:
                    try: spatial_cover = float(vals[0])
                    except: pass

        # Extract band URLs
        band_urls = {}
        for link in item.get('links', []):
            if link.get('rel') == 'http://esipfed.org/ns/fedsearch/1.1/data#' \
               and not link['href'].startswith('s3://'):
                url = link['href']
                for bname, bcode in band_mapping.items():
                    for pat in [f".{bcode}.", f"_{bcode}.", f".{bcode}.tif", f"_{bcode}.tif"]:
                        if pat in url:
                            band_urls[bcode] = url; break

        granule_metadata.append({
            'item_id': item_id, 'date_str': date_str, 'cal_date': cal_date,
            'cloud_cover': cloud_cover if cloud_cover is not None else 100.0,
            'spatial_cover': spatial_cover if spatial_cover is not None else 0.0,
            'band_urls': band_urls})
    return granule_metadata


def _extract_bbox(bbox):
    """Extract west, south, east, north from bbox (GeoJSON or list)."""
    if isinstance(bbox, dict):
        coords = bbox["features"][0]["geometry"]["coordinates"][0]
        west, east = min(c[0] for c in coords), max(c[0] for c in coords)
        south, north = min(c[1] for c in coords), max(c[1] for c in coords)
    else:
        west, south, east, north = bbox
    return west, south, east, north


# ============================================================
# MODE 1: Date Range — auto-select 3 best dates
# ============================================================
def query_hls_with_filtering(bbox, start_date, end_date, collection,
                              cloud_threshold=15, spatial_threshold=50, min_scenes=3):
    """Query HLS with cloud & spatial filtering, select 3 best dates.
    
    Strategy (matches training pipeline):
    1. Query all granules in date range
    2. Extract CLOUD_COVERAGE and SPATIAL_COVERAGE from CMR metadata
    3. Filter by cloud <= threshold, relax if needed to get >= 3 clean dates
    4. Filter by spatial >= threshold, step down if needed
    5. Select first/middle/last date with lowest cloud cover
    """
    west, south, east, north = _extract_bbox(bbox)

    print(f"\nQuerying {collection} (Date Range mode)...")
    print(f"  BBox: [{west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}]")
    print(f"  Dates: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

    api = GranuleQuery()
    api.short_name(collection)
    api.temporal(start_date.strftime("%Y-%m-%dT00:00:00Z"),
                 end_date.strftime("%Y-%m-%dT23:59:59Z"))
    api.bounding_box(west, south, east, north)
    results = api.get_all()

    if not results:
        print("No HLS data found!"); return None, None, None
    print(f"  Found {len(results)} total granules")

    band_mapping = get_band_mapping(collection)
    granule_metadata = _parse_cmr_granules(results, band_mapping)

    if not granule_metadata:
        print("No valid granules!"); return None, None, None

    df = pd.DataFrame(granule_metadata).sort_values('cal_date').reset_index(drop=True)
    print(f"\n  Metadata: {len(df)} granules, {df['date_str'].nunique()} unique dates")
    print(f"  Cloud range: {df['cloud_cover'].min():.1f}% - {df['cloud_cover'].max():.1f}%")
    print(f"  Spatial range: {df['spatial_cover'].min():.1f}% - {df['spatial_cover'].max():.1f}%")

    # Smart filtering: relax thresholds until >= min_scenes dates
    cloud_steps = [cloud_threshold, 20, 30, 50, 70, 90, 100]
    spatial_steps = [100, 90, 80, 70, 60, spatial_threshold, 30, 10, 0]
    filtered_df, used_ct, used_st = None, None, None

    for ct in cloud_steps:
        cf = df[df['cloud_cover'] <= ct]
        if len(cf) == 0: continue
        for st in spatial_steps:
            bf = cf[cf['spatial_cover'] >= st]
            if bf['date_str'].nunique() >= min_scenes:
                filtered_df, used_ct, used_st = bf, ct, st; break
        if filtered_df is not None: break

    if filtered_df is None:
        print("  WARNING: Using all scenes (no clean subset found)")
        filtered_df, used_ct, used_st = df, 100, 0

    print(f"\n  FILTER RESULTS:")
    print(f"    Cloud threshold: <={used_ct}%")
    print(f"    Spatial threshold: >={used_st}%")
    print(f"    Scenes: {len(filtered_df)} ({filtered_df['date_str'].nunique()} dates)")

    # Select 3 dates: best (lowest cloud) per date, then first/mid/last
    best = filtered_df.sort_values('cloud_cover').groupby('date_str').first().reset_index()
    best = best.sort_values('cal_date').reset_index(drop=True)
    n = len(best)
    while n < 3:
        best = pd.concat([best, best.iloc[[-1]]], ignore_index=True); n += 1

    sel = best.iloc[[0, n // 2, n - 1]]
    selected_dates = sel['date_str'].tolist()

    print(f"\n  SELECTED 3 TEMPORAL FRAMES:")
    for i, (_, r) in enumerate(sel.iterrows()):
        label = ['Early (T1)', 'Mid   (T2)', 'Late  (T3)'][i]
        print(f"    {label}: {r['cal_date'].strftime('%Y-%m-%d')} | "
              f"Cloud: {r['cloud_cover']:.1f}% | Spatial: {r['spatial_cover']:.1f}%")

    # Build download structures for selected dates — include ALL granules for each date
    sel_gran = df[df['date_str'].isin(selected_dates)]
    download_urls, items_by_date = {}, {}
    for _, r in sel_gran.iterrows():
        download_urls[r['item_id']] = r['band_urls']
        items_by_date.setdefault(r['date_str'], []).append(r['item_id'])

    # Save filtering report
    report = {'mode': 'date_range', 'total_granules': len(df), 'cloud_threshold': used_ct,
              'spatial_threshold': used_st, 'after_filter': len(filtered_df),
              'unique_dates': int(filtered_df['date_str'].nunique()),
              'selected': [{'date': r['cal_date'].strftime('%Y-%m-%d'),
                            'cloud': r['cloud_cover'], 'spatial': r['spatial_cover']}
                           for _, r in sel.iterrows()]}
    with open(os.path.join(output_dir, 'scene_filtering_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    # Filtering visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    dates_cal = [r['cal_date'] for _, r in best.iterrows()]
    clouds = best['cloud_cover'].values
    is_sel = best['date_str'].isin(selected_dates).values

    axes[0].scatter([d for d, s in zip(dates_cal, is_sel) if not s],
                    [c for c, s in zip(clouds, is_sel) if not s],
                    color='gray', alpha=0.5, s=30, label='Available')
    axes[0].scatter([d for d, s in zip(dates_cal, is_sel) if s],
                    [c for c, s in zip(clouds, is_sel) if s],
                    color='green', s=100, zorder=5, edgecolors='black', label='Selected')
    axes[0].axhline(y=used_ct, color='red', ls='--', alpha=0.7, label=f'Threshold ({used_ct}%)')
    axes[0].set_xlabel('Date'); axes[0].set_ylabel('Cloud Cover (%)')
    axes[0].set_title('Scene Selection Timeline'); axes[0].legend(fontsize=8)
    axes[0].tick_params(axis='x', rotation=45)

    axes[1].hist(df['cloud_cover'].values, bins=20, alpha=0.4, color='gray', label='All')
    axes[1].hist(filtered_df['cloud_cover'].values, bins=20, alpha=0.7, color='green', label='Filtered')
    axes[1].axvline(x=used_ct, color='red', ls='--', label=f'Threshold ({used_ct}%)')
    axes[1].set_xlabel('Cloud Cover (%)'); axes[1].set_ylabel('Count')
    axes[1].set_title('Cloud Cover Distribution'); axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scene_filtering_plot.png'), dpi=150, bbox_inches='tight')
    plt.show(); plt.close()

    return download_urls, items_by_date, selected_dates


# ============================================================
# MODE 2: Three Specific Dates — find closest HLS scene to each
# ============================================================
def query_hls_specific_dates(bbox, target_dates):
    """Query HLS for 3 specific user-provided dates with REAL coverage probing.

    For each date, queries both HLSS30 and HLSL30. When both are available,
    downloads a single probe band (RED) for each, checks actual pixel coverage
    within the bounding box, and selects the collection with better real coverage.

    This bypasses the broken CMR cloud/spatial metadata (which reports 100%/0%
    for nearly all scenes regardless of actual conditions).

    Args:
        bbox: bounding box (GeoJSON or [west, south, east, north])
        target_dates: list of 3 datetime objects [early, mid, late]

    Returns:
        download_urls, items_by_date, selected_dates, collection_by_date
    """
    west, south, east, north = _extract_bbox(bbox)

    print(f"\nQuerying HLS (Specific Dates mode with coverage probing)...")
    print(f"  BBox: [{west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}]")
    for i, td in enumerate(target_dates):
        print(f"  Target {['Early (T1)','Mid   (T2)','Late  (T3)'][i]}: {td.strftime('%Y-%m-%d')}")

    selected_dates = []
    collection_by_date = {}
    all_granule_info = []

    # Temp directory for probe downloads
    probe_dir = os.path.join(output_dir, "temp_probe")
    os.makedirs(probe_dir, exist_ok=True)

    for i, target in enumerate(target_dates):
        label = ['Early (T1)', 'Mid   (T2)', 'Late  (T3)'][i]
        print(f"\n  {label}: searching exact date {target.strftime('%Y-%m-%d')}")

        # Query BOTH collections for this date
        candidates = {}  # {collection: {granules_df, band_mapping, date_str, ...}}
        for coll in ['HLSS30', 'HLSL30']:
            bm = get_band_mapping(coll)
            api = GranuleQuery()
            api.short_name(coll)
            api.temporal(target.strftime("%Y-%m-%dT00:00:00Z"),
                         target.strftime("%Y-%m-%dT23:59:59Z"))
            api.bounding_box(west, south, east, north)
            res = api.get_all()

            if not res:
                continue

            granules = _parse_cmr_granules(res, bm)
            if not granules:
                continue

            df = pd.DataFrame(granules)
            best = df.sort_values(['cloud_cover', 'spatial_cover'],
                                  ascending=[True, False]).reset_index(drop=True).iloc[0]

            candidates[coll] = {
                'df': df,
                'band_mapping': bm,
                'date_str': best['date_str'],
                'cal_date': best['cal_date'],
                'cloud_cover': float(best['cloud_cover']),
                'spatial_cover': float(best['spatial_cover']),
                'n_granules': len(df),
            }
            print(f"    {coll}: {len(df)} granules | "
                  f"CMR Cloud: {best['cloud_cover']:.1f}% | CMR Spatial: {best['spatial_cover']:.1f}%")

        if not candidates:
            print(f"    WARNING: No data found in HLSS30 or HLSL30!")
            doy = (target - datetime.datetime(target.year, 1, 1)).days + 1
            date_str = f"{target.year}{doy:03d}"
            selected_dates.append(date_str)
            collection_by_date[date_str] = 'HLSS30'
            all_granule_info.append({
                'target': target.strftime('%Y-%m-%d'), 'found': 0,
                'collection': 'HLSS30', 'reason': 'no_data',
                'real_coverage_pct': 0})
            continue

        if len(candidates) == 1:
            # Only one collection available
            chosen_coll = list(candidates.keys())[0]
            info = candidates[chosen_coll]
            reason = 'only_available'
            real_coverage = None  # will check after full download
            print(f"    Only {chosen_coll} available.")
        else:
            # BOTH collections available: probe real coverage
            print(f"    Both collections available. Probing real coverage...")
            probe_results = {}

            for coll, cinfo in candidates.items():
                bm = cinfo['band_mapping']
                df = cinfo['df']
                date_str = cinfo['date_str']

                # Get RED band URL from all granules for this date
                red_band = bm.get('RED', 'B04')
                red_urls = []
                for _, row in df.iterrows():
                    if row['date_str'] == date_str and red_band in row['band_urls']:
                        red_urls.append((row['item_id'], row['band_urls'][red_band]))

                if not red_urls:
                    probe_results[coll] = 0.0
                    print(f"      {coll}: no RED band URLs found")
                    continue

                # Download RED band tiles to temp, merge, check coverage
                probe_files = []
                for pid, url in red_urls:
                    pf = os.path.join(probe_dir, f"probe_{coll}_{pid}_{red_band}.tif")
                    try:
                        r = session.get(url, stream=True, timeout=60)
                        r.raise_for_status()
                        with open(pf, 'wb') as f:
                            for ch in r.iter_content(8192):
                                if ch: f.write(ch)
                        # Verify it is a valid raster
                        with rasterio.open(pf): pass
                        probe_files.append(pf)
                    except Exception as e:
                        if os.path.exists(pf): os.remove(pf)

                if not probe_files:
                    probe_results[coll] = 0.0
                    print(f"      {coll}: probe download failed")
                    continue

                try:
                    # Merge probe tiles
                    srcs = []
                    rp_temps = []
                    for pf in probe_files:
                        src = rasterio.open(pf)
                        if str(src.crs) != 'EPSG:4326':
                            rpf = pf.replace('.tif', '_rp.tif')
                            tr_p, w_p, h_p = calculate_default_transform(
                                src.crs, 'EPSG:4326', src.width, src.height, *src.bounds)
                            kw = src.meta.copy()
                            kw.update({'crs': 'EPSG:4326', 'transform': tr_p,
                                       'width': w_p, 'height': h_p})
                            with rasterio.open(rpf, 'w', **kw) as d:
                                for bi in range(1, src.count + 1):
                                    reproject(
                                        source=rasterio.band(src, bi),
                                        destination=rasterio.band(d, bi),
                                        src_transform=src.transform, src_crs=src.crs,
                                        dst_transform=tr_p, dst_crs='EPSG:4326',
                                        resampling=rasterio.warp.Resampling.nearest)
                            src.close()
                            src = rasterio.open(rpf)
                            rp_temps.append(rpf)
                        srcs.append(src)

                    mosaic, out_tr = merge(srcs)
                    for s in srcs: s.close()

                    # Clip to bbox
                    from shapely.geometry import box as shapely_box
                    import geopandas as gpd
                    clip_geom = gpd.GeoDataFrame(
                        {'geometry': [shapely_box(west, south, east, north)]},
                        crs='EPSG:4326')

                    # Write merged to temp for clipping
                    merge_tmp = os.path.join(probe_dir, f"probe_merged_{coll}.tif")
                    merge_meta = srcs[0].meta.copy() if srcs else {}
                    merge_meta.update({
                        'driver': 'GTiff', 'height': mosaic.shape[1],
                        'width': mosaic.shape[2], 'transform': out_tr,
                        'crs': 'EPSG:4326'})
                    # Re-read meta from first probe file since srcs are closed
                    with rasterio.open(probe_files[0]) as ref_src:
                        merge_meta = ref_src.meta.copy()
                    merge_meta.update({
                        'driver': 'GTiff', 'height': mosaic.shape[1],
                        'width': mosaic.shape[2], 'transform': out_tr,
                        'crs': 'EPSG:4326'})
                    with rasterio.open(merge_tmp, 'w', **merge_meta) as d:
                        d.write(mosaic)

                    with rasterio.open(merge_tmp) as src:
                        clipped, clip_tr = mask(src, clip_geom.geometry.values,
                                                crop=True, nodata=0)

                    # Check real coverage
                    total_px = clipped.size
                    valid_px = int(np.sum((clipped != 0) & ~np.isnan(clipped.astype(float))))
                    coverage_pct = (valid_px / total_px * 100) if total_px > 0 else 0

                    probe_results[coll] = coverage_pct
                    print(f"      {coll}: {coverage_pct:.1f}% real coverage "
                          f"({valid_px:,}/{total_px:,} pixels)")

                except Exception as e:
                    probe_results[coll] = 0.0
                    print(f"      {coll}: probe merge/clip failed: {e}")

                finally:
                    # Cleanup probe files
                    for pf in probe_files:
                        if os.path.exists(pf): os.remove(pf)
                    for rpf in rp_temps:
                        if os.path.exists(rpf): os.remove(rpf)
                    merge_tmp = os.path.join(probe_dir, f"probe_merged_{coll}.tif")
                    if os.path.exists(merge_tmp): os.remove(merge_tmp)

            # Pick the collection with better real coverage
            s30_cov = probe_results.get('HLSS30', 0)
            l30_cov = probe_results.get('HLSL30', 0)

            if s30_cov >= l30_cov and s30_cov > 0:
                chosen_coll = 'HLSS30'
                reason = f"better_coverage(S30:{s30_cov:.1f}%_vs_L30:{l30_cov:.1f}%)"
            elif l30_cov > s30_cov:
                chosen_coll = 'HLSL30'
                reason = f"better_coverage(L30:{l30_cov:.1f}%_vs_S30:{s30_cov:.1f}%)"
            elif s30_cov == 0 and l30_cov == 0:
                # Both have zero coverage from probe, fallback to HLSS30
                chosen_coll = 'HLSS30'
                reason = 'both_zero_coverage_fallback'
            else:
                chosen_coll = 'HLSS30'
                reason = 'equal_coverage_prefer_S30'

            info = candidates[chosen_coll]
            real_coverage = probe_results.get(chosen_coll, None)

        # Record selection
        date_str = candidates[chosen_coll]['date_str']
        selected_dates.append(date_str)
        collection_by_date[date_str] = chosen_coll

        cov_str = f" | Real Coverage: {real_coverage:.1f}%" if real_coverage is not None else ""
        print(f"    -> Selected: {chosen_coll} | "
              f"{candidates[chosen_coll]['cal_date'].strftime('%Y-%m-%d')}{cov_str} ({reason})")

        all_granule_info.append({
            'target': target.strftime('%Y-%m-%d'),
            'found': candidates[chosen_coll]['n_granules'],
            'selected': candidates[chosen_coll]['cal_date'].strftime('%Y-%m-%d'),
            'collection': chosen_coll,
            'reason': reason,
            'cmr_cloud': candidates[chosen_coll]['cloud_cover'],
            'cmr_spatial': candidates[chosen_coll]['spatial_cover'],
            'real_coverage_pct': real_coverage,
            'both_available': len(candidates) == 2,
        })

    # Cleanup probe directory
    if os.path.exists(probe_dir) and not os.listdir(probe_dir):
        os.rmdir(probe_dir)

    # Gather all tiles for selected dates
    print(f"\n  Gathering all tiles for selected dates...")
    download_urls, items_by_date = {}, {}

    for date_str in selected_dates:
        coll = collection_by_date[date_str]
        bm = get_band_mapping(coll)
        year = int(date_str[:4])
        doy = int(date_str[4:])
        cal_date = datetime.datetime(year, 1, 1) + datetime.timedelta(days=doy - 1)

        api = GranuleQuery()
        api.short_name(coll)
        api.temporal(cal_date.strftime("%Y-%m-%dT00:00:00Z"),
                     cal_date.strftime("%Y-%m-%dT23:59:59Z"))
        api.bounding_box(west, south, east, north)
        results = api.get_all()

        if results:
            granules = _parse_cmr_granules(results, bm)
            for g in granules:
                if g['date_str'] == date_str:
                    download_urls[g['item_id']] = g['band_urls']
                    items_by_date.setdefault(date_str, []).append(g['item_id'])

        tile_count = len(items_by_date.get(date_str, []))
        print(f"    {date_str} ({cal_date.strftime('%Y-%m-%d')}): {tile_count} tiles [{coll}]")

    if not download_urls:
        print("ERROR: No downloadable data found for any selected date!")
        return None, None, None, None

    _empty = [ds for ds in selected_dates if len(items_by_date.get(ds, [])) == 0]
    if _empty:
        print(f"ERROR: No HLS granules on exact date(s) {_empty} over this AOI; "
              f"cannot build a 3-frame stack. Pick nearby dates with data.")
        return None, None, None, None

    # Save report
    report = {'mode': 'specific_dates_with_coverage_probe',
              'collection_per_date': {ds: collection_by_date[ds] for ds in selected_dates},
              'dates': all_granule_info}
    with open(os.path.join(output_dir, 'scene_filtering_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n  FINAL SELECTED 3 TEMPORAL FRAMES:")
    for i, info in enumerate(all_granule_info):
        label = ['Early (T1)', 'Mid   (T2)', 'Late  (T3)'][i]
        cov_str = f"{info['real_coverage_pct']:.1f}%" if info.get('real_coverage_pct') is not None else "N/A"
        print(f"    {label}: {info.get('selected','NO_DATA')} | {info.get('collection','?')} | "
              f"Real Coverage: {cov_str} ({info.get('reason','')})")

    return download_urls, items_by_date, selected_dates, collection_by_date


# ============================================================
# BB Coverage Check — validates data covers the full bounding box
# ============================================================
def check_bbox_coverage(selected_dates, output_dir, bbox, collection, min_coverage_pct=70.0):
    """Check if downloaded data covers the full bounding box for each date.
    
    After merging tiles and clipping to bbox, checks what fraction of the
    bbox area actually has valid (non-zero, non-nodata) data. Reports
    coverage per date and overall, with warnings if below threshold.
    
    Args:
        selected_dates: list of date strings
        output_dir: output directory with individual_bands/
        bbox: bounding box
        collection: HLS collection name
        min_coverage_pct: minimum acceptable coverage (default 70%)
    
    Returns:
        dict with coverage info per date, and overall pass/fail
    """
    band_mapping = get_band_mapping(collection)
    bands_dir = os.path.join(output_dir, "individual_bands")
    # Use a key band to check coverage (RED is reliable)
    check_band = band_mapping.get("RED", list(band_mapping.values())[0])

    print(f"\n  BB COVERAGE CHECK (threshold: {min_coverage_pct:.0f}%)")
    print(f"  {'─'*50}")

    coverage_results = {}
    all_pass = True

    for i, ds in enumerate(selected_dates):
        label = ['Early (T1)', 'Mid   (T2)', 'Late  (T3)'][i]
        band_file = os.path.join(bands_dir, f"HLS_merged_{ds}_{check_band}.tif")

        if not os.path.exists(band_file):
            print(f"  {label} ({ds}): FILE MISSING — 0% coverage")
            coverage_results[ds] = {'coverage_pct': 0.0, 'status': 'FAIL', 'reason': 'file_missing'}
            all_pass = False
            continue

        with rasterio.open(band_file) as src:
            data = src.read(1)
            total_pixels = data.size
            # Valid = not zero and not nodata
            nodata_val = src.nodata if src.nodata is not None else 0
            valid_mask = (data != 0) & (data != nodata_val) & ~np.isnan(data.astype(float))
            valid_pixels = int(np.sum(valid_mask))
            coverage_pct = (valid_pixels / total_pixels * 100) if total_pixels > 0 else 0

        status = 'OK' if coverage_pct >= min_coverage_pct else 'WARNING'
        if coverage_pct < min_coverage_pct:
            all_pass = False

        icon = '✓' if status == 'OK' else '⚠'
        print(f"  {icon} {label} ({ds}): {coverage_pct:.1f}% coverage "
              f"({valid_pixels:,}/{total_pixels:,} pixels) [{status}]")

        coverage_results[ds] = {
            'coverage_pct': round(coverage_pct, 2),
            'valid_pixels': valid_pixels,
            'total_pixels': total_pixels,
            'status': status
        }

    # Overall assessment
    avg_coverage = np.mean([v['coverage_pct'] for v in coverage_results.values()])
    print(f"  {'─'*50}")
    print(f"  Average coverage: {avg_coverage:.1f}%")

    if all_pass:
        print(f"  ✓ All dates meet {min_coverage_pct:.0f}% coverage threshold")
    else:
        low_dates = [ds for ds, v in coverage_results.items() if v['status'] != 'OK']
        print(f"  ⚠ WARNING: {len(low_dates)} date(s) below {min_coverage_pct:.0f}% threshold")
        print(f"    Low coverage dates: {low_dates}")
        print(f"    This means parts of your bounding box have NO satellite data for those dates.")
        print(f"    The model will still run, but predictions in those areas will be unreliable.")
        print(f"    Consider: adjusting dates, using a smaller BB, or checking tile availability.")

    # Save coverage report
    coverage_report = {
        'min_coverage_threshold': min_coverage_pct,
        'check_band': check_band,
        'average_coverage_pct': round(avg_coverage, 2),
        'all_pass': all_pass,
        'per_date': coverage_results
    }
    with open(os.path.join(output_dir, 'bbox_coverage_report.json'), 'w') as f:
        json.dump(coverage_report, f, indent=2)

    # Coverage visualization
    fig, axes = plt.subplots(1, len(selected_dates), figsize=(6*len(selected_dates), 5))
    if len(selected_dates) == 1:
        axes = [axes]

    for i, ds in enumerate(selected_dates):
        label = ['Early (T1)', 'Mid (T2)', 'Late (T3)'][i]
        band_file = os.path.join(bands_dir, f"HLS_merged_{ds}_{check_band}.tif")
        if os.path.exists(band_file):
            with rasterio.open(band_file) as src:
                data = src.read(1)
                nodata_val = src.nodata if src.nodata is not None else 0
                valid = (data != 0) & (data != nodata_val) & ~np.isnan(data.astype(float))
                # Show valid vs gap
                vis = np.zeros((*data.shape, 3), dtype=np.uint8)
                vis[valid] = [0, 180, 0]    # green = has data
                vis[~valid] = [200, 50, 50]  # red = gap/nodata
                axes[i].imshow(vis)
        else:
            axes[i].text(0.5, 0.5, 'Missing', ha='center', va='center', fontsize=14)

        cov = coverage_results.get(ds, {}).get('coverage_pct', 0)
        color = 'green' if cov >= min_coverage_pct else 'red'
        axes[i].set_title(f'{label}\n{ds}\nCoverage: {cov:.1f}%', fontsize=11,
                          fontweight='bold', color=color)
        axes[i].axis('off')

    plt.suptitle('Bounding Box Coverage Check\n(Green=Data, Red=Gap/NoData)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bbox_coverage_check.png'), dpi=150, bbox_inches='tight')
    plt.show(); plt.close()

    return coverage_report


# ============================================================
# Download and merge (unchanged)
# ============================================================
def download_and_merge_bands(date_str, date_items, download_urls, session, output_dir, collection, bbox):
    """Download and merge all bands for a single date."""
    band_mapping = get_band_mapping(collection)
    bands_dir = os.path.join(output_dir, "individual_bands")
    os.makedirs(bands_dir, exist_ok=True)
    merged_files = {}
    temp_dir = os.path.join(output_dir, "temp_downloads")
    os.makedirs(temp_dir, exist_ok=True)

    print(f"Processing {len(date_items)} items for {date_str}")

    for std_band in list(band_mapping.keys()):
        band = band_mapping.get(std_band)
        if not band: continue
        print(f"  {std_band} ({band})", end='', flush=True)

        urls = [(pid, download_urls[pid][band]) for pid in date_items
                if pid in download_urls and band in download_urls[pid]]
        if not urls: print(" skip"); continue
        print(f" [{len(urls)}]", end='', flush=True)

        temp_files = []
        for pid, url in urls:
            tf = os.path.join(temp_dir, f"{pid}_{band}.tif")
            try:
                r = session.get(url, stream=True, timeout=60); r.raise_for_status()
                with open(tf, 'wb') as f:
                    for ch in r.iter_content(8192):
                        if ch: f.write(ch)
                with rasterio.open(tf): pass
                temp_files.append(tf)
            except Exception as e:
                if os.path.exists(tf): os.remove(tf)

        if not temp_files: print(" FAIL"); continue

        try:
            srcs = [rasterio.open(f) for f in temp_files]
            if any(str(s.crs) != 'EPSG:4326' for s in srcs):
                print(" rp", end='', flush=True)
                rp_files = []
                for i, s in enumerate(srcs):
                    if str(s.crs) != 'EPSG:4326':
                        rpf = temp_files[i].replace('.tif', '_rp.tif')
                        tr, w, h = calculate_default_transform(s.crs, 'EPSG:4326', s.width, s.height, *s.bounds)
                        kw = s.meta.copy(); kw.update({'crs': 'EPSG:4326', 'transform': tr, 'width': w, 'height': h})
                        with rasterio.open(rpf, 'w', **kw) as d:
                            for bi in range(1, s.count+1):
                                reproject(source=rasterio.band(s, bi), destination=rasterio.band(d, bi),
                                          src_transform=s.transform, src_crs=s.crs,
                                          dst_transform=tr, dst_crs='EPSG:4326',
                                          resampling=rasterio.warp.Resampling.nearest)
                        s.close(); rp_files.append(rpf); temp_files.append(rpf)
                    else: rp_files.append(temp_files[i])
                srcs = [rasterio.open(f) for f in rp_files]

            print(" mg", end='', flush=True)
            mosaic, out_tr = merge(srcs)
            meta = srcs[0].meta.copy()
            meta.update({'driver': 'GTiff', 'height': mosaic.shape[1], 'width': mosaic.shape[2],
                         'transform': out_tr, 'crs': 'EPSG:4326'})
            mf = os.path.join(bands_dir, f"HLS_merged_{date_str}_{band}.tif")
            with rasterio.open(mf, 'w', **meta) as d: d.write(mosaic)
            for s in srcs: s.close()

            if bbox:
                print(" cl", end='', flush=True)
                if isinstance(bbox, dict):
                    cs = bbox['features'][0]['geometry']['coordinates'][0]
                    w2, e2 = min(c[0] for c in cs), max(c[0] for c in cs)
                    s2, n2 = min(c[1] for c in cs), max(c[1] for c in cs)
                else: w2, s2, e2, n2 = bbox
                from shapely.geometry import box; import geopandas as gpd
                cg = gpd.GeoDataFrame({'geometry': [box(w2, s2, e2, n2)]}, crs='EPSG:4326')
                with rasterio.open(mf) as src:
                    oi, ot = mask(src, cg.geometry.values, crop=True, nodata=0)
                    om = src.meta.copy()
                    om.update({'height': oi.shape[1], 'width': oi.shape[2], 'transform': ot, 'nodata': 0})
                with rasterio.open(mf, 'w', **om) as d: d.write(oi)

            merged_files[band] = mf; print(" OK")
        except Exception as e:
            print(f" ERR:{str(e)[:50]}")
        finally:
            for f in temp_files:
                if os.path.exists(f):
                    try: os.remove(f)
                    except: pass

    # RGB composite
    if all(band_mapping[b] in merged_files for b in ['RED', 'GREEN', 'BLUE']):
        print("  RGB...", end='', flush=True)
        rf = create_rgb_composite(date_str, bands_dir, band_mapping, merged_files)
        if rf: merged_files['RGB'] = rf; print(" OK")

    with open(os.path.join(output_dir, f"date_metadata_{date_str}.json"), 'w') as f:
        json.dump({'date_str': date_str, 'bands': list(merged_files.keys())}, f, indent=2)
    if os.path.exists(temp_dir) and not os.listdir(temp_dir): os.rmdir(temp_dir)
    print(f"  Done: {len(merged_files)} bands")
    return merged_files


def create_rgb_composite(date_str, output_dir, band_mapping, merged_files):
    try:
        with rasterio.open(merged_files[band_mapping['RED']]) as s: red = s.read(1); p = s.profile.copy()
        with rasterio.open(merged_files[band_mapping['GREEN']]) as s: green = s.read(1)
        with rasterio.open(merged_files[band_mapping['BLUE']]) as s: blue = s.read(1)
        def sc(d):
            v = (d != 0) & ~np.isnan(d)
            if np.sum(v) > 0:
                lo, hi = np.percentile(d[v], [2, 98])
                if hi > lo:
                    o = np.zeros_like(d, dtype=np.uint8)
                    o[v] = np.clip((d[v]-lo)/(hi-lo)*255, 0, 255).astype(np.uint8)
                    return o
            return np.zeros_like(d, dtype=np.uint8)
        p.update({'count': 3, 'dtype': 'uint8', 'nodata': 0})
        of = os.path.join(output_dir, f"HLS_RGB_{date_str}.tif")
        with rasterio.open(of, 'w', **p) as d: d.write(np.stack([sc(red), sc(green), sc(blue)]))
        return of
    except Exception as e: return None

print("Chunk 2 loaded: HLS query (range + specific dates) + BB coverage check")



# ============================================================
# Coverage gap-fill: fill single-overpass nodata holes in each
# frame's 6 MODEL bands (+QA) using the OTHER HLS collection on
# the same date first, then nearest adjacent dates (HLS L30<->S30
# are BRDF/bandpass harmonized). Overwrites the primary per-band
# merged files in-place (same grid/filenames) so downstream chip
# creation is unchanged. Added by gap-fill patch.
# ============================================================

# physical model band -> band code per collection (+ NIR pair L30 B05 <-> S30 B8A)
_GAPFILL_PHYS = [
    ('BLUE',  {'HLSL30': 'B02', 'HLSS30': 'B02'}),
    ('GREEN', {'HLSL30': 'B03', 'HLSS30': 'B03'}),
    ('RED',   {'HLSL30': 'B04', 'HLSS30': 'B04'}),
    ('NIR',   {'HLSL30': 'B05', 'HLSS30': 'B8A'}),
    ('SWIR1', {'HLSL30': 'B06', 'HLSS30': 'B11'}),
    ('SWIR2', {'HLSL30': 'B07', 'HLSS30': 'B12'}),
]
_GAPFILL_QA = {'HLSL30': 'Fmask', 'HLSS30': 'Fmask'}
_GAPFILL_OTHER = {'HLSS30': 'HLSL30', 'HLSL30': 'HLSS30'}


def _fetch_aligned_bands(coll, cal_date, bbox, want_codes,
                         ref_H, ref_W, ref_tr, ref_crs, session, tag):
    """Download `want_codes` for HLS `coll` on `cal_date`, merge granules over
    the bbox, and reproject each band onto the reference grid
    (ref_H, ref_W, ref_tr, ref_crs). Returns {band_code: 2D float32 array}
    with 0 = nodata for spectral bands (QA/Fmask left raw), or None."""
    west, south, east, north = _extract_bbox(bbox)
    bm = get_band_mapping(coll)
    doy = (cal_date - datetime.datetime(cal_date.year, 1, 1)).days + 1
    date_str = f"{cal_date.year}{doy:03d}"
    try:
        api = GranuleQuery()
        api.short_name(coll)
        api.temporal(cal_date.strftime("%Y-%m-%dT00:00:00Z"),
                     cal_date.strftime("%Y-%m-%dT23:59:59Z"))
        api.bounding_box(west, south, east, north)
        res = api.get_all()
    except Exception:
        return None
    if not res:
        return None
    gran = [g for g in _parse_cmr_granules(res, bm) if g['date_str'] == date_str]
    if not gran:
        return None

    tmp = os.path.join(output_dir, "temp_gapfill")
    os.makedirs(tmp, exist_ok=True)
    out = {}
    created = []
    try:
        for code in want_codes:
            urls = [(g['item_id'], g['band_urls'][code]) for g in gran
                    if code in g.get('band_urls', {})]
            if not urls:
                continue
            tfs = []
            for pid, url in urls:
                tf = os.path.join(tmp, f"{tag}_{pid}_{code}.tif")
                try:
                    r = session.get(url, stream=True, timeout=60)
                    r.raise_for_status()
                    with open(tf, 'wb') as f:
                        for ch in r.iter_content(8192):
                            if ch:
                                f.write(ch)
                    with rasterio.open(tf):
                        pass
                    tfs.append(tf)
                    created.append(tf)
                except Exception:
                    if os.path.exists(tf):
                        os.remove(tf)
            if not tfs:
                continue
            srcs = []
            for f in tfs:
                s = rasterio.open(f)
                if str(s.crs) != 'EPSG:4326':
                    rpf = f.replace('.tif', '_rp.tif')
                    tr, w, h = calculate_default_transform(
                        s.crs, 'EPSG:4326', s.width, s.height, *s.bounds)
                    kw = s.meta.copy()
                    kw.update({'crs': 'EPSG:4326', 'transform': tr, 'width': w, 'height': h})
                    with rasterio.open(rpf, 'w', **kw) as d:
                        reproject(source=rasterio.band(s, 1),
                                  destination=rasterio.band(d, 1),
                                  src_transform=s.transform, src_crs=s.crs,
                                  dst_transform=tr, dst_crs='EPSG:4326',
                                  resampling=rasterio.warp.Resampling.nearest)
                    s.close()
                    created.append(rpf)
                    s = rasterio.open(rpf)
                srcs.append(s)
            try:
                mosaic, mtr = merge(srcs)
            finally:
                for s in srcs:
                    s.close()
            aligned = np.zeros((ref_H, ref_W), dtype=np.float32)
            reproject(source=mosaic[0].astype(np.float32), destination=aligned,
                      src_transform=mtr, src_crs='EPSG:4326',
                      dst_transform=ref_tr, dst_crs=ref_crs,
                      resampling=rasterio.warp.Resampling.nearest)
            if code != 'Fmask':
                aligned = np.where(aligned > 0, aligned, 0).astype(np.float32)
            out[code] = aligned
    finally:
        for f in created:
            try:
                if os.path.exists(f):
                    os.remove(f)
            except Exception:
                pass
        try:
            if os.path.isdir(tmp) and not os.listdir(tmp):
                os.rmdir(tmp)
        except Exception:
            pass
    return out or None


def gapfill_frames(selected_dates, collection_by_date, bbox, output_dir, session,
                   target_coverage=99.0, max_day_offset=8):
    """Fill nodata holes (RED==0) in each frame's 6 model bands (+QA) using the
    OTHER HLS collection on the same date first, then nearest adjacent dates
    within +/-max_day_offset. Writes filled arrays back to the primary per-band
    merged files in-place (same grid/filenames). Non-hole pixels are preserved
    bit-identically. Returns per-date stats; also writes gapfill_report.json."""
    bands_dir = os.path.join(output_dir, "individual_bands")
    stats = {}
    print("\n--- Phase 2.4: Coverage Gap-Fill (cross-collection + adjacent dates) ---")
    for ds in selected_dates:
        prim = collection_by_date.get(ds, 'HLSS30')
        sec = _GAPFILL_OTHER[prim]
        year = int(ds[:4])
        doy = int(ds[4:])
        base_date = datetime.datetime(year, 1, 1) + datetime.timedelta(days=doy - 1)

        red_file = os.path.join(bands_dir, f"HLS_merged_{ds}_{_GAPFILL_PHYS[2][1][prim]}.tif")
        if not os.path.exists(red_file):
            print(f"  {ds}: no primary RED file, skip")
            continue
        with rasterio.open(red_file) as s:
            ref_H, ref_W, ref_tr, ref_crs = s.height, s.width, s.transform, s.crs

        cur = {}
        same_grid = {}
        prim_files = {}
        for name, codes in _GAPFILL_PHYS:
            pf = os.path.join(bands_dir, f"HLS_merged_{ds}_{codes[prim]}.tif")
            prim_files[name] = pf
            if os.path.exists(pf):
                with rasterio.open(pf) as s:
                    if s.height == ref_H and s.width == ref_W:
                        cur[name] = s.read(1).astype(np.float32)
                        same_grid[name] = True
                    else:
                        a = np.zeros((ref_H, ref_W), dtype=np.float32)
                        reproject(source=rasterio.band(s, 1), destination=a,
                                  src_transform=s.transform, src_crs=s.crs,
                                  dst_transform=ref_tr, dst_crs=ref_crs,
                                  resampling=rasterio.warp.Resampling.nearest)
                        cur[name] = a
                        same_grid[name] = False
            else:
                cur[name] = np.zeros((ref_H, ref_W), dtype=np.float32)
                same_grid[name] = False

        qa_file = os.path.join(bands_dir, f"HLS_merged_{ds}_{_GAPFILL_QA[prim]}.tif")
        qa_same = False
        if os.path.exists(qa_file):
            with rasterio.open(qa_file) as s:
                if s.height == ref_H and s.width == ref_W:
                    cur_qa = s.read(1).astype(np.float32)
                    qa_same = True
                else:
                    cur_qa = np.zeros((ref_H, ref_W), dtype=np.float32)
                    reproject(source=rasterio.band(s, 1), destination=cur_qa,
                              src_transform=s.transform, src_crs=s.crs,
                              dst_transform=ref_tr, dst_crs=ref_crs,
                              resampling=rasterio.warp.Resampling.nearest)
        else:
            cur_qa = np.zeros((ref_H, ref_W), dtype=np.float32)

        total = float(ref_H * ref_W)
        hole = (cur['RED'] == 0)
        cov0 = 100.0 * (1.0 - hole.sum() / total)

        cand = [(sec, base_date)]
        for off in range(1, max_day_offset + 1):
            for dd in (base_date - datetime.timedelta(days=off),
                       base_date + datetime.timedelta(days=off)):
                cand.append((prim, dd))
                cand.append((sec, dd))

        filled_px = 0
        used = []
        for coll, cdate in cand:
            if hole.sum() == 0:
                break
            if 100.0 * (1.0 - hole.sum() / total) >= target_coverage:
                break
            want = [c[1][coll] for c in _GAPFILL_PHYS] + [_GAPFILL_QA[coll]]
            tag = f"{ds}_{coll}_{cdate.strftime('%Y%j')}"
            got = _fetch_aligned_bands(coll, cdate, bbox, want,
                                       ref_H, ref_W, ref_tr, ref_crs, session, tag)
            if not got:
                continue
            src_red = got.get(_GAPFILL_PHYS[2][1][coll])
            if src_red is None:
                continue
            fillable = hole & (src_red > 0)
            n = int(fillable.sum())
            if n == 0:
                continue
            for name, codes in _GAPFILL_PHYS:
                sa = got.get(codes[coll])
                if sa is not None:
                    cur[name][fillable] = sa[fillable]
            sqa = got.get(_GAPFILL_QA[coll])
            if sqa is not None:
                cur_qa[fillable] = sqa[fillable]
            hole = hole & ~fillable
            filled_px += n
            used.append(f"{coll}@{cdate.strftime('%Y-%m-%d')}(+{n})")

        cov1 = 100.0 * (1.0 - hole.sum() / total)

        if filled_px > 0:
            for name, codes in _GAPFILL_PHYS:
                pf = prim_files[name]
                if not (same_grid[name] and os.path.exists(pf)):
                    continue
                with rasterio.open(pf) as s:
                    prof = s.profile
                with rasterio.open(pf, 'w', **prof) as d:
                    d.write(cur[name].astype(prof['dtype']), 1)
            if qa_same and os.path.exists(qa_file):
                with rasterio.open(qa_file) as s:
                    prof = s.profile
                with rasterio.open(qa_file, 'w', **prof) as d:
                    d.write(cur_qa.astype(prof['dtype']), 1)

        stats[ds] = {'primary': prim, 'coverage_before_pct': round(cov0, 2),
                     'coverage_after_pct': round(cov1, 2), 'filled_pixels': filled_px,
                     'sources': used}
        tail = ('<- ' + ', '.join(used)) if used else '(no fill needed/available)'
        print(f"  {ds} [{prim}]: {cov0:.1f}% -> {cov1:.1f}%  (+{filled_px:,} px) {tail}")

    try:
        with open(os.path.join(output_dir, "gapfill_report.json"), 'w') as f:
            json.dump(stats, f, indent=2)
    except Exception:
        pass
    return stats


# Chunk 3: Multi-Temporal Chip Creation (18 bands = 6 bands x 3 timesteps, 224x224)
# Handles mixed HLSS30/HLSL30 by resampling all bands to a common reference grid.
# STACKING ORDER: TIME-MAJOR (matches HF training data)
#   [BLUE_T1, GREEN_T1, RED_T1, NIR_T1, SWIR1_T1, SWIR2_T1,
#    BLUE_T2, GREEN_T2, ..., BLUE_T3, GREEN_T3, ..., SWIR2_T3]

def create_multitemporal_chips(selected_dates, all_merged_files, output_dir, collection_by_date=None):
    chunk_size = CHIP_SIZE
    # Build per-date band mappings to handle mixed HLSS30/HLSL30
    if collection_by_date is None:
        collection_by_date = {ds: 'HLSS30' for ds in selected_dates}
    # Standard band names the model expects (always 6 bands)
    req = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
    # Per-date: map standard names to actual file band codes
    bands_per_date = {}
    qa_band_per_date = {}
    for ds in selected_dates:
        coll = collection_by_date.get(ds, 'HLSS30')
        bm = get_band_mapping(coll)
        # For HLSL30, NIR_NARROW doesn't exist — use NIR_BROAD as substitute
        date_req = []
        for b in req:
            if b == "NIR_NARROW" and coll == "HLSL30":
                date_req.append(bm["NIR_BROAD"])  # B05 for Landsat
            else:
                date_req.append(bm[b])
        bands_per_date[ds] = date_req
        qa_band_per_date[ds] = bm["QA"]
    # Use first date's bands as reference for counting
    bands = bands_per_date[selected_dates[0]]
    qa_band = qa_band_per_date[selected_dates[0]]

    chunks_dir = os.path.join(output_dir, "model_chunks_multitemporal")
    masks_dir = os.path.join(output_dir, "chunk_masks_multitemporal")
    os.makedirs(chunks_dir, exist_ok=True); os.makedirs(masks_dir, exist_ok=True)
    bands_dir = os.path.join(output_dir, "individual_bands")

    # --- Find a reference raster and establish the common grid ---
    ref = None
    for ds in selected_dates:
        for b in bands_per_date[ds]:
            bf = os.path.join(bands_dir, f"HLS_merged_{ds}_{b}.tif")
            if os.path.exists(bf): ref = bf; break
        if ref: break
    if not ref: print("ERROR: No bands!"); return None, 0

    with rasterio.open(ref) as s: H, W, tr, crs = s.height, s.width, s.transform, s.crs
    tb = len(bands) * len(selected_dates)
    print(f"Reference grid: {W}x{H}, CRS={crs}")
    print(f"Chips: {chunk_size}x{chunk_size}, Bands/chip: {tb}")

    # --- Helper: read a band file aligned to the reference grid ---
    def read_aligned(filepath, ref_height, ref_width, ref_transform, ref_crs):
        """Read a raster file and align it to the reference grid.
        If dimensions match, read directly. Otherwise, reproject/resample to match."""
        with rasterio.open(filepath) as src:
            if src.height == ref_height and src.width == ref_width:
                return src.read(1)
            # Dimensions differ — reproject to reference grid
            aligned = np.zeros((ref_height, ref_width), dtype=src.dtypes[0])
            reproject(
                source=rasterio.band(src, 1),
                destination=aligned,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=rasterio.warp.Resampling.nearest
            )
            return aligned

    # --- Pre-read and align QA bands ---
    print("Aligning QA bands to reference grid...")
    qa_per_date = {}
    for ds in selected_dates:
        qf = os.path.join(bands_dir, f"HLS_merged_{ds}_{qa_band_per_date[ds]}.tif")
        if os.path.exists(qf):
            qa_per_date[ds] = read_aligned(qf, H, W, tr, crs)
        else:
            qa_per_date[ds] = np.zeros((H, W), dtype=np.uint8)

    # --- Pre-read and align ALL band data ---
    print("Aligning spectral bands to reference grid...")
    band_data = {}  # {(date_str, band_code): 2D array}
    for ds in selected_dates:
        coll = collection_by_date.get(ds, 'HLSS30')
        for b in bands_per_date[ds]:
            bf = os.path.join(bands_dir, f"HLS_merged_{ds}_{b}.tif")
            if os.path.exists(bf):
                band_data[(ds, b)] = read_aligned(bf, H, W, tr, crs)
                band_data[(ds, b)] = np.clip(band_data[(ds, b)].astype(np.float32), 0, None)
            else:
                band_data[(ds, b)] = np.full((H, W), 0.0001, dtype=np.float32)
        print(f"  {ds} [{coll}]: {len(bands_per_date[ds])} bands aligned")

    # --- Create chips ---
    nc, nr = (W+chunk_size-1)//chunk_size, (H+chunk_size-1)//chunk_size
    gm = {'selected_dates': selected_dates, 'original_width': W, 'original_height': H,
          'chunk_size': chunk_size, 'n_cols': nc, 'n_rows': nr, 'total_bands': tb,
          'band_order': req, 'collection_by_date': collection_by_date,
          'transform': list(tr), 'crs': str(crs), 'chunk_positions': {}}

    for row in tqdm(range(nr), desc="Creating chips"):
        for col in range(nc):
            xs, ys = col*chunk_size, row*chunk_size
            xe, ye = min(xs+chunk_size, W), min(ys+chunk_size, H)
            cw, ch = xe - xs, ye - ys  # actual chip width/height (may be < chunk_size at edges)
            cid = f"crop_r{row:03d}_c{col:03d}"
            cd = np.full((tb, chunk_size, chunk_size), 0.0001, dtype=np.float32)
            cm = np.zeros((chunk_size, chunk_size), dtype=np.uint8)
            cfs = []

            for ti, ds in enumerate(selected_dates):
                qa = qa_per_date[ds][ys:ye, xs:xe]
                nd = qa == 255
                cl = np.zeros_like(qa, dtype=bool); sh = np.zeros_like(qa, dtype=bool)
                vq = qa != 255
                if np.any(vq): cl[vq] = (qa[vq] & 2) != 0; sh[vq] = (qa[vq] & 8) != 0  # bit1=cloud, bit3=shadow
                cfs.append(float(np.mean(cl)))

                date_bands = bands_per_date[ds]
                for bi, b in enumerate(date_bands):
                    idx = ti * len(date_bands) + bi
                    bd = band_data[(ds, b)][ys:ye, xs:xe]
                    cd[idx, :ch, :cw] = bd
                    prob = cl | sh | nd | (bd == 0) | np.isnan(bd)
                    cd[idx, :ch, :cw][prob] = 0.0001

                mc = np.zeros((ch, cw), dtype=np.uint8)
                mc[nd] = 3; mc[sh] = 2; mc[cl] = 1
                cm[:ch, :cw] = np.maximum(cm[:ch, :cw], mc)

            ct = rasterio.transform.from_origin(tr[2]+xs*tr[0], tr[5]+ys*tr[4], tr[0], tr[4])
            cp = {'driver': 'GTiff', 'height': chunk_size, 'width': chunk_size,
                  'count': tb, 'dtype': 'float32', 'nodata': 0.0001, 'transform': ct, 'crs': crs}
            with rasterio.open(os.path.join(chunks_dir, f"chunk_{cid}.tif"), 'w', **cp) as d:
                for b in range(tb): d.write(cd[b], b+1)
            mp = cp.copy(); mp.update({'count': 1, 'dtype': 'uint8', 'nodata': None})
            with rasterio.open(os.path.join(masks_dir, f"mask_{cid}.tif"), 'w', **mp) as d:
                d.write(cm, 1)
            gm['chunk_positions'][cid] = {'row': row, 'col': col, 'x_start': xs, 'y_start': ys,
                                           'x_end': xe, 'y_end': ye, 'cloud_fractions': cfs}

    with open(os.path.join(output_dir, "grid_metadata_crop.json"), 'w') as f:
        json.dump(gm, f, indent=2)
    print(f"Created {len(gm['chunk_positions'])} chips ({tb} bands each)")
    return chunks_dir, len(gm['chunk_positions'])

print("Chunk 3 loaded: Multi-temporal chip creation (mixed collection support)")


# Chunk 4: Model Loading and Inference
# =============================================================================
# KEY FIXES (matching the validated step1/step2 diagnostic pipeline):
#   1. Use load_from_checkpoint() instead of manual constructor + load_state_dict
#      - This restores all hyperparameters exactly as during training
#   2. Normalization must match terratorch's Normalize behavior:
#      - Chips are TIME-MAJOR: [B_T1, G_T1, R_T1, N_T1, S1_T1, S2_T1, B_T2, ...]
#      - After reshape(6, 3, H, W), channel k contains flat bands [k*3, k*3+1, k*3+2]
#      - terratorch's Normalize applies DATA_MEAN[k] to ALL 3 frames of channel k
#      - So flat bands 0,1,2 all get BLUE_mean; 3,4,5 all get GREEN_mean; etc.
#      - norm_mean = [BLUE,BLUE,BLUE, GREEN,GREEN,GREEN, RED,RED,RED, ...]
#   3. Reshape: reshape(6, 3, H, W) directly — no transpose needed
# =============================================================================

def load_model():
    """Load model using load_from_checkpoint (matches working pipeline exactly)."""
    try:
        import terratorch  # Triggers decoder registry population (registers UNetDecoder)
        model = SemanticSegmentationTask.load_from_checkpoint(
            CHECKPOINT_PATH,
            model_factory="EncoderDecoderFactory",
            model_args=model_args,
        )
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        print(f"Model loaded on {device} | {model_args['backbone']} | {NUM_CLASSES} classes")
        return model
    except Exception as e:
        print(f"Error: {e}")
        import traceback; traceback.print_exc()
        return None

def process_chunks_for_crop(chunks_dir, output_dir, model):
    pred_dir = os.path.join(output_dir, "crop_predictions")
    vis_dir = os.path.join(output_dir, "crop_chunk_visualizations")
    os.makedirs(pred_dir, exist_ok=True); os.makedirs(vis_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(chunks_dir, "chunk_*.tif")))
    if not files: print("No chunks!"); return None

    device = next(model.parameters()).device
    stats = []

    # Normalization: must match terratorch's Normalize behavior
    # Chips are TIME-MAJOR: [B_T1, G_T1, R_T1, N_T1, S1_T1, S2_T1, B_T2, G_T2, ...]
    # After reshape(6, 3, H, W), channel k = flat bands [k*3, k*3+1, k*3+2]
    # terratorch applies DATA_MEAN[k] to all 3 frames of channel k
    # So: flat 0,1,2 → BLUE_mean; flat 3,4,5 → GREEN_mean; flat 6,7,8 → RED_mean; etc.
    nm = np.array([m for m in data_mean for _ in range(NUM_FRAMES)], dtype=np.float32)
    ns = np.array([s for s in data_std for _ in range(NUM_FRAMES)], dtype=np.float32)

    num_bands = len(BAND_NAMES)  # 6

    for cf in tqdm(files, desc="Inference"):
        cid = os.path.basename(cf).replace('chunk_', '').replace('.tif', '')
        try:
            with rasterio.open(cf) as src: data = src.read(); prof = src.profile.copy()
            H, W = data.shape[1], data.shape[2]
            normed = np.zeros_like(data, dtype=np.float32)
            for i in range(data.shape[0]): normed[i] = (data[i] - nm[i]) / ns[i]

            # Reshape: (18, H, W) → (6, 3, H, W) with C-order
            # With time-major data, this groups flat [0,1,2]→ch0, [3,4,5]→ch1, etc.
            # This matches exactly how terratorch processes the HF training data.
            normed_5d = normed.reshape(num_bands, NUM_FRAMES, H, W)  # (6, 3, H, W)
            t = torch.from_numpy(normed_5d).float().unsqueeze(0).to(device)  # (1, 6, 3, H, W)

            with torch.no_grad():
                out = model(t)
                probs = torch.softmax(out.output, dim=1)
                preds = torch.argmax(probs, dim=1).cpu().numpy()[0]
                maxp = probs.max(dim=1)[0].cpu().numpy()[0]

            pp = prof.copy(); pp.update({'count': 1, 'dtype': 'uint8', 'nodata': 255})
            with rasterio.open(os.path.join(pred_dir, f"crop_prediction_{cid}.tif"), 'w', **pp) as d:
                d.write(preds.astype(np.uint8), 1)
            pp2 = pp.copy(); pp2.update({'dtype': 'float32', 'nodata': np.nan})
            with rasterio.open(os.path.join(pred_dir, f"crop_probability_{cid}.tif"), 'w', **pp2) as d:
                d.write(maxp, 1)

            create_crop_chunk_vis(cf, preds, maxp, os.path.join(vis_dir, f"vis_{cid}.png"))

            uc, cc = np.unique(preds, return_counts=True)
            stats.append({'chunk_id': cid,
                'class_dist': {CROP_CLASSES.get(int(c), f'C{c}'): int(n) for c, n in zip(uc, cc)},
                'dominant': CROP_CLASSES.get(int(uc[np.argmax(cc)]), 'Unknown'),
                'confidence': float(np.mean(maxp))})
        except Exception as e:
            print(f"Error {cid}: {e}"); import traceback; traceback.print_exc()

    with open(os.path.join(output_dir, "crop_inference_stats.json"), 'w') as f:
        json.dump(stats, f, indent=2)

    if stats:
        doms = [s['dominant'] for s in stats]
        ud, dc = np.unique(doms, return_counts=True)
        plt.figure(figsize=(14, 6))
        plt.bar(ud, dc, color='forestgreen', alpha=0.8)
        plt.xlabel('Dominant Class'); plt.ylabel('Chips')
        plt.title('Dominant Crop Class per Chip'); plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'crop_class_summary.png'), dpi=150)
        plt.show(); plt.close()
    return stats

def create_crop_chunk_vis(chunk_file, pred, conf, out_file):
    try:
        with rasterio.open(chunk_file) as s:
            # Time-major: T1 bands are at indices 0-5 (B,G,R,NIR,SWIR1,SWIR2)
            # RGB = bands 3,2,1 (rasterio 1-indexed) = RED_T1, GREEN_T1, BLUE_T1
            rgb = np.zeros((3, s.height, s.width), dtype=np.uint8)
            for i, bi in enumerate([3, 2, 1]):
                d = s.read(bi); v = (d != 0.0001) & (d > 0)
                if np.any(v):
                    lo, hi = np.percentile(d[v], [2, 98])
                    if hi > lo: rgb[i] = np.clip((d-lo)/(hi-lo)*255, 0, 255).astype(np.uint8)
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        ax[0].imshow(rgb.transpose(1,2,0)); ax[0].set_title('RGB (T1)'); ax[0].axis('off')
        cm = plt.cm.get_cmap('tab20', NUM_CLASSES)
        im = ax[1].imshow(pred, cmap=cm, vmin=0, vmax=NUM_CLASSES-1)
        ax[1].set_title('Classification'); ax[1].axis('off')
        cb = plt.colorbar(im, ax=ax[1], shrink=0.8, ticks=range(NUM_CLASSES))
        cb.ax.set_yticklabels([CROP_CLASSES.get(i,'') for i in range(NUM_CLASSES)], fontsize=5)
        im2 = ax[2].imshow(conf, cmap='RdYlGn', vmin=0, vmax=1)
        ax[2].set_title('Confidence'); ax[2].axis('off')
        plt.colorbar(im2, ax=ax[2], shrink=0.8)
        plt.tight_layout(); plt.savefig(out_file, dpi=100, bbox_inches='tight'); plt.close()
    except: pass

print("Chunk 4 loaded: Model and inference (FIXED: load_from_checkpoint + correct normalization + reshape)")

# Chunk 5: Stitching, Export, Cleanup

def save_crop_png(tiff_file, out_path, title="Crop Classification"):
    try:
        with rasterio.open(tiff_file) as s: data = s.read(1)
        cc = ['#2ca02c','#006400','#FFD700','#8B4513','#00CED1','#808080','#0000FF',
              '#DAA520','#9370DB','#F5DEB3','#FF6347','#FF8C00','#C0C0C0']
        cmap = colors.ListedColormap(cc)
        norm = colors.BoundaryNorm(list(range(NUM_CLASSES+1)), cmap.N)
        fig, ax = plt.subplots(figsize=(14, 12))
        ax.imshow(np.ma.masked_where(data==255, data), cmap=cmap, norm=norm)
        ax.set_title(title, fontsize=16, fontweight='bold'); ax.axis('off')
        ax.legend(handles=[mpatches.Patch(color=cc[i], label=f"{i}: {CROP_CLASSES.get(i,'')}") for i in range(NUM_CLASSES)],
                  loc='upper right', bbox_to_anchor=(1.25, 1), fontsize=9, title='Classes')
        vp = data[data != 255]
        if len(vp) > 0:
            u, c = np.unique(vp, return_counts=True); tot = c.sum()
            txt = 'Top:\n' + ''.join(f"  {CROP_CLASSES.get(int(cl),'')}: {cn/tot*100:.1f}%\n"
                                      for cl, cn in sorted(zip(u, c), key=lambda x: -x[1])[:5])
            ax.text(0.02, 0.02, txt, transform=ax.transAxes,
                    bbox=dict(boxstyle='round', fc='white', alpha=0.8), va='bottom', fontsize=9)
        plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches='tight'); plt.close()
    except Exception as e: print(f"PNG err: {e}")

def stitch_crop_predictions(output_dir):
    with open(os.path.join(output_dir, 'grid_metadata_crop.json')) as f: gm = json.load(f)
    W, H = gm['original_width'], gm['original_height']
    tr, crs = rasterio.Affine(*gm['transform']), gm['crs']
    sd = gm['selected_dates']

    crop_arr = np.full((H, W), 255, dtype=np.uint8)
    prob_arr = np.full((H, W), np.nan, dtype=np.float32)
    mask_arr = np.zeros((H, W), dtype=np.uint8)

    pd_dir = os.path.join(output_dir, 'crop_predictions')
    mk_dir = os.path.join(output_dir, 'chunk_masks_multitemporal')
    ch_dir = os.path.join(output_dir, 'model_chunks_multitemporal')

    for cid, p in tqdm(gm['chunk_positions'].items(), desc='Stitching'):
        xs, ys, xe, ye = p['x_start'], p['y_start'], p['x_end'], p['y_end']
        for pfx, arr in [('crop_prediction_', crop_arr), ('crop_probability_', prob_arr)]:
            f = os.path.join(pd_dir, f"{pfx}{cid}.tif")
            if os.path.exists(f):
                with rasterio.open(f) as s: arr[ys:ye, xs:xe] = s.read(1)[:ye-ys, :xe-xs]
        mf = os.path.join(mk_dir, f"mask_{cid}.tif")
        if os.path.exists(mf):
            with rasterio.open(mf) as s: mask_arr[ys:ye, xs:xe] = s.read(1)[:ye-ys, :xe-xs]

    st_dir = os.path.join(output_dir, 'stitched_predictions')
    fn_dir = os.path.join(output_dir, 'final_products')
    os.makedirs(st_dir, exist_ok=True); os.makedirs(fn_dir, exist_ok=True)
    prof = {'driver': 'GTiff', 'height': H, 'width': W, 'count': 1, 'transform': tr, 'crs': crs}

    uf = os.path.join(st_dir, 'crop_prediction_stitched.tif')
    with rasterio.open(uf, 'w', **{**prof, 'dtype': 'uint8', 'nodata': 255}) as d: d.write(crop_arr, 1)
    save_crop_png(uf, os.path.join(st_dir, 'crop_prediction_stitched.png'), 'Crop (Unmasked)')

    mc = crop_arr.copy(); mc[mask_arr > 0] = 255
    cf = os.path.join(fn_dir, 'crop_classification.tif')
    with rasterio.open(cf, 'w', **{**prof, 'dtype': 'uint8', 'nodata': 255}) as d: d.write(mc, 1)
    save_crop_png(cf, os.path.join(fn_dir, 'crop_classification.png'), 'Crop (Quality Masked)')

    mkf = os.path.join(fn_dir, 'mask_layer.tif')
    with rasterio.open(mkf, 'w', **{**prof, 'dtype': 'uint8'}) as d: d.write(mask_arr, 1)

    pf = None
    if not np.all(np.isnan(prob_arr)):
        pf = os.path.join(fn_dir, 'crop_confidence.tif')
        with rasterio.open(pf, 'w', **{**prof, 'dtype': 'float32', 'nodata': np.nan}) as d: d.write(prob_arr, 1)

    pk, ph = MODEL_BENCHMARK['pixel_area_km2'], MODEL_BENCHMARK['pixel_area_ha']
    tp = int(crop_arr.size); vm = mc != 255; vp = int(np.sum(vm))
    cp = int(np.sum(mask_arr==1)); sp = int(np.sum(mask_arr==2)); ndp = int(np.sum(mask_arr==3))
    cs = {}
    vd = mc[vm]
    for ci in range(NUM_CLASSES):
        n = int(np.sum(vd==ci)); pct = (n/vp*100) if vp > 0 else 0
        cs[CROP_CLASSES.get(ci, f'C{ci}')] = {'class_id': ci, 'pixels': n,
            'percentage': round(pct, 2), 'area_km2': round(n*pk, 2), 'area_ha': round(n*ph, 2)}

    summary = {'selected_dates': sd, 'resolution_m': 30,
        'pixels': {'total': tp, 'valid': vp, 'cloud': cp, 'shadow': sp, 'nodata': ndp,
                   'total_masked': cp+sp+ndp},
        'area_km2': {'total': round(tp*pk,2), 'valid': round(vp*pk,2),
                     'cloud': round(cp*pk,2), 'shadow': round(sp*pk,2)},
        'area_ha': {'total': round(tp*ph,2), 'valid': round(vp*ph,2)},
        'percentages': {'valid_data': round(vp/tp*100,2) if tp>0 else 0,
                        'cloud': round(cp/tp*100,2), 'shadow': round(sp/tp*100,2)},
        'class_statistics': cs}
    with open(os.path.join(fn_dir, 'crop_summary.json'), 'w') as f: json.dump(summary, f, indent=2)

    print("Cleaning up...")
    for cid in gm['chunk_positions']:
        for pfx in ['crop_prediction_', 'crop_probability_']:
            f = os.path.join(pd_dir, f"{pfx}{cid}.tif")
            if os.path.exists(f): os.remove(f)
    for d in [ch_dir, mk_dir, os.path.join(output_dir, 'crop_chunk_visualizations')]:
        if os.path.exists(d): shutil.rmtree(d); print(f"  Removed {os.path.basename(d)}")
    if os.path.exists(pd_dir) and not os.listdir(pd_dir): os.rmdir(pd_dir)

    return cf, uf, mkf, pf, summary

print("Chunk 5 loaded: Stitching & export")

# Chunk 6: Comprehensive 8-Panel Visualization

def create_comprehensive_vis(crop_file, unmasked_file, mask_file, prob_file, sel_dates, output_dir, summary):
    print("\nCreating visualization...")
    cc = ['#2ca02c','#006400','#FFD700','#8B4513','#00CED1','#808080','#0000FF',
          '#DAA520','#9370DB','#F5DEB3','#FF6347','#FF8C00','#C0C0C0']
    cmap = colors.ListedColormap(cc)
    norm = colors.BoundaryNorm(list(range(NUM_CLASSES+1)), cmap.N)
    fig, ax = plt.subplots(2, 4, figsize=(28, 14))
    bd = os.path.join(output_dir, 'individual_bands')

    def d2d(s):
        return datetime.datetime(int(s[:4]),1,1)+datetime.timedelta(days=int(s[4:])-1)

    for i, (ds, lb) in enumerate(zip(sel_dates, ['Early','Mid','Late'])):
        rf = os.path.join(bd, f"HLS_RGB_{ds}.tif")
        if os.path.exists(rf):
            with rasterio.open(rf) as s: ax[0,i].imshow(s.read().transpose(1,2,0))
        else: ax[0,i].text(0.5,0.5,'N/A',ha='center',va='center',fontsize=14)
        ax[0,i].set_title(f'RGB - {lb}\n{d2d(ds).strftime("%Y-%m-%d")}', fontsize=12, fontweight='bold')
        ax[0,i].axis('off')

    with rasterio.open(mask_file) as s: md = s.read(1)
    ax[0,3].imshow(md, cmap=colors.ListedColormap(['white','red','orange','gray']), vmin=0, vmax=3)
    ax[0,3].set_title('Quality Mask', fontsize=12, fontweight='bold'); ax[0,3].axis('off')
    ax[0,3].legend(handles=[mpatches.Patch(color=c,label=l) for c,l in
        zip(['white','red','orange','gray'],['Clear','Cloud','Shadow','NoData'])], loc='lower right', fontsize=8)

    with rasterio.open(unmasked_file) as s: ax[1,0].imshow(np.ma.masked_where(s.read(1)==255,s.read(1)), cmap=cmap, norm=norm)
    ax[1,0].set_title('Unmasked', fontsize=12, fontweight='bold'); ax[1,0].axis('off')
    with rasterio.open(crop_file) as s: ax[1,1].imshow(np.ma.masked_where(s.read(1)==255,s.read(1)), cmap=cmap, norm=norm)
    ax[1,1].set_title('Quality Masked', fontsize=12, fontweight='bold'); ax[1,1].axis('off')

    if prob_file and os.path.exists(prob_file):
        with rasterio.open(prob_file) as s: pd2 = s.read(1)
        im = ax[1,2].imshow(pd2, cmap='RdYlGn', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax[1,2], shrink=0.8)
        ax[1,2].text(0.02,0.98,f'Mean: {np.nanmean(pd2):.3f}', transform=ax[1,2].transAxes,
                     va='top', bbox=dict(boxstyle='round', fc='white'))
    else: ax[1,2].text(0.5,0.5,'N/A',ha='center',va='center')
    ax[1,2].set_title('Confidence', fontsize=12, fontweight='bold'); ax[1,2].axis('off')

    ax[1,3].axis('off'); ax[1,3].set_title('Summary', fontsize=12, fontweight='bold')
    cs = summary.get('class_statistics', {})
    lines = [f"Area: {summary['area_km2']['total']:.1f} km\u00b2",
             f"Valid: {summary['percentages']['valid_data']:.1f}%",
             f"Cloud: {summary['percentages']['cloud']:.1f}%", '']
    for cn, st in sorted(cs.items(), key=lambda x: -x[1]['percentage']):
        if st['percentage'] > 0.1: lines.append(f"{cn}: {st['percentage']:.1f}% ({st['area_ha']:.0f}ha)")
    ax[1,3].text(0.05,0.95,'\n'.join(lines), transform=ax[1,3].transAxes, va='top',
                 fontsize=9, family='monospace', bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.9))

    fig.legend(handles=[mpatches.Patch(color=cc[i], label=CROP_CLASSES.get(i,'')) for i in range(NUM_CLASSES)],
               loc='lower center', ncol=7, fontsize=9, bbox_to_anchor=(0.5,-0.02))
    plt.suptitle(f'Crop Pipeline | {MODEL_BENCHMARK["name"]}\n'
                 f'{sel_dates[0]} / {sel_dates[1]} / {sel_dates[2]}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, 'crop_comprehensive_visualization.png')
    plt.savefig(out, dpi=300, bbox_inches='tight'); plt.show(); plt.close()
    print(f"Saved: {os.path.basename(out)}")
    return out

print("Chunk 6 loaded: Visualization")

# Chunk 7c: Main Pipeline Execution (supports both date modes)

def format_time(s):
    if s<60: return f"{s:.1f}s"
    elif s<3600: return f"{s/60:.1f}min"
    else: return f"{s/3600:.1f}hr"

def run_crop_pipeline(bbox, start_date, end_date, date_mode='range', specific_dates=None, collection='HLSS30', gapfill=True):
    """Run the full crop classification pipeline.
    
    Args:
        bbox: bounding box
        start_date, end_date: date range (used in 'range' mode, or as search bounds in 'specific' mode)
        date_mode: 'range' (auto-select 3 best dates) or 'specific' (user provides 3 dates)
        specific_dates: list of 3 datetime objects (only used when date_mode='specific')
        collection: 'HLSS30' or 'HLSL30' (only used in 'range' mode; ignored in 'specific' mode
                     where collection is auto-selected per date)
    """
    t0 = time.time(); T = {}
    print("\n" + "="*60 + "\nCROP CLASSIFICATION PIPELINE\n" + "="*60)
    if date_mode == 'specific' and specific_dates:
        print(f"Date Mode: SPECIFIC DATES (auto-select HLSS30/HLSL30 per date)")
        for i, d in enumerate(specific_dates):
            print(f"  {['Early (T1)','Mid   (T2)','Late  (T3)'][i]}: {d.strftime('%Y-%m-%d')}")
    else:
        print(f"Date Mode: DATE RANGE | Collection: {collection}")
        print(f"  Range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

    # Phase 1: Query + Date Selection
    print("\n--- Phase 1: Query + Date Selection ---")
    t1 = time.time()

    collection_by_date = None  # will be set per-date in specific mode

    if date_mode == 'specific' and specific_dates:
        # Mode 2: User provided 3 specific dates — auto-select collection per date
        dl_urls, by_date, sel_dates, collection_by_date = query_hls_specific_dates(
            bbox, specific_dates)
    else:
        # Mode 1: Auto-select from date range (single collection)
        dl_urls, by_date, sel_dates = query_hls_with_filtering(
            bbox, start_date, end_date, collection, cloud_threshold=15, spatial_threshold=50)
        # Uniform collection for all dates in range mode
        if sel_dates:
            collection_by_date = {ds: collection for ds in sel_dates}

    if not dl_urls:
        print("ERROR: No data found!"); return None
    T['query_filter'] = time.time()-t1

    # Phase 2: Download (per-date collection)
    print("\n--- Phase 2: Download & Merge ---")
    t2 = time.time()
    all_mf = {}
    for i, ds in enumerate(sel_dates):
        lb = ['Early','Mid','Late'][i]
        coll_ds = collection_by_date.get(ds, 'HLSS30')
        print(f"\n{'='*40}\n{lb}: {ds} ({i+1}/3) [{coll_ds}]\n{'='*40}")
        di = by_date.get(ds, [])
        if di: all_mf[ds] = download_and_merge_bands(ds, di, dl_urls, session, output_dir, coll_ds, bbox)
    T['download'] = time.time()-t2

    # Phase 2.4: Coverage gap-fill (cross-collection + adjacent dates)
    if date_mode == 'specific' and gapfill:
        try:
            gapfill_frames(sel_dates, collection_by_date, bbox, output_dir, session)
        except Exception as _gf_e:
            print(f'  Gap-fill skipped due to error: {_gf_e}')

    # Phase 2.5: BB Coverage Check (RED=B04 is same in both collections)
    print("\n--- Phase 2.5: Bounding Box Coverage Check ---")
    t_cov = time.time()
    coverage_report = check_bbox_coverage(sel_dates, output_dir, bbox, collection_by_date.get(sel_dates[0], 'HLSS30'), min_coverage_pct=70.0)
    T['coverage_check'] = time.time()-t_cov

    # Phase 3: Chips (collection-aware per date)
    print("\n--- Phase 3: Multi-Temporal Chips ---")
    t3 = time.time()
    ch_dir, nch = create_multitemporal_chips(sel_dates, all_mf, output_dir, collection_by_date)
    T['chipping'] = time.time()-t3

    # Phase 4: Inference
    print("\n--- Phase 4: Model & Inference ---")
    t4 = time.time()
    model = load_model()
    if not model: print("ERROR: Model!"); return None
    T['model_load'] = time.time()-t4
    t5 = time.time()
    stats = process_chunks_for_crop(ch_dir, output_dir, model)
    T['inference'] = time.time()-t5

    # Phase 5: Stitch
    print("\n--- Phase 5: Stitching ---")
    t6 = time.time()
    cf, uf, mkf, pf, summary = stitch_crop_predictions(output_dir)
    T['stitching'] = time.time()-t6

    # Phase 6: Visualization
    print("\n--- Phase 6: Visualization ---")
    t7 = time.time()
    vf = create_comprehensive_vis(cf, uf, mkf, pf, sel_dates, output_dir, summary)
    T['visualization'] = time.time()-t7
    T['total'] = time.time()-t0

    results = {'crop_file': cf, 'crop_unmasked_file': uf, 'mask_file': mkf,
               'prob_file': pf, 'summary': summary, 'selected_dates': sel_dates,
               'collection_by_date': collection_by_date, 'visualization': vf,
               'crop_stats': stats, 'date_mode': date_mode, 'coverage_report': coverage_report}

    with open(os.path.join(output_dir, 'pipeline_results_summary.json'), 'w') as f:
        json.dump({'model': MODEL_BENCHMARK['name'],
                   'collection_by_date': collection_by_date,
                   'date_mode': date_mode, 'dates': sel_dates, 'chunks': nch,
                   'coverage': coverage_report,
                   'timings': {k: round(v,2) for k,v in T.items()}, 'summary': summary}, f, indent=2)
    with open(os.path.join(output_dir, 'pipeline_timings.json'), 'w') as f:
        json.dump({k: round(v,2) for k,v in T.items()}, f, indent=2)

    print("\n" + "="*60 + "\nTIMING SUMMARY\n" + "="*60)
    for lb, k in [('Query+Filter','query_filter'),('Download','download'),
                  ('Coverage Check','coverage_check'),('Chipping','chipping'),
                  ('Model Load','model_load'),('Inference','inference'),
                  ('Stitching','stitching'),('Visualization','visualization')]:
        print(f"  {lb:<20s} {format_time(T[k])}")
    print(f"  {'─'*30}\n  {'TOTAL':<20s} {format_time(T['total'])}")
    print("\n" + "="*60 + "\nPIPELINE COMPLETE\n" + "="*60)
    print(f"Output: {output_dir}")
    return results


# ======================= END-TO-END DRIVER (do not edit) =====================
import datetime as _dt
import subprocess as _sp
output_dir = os.path.join(CONFIG["output_base"], CONFIG["event_name"])
os.makedirs(output_dir, exist_ok=True)
_c = CONFIG["bbox"]
bbox = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[
          [_c[0], _c[1]], [_c[2], _c[1]], [_c[2], _c[3]], [_c[0], _c[3]], [_c[0], _c[1]]]]}}]}
with open(os.path.join(output_dir, "bbox.geojson"), "w") as f:
    json.dump(bbox, f)
specific_dates = [_dt.datetime.strptime(_d, "%Y-%m-%d") for _d in CONFIG["dates"]]
start_date, end_date = specific_dates[0], specific_dates[2]
print("\n" + "=" * 70)
print("END-TO-END RUN  event =", CONFIG["event_name"])
print("  output_dir:", output_dir)
print("  bbox [W,S,E,N]:", _c)
print("  dates:", [d.strftime("%Y-%m-%d") for d in specific_dates])
print("  ref_year:", CONFIG["ref_year"], "| region:", CONFIG["region"])
print("=" * 70)
results = run_crop_pipeline(bbox, start_date, end_date,
                            date_mode="specific", specific_dates=specific_dates)
print("\nINFERENCE DONE. selected_dates =",
      results.get("selected_dates") if results else None)

if results is not None and CONFIG.get("run_validation", True):
    _cmd = ("source ~/anaconda3/etc/profile.d/conda.sh && conda activate r2o && "
            "python /path/to/r2o/r2o_crop/validate_auto.py "
            f"'{output_dir}' --source auto --ref-year {CONFIG['ref_year']} "
            f"--region {CONFIG['region']}")
    print("\n" + "=" * 70)
    print("VALIDATION (env r2o, auto-dispatch by country)")
    print("=" * 70)
    _rc = _sp.run(["bash", "-lc", _cmd]).returncode
    print(f"\nValidation exit code: {_rc}")
elif results is None:
    print("Pipeline failed; skipping validation.")
else:
    print("run_validation=False; inference only.")
