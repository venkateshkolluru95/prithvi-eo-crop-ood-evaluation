#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# chunk8_refs_extra.py
#
# Additional reference-dataset validators for the Prithvi crop OOD evaluation,
# built to plug into the SAME engine as CDL/AAFC/EUCROPMAP/CLMS so that output
# files, metrics and plots are byte-for-byte consistent with the US events.
#
#   * MapBiomas  (Brazil / South America)  -- implemented here
#   * WorldCereal (global, 2021)           -- TODO (next reference)
#
# Reuses, unchanged, from crop_validation_core.py:
#   reclassify_reference, clip_reference_to_prediction, compute_validation_metrics,
#   plot_validation, plot_spatial_agreement, export_validation_results,
#   _run_dual_approach_validation, print_validation_report,
#   print_top_misclassifications, _get_validation_year, _extract_bbox_coords,
#   CROP_CLASSES.
#
# Methodology: shared-label-space "exclude" method (Prithvi_crop_RSE_plan.md
# §10.4). We restrict the denominator to REFERENCE pixels the reference can
# adjudicate; we NEVER mask the model's predictions. A model prediction of a
# class MapBiomas cannot represent (e.g. Corn) over an unambiguous reference
# pixel (e.g. Soybean) is a genuine error and counts against that class's recall
# -- this falls out automatically from compute_validation_metrics(), which keys
# the confusion matrix on the union of reference and predicted classes.
#
# Usage (CLI, run in an env with earthengine-api, e.g. conda env `r2o`):
#   python chunk8_refs_extra.py <event_folder> [--year 2024] [--collection 10.1]
#
# Usage (import):
#   import chunk8_refs_extra as rx
#   rx.validate_event("/path/to/crop_pipeline_output_xxx")          # auto year
#   rx.run_mapbiomas_validation(results, bbox, output_dir, year=2024)
# ---------------------------------------------------------------------------
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import rasterio

# Generic engine + existing validators (must be importable: same dir on sys.path)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crop_validation_core as core
from crop_validation_core import (
    CROP_CLASSES,
    reclassify_reference,
    clip_reference_to_prediction,
    compute_validation_metrics,
    print_validation_report,
    print_top_misclassifications,
    plot_validation,
    plot_spatial_agreement,
    export_validation_results,
    _run_dual_approach_validation,
    _extract_bbox_coords,
    _get_validation_year,
)

# ===========================================================================
# MapBiomas (Brazil) -- Google Earth Engine
# ===========================================================================
#
# MapBiomas Brazil Collection 10 / 10.1, annual, 30 m, Landsat-derived, single
# band "classification", native EPSG:4326. Per-year images live in the image
# collection:  projects/mapbiomas-public/assets/brazil/lulc/v1
#   collection_10_<year>_v1     (Collection 10)
#   collection_10_1_<year>_v1   (Collection 10.1 -- corrected minor release)
# We default to 10.1 (latest); switch with --collection 10.
#
# VERIFIED 2026-06-26 from HPC (conda env r2o): both 2024 images exist, single
# uint8 band "classification", CRS EPSG:4326, nominal scale 30 m, nodata 0.
MAPBIOMAS_COLLECTION_BASE = "projects/mapbiomas-public/assets/brazil/lulc/v1"

# ===========================================================================
# MapBiomas network registry  (from the official MapBiomas User Toolkit v1.35)
# ===========================================================================
# Every network is a SINGLE multi-band GEE image with bands classification_<year>
# (EPSG:4326, 30 m). "years" = (min, max) coverage. Latest public collection per
# network as of 2026-06; bump the asset/years here when a new collection lands.
# VERIFIED on GEE (env r2o): brazil/bolivia -> 2024, ecuador -> 2023.
MAPBIOMAS_NETWORKS = {
    "brazil":    {"asset": "projects/mapbiomas-public/assets/brazil/lulc/collection10_1/mapbiomas_brazil_collection10_1_coverage_v1", "years": (1985, 2024), "collection": "10.1", "crop_catchall_policy": "to_other"},
    "amazon":    {"asset": "projects/mapbiomas-public/assets/amazon/lulc/collection6/mapbiomas_collection60_integration_v1",          "years": (1985, 2023), "collection": "6.0"},
    "bolivia":   {"asset": "projects/mapbiomas-public/assets/bolivia/lulc/collection3/mapbiomas_bolivia_collection3_integration_v1",  "years": (1985, 2024), "collection": "3.0", "crop_catchall_policy": "to_other"},
    "ecuador":   {"asset": "projects/mapbiomas-public/assets/ecuador/collection2/mapbiomas_ecuador_collection2_integration_v1",       "years": (1985, 2023), "collection": "2.0"},
    "peru":      {"asset": "projects/mapbiomas-public/assets/peru/collection3/mapbiomas_peru_collection3_integration_v1",             "years": (1985, 2024), "collection": "3.0"},
    "colombia":  {"asset": "projects/mapbiomas-public/assets/colombia/collection2/mapbiomas_colombia_collection2_integration_v1",     "years": (1985, 2023), "collection": "2.0"},
    "venezuela": {"asset": "projects/mapbiomas-public/assets/venezuela/collection2/mapbiomas_venezuela_collection2_integration_v1",   "years": (1985, 2023), "collection": "2.0"},
    "uruguay":   {"asset": "projects/mapbiomas-public/assets/uruguay/collection2/mapbiomas_uruguay_collection2_integration_v1",       "years": (1985, 2023), "collection": "2.0"},
    "paraguay":  {"asset": "projects/mapbiomas-public/assets/paraguay/collection2/mapbiomas_paraguay_collection2_integration_v1",     "years": (1985, 2023), "collection": "2.0"},
    "chile":     {"asset": "projects/mapbiomas-public/assets/chile/collection1/mapbiomas_chile_collection1_integration_v1",           "years": (2000, 2022), "collection": "1.0"},
    "argentina": {"source": "gcs_cog", "gcs_url": "https://storage.googleapis.com/mapbiomas-public/initiatives/argentina/collection-2/coverage/argentina_coverage_{year}.tif", "years": (1985, 2024), "collection": "2.0"},  # collection-2 not on public GEE; served as per-year COGs on GCS
    "chaco":     {"asset": "projects/mapbiomas-public/assets/chaco/lulc/collection5/mapbiomas_chaco_collection5_integration_v2",      "years": (1985, 2023), "collection": "5.0"},
    "pampa":     {"asset": "projects/mapbiomas-public/assets/pampa/collection4/mapbiomas_pampa_collection4_integration_v1",           "years": (1985, 2023), "collection": "4.0"},
    "indonesia": {"asset": "projects/mapbiomas-indonesia/public/collection2/mapbiomas_indonesia_collection2_integration_v1",         "years": (2000, 2022), "collection": "2.0"},
}


def resolve_network_asset(region, year):
    """Return (asset_id, band_name, collection_label) for a network + year.
    Raises ValueError if the network is unknown or the year is out of coverage."""
    net = MAPBIOMAS_NETWORKS.get(region)
    if net is None:
        raise ValueError(f"Unknown MapBiomas network '{region}'. "
                         f"Known: {sorted(MAPBIOMAS_NETWORKS)}")
    y0, y1 = net["years"]
    if not (y0 <= int(year) <= y1):
        raise ValueError(
            f"MapBiomas '{region}' (collection {net['collection']}) covers "
            f"{y0}-{y1}; requested year {year} is unavailable. Use a year in range "
            f"or wait for a newer collection (update MAPBIOMAS_NETWORKS).")
    if net.get("source") == "gcs_cog":   # per-year COG on public GCS (e.g. Argentina c2)
        return net["gcs_url"].format(year=int(year)), f"GCS-COG {year}", net["collection"]
    return net["asset"], f"classification_{int(year)}", net["collection"]


def mapbiomas_asset_id(year, collection="10.1", region="brazil"):
    """Back-compat shim: resolve the asset id for a region+year (collection arg
    kept for the Brazil call sites; the registry holds the canonical collection)."""
    try:
        asset, _band, _coll = resolve_network_asset(region, year)
        return asset
    except Exception:
        return MAPBIOMAS_NETWORKS.get(region, {}).get("asset", "")


# --- Reclass tables (MapBiomas legend code -> model 13-class) -------------
# Source: Prithvi_crop_RSE_plan.md §10.5 + MapBiomas Collection 10 legend,
# cross-checked against codes actually present in the Porto Alegre AOI.
#
# The 8 reference-adjudicable model classes for MapBiomas are:
#   0 Natural Vegetation, 1 Forest, 3 Soybeans, 4 Wetlands,
#   5 Developed/Barren, 6 Open Water, 10 Cotton, 12 Other.
# Model classes with NO MapBiomas equivalent -- Corn(2), Winter Wheat(7),
# Alfalfa(8), Fallow(9), Sorghum(11) -- are NOT validatable here (they can only
# appear as prediction-only columns, i.e. genuine errors against an adjudicable
# reference class; they never get a reference-supported recall/F1).
#
# CAVEATS recorded in the run summary:
#   * Code 9 = MapBiomas "Forest Plantation" (silviculture / eucalyptus-pine),
#     mapped to Other(12) per plan §10.5. NOTE the collision of *numbers*: this
#     is MapBiomas legend code 9, NOT model class 9 (Fallow). In Rio Grande do
#     Sul this class is large (~14% of the Porto Alegre AOI); since the model
#     has no silviculture class it tends to predict Forest(1) there, scoring as
#     error. Reported as a documented reference limitation, not a model fault.
#   * Cotton(62) reliability is low in MapBiomas -- flagged.
#   * Double-crop (2nd-season) maize is structurally invisible in MapBiomas
#     (absorbed into Soybean/Pasture); a correct model "Corn" over such a pixel
#     scores as error. The Brazil event's real value = Soybean + land-cover.
# Base map EXCLUDES the silviculture code (9) -- added separately because its
# target is configurable (see SILVICULTURE_* below) -- and EXCLUDES the ambiguous
# catch-alls (41, 21), which are added only for the "merge" approach.
# UNIFIED across all MapBiomas networks (master className legend from the toolkit).
# Shared codes only; country-specific codes NOT listed here (e.g. Bolivia 72) fall
# through to 255 = excluded, and are REPORTED with their pixel fraction so they can
# be verified against that country's legend PDF. Under the EXCLUDE method this keeps
# soybean(39)/cotton(62) metrics valid regardless (unmapped ref pixels are dropped).
MAPBIOMAS_BASE_MAP = {
    # --- Forest (1) ---
    1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 49: 1,  # Forest, Natural Forest, Formation, Savanna, Mangrove, Floodable, Wooded Sandbank
    # --- Wetlands (4) ---
    11: 4, 32: 4,                       # Wetland, Salt/Hypersaline tidal flat (Apicum)
    # --- Natural Vegetation (0) ---
    10: 0, 12: 0, 13: 0, 50: 0, 15: 0, 63: 0,   # NonForest Nat, Grassland, Other NonForest, Herb Sandbank, Pasture, Steppe
    42: 0, 43: 0, 44: 0, 45: 0,         # Chaco: pastizal abierto/cerrado/disperso, leñosas dispersas (natural)
    66: 0, 81: 0, 82: 0,                # Bolivia C3: Scrubland, Andean grassland/shrub, Flooded Andean grass/shrub
    77: 0, 73: 0,                       # Argentina C2: Open shrublands, Peatlands (63 Shrub/herb mosaic already -> 0)
    # --- Developed / Barren (5) ---
    22: 5, 29: 5, 23: 5, 24: 5, 30: 5, 25: 5, 68: 5,  # NonVeg, Rocky Outcrop, Beach/Dune, Urban, Mining, Other NonVeg, Other nat non-veg
    61: 5,                              # Bolivia/Chile: Salt flat (Salares)
    # --- Soybeans (3)  <-- HEADLINE OOD CROP TEST ---
    39: 3,
    # --- Cotton (10)  (low MapBiomas reliability) ---
    62: 10,
    # --- Open Water (6) ---
    26: 6, 33: 6, 31: 6, 34: 6, 37: 6, 38: 6,   # Water, River/Lake/Ocean, Aquaculture, Glacier, Artificial, Reservoir
    # --- Other (12): specific mapped crops/plantations (NOT silviculture; configurable below) ---
    20: 12, 40: 12, 46: 12, 47: 12, 35: 12, 48: 12, 36: 12, 57: 12, 58: 12,  # Sugarcane, Rice, Coffee, Citrus, Palm, OtherPerennial, Perennial, Chaco cultivo simple/multiple
    72: 12,   # Bolivia C3: "Other crops" -- adjudicable crop catch-all (~51% of Santa Cruz soy AOI); map to Other, do NOT exclude
}

# --- Silviculture handling: CONFIGURABLE ----------------------------------
# MapBiomas code 9 = Forest Plantation (eucalyptus/pine). The model's Forest
# class is tree-canopy LAND COVER with no natural-vs-plantation distinction, so
# labeling silviculture as Forest is land-cover-correct, NOT a crop-type error;
# mapping it to Other penalizes a distinction the model was never trained to make.
#   canonical (DEFAULT): code 9 -> Forest(1)
#   silv_as_other (sensitivity): code 9 -> Other(12)
# NOTE: this is MapBiomas legend code 9, NOT model class 9 (Fallow/Idle).
SILVICULTURE_CODE = 9
SILVICULTURE_VARIANTS = {"canonical": 1, "silv_as_other": 12}
DEFAULT_SILVICULTURE_TARGET = 1   # Forest -- canonical

# Two kinds of crop catch-all:
#  MOSAIC_CODES        -- genuinely mixed ag+pasture / mosaic-of-crops: ALWAYS excluded
#                         (e.g. Brazil's 21 Mosaic Ag+Pasture, 41 Mosaic of Crops).
#  GENERIC_CROPLAND_CODES -- generic farming/agriculture/temporary-crops with NO per-crop
#                         breakout (14 Farming, 18 Agriculture, 19 Temporary Crops).
# Per-network crop_catchall_policy decides GENERIC_CROPLAND_CODES:
#   "to_other" -> the collection DOES break out the main crop(s) (Brazil soy39/cotton62...,
#                 Bolivia soy39 + 72 'Other crops'); a residual generic crop class is mapped
#                 to Other(12). [Bolivia's residual 72 is already a specific code in the base.]
#   "exclude"  -> the collection lumps ALL cropland into one generic class with no per-crop
#                 breakout (Argentina 19; land-cover-only Peru/Colombia/etc.); that generic
#                 cropland is ambiguous -> EXCLUDED from the denominator (never Other).
# Mosaics are excluded under BOTH policies. (Merge approach folds everything -> Other.)
MOSAIC_CODES = {21, 41}
GENERIC_CROPLAND_CODES = {14, 18, 19}
MAPBIOMAS_AMBIGUOUS = MOSAIC_CODES | GENERIC_CROPLAND_CODES   # union: for reporting / known-set


def build_mapbiomas_map(silviculture_target=DEFAULT_SILVICULTURE_TARGET,
                        include_ambiguous=False, crop_catchall_policy="exclude"):
    """Build a MapBiomas-code -> model-class reclass dict.

    silviculture_target : model class for MapBiomas code 9 (Forest Plantation);
                          1 = Forest (canonical), 12 = Other (sensitivity).
    include_ambiguous   : merge -> fold ALL catch-alls into Other(12);
                          exclude (default) -> leave them unmapped (-> 255), except as
                          governed by crop_catchall_policy below.
    crop_catchall_policy: 'to_other' -> generic cropland (14/18/19) -> Other(12);
                          'exclude'  -> generic cropland excluded. Mosaics always excluded.
    """
    m = dict(MAPBIOMAS_BASE_MAP)
    m[SILVICULTURE_CODE] = silviculture_target
    if include_ambiguous:                       # merge approach: everything -> Other
        for code in MAPBIOMAS_AMBIGUOUS:
            m[code] = 12
    elif crop_catchall_policy == "to_other":    # exclude approach, crops broken out
        for code in GENERIC_CROPLAND_CODES:
            m[code] = 12                         # (mosaics stay excluded)
    return m


def network_policy(region):
    """crop_catchall_policy for a network (default 'exclude' = land-cover-only / no breakout)."""
    return MAPBIOMAS_NETWORKS.get(region, {}).get("crop_catchall_policy", "exclude")


# Backward-compatible module-level dicts (silviculture -> Forest by default now).
MAPBIOMAS_TO_MODEL_CLASS_EXCLUDE = build_mapbiomas_map(DEFAULT_SILVICULTURE_TARGET, include_ambiguous=False)
MAPBIOMAS_TO_MODEL_CLASS_MERGE  = build_mapbiomas_map(DEFAULT_SILVICULTURE_TARGET, include_ambiguous=True)

# 0 = unobserved/background (also forced to nodata by clip step); 27 = Not Observed.
MAPBIOMAS_NODATA_VALUES = {0, 27}

# --- Harmonized-Other scoring (cross-legend harmonization) -----------------
# MapBiomas cannot represent these 5 model crop classes (no equivalent legend
# code). Under the harmonized-Other rule, a prediction of one of these is
# CREDITED (relabeled to Other,12) for scoring ONLY where the reference is itself
# the catch-all Other(12); elsewhere it stays a genuine error. Touches only the
# ref==12 row, so the 7 other representable classes (incl. Soybeans, Cotton) are
# provably unchanged. Operates on a COPY -- the saved prediction raster is never
# modified.
HARMONIZE_PRED_CLASSES = {2, 7, 8, 9, 11}  # Corn, Winter Wheat, Alfalfa, Fallow, Sorghum
OTHER_CLASS = 12


def apply_harmonized_other(pred_array, ref_reclassed):
    """Return (scoring_copy, n_relabeled).

    Relabel pred -> Other(12) IFF pred in {Corn,WWheat,Alfalfa,Fallow,Sorghum}
    AND reclassed reference == Other(12). Never mutates inputs; only the ref==12
    row of the confusion matrix can change.
    """
    scored = pred_array.copy()
    relabel = np.isin(pred_array, list(HARMONIZE_PRED_CLASSES)) & (ref_reclassed == OTHER_CLASS)
    scored[relabel] = OTHER_CLASS
    return scored, int(relabel.sum())

# Human-readable legend (diagnostics only) -- unified MapBiomas className legend.
MAPBIOMAS_LEGEND = {
    1: "Forest", 2: "Natural Forest", 3: "Forest Formation", 4: "Savanna",
    5: "Mangrove", 6: "Floodable Forest", 9: "Forest Plantation",
    10: "Non Forest Natural Formation", 11: "Wetland", 12: "Grassland",
    13: "Other Non Forest Nat", 14: "Farming", 15: "Pasture", 18: "Agriculture",
    19: "Temporary Crops", 20: "Sugar Cane", 21: "Mosaic of Ag and Pasture",
    22: "Non Vegetated Area", 23: "Beach/Dune", 24: "Urban", 25: "Other Non Vegetated",
    26: "Water", 27: "Non Observed", 29: "Rocky Outcrop", 30: "Mining",
    31: "Aquaculture", 32: "Salt Flat", 33: "River/Lake/Ocean", 34: "Glacier",
    35: "Oil Palm", 36: "Perennial Crops", 37: "Artificial Water Body",
    38: "Water Reservoirs", 39: "Soy Beans", 40: "Rice", 41: "Mosaic of Crops",
    42: "Pastizal abierto", 43: "Pastizal cerrado", 44: "Pastizal disperso",
    45: "Leñosas dispersas", 46: "Coffee", 47: "Citrus", 48: "Other Perennial Crops",
    49: "Wooded Sandbank Veg", 50: "Herbaceous Sandbank Veg", 57: "Cultivo Simple",
    58: "Cultivo Multiple", 61: "Salt Flat (Salares)", 62: "Cotton", 63: "Steppe",
    66: "Scrubland", 68: "Other natural non-vegetated",
    72: "Other crops (Bolivia)", 81: "Andean grassland/shrub",
    82: "Flooded Andean grass/shrub", 0: "Non Observed",
}

# Reference classes MapBiomas CAN adjudicate (model class ids), for reporting.
MAPBIOMAS_ADJUDICABLE = sorted(set(MAPBIOMAS_BASE_MAP.values()))   # 0,1,3,4,5,6,10,12
MAPBIOMAS_NOT_VALIDATABLE = [c for c in range(13) if c not in MAPBIOMAS_ADJUDICABLE]


# --- Region detection ------------------------------------------------------
# Brazil bounding box (generous): lat ~ 6N..-34S, lon ~ -74W..-34W.
def is_brazil(bbox):
    """True if the bbox overlaps the MapBiomas-Brazil coverage extent."""
    west, south, east, north = _extract_bbox_coords(bbox)
    return (south <= 6.0 and north >= -34.0 and west <= -34.0 and east >= -74.0)


# --- Download --------------------------------------------------------------
def download_mapbiomas(bbox, year, output_dir, collection="10.1",
                       buffer_px=6, pixel_deg=None, region="brazil"):
    """Download the MapBiomas classification for `region`+`year` over the bbox.

    Resolves the network's multi-band asset (band classification_<year>) from
    MAPBIOMAS_NETWORKS, then fetches via GEE getDownloadURL (auto-tiling large
    AOIs). Saves validation/MapBiomas_<year>.tif (EPSG:4326, 30 m, uint8), which
    clip_reference_to_prediction() aligns to the prediction grid (nearest-NN).
    Returns the saved path, or None on failure.
    """
    val_dir = os.path.join(output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)
    out_path = os.path.join(val_dir, f"MapBiomas_{year}.tif")
    if os.path.exists(out_path):
        print(f"  MapBiomas {year} already downloaded: {out_path}")
        return out_path

    try:
        asset_id, band_name, coll_label = resolve_network_asset(region, year)
    except ValueError as e:
        print(f"  ⚠ {e}")
        return None
    print(f"  Network '{region}' (collection {coll_label}) | source: {asset_id}")
    print(f"  Band: {band_name}")

    # --- GCS per-year COG path (no Earth Engine needed; e.g. Argentina c2) ---
    if MAPBIOMAS_NETWORKS[region].get("source") == "gcs_cog":
        try:
            from rasterio.windows import from_bounds
            pd_ = pixel_deg if pixel_deg else (30.0 / 111320.0)
            b = buffer_px * pd_
            W, S, E, N = _extract_bbox_coords(bbox)
            url = "/vsicurl/" + asset_id
            print(f"  Windowed COG read from GCS...")
            with rasterio.open(url) as ds:
                win = from_bounds(W - b, S - b, E + b, N + b, transform=ds.transform)
                arr = ds.read(1, window=win)
                meta = ds.meta.copy()
                meta.update(height=arr.shape[0], width=arr.shape[1],
                            transform=ds.window_transform(win))
            with rasterio.open(out_path, "w", **meta) as dst:
                dst.write(arr, 1)
            with rasterio.open(out_path) as ds:
                print(f"  Saved MapBiomas: {ds.width}x{ds.height}, CRS={ds.crs} "
                      f"-> {os.path.basename(out_path)}")
            return out_path
        except Exception as e:
            print(f"  ⚠ Error reading GCS COG: {str(e)[:200]}")
            return None

    # --- GEE path (multi-band classification_<year> asset) ---
    try:
        import ee
        import requests
    except ImportError as e:
        print(f"  ⚠ MapBiomas GEE download needs earthengine-api + requests "
              f"in this env ({e}). Run in conda env `r2o`.")
        return None
    try:
        try:
            ee.Initialize()
        except Exception:
            ee.Initialize(project=None)
    except Exception as e:
        print(f"  ⚠ GEE auth failed: {str(e)[:200]}")
        print(f"    Run `earthengine authenticate` once, or activate env `r2o`.")
        return None

    west, south, east, north = _extract_bbox_coords(bbox)
    # buffer a few pixels so nearest-neighbour reprojection has edge coverage
    pd_ = pixel_deg if pixel_deg else (30.0 / 111320.0)  # ~30 m in degrees
    b = buffer_px * pd_
    full_region = ee.Geometry.Rectangle([west - b, south - b, east + b, north + b])

    # getDownloadURL single-request limit is ~50 MB; GEO_TIFF runs ~2 bytes/px.
    # Tile the AOI automatically when the estimate exceeds a safe margin.
    import math
    approx_px = ((east - west + 2 * b) / pd_) * ((north - south + 2 * b) / pd_)
    est_bytes = approx_px * 2.0
    SAFE = 40e6   # per-request safety margin (< 50 MB hard cap)
    n_axis = 1 if est_bytes <= SAFE else math.ceil(math.sqrt(est_bytes / SAFE))
    print(f"  AOI ~{approx_px/1e6:.2f} Mpixels (~{est_bytes/1e6:.1f} MB GeoTIFF) "
          f"-> {n_axis}x{n_axis} tile(s)")

    img = ee.Image(asset_id).select([band_name], ["classification"])
    w0, s0, e0, n0 = west - b, south - b, east + b, north + b

    def _fetch(region_geom, dest):
        url = img.clip(region_geom).getDownloadURL({
            "region": region_geom, "scale": 30, "crs": "EPSG:4326", "format": "GEO_TIFF"})
        rr = requests.get(url, timeout=400)
        if rr.status_code != 200 or not rr.content:
            raise RuntimeError(f"HTTP {rr.status_code}")
        with open(dest, "wb") as f:
            f.write(rr.content)
        return len(rr.content)

    try:
        print(f"  Downloading MapBiomas {year} from GEE...")
        if n_axis == 1:
            nbytes = _fetch(full_region, out_path)
            print(f"    single request ok ({nbytes/1e6:.1f} MB)")
        else:
            import tempfile
            from rasterio.merge import merge as _merge
            dx = (e0 - w0) / n_axis
            dy = (n0 - s0) / n_axis
            tmpd = tempfile.mkdtemp(prefix="mapbiomas_tiles_")
            tile_paths = []
            k = 0
            for iy in range(n_axis):
                for ix in range(n_axis):
                    treg = ee.Geometry.Rectangle(
                        [w0 + ix * dx, s0 + iy * dy, w0 + (ix + 1) * dx, s0 + (iy + 1) * dy])
                    tp = os.path.join(tmpd, f"tile_{iy}_{ix}.tif")
                    nb = _fetch(treg, tp)
                    tile_paths.append(tp)
                    k += 1
                    print(f"    tile {k}/{n_axis*n_axis} ok ({nb/1e6:.1f} MB)")
            srcs = [rasterio.open(p) for p in tile_paths]
            mosaic, mtrans = _merge(srcs)
            meta = srcs[0].meta.copy()
            meta.update({"height": mosaic.shape[1], "width": mosaic.shape[2],
                         "transform": mtrans})
            for sdr in srcs:
                sdr.close()
            with rasterio.open(out_path, "w", **meta) as d:
                d.write(mosaic)
            for p in tile_paths:
                os.remove(p)
            os.rmdir(tmpd)
            print(f"    mosaicked {n_axis*n_axis} tiles")
        with rasterio.open(out_path) as ds:
            print(f"  Saved MapBiomas: {ds.width}x{ds.height}, CRS={ds.crs} "
                  f"-> {os.path.basename(out_path)}")
        return out_path
    except Exception as e:
        print(f"  ⚠ Error downloading MapBiomas: {str(e)[:300]}")
        return None


# --- Validation runner -----------------------------------------------------
def run_mapbiomas_validation(results, bbox, output_dir, year=None,
                             collection="10.1"):
    """Run MapBiomas validation (dual merge+exclude) for one event.

    Mirrors run_aafc_validation / run_eucropmap_validation: download -> clip to
    prediction grid -> dual-approach (merge + exclude) using the shared engine.
    Returns {'merge': metrics, 'exclude': metrics} or None.
    """
    print("\n" + "=" * 75)
    print("  VALIDATION: MapBiomas (Brazil / South America)")
    print("  Approaches: merge (ambiguous → Other) + exclude (ambiguous → skip)")
    print("=" * 75)

    sel_dates = results["selected_dates"]
    pred_year = _get_validation_year(sel_dates)
    if year is None:
        year = pred_year
    print(f"\n  Prediction year (from mid-season date): {pred_year}")
    print(f"  Selected dates: {sel_dates}")
    if int(year) != int(pred_year):
        print(f"\n  ⚠ YEAR OVERRIDE: validating against MapBiomas {year} "
              f"while prediction year is {pred_year}.")
    # Plan §10.3: reference year MUST match prediction year.
    print(f"  MapBiomas reference year: {year} (Collection {collection})")

    print(f"\n  ℹ NOTE: Prithvi was trained on US crop data. Brazilian "
          f"agriculture (esp. soy systems & silviculture) is strongly OOD.")

    # Step 1: download
    print(f"\n--- Step 1: Download MapBiomas {year} ---")
    ref_path = download_mapbiomas(bbox, year, output_dir, collection=collection)
    if ref_path is None:
        print(f"\n  ⚠ MapBiomas validation skipped — data unavailable.")
        return None

    # Step 2: clip/reproject onto the prediction grid (nearest-neighbour)
    print(f"\n--- Step 2: Clip & Reproject MapBiomas to prediction grid ---")
    clipped_path = clip_reference_to_prediction(ref_path, output_dir, year, "MapBiomas")
    if clipped_path is None:
        return None

    # Step 3: load arrays
    print(f"\n--- Step 3: Load Data ---")
    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")
    if not os.path.exists(pred_path):
        print(f"  ERROR: prediction not found: {pred_path}")
        return None

    with rasterio.open(pred_path) as src:
        pred_array = src.read(1)
    with rasterio.open(clipped_path) as src:
        ref_raw = src.read(1)
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as src:
            mask_array = src.read(1)

    print(f"  Prediction shape:  {pred_array.shape}")
    print(f"  MapBiomas shape:   {ref_raw.shape}")

    # raw legend distribution (diagnostics)
    uvals, ucnts = np.unique(ref_raw[ref_raw > 0], return_counts=True)
    tot = max(int(ucnts.sum()), 1)
    print(f"\n  MapBiomas raw legend distribution (top 12):")
    for uc, cc in sorted(zip(uvals.tolist(), ucnts.tolist()), key=lambda x: -x[1])[:12]:
        name = MAPBIOMAS_LEGEND.get(int(uc), f"code {uc}")
        flag = "  [AMBIGUOUS->excluded]" if int(uc) in MAPBIOMAS_AMBIGUOUS else ""
        print(f"    {name:<26} (code {uc:<3}) {cc:>10,}  {100*cc/tot:5.1f}%{flag}")

    # Step 4: dual-approach validation (shared engine -> identical output format)
    print(f"\n--- Step 4: Dual-Approach Validation ---")
    all_metrics = _run_dual_approach_validation(
        pred_array, ref_raw, mask_array, output_dir, year,
        merge_mapping=MAPBIOMAS_TO_MODEL_CLASS_MERGE,
        exclude_mapping=MAPBIOMAS_TO_MODEL_CLASS_EXCLUDE,
        nodata_values=MAPBIOMAS_NODATA_VALUES,
        dataset_name="mapbiomas",
        reference_label="MapBiomas",
        clipped_path=clipped_path,
    )

    # Step 5: enrich the exported JSONs with MapBiomas provenance + caveats
    _annotate_mapbiomas_summaries(output_dir, year, collection,
                                  mapbiomas_asset_id(year, collection),
                                  ref_raw, all_metrics)

    print(f"\n" + "=" * 75)
    print(f"  MAPBIOMAS VALIDATION COMPLETE")
    print(f"  Output directory: {os.path.join(output_dir, 'validation')}")
    print("=" * 75)
    return all_metrics


def _annotate_mapbiomas_summaries(output_dir, year, collection, asset_id,
                                  ref_raw, all_metrics):
    """Append reference provenance + methodology caveats to the metric JSONs,
    and write a single mapbiomas_summary_<year>.json headline file."""
    val_dir = os.path.join(output_dir, "validation")
    n_ref_valid = int(np.sum(ref_raw > 0))
    n_ambiguous = int(np.sum(np.isin(ref_raw, list(MAPBIOMAS_AMBIGUOUS))))
    excluded_frac = (n_ambiguous / n_ref_valid) if n_ref_valid else 0.0

    provenance = {
        "reference_source": "MapBiomas Brazil",
        "reference_collection": f"Collection {collection}",
        "reference_asset_id": asset_id,
        "reference_year": int(year),
        "data_path": "Google Earth Engine getDownloadURL (GEO_TIFF, 30 m, EPSG:4326, nearest-neighbour to prediction grid)",
        "method": "shared-label-space exclude (plan §10.4): predictions never masked; only unmappable REFERENCE pixels excluded from denominator",
        "adjudicable_classes": [CROP_CLASSES[c] for c in MAPBIOMAS_ADJUDICABLE],
        "not_validatable_classes": [CROP_CLASSES[c] for c in MAPBIOMAS_NOT_VALIDATABLE],
        "ambiguous_excluded_codes": {str(c): MAPBIOMAS_LEGEND.get(c, str(c)) for c in sorted(MAPBIOMAS_AMBIGUOUS)},
        "ambiguous_excluded_fraction_of_ref": round(excluded_frac, 4),
        "caveats": [
            "MapBiomas code 9 = Forest Plantation (silviculture); CONFIGURABLE. Canonical maps it to Forest(1) (model Forest is tree-canopy land cover, no natural-vs-plantation split); sensitivity variant maps it to Other(12). Large in Rio Grande do Sul (~14% of AOI). See mapbiomas_summary_<variant>_<year>.json.",
            "Cotton (MapBiomas 62) has low reliability.",
            "Double-crop (2nd-season) maize is invisible in MapBiomas (absorbed into Soybean/Pasture); a correct model Corn there scores as error. Brazil's value = Soybean + land-cover OOD validation.",
            "Corn/Winter Wheat/Alfalfa/Fallow/Sorghum have no MapBiomas equivalent -> not validatable (prediction-only columns).",
        ],
    }

    # patch the per-approach JSONs
    for approach in ("merge", "exclude"):
        jp = os.path.join(val_dir, f"mapbiomas_validation_metrics_{approach}_{year}.json")
        if os.path.exists(jp):
            d = json.load(open(jp))
            d.update(provenance)
            json.dump(d, open(jp, "w"), indent=2)

    # headline summary (exclude = canonical)
    headline = {"event": os.path.basename(os.path.normpath(output_dir))}
    headline.update(provenance)
    ex = (all_metrics or {}).get("exclude")
    if ex:
        soy = ex["per_class"].get("Soybeans", {})
        headline["headline_exclude"] = {
            "overall_accuracy": ex["overall_accuracy"],
            "kappa": ex["kappa"],
            "f1_macro": ex["f1_macro"],
            "n_valid_pixels": ex["n_valid_pixels"],
            "soybean_precision": soy.get("precision"),
            "soybean_recall": soy.get("recall"),
            "soybean_f1": soy.get("f1_score"),
            "soybean_ref_pixels": soy.get("support_ref"),
        }
    mg = (all_metrics or {}).get("merge")
    if mg:
        headline["merge_overall_accuracy"] = mg["overall_accuracy"]
        headline["merge_kappa"] = mg["kappa"]
    sp = os.path.join(val_dir, f"mapbiomas_summary_{year}.json")
    json.dump(headline, open(sp, "w"), indent=2)
    print(f"\n  Wrote headline summary: {os.path.basename(sp)}")
    print(f"  Ambiguous (excluded) reference fraction: {excluded_frac*100:.2f}%")


# ===========================================================================
# Silviculture sensitivity: METRICS-ONLY re-run (no download, no inference)
# ===========================================================================
def plot_class_distribution(metrics, pred_array, ref_reclassed, mask_array,
                            output_dir, year, variant):
    """Grouped bar chart + CSV comparing reference vs prediction class composition
    over the EVALUATED (non-excluded) pixels. New artifact for the silviculture
    study. Classes MapBiomas cannot represent appear prediction-only (ref=0)."""
    import matplotlib.pyplot as plt
    val_dir = os.path.join(output_dir, "validation")
    valid = (ref_reclassed != 255) & (pred_array != 255)
    if mask_array is not None:
        valid &= (mask_array == 0)
    yt = ref_reclassed[valid]
    yp = pred_array[valid]
    n = max(int(valid.sum()), 1)

    rows = []
    for c in range(13):
        rc = int(np.sum(yt == c))
        pc = int(np.sum(yp == c))
        rows.append({
            "class_id": c, "class_name": CROP_CLASSES[c],
            "ref_pixels": rc, "pred_pixels": pc,
            "ref_pct": round(100 * rc / n, 4), "pred_pct": round(100 * pc / n, 4),
            "ref_adjudicable": c in MAPBIOMAS_ADJUDICABLE,
        })
    csv_path = os.path.join(val_dir, f"mapbiomas_class_distribution_{variant}_{year}.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    ids = list(range(13))
    ref = [r["ref_pct"] for r in rows]
    pred = [r["pred_pct"] for r in rows]
    x = np.arange(13)
    w = 0.4
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w / 2, ref, w, label="MapBiomas reference", color="#4575b4")
    ax.bar(x + w / 2, pred, w, label="Model prediction", color="#d73027")
    # mark prediction-only (not-validatable) classes
    for c in MAPBIOMAS_NOT_VALIDATABLE:
        ax.axvspan(c - 0.5, c + 0.5, color="#f0f0f0", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}: {CROP_CLASSES[c]}" for c in ids], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("% of evaluated pixels")
    ax.legend()
    ax.set_title(f"Class distribution: reference vs prediction  ({variant}, {year})\n"
                 f"evaluated pixels only; grey bands = classes MapBiomas cannot adjudicate "
                 f"(Corn/Winter Wheat/Alfalfa/Fallow/Sorghum -> prediction-only)",
                 fontsize=10)
    plt.tight_layout()
    png_path = os.path.join(val_dir, f"mapbiomas_class_distribution_{variant}_{year}.png")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.basename(csv_path)}, {os.path.basename(png_path)}")
    return csv_path, png_path


def _write_variant_summary(output_dir, year, collection, variant, silv_target,
                           ref_raw, metrics):
    val_dir = os.path.join(output_dir, "validation")
    n_ref_valid = int(np.sum(ref_raw > 0))
    n_amb = int(np.sum(np.isin(ref_raw, list(MAPBIOMAS_AMBIGUOUS))))
    excl_frac = (n_amb / n_ref_valid) if n_ref_valid else 0.0
    soy = metrics["per_class"].get("Soybeans", {})
    summary = {
        "event": os.path.basename(os.path.normpath(output_dir)),
        "variant": variant,
        "silviculture_code9_mapped_to": f"{CROP_CLASSES[silv_target]} ({silv_target})",
        "silviculture_rationale": (
            "canonical: model Forest is tree-canopy land cover with no "
            "natural-vs-plantation split, so silviculture->Forest is land-cover-correct"
            if silv_target == 1 else
            "sensitivity: silviculture->Other penalizes a plantation/natural distinction "
            "the model was never trained to make"),
        "method": "shared-label-space EXCLUDE (plan §10.4); predictions never masked; ambiguous 41/21 excluded",
        "reference_source": "MapBiomas Brazil",
        "reference_collection": f"Collection {collection}",
        "reference_asset_id": mapbiomas_asset_id(year, collection),
        "reference_year": int(year),
        "adjudicable_classes": [CROP_CLASSES[c] for c in MAPBIOMAS_ADJUDICABLE],
        "not_validatable_classes": [CROP_CLASSES[c] for c in MAPBIOMAS_NOT_VALIDATABLE],
        "ambiguous_excluded_codes": {str(c): MAPBIOMAS_LEGEND.get(c, str(c)) for c in sorted(MAPBIOMAS_AMBIGUOUS)},
        "ambiguous_excluded_fraction_of_ref": round(excl_frac, 4),
        "overall_accuracy": metrics["overall_accuracy"],
        "kappa": metrics["kappa"],
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"],
        "n_valid_pixels": metrics["n_valid_pixels"],
        "soybean_precision": soy.get("precision"),
        "soybean_recall": soy.get("recall"),
        "soybean_f1": soy.get("f1_score"),
        "soybean_ref_pixels": soy.get("support_ref"),
    }
    sp = os.path.join(val_dir, f"mapbiomas_summary_{variant}_{year}.json")
    json.dump(summary, open(sp, "w"), indent=2)
    print(f"  Wrote summary: {os.path.basename(sp)}  (excluded frac {excl_frac*100:.2f}%)")
    return sp


def _cleanup_old_outputs(val_dir, year):
    """Remove the now-superseded first-run merge/exclude outputs (created earlier
    this session) so canonical/silv_as_other sit unambiguously side by side."""
    stale = []
    for approach in ("merge", "exclude"):
        for ext in ("json", "csv", "png"):
            for stem in (f"mapbiomas_validation_metrics_{approach}_{year}.{ext}",
                         f"mapbiomas_validation_per_class_{approach}_{year}.{ext}",
                         f"mapbiomas_confusion_matrix_{approach}_{year}.{ext}",
                         f"mapbiomas_validation_{approach}_{year}.{ext}",
                         f"mapbiomas_spatial_agreement_{approach}_{year}.{ext}"):
                stale.append(stem)
        stale.append(f"MAPBIOMAS_{year}_reclassified_{approach}.tif")
    stale.append(f"mapbiomas_summary_{year}.json")  # old combined summary
    removed = []
    for fn in stale:
        p = os.path.join(val_dir, fn)
        if os.path.exists(p):
            os.remove(p)
            removed.append(fn)
    if removed:
        print(f"\n  Cleaned up {len(removed)} superseded first-run files "
              f"(merge/exclude): e.g. {removed[0]}")
    return removed


def rerun_metrics_silviculture(event_folder, year=None, collection="10.1",
                               variants=None, cleanup_old=True):
    """METRICS-ONLY re-run (NO download, NO inference): reclassify the SAVED
    MapBiomas clipped reference raster under configurable silviculture mappings,
    recompute EXCLUDE-method metrics, and write side-by-side _canonical /
    _silv_as_other artifacts. Reuses validation/MapBiomas_<year>_clipped.tif and
    final_products/crop_classification.tif already on disk."""
    if variants is None:
        variants = SILVICULTURE_VARIANTS
    results, bbox, output_dir = load_event(event_folder)
    pred_year = _get_validation_year(results["selected_dates"])
    if year is None:
        year = pred_year
    val_dir = os.path.join(output_dir, "validation")

    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")
    clipped_path = os.path.join(val_dir, f"MapBiomas_{year}_clipped.tif")
    for p in (pred_path, clipped_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"required saved raster missing: {p}")

    with rasterio.open(pred_path) as s:
        pred_array = s.read(1)
    with rasterio.open(clipped_path) as s:
        ref_raw = s.read(1)        # raw MapBiomas legend codes on the prediction grid
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as s:
            mask_array = s.read(1)

    print(f"\nMETRICS-ONLY re-run  event={os.path.basename(output_dir)}  year={year}")
    print(f"  Using saved rasters (no download, no inference):")
    print(f"    pred: {os.path.basename(pred_path)} {pred_array.shape}")
    print(f"    ref : {os.path.basename(clipped_path)} {ref_raw.shape} (raw legend codes)")
    print(f"    mask: {'present' if mask_array is not None else 'none'}")

    out = {}
    for variant, silv_target in variants.items():
        print("\n" + "=" * 75)
        print(f"  VARIANT: {variant}   (silviculture code 9 -> "
              f"{CROP_CLASSES[silv_target]} [{silv_target}])")
        print(f"  Method: EXCLUDE (ambiguous 41/21 dropped); predictions never masked; "
              f"all 13 prediction classes visible")
        print("=" * 75)

        rmap = build_mapbiomas_map(silv_target, include_ambiguous=False)
        ref_reclassed = reclassify_reference(ref_raw, rmap, MAPBIOMAS_NODATA_VALUES)

        uq, cn = np.unique(ref_reclassed[ref_reclassed != 255], return_counts=True)
        print(f"\n  Reference reclassified distribution ({variant}):")
        for u, c in sorted(zip(uq.tolist(), cn.tolist()), key=lambda x: -x[1]):
            print(f"    {CROP_CLASSES.get(u, u):<22}{c:>12,}")
        print(f"    {'(excluded/unmapped)':<22}{int(np.sum(ref_reclassed == 255)):>12,}")

        metrics = compute_validation_metrics(pred_array, ref_reclassed, mask_array)
        if metrics is None:
            print("  ⚠ no valid pixels for this variant")
            continue
        print_validation_report(metrics, year,
                                dataset_label=f"MapBiomas ({variant})",
                                reference_name="MapBiomas")
        print_top_misclassifications(metrics, top_n=15,
                                     reference_label=f"MapBiomas ({variant})")

        # artifacts: approach=variant -> _canonical / _silv_as_other suffixes
        plot_validation(metrics, pred_array, ref_reclassed, mask_array, output_dir, year,
                        dataset_name="mapbiomas", approach=variant, reference_label="MapBiomas")
        plot_spatial_agreement(pred_array, ref_reclassed, mask_array, output_dir, year,
                               dataset_name="mapbiomas", approach=variant, reference_label="MapBiomas")
        export_validation_results(metrics, output_dir, year,
                                  dataset_name="mapbiomas", approach=variant,
                                  reference_label="MapBiomas")
        plot_class_distribution(metrics, pred_array, ref_reclassed, mask_array,
                                output_dir, year, variant)

        # reclassified reference raster (per variant)
        rc_path = os.path.join(val_dir, f"MAPBIOMAS_{year}_reclassified_{variant}.tif")
        with rasterio.open(clipped_path) as s:
            meta = s.meta.copy()
        meta.update({"dtype": "uint8", "nodata": 255})
        with rasterio.open(rc_path, "w", **meta) as d:
            d.write(ref_reclassed[np.newaxis, :, :])

        _write_variant_summary(output_dir, year, collection, variant, silv_target,
                               ref_raw, metrics)
        out[variant] = metrics

    if cleanup_old:
        _cleanup_old_outputs(val_dir, year)

    # side-by-side console summary
    print("\n" + "#" * 70)
    print("  SILVICULTURE SENSITIVITY — side by side (EXCLUDE method)")
    print("#" * 70)
    for variant in variants:
        m = out.get(variant)
        if not m:
            continue
        soy = m["per_class"].get("Soybeans", {})
        print(f"  [{variant:<14}] OA={m['overall_accuracy']:.4f}  "
              f"Kappa={m['kappa']:.4f}  F1-macro={m['f1_macro']:.4f}  | "
              f"Soybean P={soy.get('precision')} R={soy.get('recall')} F1={soy.get('f1_score')}")
    print("#" * 70)
    return out


# ===========================================================================
# Harmonized-Other canonical scoring: METRICS-ONLY re-run
# ===========================================================================
REPRESENTABLE_CLASS_NAMES = [
    "Natural Vegetation", "Forest", "Soybeans", "Wetlands",
    "Developed/Barren", "Open Water", "Cotton", "Other",
]


def _write_scoring_summary(output_dir, year, collection, variant, scoring_rule,
                           ref_raw, metrics, n_relabeled, region="brazil"):
    val_dir = os.path.join(output_dir, "validation")
    policy = network_policy(region)
    n_ref_valid = int(np.sum(ref_raw > 0))
    n_amb = int(np.sum(np.isin(ref_raw, list(MAPBIOMAS_AMBIGUOUS))))
    excl_frac = (n_amb / n_ref_valid) if n_ref_valid else 0.0
    rmap = build_mapbiomas_map(DEFAULT_SILVICULTURE_TARGET, include_ambiguous=False,
                               crop_catchall_policy=policy)
    known = set(rmap) | set(MAPBIOMAS_NODATA_VALUES) | set(MAPBIOMAS_AMBIGUOUS) | {0}
    uvals, ucnts = np.unique(ref_raw, return_counts=True)
    unmapped = {int(v): int(c) for v, c in zip(uvals, ucnts) if v > 0 and int(v) not in known}
    unmapped_frac = (sum(unmapped.values()) / n_ref_valid) if n_ref_valid else 0.0
    # cropland actually EXCLUDED from the denominator (generic cropland not mapped + mosaics)
    excl_crop_codes = (GENERIC_CROPLAND_CODES | MOSAIC_CODES) - set(rmap)
    n_excl_crop = int(np.sum(np.isin(ref_raw, list(excl_crop_codes)))) if excl_crop_codes else 0
    excl_crop_frac = (n_excl_crop / n_ref_valid) if n_ref_valid else 0.0
    soy = metrics["per_class"].get("Soybeans", {})
    summary = {
        "event": os.path.basename(os.path.normpath(output_dir)),
        "variant": variant,
        "scoring_rule": scoring_rule,
        "silviculture_code9_mapped_to": "Forest (1)",
        "method": "shared-label-space EXCLUDE (plan §10.4); predictions never masked; ambiguous + country-specific codes excluded",
        "crop_catchall_policy": policy,
        "excluded_cropland_codes": {str(c): MAPBIOMAS_LEGEND.get(c, str(c)) for c in sorted(excl_crop_codes)},
        "excluded_cropland_fraction_of_ref": round(excl_crop_frac, 4),
        "harmonized_other_relabeled_pixels": int(n_relabeled),
        "reference_source": f"MapBiomas {region}",
        "reference_collection": f"Collection {collection}",
        "reference_asset_id": mapbiomas_asset_id(year, collection, region),
        "reference_year": int(year),
        "unmapped_country_specific_codes": {str(k): MAPBIOMAS_LEGEND.get(k, "???") for k in sorted(unmapped)},
        "unmapped_fraction_of_ref": round(unmapped_frac, 4),
        "adjudicable_classes": [CROP_CLASSES[c] for c in MAPBIOMAS_ADJUDICABLE],
        "not_validatable_classes": [CROP_CLASSES[c] for c in MAPBIOMAS_NOT_VALIDATABLE],
        "ambiguous_excluded_codes": {str(c): MAPBIOMAS_LEGEND.get(c, str(c)) for c in sorted(MAPBIOMAS_AMBIGUOUS)},
        "ambiguous_excluded_fraction_of_ref": round(excl_frac, 4),
        "overall_accuracy": metrics["overall_accuracy"],
        "kappa": metrics["kappa"],
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"],
        "n_valid_pixels": metrics["n_valid_pixels"],
        "soybean_precision": soy.get("precision"),
        "soybean_recall": soy.get("recall"),
        "soybean_f1": soy.get("f1_score"),
        "soybean_ref_pixels": soy.get("support_ref"),
    }
    sp = os.path.join(val_dir, f"mapbiomas_summary_{variant}_{year}.json")
    json.dump(summary, open(sp, "w"), indent=2)
    print(f"  Wrote summary: {os.path.basename(sp)}  (excluded frac {excl_frac*100:.2f}%)")
    return sp


def _write_variant_artifacts(metrics, pred_scored, ref_reclassed, mask_array,
                             output_dir, year, collection, variant, scoring_rule,
                             ref_raw, n_relabeled, region="brazil"):
    """Full artifact set for one scoring variant (suffix = variant)."""
    plot_validation(metrics, pred_scored, ref_reclassed, mask_array, output_dir, year,
                    dataset_name="mapbiomas", approach=variant, reference_label="MapBiomas")
    plot_spatial_agreement(pred_scored, ref_reclassed, mask_array, output_dir, year,
                           dataset_name="mapbiomas", approach=variant, reference_label="MapBiomas")
    export_validation_results(metrics, output_dir, year, dataset_name="mapbiomas",
                              approach=variant, reference_label="MapBiomas")
    plot_class_distribution(metrics, pred_scored, ref_reclassed, mask_array,
                            output_dir, year, variant)
    # reference reclassified raster (identical across scoring variants)
    val_dir = os.path.join(output_dir, "validation")
    rc_path = os.path.join(val_dir, f"MAPBIOMAS_{year}_reclassified_{variant}.tif")
    clipped_path = os.path.join(val_dir, f"MapBiomas_{year}_clipped.tif")
    with rasterio.open(clipped_path) as s:
        meta = s.meta.copy()
    meta.update({"dtype": "uint8", "nodata": 255})
    with rasterio.open(rc_path, "w", **meta) as d:
        d.write(ref_reclassed[np.newaxis, :, :])
    _write_scoring_summary(output_dir, year, collection, variant, scoring_rule,
                           ref_raw, metrics, n_relabeled, region=region)


def _report_unmapped_codes(ref_raw, rmap):
    """Print raw MapBiomas codes present that are NOT in the reclass table and not
    nodata/ambiguous -- i.e. country-specific codes excluded from the denominator.
    Returns the unmapped fraction of valid reference pixels."""
    known = set(rmap) | set(MAPBIOMAS_NODATA_VALUES) | set(MAPBIOMAS_AMBIGUOUS) | {0}
    uvals, ucnts = np.unique(ref_raw, return_counts=True)
    valid_tot = int(ucnts[uvals > 0].sum()) or 1
    unmapped = [(int(v), int(c)) for v, c in zip(uvals, ucnts)
                if v > 0 and int(v) not in known]
    if not unmapped:
        print("  Unmapped (country-specific) reference codes: none ✓")
        return 0.0
    frac = sum(c for _, c in unmapped) / valid_tot
    print(f"  ⚠ UNMAPPED reference codes (excluded from denominator, {frac*100:.1f}% "
          f"of valid ref) -- VERIFY against this network's legend PDF:")
    for v, c in sorted(unmapped, key=lambda x: -x[1])[:12]:
        nm = MAPBIOMAS_LEGEND.get(v, "??? country-specific")
        print(f"      code {v:<4} {nm:<28} {c:>12,}  ({100*c/valid_tot:.1f}%)")
    print(f"    (soybean/cotton P/R/F1 remain valid; OA is conditional on this subset)")
    return frac


def rerun_metrics_harmonized(event_folder, year=None, collection="10.1",
                             region="brazil"):
    """METRICS-ONLY re-run (NO download, NO inference) producing two scoring
    variants under silviculture->Forest + EXCLUDE:
        canonical     = harmonized-Other  (reference-absent crops credited as
                        Other only where reference == Other)
        strict_13col  = current behaviour (those 5 classes always scored as predicted)
    Includes an integrity check that ONLY the Other class can move between rules.
    """
    results, bbox, output_dir = load_event(event_folder)
    pred_year = _get_validation_year(results["selected_dates"])
    if year is None:
        year = pred_year
    try:
        region = resolve_region(region, bbox)
    except ValueError as e:
        print(f"  ⚠ {e}")
        return None
    val_dir = os.path.join(output_dir, "validation")

    pred_path = os.path.join(output_dir, "final_products", "crop_classification.tif")
    mask_path = os.path.join(output_dir, "final_products", "mask_layer.tif")
    clipped_path = os.path.join(val_dir, f"MapBiomas_{year}_clipped.tif")
    for p in (pred_path, clipped_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"required saved raster missing: {p}")

    with rasterio.open(pred_path) as s:
        pred_array = s.read(1)
    with rasterio.open(clipped_path) as s:
        ref_raw = s.read(1)
    mask_array = None
    if os.path.exists(mask_path):
        with rasterio.open(mask_path) as s:
            mask_array = s.read(1)

    print(f"\nMETRICS-ONLY re-run (harmonized-Other)  event={os.path.basename(output_dir)}  year={year}")
    print(f"  Using saved rasters only (no download, no inference).")

    policy = network_policy(region)
    print(f"  MapBiomas network: {region}  (crop_catchall_policy={policy})")
    # Canonical reference reclass: silviculture->Forest, EXCLUDE (ambiguous dropped),
    # generic cropland handled per network policy (to_other for brazil/bolivia; exclude else)
    rmap = build_mapbiomas_map(DEFAULT_SILVICULTURE_TARGET, include_ambiguous=False,
                               crop_catchall_policy=policy)
    ref_reclassed = reclassify_reference(ref_raw, rmap, MAPBIOMAS_NODATA_VALUES)
    _report_unmapped_codes(ref_raw, rmap)

    # --- Scoring copies of the prediction ---
    pred_strict = pred_array.copy()                                   # unchanged
    pred_harm, n_relabel = apply_harmonized_other(pred_array, ref_reclassed)
    print(f"\n  Harmonized-Other relabeled pixels (pred∈{{2,7,8,9,11}} & ref==12): "
          f"{n_relabel:,}")

    variants = [
        ("strict_13col", pred_strict,
         "strict 13-column: reference-absent crops always scored as predicted"),
        ("canonical", pred_harm,
         "harmonized-Other: pred∈{Corn,WWheat,Alfalfa,Fallow,Sorghum} credited as "
         "Other(12) iff reference==Other(12); else error"),
    ]

    out = {}
    for variant, pred_scored, scoring_rule in variants:
        print("\n" + "=" * 75)
        print(f"  VARIANT: {variant}  ({scoring_rule})")
        print("  silviculture(9)->Forest(1); EXCLUDE (41/21 dropped); predictions never masked")
        print("=" * 75)
        metrics = compute_validation_metrics(pred_scored, ref_reclassed, mask_array)
        print_validation_report(metrics, year, dataset_label=f"MapBiomas ({variant})",
                                reference_name="MapBiomas")
        print_top_misclassifications(metrics, top_n=12, reference_label=f"MapBiomas ({variant})")
        _write_variant_artifacts(metrics, pred_scored, ref_reclassed, mask_array,
                                 output_dir, year, collection, variant, scoring_rule,
                                 ref_raw, n_relabel if variant == "canonical" else 0,
                                 region=region)
        out[variant] = metrics

    # --- Integrity check ---
    _harmonization_integrity_check(out["strict_13col"], out["canonical"])

    # --- Headline comparison ---
    s, c = out["strict_13col"], out["canonical"]
    print("\n" + "#" * 70)
    print("  HARMONIZED-OTHER vs STRICT (silviculture->Forest, EXCLUDE)")
    print("#" * 70)
    print(f"  strict_13col : OA={s['overall_accuracy']:.4f}  Kappa={s['kappa']:.4f}  "
          f"macroF1={s['f1_macro']:.4f}")
    print(f"  canonical    : OA={c['overall_accuracy']:.4f}  Kappa={c['kappa']:.4f}  "
          f"macroF1={c['f1_macro']:.4f}")
    print(f"  OA gap (canonical - strict): {c['overall_accuracy']-s['overall_accuracy']:+.4f}")
    print("#" * 70)

    # --- Housekeeping: ensure the silv_as_other sensitivity set still exists ---
    _ensure_silv_as_other(event_folder, year, collection,
                          pred_array, ref_raw, mask_array, region=region)
    return out


def _harmonization_integrity_check(strict, canonical, tol=1e-6):
    """Print a per-class strict-vs-canonical table for the 8 representable classes
    and assert that ONLY 'Other' changes (the 7 others must be identical)."""
    print("\n" + "=" * 92)
    print("  INTEGRITY CHECK — strict_13col vs canonical (harmonized-Other)")
    print("  Only 'Other' may change; the other 7 representable classes MUST be identical.")
    print("=" * 92)
    hdr = (f"  {'Class':<20}{'P_strict':>9}{'P_canon':>9} | "
           f"{'R_strict':>9}{'R_canon':>9} | {'F1_strict':>10}{'F1_canon':>10}  {'moved?':>7}")
    print(hdr)
    print("  " + "-" * 88)
    moved_classes = []
    failures = []
    for name in REPRESENTABLE_CLASS_NAMES:
        sp = strict["per_class"].get(name, {})
        cp = canonical["per_class"].get(name, {})
        ps, pc = sp.get("precision", 0.0), cp.get("precision", 0.0)
        rs, rc = sp.get("recall", 0.0), cp.get("recall", 0.0)
        fs, fc = sp.get("f1_score", 0.0), cp.get("f1_score", 0.0)
        moved = (abs(ps - pc) > tol) or (abs(rs - rc) > tol) or (abs(fs - fc) > tol)
        if moved:
            moved_classes.append(name)
            if name != "Other":
                failures.append(name)
        print(f"  {name:<20}{ps:>9.4f}{pc:>9.4f} | {rs:>9.4f}{rc:>9.4f} | "
              f"{fs:>10.4f}{fc:>10.4f}  {'YES' if moved else 'no':>7}")
    print("  " + "-" * 88)

    soy_s = strict["per_class"].get("Soybeans", {})
    soy_c = canonical["per_class"].get("Soybeans", {})
    cot_s = strict["per_class"].get("Cotton", {})
    cot_c = canonical["per_class"].get("Cotton", {})
    print(f"  Soybeans identical: {soy_s == soy_c}   Cotton identical: {cot_s == cot_c}")

    if failures:
        print("\n  ✗ INTEGRITY FAILURE — these non-Other classes moved: "
              f"{failures}")
        raise AssertionError(
            f"Harmonized-Other rule changed non-Other classes {failures}; "
            f"the rule must touch only the ref==Other row. STOPPING.")
    print(f"\n  ✓ PASS — only {moved_classes or ['(none)']} changed; the 7 non-Other "
          f"representable classes are identical within {tol}.")


def _ensure_silv_as_other(event_folder, year, collection, pred_array, ref_raw, mask_array,
                          region="brazil"):
    """Housekeeping: confirm the silviculture->Other sensitivity artifacts exist;
    regenerate maps + confusion CSV + per-class CSV (+ summary) if missing."""
    val_dir = os.path.join(event_folder, "validation")
    needed = [
        f"mapbiomas_confusion_matrix_silv_as_other_{year}.csv",
        f"mapbiomas_validation_per_class_silv_as_other_{year}.csv",
        f"mapbiomas_validation_silv_as_other_{year}.png",
    ]
    missing = [f for f in needed if not os.path.exists(os.path.join(val_dir, f))]
    if not missing:
        print(f"\n  Housekeeping: _silv_as_other sensitivity set present ✓")
        return
    print(f"\n  Housekeeping: regenerating missing _silv_as_other artifacts: {missing}")
    rmap = build_mapbiomas_map(12, include_ambiguous=False,
                               crop_catchall_policy=network_policy(region))  # silviculture -> Other
    ref_reclassed = reclassify_reference(ref_raw, rmap, MAPBIOMAS_NODATA_VALUES)
    metrics = compute_validation_metrics(pred_array, ref_reclassed, mask_array)
    plot_validation(metrics, pred_array, ref_reclassed, mask_array, event_folder, year,
                    dataset_name="mapbiomas", approach="silv_as_other", reference_label="MapBiomas")
    plot_spatial_agreement(pred_array, ref_reclassed, mask_array, event_folder, year,
                           dataset_name="mapbiomas", approach="silv_as_other", reference_label="MapBiomas")
    export_validation_results(metrics, event_folder, year, dataset_name="mapbiomas",
                              approach="silv_as_other", reference_label="MapBiomas")
    plot_class_distribution(metrics, pred_array, ref_reclassed, mask_array,
                            event_folder, year, "silv_as_other")
    _write_scoring_summary(event_folder, year, collection, "silv_as_other",
                           "strict 13-column; silviculture->Other sensitivity",
                           ref_raw, metrics, 0, region=region)
    print(f"  Regenerated _silv_as_other set.")


# ===========================================================================
# Generalized event entry point (brief Step 6) + CLI
# ===========================================================================
def load_event(event_folder):
    """Reconstruct (results, bbox, output_dir) for an existing event folder
    from grid_metadata_crop.json, so validators can run standalone (no notebook).
    bbox is [W, S, E, N] in EPSG:4326.
    """
    gm_path = os.path.join(event_folder, "grid_metadata_crop.json")
    if not os.path.exists(gm_path):
        raise FileNotFoundError(f"grid_metadata_crop.json not found in {event_folder}")
    gm = json.load(open(gm_path))
    sel = gm["selected_dates"]
    t = gm["transform"]           # [px, 0, W, 0, -px, N, 0, 0, 1]
    px, W, N = t[0], t[2], t[5]
    w = gm.get("original_width") or gm["n_cols"] * gm["chunk_size"]
    h = gm.get("original_height") or gm["n_rows"] * gm["chunk_size"]
    E = W + w * px
    S = N - h * abs(t[4])
    bbox = [W, S, E, N]
    results = {"selected_dates": sel}
    return results, bbox, event_folder


def validate_event(event_folder, year=None, collection="10.1", reference="mapbiomas"):
    """Convenience entry: load an event and run the requested reference validator.

    reference: 'mapbiomas' (only one implemented so far).
    """
    results, bbox, output_dir = load_event(event_folder)
    W, S, E, N = bbox
    print(f"Event: {event_folder}")
    print(f"  selected_dates: {results['selected_dates']}")
    print(f"  bbox (W,S,E,N): {W:.5f}, {S:.5f}, {E:.5f}, {N:.5f}")

    if reference == "mapbiomas":
        if not is_brazil(bbox):
            print(f"  ⚠ bbox is outside MapBiomas-Brazil coverage; running anyway "
                  f"(pass a Brazil AOI for meaningful results).")
        return run_mapbiomas_validation(results, bbox, output_dir,
                                        year=year, collection=collection)
    raise ValueError(f"Unknown reference '{reference}' (implemented: mapbiomas)")


# --- Region resolution -----------------------------------------------------
# Networks live in MAPBIOMAS_NETWORKS (defined near the top, from the official
# toolkit). 'auto' detects the network from the AOI centroid (GAUL country
# point-in-polygon, with a tight-bbox fallback if Earth Engine is unavailable).
_REGION_ALIASES = {"br": "brazil", "bo": "bolivia", "ec": "ecuador", "pe": "peru",
                   "co": "colombia", "ve": "venezuela", "uy": "uruguay",
                   "py": "paraguay", "cl": "chile", "ar": "argentina",
                   "amazonia": "amazon", "raisg": "amazon"}

# GAUL ADM0_NAME prefix -> network (dedicated country networks preferred).
_COUNTRY_TO_NETWORK = {
    "Brazil": "brazil", "Bolivia": "bolivia", "Ecuador": "ecuador",
    "Peru": "peru", "Colombia": "colombia", "Venezuela": "venezuela",
    "Uruguay": "uruguay", "Paraguay": "paraguay", "Chile": "chile",
    "Argentina": "argentina", "Indonesia": "indonesia",
    # countries with no dedicated network fall back to pan-Amazon:
    "Guyana": "amazon", "Suriname": "amazon", "French Guiana": "amazon",
}

# Tight per-network bounding extents [W,S,E,N] for the no-EE fallback, ordered by
# priority (dedicated country networks first; pan-regional last). First containing
# match wins -> most-specific legend (Brazil's classification9 > country > regional).
_NETWORK_EXTENTS = [
    ("brazil",    [-74.0, -34.0,  -34.0,   5.5]),
    ("bolivia",   [-69.7, -22.9,  -57.4,  -9.6]),
    ("ecuador",   [-81.1,  -5.1,  -75.1,   1.6]),
    ("peru",      [-81.4, -18.4,  -68.6,  -0.0]),
    ("colombia",  [-79.1,  -4.3,  -66.8,  12.6]),
    ("venezuela", [-73.4,   0.6,  -59.8,  12.3]),
    ("uruguay",   [-58.5, -35.0,  -53.0, -30.0]),
    ("paraguay",  [-62.7, -27.7,  -54.2, -19.2]),
    ("chile",     [-75.8, -56.0,  -66.4, -17.5]),
    ("argentina", [-73.6, -55.1,  -53.6, -21.8]),
    ("indonesia", [ 95.0, -11.1,  141.1,   6.1]),
    ("amazon",    [-79.7, -21.0,  -44.0,   8.6]),   # pan-Amazon fallback
]


def detect_network(lon, lat):
    """Return (network, reason) for an AOI centroid, or (None, reason) if outside
    all MapBiomas networks. Tries GAUL country point-in-polygon first (accurate),
    falls back to tight bounding extents if Earth Engine is unavailable."""
    # 1) authoritative: GAUL country boundary containing the point
    try:
        import ee
        try:
            ee.Initialize()
        except Exception:
            pass
        pt = ee.Geometry.Point([lon, lat])
        fc = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0").filterBounds(pt)
        names = fc.aggregate_array("ADM0_NAME").getInfo()
        if names:
            country = names[0]
            for prefix, net in _COUNTRY_TO_NETWORK.items():
                if country.startswith(prefix):
                    return net, f"GAUL country '{country}'"
            return None, f"GAUL country '{country}' has no MapBiomas network"
    except Exception as e:
        print(f"  [auto-detect] GAUL unavailable ({str(e)[:60]}); using bbox fallback")
    # 2) fallback: first containing tight extent (priority-ordered)
    for net, (w, s, e, n) in _NETWORK_EXTENTS:
        if w <= lon <= e and s <= lat <= n:
            return net, f"bbox-extent fallback ({net})"
    return None, "outside all MapBiomas network extents"


def resolve_region(region, bbox):
    """Resolve a region key -> network name. 'auto' = detect from AOI centroid.
    An explicit region always overrides auto-detection."""
    region = (region or "auto").lower().replace("mapbiomas-", "").replace("-", "_")
    region = _REGION_ALIASES.get(region, region)
    if region != "auto":                       # manual override wins
        if region not in MAPBIOMAS_NETWORKS:
            raise ValueError(f"Unknown region '{region}'. Known: {sorted(MAPBIOMAS_NETWORKS)}")
        return region
    W, S, E, N = bbox
    lon, lat = (W + E) / 2.0, (S + N) / 2.0
    net, reason = detect_network(lon, lat)
    print(f"  [auto-detect] centroid ({lon:.3f},{lat:.3f}) -> network={net} [{reason}]")
    if net is None:
        raise ValueError(f"No MapBiomas coverage for this AOI (centroid {lon:.3f},"
                         f"{lat:.3f}); specify a different reference or --region.")
    return net


def validate_event_harmonized(event_folder, year=None, collection="10.1",
                              region="auto"):
    """One-call MapBiomas validation with the CANONICAL harmonized-Other scoring,
    for ANY MapBiomas network (brazil/bolivia/ecuador/peru/...).

    Downloads + grid-aligns MapBiomas <region>/<year> if not present, then runs the
    metrics-only harmonized re-run -> canonical / strict_13col (+ silv_as_other).
    Year MUST be within the network's coverage (plan §10.3 year-match)."""
    results, bbox, output_dir = load_event(event_folder)
    sel = results["selected_dates"]
    t2_year = _get_validation_year(sel)   # year of the CENTRAL (T2) frame
    if year is None:
        year = t2_year
        year_rule = f"auto from T2 central frame {sel[1]} (austral-summer crop-year rule)"
    else:
        year_rule = "manual --ref-year override"
    W, S, E, N = bbox
    try:
        network = resolve_region(region, bbox)
        asset_id, band_name, coll_label = resolve_network_asset(network, year)
    except ValueError as e:
        print(f"  ⚠ {e}")
        return None
    print(f"Event: {event_folder}")
    print(f"  selected_dates (T1,T2,T3): {sel}")
    print(f"  bbox (W,S,E,N): {W:.5f}, {S:.5f}, {E:.5f}, {N:.5f}")
    print(f"  region='{region}' -> network='{network}' (collection {coll_label})")
    print(f"  ref_year={year}  [{year_rule}]  -> band {band_name}")
    if network != "brazil":
        print(f"  NOTE: '{network}' uses the unified MapBiomas legend; any country-"
              f"specific codes not in the reclass table are EXCLUDED + reported "
              f"(soybean/cotton metrics stay valid; OA is conditional on those).")

    val_dir = os.path.join(output_dir, "validation")
    clipped = os.path.join(val_dir, f"MapBiomas_{year}_clipped.tif")
    if os.path.exists(clipped):
        print(f"  Using existing {os.path.basename(clipped)}")
    else:
        ref_path = download_mapbiomas(bbox, year, output_dir,
                                      collection=collection, region=network)
        if ref_path is None:
            print("  ⚠ MapBiomas download failed; aborting.")
            return None
        if clip_reference_to_prediction(ref_path, output_dir, year, "MapBiomas") is None:
            print("  ⚠ clip/reproject failed; aborting.")
            return None
    return rerun_metrics_harmonized(event_folder, year=year, collection=coll_label,
                                    region=network)


# ===========================================================================
# Reference-provider abstraction (multi-source seam; MapBiomas now, WorldCereal next)
# ===========================================================================
# Each provider plugs into the SAME auto-detect + ref-year interface:
#   detect(lon,lat) -> (zone, reason);  resolve_asset(zone,year) -> (asset,band,label);
#   validate(event_folder, year, region) -> metrics dict.
REFERENCE_PROVIDERS = {
    "mapbiomas": {
        "detect": detect_network,
        "resolve_asset": resolve_network_asset,
        "validate": validate_event_harmonized,
    },
    # TODO(worldcereal): second provider. GEE ESA/WorldCereal/2021/MODELS/v100 (2021
    #   ONLY); binary products maize/wintercereals/temporarycrops; global AEZ coverage.
    #   reclass: maize->Corn(2), wintercereals->WinterWheat(7, partial), temporarycrops
    #   ->cropland-extent. Reuse detect/ref-year seam; do NOT implement yet.
}


def get_reference_provider(name):
    p = REFERENCE_PROVIDERS.get(name)
    if p is None:
        raise ValueError(f"Unknown reference provider '{name}'. "
                         f"Available: {sorted(REFERENCE_PROVIDERS)} (worldcereal: TODO).")
    return p


def resolve_only(event_folder, region="auto", year=None):
    """DRY-RUN: report the auto-detected network, ref_year (T2 rule, coverage-clamped),
    and reclass mode for an event WITHOUT downloading or validating anything."""
    results, bbox, _ = load_event(event_folder)
    sel = results["selected_dates"]
    t2_year = _get_validation_year(sel)
    yr = year if year is not None else t2_year
    rule = "manual override" if year is not None else f"T2 central frame {sel[1]}"
    W, S, E, N = bbox
    print(f"RESOLVE-ONLY  {os.path.basename(os.path.normpath(event_folder))}")
    print(f"  dates (T1,T2,T3): {sel}")
    print(f"  centroid: ({(W+E)/2:.3f}, {(S+N)/2:.3f})")
    try:
        net = resolve_region(region, bbox)
        asset, band, coll = resolve_network_asset(net, yr)
    except ValueError as e:
        print(f"  ⚠ {e}")
        return None
    y0, y1 = MAPBIOMAS_NETWORKS[net]["years"]
    print(f"  network: {net} (collection {coll}, coverage {y0}-{y1})")
    print(f"  ref_year: {yr}  [{rule}]  -> band {band}")
    print(f"  asset: {asset}")
    print(f"  reclass: unified MapBiomas legend; silviculture(9)->Forest; "
          f"crops->Other except Soybean(39)->Soybeans & Cotton(62)->Cotton "
          f"(Corn/WWheat/Alfalfa/Fallow/Sorghum not adjudicable; harmonized-Other on Other)")
    return {"network": net, "ref_year": yr, "asset": asset, "band": band}


def _cli():
    ap = argparse.ArgumentParser(description="Extra reference validators (MapBiomas) for the Prithvi crop OOD eval.")
    ap.add_argument("event_folder", help="path to a crop_pipeline_output_* folder")
    ap.add_argument("--year", "--ref-year", dest="year", type=int, default=None,
                    help="reference year override (default: auto from T2 central frame)")
    ap.add_argument("--resolve-only", action="store_true",
                    help="DRY-RUN: print auto-detected network + ref_year + reclass; no download/validate")
    ap.add_argument("--collection", default="10.1",
                    help="MapBiomas collection tag: 10.1 (default) or 10")
    ap.add_argument("--reference", default="mapbiomas", choices=["mapbiomas"],
                    help="reference dataset")
    ap.add_argument("--rerun-silviculture", action="store_true",
                    help="METRICS-ONLY: recompute canonical (silv->Forest) + "
                         "silv_as_other (silv->Other) from SAVED rasters; no download/inference")
    ap.add_argument("--rerun-harmonized", action="store_true",
                    help="METRICS-ONLY: recompute canonical (harmonized-Other) + "
                         "strict_13col from SAVED rasters; no download/inference")
    ap.add_argument("--validate-harmonized", action="store_true",
                    help="DOWNLOAD MapBiomas <year> if needed, then run canonical "
                         "harmonized-Other scoring (canonical/strict_13col/silv_as_other)")
    ap.add_argument("--region", default="auto",
                    help="MapBiomas region/network: auto|brazil|bolivia|ecuador|peru|"
                         "colombia|venezuela|uruguay|paraguay|chile|argentina|chaco|pampa|amazon")
    a = ap.parse_args()

    if a.resolve_only:
        out = resolve_only(a.event_folder, region=a.region, year=a.year)
        return 0 if out else 1

    if a.validate_harmonized:
        out = validate_event_harmonized(a.event_folder, year=a.year,
                                        collection=a.collection, region=a.region)
        return 0 if out else 1

    if a.rerun_harmonized:
        out = rerun_metrics_harmonized(a.event_folder, year=a.year,
                                       collection=a.collection, region=a.region)
        return 0 if out else 1

    if a.rerun_silviculture:
        out = rerun_metrics_silviculture(a.event_folder, year=a.year,
                                         collection=a.collection)
        return 0 if out else 1

    m = validate_event(a.event_folder, year=a.year, collection=a.collection,
                       reference=a.reference)
    if m and m.get("exclude"):
        ex = m["exclude"]
        soy = ex["per_class"].get("Soybeans", {})
        print("\n" + "#" * 60)
        print("  HEADLINE (exclude approach)")
        print(f"  OA={ex['overall_accuracy']:.4f}  Kappa={ex['kappa']:.4f}  "
              f"F1-macro={ex['f1_macro']:.4f}")
        print(f"  Soybean: P={soy.get('precision')}  R={soy.get('recall')}  "
              f"F1={soy.get('f1_score')}  (ref px={soy.get('support_ref'):,})")
        print("#" * 60)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(_cli())
