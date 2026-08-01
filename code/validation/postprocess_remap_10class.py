#!/usr/bin/env python3
"""
Prithvi-EO-V2 Crop Classification - 13 to 10 Class Remap Postprocessing.

Iterates over all event folders, applies 13->10 class remap to predictions and
references, recomputes metrics, generates figures, writes cross-event summary.

Class merge:
  Forest(1) + Wetlands(4)         -> Forest/Wetland(1)
  Alfalfa(8) + Fallow/Idle(9)     -> Hay/Idle(7)
  Sorghum(11) + Other(12)         -> Other Cropland(9)
  Others remap to 0..6,8 with the same semantics.

Usage:
  python postprocess_remap_10class.py
  python postprocess_remap_10class.py --event crop_pipeline_output_Alabama
  python postprocess_remap_10class.py --no-figures

Per event (in event folder):
  final_products_10class/
    crop_classification_10class.tif (+ .png + summary_10class.json)
    crop_prediction_stitched_10class.tif
    crop_comprehensive_visualization_10class.png
    prediction_vs_validations_10class.png
    prediction_13_vs_10_class.png
  validation_10class/
    {ref}_*_reclassified_10class[_variant].tif
    {ref}_validation_metrics_10class[_variant]_{year}.json
    {ref}_validation_per_class_10class[_variant]_{year}.csv
    {ref}_confusion_matrix_10class[_variant]_{year}.csv
    {ref}_validation_10class[_variant]_{year}.png
    {ref}_spatial_agreement_10class[_variant]_{year}.png

Cross-event (in /path/to/r2o/r2o_crop/postprocess_10class_summary/):
  all_events_metrics.csv, per_class_f1_10class.csv,
  oa_comparison.png, f1_macro_comparison.png, per_class_f1_heatmap.png,
  summary_statistics.json, summary_report.txt
"""
import os, re, sys, json, csv, argparse, datetime
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject as rio_reproject, Resampling
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
from sklearn.metrics import (confusion_matrix, accuracy_score, cohen_kappa_score,
                             f1_score, classification_report)

# ============================================================
# CONFIG
# ============================================================
DEFAULT_BASE_DIRS = ["/path/to/r2o/r2o_crop/examples",
                     "/path/to/r2o/r2o_crop/temporal_examples"]
SUMMARY_DIR = "/path/to/r2o/r2o_crop/postprocess_10class_summary"

REMAP = {0:0, 1:1, 2:2, 3:3, 4:1, 5:4, 6:5, 7:6, 8:7, 9:7, 10:8, 11:9, 12:9, 255:255}

CLASS_NAMES_10 = {0:"Natural Vegetation", 1:"Forest/Wetland", 2:"Corn", 3:"Soybeans",
                  4:"Developed/Barren", 5:"Open Water", 6:"Winter Wheat", 7:"Hay/Idle",
                  8:"Cotton", 9:"Other Cropland"}
CLASS_COLORS_10 = ['#2ca02c','#006400','#FFD700','#8B4513','#808080','#0000FF',
                   '#DAA520','#9370DB','#FF6347','#C0C0C0']
NUM_10 = 10

CLASS_NAMES_13 = {0:"Natural Vegetation", 1:"Forest", 2:"Corn", 3:"Soybeans",
                  4:"Wetlands", 5:"Developed/Barren", 6:"Open Water", 7:"Winter Wheat",
                  8:"Alfalfa", 9:"Fallow/Idle", 10:"Cotton", 11:"Sorghum", 12:"Other"}
CLASS_COLORS_13 = ['#2ca02c','#006400','#FFD700','#8B4513','#00CED1','#808080','#0000FF',
                   '#DAA520','#9370DB','#F5DEB3','#FF6347','#FF8C00','#C0C0C0']
NUM_13 = 13

PIXEL_KM2 = 0.0009
PIXEL_HA = 0.09

# ============================================================
# CORE: REMAP, METRICS, GEO HELPERS
# ============================================================
def build_lut(remap=REMAP):
    lut = np.full(256, 255, dtype=np.uint8)
    for o, n in remap.items():
        lut[o] = n
    return lut

def remap_raster(src, dst, lut):
    with rasterio.open(src) as s:
        data = s.read(1); prof = s.profile.copy(); tr = s.transform
    out = lut[data.astype(np.uint8)]
    prof.update(dtype='uint8', nodata=255, count=1)
    with rasterio.open(dst, 'w', **prof) as d:
        d.write(out, 1)
    return out, tr

def compute_metrics(pred, ref):
    valid = (pred != 255) & (ref != 255)
    if not valid.any():
        return None
    yt, yp = ref[valid], pred[valid]
    present = sorted(set(np.unique(yt).tolist()) | set(np.unique(yp).tolist()))
    names = [CLASS_NAMES_10.get(int(c), f"C{c}") for c in present]
    rep = classification_report(yt, yp, labels=present, target_names=names,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=present)
    return {
        'overall_accuracy': round(float(accuracy_score(yt, yp)), 4),
        'kappa': round(float(cohen_kappa_score(yt, yp)), 4),
        'f1_macro': round(float(f1_score(yt, yp, average='macro', zero_division=0)), 4),
        'f1_weighted': round(float(f1_score(yt, yp, average='weighted', zero_division=0)), 4),
        'n_valid_pixels': int(valid.sum()),
        'n_total_pixels': int(pred.size),
        'present_classes': [int(c) for c in present],
        'class_names': names,
        'per_class': {n: {'class_id': int(c),
                          'precision': round(float(rep[n]['precision']), 4),
                          'recall': round(float(rep[n]['recall']), 4),
                          'f1_score': round(float(rep[n]['f1-score']), 4),
                          'support_ref': int(rep[n]['support']),
                          'predicted_count': int((yp == c).sum())}
                      for c, n in zip(present, names)},
        'confusion_matrix': cm.tolist(),
    }

def load_baseline(json_path):
    if not os.path.exists(json_path):
        return None
    try:
        d = json.load(open(json_path))
        return {k: d.get(k) for k in ('overall_accuracy','kappa','f1_macro','f1_weighted','n_valid_pixels')}
    except Exception:
        return None

def deltas(b, a):
    if not b or not a:
        return None
    return {f'delta_{k}': round(a[k] - b[k], 4)
            for k in ('overall_accuracy','kappa','f1_macro','f1_weighted')
            if b.get(k) is not None and a.get(k) is not None}

def geo_extent(transform, h, w):
    l = transform.c; r = l + w * transform.a
    t = transform.f; b = t + h * transform.e
    lat = (t + b) / 2.0
    asp = 1.0 / np.cos(np.radians(lat)) if abs(lat) < 89 else 1.0
    return [l, r, b, t], asp

def panel_dims(transform, h, w, base_w=6.5, min_h=2.2, max_h=10.0):
    """Panel (width, height) in inches matching the geographic aspect of the data.
    Uses 1/cos(lat) latitude correction so 1km of latitude renders the same as
    1km of longitude. This matches chunk 8's `aspect = 1/cos(lat)` display."""
    if h <= 0 or w <= 0:
        return base_w, base_w
    ext, asp = geo_extent(transform, h, w)
    lon_r = ext[1] - ext[0]
    lat_r = ext[3] - ext[2]
    if lat_r <= 0 or lon_r <= 0:
        return base_w, base_w
    # Effective display W:H ratio = lon_r / (lat_r * (1/cos(lat))) = lon_r * cos(lat) / lat_r
    wh = lon_r / (lat_r * asp)
    panel_h = base_w / wh if wh > 0 else base_w
    return base_w, max(min_h, min(panel_h, max_h))

def _display_epsg(center_lon, center_lat):
    """Local UTM EPSG code for given lat/lon center. UTM keeps meridian
    convergence small (under ~2 degrees) within each zone, so PLSS-aligned
    fields render close to vertical regardless of region. Avoids the large
    rotations that continental projections (Albers/LAEA) introduce far from
    their central meridians."""
    zone = int((center_lon + 180) / 6) + 1
    zone = max(1, min(60, zone))
    return f"EPSG:{32600 + zone}" if center_lat >= 0 else f"EPSG:{32700 + zone}"

def to_utm(arr, transform, src_crs='EPSG:4326', resampling=None, fill=255):
    """Reproject raster from lat/lon to a projection where fields appear straight.
    Returns (arr_proj, transform_proj). Despite the name, picks Albers/LAEA/UTM
    by region; UTM is only the fallback for areas outside the major reference
    datasets' coverage.
    Handles 2D categorical (default nearest) and 3D RGB (pass Resampling.bilinear)."""
    if resampling is None:
        resampling = Resampling.nearest
    if arr.ndim == 2:
        h, w = arr.shape
    else:
        _, h, w = arr.shape
    left, top = transform.c, transform.f
    right = left + w * transform.a
    bottom = top + h * transform.e
    target = _display_epsg((left + right) / 2, (top + bottom) / 2)
    dst_tr, dst_w, dst_h = calculate_default_transform(
        src_crs, target, w, h, left, bottom, right, top)
    if arr.ndim == 2:
        dst = np.full((dst_h, dst_w), fill, dtype=arr.dtype)
        rio_reproject(source=arr, destination=dst,
                      src_transform=transform, src_crs=src_crs,
                      dst_transform=dst_tr, dst_crs=target, resampling=resampling)
    else:
        bands = arr.shape[0]
        dst = np.zeros((bands, dst_h, dst_w), dtype=arr.dtype)
        for b in range(bands):
            rio_reproject(source=arr[b], destination=dst[b],
                          src_transform=transform, src_crs=src_crs,
                          dst_transform=dst_tr, dst_crs=target, resampling=resampling)
    return dst, dst_tr

def utm_extent_km(transform, h, w):
    """[left, right, bottom, top] in kilometres for a projected (metric) transform."""
    left, top = transform.c, transform.f
    right = left + w * transform.a
    bottom = top + h * transform.e
    return [left / 1000, right / 1000, bottom / 1000, top / 1000]

def doy_to_date(ds):
    if not ds or len(ds) < 7: return ds
    try:
        return (datetime.datetime(int(ds[:4]), 1, 1) +
                datetime.timedelta(days=int(ds[4:]) - 1)).strftime("%Y-%m-%d")
    except Exception:
        return ds

def find_dates(ev_path):
    j = os.path.join(ev_path, 'pipeline_results_summary.json')
    if os.path.exists(j):
        try:
            d = json.load(open(j))
            if d.get('dates') and len(d['dates']) >= 3:
                return d['dates'][:3]
        except Exception: pass
    bd = os.path.join(ev_path, 'individual_bands')
    if not os.path.isdir(bd): return None
    rs = sorted(m.group(1) for m in
                (re.match(r'HLS_RGB_(\d{7})\.tif$', f) for f in os.listdir(bd)) if m)
    return rs[:3] if len(rs) >= 3 else None

# ============================================================
# IO
# ============================================================
def write_per_class_csv(m, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class_id','class_name','precision','recall','f1_score','support_ref','predicted_count'])
        for n, s in sorted(m['per_class'].items(), key=lambda x: x[1]['class_id']):
            w.writerow([s['class_id'], n, s['precision'], s['recall'], s['f1_score'],
                        s['support_ref'], s['predicted_count']])

def write_confmat_csv(m, path):
    cm = np.array(m['confusion_matrix']); names = m['class_names']
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ref\\pred'] + names)
        for i, r in enumerate(names):
            w.writerow([r] + cm[i].tolist())

def save_summary_10(pred, out_dir, ev_name):
    valid = int((pred != 255).sum()); total = int(pred.size)
    cs = {}
    for c in range(NUM_10):
        n = int((pred == c).sum())
        cs[CLASS_NAMES_10[c]] = {'class_id': c, 'pixels': n,
                                 'percentage': round(n / valid * 100, 2) if valid else 0.0,
                                 'area_km2': round(n * PIXEL_KM2, 2),
                                 'area_ha': round(n * PIXEL_HA, 2)}
    s = {'event': ev_name, 'num_classes': NUM_10,
         'pixels': {'total': total, 'valid': valid, 'masked_or_nodata': total - valid},
         'area_km2': {'total': round(total * PIXEL_KM2, 2), 'valid': round(valid * PIXEL_KM2, 2)},
         'percentages': {'valid_data': round(valid / total * 100, 2) if total else 0.0},
         'class_statistics': cs}
    json.dump(s, open(os.path.join(out_dir, 'crop_summary_10class.json'), 'w'), indent=2)
    return s

# ============================================================
# DISCOVERY
# ============================================================
def discover_events(base_dirs):
    evs = []
    for bd in base_dirs:
        if not os.path.isdir(bd): continue
        for e in sorted(os.listdir(bd)):
            full = os.path.join(bd, e)
            if (os.path.isdir(full) and e.startswith('crop_pipeline_output')
                and os.path.exists(os.path.join(full, 'final_products', 'crop_classification.tif'))):
                evs.append((e, full))
    return evs

def discover_refs(ev_path):
    val = os.path.join(ev_path, 'validation')
    if not os.path.isdir(val): return {}
    files = os.listdir(val); refs = {}
    # CDL
    for f in files:
        m = re.match(r'cdl_validation_metrics_(\d{4})\.json$', f)
        if m and f"CDL_{m.group(1)}_reclassified_13class.tif" in files:
            y = m.group(1)
            refs[f'cdl_{y}'] = {'name':'cdl', 'label':'CDL', 'year':y, 'variant':None,
                                'reclassified': os.path.join(val, f"CDL_{y}_reclassified_13class.tif"),
                                'metrics': os.path.join(val, f)}
    # AAFC, EUCROPMAP, CLMS_CT
    for ds, lab in [('aafc','AAFC'), ('eucropmap','EUCROPMAP'), ('clms_ct','CLMS_CT')]:
        for var in ['merge', 'exclude']:
            pat = re.compile(rf'{ds}_validation_metrics_{var}_(\d{{4}})\.json$')
            for f in files:
                m = pat.match(f)
                if not m: continue
                y = m.group(1)
                recl = f"{lab}_{y}_reclassified_{var}.tif"
                if recl in files:
                    refs[f'{ds}_{var}_{y}'] = {'name':ds, 'label':lab, 'year':y, 'variant':var,
                                               'reclassified': os.path.join(val, recl),
                                               'metrics': os.path.join(val, f)}
    return refs

# ============================================================
# PLOT HELPERS
# ============================================================
def cmap_norm(n_classes):
    if n_classes == NUM_10:
        return ListedColormap(CLASS_COLORS_10), BoundaryNorm(list(range(NUM_10 + 1)), NUM_10)
    return ListedColormap(CLASS_COLORS_13), BoundaryNorm(list(range(NUM_13 + 1)), NUM_13)

def legend_handles(n_classes):
    if n_classes == NUM_10:
        return [mpatches.Patch(color=CLASS_COLORS_10[i], label=f"{i}: {CLASS_NAMES_10[i]}") for i in range(NUM_10)]
    return [mpatches.Patch(color=CLASS_COLORS_13[i], label=f"{i}: {CLASS_NAMES_13[i]}") for i in range(NUM_13)]

def show_class_map(ax, arr, n_classes, transform=None):
    """Display a categorical class raster with lat/lon axes and proper geographic
    aspect (1/cos(lat)). Matches chunk 8's plot_validation panels exactly."""
    cmap, norm = cmap_norm(n_classes)
    masked = np.ma.masked_where(arr == 255, arr)
    if transform is not None:
        ext, asp = geo_extent(transform, *arr.shape)
        ax.imshow(masked, cmap=cmap, norm=norm, extent=ext, aspect=asp,
                  interpolation='nearest')
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    else:
        ax.imshow(masked, cmap=cmap, norm=norm, interpolation='nearest')
        ax.axis('off')

# ============================================================
# PER-EVENT FIGURES
# ============================================================
def plot_class_map(arr, out, title, transform=None):
    if transform is not None:
        pw, ph = panel_dims(transform, *arr.shape, base_w=10)
        figsize = (pw, ph)
    else:
        figsize = (12, 10)
    fig, ax = plt.subplots(figsize=figsize)
    show_class_map(ax, arr, NUM_10, transform)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(handles=legend_handles(NUM_10), loc='upper right',
              bbox_to_anchor=(1.32, 1), fontsize=9, title='Classes')
    plt.tight_layout(); plt.savefig(out, dpi=200, bbox_inches='tight'); plt.close()

def plot_validation_panel(pred, ref, m, out, ev_name, ref_label, year, transform=None):
    cm = np.array(m['confusion_matrix']); names = m['class_names']; n = len(names)
    cm_n = np.zeros_like(cm, dtype=float)
    rs = cm.sum(axis=1, keepdims=True)
    nz = rs.flatten() > 0
    cm_n[nz] = cm[nz] / rs[nz]
    if transform is not None:
        pw, ph = panel_dims(transform, *pred.shape, base_w=8.0, min_h=3.0)
    else:
        pw, ph = 8.0, 6.0
    confmat_w = max(ph, 5.0)  # confmat keeps near-square readable size
    fig_w = confmat_w + 2 * pw
    fig_h = max(ph, confmat_w) + 1.5
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 3, width_ratios=[confmat_w, pw, pw])
    ax0 = fig.add_subplot(gs[0])
    im = ax0.imshow(cm_n, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    ax0.set_xticks(range(n)); ax0.set_yticks(range(n))
    ax0.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax0.set_yticklabels(names, fontsize=9)
    ax0.set_xlabel('Predicted'); ax0.set_ylabel('Reference')
    ax0.set_title(f"Confusion Matrix\nOA={m['overall_accuracy']:.3f} K={m['kappa']:.3f} F1m={m['f1_macro']:.3f}",
                  fontsize=11, fontweight='bold')
    for i in range(n):
        for j in range(n):
            v = cm_n[i, j]
            if v >= 0.005:
                ax0.text(j, i, f"{v:.2f}", ha='center', va='center',
                         color='white' if v > 0.5 else 'black', fontsize=7)
    plt.colorbar(im, ax=ax0, shrink=0.8, label='Proportion')
    ax1 = fig.add_subplot(gs[1])
    show_class_map(ax1, pred, NUM_10, transform)
    ax1.set_title('Model Prediction (10-class)', fontsize=11, fontweight='bold')
    ax2 = fig.add_subplot(gs[2])
    show_class_map(ax2, ref, NUM_10, transform)
    ax2.set_title(f'{ref_label} {year} (10-class)', fontsize=11, fontweight='bold')
    fig.legend(handles=legend_handles(NUM_10), loc='lower center', ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    plt.suptitle(f'{ev_name}  |  {ref_label} {year}  |  10-class',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout(); plt.savefig(out, dpi=180, bbox_inches='tight'); plt.close()

def plot_spatial_agreement(pred, ref, out, ev_name, ref_label, year, transform=None):
    valid = (pred != 255) & (ref != 255)
    agree = np.zeros(pred.shape, dtype=np.uint8)
    agree[valid & (pred == ref)] = 1
    agree[valid & (pred != ref)] = 2
    nc, ni, ne = int((agree==1).sum()), int((agree==2).sum()), int((agree==0).sum())
    pc = nc/max(nc+ni, 1)*100; pi = ni/max(nc+ni, 1)*100
    if transform is not None:
        pw, ph = panel_dims(transform, *pred.shape, base_w=9.0, min_h=4.0)
    else:
        pw, ph = 10.0, 9.0
    fig, axes = plt.subplots(1, 2, figsize=(2 * pw, ph + 0.5))
    ag_cmap = ListedColormap(['#dddddd', '#2ca02c', '#d62728'])
    ag_norm = BoundaryNorm([0, 1, 2, 3], 3)
    if transform is not None:
        ext, asp = geo_extent(transform, *pred.shape)
        axes[0].imshow(agree, cmap=ag_cmap, norm=ag_norm, extent=ext, aspect=asp,
                       interpolation='nearest')
        axes[0].set_xlabel('Longitude'); axes[0].set_ylabel('Latitude')
    else:
        axes[0].imshow(agree, cmap=ag_cmap, norm=ag_norm,
                       interpolation='nearest'); axes[0].axis('off')
    axes[0].set_title(f'Spatial Agreement ({ref_label} {year})', fontsize=12, fontweight='bold')
    axes[0].legend(handles=[
        mpatches.Patch(color='#2ca02c', label=f'Correct ({nc:,}, {pc:.1f}%)'),
        mpatches.Patch(color='#d62728', label=f'Incorrect ({ni:,}, {pi:.1f}%)'),
        mpatches.Patch(color='#dddddd', label=f'Excluded ({ne:,})')], loc='lower left', fontsize=9)
    err = valid & (pred != ref)
    if err.any():
        codes = ref[err].astype(np.int32) * 100 + pred[err].astype(np.int32)
        uc, cnts = np.unique(codes, return_counts=True)
        order = np.argsort(-cnts); topn = min(8, len(order))
        em = np.full(pred.shape, -1, dtype=np.int32); handles = []
        pal = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#a65628','#f781bf','#999999']
        for k in range(topn):
            code = uc[order[k]]; cnt = cnts[order[k]]
            tc, prc = code // 100, code % 100
            if tc == 255 or prc == 255: continue
            em[(ref == tc) & (pred == prc) & valid] = k
            handles.append(mpatches.Patch(color=pal[k],
                label=f"{CLASS_NAMES_10.get(int(tc),f'C{tc}')}->{CLASS_NAMES_10.get(int(prc),f'C{prc}')} ({int(cnt):,})"))
        em_d = np.ma.masked_where(em < 0, em)
        if transform is not None:
            axes[1].imshow(em_d, cmap=ListedColormap(pal[:topn]), vmin=0, vmax=topn-1,
                           extent=ext, aspect=asp, interpolation='nearest')
            axes[1].set_xlabel('Longitude'); axes[1].set_ylabel('Latitude')
        else:
            axes[1].imshow(em_d, cmap=ListedColormap(pal[:topn]), vmin=0, vmax=topn-1,
                           interpolation='nearest'); axes[1].axis('off')
        axes[1].legend(handles=handles, loc='lower left', fontsize=8)
    else:
        axes[1].text(0.5, 0.5, 'No errors', ha='center', va='center', transform=axes[1].transAxes, fontsize=14)
        axes[1].axis('off')
    axes[1].set_title(f'Top Error Types ({ref_label} {year})', fontsize=12, fontweight='bold')
    plt.suptitle(f'{ev_name}  |  10-class', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout(); plt.savefig(out, dpi=180, bbox_inches='tight'); plt.close()

def plot_comprehensive(ev_name, ev_path, out, summary_10):
    dates = find_dates(ev_path)
    if not dates: return False
    bd = os.path.join(ev_path, 'individual_bands')
    fp = os.path.join(ev_path, 'final_products')
    fp10 = os.path.join(ev_path, 'final_products_10class')
    mf = os.path.join(fp, 'mask_layer.tif'); cf = os.path.join(fp, 'crop_confidence.tif')
    m10 = os.path.join(fp10, 'crop_classification_10class.tif')
    u10 = os.path.join(fp10, 'crop_prediction_stitched_10class.tif')
    if not all(os.path.exists(p) for p in [m10, u10, mf]): return False
    with rasterio.open(m10) as s: _h, _w = s.height, s.width; _tr = s.transform
    pw, ph = panel_dims(_tr, _h, _w, base_w=7.0, min_h=2.5)
    cmap, norm = cmap_norm(NUM_10)
    fig, ax = plt.subplots(2, 4, figsize=(4 * pw, 2 * ph + 1.5))
    for i, ds in enumerate(dates[:3]):
        rf = os.path.join(bd, f'HLS_RGB_{ds}.tif'); lab = ['Early','Mid','Late'][i]
        if os.path.exists(rf):
            try:
                with rasterio.open(rf) as s:
                    ax[0,i].imshow(s.read().transpose(1, 2, 0))
            except Exception:
                ax[0,i].text(0.5, 0.5, 'err', ha='center', va='center', transform=ax[0,i].transAxes)
        else:
            ax[0,i].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax[0,i].transAxes, fontsize=14)
        ax[0,i].set_title(f'RGB - {lab}\n{doy_to_date(ds)}', fontsize=12, fontweight='bold')
        ax[0,i].axis('off')
    with rasterio.open(mf) as s: md = s.read(1)
    ax[0,3].imshow(md, cmap=ListedColormap(['white','red','orange','gray']),
                   vmin=0, vmax=3, interpolation='nearest')
    ax[0,3].set_title('Quality Mask', fontsize=12, fontweight='bold'); ax[0,3].axis('off')
    ax[0,3].legend(handles=[mpatches.Patch(color=c, label=l) for c, l in
                            zip(['white','red','orange','gray'], ['Clear','Cloud','Shadow','NoData'])],
                   loc='lower right', fontsize=8)
    with rasterio.open(u10) as s: um = s.read(1)
    ax[1,0].imshow(np.ma.masked_where(um == 255, um), cmap=cmap, norm=norm,
                   interpolation='nearest')
    ax[1,0].set_title('Unmasked (10-class)', fontsize=12, fontweight='bold'); ax[1,0].axis('off')
    with rasterio.open(m10) as s: mk = s.read(1)
    ax[1,1].imshow(np.ma.masked_where(mk == 255, mk), cmap=cmap, norm=norm,
                   interpolation='nearest')
    ax[1,1].set_title('Quality Masked (10-class)', fontsize=12, fontweight='bold'); ax[1,1].axis('off')
    if os.path.exists(cf):
        try:
            with rasterio.open(cf) as s: conf = s.read(1)
            im = ax[1,2].imshow(conf, cmap='RdYlGn', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax[1,2], shrink=0.8)
            v = conf[~np.isnan(conf)]
            if len(v) > 0:
                ax[1,2].text(0.02, 0.98, f'Mean: {v.mean():.3f}', transform=ax[1,2].transAxes,
                             va='top', bbox=dict(boxstyle='round', fc='white'))
        except Exception:
            ax[1,2].text(0.5, 0.5, 'err', ha='center', va='center', transform=ax[1,2].transAxes)
    else:
        ax[1,2].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax[1,2].transAxes, fontsize=14)
    ax[1,2].set_title('Confidence', fontsize=12, fontweight='bold'); ax[1,2].axis('off')
    ax[1,3].axis('off'); ax[1,3].set_title('Summary (10-class)', fontsize=12, fontweight='bold')
    cs = (summary_10 or {}).get('class_statistics', {})
    a_km2 = (summary_10 or {}).get('area_km2', {}).get('total', 0)
    v_pct = (summary_10 or {}).get('percentages', {}).get('valid_data', 0)
    lines = [f"Area: {a_km2:.1f} km\u00b2", f"Valid: {v_pct:.1f}%", '']
    for cn, st in sorted(cs.items(), key=lambda x: -x[1].get('percentage', 0)):
        if st.get('percentage', 0) > 0.1:
            lines.append(f"{cn}: {st['percentage']:.1f}% ({st.get('area_ha', 0):.0f} ha)")
    ax[1,3].text(0.05, 0.95, '\n'.join(lines), transform=ax[1,3].transAxes, va='top',
                 fontsize=10, family='monospace', bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.9))
    fig.legend(handles=legend_handles(NUM_10), loc='lower center', ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    plt.suptitle(f'Crop Pipeline (10-class) | {ev_name}\n{" / ".join(doy_to_date(d) for d in dates[:3])}',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout(); plt.savefig(out, dpi=200, bbox_inches='tight'); plt.close()
    return True

def parse_ref_filename(fname):
    base = fname.replace('.tif', '')
    parts = base.split('_reclassified_10class')
    head = parts[0]; var = parts[1].lstrip('_') if len(parts) > 1 else ''
    m = re.match(r'(.+)_(\d{4})$', head)
    return (m.group(1), m.group(2), var) if m else (head, '', var)

def plot_pred_vs_refs(ev_name, ev_path, out):
    fp10 = os.path.join(ev_path, 'final_products_10class')
    val10 = os.path.join(ev_path, 'validation_10class')
    pf = os.path.join(fp10, 'crop_classification_10class.tif')
    if not (os.path.exists(pf) and os.path.isdir(val10)): return False
    rfs = sorted(os.path.join(val10, f) for f in os.listdir(val10)
                 if f.endswith('.tif') and 'reclassified_10class' in f)
    if not rfs: return False
    with rasterio.open(pf) as s: pred = s.read(1); ptr = s.transform
    n = 1 + len(rfs); cols = min(n, 4); rows = (n + cols - 1) // cols
    pw, ph = panel_dims(ptr, *pred.shape, base_w=6.5, min_h=2.5)
    fig, axes = plt.subplots(rows, cols, figsize=(pw * cols, ph * rows + 1.5), squeeze=False)
    show_class_map(axes[0,0], pred, NUM_10, ptr)
    axes[0,0].set_title('Model Prediction (10-class)', fontsize=12, fontweight='bold')
    for i, rf in enumerate(rfs):
        idx = i + 1; r, c = divmod(idx, cols)
        try:
            with rasterio.open(rf) as s: ref = s.read(1); rtr = s.transform
            # If shape matches prediction, use prediction's transform to guarantee
            # both panels share the exact same geographic frame.
            tr_use = ptr if ref.shape == pred.shape else rtr
            show_class_map(axes[r, c], ref, NUM_10, tr_use)
            label, year, var = parse_ref_filename(os.path.basename(rf))
            t = label + (f' {year}' if year else '') + (f' ({var})' if var else '')
            axes[r, c].set_title(t, fontsize=12, fontweight='bold')
        except Exception as e:
            axes[r, c].text(0.5, 0.5, f'err: {str(e)[:40]}', ha='center', va='center',
                            transform=axes[r, c].transAxes)
    for k in range(n, rows * cols):
        r, c = divmod(k, cols); axes[r, c].axis('off')
    fig.legend(handles=legend_handles(NUM_10), loc='lower center', ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    plt.suptitle(f'{ev_name}  |  Prediction vs References (10-class)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout(); plt.savefig(out, dpi=180, bbox_inches='tight'); plt.close()
    return True

def plot_13_vs_10(ev_name, ev_path, out):
    p13 = os.path.join(ev_path, 'final_products', 'crop_classification.tif')
    p10 = os.path.join(ev_path, 'final_products_10class', 'crop_classification_10class.tif')
    if not (os.path.exists(p13) and os.path.exists(p10)): return False
    with rasterio.open(p13) as s: pr13 = s.read(1); tr = s.transform
    with rasterio.open(p10) as s: pr10 = s.read(1)
    pw, ph = panel_dims(tr, *pr13.shape, base_w=8.5, min_h=3.0)
    fig, axes = plt.subplots(1, 2, figsize=(2 * pw, ph + 2.5))
    show_class_map(axes[0], pr13, NUM_13, tr)
    axes[0].set_title('13-class (original)', fontsize=14, fontweight='bold')
    show_class_map(axes[1], pr10, NUM_10, tr)
    axes[1].set_title('10-class (merged)', fontsize=14, fontweight='bold')
    axes[0].legend(handles=legend_handles(NUM_13), loc='upper center',
                   bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=8,
                   title='13-class', title_fontsize=10)
    axes[1].legend(handles=legend_handles(NUM_10), loc='upper center',
                   bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=8,
                   title='10-class', title_fontsize=10)
    plt.suptitle(f'{ev_name}  |  13-class vs 10-class', fontsize=15, fontweight='bold', y=1.0)
    plt.tight_layout(); plt.savefig(out, dpi=180, bbox_inches='tight'); plt.close()
    return True

# ============================================================
# PROCESS EVENT
# ============================================================
def process_ref(pred_10, ptr, ri, out_dir, ev_name, figs, lut):
    label, year, var = ri['label'], ri['year'], ri['variant']
    suf = f"_{var}_{year}" if var else f"_{year}"
    name = ri['name']
    recl_name = f"{label}_{year}_reclassified_10class" + (f"_{var}.tif" if var else ".tif")
    print(f"    Remap ref -> {recl_name}")
    out_path = os.path.join(out_dir, recl_name)
    try:
        ref_10, rtr = remap_raster(ri['reclassified'], out_path, lut)
    except Exception as e:
        print(f"    ERR: {e}"); return None
    # Check geographic alignment with prediction
    if ref_10.shape != pred_10.shape:
        print(f"    WARN shape mismatch  pred={pred_10.shape}  ref={ref_10.shape}")
    if rtr != ptr:
        dx = (rtr.c - ptr.c) / max(abs(ptr.a), 1e-12)
        dy = (rtr.f - ptr.f) / max(abs(ptr.e), 1e-12)
        print(f"    WARN transform offset from prediction: dx={dx:+.3f} px  dy={dy:+.3f} px")
    # Crop to common shape for metrics + ensure saved 10-class TIF aligns to prediction grid
    needs_realign = (ref_10.shape != pred_10.shape) or (rtr != ptr)
    if ref_10.shape != pred_10.shape:
        h = min(pred_10.shape[0], ref_10.shape[0])
        w = min(pred_10.shape[1], ref_10.shape[1])
        p, r = pred_10[:h, :w], ref_10[:h, :w]
    else:
        p, r = pred_10, ref_10
    if needs_realign:
        # Re-save ref TIF using prediction's grid so plotting frames match
        with rasterio.open(ri['reclassified']) as src_ref:
            ref_crs = src_ref.crs
        h, w = r.shape
        prof = {'driver': 'GTiff', 'dtype': 'uint8', 'nodata': 255, 'count': 1,
                'width': w, 'height': h, 'transform': ptr, 'crs': ref_crs}
        with rasterio.open(out_path, 'w', **prof) as d:
            d.write(r, 1)
        print(f"    Re-saved ref TIF with prediction's transform")
    m = compute_metrics(p, r)
    if m is None:
        print("    No valid pixels"); return None
    base = load_baseline(ri['metrics']); ch = deltas(base, m)
    if base:
        d_oa = ch.get('delta_overall_accuracy', 0) if ch else 0
        d_f1 = ch.get('delta_f1_macro', 0) if ch else 0
        print(f"    OA  {base['overall_accuracy']:.4f} -> {m['overall_accuracy']:.4f}  ({d_oa:+.4f})")
        print(f"    F1m {base['f1_macro']:.4f} -> {m['f1_macro']:.4f}  ({d_f1:+.4f})")
    else:
        print(f"    OA {m['overall_accuracy']:.4f}  F1m {m['f1_macro']:.4f}")
    rec = {'event': ev_name, 'reference': name, 'reference_label': label, 'year': year,
           'variant': var, 'num_classes': 10, 'metrics_10class': m,
           'metrics_13class_baseline': base, 'change': ch}
    json.dump(rec, open(os.path.join(out_dir, f"{name}_validation_metrics_10class{suf}.json"), 'w'), indent=2)
    write_per_class_csv(m, os.path.join(out_dir, f"{name}_validation_per_class_10class{suf}.csv"))
    write_confmat_csv(m, os.path.join(out_dir, f"{name}_confusion_matrix_10class{suf}.csv"))
    if figs:
        plot_validation_panel(p, r, m, os.path.join(out_dir, f"{name}_validation_10class{suf}.png"),
                              ev_name, label, year, ptr)
        plot_spatial_agreement(p, r, os.path.join(out_dir, f"{name}_spatial_agreement_10class{suf}.png"),
                               ev_name, label, year, ptr)
    return rec

def process_event(ev_name, ev_path, figs=True):
    print(f"\n{'='*75}\n  {ev_name}\n{'='*75}")
    cf = os.path.join(ev_path, 'final_products', 'crop_classification.tif')
    if not os.path.exists(cf):
        print(f"  Missing {cf}; skip"); return None
    fp10 = os.path.join(ev_path, 'final_products_10class')
    val10 = os.path.join(ev_path, 'validation_10class')
    os.makedirs(fp10, exist_ok=True)
    lut = build_lut()
    print("  Remap masked prediction (13->10)")
    try:
        pred_10, ptr = remap_raster(cf, os.path.join(fp10, 'crop_classification_10class.tif'), lut)
    except Exception as e:
        print(f"  ERR: {e}"); return None
    src_un = os.path.join(ev_path, 'stitched_predictions', 'crop_prediction_stitched.tif')
    if os.path.exists(src_un):
        try:
            remap_raster(src_un, os.path.join(fp10, 'crop_prediction_stitched_10class.tif'), lut)
            print("  Remap unmasked prediction (13->10)")
        except Exception as e:
            print(f"  Unmasked remap err: {e}")
    summary = save_summary_10(pred_10, fp10, ev_name)
    if figs:
        plot_class_map(pred_10, os.path.join(fp10, 'crop_classification_10class.png'),
                       f'{ev_name} - 10-class', ptr)
    refs = discover_refs(ev_path); ref_results = {}
    if refs:
        os.makedirs(val10, exist_ok=True)
        for k in sorted(refs):
            ri = refs[k]
            print(f"\n  Reference: {ri['label']} {ri['year']} variant={ri['variant'] or 'none'}")
            r = process_ref(pred_10, ptr, ri, val10, ev_name, figs, lut)
            if r: ref_results[k] = r
    else:
        print("  No validation references")
    if figs:
        for fname, plot_fn in [
            ('crop_comprehensive_visualization_10class.png',
             lambda o: plot_comprehensive(ev_name, ev_path, o, summary)),
            ('prediction_vs_validations_10class.png',
             lambda o: plot_pred_vs_refs(ev_name, ev_path, o)),
            ('prediction_13_vs_10_class.png',
             lambda o: plot_13_vs_10(ev_name, ev_path, o)),
        ]:
            out = os.path.join(fp10, fname)
            try:
                if plot_fn(out):
                    print(f"  Saved: {fname}")
            except Exception as e:
                print(f"  {fname}: {e}")
    return {'event': ev_name, 'event_path': ev_path,
            'has_validation': bool(ref_results), 'summary_10class': summary, 'refs': ref_results}

# ============================================================
# CROSS-EVENT SUMMARY
# ============================================================
def write_summary(results, out_dir, figs=True):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for r in results:
        if not r or not r.get('refs'): continue
        for rk in sorted(r['refs']):
            rec = r['refs'][rk]
            m, b = rec['metrics_10class'], rec.get('metrics_13class_baseline') or {}
            ch = rec.get('change') or {}
            rows.append({
                'event': r['event'], 'reference': rec['reference'],
                'reference_label': rec['reference_label'], 'year': rec['year'],
                'variant': rec.get('variant') or '',
                'oa_13class': b.get('overall_accuracy'), 'oa_10class': m['overall_accuracy'],
                'delta_oa': ch.get('delta_overall_accuracy'),
                'kappa_13class': b.get('kappa'), 'kappa_10class': m['kappa'],
                'delta_kappa': ch.get('delta_kappa'),
                'f1_macro_13class': b.get('f1_macro'), 'f1_macro_10class': m['f1_macro'],
                'delta_f1_macro': ch.get('delta_f1_macro'),
                'f1_weighted_13class': b.get('f1_weighted'), 'f1_weighted_10class': m['f1_weighted'],
                'delta_f1_weighted': ch.get('delta_f1_weighted'),
                'n_valid_pixels_10class': m['n_valid_pixels'],
            })
    if rows:
        path = os.path.join(out_dir, 'all_events_metrics.csv')
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"  Saved: all_events_metrics.csv ({len(rows)} rows)")
    pcf1 = []
    for r in results:
        if not r or not r.get('refs'): continue
        for rk in sorted(r['refs']):
            rec = r['refs'][rk]; m = rec['metrics_10class']
            lab = f"{r['event']} | {rec['reference_label']} {rec['year']}" + \
                  (f" ({rec['variant']})" if rec.get('variant') else '')
            pcf1.append({'event_ref': lab, **{
                CLASS_NAMES_10[c]: m['per_class'].get(CLASS_NAMES_10[c], {}).get('f1_score')
                for c in range(NUM_10)}})
    if pcf1:
        path = os.path.join(out_dir, 'per_class_f1_10class.csv')
        cols = ['event_ref'] + [CLASS_NAMES_10[i] for i in range(NUM_10)]
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader(); w.writerows(pcf1)
        print(f"  Saved: per_class_f1_10class.csv ({len(pcf1)} rows)")
    stats = {'events_processed': len(results),
             'events_with_validation': sum(1 for r in results if r and r.get('has_validation'))}
    if rows:
        wb = [r for r in rows if r.get('oa_13class') is not None]
        if wb:
            d_oa = [r['delta_oa'] for r in wb if r.get('delta_oa') is not None]
            d_f1 = [r['delta_f1_macro'] for r in wb if r.get('delta_f1_macro') is not None]
            stats.update({
                'mean_delta_oa': round(float(np.mean(d_oa)), 4) if d_oa else None,
                'median_delta_oa': round(float(np.median(d_oa)), 4) if d_oa else None,
                'mean_delta_f1_macro': round(float(np.mean(d_f1)), 4) if d_f1 else None,
                'median_delta_f1_macro': round(float(np.median(d_f1)), 4) if d_f1 else None,
                'n_evaluations': len(wb),
                'n_oa_improved': sum(1 for x in d_oa if x > 0),
                'n_oa_degraded': sum(1 for x in d_oa if x < 0),
                'n_oa_unchanged': sum(1 for x in d_oa if x == 0),
            })
    json.dump(stats, open(os.path.join(out_dir, 'summary_statistics.json'), 'w'), indent=2)
    print("  Saved: summary_statistics.json")
    with open(os.path.join(out_dir, 'summary_report.txt'), 'w') as f:
        f.write(f"{'='*75}\nPrithvi-EO-V2 Crop 13->10 Postprocess Summary\n{'='*75}\n\n")
        f.write(f"Events processed:        {stats['events_processed']}\n")
        f.write(f"Events with validation:  {stats['events_with_validation']}\n\n")
        if rows:
            f.write(f"Mean delta OA:           {stats.get('mean_delta_oa')}\n")
            f.write(f"Median delta OA:         {stats.get('median_delta_oa')}\n")
            f.write(f"Mean delta F1 macro:     {stats.get('mean_delta_f1_macro')}\n")
            f.write(f"Improved/Degraded/Same:  "
                    f"{stats.get('n_oa_improved')}/{stats.get('n_oa_degraded')}/{stats.get('n_oa_unchanged')}\n\n")
            f.write(f"{'Event':<45} {'Ref':<14} {'13c':>8} {'10c':>8} {'Delta':>8}\n{'-'*85}\n")
            for r in rows:
                ref = r['reference_label'] + (f"({r['variant']})" if r.get('variant') else '')
                b = r.get('oa_13class'); a = r.get('oa_10class'); d = r.get('delta_oa')
                f.write(f"{r['event'][:45]:<45} {ref:<14} "
                        f"{f'{b:.4f}' if b is not None else 'N/A':>8} "
                        f"{f'{a:.4f}' if a is not None else 'N/A':>8} "
                        f"{f'{d:+.4f}' if d is not None else 'N/A':>8}\n")
    print("  Saved: summary_report.txt")
    if not (figs and rows): return
    for mk, label, fn in [('oa', 'Overall Accuracy', 'oa_comparison.png'),
                          ('f1_macro', 'F1 Macro', 'f1_macro_comparison.png')]:
        wb = [r for r in rows if r.get(f'{mk}_13class') is not None]
        if not wb: continue
        wb = sorted(wb, key=lambda x: x.get(f'{mk}_13class') or 0)
        labels = [f"{r['event'][:30]} ({r['reference_label']}{('-'+r['variant']) if r['variant'] else ''})" for r in wb]
        b = [r[f'{mk}_13class'] for r in wb]; a = [r[f'{mk}_10class'] for r in wb]
        n = len(labels); y = np.arange(n); h = 0.4
        fig, ax = plt.subplots(figsize=(11, max(6, 0.3 * n)))
        ax.barh(y - h/2, b, h, label='13-class', color='#888888')
        ax.barh(y + h/2, a, h, label='10-class', color='#2ca02c')
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel(label); ax.set_xlim(0, 1)
        ax.set_title(f'{label}: 13-class vs 10-class', fontsize=13, fontweight='bold')
        ax.legend(loc='lower right'); ax.grid(True, axis='x', alpha=0.3)
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, fn), dpi=180, bbox_inches='tight'); plt.close()
        print(f"  Saved: {fn}")
    if pcf1:
        cnames = [CLASS_NAMES_10[i] for i in range(NUM_10)]
        n = len(pcf1); mat = np.full((n, NUM_10), np.nan)
        for i, r in enumerate(pcf1):
            for j, cn in enumerate(cnames):
                v = r.get(cn)
                if v is not None: mat[i, j] = v
        labels = [r['event_ref'][:55] for r in pcf1]
        fig, ax = plt.subplots(figsize=(13, max(6, 0.3 * n)))
        im = ax.imshow(mat, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(NUM_10)); ax.set_xticklabels(cnames, rotation=45, ha='right', fontsize=9)
        ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=7)
        ax.set_title('Per-class F1 (10-class)', fontsize=13, fontweight='bold')
        plt.colorbar(im, ax=ax, shrink=0.8, label='F1 score')
        for i in range(n):
            for j in range(NUM_10):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                            color='white' if v < 0.3 or v > 0.75 else 'black', fontsize=6)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'per_class_f1_heatmap.png'), dpi=180, bbox_inches='tight')
        plt.close()
        print("  Saved: per_class_f1_heatmap.png")

# ============================================================
# MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser(description='Crop 13->10 remap postprocessing')
    ap.add_argument('--base-dir', action='append', default=None)
    ap.add_argument('--event', type=str, default=None)
    ap.add_argument('--no-figures', action='store_true')
    ap.add_argument('--summary-dir', type=str, default=SUMMARY_DIR)
    args = ap.parse_args()
    bds = args.base_dir or DEFAULT_BASE_DIRS
    figs = not args.no_figures
    print(f"{'='*75}\nPrithvi-EO-V2 Crop 13->10 Class Remap\n{'='*75}")
    print(f"  Base dirs: {bds}")
    print(f"  Summary:   {args.summary_dir}")
    print(f"  Figures:   {'ON' if figs else 'OFF'}")
    print("\nDiscovering events...")
    evs = discover_events(bds)
    if args.event:
        evs = [(n, p) for n, p in evs if n == args.event]
    print(f"  Found {len(evs)} event(s)")
    results = []
    for n, p in evs:
        try:
            results.append(process_event(n, p, figs))
        except Exception as e:
            print(f"  ERR {n}: {e}")
            import traceback; traceback.print_exc()
    print(f"\n{'='*75}\nCross-event summary\n{'='*75}")
    write_summary(results, args.summary_dir, figs)
    print(f"\n{'='*75}\nDone\n{'='*75}")

if __name__ == '__main__':
    main()