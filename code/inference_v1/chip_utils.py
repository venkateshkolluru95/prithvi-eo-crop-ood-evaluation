# Auto-extracted chip builder (identical to v2 master notebook) for v1 reuse.
import os, json
import numpy as np
import rasterio
import rasterio.warp
from rasterio.warp import reproject, calculate_default_transform
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x,**k): return x
CHIP_SIZE = 224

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
