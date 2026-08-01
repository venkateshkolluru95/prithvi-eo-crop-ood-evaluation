#!/usr/bin/env python3
"""Prithvi-EO-1.0-100M crop classification inference over existing events.
Reuses the v2 chip builder (chip_utils) so v1 sees identical inputs, applies v1
normalization (band-major), runs the released mmseg model, stitches with v2's
cloud mask, and writes results to <event>/v1/ (v2 outputs untouched).

Run in env `prithvi_v1`.  Usage:
    python v1_infer.py <event_dir> [<event_dir> ...]
"""
import os, sys, json, glob, shutil
import numpy as np
import rasterio
import torch

V1 = "/path/to/r2o/r2o_crop/prithvi_v1"
sys.path.insert(0, V1)
import chip_utils
import geospatial_fm  # registers TemporalViTEncoder / neck into mmseg registry
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmseg.models import build_segmentor

MEANS_PB = [494.905781, 815.239594, 924.335066, 2968.881459, 2634.621962, 1739.579917]
STDS_PB  = [284.925432, 357.84876, 575.566823, 896.601013, 951.900334, 921.407808]
# IBM training chips are TIME-major (chan = frame*6 + band). Their mmseg Reshape is
# a plain (6,3,H,W) reshape of that channel order, and the config means/stds are the
# matching 18-vector (per-band, repeated each frame). Our chips share this exact
# layout, so we normalize with the 18-vector and reshape directly -- NO reorder.
MEANS = np.array(MEANS_PB * 3, dtype=np.float32)[:, None, None]
STDS  = np.array(STDS_PB * 3, dtype=np.float32)[:, None, None]
BATCH = 8


def build_model():
    cfg = Config.fromfile(os.path.join(V1, "multi_temporal_crop_classification_Prithvi_100M.py"))
    cfg.model.pretrained = None
    model = build_segmentor(cfg.model)
    load_checkpoint(model, os.path.join(V1, "ckpt.pth"), map_location="cpu")
    return model.eval().cuda()


@torch.no_grad()
def infer_batch(model, arrs):
    # arrs: list of (18,224,224) float32 time-major chips
    xs = []
    for a in arrs:
        bm = (a - MEANS) / STDS                         # (18,224,224) time-major, normalized
        xs.append(bm.reshape(6, 3, a.shape[1], a.shape[2]))
    x = torch.from_numpy(np.stack(xs)).float().cuda()  # (B,6,3,224,224)
    feat = model.extract_feat(x)
    logits = model.decode_head(feat)                   # (B,13,224,224)
    probs = torch.softmax(logits, dim=1)
    conf, pred = probs.max(1)                           # max-softmax + argmax
    return pred.byte().cpu().numpy(), conf.float().cpu().numpy()


def run_event(model, event_dir):
    name = os.path.basename(event_dir)
    gm_path = os.path.join(event_dir, "grid_metadata_crop.json")
    bands_dir = os.path.join(event_dir, "individual_bands")
    if not (os.path.exists(gm_path) and os.path.isdir(bands_dir)):
        print(f"  SKIP {name}: missing grid_metadata / individual_bands"); return False
    gm = json.load(open(gm_path))
    sel = gm["selected_dates"]; cbd = gm.get("collection_by_date")
    W, H = gm["original_width"], gm["original_height"]
    tr = rasterio.Affine(*gm["transform"][:6]) if len(gm["transform"]) >= 6 else rasterio.Affine(*gm["transform"])
    crs = gm["crs"]

    # regenerate identical chips (writes model_chunks_multitemporal/)
    chip_utils.create_multitemporal_chips(sel, {}, event_dir, cbd)
    chunks_dir = os.path.join(event_dir, "model_chunks_multitemporal")
    pos = gm["chunk_positions"]

    canvas = np.full((H, W), 255, dtype=np.uint8)
    conf_canvas = np.full((H, W), -1.0, dtype=np.float32)
    ids = list(pos.keys())
    buf_arr, buf_id = [], []

    def flush():
        if not buf_arr:
            return
        preds, confs = infer_batch(model, buf_arr)
        for cid, pr, cf in zip(buf_id, preds, confs):
            p = pos[cid]
            ys, xs_, ye, xe = p["y_start"], p["x_start"], p["y_end"], p["x_end"]
            ch, cw = ye - ys, xe - xs_
            canvas[ys:ye, xs_:xe] = pr[:ch, :cw]
            conf_canvas[ys:ye, xs_:xe] = cf[:ch, :cw]
        buf_arr.clear(); buf_id.clear()

    for cid in ids:
        cf = os.path.join(chunks_dir, f"chunk_{cid}.tif")
        if not os.path.exists(cf):
            continue
        with rasterio.open(cf) as s:
            buf_arr.append(s.read().astype(np.float32))
        buf_id.append(cid)
        if len(buf_arr) >= BATCH:
            flush()
    flush()

    # apply v2 cloud/shadow/nodata mask
    mpath = os.path.join(event_dir, "final_products", "mask_layer.tif")
    if os.path.exists(mpath):
        with rasterio.open(mpath) as s:
            m = s.read(1)
        canvas[m > 0] = 255
        conf_canvas[m > 0] = -1.0

    # write to <event>/v1/
    v1dir = os.path.join(event_dir, "v1")
    fp = os.path.join(v1dir, "final_products")
    os.makedirs(fp, exist_ok=True)
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", nodata=255,
                crs=crs, transform=tr, compress="lzw")
    with rasterio.open(os.path.join(fp, "crop_classification.tif"), "w", **prof) as d:
        d.write(canvas, 1)
    cprof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", nodata=-1.0,
                 crs=crs, transform=tr, compress="lzw")
    with rasterio.open(os.path.join(fp, "crop_confidence.tif"), "w", **cprof) as d:
        d.write(conf_canvas, 1)
    # symlinks so validate_auto works against v1 dir
    for rel, dst in [("bbox.geojson", os.path.join(v1dir, "bbox.geojson")),
                     ("grid_metadata_crop.json", os.path.join(v1dir, "grid_metadata_crop.json")),
                     ("final_products/mask_layer.tif", os.path.join(fp, "mask_layer.tif"))]:
        src = os.path.join(event_dir, rel)
        if os.path.exists(src) and not os.path.exists(dst):
            try: os.symlink(src, dst)
            except Exception: shutil.copy(src, dst)

    # cleanup regenerated chips to save disk
    for d in ("model_chunks_multitemporal", "chunk_masks_multitemporal"):
        shutil.rmtree(os.path.join(event_dir, d), ignore_errors=True)

    vals, cnts = np.unique(canvas[canvas != 255], return_counts=True)
    top = sorted(zip(vals.tolist(), cnts.tolist()), key=lambda x: -x[1])[:5]
    print(f"  OK {name}: {len(ids)} chips -> {v1dir}/final_products/crop_classification.tif  top classes {top}")
    return True


if __name__ == "__main__":
    model = build_model()
    print("v1 model loaded on", next(model.parameters()).device)
    ok = 0
    for ev in sys.argv[1:]:
        try:
            ok += bool(run_event(model, ev))
        except Exception as e:
            import traceback; print(f"  ERROR {os.path.basename(ev)}: {e}"); traceback.print_exc()
    print(f"DONE v1 inference: {ok}/{len(sys.argv[1:])} events")
