#!/usr/bin/env python3
"""
RQ3 CLEAN-DATE ENUMERATOR (adapted from screen_hls_events.py flood screener).

For each RQ3 event bbox + LOCKED growing season, list EVERY HLS acquisition date (HLSS30 +
HLSL30) whose REAL valid-pixel coverage over the bbox is clear_pct >= threshold. This is date
ENUMERATION for variable-spacing temporal windows, NOT event filtering. No flood logic, no
3-date curation, no model inference.

Coverage is computed by MOSAICKING all MGRS tiles for a (date, collection) onto a common bbox
grid (EPSG:4326) before stats — RQ3 bboxes span multiple tiles, so single-tile probing would
undercount. Fmask==255 is fill; 0 is a clear valid pixel (HLS v2.0).

Fmask bits: cloud = bit1 (&0b10), shadow = bit3 (&0b1000), SNOW/ICE = bit4 (&0b10000).
Snow/ice is EXCLUDED (a snow-covered scene is not a usable crop observation).
  clear_pct = (valid AND not(cloud|shadow|snow)) / TOTAL_bbox_pixels * 100  ; also reports snow_pct

Usage:
  python rq3_enumerate_clean_dates.py --workers 12 --threshold 90
  python rq3_enumerate_clean_dates.py --events SD_new --workers 12   # subset for testing
"""
import os, sys, argparse, json, tempfile, warnings, threading, csv, math
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings('ignore')
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import requests, netrc
from pystac_client import Client

# ---------- RQ3 EVENTS: bbox [W,S,E,N], LOCKED year/season (do NOT search other years) ----------
EVENTS = [
  # US / CDL
  dict(name="kearney_Nebraska_2",  bbox=[-99.65283,40.40711,-98.47113,41.28675], start="2025-02-01", end="2025-10-31"),
  dict(name="urbana_new",          bbox=[-88.27736,40.17511,-87.67301,40.50244], start="2024-03-01", end="2024-10-31"),
  dict(name="SD_new",              bbox=[-98.76166,43.3526,-97.83877,43.99307],  start="2025-03-01", end="2025-10-31"),
  dict(name="Alabama_1",           bbox=[-87.90828,34.51579,-86.69233,34.96123], start="2024-03-01", end="2024-10-31"),
  dict(name="appleton_wisconsin_1",bbox=[-88.62326,43.72262,-87.69481,44.81053], start="2024-04-01", end="2024-10-31"),
  dict(name="prineville_oregon",   bbox=[-121.07704,44.21,-120.26506,45.52905],  start="2024-04-01", end="2024-11-30"),
  dict(name="porto_lafayette_new_orleans", bbox=[-92.58598,29.84285,-91.08402,30.54401], start="2024-03-01", end="2024-10-31"),
  # Canada / AAFC
  dict(name="ayton_ontario_ca_1",  bbox=[-81.20356,43.79178,-80.44369,44.36742], start="2023-04-01", end="2023-10-31"),
  dict(name="embrun_ottawa_ca_1",  bbox=[-75.66548,45.04482,-74.62791,45.75055], start="2023-05-01", end="2023-11-30"),
  # Brazil / MapBiomas (AUSTRAL, spans two calendar years)
  dict(name="rio_grande_brazil_multi_year", bbox=[-54.73951,-29.22282,-53.30732,-27.51251], start="2023-10-01", end="2024-05-31"),
  dict(name="nova_crixas_brazil_2", bbox=[-51.37574,-16.24493,-50.52119,-15.29079], start="2023-09-01", end="2024-05-31"),
  # Europe / EUCROPMAP (2022-LOCKED)
  dict(name="thizy_les_bourgs_fr",  bbox=[3.21593,45.86709,5.51222,46.2589],     start="2022-03-01", end="2022-10-31"),
  dict(name="monteneuf_morbihan_fr",bbox=[-2.64761,47.52451,-1.7211,48.26956],   start="2022-03-01", end="2022-11-30"),
  dict(name="comana_giurgiu_ro",    bbox=[24.72284,43.50232,27.5489,44.79259],   start="2022-04-01", end="2022-10-31"),
]

_tls = threading.local()
def session():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        try:
            c = netrc.netrc().authenticators("urs.earthdata.nasa.gov")
            if c:
                s.auth = (c[0], c[2]); s.get("https://urs.earthdata.nasa.gov", timeout=60)
        except Exception:
            pass
        _tls.s = s
    return s

def search_hls(bbox, start_date, end_date):
    """STAC search -> {(YYYYDOY, coll): [fmask_url,...]}, ALL tiles per date/collection."""
    cat = Client.open("https://cmr.earthdata.nasa.gov/stac/LPCLOUD")
    out = {}
    for coll in ["HLSS30.v2.0", "HLSL30.v2.0"]:
        short = "HLSS30" if "S30" in coll else "HLSL30"
        try:
            search = cat.search(collections=[coll], bbox=bbox,
                                datetime=f"{start_date}/{end_date}", max_items=2000)
            for item in search.items():
                dt = item.datetime
                doy = dt.strftime("%Y") + dt.strftime("%j")
                url = None
                for a in ("Fmask", "fmask"):
                    if a in item.assets: url = item.assets[a].href; break
                if not url: continue
                out.setdefault((doy, short, dt.strftime("%Y-%m-%d")), []).append(url)
        except Exception as e:
            print(f"    search {short} failed: {e}", flush=True)
    return out

def coverage_mosaic(fmask_urls, bbox, res_deg):
    """Mosaic ALL tiles for one date/collection onto a bbox grid; return coverage stats."""
    W_,S_,E_,N_ = bbox
    W = max(1, int(math.ceil((E_-W_)/res_deg))); H = max(1, int(math.ceil((N_-S_)/res_deg)))
    tgt_tr = from_bounds(W_, S_, E_, N_, W, H)
    target = np.full((H, W), 255, np.uint8)
    got = 0
    tmpd = tempfile.mkdtemp()
    try:
        for i, url in enumerate(fmask_urls):
            try:
                r = session().get(url, allow_redirects=True, timeout=120)
                if r.status_code != 200: continue
                tp = os.path.join(tmpd, f"f{i}.tif")
                with open(tp, "wb") as fh: fh.write(r.content)
                with rasterio.open(tp) as src:
                    dst = np.full((H, W), 255, np.uint8)
                    reproject(source=rasterio.band(src, 1), destination=dst,
                              src_transform=src.transform, src_crs=src.crs,
                              dst_transform=tgt_tr, dst_crs="EPSG:4326",
                              src_nodata=255, dst_nodata=255, resampling=Resampling.nearest)
                    m = dst != 255
                    fill = m & (target == 255)
                    target[fill] = dst[fill]      # first-valid mosaic
                    got += 1
                os.remove(tp)
            except Exception:
                continue
    finally:
        try:
            for f in os.listdir(tmpd): os.remove(os.path.join(tmpd, f))
            os.rmdir(tmpd)
        except Exception: pass
    if got == 0: return None
    total = target.size
    has = target != 255                       # 0 = clear-valid (HLS v2); 255 = fill/no-coverage
    cloud  = (target & 0b00000010) > 0        # bit1 cloud
    shadow = (target & 0b00001000) > 0        # bit3 cloud shadow
    snow   = (target & 0b00010000) > 0        # bit4 snow/ice  <-- excluded (snow != usable crop obs)
    bad = (cloud | shadow | snow) & has
    nd = int(has.sum())
    nc = int((cloud & has).sum()); nsh = int((shadow & has).sum()); nsn = int((snow & has).sum())
    nbad = int(bad.sum())
    if nd == 0: return None
    return dict(spatial_pct=round(nd/total*100,1), cloud_pct=round(nc/nd*100,1),
                snow_pct=round(nsn/nd*100,1),                       # snow % of valid pixels
                clear_pct=round((nd-nbad)/total*100,1),            # valid & NOT(cloud|shadow|snow) / total bbox
                tiles=got, total_px=int(total))

def enumerate_event(ev, threshold, workers, res_deg):
    print(f"\n{'='*78}\nEVENT: {ev['name']}  bbox={ev['bbox']}  season {ev['start']}..{ev['end']}", flush=True)
    combos = search_hls(ev['bbox'], ev['start'], ev['end'])
    print(f"  candidate (date,collection) combos: {len(combos)}  |  probing with {workers} workers...", flush=True)
    rows = []
    def task(key):
        (doy, coll, cal), urls = key, combos[key]
        cov = coverage_mosaic(urls, ev['bbox'], res_deg)
        if not cov: return None
        return dict(event=ev['name'], date=cal, doy=doy, collection=coll,
                    clear_pct=cov['clear_pct'], spatial_pct=cov['spatial_pct'],
                    cloud_pct=cov['cloud_pct'], snow_pct=cov['snow_pct'], tiles=cov['tiles'])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(task, k): k for k in combos}
        done = 0
        for fu in as_completed(futs):
            done += 1
            r = fu.result()
            if r: rows.append(r)
            if done % 20 == 0: print(f"    probed {done}/{len(combos)}", flush=True)
    rows.sort(key=lambda x: (x['date'], x['collection']))
    clean = [r for r in rows if r['clear_pct'] >= threshold]
    return rows, clean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threshold", type=float, default=90.0)
    ap.add_argument("--res", type=float, default=0.0004, help="mosaic grid res in degrees (~44m)")
    ap.add_argument("--events", nargs="+", default=None, help="subset by name (default all)")
    ap.add_argument("--outdir", default="/path/to/r2o/crop_paper/temporal_slide")
    args = ap.parse_args()
    evs = [e for e in EVENTS if (args.events is None or e['name'] in args.events)]
    all_clean = {}; all_rows = []
    for ev in evs:
        rows, clean = enumerate_event(ev, args.threshold, args.workers, args.res)
        all_rows += rows
        all_clean[ev['name']] = clean
        # per-event menu print
        flag = "  <<< FEWER THAN 10 CLEAN DATES — limits gap-sweep" if len(clean) < 10 else ""
        print(f"\n  >> {ev['name']}: {len(clean)} clean dates (clear>={args.threshold:.0f}%) of {len(rows)} probed{flag}", flush=True)
        for r in clean:
            print(f"       {r['date']} {r['collection']}  clear={r['clear_pct']:>5}%  spatial={r['spatial_pct']:>5}%  cloud={r['cloud_pct']:>5}%  snow={r['snow_pct']:>5}%  tiles={r['tiles']}", flush=True)

    # write outputs (clean dates = primary deliverable)
    clean_rows = [r for e in evs for r in all_clean[e['name']]]
    cols = ["event","date","doy","collection","clear_pct","spatial_pct","cloud_pct","snow_pct","tiles"]
    with open(f"{args.outdir}/rq3_clean_dates.csv","w",newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in clean_rows: w.writerow(r)
    json.dump({e['name']: all_clean[e['name']] for e in evs},
              open(f"{args.outdir}/rq3_clean_dates.json","w"), indent=2)
    # auxiliary: ALL probed dates (near-misses help if threshold must be relaxed)
    with open(f"{args.outdir}/rq3_all_probed.csv","w",newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in all_rows: w.writerow(r)

    print(f"\n{'='*78}\nSUMMARY (threshold clear>={args.threshold:.0f}%)")
    for e in evs:
        n = len(all_clean[e['name']])
        print(f"  {e['name']:<20} {n:>3} clean dates" + ("   <<< <10, gap-sweep limited" if n < 10 else ""))
    print(f"\nwrote rq3_clean_dates.csv ({len(clean_rows)} rows), rq3_clean_dates.json, rq3_all_probed.csv ({len(all_rows)} rows)")
    print("RQ3 ENUMERATION DONE")

if __name__ == "__main__":
    main()
