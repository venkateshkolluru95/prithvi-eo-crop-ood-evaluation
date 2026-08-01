#!/usr/bin/env python3
"""
HLS Event Screening — checks actual spatial coverage for candidate flood events.

For each event:
1. Searches HLS (HLSS30 + HLSL30) for all dates in growing season
2. Downloads Fmask band for top candidates
3. Computes actual valid-pixel coverage over the bbox
4. Reports best flood date and 3 crop dates

Usage:
  python screen_hls_events.py --catalog flood_events_catalog.csv --event_ids NOAA_EP_203833 NOAA_EP_205295
  python screen_hls_events.py --catalog flood_events_catalog.csv --min_crop_pct 5 --min_year 2023 --months 7 8 9
"""

import os, sys, argparse, json, tempfile, warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

try:
    import rasterio
    from rasterio.warp import reproject, calculate_default_transform
    from rasterio.mask import mask as rio_mask
    from shapely.geometry import box
    import requests, netrc
    from pystac_client import Client
except ImportError as e:
    print(f"Missing: {e}. Install: pip install rasterio shapely requests pystac-client")
    sys.exit(1)


def get_session():
    """Create authenticated session from .netrc"""
    session = requests.Session()
    try:
        creds = netrc.netrc().authenticators("urs.earthdata.nasa.gov")
        if creds:
            session.auth = (creds[0], creds[2])
            session.get("https://urs.earthdata.nasa.gov")
    except:
        pass
    return session


def search_hls(bbox, start_date, end_date):
    """Search HLS via STAC, return items grouped by date+collection."""
    catalog = Client.open("https://cmr.earthdata.nasa.gov/stac/LPCLOUD")
    
    results = {}
    for coll in ["HLSS30.v2.0", "HLSL30.v2.0"]:
        coll_short = "HLSS30" if "S30" in coll else "HLSL30"
        try:
            search = catalog.search(
                collections=[coll],
                bbox=bbox,
                datetime=f"{start_date}/{end_date}",
                max_items=200
            )
            for item in search.items():
                # Extract date as YYYYDOY
                dt = item.datetime
                doy_str = dt.strftime("%Y") + dt.strftime("%j")
                
                key = (doy_str, coll_short)
                if key not in results:
                    results[key] = []
                
                # Get Fmask asset URL
                fmask_url = None
                for asset_name in ["Fmask", "fmask"]:
                    if asset_name in item.assets:
                        fmask_url = item.assets[asset_name].href
                        break
                
                results[key].append({
                    "item_id": item.id,
                    "datetime": dt,
                    "fmask_url": fmask_url,
                    "bbox": item.bbox if hasattr(item, 'bbox') else None,
                })
        except Exception as e:
            print(f"    Search {coll_short} failed: {e}")
    
    return results


def check_coverage(fmask_url, bbox, session, tmpdir):
    """Download Fmask, check actual valid-pixel coverage over bbox.
    
    Returns: (valid_pct, cloud_pct, total_pixels) or None on failure
    """
    try:
        # Download Fmask
        resp = session.get(fmask_url, allow_redirects=True, timeout=60)
        if resp.status_code != 200:
            return None
        
        tmp = os.path.join(tmpdir, "fmask_tmp.tif")
        with open(tmp, 'wb') as f:
            f.write(resp.content)
        
        with rasterio.open(tmp) as src:
            # Reproject to 4326 if needed
            if str(src.crs) != "EPSG:4326":
                transform, width, height = calculate_default_transform(
                    src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
                kwargs = src.meta.copy()
                kwargs.update({"crs": "EPSG:4326", "transform": transform,
                              "width": width, "height": height})
                tmp2 = os.path.join(tmpdir, "fmask_4326.tif")
                with rasterio.open(tmp2, "w", **kwargs) as dst:
                    reproject(source=rasterio.band(src, 1),
                             destination=rasterio.band(dst, 1),
                             src_transform=src.transform, src_crs=src.crs,
                             dst_transform=transform, dst_crs="EPSG:4326",
                             resampling=rasterio.warp.Resampling.nearest)
                fmask_path = tmp2
            else:
                fmask_path = tmp
        
        # Clip to bbox
        geom = box(bbox[0], bbox[1], bbox[2], bbox[3])
        with rasterio.open(fmask_path) as src:
            try:
                out_image, _ = rio_mask(src, [geom], crop=True, nodata=255)
                fmask = out_image[0]
            except:
                return None
        
        total = fmask.size
        if total == 0:
            return None
        
        # Fmask bits: 0=valid clear, 1=cloud, 2=cloud shadow, etc.
        # Bit 0: cloud, Bit 1: cloud shadow, Bit 6-7: aerosol
        nodata = (fmask == 255) | (fmask == 0)  # 0 can be fill in some versions
        has_data = ~nodata & (fmask != 255)
        
        # Cloud: bit 1 (cloud) or bit 2 (shadow) set
        cloud_mask = (fmask & 0b00000010) > 0  # cloud bit
        shadow_mask = (fmask & 0b00001000) > 0  # shadow bit
        
        n_data = int(np.sum(has_data))
        n_cloud = int(np.sum((cloud_mask | shadow_mask) & has_data))
        
        spatial_pct = round(n_data / total * 100, 1) if total > 0 else 0
        cloud_pct = round(n_cloud / n_data * 100, 1) if n_data > 0 else 100
        clear_pct = round((n_data - n_cloud) / total * 100, 1) if total > 0 else 0
        
        return {
            "spatial_pct": spatial_pct,
            "cloud_pct": cloud_pct, 
            "clear_pct": clear_pct,
            "total_pixels": total,
            "data_pixels": n_data,
        }
    except Exception as e:
        return None
    finally:
        for f in [os.path.join(tmpdir, "fmask_tmp.tif"), 
                  os.path.join(tmpdir, "fmask_4326.tif")]:
            if os.path.exists(f):
                os.remove(f)


def screen_event(event_row, session, flood_window_days=5, 
                 crop_start_month=3, crop_end_month=10,
                 min_clear_pct=30, max_dates_to_probe=20):
    """Screen one event: find best flood date + 3 crop dates.
    
    Args:
        event_row: dict with bbox, date, etc.
        flood_window_days: search ±N days around flood date
        min_clear_pct: minimum clear pixel % to consider usable
        max_dates_to_probe: max dates to actually download Fmask for
    """
    bbox = [event_row["buf_bbox_west"], event_row["buf_bbox_south"],
            event_row["buf_bbox_east"], event_row["buf_bbox_north"]]
    
    flood_date = pd.to_datetime(event_row["date_start"]).to_pydatetime()
    year = flood_date.year
    
    # Search windows
    flood_start = (flood_date - timedelta(days=flood_window_days)).strftime("%Y-%m-%d")
    flood_end = (flood_date + timedelta(days=flood_window_days)).strftime("%Y-%m-%d")
    
    crop_start = f"{year}-{crop_start_month:02d}-01"
    crop_end = min(flood_date - timedelta(days=5), 
                   datetime(year, crop_end_month, 28)).strftime("%Y-%m-%d")
    
    print(f"\n  Flood search: {flood_start} to {flood_end}")
    print(f"  Crop search:  {crop_start} to {crop_end}")
    print(f"  Bbox: [{bbox[0]:.2f}, {bbox[1]:.2f}, {bbox[2]:.2f}, {bbox[3]:.2f}]")
    
    # Search HLS
    print(f"  Searching HLS (flood window)...")
    flood_items = search_hls(bbox, flood_start, flood_end)
    print(f"    Found {len(flood_items)} date/collection combos")
    
    print(f"  Searching HLS (crop window)...")
    crop_items = search_hls(bbox, crop_start, crop_end)
    print(f"    Found {len(crop_items)} date/collection combos")
    
    # Probe flood dates
    print(f"  Probing flood dates (Fmask download)...")
    flood_results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for (doy, coll), items in sorted(flood_items.items()):
            if len(flood_results) >= max_dates_to_probe:
                break
            # Prefer Sentinel-2
            fmask_urls = [it["fmask_url"] for it in items if it["fmask_url"]]
            if not fmask_urls:
                continue
            
            cov = check_coverage(fmask_urls[0], bbox, session, tmpdir)
            if cov:
                cov["date"] = doy
                cov["collection"] = coll
                cov["cal_date"] = items[0]["datetime"].strftime("%Y-%m-%d")
                flood_results.append(cov)
                print(f"    {doy} ({coll}): clear={cov['clear_pct']}% "
                      f"cloud={cov['cloud_pct']}% spatial={cov['spatial_pct']}%")
    
    # Probe crop dates (sample — probe every 3rd combo to save time)
    print(f"  Probing crop dates...")
    crop_results = []
    crop_keys = sorted(crop_items.keys())
    # Prefer Sentinel-2
    s30_keys = [k for k in crop_keys if k[1] == "HLSS30"]
    l30_keys = [k for k in crop_keys if k[1] == "HLSL30"]
    probe_keys = s30_keys + l30_keys  # S30 first
    
    with tempfile.TemporaryDirectory() as tmpdir:
        probed = 0
        for (doy, coll) in probe_keys:
            if probed >= max_dates_to_probe:
                break
            items = crop_items[(doy, coll)]
            fmask_urls = [it["fmask_url"] for it in items if it["fmask_url"]]
            if not fmask_urls:
                continue
            
            cov = check_coverage(fmask_urls[0], bbox, session, tmpdir)
            if cov:
                cov["date"] = doy
                cov["collection"] = coll
                cov["cal_date"] = items[0]["datetime"].strftime("%Y-%m-%d")
                crop_results.append(cov)
                probed += 1
                status = "✓" if cov["clear_pct"] >= min_clear_pct else "✗"
                print(f"    {status} {doy} ({coll}): clear={cov['clear_pct']}% "
                      f"spatial={cov['spatial_pct']}%")
    
    # Select best flood date
    best_flood = None
    flood_sorted = sorted(flood_results, key=lambda x: x["clear_pct"], reverse=True)
    # Prefer S30
    s30_flood = [r for r in flood_sorted if r["collection"] == "HLSS30" and r["clear_pct"] >= min_clear_pct]
    all_flood = [r for r in flood_sorted if r["clear_pct"] >= min_clear_pct]
    if s30_flood:
        best_flood = s30_flood[0]
    elif all_flood:
        best_flood = all_flood[0]
    elif flood_sorted:
        best_flood = flood_sorted[0]  # best available even if below threshold
    
    # Select 3 crop dates with 30+ day gaps
    usable_crop = sorted(
        [r for r in crop_results if r["clear_pct"] >= min_clear_pct],
        key=lambda x: x["date"])
    
    best_crop = []
    if usable_crop:
        best_crop.append(usable_crop[0])
        for r in usable_crop[1:]:
            if len(best_crop) >= 3:
                break
            # Check gap from last selected
            last_doy = int(best_crop[-1]["date"][4:])
            this_doy = int(r["date"][4:])
            if this_doy - last_doy >= 30:
                best_crop.append(r)
    
    return {
        "best_flood": best_flood,
        "best_crop": best_crop,
        "n_flood_probed": len(flood_results),
        "n_crop_probed": len(crop_results),
        "n_crop_usable": len(usable_crop),
    }


def main():
    parser = argparse.ArgumentParser(description="Screen HLS coverage for flood events")
    parser.add_argument("--catalog", required=True, help="Path to flood_events_catalog.csv")
    parser.add_argument("--event_ids", nargs="+", help="Specific event IDs to screen")
    parser.add_argument("--min_crop_pct", type=float, default=0, help="Min CDL cropland %")
    parser.add_argument("--min_year", type=int, default=2023, help="Min year")
    parser.add_argument("--months", nargs="+", type=int, default=[7, 8, 9], help="Flood months")
    parser.add_argument("--min_clear", type=float, default=30, help="Min clear pixel %")
    parser.add_argument("--max_probe", type=int, default=15, help="Max dates to probe per window")
    parser.add_argument("--output", default="screening_results.json", help="Output JSON")
    args = parser.parse_args()
    
    df = pd.read_csv(args.catalog)
    df["date_start"] = pd.to_datetime(df["date_start"], format="mixed")
    df["year_num"] = df["date_start"].dt.year
    df["month_num"] = df["date_start"].dt.month
    
    # Filter
    if args.event_ids:
        mask = df["event_id"].isin(args.event_ids)
    else:
        mask = ((df["year_num"] >= args.min_year) & 
                (df["month_num"].isin(args.months)) &
                (df["cdl_cropland_pct"] >= args.min_crop_pct))
    
    candidates = df[mask].sort_values("cdl_cropland_pct", ascending=False)
    print(f"Screening {len(candidates)} events")
    print("="*80)
    
    session = get_session()
    results = {}
    
    for _, row in candidates.iterrows():
        eid = row["event_id"]
        print(f"\n{'='*80}")
        print(f"EVENT: {eid}")
        print(f"  {row['state_name']}, {row['date_start'].strftime('%Y-%m-%d')}")
        print(f"  Cropland: {row['cdl_cropland_pct']}%")
        
        result = screen_event(row.to_dict(), session, 
                             min_clear_pct=args.min_clear,
                             max_dates_to_probe=args.max_probe)
        
        # Summary
        verdict = "❌ NO GO"
        if result["best_flood"] and len(result["best_crop"]) >= 3:
            if result["best_flood"]["clear_pct"] >= args.min_clear:
                verdict = "✅ GO"
            else:
                verdict = f"⚠️ MARGINAL (flood clear={result['best_flood']['clear_pct']}%)"
        elif result["best_flood"] and len(result["best_crop"]) < 3:
            verdict = f"⚠️ PARTIAL ({len(result['best_crop'])}/3 crop dates)"
        
        print(f"\n  VERDICT: {verdict}")
        if result["best_flood"]:
            bf = result["best_flood"]
            print(f"  Best flood: {bf['cal_date']} ({bf['collection']}) "
                  f"clear={bf['clear_pct']}%")
        if result["best_crop"]:
            for i, bc in enumerate(result["best_crop"]):
                print(f"  Crop T{i+1}: {bc['cal_date']} ({bc['collection']}) "
                      f"clear={bc['clear_pct']}%")
        
        results[eid] = {
            "state": row["state_name"],
            "date": row["date_start"].strftime("%Y-%m-%d"),
            "cropland_pct": float(row["cdl_cropland_pct"]),
            "bbox": [float(row["buf_bbox_west"]), float(row["buf_bbox_south"]),
                     float(row["buf_bbox_east"]), float(row["buf_bbox_north"])],
            "verdict": verdict,
            "best_flood": result["best_flood"],
            "best_crop": result["best_crop"],
            "n_probed": result["n_flood_probed"] + result["n_crop_probed"],
        }
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n{'='*80}")
    print(f"Results saved: {args.output}")
    
    # Summary table
    print(f"\n{'='*80}")
    print(f"{'Event':<20} {'State':<8} {'Date':<12} {'Crop%':>6} {'Verdict':<20} "
          f"{'Flood Date':<12} {'Flood Clr%':>10} {'Crop Dates':>10}")
    print("-"*110)
    for eid, r in results.items():
        fd = r["best_flood"]["cal_date"] if r["best_flood"] else "N/A"
        fc = f"{r['best_flood']['clear_pct']}%" if r["best_flood"] else "N/A"
        nc = len(r["best_crop"])
        v = "GO" if "GO" in r["verdict"] and "NO" not in r["verdict"] else \
            "MARGINAL" if "MARGINAL" in r["verdict"] else \
            "PARTIAL" if "PARTIAL" in r["verdict"] else "NO GO"
        print(f"{eid:<20} {r['state']:<8} {r['date']:<12} {r['cropland_pct']:>5.1f}% "
              f"{v:<20} {fd:<12} {fc:>10} {nc:>10}/3")


if __name__ == "__main__":
    main()