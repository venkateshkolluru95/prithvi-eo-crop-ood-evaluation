#!/usr/bin/env python3
"""Auto-dispatch validation for an event folder produced by run_event.py.
Detects the country from the AOI centroid (GAUL via Earth Engine):
    United States        -> USDA CDL
    Canada               -> AAFC ACI
    EU27 + Croatia       -> EUCROPMAP  AND  CLMS Crop Types   (both references)
    other Europe (EEA)   -> CLMS Crop Types                    (pan-European)
    anything else        -> MapBiomas
Run in env `r2o`.  Usage:
    python validate_auto.py <output_dir>
        [--source auto|cdl|aafc|eucropmap|clms|eu_both|mapbiomas]
        [--ref-year YYYY] [--region auto]
"""
import sys, os, json, argparse, subprocess

R2O_CROP = "/path/to/r2o/r2o_crop"
sys.path.insert(0, R2O_CROP)

# EUCROPMAP coverage = EU27 + Croatia
EU_EUCROPMAP = {
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic",
    "Czechia", "Denmark", "Estonia", "Finland", "France", "Germany", "Greece",
    "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta",
    "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia",
    "Spain", "Sweden",
}
# CLMS HRL Crop Types = broader pan-European (EEA + Balkans/EFTA/UK)
EUROPE_CLMS = EU_EUCROPMAP | {
    "Serbia", "Republic of Serbia", "Norway", "Switzerland", "United Kingdom",
    "Bosnia and Herzegovina", "North Macedonia",
    "The former Yugoslav Republic of Macedonia", "Albania", "Montenegro",
    "Kosovo", "Iceland", "Liechtenstein",
}

ap = argparse.ArgumentParser()
ap.add_argument("output_dir")
ap.add_argument("--source", default="auto",
                choices=["auto", "cdl", "aafc", "eucropmap", "clms", "eu_both", "mapbiomas"])
ap.add_argument("--ref-year", type=int, default=None)
ap.add_argument("--region", default="auto")
a = ap.parse_args()

out = a.output_dir
gm = json.load(open(os.path.join(out, "grid_metadata_crop.json")))
results = {"selected_dates": gm["selected_dates"]}


def _load_bbox(out, gm):
    p = os.path.join(out, "bbox.geojson")
    if os.path.exists(p):
        return json.load(open(p))
    # fall back: derive bbox from grid_metadata (transform + size + crs), reproject to 4326
    tr = gm["transform"]; W = gm["original_width"]; H = gm["original_height"]
    crs = str(gm.get("crs", "EPSG:4326"))
    a0, b0, c0, d0, e0, f0 = tr[:6]
    left, top = c0, f0
    right, bottom = c0 + W * a0, f0 + H * e0
    xs = [left, right, right, left]; ys = [bottom, bottom, top, top]
    if crs.upper() not in ("EPSG:4326", "4326"):
        from pyproj import Transformer
        t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        pts = [list(t.transform(x, y)) for x, y in zip(xs, ys)]
    else:
        pts = [[x, y] for x, y in zip(xs, ys)]
    ring = pts + [pts[0]]
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


bbox = _load_bbox(out, gm)

coords = bbox["features"][0]["geometry"]["coordinates"][0]
lon = sum(c[0] for c in coords) / len(coords)
lat = sum(c[1] for c in coords) / len(coords)


def detect_country(lon, lat):
    try:
        import os, ee
        try:
            ee.Initialize(project=os.environ.get("EE_PROJECT"))
        except Exception:
            ee.Initialize()
        g = ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level0")
        f = g.filterBounds(ee.Geometry.Point([lon, lat])).first()
        return ee.Algorithms.If(f, f.get("ADM0_NAME"), "NONE").getInfo()
    except Exception as e:
        print(f"  [detect] GAUL lookup failed: {e}")
        return None


src = a.source
if src == "auto":
    country = detect_country(lon, lat)
    print(f"  [detect] centroid ({lon:.3f},{lat:.3f}) -> country={country}")
    if country == "United States of America":
        src = "cdl"
    elif country == "Canada":
        src = "aafc"
    elif country in EU_EUCROPMAP:
        src = "eu_both"
    elif country in EUROPE_CLMS:
        src = "clms"
    elif country is None:
        print("  [detect] no country (EE down); will try cdl->aafc->eucropmap->clms->mapbiomas")
        src = "tryall"
    else:
        src = "mapbiomas"

print(f"\n=== AUTO-VALIDATE  dir={out}  source={src}  dates={results['selected_dates']} ===")


def do_cdl():
    import crop_validation_core as v
    return v.run_cdl_validation(results, bbox, out)


def do_aafc():
    import crop_validation_core as v
    return v.run_aafc_validation(results, bbox, out)


def do_eucropmap():
    import crop_validation_core as v
    try:
        return v.run_eucropmap_validation(results, bbox, out)
    except Exception as e:
        print(f"  [eucropmap] FAILED: {e}")
        return None


def do_clms():
    import crop_validation_core as v
    try:
        return v.run_clms_croptype_validation(results, bbox, out)
    except Exception as e:
        print(f"  [clms] FAILED: {e}")
        return None


def do_mapbiomas():
    yr = a.ref_year or int(str(results["selected_dates"][1])[:4])
    cmd = [sys.executable, os.path.join(R2O_CROP, "chunk8_refs_extra.py"),
           out, "--region", a.region, "--validate-harmonized", "--year", str(yr)]
    print("  [mapbiomas] " + " ".join(cmd))
    return subprocess.run(cmd).returncode == 0 or None


if src == "cdl":
    m = do_cdl()
elif src == "aafc":
    m = do_aafc()
elif src == "eucropmap":
    m = do_eucropmap()
elif src == "clms":
    m = do_clms()
elif src == "eu_both":
    m_eu = do_eucropmap()
    m_clms = do_clms()
    print(f"  [eu_both] EUCROPMAP={'ok' if m_eu is not None else 'FAIL'}  "
          f"CLMS={'ok' if m_clms is not None else 'FAIL'}")
    m = m_eu or m_clms
elif src == "mapbiomas":
    m = do_mapbiomas()
elif src == "tryall":
    m = do_cdl() or do_aafc() or do_eucropmap() or do_clms() or do_mapbiomas()

print("AUTO-VALIDATE DONE" if m is not None else "AUTO-VALIDATE: no metrics (reference unavailable?)")
