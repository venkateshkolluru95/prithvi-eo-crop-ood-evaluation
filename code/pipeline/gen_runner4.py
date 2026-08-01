#!/usr/bin/env python3
"""Generate a fully CONFIG-DRIVEN end-to-end runner from the MASTER notebook.
Unlike gen_runner3: dates + bbox both come from CONFIG (single source of truth),
and validation AUTO-DISPATCHES by country (US->CDL, Canada->AAFC, else MapBiomas)
via validate_auto.py. Copy run_event.py, edit ONLY the CONFIG, run.

Usage:
  python gen_runner4.py <out_path> <event_name> <output_base> \
      <YYYY-MM-DD,YYYY-MM-DD,YYYY-MM-DD> <ref_year> <W,S,E,N> <region>
"""
import json, sys, re as _re

MASTER = "/path/to/r2o/r2o_crop/scripts/CROP_600M_pipeline_v2_val_new.ipynb"

out_path, event_name, output_base, dates_s, ref_year, bbox_s, region = sys.argv[1:8]
dates = dates_s.split(",")
bbox = [float(x) for x in bbox_s.split(",")]
assert len(dates) == 3 and len(bbox) == 4

nb = json.load(open(MASTER))
cells = nb["cells"]
def first_line(s): return next((l for l in s.splitlines() if l.strip()), "")

chunk1 = chunk9 = None
mid = {}
for c in cells:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    fl = first_line(s)
    if 'input("Enter your NASA Earthdata Username' in s:
        chunk1 = s
    elif "def run_crop_pipeline" in s:
        chunk9 = s.split("# === EXECUTE ===")[0].rstrip() + "\n"
    else:
        for n in (2, 3, 4, 5, 6):
            if fl.startswith(f"# Chunk {n}"):
                mid[n] = s
assert chunk1 and chunk9 and all(n in mid for n in (2, 3, 4, 5, 6)), "missing cells from master notebook"

chunk1 = chunk1.replace(
    'EARTHDATA_USERNAME = input("Enter your NASA Earthdata Username: ")',
    ('import netrc as _nrc\n'
     '_a = _nrc.netrc().authenticators("urs.earthdata.nasa.gov")\n'
     'EARTHDATA_USERNAME = _a[0]'))
chunk1 = chunk1.replace(
    'EARTHDATA_PASSWORD = getpass("Enter your NASA Earthdata Password: ")',
    ('EARTHDATA_PASSWORD = _a[2]\n'
     'print("Earthdata auth via ~/.netrc as", EARTHDATA_USERNAME)'))
chunk1 = _re.sub(r'output_dir\s*=\s*".*?"',
                 'output_dir = os.path.join(CONFIG["output_base"], CONFIG["event_name"])',
                 chunk1, count=1)
assert "_nrc.netrc()" in chunk1 and 'CONFIG["event_name"]' in chunk1, "chunk1 patch failed"

body = "\n\n".join(mid[n] for n in (2, 3, 4, 5, 6))
bbox_repr = "[" + ", ".join(repr(x) for x in bbox) + "]"

config_block = f'''# ============================================================================
#  EDIT ONLY THIS CONFIG, THEN RUN:  conda activate r2o_crop && python run_event.py
#  Inference runs in r2o_crop; validation AUTO-DISPATCHES by country
#  (US->CDL, Canada->AAFC, else MapBiomas) in env r2o. Dates + bbox come from
#  CONFIG (single source of truth) -- nothing is hardcoded below.
# ============================================================================
CONFIG = {{
    "event_name":  "{event_name}",          # output folder name
    "output_base": "{output_base}",          # parent dir for the event folder
    "bbox":        {bbox_repr},   # [West, South, East, North] (EPSG:4326)
    "dates":       {dates!r},   # 3 dates: early, mid, late (YYYY-MM-DD)
    "ref_year":    {int(ref_year)},                 # reference year (match prediction; MapBiomas/used as hint)
    "region":      "{region}",                 # "auto" recommended (GAUL auto-detect)
    "mapbiomas_collection": "10.1",          # Brazil collection tag (ignored elsewhere)
    "run_validation": True,                  # False = inference only
}}
# ============================================================================
'''

footer = '''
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
print("\\n" + "=" * 70)
print("END-TO-END RUN  event =", CONFIG["event_name"])
print("  output_dir:", output_dir)
print("  bbox [W,S,E,N]:", _c)
print("  dates:", [d.strftime("%Y-%m-%d") for d in specific_dates])
print("  ref_year:", CONFIG["ref_year"], "| region:", CONFIG["region"])
print("=" * 70)
results = run_crop_pipeline(bbox, start_date, end_date,
                            date_mode="specific", specific_dates=specific_dates)
print("\\nINFERENCE DONE. selected_dates =",
      results.get("selected_dates") if results else None)

if results is not None and CONFIG.get("run_validation", True):
    _cmd = ("source ~/anaconda3/etc/profile.d/conda.sh && conda activate r2o && "
            "python /path/to/r2o/r2o_crop/validate_auto.py "
            f"'{output_dir}' --source auto --ref-year {CONFIG['ref_year']} "
            f"--region {CONFIG['region']}")
    print("\\n" + "=" * 70)
    print("VALIDATION (env r2o, auto-dispatch by country)")
    print("=" * 70)
    _rc = _sp.run(["bash", "-lc", _cmd]).returncode
    print(f"\\nValidation exit code: {_rc}")
elif results is None:
    print("Pipeline failed; skipping validation.")
else:
    print("run_validation=False; inference only.")
'''

header = (
    "# Config-driven END-TO-END crop pipeline runner (v4: dates+bbox from CONFIG,\n"
    "# auto-dispatch validation US->CDL / Canada->AAFC / else MapBiomas).\n"
    "# Derived from scripts/CROP_600M_pipeline_v2_val_new.ipynb. Earthdata -> ~/.netrc.\n\n")

out = header + config_block + "\n" + chunk1 + "\n\n" + body + "\n\n" + chunk9 + "\n" + footer
open(out_path, "w").write(out)
print("wrote", out_path, len(out), "bytes")
