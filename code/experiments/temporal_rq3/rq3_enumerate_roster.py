#!/usr/bin/env python3
"""RQ3 ROSTER-EXTENSION enumeration: existing-roster events (from the 48-set) not yet gap-grid
screened. Snow-aware enumerator (real Fmask probe, clear>=90%, both collections, parallel).
Separate output rq3_roster_extension_clean_dates.csv. Enumeration only."""
import sys, csv
from datetime import datetime
sys.path.insert(0,"/path/to/r2o/crop_paper/temporal_slide")
import rq3_enumerate_clean_dates as R
d=lambda s: datetime.strptime(s,"%Y-%m-%d")
OUT="/path/to/r2o/crop_paper/temporal_slide"
# name, bbox[W,S,E,N], season, peak window, ref  (peaks per mixed cropping systems)
EVENTS=[
 dict(name="lubbock_texas",       bbox=[-102.36045,32.39203,-101.72319,34.53828],start="2024-03-01",end="2024-10-31",peak=("2024-06-15","2024-08-31"),ref="CDL"),
 dict(name="porto_dimmitt_texas", bbox=[-102.71339,34.03295,-101.45334,34.84462],start="2024-03-01",end="2024-10-31",peak=("2024-06-15","2024-08-31"),ref="CDL"),
 dict(name="sacramento_CA",       bbox=[-122.40979,37.87485,-121.40981,39.61427],start="2023-03-01",end="2023-10-31",peak=("2023-05-15","2023-08-31"),ref="CDL"),
 dict(name="charleston_1",        bbox=[-88.15355,39.43973,-87.59972,39.88728],  start="2024-03-01",end="2024-10-31",peak=("2024-06-01","2024-08-31"),ref="CDL"),
 dict(name="wichita_falls_2",     bbox=[-98.96878,33.88485,-98.42849,35.05098],  start="2024-02-01",end="2024-10-31",peak=("2024-06-15","2024-08-31"),ref="CDL"),
 dict(name="la_campana_seville_es",bbox=[-6.21242,37.28926,-4.47893,37.84734],   start="2022-02-01",end="2022-10-31",peak=("2022-06-01","2022-08-15"),ref="EUCROPMAP"),
 dict(name="sprague_canada",      bbox=[-96.0379,49.01383,-95.36665,49.51779],   start="2024-04-01",end="2024-10-31",peak=("2024-06-15","2024-08-15"),ref="AAFC"),
 dict(name="eden_lake_nova_scotia",bbox=[-63.1648,45.1864,-61.54798,45.58805],   start="2024-04-01",end="2024-10-31",peak=("2024-06-15","2024-08-15"),ref="AAFC"),
]
THRESH=90.0; WORKERS=14; RES=0.0004
cols=["event","date","doy","collection","clear_pct","spatial_pct","cloud_pct","snow_pct","tiles"]
all_rows=[]; summary=[]
for ev in EVENTS:
    rows, clean = R.enumerate_event(ev, THRESH, WORKERS, RES)
    all_rows += clean
    ps,pe = ev["peak"]; ud=sorted(set(r["date"] for r in clean),key=d)
    peak=[x for x in ud if d(ps)<=d(x)<=d(pe)]
    flag=[]
    if len(ud)<25: flag.append("TOTAL<25")
    if len(peak)<6: flag.append("PEAK<6")
    tag=("  <<< TOO THIN FOR GAP GRID: "+",".join(flag)) if flag else "  OK"
    print(f"\n  ## {ev['name']} [{ev['ref']}]: {len(ud)} clean | {len(peak)} in peak {ps}..{pe}{tag}")
    print(f"     peak dates: {', '.join(peak)}")
    summary.append((ev['name'],ev['ref'],len(ud),len(peak),tag.strip()))
with open(f"{OUT}/rq3_roster_extension_clean_dates.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
    for r in sorted(all_rows,key=lambda x:(x["event"],x["date"],x["collection"])): w.writerow(r)
print("\n"+"="*82); print("ROSTER-EXTENSION SUMMARY (clear>=90%, snow excluded)")
print(f"{'event':<24}{'ref':<11}{'total':>6}{'peak':>6}  flag")
for n,rf,t,p,tag in summary: print(f"{n:<24}{rf:<11}{t:>6}{p:>6}  {tag}")
print(f"\nwrote rq3_roster_extension_clean_dates.csv ({len(all_rows)} rows, {len(EVENTS)} events)")
print("RQ3 ROSTER-EXTENSION ENUMERATION DONE")
