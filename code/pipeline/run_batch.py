#!/usr/bin/env python3
"""
Overnight BATCH runner for crop events: runs each event end-to-end
(inference in r2o_crop  +  MapBiomas validation auto-shelled to r2o), one after
another, unattended. Robust: a failure in one event does NOT stop the batch.

Reads a JSON list of events (default: batch_events.json next to this file). Each
event = {name, bbox:[W,S,E,N], dates:[YYYY-MM-DD x3], region?, ref_year?, run_validation?}.
region defaults to "auto" (GAUL auto-detect); ref_year defaults to the T2 (central)
frame year. Writes per-event run.log + a master batch_summary.json + batch.log.

LAUNCH (detached, survives logout):
    cd /path/to/r2o/crop_paper/examples
    conda activate r2o_crop
    CUDA_VISIBLE_DEVICES=0 nohup python -u run_batch.py > batch.log 2>&1 &
    echo "batch PID $!"

PREFLIGHT (no inference; check region/year/coverage/unmapped codes for all events):
    conda activate r2o_crop
    python run_batch.py --preflight

CHECK PROGRESS later:
    tail -f batch.log            # overall
    cat batch_summary.json       # per-event status + metrics so far
"""
import os
import sys
import json
import time
import argparse
import subprocess

BASE = "/path/to/r2o/crop_paper/examples"
GEN = os.path.join(BASE, "gen_runner3.py")              # runner generator (multiband, coverage-probing)
CHUNK8 = "/path/to/r2o/r2o_crop/chunk8_refs_extra.py"
CONDA = "source ~/anaconda3/etc/profile.d/conda.sh"


def t2_year(dates):
    return int(dates[1][:4])


def gen_event(ev):
    """Generate <event>/0_codes/run_event.py for this event from the master notebook."""
    name = ev["name"]
    base = ev.get("output_base", BASE)
    out = os.path.join(base, name)
    codes = os.path.join(out, "0_codes")
    os.makedirs(codes, exist_ok=True)
    ry = ev.get("ref_year") or t2_year(ev["dates"])
    args = [sys.executable, GEN,
            os.path.join(codes, "run_event.py"),
            name, base,
            ",".join(ev["dates"]), str(ry),
            ",".join(str(x) for x in ev["bbox"]),
            ev.get("region", "auto")]
    subprocess.run(args, check=True)
    return out, ry


def preflight(events):
    """Resolve network + ref_year + coverage for each event FROM ITS CONFIG
    (bbox/dates) -- no inference, no event folder needed. Uses GAUL auto-detect if
    Earth Engine is importable, else the bbox-extent fallback."""
    sys.path.insert(0, "/path/to/r2o/r2o_crop")
    import chunk8_refs_extra as r
    print(f"PREFLIGHT — {len(events)} events (config-only; no inference)\n")
    ok = []
    for ev in events:
        nm = ev["name"]
        bbox = ev["bbox"]
        ry = ev.get("ref_year") or t2_year(ev["dates"])
        try:
            net = r.resolve_region(ev.get("region", "auto"), bbox)
            asset, band, coll = r.resolve_network_asset(net, ry)
            y0, y1 = r.MAPBIOMAS_NETWORKS[net]["years"]
            print(f"  {nm}\n     net={net} (coll {coll}, {y0}-{y1})  ref_year={ry} (T2)  "
                  f"-> band {band}  [VALIDATES]")
            ok.append(nm)
        except ValueError as e:
            print(f"  {nm}\n     ref_year={ry} (T2)  ⚠ {e}\n     -> inference will run; "
                  f"validation will be SKIPPED")
    print(f"\nPreflight done. {len(ok)}/{len(events)} will validate; the rest run "
          f"inference-only (no year-matched MapBiomas).")


def collect_metrics(out, ry):
    summ = os.path.join(out, "validation", f"mapbiomas_summary_canonical_{ry}.json")
    if not os.path.exists(summ):
        return {}
    d = json.load(open(summ))
    return {k: d.get(k) for k in ("reference_source", "reference_year", "overall_accuracy",
                                  "kappa", "f1_macro", "soybean_precision", "soybean_recall",
                                  "soybean_f1", "soybean_ref_pixels",
                                  "unmapped_fraction_of_ref")}


def run_all(events):
    t0 = time.time()
    results = []
    n = len(events)
    print(f"BATCH START {time.strftime('%Y-%m-%d %H:%M:%S')} — {n} events (sequential)\n")
    for i, ev in enumerate(events, 1):
        name = ev["name"]
        stamp = time.strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n{'='*72}\n[{i}/{n}] {name}   {stamp}\n{'='*72}", flush=True)
        rec = {"event": name, "started": stamp}
        try:
            out, ry = gen_event(ev)
            rec["ref_year"] = ry
            log = os.path.join(out, "0_codes", "run.log")
            with open(log, "w") as lf:
                rc = subprocess.run([sys.executable, "-u",
                                     os.path.join(out, "0_codes", "run_event.py")],
                                    stdout=lf, stderr=subprocess.STDOUT).returncode
            rec["exit_code"] = rc
            rec.update(collect_metrics(out, ry))
            tail = ""
            try:
                tail = subprocess.run(["tail", "-n", "3", log], capture_output=True,
                                      text=True).stdout.strip()
            except Exception:
                pass
            print(f"  exit={rc}  OA={rec.get('overall_accuracy')}  "
                  f"soyF1={rec.get('soybean_f1')}  unmapped={rec.get('unmapped_fraction_of_ref')}")
            if tail:
                print(f"  log tail: {tail}")
        except Exception as e:
            rec["exit_code"] = -1
            rec["error"] = str(e)[:300]
            print(f"  ERROR: {e}")
        results.append(rec)
        json.dump(results, open(os.path.join(BASE, "batch_summary.json"), "w"), indent=2)

    dt = (time.time() - t0) / 60.0
    print(f"\n{'#'*72}\nBATCH COMPLETE {time.strftime('%Y-%m-%d %H:%M:%S')}  ({dt:.1f} min)\n{'#'*72}")
    for r in results:
        print(f"  {r['event']:<48} exit={r.get('exit_code')}  "
              f"OA={r.get('overall_accuracy')}  soyF1={r.get('soybean_f1')}")
    print(f"\nFull summary: {os.path.join(BASE, 'batch_summary.json')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(BASE, "batch_events.json"))
    ap.add_argument("--preflight", action="store_true",
                    help="resolve-only dry run for all events (network/year/coverage); no inference")
    a = ap.parse_args()
    events = json.load(open(a.config))
    if not isinstance(events, list):
        events = events.get("events", [])
    print(f"Loaded {len(events)} events from {a.config}")
    (preflight if a.preflight else run_all)(events)


if __name__ == "__main__":
    main()
