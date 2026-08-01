#!/usr/bin/env python3
"""PART B v2 - corrected phasing rules (relabel only; metrics unchanged).
FIX1 widened NH-summer window (T2 ~May..mid-Sep, T3 at/after peak); austral Dec-Feb; Med Mar-May.
FIX2 T1 never drives mis (only T2/T3/spread). FIX3 lc_na = MapBiomas Argentina/Peru only."""
import json, os, glob, csv, datetime
EX="/path/to/r2o/crop_paper/examples"
rows=json.load(open(f"{EX}/master_results_both.json"))
OLD=json.load(open("/tmp/old_phasing.json"))
def num(x):
    try:return float(x)
    except:return None
PRIM={"CDL":"single","AAFC":"exclude","MapBiomas":"canonical","EUCROPMAP":"exclude","CLMS":"merge"}
REFPRIO=["CDL","AAFC","MapBiomas","EUCROPMAP","CLMS"]
CROP_IDS={2,3,7,8,9,10,11}

def doy(s): return int(str(s)[4:])
def to_date(s):
    y=int(str(s)[:4]);dd=int(str(s)[4:]);return (datetime.datetime(y,1,1)+datetime.timedelta(days=dd-1)).strftime("%Y-%m-%d")
def spread_weeks(ds):
    s=sorted(ds); gaps=[(s[1]-s[0]),(s[2]-s[1]),(s[0]+365-s[2])]; return round((365-max(gaps))/7.0,1)

def is_lcna(ref,country): return ref=="MapBiomas" and country in ("Argentina","Peru")
def category(country):
    if country=="Spain": return "mediterranean"
    if country in ("Brazil","Bolivia"): return "austral"
    return "nh_summer"
PEAKLAB={"nh_summer":"mid-Jul..late-Aug","austral":"Dec-Jan","mediterranean":"Mar-May"}
PEAKDOY={"nh_summer":209,"austral":1,"mediterranean":105}
def off_weeks(t2,peak):
    d=t2-peak; d=((d+182)%365)-182; return round(d/7.0,1)

def phasing(cat,dd):
    t2,t3=dd[1],dd[2]; sp=spread_weeks(dd); bunched=sp<6
    if cat=="nh_summer":
        t2_well=121<=t2<=258            # ~May1..Sep15
        t2_off = t2<105 or t2>304       # before ~mid-Apr or after ~Oct
        t3_peak= t3>=196                # T3 at/after peak (~mid-Jul onward)
        t3_dorm= t3<121 or t3>334       # T3 in dormancy
        if t2_well and t3_peak and not bunched and not t3_dorm: return "well_phased"
        if t2_off or bunched or t3_dorm: return "mis_phased"
        return "borderline"
    if cat=="austral":
        core=lambda d: d>=335 or d<=59          # Dec1..Feb28
        novmar=lambda d: d>=305 or d<=90        # Nov..Mar
        t3_dorm= 152<=t3<=243                    # austral deep winter Jun..Aug (Apr=harvest, not dormant)
        if core(t2) and not bunched and not t3_dorm: return "well_phased"
        if (not novmar(t2)) or bunched or t3_dorm: return "mis_phased"
        return "borderline"
    # mediterranean
    if 60<=t2<=151 and not bunched: return "well_phased"
    if t2<46 or t2>165 or bunched:  return "mis_phased"
    return "borderline"

def cov_report(folder,sd):
    for fn in ["bbox_coverage_report.json","pipeline_results_summary.json"]:
        p=f"{folder}/{fn}"
        if os.path.exists(p):
            d=json.load(open(p)); pd=d.get("per_date") or (d.get("coverage",{}) or {}).get("per_date")
            if pd: return [round(pd.get(str(x),{}).get("coverage_pct",float("nan")),1) if str(x) in pd else None for x in sd]
    return [None,None,None]
def v2_perclass(folder,ref,ap):
    base=f"{folder}/validation"; pc={}
    if ref=="MapBiomas":
        cf=glob.glob(f"{base}/mapbiomas_validation_per_class_canonical_*.csv")
        if cf:
            for r in csv.DictReader(open(cf[0])): pc[int(r["class_id"])]=dict(f1=float(r["f1_score"]),sup=int(r["ref_pixels"]),name=r["class_name"])
    else:
        pre={"CDL":"cdl","AAFC":"aafc","EUCROPMAP":"eucropmap","CLMS":"clms_ct"}[ref]
        jf=glob.glob(f"{base}/{pre}_validation_metrics_*.json") if ref=="CDL" else glob.glob(f"{base}/{pre}_validation_metrics_{ap}_*.json")
        if jf:
            for nm,v in json.load(open(jf[0])).get("per_class",{}).items():
                pc[int(v["class_id"])]=dict(f1=v.get("f1_score",v.get("f1",0)),sup=v.get("support_ref",v.get("support",0)),name=nm)
    return pc

byev={}
for r in rows: byev.setdefault(r["event"],[]).append(r)
audit=[]
for ev,rs in byev.items():
    refs=set(r["ref_source"] for r in rs); ref=next((x for x in REFPRIO if x in refs),None)
    if not ref: continue
    ap=PRIM[ref]
    v2=next((r for r in rs if r["model"]=="v2" and r["ref_source"]==ref and r["approach"]==ap),None)
    v1=next((r for r in rs if r["model"]=="v1" and r["ref_source"]==ref and r["approach"]==ap),None)
    if not v2: continue
    country=v2["country"]; region=v2["continent"]
    folder=f"{EX}/crop_pipeline_output_{ev}"
    gm=json.load(open(f"{folder}/grid_metadata_crop.json")); sd=gm["selected_dates"]
    t=[to_date(x) for x in sd]; dd=[doy(x) for x in sd]
    cov=cov_report(folder,sd); pc=v2_perclass(folder,ref,ap)
    lcna=is_lcna(ref,country); cat=category(country)
    if lcna:
        label="lc_na"; off=""; peak="n/a"; crop="lc"
    else:
        crop="crop"; peak=PEAKLAB[cat]; off=off_weeks(dd[1],PEAKDOY[cat]); label=phasing(cat,dd)
    pool=[c for c in pc if c in CROP_IDS] if not lcna else list(pc.keys())
    if not pool: pool=list(pc.keys())
    key=max(pool,key=lambda c:pc[c]["sup"]) if pool else None
    audit.append(dict(event=ev,region=region,country=country,crop_or_lc=crop,ref_source=ref,expected_peak=peak,
        t1=t[0],t2=t[1],t3=t[2],T2_offset_weeks=off,phasing_label=label,
        valid_pct_t1=cov[0],valid_pct_t2=cov[1],valid_pct_t3=cov[2],excluded_frac=v2.get("excluded_frac"),
        oa_v2=num(v2["oa"]),oa_v1=num(v1["oa"]) if v1 else None,
        key_class=pc[key]["name"] if key is not None else "",key_crop_or_class_f1_v2=round(pc[key]["f1"],4) if key is not None else None))

cols=["event","region","country","crop_or_lc","ref_source","expected_peak","t1","t2","t3","T2_offset_weeks","phasing_label","valid_pct_t1","valid_pct_t2","valid_pct_t3","excluded_frac","oa_v2","oa_v1","key_class","key_crop_or_class_f1_v2"]
with open(f"{EX}/audit_phenology_coverage.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
    for r in sorted(audit,key=lambda a:(a["phasing_label"],-(a["oa_v2"] or 0))): w.writerow(r)
for a in audit:
    a["flag"]=[]
    if a["phasing_label"]=="mis_phased" and (a["oa_v2"] or 1)<0.45: a["flag"].append("window_confounded")
    if a["phasing_label"]=="well_phased" and (a["oa_v2"] or 1)<0.45: a["flag"].append("genuine_OOD")
    if (a["excluded_frac"] or 0)>0.50: a["flag"].append("unreliable_OA")

from collections import Counter
print("NEW buckets:",dict(Counter(a["phasing_label"] for a in audit)))
print("\n=== MOVED events (old -> new) ===")
for a in sorted(audit,key=lambda a:a["event"]):
    o=OLD.get(a["event"])
    if o!=a["phasing_label"]: print("  %-30s %s -> %s"%(a["event"],o,a["phasing_label"]))
exp_well=["SD_new","urbana_new","prineville_oregon","kearney_Nebraska_2","wichita_falls_2","appleton_wisconsin_1","porto_lafayette_new_orleans","Alabama_1","rio_grande_brazil_multi_year"]
print("\n=== SANITY: expected-well events -> new label ===")
for e in exp_well:
    a=next((x for x in audit if x["event"]==e),None)
    print("  %-30s %s (T2=%s off=%sw OAv2=%s)"%(e,a["phasing_label"] if a else "MISSING",a["t2"] if a else "",a["T2_offset_weeks"] if a else "",a["oa_v2"] if a else ""))
print("\n=== mis_phased (new) ===")
for a in sorted(audit,key=lambda a:a["t2"]):
    if a["phasing_label"]=="mis_phased": print("  %-30s cat-based T2=%s off=%sw OAv2=%.3f %s"%(a["event"],a["t2"],a["T2_offset_weeks"],a["oa_v2"] or 0," ".join(a["flag"])))
print("\n=== genuine_OOD (well_phased & OA_v2<0.45) ===")
print("  ",[a["event"] for a in audit if "genuine_OOD" in a["flag"]])
print("=== unreliable_OA (excl>0.5) ===")
print("  ",[(a["event"],a["excluded_frac"]) for a in audit if "unreliable_OA" in a["flag"]])
print("=== lc_na (new) ===")
print("  ",[a["event"] for a in audit if a["phasing_label"]=="lc_na"])
pa=next(x for x in audit if x["event"]=="porto_alegre_brazil_small_area")
print("\nVERIFY porto_alegre: T2=%s off=%sw phasing=%s"%(pa["t2"],pa["T2_offset_weeks"],pa["phasing_label"]))
