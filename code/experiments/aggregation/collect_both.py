#!/usr/bin/env python3
"""Collect v1 AND v2 validation metrics into one CSV (adds a `model` column).
v2 metrics live in <event>/validation/; v1 in <event>/v1/validation/."""
import json, os, glob, csv, datetime, re

EX = "/path/to/r2o/crop_paper/examples"
EU_COUNTRY = {"fr":"France","it":"Italy","hu":"Hungary","de":"Germany","es":"Spain","ro":"Romania","serbia":"Serbia"}

def doy_to_date(s):
    try:
        y=int(str(s)[:4]); d=int(str(s)[4:])
        return (datetime.datetime(y,1,1)+datetime.timedelta(days=d-1)).strftime("%Y-%m-%d")
    except Exception: return str(s)

def soy_pc(d):
    pc=d.get("per_class",{}) or {}; s=pc.get("Soybeans")
    return (s.get("precision"),s.get("recall"),s.get("f1_score"),s.get("support_ref")) if s else (None,None,None,None)

def excl(d):
    t=d.get("n_total_pixels"); e=d.get("n_excluded_ref_unmapped")
    return round(e/t,4) if (t and e is not None and t>0) else None

def eu_country(folder):
    for tok,c in EU_COUNTRY.items():
        if folder.endswith("_"+tok) or ("_"+tok+"_") in folder: return c
    if "serbia" in folder: return "Serbia"
    return ""

rows=[]
for d in sorted(glob.glob(os.path.join(EX,"crop_pipeline_output_*"))):
    folder=os.path.basename(d).replace("crop_pipeline_output_","")
    # dates from event grid_metadata
    t1=t2=t3=""
    gm=os.path.join(d,"grid_metadata_crop.json")
    if os.path.exists(gm):
        try:
            g=json.load(open(gm)); ds=[doy_to_date(x) for x in g.get("selected_dates",[])]
            if len(ds)>=3: t1,t2,t3=ds[0],ds[1],ds[2]
        except Exception: pass
    for model,vsub in (("v2","validation"),("v1",os.path.join("v1","validation"))):
        vdir=os.path.join(d,vsub)
        if not os.path.isdir(vdir): continue
        for f in sorted(glob.glob(os.path.join(vdir,"*.json"))):
            b=os.path.basename(f)
            try: dd=json.load(open(f))
            except Exception: continue
            ref=approach=None; cont=country=""; yr=dd.get("reference_year","")
            if b.startswith("mapbiomas_summary_"):
                ref="MapBiomas"; cont="South America"; country=(dd.get("reference_source","") or "").replace("MapBiomas","").strip().title()
                m=re.match(r"mapbiomas_summary_(.+)_(\d{4})\.json",b); approach=m.group(1) if m else "canonical"
                oa,kap,f1m=dd.get("overall_accuracy"),dd.get("kappa"),dd.get("f1_macro")
                sp,sr,sf,spx=dd.get("soybean_precision"),dd.get("soybean_recall"),dd.get("soybean_f1"),dd.get("soybean_ref_pixels")
                ex=dd.get("excluded_cropland_fraction_of_ref"); nv=dd.get("n_valid_pixels")
            elif b.startswith("cdl_validation_metrics"):
                ref="CDL"; cont="North America"; country="United States"; approach="single"
                m=re.search(r"(\d{4})",b); yr=m.group(1) if m else yr
                oa,kap,f1m=dd.get("overall_accuracy"),dd.get("kappa"),dd.get("f1_macro"); sp,sr,sf,spx=soy_pc(dd); ex=excl(dd); nv=dd.get("n_valid_pixels")
            elif b.startswith(("aafc_validation_metrics","eucropmap_validation_metrics","clms_ct_validation_metrics")):
                if b.startswith("aafc"): ref="AAFC"; cont="North America"; country="Canada"
                elif b.startswith("eucropmap"): ref="EUCROPMAP"; cont="Europe"; country=eu_country(folder)
                else: ref="CLMS"; cont="Europe"; country=eu_country(folder)
                m=re.search(r"_(merge|exclude)_(\d{4})\.json",b); approach=m.group(1) if m else (dd.get("approach") or "?")
                if m: yr=m.group(2)
                oa,kap,f1m=dd.get("overall_accuracy"),dd.get("kappa"),dd.get("f1_macro"); sp,sr,sf,spx=soy_pc(dd); ex=excl(dd); nv=dd.get("n_valid_pixels")
            else: continue
            rows.append(dict(event=folder,model=model,continent=cont,country=country,ref_source=ref,
                approach=approach,ref_year=yr,t1=t1,t2=t2,t3=t3,oa=oa,kappa=kap,f1_macro=f1m,
                soy_p=sp,soy_r=sr,soy_f1=sf,soy_ref_px=spx,excluded_frac=ex,n_valid_px=nv))

cols=["event","model","continent","country","ref_source","approach","ref_year","t1","t2","t3",
      "oa","kappa","f1_macro","soy_p","soy_r","soy_f1","soy_ref_px","excluded_frac","n_valid_px"]
with open(os.path.join(EX,"master_results_both.csv"),"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
    for r in rows: w.writerow(r)
json.dump(rows,open(os.path.join(EX,"master_results_both.json"),"w"),indent=1,default=str)
nv1=len([r for r in rows if r["model"]=="v1"]); nv2=len([r for r in rows if r["model"]=="v2"])
print(f"wrote master_results_both.csv: {len(rows)} rows (v1={nv1}, v2={nv2}) across {len(set(r['event'] for r in rows))} events")
