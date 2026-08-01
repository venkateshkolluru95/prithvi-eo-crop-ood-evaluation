#!/usr/bin/env python3
"""CONSOLIDATED generator for offseason_pairs.csv + offseason_pairs_perclass.csv (8 pairs, V1+V2,
all ref types). Reproduces the canonical files. Writes to $OBALL_OUT (temp for dry-run). env r2o.
Sources: validation JSON/CSV for oa/kappa/f1/per-class(precision/recall/f1/support/predicted);
raster for mean_confidence + mean_conf_pred. Class included iff present in per-class table."""
import os, glob, json, csv, datetime
import numpy as np, rasterio
EX="/path/to/r2o/crop_paper/examples"
MYT="/path/to/r2o/crop_paper/multi_year_testing"
TE="/path/to/r2o/r2o_crop/temporal_examples"
ARCH="/path/to/r2o/crop_paper/_archived_events"
OUT=os.environ.get("OBALL_OUT",EX)
def P(b,n): return f"{b}/crop_pipeline_output_{n}"
PREFIX={"CDL":"cdl","AAFC":"aafc","EUCROPMAP":"eucropmap","MapBiomas":"mapbiomas"}
PAIRS=[  # (pair_id, ref, approach, correct_folder, off_folder)
 ("kearney","CDL","single", P(EX,"kearney_Nebraska_2"),           P(TE,"kearney_Nebraska_6")),
 ("wichita","CDL","single", P(EX,"wichita_falls_2"),              P(TE,"wichita_falls_6")),
 ("dimmitt","CDL","single", P(EX,"porto_dimmitt_texas_same_year"),P(MYT,"porto_dimmitt_texas_multi_year_input")),
 ("urbana","CDL","single",  P(EX,"urbana_new"),                   P(MYT,"urbana_offseason")),
 ("rio_grande","MapBiomas","canonical", P(EX,"rio_grande_brazil_multi_year"), P(MYT,"rio_grande_brazil_same_year")),
 ("comana","EUCROPMAP","exclude", P(ARCH,"comana_giurgiu_ro_1"),  P(MYT,"comana_giurgiu_ro_offseason")),
 ("thizy","EUCROPMAP","exclude",  P(EX,"thizy_les_bourgs_fr"),    P(MYT,"thizy_les_bourgs_offseason")),
 ("rainy_river","AAFC","exclude", P(EX,"international_falls_canada"), P(MYT,"international_falls_offseason_0223")),
]
def reclass_path(root,ref,ap):
    b=f"{root}/validation"
    if ref=="CDL": g=glob.glob(f"{b}/CDL_*_reclassified_13class.tif")
    elif ref=="MapBiomas": g=glob.glob(f"{b}/MAPBIOMAS_*_reclassified_canonical.tif")
    else: g=glob.glob(f"{b}/{ref}_*_reclassified_{ap}.tif")
    return g[0] if g else None
def read_metrics(root,ref,ap):
    b=f"{root}/validation"
    if ref=="MapBiomas":
        d=json.load(open(sorted(glob.glob(f"{b}/mapbiomas_summary_canonical_*.json"))[0]))
        yr=str(d.get("reference_year"))
        pc={}
        for r in csv.DictReader(open(f"{b}/mapbiomas_validation_per_class_canonical_{yr}.csv")):
            cid=int(r["class_id"])
            pc[cid]=dict(name=r["class_name"],p=r["precision"],r=r["recall"],f1=r["f1_score"],
                         sup=r["ref_pixels"],npred=r["predicted_pixels"])
        return dict(oa=d["overall_accuracy"],kappa=d["kappa"],f1m=d["f1_macro"],
                    excl=d.get("excluded_cropland_fraction_of_ref"),nv=d.get("n_valid_pixels"),yr=yr,pc=pc)
    pre=PREFIX[ref]
    jf=glob.glob(f"{b}/cdl_validation_metrics_*.json") if ref=="CDL" else glob.glob(f"{b}/{pre}_validation_metrics_{ap}_*.json")
    d=json.load(open(jf[0])); yr=str(d.get("reference_year"))
    tot=d.get("n_total_pixels"); exc=d.get("n_excluded_ref_unmapped")
    excl=round(exc/tot,4) if (tot and exc is not None and tot>0) else (0.0 if exc==0 else None)
    pc={}
    for nm,v in d.get("per_class",{}).items():
        pc[int(v["class_id"])]=dict(name=nm,p=v.get("precision"),r=v.get("recall"),f1=v.get("f1_score"),
                                    sup=v.get("support_ref"),npred=v.get("predicted_count"))
    return dict(oa=d["overall_accuracy"],kappa=d["kappa"],f1m=d["f1_macro"],excl=excl,nv=d.get("n_valid_pixels"),yr=yr,pc=pc)
def rd(p):
    with rasterio.open(p) as s: return s.read(1)
def conf_stats(root,reclass,class_ids):
    """mean over scored + per-class mean_conf_pred for given class_ids."""
    pred=rd(f"{root}/final_products/crop_classification.tif"); conf=rd(f"{root}/final_products/crop_confidence.tif"); ref=rd(reclass)
    n=min(pred.shape[0],conf.shape[0],ref.shape[0]); m=min(pred.shape[1],conf.shape[1],ref.shape[1])
    pred,conf,ref=pred[:n,:m],conf[:n,:m],ref[:n,:m]
    sc=(pred!=255)&(ref!=255)&(conf>=0)&np.isfinite(conf)
    mc_all=round(float(conf[sc].mean()),4) if sc.any() else None   # pairs mean_confidence: float32 (matches build_offseason2)
    per={}
    for c in class_ids:
        pm=(pred==c)&sc
        per[c]=round(float(conf[pm].astype(np.float64).mean()),4) if pm.any() else ""  # perclass: float64 (matches Task-24)
    return mc_all,per
def doy2date(s):
    y=int(str(s)[:4]);d=int(str(s)[4:]); return (datetime.datetime(y,1,1)+datetime.timedelta(days=d-1)).strftime("%Y-%m-%d")
def dates_of(folder):
    sd=json.load(open(f"{folder}/grid_metadata_crop.json"))["selected_dates"]
    d=[doy2date(x) for x in sd]; return d+[""]*(3-len(d))

SC=["event","pair_id","window_role","model","ref_source","approach","ref_year","t1","t2","t3","oa","kappa","f1_macro","mean_confidence","excluded_frac","n_valid_px"]
PCC=["pair_id","event","window_role","model","ref_source","class_id","class_name","precision","recall","f1","support_ref","n_pred_px","mean_conf_pred","frac_pred_area"]
pairs=[]; per=[]
for pid,ref,ap,cf,of in PAIRS:
    for role,folder in (("correct_season",cf),("off_season",of)):
        t=dates_of(folder); ev=os.path.basename(folder).replace("crop_pipeline_output_","")
        for model in ("v2","v1"):
            root=folder if model=="v2" else f"{folder}/v1"
            M=read_metrics(root,ref,ap); rc=reclass_path(root,ref,ap)
            cids=sorted(M["pc"].keys())
            mc_all,mc_per=conf_stats(root,rc,cids)
            pairs.append(dict(event=ev,pair_id=pid,window_role=role,model=model,ref_source=ref,approach=ap,
                ref_year=M["yr"],t1=t[0],t2=t[1],t3=t[2],oa=M["oa"],kappa=M["kappa"],f1_macro=M["f1m"],
                mean_confidence=mc_all,excluded_frac=M["excl"],n_valid_px=M["nv"]))
            for c in cids:
                e=M["pc"][c]; npred=int(e["npred"]); nv=int(M["nv"])
                per.append(dict(pair_id=pid,event=ev,window_role=role,model=model,ref_source=ref,class_id=c,
                    class_name=e["name"],precision=e["p"],recall=e["r"],f1=e["f1"],support_ref=int(e["sup"]),
                    n_pred_px=npred,mean_conf_pred=mc_per[c],frac_pred_area=round(npred/nv,4)))
os.makedirs(OUT,exist_ok=True)
def wcsv(path,rows,cols):
    with open(path,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
        for r in rows: w.writerow(r)
wcsv(f"{OUT}/offseason_pairs.csv",pairs,SC)
wcsv(f"{OUT}/offseason_pairs_perclass.csv",per,PCC)
print(f"wrote {OUT}: pairs={len(pairs)} perclass={len(per)}")
