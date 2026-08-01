#!/usr/bin/env python3
"""RQ3 Script C (env r2o_crop): score V1 gap-sweep preds vs cached ref -> append to rq3_gapsweep.csv;
add doa_vs_wide (per event,model); compute rq3_slide_stability.csv (+ perclass) from slide preds."""
import os,glob,csv,json
import numpy as np, rasterio
EX="/path/to/r2o/crop_paper/examples"; TS="/path/to/r2o/crop_paper/temporal_slide"; CACHE=f"{TS}/cache"
CROP_IDS=(2,3,7,8,10,11)
NAMES13={0:"NatVeg",1:"Forest",2:"Corn",3:"Soybeans",4:"Wetlands",5:"Developed",6:"Water",7:"WinterWheat",8:"Alfalfa",9:"Fallow",10:"Cotton",11:"Sorghum",12:"Other"}
KEYCROP=json.load(open(f"{TS}/rq3_keycrop.json"))
def reclass_of(folder):
    b=f"{folder}/validation"
    for pat,ref in [("CDL_*_reclassified_13class.tif","CDL"),("AAFC_*_reclassified_exclude.tif","AAFC"),
                    ("EUCROPMAP_*_reclassified_exclude.tif","EUCROPMAP"),("MAPBIOMAS_*_reclassified_canonical.tif","MapBiomas")]:
        g=glob.glob(f"{b}/{pat}")
        if g: return ref,g[0]
    return None,None
def refimg_of(e):
    folder=f"{EX}/crop_pipeline_output_{e}"; ref,rcp=reclass_of(folder)
    g=json.load(open(f"{folder}/grid_metadata_crop.json")); H=g["original_height"]; W=g["original_width"]
    with rasterio.open(rcp) as s: r=s.read(1)
    if r.shape!=(H,W):
        nn=min(r.shape[0],H); mm=min(r.shape[1],W); t=np.full((H,W),255,r.dtype); t[:nn,:mm]=r[:nn,:mm]; r=t
    return r,H,W
def metrics(pred,ref,conf=None):
    valid=(pred!=255)&(ref!=255); n=int(valid.sum())
    if n==0: return None
    yt=ref[valid].astype(int); yp=pred[valid].astype(int); C=np.zeros((13,13)); np.add.at(C,(yt,yp),1)
    diag=np.diag(C); rows=C.sum(1); cols=C.sum(0); oa=diag.sum()/n
    pe=(rows*cols).sum()/(n*n); kap=(oa-pe)/(1-pe) if (1-pe)!=0 else 0.0
    f1={}
    for k in range(13):
        p=diag[k]/cols[k] if cols[k]>0 else 0; r=diag[k]/rows[k] if rows[k]>0 else 0
        f1[k]=round(2*p*r/(p+r),4) if (p+r)>0 else 0.0
    mc=""
    if conf is not None: mc=round(float(np.nanmean(conf[valid])),4)
    return dict(oa=round(oa,4),kappa=round(kap,4),f1=f1,mconf=mc,nvalid=n)

# ---- 1) score V1 gap-sweep ----
GS=f"{TS}/rq3_gapsweep.csv"; rows=list(csv.DictReader(open(GS)))
have_v1=set((r["event"],r["spacing_label"]) for r in rows if r["model"]=="v1")
refcache={}
for wd in sorted(glob.glob(f"{CACHE}/*/gapwin/*")):
    e=wd.split("/cache/")[1].split("/")[0]; label=os.path.basename(wd)
    if (e,label) in have_v1: continue
    pp=f"{wd}/v1/final_products/crop_classification.tif"; cp=f"{wd}/v1/final_products/crop_confidence.tif"
    if not os.path.exists(pp): print("  no v1 pred:",e,label); continue
    if e not in refcache: refcache[e]=refimg_of(e)
    ref,H,W=refcache[e]
    with rasterio.open(pp) as s: pr=s.read(1)
    cf=None
    if os.path.exists(cp):
        with rasterio.open(cp) as s: cf=s.read(1).astype(float)
    n=min(pr.shape[0],H); m=min(pr.shape[1],W); pr=pr[:n,:m]; rr=ref[:n,:m]; 
    if cf is not None: cf=cf[:n,:m]
    mm=metrics(pr,rr,cf)
    if not mm: continue
    key=KEYCROP.get(e,-1); kf=mm["f1"].get(str(key),mm["f1"].get(key,"")) if key>=0 else ""
    # find arm/t from matching v2 row
    base=next((r for r in rows if r["event"]==e and r["spacing_label"]==label and r["model"]=="v2"),{})
    rows.append(dict(event=e,spacing_label=label,t1=base.get("t1",""),t2=base.get("t2",""),t3=base.get("t3",""),
        arm_days=base.get("arm_days",""),model="v1",oa=mm["oa"],kappa=mm["kappa"],key_crop_f1=kf,
        corn_f1=mm["f1"][2],soy_f1=mm["f1"][3],wwheat_f1=mm["f1"][7],cotton_f1=mm["f1"][10],mean_conf=mm["mconf"],nvalid=mm["nvalid"]))
# doa_vs_wide per (event,model)
widx={}
for r in rows:
    if r["spacing_label"]=="WIDE": widx[(r["event"],r["model"])]=float(r["oa"])
for r in rows:
    w=widx.get((r["event"],r["model"]))
    r["doa_vs_wide"]=round(float(r["oa"])-w,4) if w is not None else ""
GSCOLS=["event","spacing_label","t1","t2","t3","arm_days","model","oa","kappa","key_crop_f1","corn_f1","soy_f1","wwheat_f1","cotton_f1","mean_conf","doa_vs_wide","nvalid"]
rows.sort(key=lambda r:(r["event"],r["model"],{"WIDE":0,"MEDIUM":1,"NARROW":2,"TIGHT":3}.get(r["spacing_label"],9)))
with open(GS,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=GSCOLS); w.writeheader()
    for r in rows: w.writerow({k:r.get(k,"") for k in GSCOLS})
print(f"gap-sweep rows total: {len(rows)} (with doa_vs_wide)")

# ---- 2) slide stability ----
slide=list(csv.DictReader(open(f"{TS}/rq3_slide.csv")))
by=({})
for r in slide: by.setdefault(r["event"],[]).append(r)
summ=[]; perclass=[]
for e,rs in by.items():
    rs=sorted(rs,key=lambda r:int(r["window_idx"]))
    oas=[float(r["oa"]) for r in rs]; confs=[float(r["mean_conf"]) for r in rs]; kaps=[float(r["kappa"]) for r in rs]
    # per-class area cv/range
    for k in range(13):
        a=[float(r[f"fp{k}"]) for r in rs]; mean=np.mean(a); cv=(np.std(a)/mean) if mean>0 else 0.0
        perclass.append(dict(event=e,class_id=k,class_name=NAMES13[k],area_mean=round(mean,5),
            area_cv=round(float(cv),4),area_range=round(float(max(a)-min(a)),5)))
    # pixel-level stability from saved preds
    preds=[]
    for r in rs:
        pf=f"{CACHE}/{e}/slide_preds/W{r['window_idx']}_pred.tif"
        if os.path.exists(pf):
            with rasterio.open(pf) as s: preds.append(s.read(1))
    pix_all=""; dom_stab={}
    if len(preds)>=2:
        n=min(p.shape[0] for p in preds); m=min(p.shape[1] for p in preds); P=np.stack([p[:n,:m] for p in preds])
        valid=np.all(P!=255,axis=0); same=np.all(P==P[0],axis=0)
        pix_all=round(float(same[valid].mean()),4) if valid.any() else ""
        # dominant classes by mean predicted area
        meanarea={k:np.mean([float(r[f"fp{k}"]) for r in rs]) for k in range(13)}
        dom=[k for k,_ in sorted(meanarea.items(),key=lambda x:-x[1])[:3]]
        for k in dom:
            everk=np.any(P==k,axis=0)&valid; allk=np.all(P==k,axis=0)&valid
            dom_stab[k]=round(float(allk.sum()/everk.sum()),4) if everk.sum()>0 else 0.0
    # confidence flags bad window?
    corr=""; minconf_is_minoa=""
    if len(oas)>=2 and np.std(confs)>0 and np.std(oas)>0:
        corr=round(float(np.corrcoef(confs,oas)[0,1]),3)
        minconf_is_minoa = (int(np.argmin(confs))==int(np.argmin(oas)))
    summ.append(dict(event=e,n_windows=len(rs),oa_min=round(min(oas),4),oa_max=round(max(oas),4),oa_range=round(max(oas)-min(oas),4),
        kappa_range=round(max(kaps)-min(kaps),4),conf_min=round(min(confs),4),conf_max=round(max(confs),4),
        conf_oa_corr=corr,minconf_is_minoa=minconf_is_minoa,pixel_stable_frac_all=pix_all,
        dom1=NAMES13.get(list(dom_stab)[0]) if dom_stab else "",dom1_stab=list(dom_stab.values())[0] if dom_stab else "",
        dom2=NAMES13.get(list(dom_stab)[1]) if len(dom_stab)>1 else "",dom2_stab=list(dom_stab.values())[1] if len(dom_stab)>1 else "",
        dom3=NAMES13.get(list(dom_stab)[2]) if len(dom_stab)>2 else "",dom3_stab=list(dom_stab.values())[2] if len(dom_stab)>2 else ""))
SC=["event","n_windows","oa_min","oa_max","oa_range","kappa_range","conf_min","conf_max","conf_oa_corr","minconf_is_minoa","pixel_stable_frac_all","dom1","dom1_stab","dom2","dom2_stab","dom3","dom3_stab"]
with open(f"{TS}/rq3_slide_stability.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=SC); w.writeheader()
    for r in summ: w.writerow(r)
with open(f"{TS}/rq3_slide_stability_perclass.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=["event","class_id","class_name","area_mean","area_cv","area_range"]); w.writeheader()
    for r in perclass: w.writerow(r)
print(f"slide stability: {len(summ)} events, {len(perclass)} perclass rows")
print("SCRIPT C DONE")
