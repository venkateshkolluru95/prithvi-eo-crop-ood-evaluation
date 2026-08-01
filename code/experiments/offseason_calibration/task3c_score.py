#!/usr/bin/env python3
"""TASK 3(c) scoring: read mc_entropy.tif / mc_variance.tif + crop_classification + reclass ref,
compute mean predictive entropy & mean variance over the SAME scored set as OA, fill the MC
columns in offseason_calibration.csv (V2 only; V1 = NA). Print correct->off ECE & MC-entropy
deltas per pair. Run in env r2o."""
import os, glob, csv
import numpy as np, rasterio
EX="/path/to/r2o/crop_paper/examples"
MYT="/path/to/r2o/crop_paper/multi_year_testing"
TE="/path/to/r2o/r2o_crop/temporal_examples"
def P(b,n): return f"{b}/crop_pipeline_output_{n}"
PAIRS={
 "kearney":   dict(ref="CDL",ap="single",    c=P(EX,"kearney_Nebraska_2"),          o=P(TE,"kearney_Nebraska_6")),
 "wichita":   dict(ref="CDL",ap="single",    c=P(EX,"wichita_falls_2"),             o=P(TE,"wichita_falls_6")),
 "dimmitt":   dict(ref="CDL",ap="single",    c=P(EX,"porto_dimmitt_texas_same_year"),o=P(MYT,"porto_dimmitt_texas_multi_year_input")),
 "urbana":    dict(ref="CDL",ap="single",    c=P(EX,"urbana_new"),                  o=P(MYT,"urbana_offseason")),
 "rio_grande":dict(ref="MapBiomas",ap="canonical",c=P(EX,"rio_grande_brazil_multi_year"),o=P(MYT,"rio_grande_brazil_same_year")),
 "comana":    dict(ref="EUCROPMAP",ap="exclude",c=P(EX,"comana_giurgiu_ro_1"),      o=P(MYT,"comana_giurgiu_ro_offseason")),
 "thizy":     dict(ref="EUCROPMAP",ap="exclude",c=P(EX,"thizy_les_bourgs_fr"),      o=P(MYT,"thizy_les_bourgs_offseason")),
 "rainy_river":dict(ref="AAFC",ap="exclude",  c=P(EX,"international_falls_canada"),  o=P(MYT,"international_falls_offseason_0223")),
}
def reclass_path(root,ref,ap):
    base=f"{root}/validation"
    if ref=="CDL":       g=glob.glob(f"{base}/CDL_*_reclassified_13class.tif")
    elif ref=="MapBiomas":g=glob.glob(f"{base}/MAPBIOMAS_*_reclassified_canonical.tif")
    else:                g=glob.glob(f"{base}/{ref}_*_reclassified_{ap}.tif")
    return g[0] if g else None
def mc_means(folder,ref,ap):
    ep=f"{folder}/mc/mc_entropy.tif"; vp=f"{folder}/mc/mc_variance.tif"
    pp=f"{folder}/final_products/crop_classification.tif"; rc=reclass_path(folder,ref,ap)
    if not all(os.path.exists(x) for x in (ep,vp,pp)) or not rc: return None
    with rasterio.open(ep) as s: ent=s.read(1)
    with rasterio.open(vp) as s: var=s.read(1)
    with rasterio.open(pp) as s: pred=s.read(1)
    with rasterio.open(rc) as s: ref_=s.read(1)
    n=min(ent.shape[0],pred.shape[0],ref_.shape[0]); m=min(ent.shape[1],pred.shape[1],ref_.shape[1])
    ent,var,pred,ref_=ent[:n,:m],var[:n,:m],pred[:n,:m],ref_[:n,:m]
    scored=(pred!=255)&(ref_!=255)&np.isfinite(ent)
    if not scored.any(): return None
    return round(float(ent[scored].mean()),4), round(float(var[scored].mean()),6), int(scored.sum())

# load existing calibration csv (ECE/Brier already there), fill MC cols for v2
path=f"{EX}/offseason_calibration.csv"
rows=list(csv.DictReader(open(path)))
mc_store={}
for pid,cfg in PAIRS.items():
    for role,folder in (("correct_season",cfg["c"]),("off_season",cfg["o"])):
        r=mc_means(folder,cfg["ref"],cfg["ap"])
        if r is None: print("  MC MISSING",pid,role); continue
        mc_store[(pid,role)]=r
for r in rows:
    if r["model"]=="v2":
        k=(r["pair_id"],r["window_role"])
        if k in mc_store:
            r["mc_mean_entropy"],r["mc_mean_variance"],_=mc_store[k]
            r["mc_mean_entropy"]=mc_store[k][0]; r["mc_mean_variance"]=mc_store[k][1]
    else:
        r["mc_mean_entropy"]="NA"; r["mc_mean_variance"]="NA"   # V1 stack: MC-dropout not run
cols=["pair_id","model","window_role","ref_source","oa","mean_confidence","ece","brier_toplabel",
      "mc_mean_entropy","mc_mean_variance","n_scored_px"]
with open(path,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
    for r in rows: w.writerow(r)
print(f"offseason_calibration.csv updated with MC columns ({len(mc_store)} v2 folders scored)")

def g(pid,model,role,f):
    for r in rows:
        if r["pair_id"]==pid and r["model"]==model and r["window_role"]==role: return r[f]
print("\n=== RQ2 correct->off deltas (V2): ECE and MC predictive entropy (nats) ===")
print(f"{'pair':<11}{'ECE c->o':>20}{'ΔECE':>9}{'   ':3}{'MCent c->o':>20}{'ΔMCent':>9}")
for pid in PAIRS:
    ec,eo=float(g(pid,'v2','correct_season','ece')),float(g(pid,'v2','off_season','ece'))
    me,mo=g(pid,'v2','correct_season','mc_mean_entropy'),g(pid,'v2','off_season','mc_mean_entropy')
    me,mo=float(me),float(mo)
    print(f"{pid:<11}{f'{ec:.4f}->{eo:.4f}':>20}{eo-ec:>+9.4f}{'   ':3}{f'{me:.4f}->{mo:.4f}':>20}{mo-me:>+9.4f}")
print("\n(RQ2 claim: off-season ECE RISES and/or MC-entropy RISES. + = confirms, - = refutes.)")
