#!/usr/bin/env python3
"""PART A: post-hoc 13->10 class remap of every master_results_both row via the frozen
REMAP, by collapsing each row's saved 13-class confusion matrix. No inference/rasters."""
import json, os, glob, csv, re
import numpy as np

EX="/path/to/r2o/crop_paper/examples"
REMAP={0:0,1:1,2:2,3:3,4:1,5:4,6:5,7:6,8:7,9:7,10:8,11:9,12:9}
NAMES13={0:"Natural Vegetation",1:"Forest",2:"Corn",3:"Soybeans",4:"Wetlands",5:"Developed/Barren",
         6:"Open Water",7:"Winter Wheat",8:"Alfalfa",9:"Fallow/Idle",10:"Cotton",11:"Sorghum",12:"Other"}
def norm(s): return re.sub(r"[^a-z0-9]","",s.lower())
N2ID={norm(v):k for k,v in NAMES13.items()}
N2ID[norm("Fallow/Idle Cropland")]=9
PREFIX={"CDL":"cdl","AAFC":"aafc","EUCROPMAP":"eucropmap","CLMS":"clms_ct","MapBiomas":"mapbiomas"}

def cm_path(ev,model,ref,approach,yr):
    base=f"{EX}/crop_pipeline_output_{ev}/"+("validation" if model=="v2" else "v1/validation")
    pre=PREFIX[ref]
    if ref=="CDL":
        cands=glob.glob(f"{base}/cdl_confusion_matrix_*.csv")
    else:
        cands=glob.glob(f"{base}/{pre}_confusion_matrix_{approach}_*.csv")
    # prefer exact year
    for c in cands:
        if str(yr) in os.path.basename(c): return c
    return cands[0] if cands else None

def parse_cm(path):
    """Return 13x13 float array C[ref,pred]."""
    C=np.zeros((13,13))
    with open(path) as fh:
        rd=csv.reader(fh); hdr=next(rd)
        colids=[]
        for h in hdr[1:]:
            nm=norm(h.split(":",1)[-1])
            colids.append(N2ID.get(nm))
        for row in rd:
            rid=N2ID.get(norm(row[0].split(":",1)[-1]))
            if rid is None: continue
            for j,val in enumerate(row[1:]):
                cj=colids[j]
                if cj is None or not val: continue
                C[rid,cj]+=float(val)
    return C

def collapse(C13,remap):
    C=np.zeros((10,10))
    for i in range(13):
        for j in range(13):
            C[remap[i],remap[j]]+=C13[i,j]
    return C

def metrics_from_cm(C):
    tot=C.sum()
    if tot==0: return None
    rows=C.sum(1); cols=C.sum(0); diag=np.diag(C)
    present=[k for k in range(C.shape[0]) if rows[k]>0 or cols[k]>0]
    oa=diag.sum()/tot
    pe=(rows*cols).sum()/(tot*tot); kappa=(oa-pe)/(1-pe) if (1-pe)!=0 else 0.0
    f1s={}
    for k in present:
        tp=diag[k]; p=tp/cols[k] if cols[k]>0 else 0.0; r=tp/rows[k] if rows[k]>0 else 0.0
        f1s[k]=(2*p*r/(p+r)) if (p+r)>0 else 0.0
    f1m=np.mean([f1s[k] for k in present]) if present else 0.0
    return dict(oa=round(float(oa),4),kappa=round(float(kappa),4),f1m=round(float(f1m),4),f1s={k:round(float(v),4) for k,v in f1s.items()},present=present)

def soy_prf(C, cls=3):
    rows=C.sum(1); cols=C.sum(0); tp=C[cls,cls]
    p=tp/cols[cls] if cols[cls]>0 else 0.0; r=tp/rows[cls] if rows[cls]>0 else 0.0
    f1=(2*p*r/(p+r)) if (p+r)>0 else 0.0
    return round(float(p),4),round(float(r),4),round(float(f1),4)

rows=json.load(open(f"{EX}/master_results_both.json"))
def num(x):
    try:return float(x)
    except:return None
out=[]; mism=[]; missing=[]; nd_lt=0; deltas=[]
for r in rows:
    ev,model,ref,ap,yr=r["event"],r["model"],r["ref_source"],r["approach"],r["ref_year"]
    cp=cm_path(ev,model,ref,ap,yr)
    r10=dict(r)
    if not cp:
        missing.append((ev,model,ref,ap)); out.append(r10); continue
    C13=parse_cm(cp)
    if C13.sum()==0:
        missing.append((ev,model,ref,ap,"ZERO_CM:"+os.path.basename(cp))); out.append(r10); continue
    # self-check: 13-class recompute vs master
    m13=metrics_from_cm(C13)
    if m13 and num(r["oa"]) is not None and abs(m13["oa"]-num(r["oa"]))>0.002:
        mism.append((ev,model,ref,ap,m13["oa"],r["oa"]))
    # 10-class
    C10=collapse(C13,REMAP); m10=metrics_from_cm(C10)
    if m10 is None: missing.append((ev,model,ref,ap,"NONE10")); out.append(r10); continue
    sp,sr,sf=soy_prf(C10,3)
    r10["oa"]=m10["oa"]; r10["kappa"]=m10["kappa"]; r10["f1_macro"]=m10["f1m"]
    r10["soy_p"]=sp; r10["soy_r"]=sr; r10["soy_f1"]=sf
    out.append(r10)
    if num(r["oa"]) is not None:
        d=m10["oa"]-num(r["oa"]); deltas.append((ref,r["continent"],model,d))
        if m10["oa"]<num(r["oa"])-1e-9: nd_lt+=1

cols=list(rows[0].keys())
with open(f"{EX}/master_results_both_10class.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
    for r in out: w.writerow(r)
json.dump(out,open(f"{EX}/master_results_both_10class.json","w"),indent=1,default=str)

print("rows in: %d  rows out: %d  (lost: %d)"%(len(rows),len(out),len(rows)-len(out)))
print("missing CM: %d ; self-check 13-class mismatches (>0.002 OA): %d"%(len(missing),len(mism)))
for m in mism[:8]: print("   MISMATCH",m)
for m in missing[:8]: print("   MISSING",m)
print("rows where 10class OA < 13class OA: %d"%nd_lt)
def mean(v):return sum(v)/len(v) if v else float("nan")
print("\n=== mean deltaOA (10 - 13) by reference x model ===")
for ref in ["CDL","MapBiomas","AAFC","EUCROPMAP","CLMS"]:
    for mo in ["v1","v2"]:
        ds=[d for rf,co,m,d in deltas if rf==ref and m==mo]
        if ds: print("  %-10s %s  +%.4f  (n=%d)"%(ref,mo,mean(ds),len(ds)))
print("\n=== mean deltaOA (10 - 13) by region x model ===")
for co in ["North America","South America","Europe"]:
    for mo in ["v1","v2"]:
        ds=[d for rf,c,m,d in deltas if c==co and m==mo]
        if ds: print("  %-15s %s  +%.4f  (n=%d)"%(co,mo,mean(ds),len(ds)))
