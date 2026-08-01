#!/usr/bin/env python3
"""Build 4 tables (master + off-season, each: metadata + accuracy) as CSVs + one xlsx.
Accuracy from saved confusion matrices: OA/Pmacro/Rmacro/F1macro/meanIoU/area-bias/kappa
at 13-class and 10-class, for V2 and V1. Run in env r2o."""
import json, os, glob, csv, datetime, re
import numpy as np, rasterio
EX="/path/to/r2o/crop_paper/examples"
MYT="/path/to/r2o/crop_paper/multi_year_testing"
TE="/path/to/r2o/r2o_crop/temporal_examples"
REMAP={0:0,1:1,2:2,3:3,4:1,5:4,6:5,7:6,8:7,9:7,10:8,11:9,12:9}
NAMES13={0:"Natural Vegetation",1:"Forest",2:"Corn",3:"Soybeans",4:"Wetlands",5:"Developed/Barren",6:"Open Water",7:"Winter Wheat",8:"Alfalfa",9:"Fallow/Idle",10:"Cotton",11:"Sorghum",12:"Other"}
def nrm(s): return re.sub(r"[^a-z0-9]","",s.lower())
N2ID={nrm(v):k for k,v in NAMES13.items()}; N2ID[nrm("Fallow/Idle Cropland")]=9
PRIM={"CDL":"single","AAFC":"exclude","MapBiomas":"canonical","EUCROPMAP":"exclude","CLMS":"exclude"}
PREFIX={"CDL":"cdl","AAFC":"aafc","MapBiomas":"mapbiomas","EUCROPMAP":"eucropmap","CLMS":"clms_ct"}
import sys
WITH_MASTER = "--with-master" in sys.argv  # default: write ONLY derived off-season CSVs; never touch master/xlsx

def parse_cm(path):
    C=np.zeros((13,13))
    with open(path) as fh:
        rd=csv.reader(fh); hdr=next(rd); cols=[N2ID.get(nrm(h.split(":",1)[-1])) for h in hdr[1:]]
        for row in rd:
            ri=N2ID.get(nrm(row[0].split(":",1)[-1]))
            if ri is None: continue
            for j,val in enumerate(row[1:]):
                cj=cols[j]
                if cj is None or not val: continue
                C[ri,cj]+=float(val)
    return C
def collapse(C):
    O=np.zeros((10,10))
    for i in range(13):
        for j in range(13): O[REMAP[i],REMAP[j]]+=C[i,j]
    return O
def metrics(C):
    tot=C.sum()
    if tot==0: return None
    rows=C.sum(1); cols=C.sum(0); diag=np.diag(C)
    pres=[k for k in range(C.shape[0]) if rows[k]>0 or cols[k]>0]
    oa=diag.sum()/tot; pe=(rows*cols).sum()/(tot*tot); kap=(oa-pe)/(1-pe) if (1-pe)!=0 else 0.0
    ps=[];rs=[];fs=[];ious=[]
    for k in pres:
        tp=diag[k]; p=tp/cols[k] if cols[k]>0 else 0.0; r=tp/rows[k] if rows[k]>0 else 0.0
        f=2*p*r/(p+r) if (p+r)>0 else 0.0; den=rows[k]+cols[k]-tp; iou=tp/den if den>0 else 0.0
        ps.append(p);rs.append(r);fs.append(f);ious.append(iou)
    mean=lambda a: sum(a)/len(a) if a else 0.0
    # Variant C - Pontius quantity disagreement = 0.5*sum_c|pred_freq-ref_freq| over ALL classes (0..1)
    qd=float(0.5*np.abs(cols-rows).sum()/tot)
    return dict(oa=round(oa,4),kappa=round(kap,4),precision=round(mean(ps),4),recall=round(mean(rs),4),
                f1=round(mean(fs),4),mean_iou=round(mean(ious),4),quantity_disagreement=round(qd,4))

# FROZEN crop-class set (13-class indices) for area_bias_crop (Variant B): Corn(2),Soybeans(3),
# Winter Wheat(7),Alfalfa(8),Cotton(10),Sorghum(11). Fallow/Idle(9) EXCLUDED. Identical across events.
CROP_BIAS_IDS=(2,3,7,8,10,11)
def crop_area_bias(C13):
    cols=C13.sum(0); rows=C13.sum(1)
    predc=sum(cols[c] for c in CROP_BIAS_IDS); refc=sum(rows[c] for c in CROP_BIAS_IDS)
    return round(float(predc/refc),4) if refc>0 else ""
def cm_file(root,ref,ap):
    base=f"{root}/validation"; pre=PREFIX[ref]
    if ref=="CDL": g=glob.glob(f"{base}/cdl_confusion_matrix_*.csv")
    else: g=glob.glob(f"{base}/{pre}_confusion_matrix_{ap}_*.csv")
    return g[0] if g else None
def refs_present(folder):
    out=[]
    for ref in ["CDL","AAFC","MapBiomas","EUCROPMAP"]:  # legacy 5th ref removed per Task 23 - do not reintroduce
        if cm_file(folder,ref,PRIM[ref]): out.append(ref)
    return out
def doy2date(s):
    y=int(str(s)[:4]);d=int(str(s)[4:]);return (datetime.datetime(y,1,1)+datetime.timedelta(days=d-1)).strftime("%Y-%m-%d")
def meta(folder):
    gm=json.load(open(f"{folder}/grid_metadata_crop.json")); sd=gm["selected_dates"]
    tr=gm["transform"]; W=gm["original_width"]; H=gm["original_height"]
    W_,S_,E_,N_=tr[2],tr[5]+H*tr[4],tr[2]+W*tr[0],tr[5]
    dts=[doy2date(x) for x in sd]
    area_km2=round(W*H*0.0009,1)
    cloud=shadow=None
    mp=f"{folder}/final_products/mask_layer.tif"
    if os.path.exists(mp):
        with rasterio.open(mp) as s: m=s.read(1)
        tot=m.size; cloud=round(100*np.count_nonzero(m==1)/tot,2); shadow=round(100*np.count_nonzero(m==2)/tot,2)
    return dts,(round(W_,5),round(S_,5),round(E_,5),round(N_,5)),area_km2,cloud,shadow

# master country/region from master json; offseason explicit
mj=json.load(open(f"{EX}/master_results_both.json"))
CC={r["event"]:(r["country"],r["continent"]) for r in mj}
OFF=[(f"{TE}/crop_pipeline_output_kearney_Nebraska_6","kearney_Nebraska_6","United States","North America"),
     (f"{TE}/crop_pipeline_output_wichita_falls_6","wichita_falls_6","United States","North America"),
     (f"{MYT}/crop_pipeline_output_rio_grande_brazil_same_year","rio_grande_brazil_same_year","Brazil","South America"),
     (f"{MYT}/crop_pipeline_output_porto_dimmitt_texas_multi_year_input","porto_dimmitt_texas_multi_year_input","United States","North America"),
     (f"{MYT}/crop_pipeline_output_urbana_offseason","urbana_offseason","United States","North America"),
     (f"{MYT}/crop_pipeline_output_thizy_les_bourgs_offseason","thizy_les_bourgs_offseason","France","Europe"),
     (f"{MYT}/crop_pipeline_output_comana_giurgiu_ro_offseason","comana_giurgiu_ro_offseason","Romania","Europe"),
     (f"{MYT}/crop_pipeline_output_international_falls_offseason_0223","international_falls_offseason_0223","Canada","North America")]

def build(events):  # events: list of (folder, event, country, region)
    md=[]; acc=[]
    for folder,ev,country,region in events:
        if not os.path.exists(f"{folder}/grid_metadata_crop.json"): continue
        dts,bb,km2,cloud,shadow=meta(folder)
        md.append(dict(event=ev,area=ev,country=country,region=region,t1=dts[0],t2=dts[1] if len(dts)>1 else "",t3=dts[2] if len(dts)>2 else "",
                       bbox=" ".join(str(x) for x in bb),total_area_km2=km2,cloud_pct=cloud,shadow_pct=shadow))
        for ref in refs_present(folder):
            for model in ("v2","v1"):
                root=folder if model=="v2" else f"{folder}/v1"
                cf=cm_file(root,ref,PRIM[ref])
                if not cf: continue
                C=parse_cm(cf)
                if C.sum()==0: continue
                lc_only = (ref=="MapBiomas" and country in ("Argentina","Peru"))
                abc = "" if lc_only else crop_area_bias(C)   # Variant B from 13-class CM (scheme-independent)
                for scheme,CC_ in (("13class",C),("10class",collapse(C))):
                    m=metrics(CC_)
                    if not m: continue
                    acc.append(dict(event=ev,area=ev,country=country,region=region,ref_source=ref,model=model,class_scheme=scheme,
                                    oa=m["oa"],precision_macro=m["precision"],recall_macro=m["recall"],f1_macro=m["f1"],
                                    mean_iou=m["mean_iou"],area_bias_crop=abc,quantity_disagreement=m["quantity_disagreement"],kappa=m["kappa"]))
    return md,acc

master_events=[(f"{EX}/crop_pipeline_output_{e}",e,CC[e][0],CC[e][1]) for e in sorted(set(r["event"] for r in mj))]
m_md,m_acc=build(master_events)
o_md,o_acc=build([(f,e,c,r) for f,e,c,r in OFF])

def wcsv(path,rows,cols):
    with open(path,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=cols); w.writeheader()
        for r in rows: w.writerow(r)
MDC=["event","area","country","region","t1","t2","t3","bbox","total_area_km2","cloud_pct","shadow_pct"]
ACC=["event","area","country","region","ref_source","model","class_scheme","oa","precision_macro","recall_macro","f1_macro","mean_iou","area_bias_crop","quantity_disagreement","kappa"]
if WITH_MASTER:
    wcsv(f"{EX}/table_master_metadata.csv",m_md,MDC)
    wcsv(f"{EX}/table_master_accuracy.csv",m_acc,ACC)
wcsv(f"{EX}/table_offseason_metadata.csv",o_md,MDC)
wcsv(f"{EX}/table_offseason_accuracy.csv",o_acc,ACC)
print("master: %d events meta, %d accuracy rows | offseason: %d meta, %d accuracy rows"%(len(m_md),len(m_acc),len(o_md),len(o_acc)))
# xlsx workbook (legacy 4-sheet writer; DROPS the manually-maintained offseason_pairs/perclass/
# calibration sheets) -- only with --with-master
if WITH_MASTER:
    try:
        import pandas as pd
        with pd.ExcelWriter(f"{EX}/crop_tables.xlsx") as xl:
            pd.DataFrame(m_md)[MDC].to_excel(xl,sheet_name="master_metadata",index=False)
            pd.DataFrame(m_acc)[ACC].to_excel(xl,sheet_name="master_accuracy",index=False)
            pd.DataFrame(o_md)[MDC].to_excel(xl,sheet_name="offseason_metadata",index=False)
            pd.DataFrame(o_acc)[ACC].to_excel(xl,sheet_name="offseason_accuracy",index=False)
        print("wrote crop_tables.xlsx (4 sheets)")
    except Exception as e:
        print("xlsx skipped:",e)
else:
    print("[default] wrote ONLY derived off-season CSVs; master + xlsx untouched (pass --with-master to write them)")
