#!/usr/bin/env python3
"""INPUT-ROBUSTNESS EXPERIMENT (band corruption + cloud/shadow injection).
SAFETY: individual_bands/ are opened READ-ONLY; all perturbation happens on in-memory copies.
Source files are never written -> cannot be corrupted. md5 manifest verifies this at the end.
Faithful replication of production chunk4 normalization (verbatim nm/ns + reshape(6,3)).
Run in env r2o_crop, CUDA_VISIBLE_DEVICES=0. Writes incrementally (resumable)."""
import os, sys, json, glob, csv, hashlib, time, gc
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
import torch
sys.path.insert(0,"/path/to/r2o/r2o_crop/prithvi_v1")
from chip_utils import get_band_mapping
import terratorch
from terratorch.tasks import SemanticSegmentationTask

EX="/path/to/r2o/crop_paper/examples"
OUT="/path/to/r2o/crop_paper/input_robustness"
os.makedirs(OUT,exist_ok=True); os.makedirs(f"{OUT}/masks",exist_ok=True)
CKPT="/path/to/r2o/r2o_crop/scripts/best-epoch=117_ep120.ckpt"
data_mean=[494.905781,815.239594,924.335066,2968.881459,2634.621962,1739.579917]
data_std =[284.925432,357.84876,575.566823,896.601013,951.900334,921.407808]
BANDS=["BLUE","GREEN","RED","NIR_NARROW","SWIR_1","SWIR_2"]; NB=6; NF=3; CS=224; BATCH=8
NAMES13={0:"Natural Vegetation",1:"Forest",2:"Corn",3:"Soybeans",4:"Wetlands",5:"Developed/Barren",
6:"Open Water",7:"Winter Wheat",8:"Alfalfa",9:"Fallow/Idle",10:"Cotton",11:"Sorghum",12:"Other"}
CLOUD=[4000.,4200.,4400.,4600.,3800.,3400.]      # per band Blue..SWIR2
SHADOW=[120.,140.,130.,200.,150.,110.]
LEVELS=[5,10,15,25,50,75]; TEMPORAL=["T1","T2","T3","ALL"]; TYPES=["cloud","shadow"]
CROP_IDS=(2,3,7,8,10,11)
EVENTS=["kearney_Nebraska_2","urbana_new","SD_new","Alabama_1","appleton_wisconsin_1",
"prineville_oregon","porto_lafayette_new_orleans","ayton_ontario_ca_1","embrun_ottawa_ca_1",
"rio_grande_brazil_multi_year","nova_crixas_brazil_2","thizy_les_bourgs_fr",
"monteneuf_morbihan_fr","comana_giurgiu_ro"]
def reclass_of(folder):
    b=f"{folder}/validation"
    for pat,ref in [("CDL_*_reclassified_13class.tif","CDL"),("AAFC_*_reclassified_exclude.tif","AAFC"),
                    ("EUCROPMAP_*_reclassified_exclude.tif","EUCROPMAP"),("MAPBIOMAS_*_reclassified_canonical.tif","MapBiomas")]:
        g=glob.glob(f"{b}/{pat}")
        if g: return ref,g[0]
    return None,None
PRIM={"CDL":"single","AAFC":"exclude","EUCROPMAP":"exclude","MapBiomas":"canonical"}
# optional env overrides for smoke-testing a subset (full run sets none)
if os.environ.get("ROBUST_EVENTS"): EVENTS=os.environ["ROBUST_EVENTS"].split(",")
if os.environ.get("ROBUST_LEVELS"): LEVELS=[int(x) for x in os.environ["ROBUST_LEVELS"].split(",")]
if os.environ.get("ROBUST_TEMPORAL"): TEMPORAL=os.environ["ROBUST_TEMPORAL"].split(",")
if os.environ.get("ROBUST_TYPES"): TYPES=os.environ["ROBUST_TYPES"].split(",")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}",flush=True)

# ---------- device/model ----------
torch.manual_seed(0)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_args={"backbone":'prithvi_eo_v2_600_tl',"backbone_pretrained":False,"backbone_num_frames":3,
 "backbone_bands":BANDS,"backbone_coords_encoding":[],
 "necks":[{"name":"SelectIndices","indices":[7,15,23,31]},{"name":"ReshapeTokensToImage","effective_time_dim":3},
 {"name":"LearnedInterpolateToPyramidal"}],"decoder":"UNetDecoder","decoder_channels":[512,256,128,64],
 "head_dropout":0.1,"num_classes":13}
log("loading model...")
model=SemanticSegmentationTask.load_from_checkpoint(CKPT,model_factory="EncoderDecoderFactory",model_args=model_args)
model.eval(); model=model.to(dev)   # eval -> head dropout OFF (deterministic), matches production
nm=np.array([m for m in data_mean for _ in range(NF)],dtype=np.float32)   # VERBATIM production
ns=np.array([s for s in data_std  for _ in range(NF)],dtype=np.float32)
log("model ready")

# ---------- helpers ----------
def read_aligned(fp,H,W,tr,crs):
    with rasterio.open(fp) as s:
        if s.height==H and s.width==W: return s.read(1)
        out=np.zeros((H,W),dtype=s.dtypes[0])
        reproject(rasterio.band(s,1),out,src_transform=s.transform,src_crs=s.crs,
                  dst_transform=tr,dst_crs=crs,resampling=Resampling.nearest)
        return out

def build_clean_stack(folder):
    gm=json.load(open(f"{folder}/grid_metadata_crop.json"))
    W,H=gm["original_width"],gm["original_height"]; tr=rasterio.Affine(*gm["transform"][:6]); crs=gm["crs"]
    dates=gm["selected_dates"]; cbd=gm.get("collection_by_date") or {d:"HLSS30" for d in dates}
    bdir=f"{folder}/individual_bands"
    stack=np.full((18,H,W),0.0001,dtype=np.float32)
    for ti,ds in enumerate(dates):
        coll=cbd.get(ds,"HLSS30"); bm=get_band_mapping(coll)
        qcode=bm["QA"]; qf=f"{bdir}/HLS_merged_{ds}_{qcode}.tif"
        qa=read_aligned(qf,H,W,tr,crs) if os.path.exists(qf) else np.zeros((H,W),np.uint8)
        nd=qa==255; vq=qa!=255
        cl=np.zeros((H,W),bool); sh=np.zeros((H,W),bool)
        cl[vq]=(qa[vq]&2)!=0; sh[vq]=(qa[vq]&8)!=0
        for bi,bn in enumerate(BANDS):
            code=bm["NIR_BROAD"] if (bn=="NIR_NARROW" and coll=="HLSL30") else bm[bn]
            bf=f"{bdir}/HLS_merged_{ds}_{code}.tif"
            if os.path.exists(bf):
                bd=np.clip(read_aligned(bf,H,W,tr,crs).astype(np.float32),0,None)
            else:
                bd=np.full((H,W),0.0001,np.float32)
            prob=cl|sh|nd|(bd==0)|np.isnan(bd)
            bd=bd.copy(); bd[prob]=0.0001
            stack[ti*NB+bi]=bd
    return stack,H,W,gm

def chunk_list(H,W):
    nc=(W+CS-1)//CS; nr=(H+CS-1)//CS
    out=[]
    for r in range(nr):
        for c in range(nc):
            xs,ys=c*CS,r*CS; xe,ye=min(xs+CS,W),min(ys+CS,H)
            out.append((xs,ys,xe,ye))
    return out

def infer_stack(stack,H,W,chunks):
    pred=np.full((H,W),255,np.uint8); conf=np.full((H,W),np.nan,np.float32)
    for i in range(0,len(chunks),BATCH):
        bc=chunks[i:i+BATCH]; arrs=[]; shp=[]
        for (xs,ys,xe,ye) in bc:
            sub=stack[:,ys:ye,xs:xe]; ch,cw=ye-ys,xe-xs
            pad=np.full((18,CS,CS),0.0001,np.float32); pad[:,:ch,:cw]=sub
            arrs.append(pad); shp.append((ch,cw))
        a=np.stack(arrs)  # (B,18,224,224)
        a=(a-nm[None,:,None,None])/ns[None,:,None,None]
        t=torch.from_numpy(a.reshape(len(bc),NB,NF,CS,CS)).float().to(dev)
        with torch.no_grad():
            p=torch.softmax(model(t).output,dim=1)
            arg=p.argmax(1).to(torch.uint8).cpu().numpy(); mx=p.max(1)[0].cpu().numpy()
        for b,(xs,ys,xe,ye) in enumerate(bc):
            ch,cw=shp[b]; pred[ys:ye,xs:xe]=arg[b,:ch,:cw]; conf[ys:ye,xs:xe]=mx[b,:ch,:cw]
    return pred,conf

def metrics(pred,ref,conf,sel):
    valid=sel&(pred!=255)&(ref!=255)
    n=int(valid.sum())
    if n==0: return dict(oa=None,f1={},mconf=None,nvalid=0,supp={})
    yt=ref[valid].astype(int); yp=pred[valid].astype(int)
    C=np.zeros((13,13),float)
    np.add.at(C,(yt,yp),1)
    diag=np.diag(C); rows=C.sum(1); cols=C.sum(0)
    oa=float(diag.sum()/n)
    f1={}
    for k in range(13):
        p=diag[k]/cols[k] if cols[k]>0 else 0.0; r=diag[k]/rows[k] if rows[k]>0 else 0.0
        f1[k]=round(2*p*r/(p+r),4) if (p+r)>0 else 0.0
    mconf=float(np.nanmean(conf[valid])) if n>0 else None
    supp={k:int(rows[k]) for k in range(13)}
    return dict(oa=round(oa,4),f1=f1,mconf=round(mconf,4) if mconf is not None else None,nvalid=n,supp=supp)

def ellipse_mask(H,W,target,seed):
    rng=np.random.RandomState(seed); m=np.zeros((H,W),bool)
    ay=np.arange(H); ax=np.arange(W); it=0
    while m.mean()<target and it<200000:
        it+=1
        cy=rng.randint(0,H); cx=rng.randint(0,W)
        ry=rng.randint(max(2,int(H*0.02)),max(3,int(H*0.12))); rx=rng.randint(max(2,int(W*0.02)),max(3,int(W*0.12)))
        th=rng.uniform(0,np.pi); ct,st=np.cos(th),np.sin(th)
        y0,y1=max(0,cy-ry-rx),min(H,cy+ry+rx); x0,x1=max(0,cx-ry-rx),min(W,cx+ry+rx)
        yy,xx=np.meshgrid(ay[y0:y1]-cy,ax[x0:x1]-cx,indexing='ij')
        xr=xx*ct+yy*st; yr=-xx*st+yy*ct
        e=(xr/rx)**2+(yr/ry)**2<=1.0
        m[y0:y1,x0:x1]|=e
    return m,float(m.mean())

# ---------- resume state ----------
def load_done(path,keycols):
    done=set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.add("|".join(r[c] for c in keycols))
    return done
BASE_CSV=f"{OUT}/baseline_results.csv"; P1=f"{OUT}/band_corruption_results.csv"; P2=f"{OUT}/cloud_injection_results.csv"
BCOLS=["event","ref_source","key_crop","oa_baseline","corn_f1","soy_f1","wwheat_f1","cotton_f1","key_crop_f1","mean_conf","master_oa","clean_agreement","nvalid"]
P1COLS=["event","band","fill_method","oa","doa","corn_f1","soy_f1","wwheat_f1","cotton_f1","key_crop_f1","mean_conf"]
P2COLS=["event","type","coverage_pct","temporal_variant","mask_frac_actual","seed","oa_wholescene","doa_wholescene","oa_injectedpx","key_crop_f1_wholescene","key_crop_f1_injectedpx","mean_conf","n_injectedpx"]
def appender(path,cols):
    new=not os.path.exists(path)
    fh=open(path,"a",newline=""); w=csv.DictWriter(fh,fieldnames=cols)
    if new: w.writeheader(); fh.flush()
    return fh,w
done_base=load_done(BASE_CSV,["event"]); done_p1=load_done(P1,["event","band","fill_method"]); done_p2=load_done(P2,["event","type","coverage_pct","temporal_variant"])
fb,wb=appender(BASE_CSV,BCOLS); f1a,w1=appender(P1,P1COLS); f2a,w2=appender(P2,P2COLS)

# master OA lookup
mOA={}
for r in csv.DictReader(open(f"{EX}/master_results_both.csv")):
    if r["model"]=="v2": mOA[(r["event"],r["ref_source"],r["approach"])]=r["oa"]

# md5 manifest (source integrity) - compute at start
def md5(fp):
    h=hashlib.md5()
    with open(fp,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
MANIFEST=f"{OUT}/ib_md5_manifest.json"
manifest={}
for e in EVENTS:
    ib=f"{EX}/crop_pipeline_output_{e}/individual_bands"
    if os.path.isdir(ib):
        manifest[e]={os.path.basename(x):md5(x) for x in sorted(glob.glob(f"{ib}/HLS_merged_*.tif"))}
json.dump(manifest,open(MANIFEST,"w"))
log(f"md5 manifest written for {len(manifest)} events (source integrity baseline)")

# ---------- main loop ----------
for ei,e in enumerate(EVENTS):
    folder=f"{EX}/crop_pipeline_output_{e}"
    ref,rcp=reclass_of(folder)
    if not ref: log(f"SKIP {e}: no reclassified reference"); continue
    log(f"=== EVENT {ei+1}/{len(EVENTS)}: {e} ({ref}) ===")
    stack,H,W,gm=build_clean_stack(folder); chunks=chunk_list(H,W)
    refimg=read_aligned(rcp,H,W,rasterio.Affine(*gm["transform"][:6]),gm["crs"])
    if refimg.shape!=(H,W):
        n=min(refimg.shape[0],H); m=min(refimg.shape[1],W); refimg=refimg[:n,:m]
    full=np.ones((H,W),bool)
    # baseline (clean pass)
    pred0,conf0=infer_stack(stack,H,W,chunks)
    b0=metrics(pred0,refimg,conf0,full)
    # key crop = max ref support among crop classes
    supp=b0["supp"]; crop_supp={k:supp.get(k,0) for k in CROP_IDS}
    key=max(crop_supp,key=crop_supp.get) if any(crop_supp.values()) else -1
    kf1=lambda mm: (mm["f1"].get(key,0.0) if key>=0 else "")
    # clean agreement vs existing stitched
    agree=""
    sc=f"{folder}/stitched_predictions/crop_prediction_stitched.tif"
    if os.path.exists(sc):
        with rasterio.open(sc) as s: sv=s.read(1)
        nn=min(sv.shape[0],H); mm=min(sv.shape[1],W)
        vv=(sv[:nn,:mm]!=255)&(pred0[:nn,:mm]!=255)
        agree=round(float((sv[:nn,:mm][vv]==pred0[:nn,:mm][vv]).mean()),4) if vv.any() else ""
    if e not in done_base:
        wb.writerow(dict(event=e,ref_source=ref,key_crop=NAMES13.get(key,"none"),oa_baseline=b0["oa"],
            corn_f1=b0["f1"][2],soy_f1=b0["f1"][3],wwheat_f1=b0["f1"][7],cotton_f1=b0["f1"][10],
            key_crop_f1=kf1(b0),mean_conf=b0["mconf"],
            master_oa=mOA.get((e,ref,PRIM[ref]),"?"),clean_agreement=agree,nvalid=b0["nvalid"])); fb.flush()
    log(f"  baseline OA={b0['oa']} key={NAMES13.get(key,'-')} agree={agree} master={mOA.get((e,ref,PRIM[ref]),'?')}")
    oa_base=b0["oa"] if b0["oa"] is not None else 0.0

    # PART 1 band corruption
    for bi,bn in enumerate(BANDS):
        for method in ("mean","zero"):
            k=f"{e}|{bn}|{method}"
            if k in done_p1: continue
            s=stack.copy()
            val=data_mean[bi] if method=="mean" else 0.0
            for f in range(NF): s[f*NB+bi]=val
            pr,cf=infer_stack(s,H,W,chunks); mm=metrics(pr,refimg,cf,full)
            w1.writerow(dict(event=e,band=bn,fill_method=method,oa=mm["oa"],
                doa=round(mm["oa"]-oa_base,4) if mm["oa"] is not None else "",
                corn_f1=mm["f1"][2],soy_f1=mm["f1"][3],wwheat_f1=mm["f1"][7],cotton_f1=mm["f1"][10],
                key_crop_f1=kf1(mm),mean_conf=mm["mconf"])); f1a.flush()
            del s
        log(f"  part1 band {bn} done")

    # PART 2 cloud/shadow
    base_seed=1000+ei*100
    for li,lvl in enumerate(LEVELS):
        seed=base_seed+li
        mpath=f"{OUT}/masks/{e}_lvl{lvl}_seed{seed}.npy"
        if os.path.exists(mpath): mask=np.load(mpath); frac=float(mask.mean())
        else:
            mask,frac=ellipse_mask(H,W,lvl/100.0,seed); np.save(mpath,mask)
        for tv in TEMPORAL:
            frames=[0,1,2] if tv=="ALL" else [int(tv[1])-1]
            for typ in TYPES:
                k=f"{e}|{typ}|{lvl}|{tv}"
                if k in done_p2: continue
                vals=CLOUD if typ=="cloud" else SHADOW
                s=stack.copy()
                for f in frames:
                    for bi in range(NB): s[f*NB+bi][mask]=vals[bi]
                pr,cf=infer_stack(s,H,W,chunks)
                mw=metrics(pr,refimg,cf,full)      # whole-scene
                mi=metrics(pr,refimg,cf,mask)       # injected-pixels only
                w2.writerow(dict(event=e,type=typ,coverage_pct=lvl,temporal_variant=tv,
                    mask_frac_actual=round(frac,4),seed=seed,
                    oa_wholescene=mw["oa"],doa_wholescene=round(mw["oa"]-oa_base,4) if mw["oa"] is not None else "",
                    oa_injectedpx=mi["oa"],key_crop_f1_wholescene=kf1(mw),key_crop_f1_injectedpx=kf1(mi),
                    mean_conf=mw["mconf"],n_injectedpx=mi["nvalid"])); f2a.flush()
                del s
        log(f"  part2 level {lvl}% (frac={frac:.3f}) done")
    del stack,refimg; gc.collect()
    log(f"=== {e} COMPLETE ===")

fb.close(); f1a.close(); f2a.close()

# ---------- integrity verify ----------
log("verifying source individual_bands integrity (md5)...")
bad=[]
for e in EVENTS:
    ib=f"{EX}/crop_pipeline_output_{e}/individual_bands"
    if not os.path.isdir(ib) or e not in manifest: continue
    for bn,h in manifest[e].items():
        fp=f"{ib}/{bn}"
        if not os.path.exists(fp) or md5(fp)!=h: bad.append(f"{e}/{bn}")
if bad: log(f"!!! INTEGRITY FAIL ({len(bad)}): "+", ".join(bad[:10]))
else:   log(f"INTEGRITY OK: all individual_bands unchanged (md5 match) across {len(manifest)} events")
log("ROBUSTNESS EXPERIMENT DONE")
