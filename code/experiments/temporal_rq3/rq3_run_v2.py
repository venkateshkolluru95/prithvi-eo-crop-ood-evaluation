#!/usr/bin/env python3
"""RQ3 Script A (env r2o_crop, CUDA0): download window dates -> cache (on each event's existing
grid) -> V2 infer per window -> score vs cached reclassified ref. Writes rq3_gapsweep.csv (V2 rows)
+ rq3_slide.csv (+ per-class predicted-area fracs), saves slide pred/conf rasters, and builds
gap-sweep window folders (individual_bands symlinks + 3-date grid_metadata, NO mask) for V1."""
import os,sys,json,glob,csv,time,datetime as dt
import numpy as np, rasterio, torch
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0,"/path/to/r2o/crop_paper/temporal_slide")
sys.path.insert(0,"/path/to/r2o/r2o_crop/prithvi_v1")
from rq3_download import download_date
from chip_utils import get_band_mapping
import terratorch
from terratorch.tasks import SemanticSegmentationTask

EX="/path/to/r2o/crop_paper/examples"
TS="/path/to/r2o/crop_paper/temporal_slide"
CACHE=f"{TS}/cache"; os.makedirs(CACHE,exist_ok=True)
WIN=json.load(open(f"{TS}/rq3_windows.json"))
# drop 2 duplicate TIGHTs (collapse onto NARROW)
WIN["gapsweep"]=[w for w in WIN["gapsweep"] if not (w["event"] in ("Alabama_1","nova_crixas_brazil_2") and w["label"]=="TIGHT")]

CKPT="/path/to/r2o/r2o_crop/scripts/best-epoch=117_ep120.ckpt"
data_mean=[494.905781,815.239594,924.335066,2968.881459,2634.621962,1739.579917]
data_std =[284.925432,357.84876,575.566823,896.601013,951.900334,921.407808]
BANDS=["BLUE","GREEN","RED","NIR_NARROW","SWIR_1","SWIR_2"]; NB=6; NF=3; CS=224; BATCH=6
CROP_IDS=(2,3,7,8,10,11)
NAMES13={0:"NatVeg",1:"Forest",2:"Corn",3:"Soybeans",4:"Wetlands",5:"Developed",6:"Water",7:"WinterWheat",8:"Alfalfa",9:"Fallow",10:"Cotton",11:"Sorghum",12:"Other"}
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}",flush=True)

def reclass_of(folder):
    b=f"{folder}/validation"
    for pat,ref in [("CDL_*_reclassified_13class.tif","CDL"),("AAFC_*_reclassified_exclude.tif","AAFC"),
                    ("EUCROPMAP_*_reclassified_exclude.tif","EUCROPMAP"),("MAPBIOMAS_*_reclassified_canonical.tif","MapBiomas")]:
        g=glob.glob(f"{b}/{pat}")
        if g: return ref,g[0]
    return None,None

torch.manual_seed(0); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
margs={"backbone":'prithvi_eo_v2_600_tl',"backbone_pretrained":False,"backbone_num_frames":3,
 "backbone_bands":BANDS,"backbone_coords_encoding":[],
 "necks":[{"name":"SelectIndices","indices":[7,15,23,31]},{"name":"ReshapeTokensToImage","effective_time_dim":3},
 {"name":"LearnedInterpolateToPyramidal"}],"decoder":"UNetDecoder","decoder_channels":[512,256,128,64],
 "head_dropout":0.1,"num_classes":13}
log("loading V2 model...")
model=SemanticSegmentationTask.load_from_checkpoint(CKPT,model_factory="EncoderDecoderFactory",model_args=margs)
model.eval(); model=model.to(dev)
nm=np.array([m for m in data_mean for _ in range(NF)],np.float32); ns=np.array([s for s in data_std for _ in range(NF)],np.float32)
log("V2 ready")

def doy(dts): return dt.datetime.strptime(dts,"%Y-%m-%d").strftime("%Y%j")
def read_aligned(fp,H,W):
    with rasterio.open(fp) as s: return s.read(1)
def build_stack(ib, grid, dates, cbd):
    tr,W,H,crs=grid; stack=np.full((18,H,W),0.0001,np.float32)
    for ti,dtc in enumerate(dates):
        dy=doy(dtc); coll=cbd[dy]; bm=get_band_mapping(coll); qf=f"{ib}/HLS_merged_{dy}_{bm['QA']}.tif"
        qa=read_aligned(qf,H,W) if os.path.exists(qf) else np.zeros((H,W),np.uint8)
        nd=qa==255; vq=qa!=255; cl=np.zeros((H,W),bool); sh=np.zeros((H,W),bool)
        cl[vq]=(qa[vq]&2)!=0; sh[vq]=(qa[vq]&8)!=0
        for bi,bn in enumerate(BANDS):
            code=bm["NIR_BROAD"] if (bn=="NIR_NARROW" and coll=="HLSL30") else bm[bn]
            bf=f"{ib}/HLS_merged_{dy}_{code}.tif"
            bd=np.clip(read_aligned(bf,H,W).astype(np.float32),0,None) if os.path.exists(bf) else np.full((H,W),0.0001,np.float32)
            prob=cl|sh|nd|(bd==0)|np.isnan(bd); bd=bd.copy(); bd[prob]=0.0001
            stack[ti*NB+bi]=bd
    return stack
def chunks_of(H,W):
    nc=(W+CS-1)//CS; nr=(H+CS-1)//CS; o=[]
    for r in range(nr):
        for c in range(nc):
            o.append((c*CS,r*CS,min(c*CS+CS,W),min(r*CS+CS,H)))
    return o
def infer(stack,H,W,ch):
    pred=np.full((H,W),255,np.uint8); conf=np.full((H,W),np.nan,np.float32)
    for i in range(0,len(ch),BATCH):
        bc=ch[i:i+BATCH]; arrs=[]; shp=[]
        for (xs,ys,xe,ye) in bc:
            sub=stack[:,ys:ye,xs:xe]; hh,ww=ye-ys,xe-xs
            pad=np.full((18,CS,CS),0.0001,np.float32); pad[:,:hh,:ww]=sub; arrs.append(pad); shp.append((hh,ww))
        a=(np.stack(arrs)-nm[None,:,None,None])/ns[None,:,None,None]
        t=torch.from_numpy(a.reshape(len(bc),NB,NF,CS,CS)).float().to(dev)
        with torch.no_grad():
            p=torch.softmax(model(t).output,dim=1); arg=p.argmax(1).to(torch.uint8).cpu().numpy(); mx=p.max(1)[0].cpu().numpy()
        for b,(xs,ys,xe,ye) in enumerate(bc):
            hh,ww=shp[b]; pred[ys:ye,xs:xe]=arg[b,:hh,:ww]; conf[ys:ye,xs:xe]=mx[b,:hh,:ww]
    return pred,conf
def metrics(pred,ref,conf):
    valid=(pred!=255)&(ref!=255); n=int(valid.sum())
    if n==0: return None
    yt=ref[valid].astype(int); yp=pred[valid].astype(int); C=np.zeros((13,13)); np.add.at(C,(yt,yp),1)
    diag=np.diag(C); rows=C.sum(1); cols=C.sum(0); oa=diag.sum()/n
    pe=(rows*cols).sum()/(n*n); kap=(oa-pe)/(1-pe) if (1-pe)!=0 else 0.0
    f1={}
    for k in range(13):
        p=diag[k]/cols[k] if cols[k]>0 else 0; r=diag[k]/rows[k] if rows[k]>0 else 0
        f1[k]=round(2*p*r/(p+r),4) if (p+r)>0 else 0.0
    fp={k:round(int((yp==k).sum())/n,5) for k in range(13)}
    return dict(oa=round(oa,4),kappa=round(kap,4),f1=f1,mconf=round(float(np.nanmean(conf[valid])),4),nvalid=n,frac=fp,
                supp={k:int(rows[k]) for k in range(13)})

# resume
def done_keys(path,kc):
    s=set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path)): s.add("|".join(r[c] for c in kc))
    return s
GS=f"{TS}/rq3_gapsweep.csv"; SL=f"{TS}/rq3_slide.csv"
GSCOLS=["event","spacing_label","t1","t2","t3","arm_days","model","oa","kappa","key_crop_f1","corn_f1","soy_f1","wwheat_f1","cotton_f1","mean_conf","nvalid"]
SLCOLS=["event","window_idx","t1","t2","t3","oa","kappa","key_crop_f1","mean_conf","nvalid"]+[f"fp{k}" for k in range(13)]
dg=done_keys(GS,["event","spacing_label","model"]); dsl=done_keys(SL,["event","window_idx"])
def app(path,cols):
    new=not os.path.exists(path); fh=open(path,"a",newline=""); w=csv.DictWriter(fh,fieldnames=cols)
    if new: w.writeheader(); fh.flush()
    return fh,w
fg,wg=app(GS,GSCOLS); fs,ws=app(SL,SLCOLS)

events=sorted(set([w["event"] for w in WIN["gapsweep"]]+[w["event"] for w in WIN["slide"]]))
if os.environ.get("RQ3_ONLY"): events=[e for e in events if e in os.environ["RQ3_ONLY"].split(",")]
KEYCROP={}
for e in events:
    folder=f"{EX}/crop_pipeline_output_{e}"; ref,rcp=reclass_of(folder)
    if not ref: log(f"SKIP {e}: no ref"); continue
    g=json.load(open(f"{folder}/grid_metadata_crop.json")); tr=rasterio.Affine(*g["transform"][:6])
    W=g["original_width"]; H=g["original_height"]; crs=g["crs"]; grid=(tr,W,H,crs)
    bbox=[tr[2],tr[5]+H*tr[4],tr[2]+W*tr[0],tr[5]]
    with rasterio.open(rcp) as s: refimg=s.read(1)
    if refimg.shape!=(H,W):
        nn=min(refimg.shape[0],H); mm=min(refimg.shape[1],W); tmp=np.full((H,W),255,refimg.dtype); tmp[:nn,:mm]=refimg[:nn,:mm]; refimg=tmp
    cs={k:int((refimg==k).sum()) for k in CROP_IDS}; key=max(cs,key=cs.get) if any(cs.values()) else -1; KEYCROP[e]=key
    ib=f"{CACHE}/{e}/individual_bands"; os.makedirs(ib,exist_ok=True)
    gw=[w for w in WIN["gapsweep"] if w["event"]==e]; sw=[w for w in WIN["slide"] if w["event"]==e]
    # unique dates+coll
    need={}
    for w in gw+sw:
        for tt,cc in [(w["t1"],w["col1"]),(w["t2"],w["col2"]),(w["t3"],w["col3"])]: need[tt]=cc
    log(f"=== {e} ({ref}) key={NAMES13.get(key)} grid {W}x{H} | {len(need)} dates, gap={len(gw)} slide={len(sw)} ===")
    # download (parallel)
    def dl(item):
        d_,c_=item; return download_date(bbox,grid,d_,c_,ib)
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fu in as_completed([ex.submit(dl,it) for it in need.items()]):
            try: fu.result()
            except Exception as ex2: log(f"  dl err {ex2}")
    cbd={doy(d_):c_ for d_,c_ in need.items()}
    log(f"  downloaded {len(need)} dates")
    # grid_metadata for cache (all dates) - for v1 folders we write per-window
    # GAP SWEEP (V2)
    for w in gw:
        k=f"{e}|{w['label']}|v2"
        if k in dg: continue
        st=build_stack(ib,grid,[w["t1"],w["t2"],w["t3"]],cbd); pr,cf=infer(st,H,W,chunks_of(H,W)); m=metrics(pr,refimg,cf)
        if m:
            kf=m["f1"].get(key,"") if key>=0 else ""
            wg.writerow(dict(event=e,spacing_label=w["label"],t1=w["t1"],t2=w["t2"],t3=w["t3"],arm_days=w["arm_actual"],
                model="v2",oa=m["oa"],kappa=m["kappa"],key_crop_f1=kf,corn_f1=m["f1"][2],soy_f1=m["f1"][3],
                wwheat_f1=m["f1"][7],cotton_f1=m["f1"][10],mean_conf=m["mconf"],nvalid=m["nvalid"])); fg.flush()
        # build V1 folder (symlink bands + 3-date grid_metadata, NO mask)
        wd=f"{CACHE}/{e}/gapwin/{w['label']}"; os.makedirs(f"{wd}/individual_bands",exist_ok=True)
        for dtc in [w["t1"],w["t2"],w["t3"]]:
            dy=doy(dtc)
            for f in glob.glob(f"{ib}/HLS_merged_{dy}_*.tif"):
                dstl=f"{wd}/individual_bands/{os.path.basename(f)}"
                if not os.path.exists(dstl):
                    try: os.symlink(f,dstl)
                    except Exception: pass
        gm=dict(g); gm["selected_dates"]=[int(doy(w["t1"])),int(doy(w["t2"])),int(doy(w["t3"]))]
        gm["collection_by_date"]={doy(dtc):cbd[doy(dtc)] for dtc in [w["t1"],w["t2"],w["t3"]]}
        json.dump(gm,open(f"{wd}/grid_metadata_crop.json","w"))
        log(f"  gap {w['label']} v2 oa={m['oa'] if m else None}")
    # SLIDE (V2) + save preds
    sp=f"{CACHE}/{e}/slide_preds"; os.makedirs(sp,exist_ok=True)
    for w in sw:
        k=f"{e}|{w['window_idx']}"
        if k in dsl: continue
        st=build_stack(ib,grid,[w["t1"],w["t2"],w["t3"]],cbd); pr,cf=infer(st,H,W,chunks_of(H,W)); m=metrics(pr,refimg,cf)
        if m:
            kf=m["f1"].get(key,"") if key>=0 else ""
            row=dict(event=e,window_idx=w["window_idx"],t1=w["t1"],t2=w["t2"],t3=w["t3"],oa=m["oa"],kappa=m["kappa"],
                key_crop_f1=kf,mean_conf=m["mconf"],nvalid=m["nvalid"])
            for kk in range(13): row[f"fp{kk}"]=m["frac"][kk]
            ws.writerow(row); fs.flush()
            prof={'driver':'GTiff','height':H,'width':W,'count':1,'transform':tr,'crs':crs,'dtype':'uint8','nodata':255,'compress':'deflate'}
            with rasterio.open(f"{sp}/W{w['window_idx']}_pred.tif","w",**prof) as d: d.write(pr,1)
            cprof=dict(prof); cprof.update(dtype='float32',nodata=np.nan)
            with rasterio.open(f"{sp}/W{w['window_idx']}_conf.tif","w",**cprof) as d: d.write(cf,1)
        log(f"  slide W{w['window_idx']} v2 oa={m['oa'] if m else None}")
fg.close(); fs.close()
json.dump(KEYCROP,open(f"{TS}/rq3_keycrop.json","w"))
log("SCRIPT A (download+V2) DONE")
