#!/usr/bin/env python3
"""RQ3 gap-GRID (T2 center × arm), V2-only. Reuse cached dates (download missing via rq3_download),
cached reclassified refs (year locked). One row per filled (T2,arm) cell. Env r2o_crop, CUDA0."""
import os,sys,json,glob,csv,time,datetime as dt
import numpy as np, rasterio, torch
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0,"/path/to/r2o/crop_paper/temporal_slide")
sys.path.insert(0,"/path/to/r2o/r2o_crop/prithvi_v1")
from rq3_download import download_date
from chip_utils import get_band_mapping
import terratorch
from terratorch.tasks import SemanticSegmentationTask

EX="/path/to/r2o/crop_paper/examples"; TS="/path/to/r2o/crop_paper/temporal_slide"; CACHE=f"{TS}/cache"
CKPT="/path/to/r2o/r2o_crop/scripts/best-epoch=117_ep120.ckpt"
data_mean=[494.905781,815.239594,924.335066,2968.881459,2634.621962,1739.579917]
data_std =[284.925432,357.84876,575.566823,896.601013,951.900334,921.407808]
BANDS=["BLUE","GREEN","RED","NIR_NARROW","SWIR_1","SWIR_2"]; NB=6; NF=3; CS=224; BATCH=6
ARMS=[15,30,45,60,75,90,120]; TOL=10
d=lambda s: dt.datetime.strptime(s,"%Y-%m-%d")
def doy(s): return dt.datetime.strptime(s,"%Y-%m-%d").strftime("%Y%j")
def addd(s,n): return (d(s)+dt.timedelta(days=n)).strftime("%Y-%m-%d")
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}",flush=True)
# peak windows (explicit, year-locked) + hemisphere
PEAK={"kearney_Nebraska_2":("2025-06-15","2025-08-15","NH"),"urbana_new":("2024-06-15","2024-08-15","NH"),
 "SD_new":("2025-06-15","2025-08-15","NH"),"appleton_wisconsin_1":("2024-06-15","2024-08-15","NH"),
 "Alabama_1":("2024-06-01","2024-08-05","NH"),"prineville_oregon":("2024-07-01","2024-08-31","NH"),
 "porto_lafayette_new_orleans":("2024-06-01","2024-08-15","NH"),"ayton_ontario_ca_1":("2023-07-01","2023-08-31","NH"),
 "embrun_ottawa_ca_1":("2023-07-01","2023-08-31","NH"),"rio_grande_brazil_multi_year":("2023-12-01","2024-02-28","AUS"),
 "nova_crixas_brazil_2":("2023-12-01","2024-01-31","AUS"),"thizy_les_bourgs_fr":("2022-06-25","2022-08-15","NH"),
 "monteneuf_morbihan_fr":("2022-06-25","2022-08-15","NH"),"comana_giurgiu_ro":("2022-06-25","2022-08-15","NH")}
def in_season(date,hemi):
    m=d(date).month
    return (4<=m<=10) if hemi=="NH" else (m>=10 or m<=5)
CROP_IDS=(2,3,7,8,10,11)
KEYCROP=json.load(open(f"{TS}/rq3_keycrop.json"))
def reclass_of(folder):
    for pat,ref in [("CDL_*_reclassified_13class.tif","CDL"),("AAFC_*_reclassified_exclude.tif","AAFC"),
                    ("EUCROPMAP_*_reclassified_exclude.tif","EUCROPMAP"),("MAPBIOMAS_*_reclassified_canonical.tif","MapBiomas")]:
        g=glob.glob(f"{folder}/validation/{pat}")
        if g: return ref,g[0]
    return None,None
# clean dates per event (best clear/collection per calendar date)
clean={}
for r in csv.DictReader(open(f"{TS}/rq3_clean_dates.csv")):
    e=r["event"]; clean.setdefault(e,{})
    cp=float(r["clear_pct"])
    if r["date"] not in clean[e] or cp>clean[e][r["date"]][0]: clean[e][r["date"]]=(cp,r["collection"])
def nearest_within(e,target,exclude):
    best=None
    for dtc,(cp,col) in clean[e].items():
        if dtc in exclude: continue
        off=abs((d(dtc)-d(target)).days)
        if off<=TOL and (best is None or (off,-cp)<best[0]): best=((off,-cp),dtc,cp,col)
    return best

# ---- model ----
torch.manual_seed(0); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
margs={"backbone":'prithvi_eo_v2_600_tl',"backbone_pretrained":False,"backbone_num_frames":3,"backbone_bands":BANDS,
 "backbone_coords_encoding":[],"necks":[{"name":"SelectIndices","indices":[7,15,23,31]},
 {"name":"ReshapeTokensToImage","effective_time_dim":3},{"name":"LearnedInterpolateToPyramidal"}],
 "decoder":"UNetDecoder","decoder_channels":[512,256,128,64],"head_dropout":0.1,"num_classes":13}
log("loading V2..."); model=SemanticSegmentationTask.load_from_checkpoint(CKPT,model_factory="EncoderDecoderFactory",model_args=margs)
model.eval(); model=model.to(dev)
nm=np.array([m for m in data_mean for _ in range(NF)],np.float32); ns=np.array([s for s in data_std for _ in range(NF)],np.float32)
log("V2 ready")
def read1(fp):
    with rasterio.open(fp) as s: return s.read(1)
def build_stack(ib,grid,dates,cbd):
    tr,W,H,crs=grid; stack=np.full((18,H,W),0.0001,np.float32)
    for ti,dtc in enumerate(dates):
        dy=doy(dtc); coll=cbd[dy]; bm=get_band_mapping(coll); qf=f"{ib}/HLS_merged_{dy}_{bm['QA']}.tif"
        qa=read1(qf) if os.path.exists(qf) else np.zeros((H,W),np.uint8)
        nd=qa==255; vq=qa!=255; cl=np.zeros((H,W),bool); sh=np.zeros((H,W),bool)
        cl[vq]=(qa[vq]&2)!=0; sh[vq]=(qa[vq]&8)!=0
        for bi,bn in enumerate(BANDS):
            code=bm["NIR_BROAD"] if (bn=="NIR_NARROW" and coll=="HLSL30") else bm[bn]
            bf=f"{ib}/HLS_merged_{dy}_{code}.tif"
            bd=np.clip(read1(bf).astype(np.float32),0,None) if os.path.exists(bf) else np.full((H,W),0.0001,np.float32)
            prob=cl|sh|nd|(bd==0)|np.isnan(bd); bd=bd.copy(); bd[prob]=0.0001; stack[ti*NB+bi]=bd
    return stack
def chunks_of(H,W):
    o=[]
    for r in range((H+CS-1)//CS):
        for c in range((W+CS-1)//CS): o.append((c*CS,r*CS,min(c*CS+CS,W),min(r*CS+CS,H)))
    return o
def infer(stack,H,W,ch):
    pred=np.full((H,W),255,np.uint8); conf=np.full((H,W),np.nan,np.float32)
    for i in range(0,len(ch),BATCH):
        bc=ch[i:i+BATCH]; arrs=[]; shp=[]
        for (xs,ys,xe,ye) in bc:
            hh,ww=ye-ys,xe-xs; pad=np.full((18,CS,CS),0.0001,np.float32); pad[:,:hh,:ww]=stack[:,ys:ye,xs:xe]; arrs.append(pad); shp.append((hh,ww))
        a=(np.stack(arrs)-nm[None,:,None,None])/ns[None,:,None,None]
        t=torch.from_numpy(a.reshape(len(bc),NB,NF,CS,CS)).float().to(dev)
        with torch.no_grad():
            p=torch.softmax(model(t).output,dim=1); arg=p.argmax(1).to(torch.uint8).cpu().numpy(); mx=p.max(1)[0].cpu().numpy()
        for b,(xs,ys,xe,ye) in enumerate(bc):
            hh,ww=shp[b]; pred[ys:ye,xs:xe]=arg[b,:hh,:ww]; conf[ys:ye,xs:xe]=mx[b,:hh,:ww]
    return pred,conf
def metrics(pred,ref,conf,key):
    valid=(pred!=255)&(ref!=255); n=int(valid.sum())
    if n==0: return None
    yt=ref[valid].astype(int); yp=pred[valid].astype(int); C=np.zeros((13,13)); np.add.at(C,(yt,yp),1)
    diag=np.diag(C); rows=C.sum(1); cols=C.sum(0); oa=diag.sum()/n; pe=(rows*cols).sum()/(n*n); kap=(oa-pe)/(1-pe) if (1-pe)!=0 else 0.0
    def f1(k):
        p=diag[k]/cols[k] if cols[k]>0 else 0; r=diag[k]/rows[k] if rows[k]>0 else 0
        return round(2*p*r/(p+r),4) if (p+r)>0 else 0.0
    return dict(oa=round(oa,4),kappa=round(kap,4),kf=(f1(key) if key>=0 else ""),corn=f1(2),soy=f1(3),ww=f1(7),cot=f1(10),
                mconf=round(float(np.nanmean(conf[valid])),4),n=n)

OUT=f"{TS}/rq3_gapgrid.csv"
COLS=["event","t2_date","requested_arm","actual_arm_t1","actual_arm_t3","t1","t2","t3","oa","kappa","key_crop_f1","corn_f1","soy_f1","wwheat_f1","cotton_f1","mean_conf","nvalid","out_of_season"]
done=set()
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)): done.add((r["event"],r["t2_date"],r["requested_arm"]))
new=not os.path.exists(OUT); fh=open(OUT,"a",newline=""); W_=csv.DictWriter(fh,fieldnames=COLS)
if new: W_.writeheader(); fh.flush()

events=list(PEAK)
if os.environ.get("GRID_ONLY"): events=[e for e in events if e in os.environ["GRID_ONLY"].split(",")]
filled_counts={}
for e in events:
    folder=f"{EX}/crop_pipeline_output_{e}"; ref,rcp=reclass_of(folder)
    if not ref: log(f"SKIP {e}"); continue
    g=json.load(open(f"{folder}/grid_metadata_crop.json")); tr=rasterio.Affine(*g["transform"][:6]); W=g["original_width"]; H=g["original_height"]; crs=g["crs"]
    grid=(tr,W,H,crs); bbox=[tr[2],tr[5]+H*tr[4],tr[2]+W*tr[0],tr[5]]
    refimg=read1(rcp)
    if refimg.shape!=(H,W):
        nn=min(refimg.shape[0],H); mm=min(refimg.shape[1],W); t=np.full((H,W),255,refimg.dtype); t[:nn,:mm]=refimg[:nn,:mm]; refimg=t
    key=int(KEYCROP.get(e,-1)); ps,pe,hemi=PEAK[e]
    t2cands=sorted([dtc for dtc in clean.get(e,{}) if d(ps)<=d(dtc)<=d(pe)],key=d)
    # build cells
    cells=[]; needdates={}
    for t2 in t2cands:
        for arm in ARMS:
            b1=nearest_within(e,addd(t2,-arm),{t2}); b3=nearest_within(e,addd(t2,arm),{t2,b1[1] if b1 else None})
            if not(b1 and b3): continue
            t1,t3=b1[1],b3[1]
            if not(d(t1)<d(t2)<d(t3)): continue
            cells.append(dict(t2=t2,arm=arm,t1=t1,t3=t3,c1=b1[3],c2=clean[e][t2][1],c3=b3[3]))
            for tt,cc in [(t1,b1[3]),(t2,clean[e][t2][1]),(t3,b3[3])]: needdates[tt]=cc
    filled_counts[e]=len(cells)
    log(f"=== {e} ({ref}) key={key} hemi={hemi} | {len(t2cands)} T2 cands, {len(cells)} cells, {len(needdates)} dates ===")
    if not cells: continue
    ib=f"{CACHE}/{e}/individual_bands"; os.makedirs(ib,exist_ok=True)
    miss=[(dtc,cc) for dtc,cc in needdates.items() if not glob.glob(f"{ib}/HLS_merged_{doy(dtc)}_*.tif")]
    if miss:
        log(f"  downloading {len(miss)} missing dates...")
        with ThreadPoolExecutor(max_workers=6) as ex:
            for fu in as_completed([ex.submit(download_date,bbox,grid,m0,m1,ib) for m0,m1 in miss]):
                try: fu.result()
                except Exception as ex2: log(f"  dl err {ex2}")
    cbd={doy(dtc):cc for dtc,cc in needdates.items()}
    ch=chunks_of(H,W); did=0
    for cell in cells:
        if (e,cell["t2"],str(cell["arm"])) in done: continue
        st=build_stack(ib,grid,[cell["t1"],cell["t2"],cell["t3"]],cbd); pr,cf=infer(st,H,W,ch); m=metrics(pr,refimg,cf,key)
        if not m: continue
        oos = (not in_season(cell["t1"],hemi)) or (not in_season(cell["t3"],hemi))
        W_.writerow(dict(event=e,t2_date=cell["t2"],requested_arm=cell["arm"],
            actual_arm_t1=(d(cell["t2"])-d(cell["t1"])).days,actual_arm_t3=(d(cell["t3"])-d(cell["t2"])).days,
            t1=cell["t1"],t2=cell["t2"],t3=cell["t3"],oa=m["oa"],kappa=m["kappa"],key_crop_f1=m["kf"],
            corn_f1=m["corn"],soy_f1=m["soy"],wwheat_f1=m["ww"],cotton_f1=m["cot"],mean_conf=m["mconf"],nvalid=m["n"],
            out_of_season=oos)); fh.flush(); did+=1
    log(f"  {e}: wrote {did} cells")
fh.close()
log("FILLED CELLS PER EVENT: "+", ".join(f"{e}:{filled_counts.get(e,0)}" for e in events))
log("RQ3 GAPGRID DONE")
