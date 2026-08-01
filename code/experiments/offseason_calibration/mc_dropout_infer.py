#!/usr/bin/env python3
"""TASK 3(c): MC-dropout on the 8 off-season pairs (V2 only), both windows.
Enables dropout at inference, runs N=20 stochastic passes on the SAME regenerated chips,
writes per-AOI mc_entropy.tif (predictive entropy of the mean predictive dist, nats) and
mc_variance.tif (mean over classes of per-class variance across passes) to <folder>/mc/.
Reproduces saved prediction as sanity check. Run in env r2o_crop, CUDA_VISIBLE_DEVICES=0."""
import os, sys, glob, json, shutil, time
import numpy as np, rasterio, torch, torch.nn as nn
sys.path.insert(0, "/path/to/r2o/r2o_crop/prithvi_v1")
import chip_utils
import terratorch
from terratorch.tasks import SemanticSegmentationTask

CKPT="/path/to/r2o/r2o_crop/scripts/best-epoch=117_ep120.ckpt"
data_mean=[494.905781,815.239594,924.335066,2968.881459,2634.621962,1739.579917]
data_std =[284.925432,357.84876,575.566823,896.601013,951.900334,921.407808]
NUM_CLASSES=13; NUM_FRAMES=3; N_MC=20; BATCH=4
model_args={"backbone":'prithvi_eo_v2_600_tl',"backbone_pretrained":False,"backbone_num_frames":3,
 "backbone_bands":["BLUE","GREEN","RED","NIR_NARROW","SWIR_1","SWIR_2"],"backbone_coords_encoding":[],
 "necks":[{"name":"SelectIndices","indices":[7,15,23,31]},{"name":"ReshapeTokensToImage","effective_time_dim":3},
 {"name":"LearnedInterpolateToPyramidal"}],"decoder":"UNetDecoder","decoder_channels":[512,256,128,64],
 "head_dropout":0.1,"num_classes":NUM_CLASSES}

EX="/path/to/r2o/crop_paper/examples"
MYT="/path/to/r2o/crop_paper/multi_year_testing"
TE="/path/to/r2o/r2o_crop/temporal_examples"
def P(b,n): return f"{b}/crop_pipeline_output_{n}"
FOLDERS=[  # (pair, window_role, folder) - V2 only
 ("kearney","correct_season",P(EX,"kearney_Nebraska_2")),("kearney","off_season",P(TE,"kearney_Nebraska_6")),
 ("wichita","correct_season",P(EX,"wichita_falls_2")),("wichita","off_season",P(TE,"wichita_falls_6")),
 ("dimmitt","correct_season",P(EX,"porto_dimmitt_texas_same_year")),("dimmitt","off_season",P(MYT,"porto_dimmitt_texas_multi_year_input")),
 ("urbana","correct_season",P(EX,"urbana_new")),("urbana","off_season",P(MYT,"urbana_offseason")),
 ("rio_grande","correct_season",P(EX,"rio_grande_brazil_multi_year")),("rio_grande","off_season",P(MYT,"rio_grande_brazil_same_year")),
 ("comana","correct_season",P(EX,"comana_giurgiu_ro_1")),("comana","off_season",P(MYT,"comana_giurgiu_ro_offseason")),
 ("thizy","correct_season",P(EX,"thizy_les_bourgs_fr")),("thizy","off_season",P(MYT,"thizy_les_bourgs_offseason")),
 ("rainy_river","correct_season",P(EX,"international_falls_canada")),("rainy_river","off_season",P(MYT,"international_falls_offseason_0223")),
]

torch.manual_seed(1234)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("loading model...", flush=True)
model=SemanticSegmentationTask.load_from_checkpoint(CKPT, model_factory="EncoderDecoderFactory", model_args=model_args)
model.eval(); model=model.to(device)
# enable MC-dropout: put dropout-family modules into train() mode, keep all else eval
act=[]
for name,m in model.named_modules():
    if isinstance(m,(nn.Dropout,nn.Dropout2d,nn.Dropout3d,nn.AlphaDropout)) or ("drop_path" in name.lower() or type(m).__name__.lower().startswith("droppath")):
        p=getattr(m,'p',getattr(m,'drop_prob',None))
        if p is not None and p>0:
            m.train(); act.append((name,type(m).__name__,float(p)))
print("activated dropout modules (p>0):",len(act),flush=True)
for n,t,p in act[:12]: print("   ",n,t,p,flush=True)

nm=np.array([m for m in data_mean for _ in range(NUM_FRAMES)],dtype=np.float32)
ns=np.array([s for s in data_std  for _ in range(NUM_FRAMES)],dtype=np.float32)

def infer_folder(pair,role,folder):
    t0=time.time()
    gm=json.load(open(f"{folder}/grid_metadata_crop.json"))
    W,H=gm["original_width"],gm["original_height"]; pos=gm["chunk_positions"]
    sel=gm["selected_dates"]; cbd=gm.get("collection_by_date")
    chip_utils.create_multitemporal_chips(sel,{},folder,cbd)
    cdir=f"{folder}/model_chunks_multitemporal"
    ent_grid=np.full((H,W),np.nan,dtype=np.float32)
    var_grid=np.full((H,W),np.nan,dtype=np.float32)
    pred_grid=np.full((H,W),255,dtype=np.uint8)      # MC-mean argmax, for sanity check
    cids=[c for c in pos if os.path.exists(f"{cdir}/chunk_{c}.tif")]
    # batch loop
    for i in range(0,len(cids),BATCH):
        bcids=cids[i:i+BATCH]; tens=[]; shapes=[]
        for c in bcids:
            with rasterio.open(f"{cdir}/chunk_{c}.tif") as s: d=s.read()
            H0,W0=d.shape[1],d.shape[2]
            normed=np.zeros_like(d,dtype=np.float32)
            for k in range(d.shape[0]): normed[k]=(d[k]-nm[k])/ns[k]
            tens.append(normed.reshape(6,NUM_FRAMES,H0,W0)); shapes.append((H0,W0))
        t=torch.from_numpy(np.stack(tens)).float().to(device)   # (B,6,3,H,W)
        B=t.shape[0]
        sp=torch.zeros((B,NUM_CLASSES,t.shape[3],t.shape[4]),device=device)
        sp2=torch.zeros_like(sp)
        with torch.no_grad():
            for _ in range(N_MC):
                pr=torch.softmax(model(t).output,dim=1)
                sp+=pr; sp2+=pr*pr
        pbar=sp/N_MC
        ent=-(pbar*torch.log(pbar+1e-12)).sum(1)                # (B,H,W) nats
        var=(sp2/N_MC-pbar*pbar).clamp(min=0).mean(1)           # (B,H,W) mean-over-class variance
        arg=pbar.argmax(1).to(torch.uint8)
        ent=ent.cpu().numpy(); var=var.cpu().numpy(); arg=arg.cpu().numpy()
        for b,c in enumerate(bcids):
            p=pos[c]; xs,ys,xe,ye=p['x_start'],p['y_start'],p['x_end'],p['y_end']
            hh,ww=ye-ys,xe-xs
            ent_grid[ys:ye,xs:xe]=ent[b,:hh,:ww]
            var_grid[ys:ye,xs:xe]=var[b,:hh,:ww]
            pred_grid[ys:ye,xs:xe]=arg[b,:hh,:ww]
    # write outputs
    mcd=f"{folder}/mc"; os.makedirs(mcd,exist_ok=True)
    tr=rasterio.Affine(*gm["transform"][:6]); crs=gm["crs"]
    prof={'driver':'GTiff','height':H,'width':W,'count':1,'transform':tr,'crs':crs}
    with rasterio.open(f"{mcd}/mc_entropy.tif",'w',**{**prof,'dtype':'float32','nodata':np.nan}) as o: o.write(ent_grid,1)
    with rasterio.open(f"{mcd}/mc_variance.tif",'w',**{**prof,'dtype':'float32','nodata':np.nan}) as o: o.write(var_grid,1)
    # sanity: MC-mean argmax vs saved unmasked stitched prediction
    sc=f"{folder}/stitched_predictions/crop_prediction_stitched.tif"
    agree="NA"
    if os.path.exists(sc):
        with rasterio.open(sc) as s: saved=s.read(1)
        n=min(saved.shape[0],H); m=min(saved.shape[1],W)
        vv=(saved[:n,:m]!=255)&(pred_grid[:n,:m]!=255)
        agree=round(float((saved[:n,:m][vv]==pred_grid[:n,:m][vv]).mean()),4) if vv.any() else "NA"
    for dd in ("model_chunks_multitemporal","chunk_masks_multitemporal"):
        p=f"{folder}/{dd}"
        if os.path.isdir(p): shutil.rmtree(p)
    print(f"[{pair}/{role}] chunks={len(cids)} agree_vs_saved={agree} t={time.time()-t0:.0f}s",flush=True)

for pair,role,folder in FOLDERS:
    try: infer_folder(pair,role,folder)
    except Exception as e:
        print(f"ERROR {pair}/{role}: {e}",flush=True); import traceback; traceback.print_exc()
print("MC-DROPOUT DONE",flush=True)
