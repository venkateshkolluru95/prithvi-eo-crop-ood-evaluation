#!/usr/bin/env python3
"""Download HLS 6 reflectance bands + Fmask for a given date/collection, mosaic onto a target
grid (the event's existing grid), save as HLS_merged_<YYYYDOY>_<code>.tif (raw reflectance ints,
matching the production individual_bands convention). Reuses proven STAC+reproject-mosaic."""
import os, tempfile, threading, warnings
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
import requests, netrc
from pystac_client import Client
warnings.filterwarnings('ignore')
import sys; sys.path.insert(0,"/path/to/r2o/r2o_crop/prithvi_v1")
from chip_utils import get_band_mapping

_tls=threading.local()
def session():
    s=getattr(_tls,"s",None)
    if s is None:
        s=requests.Session()
        try:
            c=netrc.netrc().authenticators("urs.earthdata.nasa.gov")
            if c: s.auth=(c[0],c[2]); s.get("https://urs.earthdata.nasa.gov",timeout=60)
        except Exception: pass
        _tls.s=s
    return s

MODEL_BANDS=["BLUE","GREEN","RED","NIR_NARROW","SWIR_1","SWIR_2"]
def codes_for(coll):
    bm=get_band_mapping(coll); out={}
    for b in MODEL_BANDS:
        out[b]= bm["NIR_BROAD"] if (b=="NIR_NARROW" and coll=="HLSL30") else bm[b]
    out["QA"]=bm["QA"]
    return out   # {bandname: code}

def _search(bbox,date,coll):
    """return {code: [urls across tiles]} for one date+collection."""
    cat=Client.open("https://cmr.earthdata.nasa.gov/stac/LPCLOUD")
    collfull="HLSS30.v2.0" if coll=="HLSS30" else "HLSL30.v2.0"
    per=codes_for(coll); want=set(per.values())
    urls={c:[] for c in want}
    s=cat.search(collections=[collfull],bbox=bbox,datetime=f"{date}/{date}",max_items=200)
    for item in s.items():
        for aname,asset in item.assets.items():
            if aname in want: urls[aname].append(asset.href)
    return per,urls

def _mosaic(urls, grid, is_fmask):
    tr,W,H,crs=grid; fill = 255 if is_fmask else -9999
    dtype = np.uint8 if is_fmask else np.int16
    target=np.full((H,W),fill,dtype)
    tmpd=tempfile.mkdtemp(); got=0
    try:
        for i,u in enumerate(urls):
            try:
                r=session().get(u,allow_redirects=True,timeout=180)
                if r.status_code!=200: continue
                tp=os.path.join(tmpd,f"t{i}.tif")
                with open(tp,"wb") as fh: fh.write(r.content)
                with rasterio.open(tp) as src:
                    dst=np.full((H,W),fill,dtype)
                    reproject(rasterio.band(src,1),dst,src_transform=src.transform,src_crs=src.crs,
                              dst_transform=tr,dst_crs=crs,src_nodata=fill,dst_nodata=fill,
                              resampling=Resampling.nearest)
                    m=(dst!=fill)&(target==fill); target[m]=dst[m]; got+=1
                os.remove(tp)
            except Exception: continue
    finally:
        try:
            for f in os.listdir(tmpd): os.remove(os.path.join(tmpd,f))
            os.rmdir(tmpd)
        except Exception: pass
    return target, got

def download_date(bbox, grid, date, coll, outdir):
    """date 'YYYY-MM-DD'. Saves HLS_merged_<YYYYDOY>_<code>.tif for 6 bands + Fmask. Returns doy."""
    import datetime as _dt
    doy=_dt.datetime.strptime(date,"%Y-%m-%d").strftime("%Y%j")
    os.makedirs(outdir,exist_ok=True)
    per,urls=_search(bbox,date,coll)
    tr,W,H,crs=grid
    prof_base={'driver':'GTiff','height':H,'width':W,'count':1,'transform':tr,'crs':crs,'compress':'deflate'}
    ok=True
    for bname,code in per.items():
        outp=f"{outdir}/HLS_merged_{doy}_{code}.tif"
        if os.path.exists(outp): continue
        is_f=(bname=="QA")
        arr,got=_mosaic(urls.get(code,[]),grid,is_f)
        if got==0: ok=False
        prof=prof_base.copy(); prof.update(dtype=('uint8' if is_f else 'int16'), nodata=(255 if is_f else -9999))
        with rasterio.open(outp,"w",**prof) as d: d.write(arr,1)
    return doy, ok

if __name__=="__main__":
    # SMOKE TEST: download SD_new original date 2025-06-30 (doy2025181, HLSS30) onto SD grid,
    # compare to existing individual_bands.
    import json
    ev="/path/to/r2o/crop_paper/examples/crop_pipeline_output_SD_new"
    g=json.load(open(f"{ev}/grid_metadata_crop.json"))
    tr=rasterio.Affine(*g["transform"][:6]); W=g["original_width"]; H=g["original_height"]; crs=g["crs"]
    W_,N_=tr[2],tr[5]; E_=tr[2]+W*tr[0]; S_=tr[5]+H*tr[4]; bbox=[W_,S_,E_,N_]
    grid=(tr,W,H,crs)
    outd="/path/to/r2o/crop_paper/temporal_slide/_smoke_dl"
    doy,ok=download_date(bbox,grid,"2025-06-30","HLSS30",outd)
    print("downloaded doy",doy,"ok",ok)
    for code in ["B02","B04","B8A","B11","Fmask"]:
        new=f"{outd}/HLS_merged_{doy}_{code}.tif"; orig=f"{ev}/individual_bands/HLS_merged_2025181_{code}.tif"
        if not (os.path.exists(new) and os.path.exists(orig)): print(f"  {code}: missing"); continue
        with rasterio.open(new) as s: a=s.read(1).astype(float)
        with rasterio.open(orig) as s: b=s.read(1).astype(float)
        n=min(a.shape[0],b.shape[0]); m=min(a.shape[1],b.shape[1]); a=a[:n,:m]; b=b[:n,:m]
        valid=(a>-9999)&(b>-9999)&(a!=255)&(b!=255) if code!="Fmask" else (a!=255)&(b!=255)
        if code=="Fmask":
            agree=float((a[valid]==b[valid]).mean())
            print(f"  {code}: pixel-agree={agree:.4f}  (new mean {a[valid].mean():.1f} orig {b[valid].mean():.1f})")
        else:
            diff=np.abs(a[valid]-b[valid]); 
            print(f"  {code}: meandiff={diff.mean():.2f} median={np.median(diff):.1f} p95={np.percentile(diff,95):.1f} corr={np.corrcoef(a[valid],b[valid])[0,1]:.4f} newmean={a[valid].mean():.0f} origmean={b[valid].mean():.0f}")
    print("SMOKE DONE")
