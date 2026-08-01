#!/bin/bash
# Build isolated legacy env for Prithvi v1 (mmseg/geospatial_fm) crop model.
set -e
source ~/anaconda3/etc/profile.d/conda.sh
echo "[v1env] $(date) creating env prithvi_v1 (python 3.9)"
conda create -y -n prithvi_v1 python=3.9
conda activate prithvi_v1
python -m pip install -U pip

echo "[v1env] torch 1.11.0 + cu113"
pip install "numpy<2" torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113

echo "[v1env] mmcv-full 1.6.5 (openmim)"
pip install -U openmim
mim install mmcv-full==1.6.5

echo "[v1env] mmsegmentation (pinned commit) + geospatial_fm deps"
pip install "mmsegmentation @ git+https://github.com/open-mmlab/mmsegmentation.git@186572a3ce64ac9b6b37e66d58c76515000c3280"
pip install timm==0.4.12 rasterio rioxarray einops tensorboard imagecodecs yapf==0.40.1

echo "[v1env] geospatial_fm (editable)"
pip install -e /path/to/r2o/r2o_crop/prithvi_v1/hls-foundation-os --no-deps

echo "[v1env] VERIFY"
python -c "import torch; print('torch', torch.__version__, 'cuda_avail', torch.cuda.is_available())"
python -c "import mmcv, mmseg; print('mmcv', mmcv.__version__, 'mmseg', mmseg.__version__)"
python -c "import geospatial_fm; from geospatial_fm import TemporalViTEncoder, ConvTransformerTokensToEmbeddingNeck; print('geospatial_fm OK')"
echo "[v1env] $(date) DONE OK"
