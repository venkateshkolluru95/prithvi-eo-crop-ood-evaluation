#!/bin/bash
set -e
source ~/anaconda3/etc/profile.d/conda.sh
conda activate prithvi_v1
echo "[v1env] $(date) mmcv-full 1.6.2 (direct wheel index)"
pip install mmcv-full==1.6.2 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
echo "[v1env] mmsegmentation (pinned commit)"
pip install "mmsegmentation @ git+https://github.com/open-mmlab/mmsegmentation.git@186572a3ce64ac9b6b37e66d58c76515000c3280"
echo "[v1env] geospatial_fm deps"
pip install timm==0.4.12 rasterio rioxarray einops tensorboard imagecodecs yapf==0.40.1
echo "[v1env] geospatial_fm (editable, no-deps)"
pip install -e /path/to/r2o/r2o_crop/prithvi_v1/hls-foundation-os --no-deps
echo "[v1env] VERIFY"
python -c "import torch; print('torch', torch.__version__, 'cuda_avail', torch.cuda.is_available())"
python -c "import mmcv, mmseg; print('mmcv', mmcv.__version__, 'mmseg', mmseg.__version__)"
python -c "import geospatial_fm; from geospatial_fm import TemporalViTEncoder, ConvTransformerTokensToEmbeddingNeck; print('geospatial_fm OK')"
echo "[v1env] $(date) DONE OK"
