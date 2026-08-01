#!/bin/bash
# Temporal RQ1: v1 inference (+confidence) on 8 folders, then v2+v1 scoring on the 6
# newly-scored folders. rio_grande_multi_year & dimmitt_same_year are only RE-INFERRED
# (to persist v1 confidence) -- NOT re-validated, so their master rows stay identical.
set -u
V1DIR=/path/to/r2o/r2o_crop/prithvi_v1
DRV=/path/to/r2o/r2o_crop/validate_auto.py
source ~/anaconda3/etc/profile.d/conda.sh
K2=/path/to/r2o/crop_paper/examples/crop_pipeline_output_kearney_Nebraska_2
W2=/path/to/r2o/crop_paper/examples/crop_pipeline_output_wichita_falls_2
K6=/path/to/r2o/r2o_crop/temporal_examples/crop_pipeline_output_kearney_Nebraska_6
W6=/path/to/r2o/r2o_crop/temporal_examples/crop_pipeline_output_wichita_falls_6
RGsy=/path/to/r2o/crop_paper/multi_year_testing/crop_pipeline_output_rio_grande_brazil_same_year
DMmy=/path/to/r2o/crop_paper/multi_year_testing/crop_pipeline_output_porto_dimmitt_texas_multi_year_input
RGmy=/path/to/r2o/crop_paper/examples/crop_pipeline_output_rio_grande_brazil_multi_year
DMsy=/path/to/r2o/crop_paper/examples/crop_pipeline_output_porto_dimmitt_texas_same_year

echo "[t] $(date) v1 inference (+confidence) on 8 folders"
conda activate prithvi_v1
CUDA_VISIBLE_DEVICES=0 python $V1DIR/v1_infer.py $K2 $W2 $K6 $W6 $RGsy $DMmy $RGmy $DMsy

echo "[t] $(date) v2 + v1 validation on 6 scored folders"
conda activate r2o
for d in $K2 $W2 $K6 $W6 $RGsy $DMmy; do
  echo "[t] validate $(basename $d)"
  python $DRV "$d"     --source auto > "$d/validate_v2.log" 2>&1;  echo "   v2 exit=$?"
  python $DRV "$d/v1"  --source auto > "$d/v1/validate.log"  2>&1; echo "   v1 exit=$?"
done
echo "[t] $(date) ALL DONE"
