#!/bin/bash
# Prithvi v1 over ALL events: inference (prithvi_v1 env, model loaded once) into
# <event>/v1/, then auto-dispatch validation (r2o env) into <event>/v1/validation.
set -u
EX=/path/to/r2o/crop_paper/examples
V1=/path/to/r2o/r2o_crop/prithvi_v1
source ~/anaconda3/etc/profile.d/conda.sh

EVENTS=$(ls -d $EX/crop_pipeline_output_*)
N=$(echo "$EVENTS" | wc -w)
echo "[v1] $(date) INFERENCE on $N events"
conda activate prithvi_v1
CUDA_VISIBLE_DEVICES=0 python $V1/v1_infer.py $EVENTS

echo "[v1] $(date) VALIDATION"
conda activate r2o
for e in $EVENTS; do
  nm=$(basename $e)
  if [ ! -f "$e/v1/final_products/crop_classification.tif" ]; then
    echo "[v1] skip-val $nm (no v1 pred)"; continue
  fi
  python /path/to/r2o/r2o_crop/validate_auto.py "$e/v1" --source auto > "$e/v1/validate.log" 2>&1
  echo "[v1] validated $nm (exit $?)"
done
echo "[v1] $(date) ALL DONE"
