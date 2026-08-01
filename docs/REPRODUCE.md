# Reproduce

Four things you can run, in increasing cost. All commands are from the repository root.

Before anything: personal absolute paths in the scripts were replaced with `/path/to/...`. Open the
script you intend to run and set its top-of-file path constant(s) for your machine, or export the
documented env vars.

---

## 0. Environments
```bash
# validation + HLS retrieval (CPU)
conda env create -f environment/r2o_retrieval_validation.yml     # -> env: r2o
# V2 inference (needs a CUDA GPU)
conda env create -f environment/r2o_crop_inference.yml           # -> env: r2o_crop
# V1 inference (legacy MMSegmentation stack)
conda env create -f environment/prithvi_v1_inference.yml         # -> env: prithvi_v1
# (or: bash code/inference_v1/install_v1_env.sh)
```

---

## 1. Validation on a provided sample (fast, no GPU, no weights) — RECOMMENDED SMOKE TEST
Reproduces the reference validation for a completed event using the shipped prediction raster. It
downloads the reference product, reclassifies it to the 13 model classes, and scores it (EXCLUDE
method). We verified this reproduces the paper's Kearney overall accuracy (0.844) to 3 decimals.
```bash
conda activate r2o
python code/validation/validate_auto.py sample_data/crop_pipeline_output_kearney_Nebraska_2 \
       --source cdl --ref-year 2025
cat sample_data/crop_pipeline_output_kearney_Nebraska_2/validation/cdl_validation_metrics_2025.json
```
`--source` ∈ {auto, cdl, aafc, eucropmap, mapbiomas}. MapBiomas needs Earth Engine
(`earthengine authenticate`, and optionally `export EE_PROJECT=<your-gcp-project>`).

## 2. Inference on the small demo AOI (GPU + released weights)
```bash
# download the released weights first — see docs/MODEL_WEIGHTS.md
conda activate r2o_crop      # V2
# run V2 inference on sample_data/demo_small_aoi (18-band inputs + grid metadata provided);
# see the master notebook / code/pipeline for the inference entrypoint and checkpoint path arg.
conda activate prithvi_v1    # V1
python code/inference_v1/v1_infer.py sample_data/demo_small_aoi
```

## 3. A full event from scratch (HLS download → infer → validate)
Requires a NASA Earthdata login in `~/.netrc` (machine `urs.earthdata.nasa.gov`).
```bash
# configs/sample_events.json holds bbox + the 3 exact dates for each demo event.
# generate a config-driven runner from the master notebook, edit its CONFIG block, then run:
conda activate r2o_crop
python code/pipeline/gen_runner4.py run_event.py <event_name> <output_base> \
       <YYYY-MM-DD,YYYY-MM-DD,YYYY-MM-DD> <ref_year> <W,S,E,N> auto
python run_event.py                 # download + chips + V2 inference + stitch + auto-validation
python code/inference_v1/v1_infer.py <output_base>/crop_pipeline_output_<event_name>
```
The master notebook `code/pipeline/CROP_600M_pipeline_v2_val_new.ipynb` is the authoritative,
fully-commented version of this end-to-end flow (HLS query with real coverage probing, gap-fill,
chips, inference, stitch, validation).

## 4. Experiments (analyses on top of the pipeline)
Each experiment reads completed event folders and writes result CSVs. See headers of:
- `code/experiments/band_cloud_robustness/run_robustness.py` — band corruption + cloud/shadow injection
- `code/experiments/temporal_rq3/` — clean-date enumeration, gap-grid & temporal-slide sweeps
- `code/experiments/offseason_calibration/` — off-season pairs, MC-dropout, ECE/Brier
- `code/experiments/aggregation/` — collect per-event metrics, 13→10 tables, phenology audit

---

See `docs/METHODS_NOTES.md` for the shared-label-space EXCLUDE method, the V1 channel-order caveat,
the coverage gap-fill, the frozen 13→10 remap, and the 37-event / dual-reference convention.
