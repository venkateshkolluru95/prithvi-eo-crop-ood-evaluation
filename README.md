# Operational OOD evaluation of Prithvi-EO crop-type models — code & sample data

Code to reproduce the **HLS retrieval → inference (Prithvi-EO-2.0-600M-TL "V2" and
Prithvi-EO-1.0-100M "V1") → reference validation** pipeline, plus the analysis experiments, from an
out-of-distribution deployment study of crop-type mapping across four reference products
(CDL · MapBiomas · AAFC · EUCROPMAP). A small `sample_data/` subset is included so the validation
path can be run end-to-end without downloading terabytes of imagery.

This repository is **code + minimal sample data only**. It does **not** contain model weights
(released elsewhere), raw HLS imagery (retrieved on demand), or the paper's derived result tables and
figures (those live with the manuscript).

## Repository layout
```
environment/                       conda env exports (exact pins)
  r2o_retrieval_validation.yml       HLS download + reference reclass/validation
  r2o_crop_inference.yml             V2 inference (TerraTorch)
  prithvi_v1_inference.yml           V1 inference (MMSegmentation legacy stack)
configs/
  sample_events.json                 retrieval recipe (bbox + 3 dates) for the 4 demo events
code/
  pipeline/                          end-to-end driver (retrieval→chips→V2 infer→stitch→validate)
    CROP_600M_pipeline_v2_val_new.ipynb   master notebook (authoritative; outputs stripped)
    gen_runner4.py, TEMPLATE_run_event.py  generate a config-driven run_event.py from the notebook
    run_batch.py                     sequential multi-event batch runner
  inference_v1/                      V1 (Prithvi-100M) inference on the same chips
    v1_infer.py, multi_temporal_crop_classification_Prithvi_100M.py, chip_utils.py
    install_v1_env.sh, resume_v1_env.sh, chain_*.sh
  validation/                        shared-label-space EXCLUDE validation
    crop_validation_core.py          CDL / AAFC / EUCROPMAP reclass + metrics engine
    chunk8_refs_extra.py             MapBiomas multi-country validator (Earth Engine)
    validate_auto.py                 country auto-dispatch driver
    postprocess_remap_10class.py     frozen 13->10 class consolidation
  experiments/                       analyses on top of the core pipeline
    band_cloud_robustness/run_robustness.py     band-corruption + cloud/shadow injection
    temporal_rq3/                    clean-date enumeration, HLS download, gap-grid & slide sweeps
    offseason_calibration/           off-season pairs, MC-dropout, ECE/Brier calibration
    aggregation/                     collect per-event metrics, 13->10 tables, phenology audit
sample_data/                         4 demo events + 1 cropped demo AOI (see below)
docs/
  REPRODUCE.md                       step-by-step
  METHODS_NOTES.md                   the non-obvious methods details
  MODEL_WEIGHTS.md                   where to get V2 & V1 weights
  DATA_ACCESS.md                     HLS + reference-product access
LICENSE                              Apache-2.0
```

## `sample_data/` (≈ 85 MB total)
Four completed events (one per reference) — Kearney NE (CDL), Santa Maria BR (MapBiomas),
Embrun ON (AAFC), Thizy FR (EUCROPMAP) — each trimmed to the small files needed to inspect a run and
**re-run validation**: `grid_metadata_crop.json`, `final_products/crop_classification.tif`
(+ `mask_layer.tif`, and `crop_confidence.tif` for Kearney), the reclassified reference raster, the
confusion-matrix / metrics / per-class CSVs+JSON, and the paired `v1/` outputs. Rasters are
DEFLATE-compressed (lossless). Plus **`demo_small_aoi/`** — a 896×896 (4×4 chip) crop of the Kearney
scene with the full 18-band inputs + a consistent grid metadata, so V2/V1 **inference** can be run on
a tiny footprint.

## Quick start (validation, no GPU / no weights needed)
```bash
conda env create -f environment/r2o_retrieval_validation.yml && conda activate r2o
# reproduces the reference validation for the Kearney sample (downloads CDL, reclassifies, scores)
python code/validation/validate_auto.py sample_data/crop_pipeline_output_kearney_Nebraska_2 \
       --source cdl --ref-year 2025
# -> writes validation/cdl_validation_metrics_2025.json ; overall_accuracy ≈ 0.844
```
Full instructions (retrieval, inference, experiments) are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Notes
- **Paths:** personal absolute paths in the scripts were replaced with a `/path/to/...` placeholder —
  set them for your environment (top-of-file constants) or via the documented env vars.
- **Credentials:** NASA Earthdata is read from your own `~/.netrc`; Earth Engine from your own
  `earthengine authenticate` / `EE_PROJECT` env var. No credentials are stored here.
- **Weights:** see [`docs/MODEL_WEIGHTS.md`](docs/MODEL_WEIGHTS.md).

## Citation
See [`CITATION.cff`](CITATION.cff). Please also cite the Prithvi-EO models and the HLS, CDL, AAFC,
EUCROPMAP, and MapBiomas products (see `docs/DATA_ACCESS.md`).

## License
Code is released under the **Apache License 2.0** (see `LICENSE`). Third-party model weights and
reference/imagery products retain their own licenses.
