# Data access — HLS imagery & reference products

This repository ships **code** plus a **small `sample_data/`** subset for demonstration. The full
imagery and reference layers are third-party and are **retrieved on demand** by the pipeline, not
redistributed here.

## Input imagery — Harmonized Landsat Sentinel-2 (HLS v2.0)
- Products **HLSL30** (Landsat) and **HLSS30** (Sentinel-2), 30 m, NASA LP DAAC.
- Access requires a free **NASA Earthdata Login**. The pipeline reads HLS via CMR/STAC and
  `/vsicurl/`; put your Earthdata credentials in `~/.netrc` (machine `urs.earthdata.nasa.gov`).
  **Never commit `.netrc`.**
- Per event, the pipeline queries the **three exact acquisition dates** in `configs/sample_events.json`
  over the event bounding box, probes real per-date coverage to pick HLSL30 vs HLSS30, and gap-fills
  swath holes (see `docs/METHODS_NOTES.md`).

## Reference / validation products (downloaded by `code/validation/`)
- **CDL** (USDA CropScape, US) — `crop_validation_core.download_cdl` (CropScape web service).
- **AAFC ACI** (Canada) — ArcGIS REST (needs `requests`).
- **EUCROPMAP** (Europe, JRC) — `/vsicurl/` GeoTIFFs, years 2018/2022.
- **MapBiomas** (South America) — `chunk8_refs_extra.py`; Google Earth Engine for most countries
  (needs an Earth Engine account + `earthengine authenticate`), Argentina via GCS COGs.

## Regenerating any event from scratch
1. Put the event's `bbox` (W,S,E,N) and three `dates` into a config (see `configs/sample_events.json`
   for the format).
2. Run the config-driven end-to-end driver (`code/pipeline/run_event.py` / the master notebook):
   download → chip → V2 inference → stitch → validation.
3. Run `code/inference_v1/v1_infer.py` on the same event to produce the paired V1 outputs.

The full 37-event roster (bounding boxes + dates + reference year per event) used in the paper is
in the manuscript's supplementary tables; only the 4 demo events are included here.

## What is *not* in this repo (and why)
- Raw HLS scenes / full per-event band stacks (terabytes; NASA's to distribute) → retrieved on demand.
- Model weights (released elsewhere) → see `docs/MODEL_WEIGHTS.md`.
- The paper's derived result tables and figures → they live with the manuscript, not here (this repo
  is code + minimal sample data only).
