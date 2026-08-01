# Methods notes (for reproducibility)

Concise notes on the non-obvious parts of the pipeline. Full rationale is in the manuscript.

## 1. Classes
13 native classes (index → name): 0 Natural Vegetation, 1 Forest, 2 Corn, 3 Soybeans,
4 Wetlands, 5 Developed/Barren, 6 Open Water, 7 Winter Wheat, 8 Alfalfa, 9 Fallow/Idle,
10 Cotton, 11 Sorghum, 12 Other.

## 2. Input chips (both models)
- 6 HLS surface-reflectance bands (Blue, Green, Red, NIR-narrow, SWIR-1, SWIR-2) × 3 temporal
  frames (T1,T2,T3) = 18 channels, 224×224.
- **Time-major** channel order: `channel = frame*6 + band`.
- **V1 channel-order caveat (resolved):** IBM's MMSeg `Reshape` is a plain `.reshape(6,3,H,W)` of
  the time-major channels, and the config means/stds are the matching 18-vector (per band, repeated
  per frame). So normalise with the 18-vector and reshape **directly — no band-major reorder**.
  (A band-major reorder was wrong; it depressed V1 accuracy.)

## 3. HLS retrieval
- Per event, the three **exact** acquisition dates are queried (CMR/STAC). The pipeline **probes real
  per-date bbox coverage** (reads a RED band) to choose HLSL30 vs HLSS30 — it does *not* trust CMR
  cloud metadata (which is unreliable).
- **Coverage gap-fill:** wide AOIs exceed a single overpass swath, so per frame the nodata holes
  (RED==0) are filled from the *other* HLS collection on the same date (exploiting L30↔S30 band
  harmonisation: NIR L30 B05↔S30 B8A, SWIR1 B06↔B11, SWIR2 B07↔B12), then nearest adjacent dates
  ±8 d. Non-hole pixels are bit-identical. Same-date L30∪S30 union ≈ 100% coverage.
- If any of the 3 exact dates has 0 HLS granules, the run aborts cleanly — pick the nearest day with
  data. Always pre-verify per-date availability.

## 4. Reference validation — shared-label-space EXCLUDE method
- Each reference product is reclassified to the 13 model classes; **unmappable reference pixels →
  255 and are EXCLUDED from the denominator**; **predictions are never masked**. Metrics are
  computed over `valid = (pred != 255) & (ref != 255)`. Year-match is mandatory; nearest-neighbour
  resample.
- Per reference the reclassification LUTs live in the code:
  `crop_validation_core.py` (CDL / AAFC / EUCROPMAP) and `chunk8_refs_extra.py` (MapBiomas
  `MAPBIOMAS_BASE_MAP`, per-country crop catch-all policy).
- **MapBiomas harmonized-Other (canonical) scoring:** on a scoring copy, relabel pred→Other(12) iff
  pred ∈ {Corn, Winter Wheat, Alfalfa, Fallow, Sorghum} AND ref == Other(12). Argentina/Peru have no
  crop breakout → land-cover-only validation.

## 5. 13 → 10 class consolidation (frozen)
`postprocess_remap_10class.py` REMAP = {0:0,1:1,2:2,3:3,4:1,5:4,6:5,7:6,8:7,9:7,10:8,11:9,12:9}
(Forest+Wetlands→1, Alfalfa+Fallow→7 Hay/Idle, Sorghum+Other→9 Other-Cropland). Collapsing the saved
13×13 confusion matrix equals remapping the rasters (OA/κ/F1 are transpose-invariant under a row/col
merge).

## 6. Uncertainty (V2 only)
- **MC-dropout:** the released V2 has exactly one active dropout (`model.head.head.1`, p=0.1); all
  encoder/decoder dropouts are p=0. So MC over 20 head-dropout passes is a *faithful lower bound* on
  predictive uncertainty (no retrain, no forcing p>0). `mc_dropout_infer.py` writes
  `mc/mc_entropy.tif` (nats) and `mc/mc_variance.tif`.
- **Calibration:** ECE (15 equal-width bins on max-softmax, population-weighted), top-label Brier.

## 7. Conventions worth stating in any re-analysis
- **37-event roster.** One event (International Falls / Rainy River) is scored against **two**
  references (CDL and AAFC). Assigning it to AAFC only gives CDL n=12; counting both references gives
  38 evaluations. Report which convention you use — the per-reference and overall means depend on it.
- Predictions use `final_products/crop_classification.tif` (uint8, 255 = cloud/shadow/nodata mask);
  `crop_confidence.tif` = max-softmax (float, nan nodata); `mask_layer.tif` = 0 clear / 1 cloud /
  2 shadow / 3 nodata.
