# Model weights

The two models evaluated in this study are **released, already fine-tuned** models — we do **not**
redistribute their weights. Download them from the official sources and place them where the code
expects (paths are configurable; see below).

## V2 — Prithvi-EO-2.0-600M-TL (multi-temporal crop classification)
- Source: Hugging Face — `ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL` (multi-temporal crop
  classification fine-tune) and the TerraTorch model card.
- Framework: [TerraTorch](https://github.com/IBM/terratorch).
- Checkpoint used in this study: `best-epoch=117_ep120.ckpt`.
- Place it anywhere and pass its path to the V2 inference step (config field / CLI arg).

## V1 — Prithvi-EO-1.0-100M (multi-temporal crop classification)
- Source: Hugging Face — `ibm-nasa-geospatial/Prithvi-100M-multi-temporal-crop-classification`
  and the IBM `hls-foundation-os` repository.
- Framework: MMSegmentation (legacy stack — see `environment/prithvi_v1_inference.yml` and
  `code/inference_v1/install_v1_env.sh`).
- Checkpoint: `ckpt.pth` (fine-tuned backbone + neck + decode head).
- Config: `code/inference_v1/multi_temporal_crop_classification_Prithvi_100M.py`.
- Place `ckpt.pth` next to the config (or pass its path to `v1_infer.py`).

## Notes
- Both models take the same input: 6 HLS surface-reflectance bands
  (Blue, Green, Red, NIR-narrow, SWIR-1, SWIR-2) × 3 temporal frames = 18 channels, 224×224 chips,
  **time-major** channel order (`channel = frame*6 + band`), 13 output classes.
- Normalisation constants (per-band means/stds ×3 frames) are embedded in the respective configs;
  see `docs/METHODS_NOTES.md` for the V1 channel-order caveat.
