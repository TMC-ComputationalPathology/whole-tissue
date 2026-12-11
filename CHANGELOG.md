# Changelog

## 1.0.0 (09-12-2026)

First release, with the paper "No Tissue Left Behind: WHOLE (WSI Histology
Outlining from Latent Embeddings)".

- WHOLE1, WHOLE2 and WHOLE2A on frozen kaiko ViT-S/8 tokens (4 um per pixel).
- Six decoder checkpoints (two models, three seeds) with SHA-256 checks; each
  WHOLE2 file carries its seed's alarm calibration and WHOLE2A settings.
- Licences: the code under MIT (`LICENSE`), the decoder weights under
  CC BY-NC-SA 4.0 (`weights/LICENSE`); the kaiko encoder is not shipped.
- `whole predict`, `eval`, `tokens`, `train`, `calibrate` and `list-models`.
- Parity with the paper's code recorded in `weights/manifest.json` and tested on
  a synthetic token grid.
- The paper's slide lists in `splits/` (555 TwI slides with patient or block case
  groups, the global WHOLE2A anchor slides and the 4 HyReCo slides).
- `results/paper_results.json` with the paper's three-seed results, first-seed
  baselines, case-level statistics, ablation and run times, and
  `results/per_slide_dice_first_seed.csv` with the first-seed Dice of every test
  slide.
