# No Tissue Left Behind: WHOLE (WSI Histology Outlining from Latent Embeddings)

WHOLE finds tissue on whole-slide images. Three small decoders read frozen
[kaiko ViT-S/8](https://github.com/kaiko-ai/towards_large_pathology_fms) tokens
at 4 um per pixel (one token per 32 um) and draw an 8 um tissue mask:

- **WHOLE1**: a linear skip plus a small residual convolutional stack (641,410 parameters);
- **WHOLE2**: 64 sparsemax-routed Prototypes tied to raw token directions
  (641,089 parameters), giving a readable Prototype map and an unfamiliarity
  alarm (`e_ood`, the 384-d reconstruction error);
- **WHOLE2A**: WHOLE2 plus zero-retraining open-set glass withdrawal: where a
  token is unfamiliar and leans toward the slide's own glass, the logit is
  pulled toward glass (it can only remove tissue, never add it).

> **Encoder licence:** the kaiko ViT-S/8 encoder is under the **Kaiko
> Non-Commercial Public License v1** and is **not included** here. WHOLE loads it
> from the kaiko repository through `torch.hub`, or from a file you supply. Using
> WHOLE therefore means non-commercial use only. See [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Install

```bash
git clone https://github.com/TMC-ComputationalPathology/whole-tissue.git
cd whole-tissue
python -m venv .venv && source .venv/bin/activate
pip install -e .            # Python 3.10 to 3.12; add ".[zarr]" for Zarr output
whole list-models --verify  # checks the SHA-256 of the 6 shipped decoders
```

## Predict

```bash
whole predict slide.svs --model whole2a --out out/
```

The first run downloads the encoder through `torch.hub` (about 87 MB). To use a
local copy, add `--encoder-weights kaiko_vits8.pt`. A GPU is used when present
(the encoder runs in bfloat16 there, as in the paper); `--device cpu` works too.
On one NVIDIA GeForce RTX 5060 (8 GB), the whole WHOLE2A pipeline, token
extraction included, took 2.8 to 36.0 s per slide on five test slides (median
16.6 s, at most 1.62 GiB of GPU memory). For each slide, `out/` gets:

| File | Content |
|---|---|
| `<slide>.mask.png` | 8 um tissue mask, one pixel per 8 um (white = tissue) |
| `<slide>.geojson` | the mask as polygons with holes, level-0 pixels (QuPath class `Tissue`) |
| `<slide>.overlay.png` | slide at 8 um per pixel, mask edge in cyan, area WHOLE2A removed in magenta |
| `<slide>.prototypes.png` | strongest Prototype per token (WHOLE2 and WHOLE2A) |
| `<slide>.e_ood.png` | unfamiliarity per token (WHOLE2 and WHOLE2A) |
| `<slide>.qc.json` | slide, encoder and weights identities, tissue area, alarm, active Prototypes, removed area, timings |
| `<slide>.zarr` | with `--zarr`: logits, mask, `e_ood`, Prototype map (and tokens with `--save-tokens`) |

Outputs are never overwritten. `whole predict --help` lists every option, among
them `--seed` (default 5122026), `--tokens` (reuse a saved token grid),
`--slide-mpp` (for slides without a recorded resolution) and `--allow-tf32`.

From Python:

```python
from whole import load_model, predict_slide

result = predict_slide("slide.svs", model="whole2a", out_dir="out/")
print(result.qc["mask"]["tissue_mm2"], result.qc["e_ood"]["flagged"])

model = load_model("whole2", seed=20261207)  # any shipped seed
```

## Results (paper, three seeds)

136 test slides from the Tissues with Issues collection: 79 from sources seen in
training (familiar) and 57 from four unseen sources. Dice is the mean per-slide
Dice on the 8 um grid without post-processing, as mean and SD over the three
seeds. A flood is a slide whose extra area is above 10 % of its reference
outline; floods are given per seed.

| Model | Trainable parameters | All 136: Dice | Floods (of 136) | Familiar 79: Dice | Floods (of 79) | Unseen 57: Dice | Floods (of 57) |
|---|---|---|---|---|---|---|---|
| WHOLE1 | 641,410 | 0.9855 +/- 0.0005 | 2, 2, 2 | 0.9865 +/- 0.0001 | 1, 1, 1 | 0.9841 +/- 0.0011 | 1, 1, 1 |
| WHOLE2 | 641,089 | 0.9845 +/- 0.0012 | 2, 3, 2 | 0.9861 +/- 0.0005 | 1, 1, 1 | 0.9822 +/- 0.0027 | 1, 2, 1 |
| WHOLE2A | none added | 0.9854 +/- 0.0011 | 1, 3, 2 | 0.9876 +/- 0.0003 | 0, 1, 1 | 0.9824 +/- 0.0024 | 1, 2, 1 |

For comparison, SCOUT-open (about 1.1 billion parameters, run once) reaches a
mean Dice of 0.9811 on all 136 slides with 5 floods of 136, and a frozen-token
linear probe (385 parameters, the start of WHOLE1's skip) reaches 0.9812 with 3
floods of 136 (first seed). The 136 test slides come from 96 patient or block
case groups; counted by case group, first-seed WHOLE1 is higher than SCOUT-open
in 69 and lower in 27 (mean Dice gain 0.0049, 95 % bootstrap interval over case
groups 0.0027 to 0.0067).

| WHOLE2 Prototypes and alarm | Value |
|---|---|
| Prototypes | 64; a median of 21 are active per test slide in every seed (overall range 8 to 31 across all three seeds) |
| Familiar-flood AUROC of the alarm | 1.0 in every seed (TCGA-VB-A8QN ranked first) |
| All-slide flood AUROC of the alarm | 0.75 +/- 0.10 (0.8022, 0.6391, 0.8097); the absolute-area cut-off lets very large clean slides cross |
| WHOLE2A on TCGA-VB-A8QN | removes 73 to 77 % of WHOLE2's false area in every seed (77.4, 72.8 and 76.1 % of it); extra area 10.60 +/- 1.85 % of the outline, below the flood line in 1 of 3 seeds |

`results/paper_results.json` holds every per-seed value behind these tables,
plus the paper's first-seed baselines (Otsu, CLAM, GrandQC, the linear probe,
SCOUT-open), the case-level statistics, the enclosed-hole analysis, the alarm
against simple rankings, the ablation without the bottleneck and the run times,
each with the table or section it comes from.
`results/per_slide_dice_first_seed.csv` gives the first-seed Dice of every test
slide for WHOLE1, WHOLE2, WHOLE2A, SCOUT-open and the linear probe, so the paired
comparisons can be reproduced. WHOLE2A is a proof of concept: it
was designed while diagnosing the TCGA-VB-A8QN flood, and across all other
slides and the three seeds it lowers Dice by at most 0.0029 on familiar slides
and 0.0033 on unseen slides.

## Shipped weights and paper parity

`weights/` holds the six paper checkpoints (WHOLE1 and WHOLE2, seeds 5122026,
20261207 and 20261208; about 2.5 MB each). WHOLE2A needs no weights of its own:
each WHOLE2 file also carries its seed's alarm calibration (`tau_ood`, `u_cut`)
and WHOLE2A settings (linear token probe, global glass and tissue anchors,
`tau_open`). The first seed's anchors use all tokens of every slide; the other
two use about 128 rows per slide, exactly as each seed was run for the paper
(supplementary Section S6).

`scripts/export_release_weights.py` made these files from the paper's
checkpoints and checked them against the paper's own code; the results are in
`weights/manifest.json` under `parity`. `tests/test_weights_parity.py` repeats
the check on a synthetic token grid in every test run.

Paper inference ran on a GPU with TF32 convolutions, so logits from this
package on a CPU differ from the stored paper logits by small amounts (see
`parity` in the manifest). Tokens made by `whole tokens` follow the paper's
tiling (224-pixel tiles, 112-pixel overlap, Hann blending, L2 normalisation),
but resampling the slide on a CPU instead of a GPU changes pixels by up to one
grey level, so tokens are close to, not bit-identical with, the paper's.

## Slide lists

`splits/` holds the paper's split of the 555 Tissues with Issues slides:
`twi_split.csv` gives every slide's source, stain, split and patient or block
case group, and plain lists give the 339 training, 77 validation, 79 familiar
and 57 unseen test slides, the global WHOLE2A anchor slides of each seed and the
4 HyReCo slides of the blank-fill bleed check. See
[splits/README.md](splits/README.md).

## Evaluate, retrain, calibrate

```bash
whole eval out/ --outlines outlines/ --out scores/   # ASAP XML outlines named <slide>.xml
whole tokens slides/*.svs --out tokens/ --outlines outlines/
whole train --model whole2 --tokens tokens/ --slides splits/train.txt --out runs/whole2/
whole calibrate runs/whole2/epoch_17.pt --tokens tokens/ --val-slides splits/val.txt \
    --anchor-slides splits/anchors_seed5122026.txt --out whole2_calibrated.pt
whole predict slide.svs --model whole2a --checkpoint whole2_calibrated.pt --out out/
```

`whole eval` reports Dice, missed and extra area, floods, the SCOUT pass rules
(missed area at most 2 % of the outline, extra area at most 10 % of the
outline, precision at least 0.9, fragment recall) and a summary per run. Training follows the paper's recipe (crops of
64 x 64 tokens, loss on the central 56 x 56, generalised cross entropy with
q = 0.7, AdamW, 20 epochs); retraining reproduces the recipe, not the paper's
weights bit for bit. Epochs were chosen on the 77 validation slides. For WHOLE1
seed 5122026 the choice also applied the HyReCo bleed cap (paper, Supplementary
S6), which that checkpoint's embedded `training.selection` text does not mention.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q        # CPU only, no network, under 30 s
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence and attribution

The code is under the MIT licence ([LICENSE](LICENSE)). The WHOLE decoder weights in
`weights/` are under CC BY-NC-SA 4.0 ([weights/LICENSE](weights/LICENSE)), since they work
only with the non-commercial kaiko encoder and part of their training data is
non-commercial ([MODEL_LICENSES.md](MODEL_LICENSES.md)).

WHOLE builds on the frozen kaiko ViT-S/8 encoder by kaiko.ai et al., "Towards
Large-Scale Training of Pathology Foundation Models" (2024),
https://github.com/kaiko-ai/towards_large_pathology_fms. The encoder is licensed
under the Kaiko Non-Commercial Public License v1 (May 2024) and is not
redistributed here. **It may not be used for commercial purposes**, and neither
may WHOLE, which cannot run without it. Details: [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Citation

See [CITATION.cff](CITATION.cff).
