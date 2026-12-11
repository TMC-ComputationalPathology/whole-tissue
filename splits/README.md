# Slide lists

The split used in the paper, for the 555 slides of the public Tissues with Issues
(TwI) release (Polejowska et al., 2025), plus the 4 HyReCo slides used for the
blank-fill bleed check. Slide ids are TwI's own file names without extension.

| File | Slides | Content |
|---|---|---|
| `twi_split.csv` | 555 | every TwI slide: `slide_id`, `source`, `stain`, `split`, `case_group` |
| `train.txt` | 339 | training slides, in the order the paper's code read them (sorted) |
| `val.txt` | 77 | validation slides (epoch choice, alarm and WHOLE2A calibration) |
| `test_familiar.txt` | 79 | test slides from the five training sources |
| `test_unseen.txt` | 57 | test slides from the four unseen sources |
| `anchors_seed5122026.txt` | 20 | every 17th slide of `train.txt`: global WHOLE2A anchors, seed 5122026 |
| `anchors_seed20261207_20261208.txt` | 22 | every 16th slide of `train.txt`: global anchors, seeds 20261207 and 20261208 |
| `hyreco_bleed.txt` | 4 | HyReCo slides with wide artificial background fill |

`split` takes five values: `train`, `train_excluded`, `val`, `test_familiar` and
`test_unseen`. The 3 `train_excluded` slides belong to the training split (342
slides) but were not used in training, because their outlines are mispaired.

`case_group` is the patient or tissue block a slide comes from: TwI's case group,
except that the 21 NADT-Prostate slides are grouped by patient (`nadt_1001`, 18
slides; `nadt_1026`, 3 slides). No case group appears in two splits. The 136 test
slides form 96 case groups (58 familiar, 38 unseen; at most 18 slides in one
group); the paper's case-level statistics use these groups as the unit.

Slides (case groups) per source and split, as in supplementary Table S1:

| Source | Training | Validation | Familiar test | Unseen test |
|---|---|---|---|---|
| ACROBAT | 143 (72) | 28 (14) | 28 (14) | |
| TCGA | 106 (103) | 32 (32) | 32 (32) | |
| MONKEY | 41 (27) | 6 (6) | 8 (6) | |
| DLBCL-Morphology | 30 (5) | 6 (1) | 6 (1) | |
| MSKCC | 22 (22) | 5 (5) | 5 (5) | |
| Most Wiedzy | | | | 32 (32) |
| NADT-Prostate | | | | 21 (2) |
| HISTAI | | | | 3 (3) |
| Human Protein Atlas | | | | 1 (1) |
| Total | 342 (229) | 77 (58) | 79 (58) | 57 (38) |

The lists plug into the command line, for example
`whole train --slides splits/train.txt` and
`whole calibrate --val-slides splits/val.txt --anchor-slides splits/anchors_seed5122026.txt`
(add `--sampling row_subsampled` with the other anchor list to follow seeds
20261207 and 20261208). `tests/test_splits.py` checks every count above.
