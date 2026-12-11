# Model licences

WHOLE has two parts with different licences. Read both before you use it.

## 1. The frozen encoder: kaiko ViT-S/8 (not included, non-commercial)

| Field | Value |
|---|---|
| Model | kaiko ViT-S/8 (`vits8`, timm `vit_small_patch8_224`, 21.7 million parameters) |
| Authors | kaiko.ai et al., "Towards Large-Scale Training of Pathology Foundation Models" (2024) |
| Source | https://github.com/kaiko-ai/towards_large_pathology_fms (torch.hub entry `vits8`) |
| Licence | **Kaiko Non-Commercial Public License, Version 1 (May 2024)**, licensor Kaiko B.V. |
| Licence text | https://github.com/kaiko-ai/towards_large_pathology_fms/blob/main/LICENSE |
| Shipped here | **No.** This repository never contains, copies or redistributes the encoder weights. |

The licence grants rights for non-commercial purposes only. Its definition of
"Licensed Material" includes trained models, so it covers the encoder weights.

How WHOLE gets the encoder:

- by default, `torch.hub.load("kaiko-ai/towards_large_pathology_fms", "vits8")`
  downloads it from the kaiko repository the first time you run `whole predict`
  or `whole tokens`; by doing so you accept the kaiko licence;
- or `--encoder-weights <file>` loads a timm state dict you obtained yourself
  under that licence. WHOLE records the file's SHA-256 in each QC report and says
  whether it matches the weights used in the paper (SHA-256
  `364ab134b021a1ef3e99e6abf8100e33e66e5d86e4df08d1708ebd65d0401250`).

**Warning:** WHOLE cannot run without this encoder. Any use of WHOLE is therefore
bound by the kaiko licence, which rules out commercial use. If you need
commercial use, ask Kaiko B.V. for a licence first. This file is not legal advice.

## 2. The WHOLE decoders (included, CC BY-NC-SA 4.0)

| File | Model | Seed | Licence |
|---|---|---|---|
| `weights/whole1_kaiko_vits8_seed5122026.pt` | WHOLE1 | 5122026 (default) | CC BY-NC-SA 4.0 |
| `weights/whole1_kaiko_vits8_seed20261207.pt` | WHOLE1 | 20261207 | CC BY-NC-SA 4.0 |
| `weights/whole1_kaiko_vits8_seed20261208.pt` | WHOLE1 | 20261208 | CC BY-NC-SA 4.0 |
| `weights/whole2_kaiko_vits8_seed5122026.pt` | WHOLE2 and WHOLE2A | 5122026 (default) | CC BY-NC-SA 4.0 |
| `weights/whole2_kaiko_vits8_seed20261207.pt` | WHOLE2 and WHOLE2A | 20261207 | CC BY-NC-SA 4.0 |
| `weights/whole2_kaiko_vits8_seed20261208.pt` | WHOLE2 and WHOLE2A | 20261208 | CC BY-NC-SA 4.0 |

We trained these decoders ourselves (641,410 parameters for WHOLE1, 641,089 for
WHOLE2; about 2.5 MB each) on token grids from the frozen encoder above. We
release them under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International licence (CC BY-NC-SA 4.0, notice in `weights/LICENSE`, legal code at
https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode). The code stays under
the MIT licence in `LICENSE`. Two reasons for the non-commercial licence: the
decoders work only with the non-commercial kaiko encoder, and 71 of the 339
training slides come from non-commercial sources (41 MONKEY slides, CC BY-NC-SA
4.0, and 30 DLBCL-Morphology slides, CC BY-NC 4.0). The SHA-256 of
each file is in `weights/SHA256SUMS` and `weights/manifest.json`; `whole
list-models --verify` checks them.

The decoders were trained on the public Tissues with Issues outlines. Section S6
of the paper's supplementary material lists each dataset's licence.
