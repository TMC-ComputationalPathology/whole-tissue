"""Train WHOLE1 or WHOLE2 on extracted tokens, and calibrate WHOLE2 into WHOLE2A.

Token folder layout (one folder per slide, made with ``whole tokens`` and
``whole.targets.tissue_targets``)::

    <token_root>/<slide_id>/tokens.npy   float16 (rows, columns, 384), unit tokens
    <token_root>/<slide_id>/share.npy    float (rows, columns), tissue share per token

The paper's recipe (``TrainConfig`` defaults):

- frozen kaiko ViT-S/8 tokens at 4 mpp, soft targets = each token's tissue share
  in the 4 um outline raster;
- crops of 64 x 64 tokens with the loss on the central 56 x 56 (a 4-token margin,
  the decoders' reach); 32 random crops per slide per epoch, drawn with
  ``numpy.random.default_rng([seed, epoch])``; batch 32;
- generalised cross entropy with soft targets, q = 0.7 (Zhang and Sabuncu 2018),
  summed over counted tokens and divided by crops x 56 x 56;
- WHOLE2 adds 0.3 x the mean e_ood over counted tokens and 1e-3 x the mean
  projection gate;
- AdamW, learning rate 1e-3, weight decay 1e-4, 500 linear warm-up steps then
  cosine to 0; bfloat16 autocast on CUDA, float32 at inference; 20 epochs, weights
  saved after every epoch.

Both decoders start from a linear token probe (``linear_weight``, ``linear_bias``):
WHOLE1's linear path is set to it and its context head to zero; WHOLE2's
Prototypes start at 64 random valid tokens of the first batch with the probe's
logits. The shipped WHOLE2 checkpoints carry the paper's probe, so
``probe_from_checkpoint`` gives it without extra files.

Retraining reproduces the recipe, not the paper's weights bit for bit: GPU
kernels, data order across library versions and worker scheduling differ.

``calibrate_whole2a`` fits the e_ood alarm and ``tau_open`` on validation token
grids and the global anchors on training grids, and writes a WHOLE2 checkpoint
that ``load_model("whole2a", path=...)`` runs.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from whole.errors import ContractError
from whole.models.whole1 import WHOLE1
from whole.models.whole2 import (
    WHOLE2,
    OpenSetWithdrawal,
    fit_global_anchors,
    fit_ood_calibration,
    fit_tau_open,
    slide_anchor_difference,
)
from whole.weights import build_checkpoint, load_checkpoint, network_from_checkpoint

__all__ = (
    "TokenCrops",
    "TrainConfig",
    "calibrate_whole2a",
    "crop_window",
    "gce_loss",
    "probe_from_checkpoint",
    "reconstruction_loss",
    "sample_crops",
    "train",
)


def gce_loss(
    logits: torch.Tensor,
    share: torch.Tensor,
    valid: torch.Tensor,
    *,
    q: float = 0.7,
    counted: int = 56,
) -> torch.Tensor:
    """Soft-target generalised cross entropy, summed, divided by crops x counted^2.

    For a token with tissue share s and logit z:
    ``s (1 - sigmoid(z)^q) / q + (1 - s) (1 - sigmoid(-z)^q) / q``.
    As q goes to 0 its gradient tends to binary cross entropy's.
    """
    z = logits.float()
    loss = (
        share * (1 - torch.exp(q * functional.logsigmoid(z))) / q
        + (1 - share) * (1 - torch.exp(q * functional.logsigmoid(-z))) / q
    )
    return (loss * valid).sum() / (valid.shape[0] * counted * counted)


def reconstruction_loss(e_ood: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean e_ood over counted tokens."""
    v = valid.float()
    return (e_ood.float() * v).sum() / v.sum().clamp(min=1.0)


def crop_window(
    *,
    tokens: np.ndarray,
    share: np.ndarray,
    row: int,
    column: int,
    crop: int = 64,
    margin: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one (tokens, share, counted) crop whose counted window starts at (row, column).

    The crop is ``crop`` tokens square starting ``margin`` tokens above and left
    of (row, column); tokens outside the slide are zero and never counted, and
    the ``margin``-wide border of the crop is never counted.
    """
    rows, columns = tokens.shape[:2]
    dim = tokens.shape[2]
    x = np.zeros((crop, crop, dim), np.float16)
    y = np.zeros((crop, crop), np.float32)
    v = np.zeros((crop, crop), bool)
    r0, c0 = row - margin, column - margin
    ra, rb = max(0, r0), min(rows, r0 + crop)
    ca, cb = max(0, c0), min(columns, c0 + crop)
    x[ra - r0 : rb - r0, ca - c0 : cb - c0] = tokens[ra:rb, ca:cb]
    y[ra - r0 : rb - r0, ca - c0 : cb - c0] = share[ra:rb, ca:cb]
    v[ra - r0 : rb - r0, ca - c0 : cb - c0] = True
    v[:margin] = False
    v[-margin:] = False
    v[:, :margin] = False
    v[:, -margin:] = False
    return x, y, v


def sample_crops(
    *,
    names: Sequence[str],
    shapes: dict[str, tuple[int, int]],
    rng: np.random.Generator,
    per_slide: int,
    counted: int = 56,
) -> list[tuple[str, int, int]]:
    """Draw ``per_slide`` counted-window starts per slide, uniformly over the slide."""
    out = []
    for name in names:
        rows, columns = shapes[name]
        rr = rng.integers(0, max(0, rows - counted) + 1, per_slide)
        cc = rng.integers(0, max(0, columns - counted) + 1, per_slide)
        out += [(name, int(i), int(j)) for i, j in zip(rr, cc, strict=True)]
    return out


class TokenCrops(torch.utils.data.Dataset):
    """Crops from a token folder (module layout), read through memory maps."""

    def __init__(
        self,
        *,
        token_root: str | Path,
        specs: Sequence[tuple[str, int, int]],
        crop: int = 64,
        margin: int = 4,
    ) -> None:
        """Keep the crop list; slides open lazily in each worker."""
        self.root, self.specs = Path(token_root), list(specs)
        self.crop, self.margin = crop, margin
        self._open: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        """Number of crops."""
        return len(self.specs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        """Return (tokens (crop, crop, 384) float16, share, counted) tensors."""
        name, row, column = self.specs[index]
        if name not in self._open:
            folder = self.root / name
            self._open[name] = (
                np.load(folder / "tokens.npy", mmap_mode="r"),
                np.load(folder / "share.npy", mmap_mode="r"),
            )
        tokens, share = self._open[name]
        x, y, v = crop_window(
            tokens=tokens,
            share=share,
            row=row,
            column=column,
            crop=self.crop,
            margin=self.margin,
        )
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(v)


@dataclass
class TrainConfig:
    """One training run (module docstring gives the paper's values)."""

    model: str
    token_root: str
    train_slides: list[str]
    out_dir: str
    linear_weight: list[float] = field(repr=False, default_factory=list)
    linear_bias: float = 0.0
    seed: int = 5122026
    epochs: int = 20
    crops_per_slide: int = 32
    batch_size: int = 32
    crop: int = 64
    margin: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    gce_q: float = 0.7
    beta: float = 0.3
    gate_l1: float = 1e-3
    workers: int = 8
    device: str = "auto"

    def check(self) -> None:
        """Refuse an unknown model, an empty slide list or a probe of the wrong size.

        Raises:
            ContractError: as described.
        """
        if self.model not in ("whole1", "whole2"):
            raise ContractError("model must be 'whole1' or 'whole2'.")
        if not self.train_slides:
            raise ContractError("train_slides must name at least one slide.")
        if len(self.linear_weight) != 384:
            raise ContractError("linear_weight must hold 384 values (the probe).")


def probe_from_checkpoint(path: str | Path) -> tuple[np.ndarray, float]:
    """Return the linear token probe (w, b) stored in a WHOLE2 release checkpoint.

    Raises:
        ContractError: when the checkpoint carries no probe.
    """
    checkpoint = load_checkpoint(path)
    entry = checkpoint.get("whole2a")
    if not entry:
        raise ContractError(f"{Path(path).name} carries no linear token probe.")
    weight = entry["anchor_w"]
    weight = weight.numpy() if torch.is_tensor(weight) else np.asarray(weight)
    return weight.astype(np.float32), float(entry["anchor_b"])


def _schedule(total: int, warmup: int) -> Any:
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    return factor


def _encoder_record() -> dict[str, Any]:
    from whole.encoders.kaiko import KAIKO_VITS8, PAPER_WEIGHTS_SHA256

    return {
        "name": KAIKO_VITS8.name,
        "arch": KAIKO_VITS8.arch,
        "hub": f"{KAIKO_VITS8.hub_repo}:{KAIKO_VITS8.hub_entry}",
        "paper_weights_sha256": PAPER_WEIGHTS_SHA256,
        "mpp": 4.0,
        "tile": 224,
        "overlap": 112,
        "token_um": 32.0,
        "blend": "hann",
    }


def train(config: TrainConfig) -> list[Path]:
    """Run one training (module docstring); return the saved epoch checkpoints.

    Raises:
        ContractError: for a bad config, or ``out_dir`` already holding checkpoints.
    """
    config.check()
    out = Path(config.out_dir)
    if any(out.glob("epoch_*.pt")):
        raise ContractError(f"{out} already holds checkpoints; runs are kept.")
    out.mkdir(parents=True, exist_ok=True)
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(config.token_root)
    names = sorted(config.train_slides)
    shapes = {}
    for name in names:
        tokens = np.load(root / name / "tokens.npy", mmap_mode="r")
        share = np.load(root / name / "share.npy", mmap_mode="r")
        if share.shape != tokens.shape[:2]:
            raise ContractError(
                f"{name}: share {share.shape} != tokens {tokens.shape}."
            )
        shapes[name] = tokens.shape[:2]
    counted = config.crop - 2 * config.margin
    order = []
    for epoch in range(config.epochs):
        rng = np.random.default_rng([config.seed, epoch])
        specs = sample_crops(
            names=names,
            shapes=shapes,
            rng=rng,
            per_slide=config.crops_per_slide,
            counted=counted,
        )
        order += [specs[i] for i in rng.permutation(len(specs))]
    steps_per_epoch = max(1, len(names) * config.crops_per_slide // config.batch_size)
    total = steps_per_epoch * config.epochs
    warmup = min(config.warmup_steps, max(1, total // 10))
    loader = torch.utils.data.DataLoader(
        TokenCrops(
            token_root=root, specs=order, crop=config.crop, margin=config.margin
        ),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=device.startswith("cuda"),
    )
    torch.manual_seed(config.seed)
    probe = np.asarray(config.linear_weight, np.float32)
    if config.model == "whole1":
        model: torch.nn.Module = WHOLE1(
            linear_weight=probe, linear_bias=config.linear_bias
        )
        arch = {"dim": 384, "width": 128, "blocks": 4}
    else:
        model = WHOLE2()
        arch = {
            "dim": 384,
            "width": 128,
            "sub_dim": 32,
            "blocks": 4,
            "prototypes": 64,
            "temperature": 0.2,
            "token_anchor": 0.2,
        }
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _schedule(total, warmup))
    use_bf16 = device.startswith("cuda")
    log, recent, saved = [], [], []
    started = time.perf_counter()
    batches = iter(loader)
    for step in range(total):
        x, y, v = next(batches)
        x = x.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
        y, v = y.to(device, non_blocking=True), v.to(device, non_blocking=True)
        if config.model == "whole2" and step == 0:
            model.init_prototypes_from_batch(
                x,
                v,
                linear_weight=probe,
                linear_bias=config.linear_bias,
                seed=config.seed,
            )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(x)
        loss = gce_loss(out.logits, y, v, q=config.gce_q, counted=counted)
        if config.model == "whole2":
            loss = (
                loss
                + config.beta * reconstruction_loss(out.e_ood, v)
                + config.gate_l1 * model.gate_values().mean()
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        recent.append(float(loss.item()))
        if (step + 1) % 50 == 0:
            print(
                f"step {step + 1}/{total}, loss {np.mean(recent[-50:]):.5f}, "
                f"lr {scheduler.get_last_lr()[0]:.2e}",
                file=sys.stderr,
            )
        if (step + 1) % steps_per_epoch == 0:
            epoch = (step + 1) // steps_per_epoch
            checkpoint = build_checkpoint(
                model=config.model,
                seed=config.seed,
                epoch=epoch,
                config=arch,
                state_dict=model.state_dict(),
                training={
                    k: v
                    for k, v in asdict(config).items()
                    if k
                    not in ("linear_weight", "token_root", "out_dir", "train_slides")
                }
                | {"train_slides": len(names), "steps": step + 1},
                encoder=_encoder_record(),
            )
            path = out / f"epoch_{epoch:02d}.pt"
            torch.save(checkpoint, path)
            saved.append(path)
            log.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(recent[-steps_per_epoch:])), 6),
                    "minutes": round((time.perf_counter() - started) / 60, 2),
                }
            )
            (out / "train_log.json").write_text(json.dumps(log, indent=1))
    return saved


def calibrate_whole2a(
    *,
    checkpoint: str | Path,
    val_grids: dict[str, Any],
    train_grids: Sequence[Any],
    linear_weight: np.ndarray,
    linear_bias: float,
    out_path: str | Path,
    device: str = "cpu",
    sampling: str = "all_tokens",
) -> dict[str, Any]:
    """Add the e_ood alarm and WHOLE2A settings to a WHOLE2 checkpoint.

    ``val_grids`` maps validation slide ids to token grids; ``train_grids`` are
    training token grids for the global anchors (the paper used about 20 evenly
    spaced training slides). The paper's rules: ``tau_ood`` = 99.5th percentile
    of every 16th validation e_ood, ``u_cut`` = second-largest validation area,
    ``tau_open`` = 99th percentile of every 4th ``e_loc`` with logit > 0 and
    ``d_loc > 0``. Returns the fitted values.

    Raises:
        ContractError: for a WHOLE1 checkpoint or an existing ``out_path``.
    """
    from whole.inference import ChunkedHaloPredictor

    out_path = Path(out_path)
    if out_path.exists():
        raise ContractError(f"{out_path} exists; checkpoints are never overwritten.")
    source = load_checkpoint(checkpoint)
    if source["model"] != "whole2":
        raise ContractError("Only a WHOLE2 checkpoint can be calibrated into WHOLE2A.")
    network = network_from_checkpoint(source).to(device)
    predictor = ChunkedHaloPredictor(model=network, device=device)
    glass, tissue = fit_global_anchors(
        grids=train_grids,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        device=device,
    )
    withdrawal = OpenSetWithdrawal(
        anchor_w=np.asarray(linear_weight, np.float32),
        anchor_b=float(linear_bias),
        global_glass=glass,
        global_tissue=tissue,
        tau_open=0.0,
        sampling=sampling,
    )
    logits, e_ood, s_diff = {}, {}, {}
    for name, grid in val_grids.items():
        prediction = predictor.predict(tokens=grid)
        logits[name], e_ood[name] = prediction.logits, prediction.e_ood
        s_diff[name] = slide_anchor_difference(
            tokens=grid, withdrawal=withdrawal, device=device
        ).s_diff
    calibration = fit_ood_calibration(e_ood_by_slide=e_ood)
    tau_open = fit_tau_open(
        logits_by_slide=logits, e_ood_by_slide=e_ood, s_diff_by_slide=s_diff
    )
    whole2a = (
        {
            "anchor_w": torch.from_numpy(np.asarray(linear_weight, np.float32)),
            "anchor_b": float(linear_bias),
            "global_glass": torch.from_numpy(glass),
            "global_tissue": torch.from_numpy(tissue),
        }
        | {k: v for k, v in withdrawal.to_dict().items()}
        | {"tau_open": tau_open}
    )
    result = build_checkpoint(
        model="whole2",
        seed=source["seed"],
        epoch=source["epoch"],
        config=source["config"],
        state_dict=source["state_dict"],
        training=source["training"],
        encoder=source["encoder"],
        calibration=calibration.to_dict(),
        whole2a=whole2a,
    )
    torch.save(result, out_path)
    return {"calibration": calibration.to_dict(), "tau_open": tau_open}
