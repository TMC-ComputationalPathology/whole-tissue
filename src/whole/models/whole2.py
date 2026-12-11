"""WHOLE2, the Prototype-based sparse decoder, and WHOLE2A, its open-set glass withdrawal.

WHOLE2 (641,089 parameters with the defaults)
---------------------------------------------
A 32-channel gated projection of each frozen token feeds the same context trunk as
WHOLE1 (4 residual 3 x 3 blocks, receptive field 288 um), giving a unit context
vector ``h_hat`` (128-d) per token. Each token is routed to K = 64 learned
Prototypes, each a pair (context vector ``P_h``, token vector ``P_t``):

    sim     = 0.8 * (h_hat . P_h) + 0.2 * (x_hat . P_t)        (x_hat = unit token)
    alpha   = sparsemax(sim / 0.20)                            (most weights exactly 0)
    logit   = alpha . w + b                                    (one logit per Prototype)
    x_rec   = unit(alpha . P_t)
    e_ood   = max(0, 1 - x_hat . x_rec)                        (384-d off-manifold error)

``e_ood`` is the built-in alarm: a token far from every Prototype's token vector
reconstructs badly. ``prototype_id`` is the argmax of ``alpha``.

WHOLE2A (zero retraining)
-------------------------
At inference, each slide gets two unsupervised anchors from a frozen linear token
probe ``z3 = x_hat . w3 + b3`` (``anchor_w``, ``anchor_b``): the glass anchor
``mu_G`` from tokens with ``z3 < 0`` and the tissue anchor ``mu_T`` from tokens with
``z3 >= max(median(z3 | z3 > 0), 2)``, each shrunk toward a global training anchor
with the weight of ``m0 = 100`` tokens and made unit length. Then

    s_diff = x_hat . (mu_G - mu_T)                   (sG - sT: closer to glass than tissue)
    e_loc  = mean of e_ood over 9 x 9 tokens         (288 um)
    d_loc  = mean of s_diff over 3 x 3 tokens
    g      = sigmoid((e_loc - tau_open) / s_open)
    logit' = logit - kappa * g * max(d_loc, 0)

The penalty only lowers logits, only where the token is off-manifold
(``e_loc > tau_open``) and closer to this slide's glass than to its tissue
(``sG > sT``); clean glass, pale fat and tissue-like unseen stains are untouched.
``tau_open`` is the 99th percentile of ``e_loc`` over validation tokens with
``logit > 0`` and ``d_loc > 0``; ``s_open = 0.015`` and ``kappa = 80`` were set by
hand while diagnosing the familiar-source flood TCGA-VB-A8QN, after the test slides
had been opened (the paper's limitations say so).

Two estimators of the slide anchors exist, and each released checkpoint records
the one its ``tau_open`` was calibrated with: ``"all_tokens"`` uses every token of
the slide (seed 5122026); ``"row_subsampled"`` uses every ``max(1, rows // 128)``-th
token row, with the shrinkage weight divided by that step (seeds 20261207 and
20261208). Both are reproduced exactly here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional

from whole.errors import ContractError
from whole.models.common import (
    TOKEN_DIM,
    ChannelLayerNorm,
    DecoderOutput,
    sparsemax,
)

__all__ = (
    "ANCHOR_SAMPLINGS",
    "WHOLE2",
    "WHOLE2A",
    "OodCalibration",
    "OpenSetWithdrawal",
    "SlideAnchors",
    "apply_open_set_withdrawal",
    "fit_global_anchors",
    "fit_ood_calibration",
    "fit_tau_open",
    "slide_anchor_difference",
)

ANCHOR_SAMPLINGS = ("all_tokens", "row_subsampled")
TOKEN_AREA_MM2 = 0.032**2  # definition: one 32 um token


class WHOLE2(nn.Module):
    """Prototype sparse decoder: tokens (B, 384, H, W) to logits, e_ood, Prototypes.

    Defaults are the paper's: 32-d gated projection, width 128, 4 blocks, K = 64
    Prototypes, sparsemax temperature 0.20, token anchor share 0.2. Layers and
    parameters are created in a fixed order so a seeded build draws the same
    initial weights as the paper's training run.
    """

    reach = 4  # derived: four 3 x 3 convolutions after 1 x 1 layers

    def __init__(
        self,
        *,
        dim: int = TOKEN_DIM,
        width: int = 128,
        sub_dim: int = 32,
        blocks: int = 4,
        prototypes: int = 64,
        temperature: float = 0.20,
        token_anchor: float = 0.2,
    ) -> None:
        """Build the layers; see the module docstring for the computation."""
        super().__init__()
        if prototypes > 256:
            raise ContractError("At most 256 Prototypes fit the uint8 Prototype map.")
        self.dim, self.width, self.sub_dim = dim, width, sub_dim
        self.prototypes, self.temperature = prototypes, float(temperature)
        self.token_anchor = float(token_anchor)
        self.reach = blocks
        self.sub_proj = nn.Conv2d(dim, sub_dim, 1)
        self.sub_gate = nn.Parameter(torch.ones(sub_dim))
        self.stem_lift = nn.Sequential(
            ChannelLayerNorm(sub_dim), nn.GELU(), nn.Conv2d(sub_dim, width, 1)
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    ChannelLayerNorm(width),
                    nn.GELU(),
                    nn.Conv2d(width, width, 3, padding=1),
                )
                for _ in range(blocks)
            ]
        )
        self.norm = ChannelLayerNorm(width)
        self.prototypes_context = nn.Parameter(
            functional.normalize(torch.randn(prototypes, width), dim=1)
        )
        self.prototypes_token = nn.Parameter(
            functional.normalize(torch.randn(prototypes, dim), dim=1)
        )
        self.prototype_logits = nn.Parameter(torch.zeros(prototypes))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def gate_values(self) -> torch.Tensor:
        """Return the 32 projection gates, sigmoid of ``sub_gate``, in float32."""
        return torch.sigmoid(self.sub_gate.float())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the unit context vector ``h_hat`` (B, width, H, W) of each token."""
        s = self.sub_proj(x) * torch.sigmoid(self.sub_gate).view(1, -1, 1, 1)
        h = self.stem_lift(s)
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return functional.normalize(h.float(), dim=1, eps=1e-6)

    def forward(self, x: torch.Tensor, *, return_alpha: bool = False) -> DecoderOutput:
        """Return logits, e_ood and prototype_id (B, H, W); alpha when asked."""
        h_hat = self.encode(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            ph = functional.normalize(self.prototypes_context.float(), dim=1, eps=1e-6)
            pt = functional.normalize(self.prototypes_token.float(), dim=1, eps=1e-6)
            h_bhwc = h_hat.permute(0, 2, 3, 1)
            x_bhwc = functional.normalize(
                x.float().permute(0, 2, 3, 1), dim=-1, eps=1e-6
            )
            sim = (1.0 - self.token_anchor) * torch.matmul(
                h_bhwc, ph.t()
            ) + self.token_anchor * torch.matmul(x_bhwc, pt.t())
            alpha = sparsemax(sim / self.temperature, dim=-1)
            logits = torch.matmul(alpha, self.prototype_logits.float()) + (
                self.logit_bias.float()
            )
            x_rec = functional.normalize(torch.matmul(alpha, pt), dim=-1, eps=1e-6)
            e_ood = (1.0 - (x_bhwc * x_rec).sum(dim=-1)).clamp(min=0.0)
            return DecoderOutput(
                logits=logits,
                e_ood=e_ood,
                prototype_id=alpha.argmax(dim=-1),
                alpha=alpha if return_alpha else None,
            )

    @torch.no_grad()
    def init_prototypes_from_batch(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        *,
        linear_weight: np.ndarray,
        linear_bias: float,
        seed: int,
    ) -> None:
        """Start the Prototypes at K random valid tokens of a first training batch.

        Each Prototype's context and token vectors are a sampled token's ``h_hat``
        and unit token; its logit starts at the linear probe's logit for that
        token, clamped to [-4, 4] (definition, as in the paper's runs).
        """
        was_training = self.training
        self.eval()
        h = self.encode(x)
        mask = valid.bool()
        valid_h = h.permute(0, 2, 3, 1)[mask]
        valid_x = x.permute(0, 2, 3, 1)[mask].float()
        generator = torch.Generator(device=valid_h.device).manual_seed(seed)
        pick = torch.randperm(
            valid_h.shape[0], generator=generator, device=valid_h.device
        )[: self.prototypes]
        self.prototypes_context.copy_(functional.normalize(valid_h[pick], dim=1))
        self.prototypes_token.copy_(functional.normalize(valid_x[pick], dim=1))
        weight = torch.from_numpy(np.asarray(linear_weight, np.float32)).to(
            valid_x.device
        )
        self.prototype_logits.copy_(
            (valid_x[pick] @ weight + float(linear_bias)).clamp(-4.0, 4.0)
        )
        self.logit_bias.zero_()
        if was_training:
            self.train()


@dataclass(frozen=True, eq=False)
class OodCalibration:
    """The e_ood alarm: a token threshold and a slide-level area cut.

    A slide's ``U`` is the area (mm2) of tokens with ``e_ood > tau_ood``; it is
    flagged when ``U > u_cut_mm2``. Both were fitted on the validation slides.
    """

    tau_ood: float
    u_cut_mm2: float
    percentile: float = 99.5
    subsample: int = 16
    max_flagged: int = 1
    token_area_mm2: float = TOKEN_AREA_MM2

    def area_mm2(self, e_ood: np.ndarray) -> float:
        """Return the area (mm2) of tokens above ``tau_ood``."""
        return float((np.asarray(e_ood) > self.tau_ood).sum() * self.token_area_mm2)

    def flag(self, e_ood: np.ndarray) -> dict[str, Any]:
        """Return ``{"u_mm2", "u_cut_mm2", "tau_ood", "flagged"}`` for one slide."""
        u = self.area_mm2(e_ood)
        return {
            "u_mm2": round(u, 3),
            "u_cut_mm2": self.u_cut_mm2,
            "tau_ood": self.tau_ood,
            "flagged": bool(u > self.u_cut_mm2),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the calibration as plain JSON values."""
        return {
            "tau_ood": self.tau_ood,
            "u_cut_mm2": self.u_cut_mm2,
            "percentile": self.percentile,
            "subsample": self.subsample,
            "max_flagged": self.max_flagged,
            "token_area_mm2": self.token_area_mm2,
        }


def fit_ood_calibration(
    *,
    e_ood_by_slide: Mapping[str, np.ndarray],
    percentile: float = 99.5,
    subsample: int = 16,
    max_flagged: int = 1,
) -> OodCalibration:
    """Fit ``tau_ood`` and ``u_cut_mm2`` on validation slides (the paper's rule).

    ``tau_ood`` is the ``percentile`` of every ``subsample``-th token's e_ood of
    every slide, pooled; ``u_cut_mm2`` is the ``max_flagged + 1``-th largest slide
    area above it, so at most ``max_flagged`` validation slides are flagged.

    Raises:
        ContractError: for an empty mapping.
    """
    if not e_ood_by_slide:
        raise ContractError("e_ood_by_slide must name at least one slide.")
    sample = np.concatenate(
        [np.asarray(e).ravel()[::subsample] for e in e_ood_by_slide.values()]
    )
    tau = float(np.percentile(sample, percentile))
    areas = sorted(
        (
            float((np.asarray(e) > tau).sum() * TOKEN_AREA_MM2)
            for e in e_ood_by_slide.values()
        ),
        reverse=True,
    )
    cut = areas[max_flagged] if len(areas) > max_flagged else areas[-1]
    return OodCalibration(
        tau_ood=tau,
        u_cut_mm2=cut,
        percentile=percentile,
        subsample=subsample,
        max_flagged=max_flagged,
    )


@dataclass(frozen=True, eq=False)
class OpenSetWithdrawal:
    """Everything WHOLE2A needs besides WHOLE2 itself (see the module docstring).

    ``anchor_w`` (384, float32) and ``anchor_b`` are the frozen linear token probe;
    ``global_glass`` and ``global_tissue`` (384, float64) the training anchors the
    slide anchors shrink toward.
    """

    anchor_w: np.ndarray
    anchor_b: float
    global_glass: np.ndarray
    global_tissue: np.ndarray
    tau_open: float
    s_open: float = 0.015
    kappa: float = 80.0
    e_window: int = 9
    d_window: int = 3
    shrinkage_tokens: float = 100.0
    tissue_quantile: float = 0.5
    tissue_floor: float = 2.0
    min_positive_tokens: int = 50
    sampling: str = "all_tokens"
    target_rows: int = 128
    chunk_rows: int = 256
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the sampling name and vector shapes."""
        if self.sampling not in ANCHOR_SAMPLINGS:
            raise ContractError(f"sampling must be one of {ANCHOR_SAMPLINGS}.")
        for name in ("anchor_w", "global_glass", "global_tissue"):
            if np.asarray(getattr(self, name)).shape != (TOKEN_DIM,):
                raise ContractError(f"{name} must hold {TOKEN_DIM} values.")

    def to_dict(self) -> dict[str, Any]:
        """Return the scalar settings as plain JSON values (vectors left out)."""
        return {
            "tau_open": self.tau_open,
            "s_open": self.s_open,
            "kappa": self.kappa,
            "e_window": self.e_window,
            "d_window": self.d_window,
            "shrinkage_tokens": self.shrinkage_tokens,
            "tissue_quantile": self.tissue_quantile,
            "tissue_floor": self.tissue_floor,
            "sampling": self.sampling,
            "target_rows": self.target_rows,
        }


@dataclass(frozen=True, eq=False)
class SlideAnchors:
    """One slide's ``s_diff = sG - sT`` map and the token counts behind its anchors."""

    s_diff: np.ndarray
    glass_tokens: int
    tissue_tokens: int
    tissue_threshold: float
    row_step: int


def _unit_rows(block: np.ndarray, device: str) -> torch.Tensor:
    """Float32 unit tokens of a float16 block of rows."""
    x = torch.from_numpy(np.array(block, np.float16, copy=True)).to(device).float()
    return functional.normalize(x, dim=-1, eps=1e-6)


def slide_anchor_difference(
    *, tokens: Any, withdrawal: OpenSetWithdrawal, device: str = "cpu"
) -> SlideAnchors:
    """Return ``s_diff`` (rows, columns, float32) from a slide's own unlabelled tokens.

    ``tokens`` is the slide's token grid (rows, columns, 384), any array that
    slices like NumPy. The anchors use ``withdrawal.sampling`` (module docstring).
    """
    a = withdrawal
    rows = int(tokens.shape[0])
    w3 = torch.from_numpy(np.asarray(a.anchor_w, np.float32)).to(device)
    b3 = float(a.anchor_b)
    mu_g_global = torch.from_numpy(np.asarray(a.global_glass, np.float64)).to(device)
    mu_t_global = torch.from_numpy(np.asarray(a.global_tissue, np.float64)).to(device)
    sum_g = torch.zeros(TOKEN_DIM, device=device, dtype=torch.float64)
    sum_t = torch.zeros(TOKEN_DIM, device=device, dtype=torch.float64)
    with torch.inference_mode():
        if a.sampling == "all_tokens":
            row_step, n_g, n_t, chunks = 1, 0, 0, []
            for start in range(0, rows, a.chunk_rows):
                x = _unit_rows(tokens[start : start + a.chunk_rows], device)
                z3 = x @ w3 + b3
                chunks.append(z3.cpu().numpy())
                glass = z3 < 0
                if glass.any():
                    sum_g += x[glass].double().sum(0)
                    n_g += int(glass.sum())
            z3_all = np.concatenate(chunks, axis=0)
            positive = z3_all[z3_all > 0]
            threshold = (
                max(
                    float(np.percentile(positive, 100 * a.tissue_quantile)),
                    a.tissue_floor,
                )
                if positive.size >= a.min_positive_tokens
                else 0.0
            )
            for start in range(0, rows, a.chunk_rows):
                tissue = torch.from_numpy(
                    z3_all[start : start + a.chunk_rows] >= threshold
                ).to(device)
                if tissue.any():
                    x = _unit_rows(tokens[start : start + a.chunk_rows], device)
                    sum_t += x[tissue].double().sum(0)
                    n_t += int(tissue.sum())
            weight = a.shrinkage_tokens
        else:
            row_step = max(1, rows // a.target_rows)
            xs = _unit_rows(tokens[::row_step], device)
            z3 = xs @ w3 + b3
            glass = z3 < 0
            if glass.any():
                sum_g = xs[glass].double().sum(0)
            positive = z3[z3 > 0]
            if positive.numel() >= a.min_positive_tokens:
                threshold = max(
                    float(torch.quantile(positive.float(), a.tissue_quantile)),
                    a.tissue_floor,
                )
                tissue = z3 >= threshold
            else:
                threshold = 0.0
                tissue = z3 > 0
            if tissue.any():
                sum_t = xs[tissue].double().sum(0)
            n_g, n_t = int(glass.sum()), int(tissue.sum())
            weight = max(1.0, a.shrinkage_tokens / row_step)
        mu_g = functional.normalize(
            (sum_g + weight * mu_g_global).float(), dim=0, eps=1e-6
        )
        mu_t = functional.normalize(
            (sum_t + weight * mu_t_global).float(), dim=0, eps=1e-6
        )
        direction = mu_g - mu_t
        s_diff = np.empty((rows, int(tokens.shape[1])), np.float32)
        for start in range(0, rows, a.chunk_rows):
            x = _unit_rows(tokens[start : start + a.chunk_rows], device)
            s_diff[start : start + a.chunk_rows] = (x @ direction).cpu().numpy()
    return SlideAnchors(
        s_diff=s_diff,
        glass_tokens=n_g,
        tissue_tokens=n_t,
        tissue_threshold=float(threshold),
        row_step=row_step,
    )


def apply_open_set_withdrawal(
    *,
    logits: np.ndarray,
    e_ood: np.ndarray,
    s_diff: np.ndarray,
    withdrawal: OpenSetWithdrawal,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (WHOLE2A logits, penalty), both float32 (rows, columns).

    Raises:
        ContractError: when the three maps differ in shape.
    """
    if not (np.shape(logits) == np.shape(e_ood) == np.shape(s_diff)):
        raise ContractError("logits, e_ood and s_diff must share one shape.")
    a = withdrawal
    e_loc = ndimage.uniform_filter(e_ood, size=a.e_window, mode="nearest")
    d_loc = ndimage.uniform_filter(s_diff, size=a.d_window, mode="nearest")
    g = 1.0 / (1.0 + np.exp(-np.clip((e_loc - a.tau_open) / a.s_open, -30.0, 30.0)))
    penalty = (a.kappa * g * np.maximum(d_loc, 0.0)).astype(np.float32)
    return (logits - penalty).astype(np.float32), penalty


def fit_tau_open(
    *,
    logits_by_slide: Mapping[str, np.ndarray],
    e_ood_by_slide: Mapping[str, np.ndarray],
    s_diff_by_slide: Mapping[str, np.ndarray],
    percentile: float = 99.0,
    subsample: int = 4,
    e_window: int = 9,
    d_window: int = 3,
) -> float:
    """Fit ``tau_open`` on validation slides (the paper's rule).

    The ``percentile`` of every ``subsample``-th ``e_loc`` value over tokens with
    a positive WHOLE2 logit and ``d_loc > 0``, pooled over slides.

    Raises:
        ContractError: when no validation token qualifies.
    """
    pooled = []
    for name, logits in logits_by_slide.items():
        e_loc = ndimage.uniform_filter(
            e_ood_by_slide[name], size=e_window, mode="nearest"
        )
        d_loc = ndimage.uniform_filter(
            s_diff_by_slide[name], size=d_window, mode="nearest"
        )
        keep = (logits > 0) & (d_loc > 0)
        if keep.any():
            pooled.append(e_loc[keep].ravel()[::subsample])
    if not pooled:
        raise ContractError("No validation token has logit > 0 and d_loc > 0.")
    return float(np.percentile(np.concatenate(pooled), percentile))


def fit_global_anchors(
    *,
    grids: Iterable[Any],
    linear_weight: np.ndarray,
    linear_bias: float,
    step: int = 4,
    tissue_floor: float = 2.0,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Return the global (glass, tissue) anchors (384, float64) from training grids.

    Every ``step``-th token of every ``step``-th row of each grid is made unit
    length; tokens with probe logit below 0 add to the glass sum, above
    ``tissue_floor`` to the tissue sum; each sum is made unit length.
    """
    w3 = torch.from_numpy(np.asarray(linear_weight, np.float32)).to(device)
    b3 = float(linear_bias)
    sum_g = torch.zeros(TOKEN_DIM, device=device, dtype=torch.float64)
    sum_t = torch.zeros(TOKEN_DIM, device=device, dtype=torch.float64)
    with torch.inference_mode():
        for grid in grids:
            block = np.array(grid[::step, ::step], np.float16, copy=True)
            x = functional.normalize(
                torch.from_numpy(block).to(device).float(), dim=-1, eps=1e-6
            )
            z3 = x @ w3 + b3
            if (z3 < 0).any():
                sum_g += x[z3 < 0].double().sum(0)
            if (z3 > tissue_floor).any():
                sum_t += x[z3 > tissue_floor].double().sum(0)
    glass = functional.normalize(sum_g, dim=0, eps=1e-6)
    tissue = functional.normalize(sum_t, dim=0, eps=1e-6)
    return glass.cpu().numpy(), tissue.cpu().numpy()


class WHOLE2A:
    """WHOLE2 with open-set glass withdrawal: a decoder, its alarm and its anchors.

    ``model`` is a WHOLE2 network, ``withdrawal`` the WHOLE2A settings and
    ``calibration`` the e_ood alarm (both fitted on validation slides).
    """

    def __init__(
        self,
        *,
        model: WHOLE2,
        withdrawal: OpenSetWithdrawal,
        calibration: OodCalibration | None = None,
    ) -> None:
        """Hold the three parts; nothing is computed until ``withdraw``."""
        self.model, self.withdrawal, self.calibration = model, withdrawal, calibration

    def withdraw(
        self,
        *,
        tokens: Any,
        logits: np.ndarray,
        e_ood: np.ndarray,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, SlideAnchors]:
        """Return (WHOLE2A logits, penalty, slide anchors) for WHOLE2 outputs."""
        anchors = slide_anchor_difference(
            tokens=tokens, withdrawal=self.withdrawal, device=device
        )
        z_open, penalty = apply_open_set_withdrawal(
            logits=logits,
            e_ood=e_ood,
            s_diff=anchors.s_diff,
            withdrawal=self.withdrawal,
        )
        return z_open, penalty, anchors
