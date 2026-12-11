"""Whole-slide prediction from a token grid, and the 8 um mask drawn from it.

``ChunkedHaloPredictor`` runs a decoder over blocks of ``rows`` token rows with
``halo`` extra rows on each side. When the decoder's reach (half its receptive
field, 4 tokens for WHOLE1 and WHOLE2) is at most ``halo``, every kept row equals
a single pass over the whole grid. Tokens are read as float16 and the decoder
runs in float32. TF32 matrix and convolution maths stays off unless
``allow_tf32=True``: torch's global precision settings are set for the pass and
restored after it, even when the pass fails.

``upsample_logits_to_mask`` draws the 8 um mask from 32 um logits: bilinear
upsampling by 8 (half-pixel centres) to 4 um, positive logits, then each 2 x 2
block with at least half its pixels positive.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from whole.errors import ContractError

__all__ = (
    "ChunkedHaloPredictor",
    "GridPrediction",
    "active_prototypes",
    "tf32_disabled",
    "upsample_logits_to_mask",
)


def _precision_settings() -> tuple[Any, ...]:
    """Torch's per-backend fp32 precision settings, newest API first."""
    b = torch.backends
    settings = []
    for owner in (b.cuda.matmul, b.cudnn.conv, b.cudnn.rnn):
        if hasattr(owner, "fp32_precision"):
            settings.append(owner)
    return tuple(settings)


@contextmanager
def tf32_disabled(*, allow: bool = False) -> Iterator[None]:
    """Set CUDA matmul and cuDNN precision for a block, then restore it.

    torch 2.9 and newer expose ``fp32_precision`` ("tf32" or "ieee") per
    backend; older versions expose ``allow_tf32`` flags. Whichever exists is
    saved, set to ``allow``, and restored after the block.
    """
    settings = _precision_settings()
    if settings:
        before = tuple(s.fp32_precision for s in settings)
        for s in settings:
            s.fp32_precision = "tf32" if allow else "ieee"
        try:
            yield
        finally:
            for s, value in zip(settings, before, strict=True):
                s.fp32_precision = value
        return
    b = torch.backends
    flags = (b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32)
    b.cuda.matmul.allow_tf32 = allow
    b.cudnn.allow_tf32 = allow
    try:
        yield
    finally:
        b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32 = flags


@dataclass(frozen=True, eq=False)
class GridPrediction:
    """Float32 logits (rows, columns); e_ood and the uint8 Prototype map when given."""

    logits: np.ndarray
    e_ood: np.ndarray | None = None
    prototype_id: np.ndarray | None = None


class ChunkedHaloPredictor:
    """Predict a whole token grid in row blocks with an exact halo.

    ``model`` returns a ``DecoderOutput``; ``rows`` is the block height; ``halo``
    the extra rows read above and below (default and minimum: the decoder's
    ``reach``); ``device`` runs the decoder; ``allow_tf32`` lets CUDA matrix
    products and convolutions use TF32 (off by default).
    """

    def __init__(
        self,
        *,
        model: Any,
        rows: int = 192,
        halo: int | None = None,
        device: str = "cpu",
        allow_tf32: bool = False,
    ) -> None:
        """Check the block plan against the decoder's reach.

        Raises:
            ContractError: for a non-positive ``rows``, a negative ``halo``, or a
                ``halo`` below the decoder's reach.
        """
        reach = getattr(model, "reach", None)
        halo = reach if halo is None else halo
        if type(rows) is not int or rows < 1:
            raise ContractError("rows must be a positive int.")
        if type(halo) is not int or halo < 0:
            raise ContractError("halo must be a non-negative int.")
        if reach is not None and halo < reach:
            raise ContractError(
                f"halo {halo} is below the decoder's reach {reach}; blocks would "
                "differ from one pass."
            )
        self.model, self.rows, self.halo = model, rows, halo
        self.device, self.allow_tf32 = device, bool(allow_tf32)

    def predict(self, *, tokens: Any) -> GridPrediction:
        """Return the prediction of every token of ``tokens`` (rows, columns, 384).

        Raises:
            ContractError: for a grid that is not 3-D, or Prototype indices outside
                0 to 255 (they would not fit the uint8 map).
        """
        if len(tokens.shape) != 3:
            raise ContractError("tokens must be rows by columns by features.")
        rows, columns = int(tokens.shape[0]), int(tokens.shape[1])
        logits = np.empty((rows, columns), np.float32)
        e_ood: np.ndarray | None = None
        prototype_id: np.ndarray | None = None
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode(), tf32_disabled(allow=self.allow_tf32):
                for start in range(0, rows, self.rows):
                    low = max(0, start - self.halo)
                    high = min(rows, start + self.rows + self.halo)
                    block = np.array(tokens[low:high], dtype=np.float16, copy=True)
                    x = (
                        torch.from_numpy(block)
                        .to(self.device)
                        .permute(2, 0, 1)[None]
                        .float()
                    )
                    out = self.model(x)
                    kept = min(self.rows, rows - start)
                    keep = slice(start - low, start - low + kept)
                    logits[start : start + kept] = out.logits[0, keep].cpu().numpy()
                    if out.e_ood is not None:
                        if e_ood is None:
                            e_ood = np.empty((rows, columns), np.float32)
                        e_ood[start : start + kept] = out.e_ood[0, keep].cpu().numpy()
                    if out.prototype_id is not None:
                        ids = out.prototype_id[0, keep]
                        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) > 255):
                            raise ContractError(
                                "Prototype indices must lie in 0 to 255."
                            )
                        if prototype_id is None:
                            prototype_id = np.empty((rows, columns), np.uint8)
                        prototype_id[start : start + kept] = (
                            ids.cpu().numpy().astype(np.uint8)
                        )
        finally:
            self.model.train(was_training)
        return GridPrediction(logits=logits, e_ood=e_ood, prototype_id=prototype_id)


def upsample_logits_to_mask(
    *, logits: np.ndarray, factor: int = 8, block: int = 2
) -> np.ndarray:
    """Return the boolean mask at ``factor / block`` times the token grid.

    Bilinear upsampling by ``factor`` with half-pixel centres, ``> 0``, then each
    ``block``-square mean ``>= 0.5``; a ragged edge row or column is dropped.

    Raises:
        ContractError: for a factor or block that is not a positive int.
    """
    if type(factor) is not int or type(block) is not int or factor < 1 or block < 1:
        raise ContractError("factor and block must be positive ints.")
    z = torch.from_numpy(np.ascontiguousarray(logits, np.float32))[None, None]
    fine = (
        functional.interpolate(
            z, scale_factor=factor, mode="bilinear", align_corners=False
        )[0, 0].numpy()
        > 0
    )
    height, width = fine.shape[0] // block, fine.shape[1] // block
    return (
        fine[: height * block, : width * block]
        .reshape(height, block, width, block)
        .mean((1, 3))
        >= 0.5
    )


def active_prototypes(
    *, prototype_id: np.ndarray, prototypes: int = 64, min_share: float = 0.005
) -> int:
    """Count Prototypes that win at least ``min_share`` of a slide's tokens."""
    ids = np.asarray(prototype_id).ravel()
    if not ids.size:
        return 0
    counts = np.bincount(ids, minlength=prototypes)
    return int((counts >= min_share * ids.size).sum())
