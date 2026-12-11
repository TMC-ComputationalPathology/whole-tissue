"""Pieces both WHOLE decoders share: per-token LayerNorm, sparsemax, the output record.

Every decoder maps a token grid (batch, 384, rows, columns) of frozen kaiko ViT-S/8
tokens (32 um each at 4 mpp) to one tissue logit per token. Normalisation is per
token (LayerNorm over channels, Ba et al. 2016), never over the grid, so a token's
output does not depend on the crop or chunk it was computed in; chunked inference
with a halo of ``reach`` rows equals one pass over the whole grid.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

__all__ = ("TOKEN_DIM", "ChannelLayerNorm", "DecoderOutput", "sparsemax")

TOKEN_DIM = 384  # definition: kaiko ViT-S/8 embedding width


class DecoderOutput(NamedTuple):
    """One decoder pass: logits (batch, rows, columns) and optional extras.

    ``e_ood`` is the 384-d off-manifold reconstruction error, ``prototype_id`` the
    index of each token's strongest Prototype and ``alpha`` the sparse Prototype
    weights (batch, rows, columns, K); each is None for a decoder without them.
    """

    logits: torch.Tensor
    e_ood: torch.Tensor | None = None
    prototype_id: torch.Tensor | None = None
    alpha: torch.Tensor | None = None


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channels of each token of a (batch, C, rows, columns) map."""

    def __init__(self, channels: int) -> None:
        """Hold one ``nn.LayerNorm(channels)`` (its state keys are ``ln.*``)."""
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise each token over its channels; the shape is unchanged."""
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Return the sparsemax of ``logits`` along ``dim`` (Martins and Astudillo 2016).

    Sparsemax is the Euclidean projection onto the probability simplex: weights
    are non-negative, sum to one, and most are exactly zero. Computed in float32.
    """
    z = logits.float()
    z = z - z.max(dim=dim, keepdim=True).values
    zs = torch.sort(z, dim=dim, descending=True).values
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    view = [1] * z.ndim
    view[dim] = -1
    k = k.view(view)
    cssv = torch.cumsum(zs, dim=dim) - 1.0
    cond = (zs - cssv / k) > 0
    k_z = cond.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = torch.gather(cssv, dim, k_z - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)
