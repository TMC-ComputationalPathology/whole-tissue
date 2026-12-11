"""WHOLE1: the plain spatial context decoder on frozen kaiko ViT-S/8 tokens.

Architecture (641,410 parameters with the defaults):

    logit = linear(x) + head(LN(h))
    h     = stem(x), then 4 times h = h + conv3x3(GELU(LN(h)))

``linear`` is a 1 x 1 convolution 384 to 1 (the linear token path, started at a
linear probe's weights in training), ``stem`` a 1 x 1 convolution 384 to 128 and
``head`` a 1 x 1 convolution 128 to 1 (started at zero, so training begins at the
linear probe exactly). LN is LayerNorm over channels per token. Four 3 x 3 blocks
give a receptive field of 9 x 9 tokens (288 um), so ``reach`` is 4 tokens.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from whole.models.common import TOKEN_DIM, ChannelLayerNorm, DecoderOutput

__all__ = ("WHOLE1",)


class WHOLE1(nn.Module):
    """Plain spatial context decoder: token grid (B, 384, H, W) to logits (B, H, W).

    ``linear_weight`` (384 floats) and ``linear_bias`` start the linear path at a
    linear probe and zero the context head, as in training; leave them out to
    build a network for ``load_state_dict``. Layers are created in a fixed order
    so a seeded build draws the same initial weights as the paper's training run.
    """

    reach = 4  # derived: four 3 x 3 convolutions, (9 - 1) / 2 tokens

    def __init__(
        self,
        *,
        dim: int = TOKEN_DIM,
        width: int = 128,
        blocks: int = 4,
        linear_weight: Sequence[float] | np.ndarray | torch.Tensor | None = None,
        linear_bias: float = 0.0,
    ) -> None:
        """Build the layers; see the class docstring for the two start options."""
        super().__init__()
        self.dim, self.width = dim, width
        self.lin = nn.Conv2d(dim, 1, 1)
        self.stem = nn.Conv2d(dim, width, 1)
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
        self.head = nn.Conv2d(width, 1, 1)
        self.reach = blocks
        if linear_weight is not None:
            weight = torch.as_tensor(np.asarray(linear_weight, np.float32))
            with torch.no_grad():
                self.lin.weight.copy_(weight.view(1, dim, 1, 1))
                self.lin.bias.fill_(float(linear_bias))
                self.head.weight.zero_()
                self.head.bias.zero_()

    def forward(self, x: torch.Tensor) -> DecoderOutput:
        """Return the tissue logit of every token of ``x`` (B, 384, H, W)."""
        h = self.stem(x)
        for block in self.blocks:
            h = h + block(h)
        logits = self.lin(x)[:, 0] + self.head(self.norm(h))[:, 0]
        return DecoderOutput(logits=logits)
