"""The frozen kaiko.ai ViT-S/8 encoder, loaded at run time and never redistributed.

The encoder weights belong to kaiko.ai and carry the Kaiko Non-Commercial Public
License (Version 1, May 2024). WHOLE ships no encoder weights. Two routes load it:

- ``source="torch-hub"`` (default): ``torch.hub.load("kaiko-ai/towards_large_
  pathology_fms", "vits8", trust_repo=True)``, which builds timm
  ``vit_small_patch8_224`` with ``dynamic_img_size=True`` and downloads the
  original authors' release weights;
- ``weights=PATH``: a local timm state dict for ``vit_small_patch8_224`` (for
  example the timm port ``1aurent/vit_small_patch8_224.kaiko_ai_towards_large_
  pathology_fms`` saved with ``torch.save``), loaded strictly. Its SHA-256 is
  recorded; the paper's tokens were made from the file whose SHA-256 is
  ``PAPER_WEIGHTS_SHA256``.

``KaikoTokenEncoder`` maps uint8 tiles (batch, height, width, 3) to patch tokens
(batch, height / 8, width / 8, 384) in float32, class token dropped. Pixels are
scaled to [0, 1] and normalised with mean 0.5 and standard deviation 0.5 per
channel. The paper ran the encoder in bfloat16 on CUDA.

Reference: Aben et al. 2024, "Towards Large-Scale Training of Pathology
Foundation Models", arXiv:2404.15217.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from whole.errors import ContractError, MissingDependency

__all__ = (
    "KAIKO_VITS8",
    "PAPER_WEIGHTS_SHA256",
    "KaikoSpec",
    "KaikoTokenEncoder",
    "load_kaiko_encoder",
)

# SHA-256 of the timm state dict the paper's token store was made from (converted
# bit for bit from model.safetensors at commit 1bf661f8 of the timm port).
PAPER_WEIGHTS_SHA256 = (
    "364ab134b021a1ef3e99e6abf8100e33e66e5d86e4df08d1708ebd65d0401250"
)


@dataclass(frozen=True)
class KaikoSpec:
    """One kaiko network: timm architecture, hub entry, patch, width, scaling."""

    name: str
    arch: str
    hub_repo: str
    hub_entry: str
    patch: int
    dim: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


KAIKO_VITS8 = KaikoSpec(
    name="kaiko ViT-S/8",
    arch="vit_small_patch8_224",
    hub_repo="kaiko-ai/towards_large_pathology_fms",
    hub_entry="vits8",
    patch=8,
    dim=384,
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class KaikoTokenEncoder:
    """Map uint8 tiles (B, H, W, 3) to patch tokens (B, H / 8, W / 8, 384), float32.

    ``network`` is a timm vision transformer with ``forward_features`` and
    ``num_prefix_tokens``; ``source`` records where its weights came from.
    """

    def __init__(
        self,
        *,
        network: Any,
        spec: KaikoSpec = KAIKO_VITS8,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        source: str = "Not reported",
        weights_sha256: str | None = None,
    ) -> None:
        """Hold the network on ``device`` in ``dtype``; nothing runs until called."""
        self.network, self.spec, self.device, self.dtype = network, spec, device, dtype
        self.source, self.weights_sha256 = source, weights_sha256
        self._mean = torch.tensor(spec.mean, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(spec.std, device=device).view(1, 3, 1, 1)

    @property
    def patch(self) -> int:
        """Pixels per token side (8)."""
        return self.spec.patch

    @property
    def dim(self) -> int:
        """Token width (384)."""
        return self.spec.dim

    def describe(self) -> dict[str, Any]:
        """Return the encoder's provenance for a QC record."""
        return {
            "name": self.spec.name,
            "arch": self.spec.arch,
            "source": self.source,
            "weights_sha256": self.weights_sha256,
            "matches_paper_weights": (
                None
                if self.weights_sha256 is None
                else self.weights_sha256 == PAPER_WEIGHTS_SHA256
            ),
            "dtype": str(self.dtype).removeprefix("torch."),
            "device": str(self.device),
        }

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Encode one batch of tiles; see the class docstring.

        Raises:
            ContractError: for tiles that are not uint8 batch by height by width by
                3, or whose sides are not whole patches.
        """
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ContractError("Tiles must be batch by height by width by 3.")
        if images.dtype != torch.uint8:
            raise ContractError(f"Tiles must be uint8, not {images.dtype}.")
        height, width = int(images.shape[1]), int(images.shape[2])
        if height % self.patch or width % self.patch:
            raise ContractError(f"Tile sides must be multiples of {self.patch}.")
        x = images.to(self.device).permute(0, 3, 1, 2).float().div(255)
        x = ((x - self._mean) / self._std).to(self.dtype)
        with torch.inference_mode():
            tokens = self.network.forward_features(x)
        tokens = tokens[:, self.network.num_prefix_tokens :].float()
        return tokens.reshape(
            tokens.shape[0], height // self.patch, width // self.patch, self.dim
        )


def _check_network(network: Any, spec: KaikoSpec) -> None:
    """Refuse a network that is not a ViT with the spec's patch and width."""
    patch = getattr(getattr(network, "patch_embed", None), "patch_size", None)
    patch = patch[0] if isinstance(patch, tuple | list) else patch
    width = getattr(network, "num_features", None) or getattr(
        network, "embed_dim", None
    )
    if patch != spec.patch or width != spec.dim:
        raise ContractError(
            f"The encoder must be a ViT with {spec.patch}-pixel patches and "
            f"{spec.dim} features; got patch {patch} and {width} features."
        )


def resolve_dtype(*, dtype: str, device: str) -> torch.dtype:
    """Return the encoder's torch dtype: "auto" is bfloat16 on CUDA, else float32.

    Raises:
        ContractError: for a dtype other than auto, float32 or bfloat16.
    """
    if dtype == "auto":
        return torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    if dtype not in ("float32", "bfloat16"):
        raise ContractError("encoder dtype must be auto, float32 or bfloat16.")
    return getattr(torch, dtype)


def load_kaiko_encoder(
    *,
    weights: str | Path | None = None,
    source: str = "torch-hub",
    device: str = "cpu",
    dtype: str = "auto",
    spec: KaikoSpec = KAIKO_VITS8,
) -> KaikoTokenEncoder:
    """Build the frozen kaiko ViT-S/8 encoder (see the module docstring).

    ``weights`` is a local timm state dict; without it ``source="torch-hub"``
    downloads the original authors' weights through ``torch.hub`` (network
    needed once; torch caches them). ``dtype`` is "auto", "float32" or
    "bfloat16".

    Raises:
        ContractError: for an unknown source, a missing weights file, or a
            network with the wrong patch or width.
        MissingDependency: when timm is not installed.
    """
    torch_dtype = resolve_dtype(dtype=dtype, device=device)
    try:
        import timm
    except ImportError as error:
        raise MissingDependency(
            "The kaiko encoder needs timm (pip install timm)."
        ) from error
    if weights is not None:
        path = Path(weights)
        if not path.is_file():
            raise ContractError(f"Encoder weights {path} do not exist.")
        network = timm.create_model(
            spec.arch, pretrained=False, num_classes=0, dynamic_img_size=True
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        network.load_state_dict(state, strict=True)
        origin, digest = f"local file {path.name}", sha256_file(path)
    elif source == "torch-hub":
        network = torch.hub.load(spec.hub_repo, spec.hub_entry, trust_repo=True)
        origin, digest = f"torch.hub {spec.hub_repo}:{spec.hub_entry}", None
    else:
        raise ContractError("source must be 'torch-hub' when no weights file is given.")
    _check_network(network, spec)
    network = network.eval().to(device, dtype=torch_dtype)
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return KaikoTokenEncoder(
        network=network,
        spec=spec,
        device=device,
        dtype=torch_dtype,
        source=origin,
        weights_sha256=digest,
    )
