"""Dense kaiko ViT-S/8 tokens of a whole slide: 4 mpp, 224 px tiles, 112 px overlap.

The token grid follows the paper's token store exactly in geometry:

1. The slide's extent at 4 mpp is its level-0 size times level-0 mpp / 4, rounded
   to the nearest pixel (halves away from zero) on the exact decimal values.
2. Tiles of 224 x 224 pixels start every 112 pixels at 0, 112, 224, ... while the
   start lies inside the extent; tiles reaching past the slide are padded white.
3. Each tile gives 28 x 28 tokens (8 pixels = 32 um each). Each tile's tokens are
   made unit length, weighted by the Hann window ``sin^2(pi (i + 0.5) / 28)`` in
   each direction (never exactly zero; with half overlap the shifted windows sum
   to one), summed into the grid, divided by the summed weights, made unit length
   again and stored as float16.
4. The grid keeps the tokens wholly on the slide: extent // 8 in each direction.

Pixels are read through OpenSlide from the coarsest pyramid level whose mpp is
at or below 4 and resampled with Pillow's bicubic filter (support-scaled,
antialiased) over the exact level box, with ``reducing_gap`` off. The paper's
store used the same level-box geometry with an equivalent bicubic kernel on the
GPU (within one grey level), and the encoder in bfloat16 on CUDA, so tokens made
here match the paper's closely but not bit for bit.

Rows are blended in a band of 28 token rows, so memory holds the float16 grid
and one band, not a float32 copy of the whole slide.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from whole.errors import ContractError, MissingDependency

__all__ = (
    "MPP",
    "OVERLAP",
    "TILE",
    "TOKEN_UM",
    "HannTokenBlender",
    "SlideReader",
    "TokenGrid",
    "blend_tokens",
    "extract_tokens",
    "hann_weights",
    "target_extent",
    "tile_starts",
)

MPP = 4.0  # definition: the paper's token resolution
TILE = 224  # definition: kaiko ViT-S/8 input size
OVERLAP = 112  # definition: half the tile, so the Hann windows sum to one
PATCH = 8  # definition: ViT-S/8 patch
TOKEN_UM = MPP * PATCH  # derived: 4 mpp x 8 px = 32 um


def target_extent(*, count: int, base_mpp: float, target_mpp: float) -> int:
    """Return ``count`` level-0 pixels at ``target_mpp``, rounded halves away from 0.

    The two mpp values are read as their shortest decimal spelling, so the
    rounding is decided on exact fractions, not binary floats.
    """
    value = (
        Fraction(count)
        * Fraction(repr(float(base_mpp)))
        / Fraction(repr(float(target_mpp)))
    )
    return max(1, math.floor(value + Fraction(1, 2)))


def tile_starts(*, extent: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Return the tile starts 0, step, 2 step, ... below ``extent`` (step = tile - overlap).

    Raises:
        ContractError: for a non-positive extent or step.
    """
    step = tile - overlap
    if extent < 1 or step < 1:
        raise ContractError("extent must be positive and overlap below the tile.")
    return list(range(0, extent, step))


def hann_weights(side: int) -> np.ndarray:
    """Return the (side, side, 1) float32 Hann weights of one tile's tokens."""
    w1 = np.sin(np.pi * (np.arange(side) + 0.5) / side) ** 2
    return np.outer(w1, w1).astype(np.float32)[..., None]


@dataclass(frozen=True, eq=False)
class TokenGrid:
    """A slide's float16 unit tokens (rows, columns, 384) and how they were made."""

    tokens: np.ndarray
    mpp: float
    tile: int
    overlap: int
    patch: int
    extent: tuple[int, int]
    slide_mpp: tuple[float, float] | None = None

    @property
    def token_um(self) -> float:
        """Token side in micrometres (32)."""
        return self.mpp * self.patch

    def describe(self) -> dict[str, Any]:
        """Return the grid's geometry for a QC record."""
        return {
            "shape": list(self.tokens.shape),
            "mpp": self.mpp,
            "tile": self.tile,
            "overlap": self.overlap,
            "token_um": self.token_um,
            "extent_px": list(self.extent),
            "blend": "hann",
            "l2_normalized": True,
        }


class HannTokenBlender:
    """Blend tile tokens into a grid one band of tile rows at a time (rule 3).

    Tiles must arrive in tile-row order (all tiles of one start row before the
    next); within a row any order works. ``rows`` and ``columns`` are the kept
    grid (extent // patch).
    """

    def __init__(
        self, *, rows: int, columns: int, dim: int, side: int, total_columns: int
    ) -> None:
        """Allocate the float16 grid and one float32 band of ``side`` token rows."""
        self.rows, self.columns, self.dim, self.side = rows, columns, dim, side
        self.grid = np.empty((rows, columns, dim), np.float16)
        self._weights = hann_weights(side)
        self._total = np.zeros((side, total_columns, dim), np.float32)
        self._weight = np.zeros((side, total_columns, 1), np.float32)
        self._base = 0
        self._done = 0

    def _flush_below(self, row: int) -> None:
        """Finish token rows below ``row`` (no later tile reaches them)."""
        end = min(row, self.rows)
        if end > self._done:
            a, b = self._done - self._base, end - self._base
            means = self._total[a:b, : self.columns] / self._weight[a:b, : self.columns]
            norms = np.clip(np.linalg.norm(means, axis=-1, keepdims=True), 1e-6, None)
            self.grid[self._done : end] = (means / norms).astype(np.float16)
            self._done = end
        shift = row - self._base
        if shift > 0:
            keep = max(0, self.side - shift)
            self._total[:keep] = self._total[shift : shift + keep]
            self._weight[:keep] = self._weight[shift : shift + keep]
            self._total[keep:] = 0
            self._weight[keep:] = 0
            self._base = row

    def add(self, *, row: int, column: int, tokens: np.ndarray) -> None:
        """Add one tile's unit tokens (side, side, dim) at token (row, column)."""
        if row < self._base:
            raise ContractError("Tiles must arrive in tile-row order.")
        if row > self._base:
            self._flush_below(row)
        c = slice(column, column + self.side)
        self._total[:, c] += tokens * self._weights
        self._weight[:, c] += self._weights

    def finish(self) -> np.ndarray:
        """Finish every remaining row and return the grid."""
        self._flush_below(self.rows)
        return self.grid


def blend_tokens(
    *,
    read_tile: Callable[[int, int], np.ndarray],
    extent: tuple[int, int],
    encoder: Any,
    tile: int = TILE,
    overlap: int = OVERLAP,
    batch_size: int = 16,
    workers: int = 4,
    progress: bool = False,
) -> np.ndarray:
    """Return the float16 token grid of an image read tile by tile (rules 2 to 4).

    ``read_tile(x, y)`` returns the uint8 (tile, tile, 3) pixels whose top-left
    corner is (x, y) in the target grid, white past the image. ``encoder`` maps a
    uint8 batch (B, tile, tile, 3) to tokens (B, side, side, dim) and has
    ``patch`` and ``dim``.

    Raises:
        ContractError: when the tile is not a whole number of patches.
    """
    patch, dim = int(encoder.patch), int(encoder.dim)
    if tile % patch or overlap % patch:
        raise ContractError(f"tile and overlap must be multiples of {patch}.")
    height, width = extent
    ys, xs = (
        tile_starts(extent=height, tile=tile, overlap=overlap),
        tile_starts(extent=width, tile=tile, overlap=overlap),
    )
    side = tile // patch
    blender = HannTokenBlender(
        rows=height // patch,
        columns=width // patch,
        dim=dim,
        side=side,
        total_columns=(xs[-1] + tile) // patch,
    )
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for k, y in enumerate(ys):
            images = list(pool.map(lambda x, y=y: read_tile(x, y), xs))
            for start in range(0, len(xs), batch_size):
                batch = np.stack(images[start : start + batch_size])
                with torch.inference_mode():
                    tokens = encoder(torch.from_numpy(batch))
                    tokens = torch.nn.functional.normalize(tokens.float(), dim=-1)
                for x, t in zip(
                    xs[start : start + batch_size], tokens.cpu().numpy(), strict=True
                ):
                    blender.add(row=y // patch, column=x // patch, tokens=t)
            if progress:
                print(f"tokens: tile row {k + 1} of {len(ys)}", file=sys.stderr)
    return blender.finish()


class SlideReader:
    """Read a whole-slide image through OpenSlide at a target mpp (module text).

    ``mpp`` overrides the slide's level-0 (mpp_x, mpp_y) when the file does not
    record it.

    Raises:
        MissingDependency: when openslide-python is not installed.
        ContractError: when the file is missing or unreadable, or the slide records
            no mpp and none is given.
    """

    def __init__(self, path: str | Path, *, mpp: tuple[float, float] | None = None):
        """Open the slide and read its level-0 mpp."""
        try:
            import openslide
        except ImportError as error:  # pragma: no cover - depends on the system
            raise MissingDependency(
                "Reading slides needs openslide-python and openslide-bin."
            ) from error
        self.path = Path(path)
        if not self.path.is_file():
            raise ContractError(f"slide not found: {self.path}")
        try:
            self._slide = openslide.OpenSlide(str(self.path))
        except openslide.OpenSlideError as error:
            raise ContractError(
                f"{self.path.name}: OpenSlide cannot read this file ({error})."
            ) from error
        props = self._slide.properties
        if mpp is None:
            try:
                mpp = (float(props["openslide.mpp-x"]), float(props["openslide.mpp-y"]))
            except (KeyError, ValueError) as error:
                self._slide.close()
                raise ContractError(
                    f"{self.path.name} records no mpp; pass --slide-mpp X Y."
                ) from error
        self.mpp_x, self.mpp_y = float(mpp[0]), float(mpp[1])
        self.width, self.height = self._slide.dimensions

    def __enter__(self) -> SlideReader:
        """Return the open reader."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the slide."""
        self.close()

    def close(self) -> None:
        """Close the slide."""
        self._slide.close()

    def extent(self, mpp: float = MPP) -> tuple[int, int]:
        """Return the slide's (height, width) in pixels at ``mpp`` (rule 1)."""
        return (
            target_extent(count=self.height, base_mpp=self.mpp_y, target_mpp=mpp),
            target_extent(count=self.width, base_mpp=self.mpp_x, target_mpp=mpp),
        )

    def level_for(self, mpp: float) -> int:
        """Return the coarsest level whose mpp is at or below ``mpp`` on both axes.

        Raises:
            ContractError: when ``mpp`` is finer than level 0 (no upsampling).
        """
        if mpp < min(self.mpp_x, self.mpp_y) * (1 - 1e-9):
            raise ContractError(f"{mpp} mpp is finer than the slide's level 0.")
        best = 0
        for level, down in enumerate(self._slide.level_downsamples):
            if max(self.mpp_x, self.mpp_y) * down <= mpp * (1 + 1e-9):
                best = level
        return best

    def read_region(
        self, *, x: int, y: int, width: int, height: int, mpp: float = MPP
    ) -> np.ndarray:
        """Return target-grid pixels [x, x + width) x [y, y + height) at ``mpp``.

        The level box is read with a margin wide enough for the bicubic support,
        composited on white where the slide has no pixels, and resampled.
        """
        from PIL import Image

        level = self.level_for(mpp)
        down = float(self._slide.level_downsamples[level])
        sx, sy = mpp / self.mpp_x / down, mpp / self.mpp_y / down
        lx0, ly0 = x * sx, y * sy
        lx1, ly1 = (x + width) * sx, (y + height) * sy
        margin = math.ceil(2 * max(sx, sy)) + 1
        rx0, ry0 = math.floor(lx0) - margin, math.floor(ly0) - margin
        rx1, ry1 = math.ceil(lx1) + margin, math.ceil(ly1) + margin
        rgba = self._slide.read_region(
            (round(rx0 * down), round(ry0 * down)), level, (rx1 - rx0, ry1 - ry0)
        )
        arr = np.asarray(rgba, dtype=np.float32)
        alpha = arr[..., 3:4] / 255.0
        rgb = np.clip(arr[..., :3] * alpha + 255.0 * (1.0 - alpha) + 0.5, 0, 255)
        image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
        out = image.resize(
            (width, height),
            resample=Image.Resampling.BICUBIC,
            box=(lx0 - rx0, ly0 - ry0, lx1 - rx0, ly1 - ry0),
            reducing_gap=None,
        )
        return np.asarray(out, dtype=np.uint8)

    def read_tile(
        self, x: int, y: int, size: int = TILE, mpp: float = MPP
    ) -> np.ndarray:
        """Return one square tile of the target grid (white past the slide)."""
        return self.read_region(x=x, y=y, width=size, height=size, mpp=mpp)

    def thumbnail(self, mpp: float = 8.0, max_side: int = 12000) -> np.ndarray:
        """Return the whole slide at ``mpp`` (or coarser, so no side exceeds max_side)."""
        height, width = self.extent(mpp)
        scale = max(1.0, max(height, width) / max_side)
        size = (max(1, round(width / scale)), max(1, round(height / scale)))
        image = self._slide.get_thumbnail(size).convert("RGB")
        if image.size != size:
            image = image.resize(size)
        return np.asarray(image, dtype=np.uint8)

    def describe(self) -> dict[str, Any]:
        """Return the slide's identity and geometry for a QC record."""
        return {
            "name": self.path.name,
            "mpp_x": self.mpp_x,
            "mpp_y": self.mpp_y,
            "width": self.width,
            "height": self.height,
            "levels": len(self._slide.level_downsamples),
        }


def extract_tokens(
    *,
    reader: SlideReader,
    encoder: Any,
    mpp: float = MPP,
    tile: int = TILE,
    overlap: int = OVERLAP,
    batch_size: int = 16,
    workers: int = 4,
    progress: bool = False,
) -> TokenGrid:
    """Return a slide's Hann-blended unit token grid (module docstring)."""
    extent = reader.extent(mpp)
    grid = blend_tokens(
        read_tile=lambda x, y: reader.read_tile(x, y, tile, mpp),
        extent=extent,
        encoder=encoder,
        tile=tile,
        overlap=overlap,
        batch_size=batch_size,
        workers=workers,
        progress=progress,
    )
    return TokenGrid(
        tokens=grid,
        mpp=mpp,
        tile=tile,
        overlap=overlap,
        patch=int(encoder.patch),
        extent=extent,
        slide_mpp=(reader.mpp_x, reader.mpp_y),
    )


def iter_rows(tokens: np.ndarray, rows: int) -> Iterator[np.ndarray]:
    """Yield blocks of ``rows`` token rows (for writers that stream a grid)."""
    for start in range(0, tokens.shape[0], rows):
        yield tokens[start : start + rows]
