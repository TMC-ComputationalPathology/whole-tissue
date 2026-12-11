"""Tissue references from an ASAP XML outline: soft token shares and a binary raster.

Rule:

1. ``read_asap_outline``: every annotation with at least 3 points is a polygon
   through its points in ``Order``; the outline is the union of the tissue
   polygons minus the union of the ``hole`` polygons, made valid, polygonal parts
   only, in level-0 pixels. Every group other than ``hole`` counts as tissue.
2. ``outline_polygons_um``: scaled by the slide's level-0 (mpp_x, mpp_y) to
   micrometres; its polygons sorted by area, largest first.
3. ``rasterize_outline``: pixel (i, j) of an s-um raster is inside when its centre
   ((j + 0.5) s, (i + 0.5) s) is inside. Each polygon's exterior is filled and its
   holes cleared in a raster of its own, and the result is the union of those
   rasters, so an island lying in the hole of a ring of smaller net area is kept.
   The raster is built in 1,024-pixel tiles, each polygon first clipped to the
   tile widened by one pixel; tiles equal the whole-slide fill.
4. ``tissue_targets``: ``share`` is the mean of each token's pixels in the 4 um
   raster (8 x 8 pixels for 32 um tokens), float16, the soft training target;
   ``ref`` is the 8 um raster, the scoring reference.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from whole.errors import ContractError

__all__ = (
    "TissueTargets",
    "outline_polygons_um",
    "rasterize_outline",
    "read_asap_outline",
    "tissue_targets",
)


def _shapely() -> Any:
    import shapely

    return shapely


def _fill() -> Any:
    from skimage.draw import polygon

    return polygon


def _valid(geometry: Any) -> Any:
    """Make valid and keep only the polygonal parts."""
    shapely = _shapely()
    fixed = shapely.make_valid(geometry)
    parts = [
        p
        for p in getattr(fixed, "geoms", [fixed])
        if p.geom_type in ("Polygon", "MultiPolygon")
    ]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def read_asap_outline(*, path: str | Path) -> tuple[Any, dict[str, Any]]:
    """Return an ASAP XML outline in level-0 pixels and its counts.

    The counts are ``types`` (annotations per ``Type``), ``tissue`` and ``hole``
    (polygons used). Splines are read as polygons through their control points.

    Raises:
        ContractError: when the file is not well-formed XML or a coordinate lacks
            a numeric ``Order``, ``X`` or ``Y``.
    """
    shapely = _shapely()
    try:
        root = ET.parse(Path(path)).getroot()
    except ET.ParseError as error:
        raise ContractError(f"{path} is not well-formed XML: {error}") from error
    tissue, holes, types = [], [], {}
    for annotation in root.iter("Annotation"):
        try:
            points = sorted(
                (int(c.get("Order")), float(c.get("X")), float(c.get("Y")))
                for c in annotation.iter("Coordinate")
            )
        except (TypeError, ValueError) as error:
            raise ContractError(
                f"{path}: annotation {annotation.get('Name')!r} has a coordinate "
                "without a numeric Order, X or Y."
            ) from error
        kind = annotation.get("Type")
        types[kind] = types.get(kind, 0) + 1
        if len(points) < 3:
            continue
        polygon = _valid(shapely.Polygon([(x, y) for _, x, y in points]))
        (holes if annotation.get("PartOfGroup") == "hole" else tissue).append(polygon)
    outline = _valid(shapely.union_all(tissue))
    if holes:
        outline = _valid(outline.difference(shapely.union_all(holes)))
    return outline, {"types": types, "tissue": len(tissue), "hole": len(holes)}


def outline_polygons_um(*, outline: Any, mpp_x: float, mpp_y: float) -> tuple[Any, ...]:
    """Scale a level-0 outline to micrometres; its polygons, largest area first."""
    from shapely import affinity

    scaled = affinity.scale(outline, mpp_x, mpp_y, origin=(0, 0))
    parts = [p for p in getattr(scaled, "geoms", [scaled]) if not p.is_empty]
    return tuple(sorted(parts, key=lambda p: -p.area))


def _parts(geometry: Any) -> list[Any]:
    """Flatten to polygons, in the geometry's own order."""
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [q for g in geometry.geoms for q in _parts(g)]
    return []


def _draw(mask: np.ndarray, polygons: list[Any], s: float, r0: int, c0: int) -> None:
    """OR into ``mask`` each polygon's own raster (exterior minus its holes)."""
    fill = _fill()
    height, width = mask.shape
    own = np.zeros_like(mask)
    for p in polygons:
        own[:] = False
        e = np.asarray(p.exterior.coords)
        rr, cc = fill(e[:, 1] / s - 0.5 - r0, e[:, 0] / s - 0.5 - c0, (height, width))
        own[rr, cc] = True
        for ring in p.interiors:
            e = np.asarray(ring.coords)
            rr, cc = fill(
                e[:, 1] / s - 0.5 - r0, e[:, 0] / s - 0.5 - c0, (height, width)
            )
            own[rr, cc] = False
        mask |= own


def _crop(
    polygons: tuple[Any, ...], s: float, r0: int, c0: int, h: int, w: int
) -> np.ndarray:
    shapely = _shapely()
    window = shapely.box(
        (c0 - 0.5) * s, (r0 - 0.5) * s, (c0 + w + 0.5) * s, (r0 + h + 0.5) * s
    )
    clipped: list[Any] = []
    for p in polygons:
        if p.intersects(window):
            clipped += _parts(p.intersection(window))
    mask = np.zeros((h, w), dtype=bool)
    _draw(mask, clipped, s, r0, c0)
    return mask


def rasterize_outline(
    *,
    polygons: tuple[Any, ...],
    pixel_um: float,
    shape: tuple[int, int],
    tile: int = 1024,
) -> np.ndarray:
    """Return the ``shape`` (rows, columns) boolean raster at ``pixel_um`` (rule 3).

    Raises:
        ContractError: for a non-positive ``pixel_um`` or ``tile``.
    """
    if not pixel_um > 0 or type(tile) is not int or tile < 1:
        raise ContractError("pixel_um must be positive and tile a positive int.")
    rows, columns = (int(v) for v in shape)
    mask = np.zeros((rows, columns), dtype=bool)
    for r0 in range(0, rows, tile):
        for c0 in range(0, columns, tile):
            h, w = min(tile, rows - r0), min(tile, columns - c0)
            mask[r0 : r0 + h, c0 : c0 + w] = _crop(polygons, pixel_um, r0, c0, h, w)
    return mask


@dataclass(frozen=True, eq=False)
class TissueTargets:
    """``share`` (extent, float16) per token and ``ref`` (boolean, ``ref_um`` pixels)."""

    share: np.ndarray
    ref: np.ndarray
    raster_um: float
    ref_um: float
    token_um: float


def tissue_targets(
    *,
    polygons: tuple[Any, ...],
    extent: tuple[int, int],
    token_um: float = 32.0,
    raster_um: float = 4.0,
    ref_um: float = 8.0,
) -> TissueTargets:
    """Return the token shares over ``extent`` (rows, columns) and the reference.

    Raises:
        ContractError: when a raster size is not positive, or ``token_um`` is not
            a whole multiple of ``raster_um`` and ``ref_um``.
    """
    factors = []
    for size in (raster_um, ref_um):
        if not size > 0:
            raise ContractError("raster_um and ref_um must be positive.")
        factor = token_um / size
        if factor != int(factor):
            raise ContractError(
                "token_um must be a whole multiple of each raster size."
            )
        factors.append(int(factor))
    rows, columns = (int(v) for v in extent)
    k, k_ref = factors
    raster = rasterize_outline(
        polygons=polygons, pixel_um=raster_um, shape=(rows * k, columns * k)
    )
    share = raster.reshape(rows, k, columns, k).mean((1, 3)).astype(np.float16)
    ref = rasterize_outline(
        polygons=polygons, pixel_um=ref_um, shape=(rows * k_ref, columns * k_ref)
    )
    return TissueTargets(
        share=share, ref=ref, raster_um=raster_um, ref_um=ref_um, token_um=token_um
    )
