"""End to end: whole-slide image to tissue mask, Prototype map, e_ood map and QC.

``predict_slide`` opens a slide, extracts its kaiko ViT-S/8 token grid (or reuses
a saved one), runs WHOLE1, WHOLE2 or WHOLE2A over it, draws the 8 um mask and,
with ``out_dir``, writes per slide:

- ``<slide>.mask.png``: the 8 um tissue mask (1 = tissue), one pixel per 8 um;
- ``<slide>.geojson``: the mask outline as polygons with holes, in level-0 pixels
  (QuPath reads it: one ``Tissue`` feature per connected piece);
- ``<slide>.overlay.png``: the slide at 8 mpp with the mask edge in cyan and, for
  WHOLE2A, the area it removed tinted magenta;
- ``<slide>.prototypes.png`` and ``<slide>.e_ood.png`` (WHOLE2 and WHOLE2A): the
  strongest Prototype of each token, and the 384-d off-manifold error;
- ``<slide>.qc.json``: slide, encoder, model and file identities, tissue area,
  the e_ood alarm (area above ``tau_ood`` and whether it passes ``u_cut``), active
  Prototypes, the WHOLE2A removed area, settings and timings;
- with ``zarr=True``, ``<slide>.zarr`` holding the arrays (logits, mask, e_ood,
  Prototype map, and the tokens when ``save_tokens``).

Existing outputs are never overwritten.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from whole.errors import ContractError, MissingDependency
from whole.inference import (
    ChunkedHaloPredictor,
    active_prototypes,
    upsample_logits_to_mask,
)
from whole.weights import LoadedModel, load_model

__all__ = (
    "SlidePrediction",
    "mask_to_geojson",
    "predict_slide",
    "predict_tokens",
    "write_outputs",
)

MASK_UM = 8.0  # definition: scoring and output mask resolution
TOKEN_UM = 32.0  # definition: 4 mpp x 8 px
TOKEN_AREA_MM2 = (TOKEN_UM / 1000) ** 2
MASK_AREA_MM2 = (MASK_UM / 1000) ** 2


@dataclass(frozen=True, eq=False)
class SlidePrediction:
    """One slide's arrays and QC record.

    ``logits`` are the model's final token logits (WHOLE2A's after glass withdrawal);
    ``closed_logits`` WHOLE2's before it (WHOLE2A only). ``mask`` is the 8 um
    tissue mask drawn from ``logits``.
    """

    logits: np.ndarray
    mask: np.ndarray
    qc: dict[str, Any]
    e_ood: np.ndarray | None = None
    prototype_id: np.ndarray | None = None
    closed_logits: np.ndarray | None = None
    penalty: np.ndarray | None = None
    s_diff: np.ndarray | None = None
    files: dict[str, str] = field(default_factory=dict)


def _device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def predict_tokens(
    *,
    tokens: Any,
    model: LoadedModel,
    device: str = "cpu",
    rows: int = 192,
    allow_tf32: bool = False,
) -> SlidePrediction:
    """Run a loaded model over a token grid (rows, columns, 384); no slide needed."""
    started = time.perf_counter()
    predictor = ChunkedHaloPredictor(
        model=model.network, rows=rows, device=device, allow_tf32=allow_tf32
    )
    grid = predictor.predict(tokens=tokens)
    qc: dict[str, Any] = {
        "model": model.describe(),
        "settings": {"device": device, "chunk_rows": rows, "allow_tf32": allow_tf32},
    }
    logits, closed, penalty, s_diff = grid.logits, None, None, None
    if model.open_set is not None:
        closed = grid.logits
        logits, penalty, anchors = model.open_set.withdraw(
            tokens=tokens, logits=closed, e_ood=grid.e_ood, device=device
        )
        s_diff = anchors.s_diff
        removed = (closed > 0) & (logits <= 0)
        qc["whole2a"] = {
            "removed_tokens_mm2": round(float(removed.sum() * TOKEN_AREA_MM2), 4),
            "max_penalty": round(float(penalty.max()), 4) if penalty.size else 0.0,
            "glass_anchor_tokens": anchors.glass_tokens,
            "tissue_anchor_tokens": anchors.tissue_tokens,
            "tissue_threshold": round(anchors.tissue_threshold, 5),
            "row_step": anchors.row_step,
            "sampling": model.withdrawal.sampling,
        }
    mask = upsample_logits_to_mask(logits=logits)
    qc["mask"] = {
        "pixel_um": MASK_UM,
        "shape": list(mask.shape),
        "tissue_mm2": round(float(mask.sum() * MASK_AREA_MM2), 4),
    }
    if closed is not None:
        closed_mask = upsample_logits_to_mask(logits=closed)
        qc["whole2a"]["removed_mask_mm2"] = round(
            float((closed_mask & ~mask).sum() * MASK_AREA_MM2), 4
        )
    if grid.e_ood is not None:
        e = grid.e_ood
        qc["e_ood"] = {
            "mean": round(float(e.mean()), 5),
            "p50": round(float(np.median(e)), 5),
            "p99": round(float(np.percentile(e, 99)), 5),
        }
        if model.calibration is not None:
            qc["e_ood"] |= model.calibration.flag(e)
    if grid.prototype_id is not None:
        k = int(getattr(model.network, "prototypes", 64))
        counts = np.bincount(grid.prototype_id.ravel(), minlength=k)
        share = counts / max(1, counts.sum())
        top = np.argsort(-share)[:10]
        qc["prototypes"] = {
            "count": k,
            "active": active_prototypes(prototype_id=grid.prototype_id, prototypes=k),
            "active_rule": "wins at least 0.5 % of the slide's tokens",
            "top_shares": [[int(i), round(float(share[i]), 4)] for i in top],
        }
    qc["timings_s"] = {"decoder": round(time.perf_counter() - started, 3)}
    return SlidePrediction(
        logits=logits,
        mask=mask,
        qc=qc,
        e_ood=grid.e_ood,
        prototype_id=grid.prototype_id,
        closed_logits=closed,
        penalty=penalty,
        s_diff=s_diff,
    )


def mask_to_geojson(
    *, mask: np.ndarray, mpp_x: float, mpp_y: float, pixel_um: float = MASK_UM
) -> dict[str, Any]:
    """Return a GeoJSON FeatureCollection of the mask's pieces in level-0 pixels.

    Contours are traced at the half level between pixel centres; contours nested
    an odd number of times are holes of the contour around them. Pixel (i, j)
    has its centre at ((j + 0.5) pixel_um, (i + 0.5) pixel_um) micrometres.
    """
    import shapely
    from shapely.geometry import mapping
    from skimage import measure

    padded = np.pad(np.asarray(mask, dtype=np.uint8), 1)
    rings = []
    for contour in measure.find_contours(padded, 0.5):
        if len(contour) < 4:
            continue
        xs = (contour[:, 1] - 1 + 0.5) * pixel_um / mpp_x
        ys = (contour[:, 0] - 1 + 0.5) * pixel_um / mpp_y
        polygon = shapely.Polygon(np.column_stack([xs, ys]))
        if polygon.area > 0:
            rings.append(polygon)
    rings.sort(key=lambda p: -p.area)
    parent = [-1] * len(rings)
    depth = [0] * len(rings)
    for i, ring in enumerate(rings):
        point = ring.representative_point()
        for j in range(i - 1, -1, -1):
            if rings[j].contains(point):
                parent[i], depth[i] = j, depth[j] + 1
                break
    features = []
    for i, ring in enumerate(rings):
        if depth[i] % 2:
            continue
        holes = [
            list(rings[h].exterior.coords)
            for h in range(len(rings))
            if parent[h] == i and depth[h] % 2
        ]
        shape = shapely.Polygon(list(ring.exterior.coords), holes)
        shape = shapely.make_valid(shape)
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(shape),
                "properties": {
                    "objectType": "annotation",
                    "classification": {"name": "Tissue", "color": [0, 200, 200]},
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _palette(k: int) -> np.ndarray:
    """K distinct RGB colours: golden-ratio hues, three alternating brightnesses."""
    import colorsys

    out = np.zeros((k, 3), np.uint8)
    for i in range(k):
        h = (i * 0.618033988749895) % 1.0
        s, v = (0.85, 0.95) if i % 3 == 0 else (0.6, 0.85) if i % 3 == 1 else (0.9, 0.7)
        out[i] = np.round(np.array(colorsys.hsv_to_rgb(h, s, v)) * 255)
    return out


def _heat(values: np.ndarray, top: float) -> np.ndarray:
    """Colour values in [0, top] black to purple to orange to pale yellow."""
    stops = np.array(
        [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]],
        np.float32,
    )
    t = np.clip(values / max(top, 1e-6), 0, 1) * (len(stops) - 1)
    low = np.floor(t).astype(int).clip(0, len(stops) - 2)
    frac = (t - low)[..., None]
    return (stops[low] * (1 - frac) + stops[low + 1] * frac).astype(np.uint8)


def _edge(mask: np.ndarray, width: int = 1) -> np.ndarray:
    from scipy import ndimage

    edge = mask & ~ndimage.binary_erosion(mask, border_value=1)
    return ndimage.binary_dilation(edge, iterations=width) if width > 0 else edge


def _fit(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Crop or nearest-resize a 2-D map to ``shape`` (rows, columns)."""
    from PIL import Image

    if array.shape[:2] == shape:
        return array
    if abs(array.shape[0] - shape[0]) <= 4 and abs(array.shape[1] - shape[1]) <= 4:
        out = np.zeros(shape + array.shape[2:], array.dtype)
        h, w = min(shape[0], array.shape[0]), min(shape[1], array.shape[1])
        out[:h, :w] = array[:h, :w]
        return out
    mode_array = array.astype(np.uint8) if array.dtype == bool else array
    image = Image.fromarray(mode_array).resize(
        (shape[1], shape[0]), Image.Resampling.NEAREST
    )
    resized = np.asarray(image)
    return resized.astype(bool) if array.dtype == bool else resized


def _write_new(path: Path) -> Path:
    if path.exists():
        raise ContractError(f"{path} exists; outputs are never overwritten.")
    return path


def write_outputs(
    *,
    prediction: SlidePrediction,
    out_dir: str | Path,
    name: str,
    mpp_x: float,
    mpp_y: float,
    thumbnail: np.ndarray | None = None,
    zarr: bool = False,
    tokens: np.ndarray | None = None,
) -> dict[str, str]:
    """Write the files listed in the module docstring; return {kind: file name}.

    Raises:
        ContractError: when any output file already exists (checked before writing).
        MissingDependency: for ``zarr=True`` without the zarr package.
    """
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = {
        "mask": f"{name}.mask.png",
        "geojson": f"{name}.geojson",
        "qc": f"{name}.qc.json",
    }
    if thumbnail is not None:
        names["overlay"] = f"{name}.overlay.png"
    if prediction.prototype_id is not None:
        names["prototypes"] = f"{name}.prototypes.png"
    if prediction.e_ood is not None:
        names["e_ood"] = f"{name}.e_ood.png"
    if zarr:
        names["zarr"] = f"{name}.zarr"
    for file in names.values():
        _write_new(out / file)

    mask = prediction.mask
    Image.fromarray(mask.astype(np.uint8) * 255).convert("1").save(out / names["mask"])
    geo = mask_to_geojson(mask=mask, mpp_x=mpp_x, mpp_y=mpp_y)
    (out / names["geojson"]).write_text(json.dumps(geo), encoding="utf-8")
    if thumbnail is not None:
        shape = thumbnail.shape[:2]
        view = thumbnail.copy()
        if prediction.closed_logits is not None:
            closed = _fit(
                upsample_logits_to_mask(logits=prediction.closed_logits), shape
            )
            removed = closed & ~_fit(mask, shape)
            view[removed] = (
                0.45 * view[removed] + 0.55 * np.array([230, 0, 160])
            ).astype(np.uint8)
        view[_edge(_fit(mask, shape), 1)] = (0, 230, 230)
        Image.fromarray(view).save(out / names["overlay"])
    if prediction.prototype_id is not None:
        k = int(prediction.qc.get("prototypes", {}).get("count", 64))
        colours = _palette(max(k, int(prediction.prototype_id.max()) + 1))
        image = colours[prediction.prototype_id]
        image = np.kron(image, np.ones((4, 4, 1), np.uint8))
        Image.fromarray(image).save(out / names["prototypes"])
    if prediction.e_ood is not None:
        tau = prediction.qc.get("e_ood", {}).get("tau_ood") or float(
            np.percentile(prediction.e_ood, 99.5)
        )
        image = np.kron(_heat(prediction.e_ood, 2 * tau), np.ones((4, 4, 1), np.uint8))
        Image.fromarray(image).save(out / names["e_ood"])
    if zarr:
        _write_zarr(out / names["zarr"], prediction=prediction, tokens=tokens)
    qc = dict(prediction.qc)
    qc["outputs"] = names
    with (out / names["qc"]).open("x", encoding="utf-8") as handle:
        json.dump(qc, handle, indent=1)
    return names


def _write_zarr(path: Path, *, prediction: SlidePrediction, tokens: Any) -> None:
    try:
        import zarr
    except ImportError as error:
        raise MissingDependency("Zarr output needs zarr (pip install zarr).") from error
    root = zarr.open_group(str(path), mode="w-")
    arrays = {
        "logits": prediction.logits,
        "mask_8um": prediction.mask,
        "e_ood": prediction.e_ood,
        "prototype_id": prediction.prototype_id,
        "closed_logits": prediction.closed_logits,
        "tokens": None if tokens is None else np.asarray(tokens, np.float16),
    }
    for key, value in arrays.items():
        if value is None:
            continue
        if hasattr(root, "create_array"):
            root.create_array(key, data=np.asarray(value))
        else:  # zarr 2
            root.create_dataset(key, data=np.asarray(value))
    root.attrs["qc"] = json.loads(json.dumps(prediction.qc))


def predict_slide(
    slide_path: str | Path,
    *,
    model: str | LoadedModel = "whole2a",
    seed: int | None = None,
    out_dir: str | Path | None = None,
    encoder: Any = None,
    encoder_weights: str | Path | None = None,
    encoder_source: str = "torch-hub",
    encoder_dtype: str = "auto",
    device: str = "auto",
    slide_mpp: tuple[float, float] | None = None,
    tokens_path: str | Path | None = None,
    batch_size: int = 16,
    workers: int = 4,
    rows: int = 192,
    allow_tf32: bool = False,
    save_tokens: bool = False,
    zarr: bool = False,
    overlay: bool = True,
    progress: bool = False,
) -> SlidePrediction:
    """Predict one slide's tissue (module docstring); write outputs with ``out_dir``.

    ``tokens_path`` reuses a saved token grid (``.npy``, rows by columns by 384)
    instead of running the encoder. ``encoder`` may be a ready token encoder;
    otherwise the kaiko ViT-S/8 encoder is loaded from ``encoder_weights`` or
    ``encoder_source``.

    Raises:
        ContractError: for a token grid whose shape does not fit the slide.
    """
    from whole.encoders.kaiko import load_kaiko_encoder
    from whole.tokens import MPP, SlideReader, TokenGrid, extract_tokens

    device = _device(device)
    loaded = (
        model
        if isinstance(model, LoadedModel)
        else load_model(model, seed=seed, device=device)
    )
    timings: dict[str, float] = {}
    slide_path = Path(slide_path)
    with SlideReader(slide_path, mpp=slide_mpp) as reader:
        started = time.perf_counter()
        if tokens_path is not None:
            tokens = np.load(tokens_path, mmap_mode="r")
            height, width = reader.extent(MPP)
            expected = (height // 8, width // 8)
            if tuple(tokens.shape[:2]) != expected or tokens.shape[2] != 384:
                raise ContractError(
                    f"tokens {tuple(tokens.shape)} do not fit the slide grid "
                    f"{(*expected, 384)}."
                )
            grid = TokenGrid(
                tokens=tokens,
                mpp=MPP,
                tile=224,
                overlap=112,
                patch=8,
                extent=(height, width),
                slide_mpp=(reader.mpp_x, reader.mpp_y),
            )
            encoder_info: dict[str, Any] = {
                "source": f"saved grid {Path(tokens_path).name}"
            }
        else:
            if encoder is None:
                encoder = load_kaiko_encoder(
                    weights=encoder_weights,
                    source=encoder_source,
                    device=device,
                    dtype=encoder_dtype,
                )
            grid = extract_tokens(
                reader=reader,
                encoder=encoder,
                batch_size=batch_size,
                workers=workers,
                progress=progress,
            )
            describe = getattr(encoder, "describe", None)
            encoder_info = describe() if callable(describe) else {"source": "custom"}
        timings["tokens"] = round(time.perf_counter() - started, 3)
        prediction = predict_tokens(
            tokens=grid.tokens,
            model=loaded,
            device=device,
            rows=rows,
            allow_tf32=allow_tf32,
        )
        prediction.qc["slide"] = reader.describe()
        prediction.qc["encoder"] = encoder_info
        prediction.qc["tokens"] = grid.describe()
        prediction.qc["timings_s"] |= timings
        thumbnail = reader.thumbnail(MASK_UM) if (out_dir and overlay) else None
        if out_dir is not None:
            files = write_outputs(
                prediction=prediction,
                out_dir=out_dir,
                name=slide_path.stem,
                mpp_x=reader.mpp_x,
                mpp_y=reader.mpp_y,
                thumbnail=thumbnail,
                zarr=zarr,
                tokens=grid.tokens if save_tokens else None,
            )
            prediction.files.update(files)
    return prediction
