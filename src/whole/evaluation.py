"""Score tissue masks against outline rasters: strict metrics first, SCOUT rules second.

``score_tissue_mask`` takes a predicted mask and a reference on the same grid
(``pixel_um`` micrometres per pixel, 8 um in the paper), cropped to their common
top-left extent. Errors are pixels: missed = reference and not mask, false = mask
and not reference, Dice = 2 TP / (2 TP + FP + FN), precision = TP / (TP + FP).
Percentages are of the reference area (``denominator="A"``) or of the reference
outside an ignored band (``"B"``).

Strict metrics (the paper's primary numbers): the Dice distribution over slides,
floods (false area above 10 % of the reference), missed area above 2 % of the
reference, and, for blank-glass checks, ``near_fill_bleed`` (mask area on the
ring next to a known blank region, the HyReCo near-fill check).

Secondary check, the SCOUT pass rules (Tommasino and Rinaldi 2026,
arXiv:2611.24366, section III-C): missed at most 2 %, false at most 10 %,
precision at least 0.9, and every reference fragment (8-connected) of at least
0.1 mm2 at least half found. Scores, rules and summaries are computed at full
precision; ``scores.csv`` rounds for reading (percentages to 0.01, Dice and
precision to 0.0001, areas to 0.0001 mm2) and the summary to 0.0001. Optional
SCOUT steps, off by default as in the paper: reference holes narrower than
``fill_um`` filled first; a band of ``band_um`` on both sides of the reference
edge ignored.

Location terms: errors within ``edge_band_um`` (64 um) of the reference edge
(missed inside, false outside), and errors farther than ``far_um`` (128 um) from
any correctly found tissue.

No macro-area accuracy over all pixels of a slide is computed: glass dominates
it and it hides missed tissue.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from whole.errors import ContractError

__all__ = (
    "FLOOD_FALSE_PCT",
    "PASS_RULES",
    "TissueScore",
    "auroc",
    "evaluate_predictions",
    "near_fill_bleed",
    "score_tissue_mask",
    "summarize_scores",
)

PASS_RULES = {
    "missed_pct_max": 2.0,
    "false_pct_max": 10.0,
    "precision_min": 0.9,
    "fragment_mm2_min": 0.1,
    "fragment_recall_min": 0.5,
}
FLOOD_FALSE_PCT = 10.0  # definition: a flood is false area above 10 % of the reference
_CSV_DECIMALS = {"dice": 4, "precision": 4, "missed_pct": 2, "false_pct": 2}
_CSV_DECIMALS |= {"missed_mm2": 4, "false_mm2": 4}  # rounding for reading only


@dataclass(frozen=True)
class TissueScore:
    """One slide's score; areas in mm2, percentages of the denominator."""

    verdict: str
    fails: tuple[str, ...]
    dice: float
    missed_pct: float
    false_pct: float
    precision: float
    fragments_recall_below_half: int
    largest_missed_mm2: float
    ref_mm2: float
    denom_mm2: float
    band_mm2: float
    holes_filled: int
    holes_filled_mm2: float
    mask_mm2: float
    missed_mm2: float
    false_mm2: float
    missed_band_mm2: float
    false_band_mm2: float
    error_within64_tissue_mm2: float
    error_beyond128_tissue_mm2: float
    missed_beyond128_tissue_mm2: float
    false_beyond128_tissue_mm2: float

    @property
    def flood(self) -> bool:
        """True when the false area is above 10 % of the reference."""
        return self.false_pct > FLOOD_FALSE_PCT

    def to_dict(self) -> dict[str, Any]:
        """Return a strict-JSON dict: fails as a list, undefined numbers as None."""
        out = {
            key: (
                None if isinstance(value, float) and not math.isfinite(value) else value
            )
            for key, value in asdict(self).items()
        }
        out["fails"] = list(self.fails)
        out["flood"] = self.flood
        return out


def _fill_narrow_holes(
    r: np.ndarray, width_um: float, px: float, a: float
) -> tuple[np.ndarray, int, float]:
    holes = ndimage.binary_fill_holes(r) & ~r
    lab, n = ndimage.label(holes, np.ones((3, 3)))
    if not n:
        return r.copy(), 0, 0.0
    d = ndimage.distance_transform_edt(holes)
    width = 2 * ndimage.maximum(d, lab, np.arange(1, n + 1)) * px
    small = np.flatnonzero(width < width_um) + 1
    out = r | np.isin(lab, small)
    return out, len(small), float((out & ~r).sum() * a)


def score_tissue_mask(
    *,
    mask: np.ndarray,
    reference: np.ndarray,
    pixel_um: float = 8.0,
    band_um: float = 0.0,
    fill_um: float = 0.0,
    denominator: str = "A",
    edge_band_um: float = 64.0,
    far_um: float = 128.0,
    near_um: float = 64.0,
) -> TissueScore:
    """Score ``mask`` against ``reference`` (both 2-D boolean); see the module text.

    Raises:
        ContractError: for non-2-D inputs, a non-positive ``pixel_um`` or an
            unknown ``denominator``.
    """
    m, r = np.asarray(mask, dtype=bool), np.asarray(reference, dtype=bool)
    if m.ndim != 2 or r.ndim != 2:
        raise ContractError("mask and reference must be 2-D.")
    if not pixel_um > 0 or denominator not in ("A", "B"):
        raise ContractError("pixel_um must be positive and denominator 'A' or 'B'.")
    h, w = min(m.shape[0], r.shape[0]), min(m.shape[1], r.shape[1])
    m, r = m[:h, :w], r[:h, :w]
    px, a = float(pixel_um), (float(pixel_um) / 1000) ** 2

    # location terms, on the reference as given
    d_in = ndimage.distance_transform_edt(r) * px
    d_out = ndimage.distance_transform_edt(~r) * px
    mi, fa, tp_map = r & ~m, m & ~r, r & m
    dt = (
        ndimage.distance_transform_edt(~tp_map) * px
        if tp_map.any()
        else np.full(r.shape, 1e9)
    )
    err, far = mi | fa, dt > far_um
    location = {
        "missed_mm2": float(mi.sum()) * a,
        "false_mm2": float(fa.sum()) * a,
        "missed_band_mm2": float((mi & (d_in <= edge_band_um)).sum()) * a,
        "false_band_mm2": float((fa & (d_out <= edge_band_um)).sum()) * a,
        "error_within64_tissue_mm2": float((err & (dt <= near_um)).sum()) * a,
        "error_beyond128_tissue_mm2": float((err & far).sum()) * a,
        "missed_beyond128_tissue_mm2": float((mi & far).sum()) * a,
        "false_beyond128_tissue_mm2": float((fa & far).sum()) * a,
        "mask_mm2": float(m.sum()) * a,
    }

    # SCOUT terms
    holes, holes_mm2 = 0, 0.0
    if fill_um:
        r, holes, holes_mm2 = _fill_narrow_holes(r, fill_um, px, a)
    if band_um:
        band = (r & (ndimage.distance_transform_edt(r) * px <= band_um)) | (
            ~r & (ndimage.distance_transform_edt(~r) * px <= band_um)
        )
    else:
        band = np.zeros_like(r)
    keep = ~band
    tp, fp, fn = (m & r & keep).sum(), (m & ~r & keep).sum(), (~m & r & keep).sum()
    denom = r.sum() if denominator == "A" else (r & keep).sum()
    missed = ~m & r & keep
    lab, n = ndimage.label(missed, np.ones((3, 3)))
    largest = np.bincount(lab.ravel())[1:].max() * a if n else 0.0
    rl, rn = ndimage.label(r, np.ones((3, 3)))
    sizes = np.bincount(rl.ravel(), minlength=rn + 1) * a
    kept = np.bincount(rl[keep].ravel(), minlength=rn + 1)
    found = np.bincount(rl[keep & m].ravel(), minlength=rn + 1)
    recalls = [
        float(found[k] / kept[k])
        for k in np.flatnonzero(sizes >= PASS_RULES["fragment_mm2_min"])
        if k != 0 and kept[k]
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = {
            "ref_mm2": float(r.sum() * a),
            "denom_mm2": float(denom * a),
            "band_mm2": float(band.sum() * a),
            "holes_filled": holes,
            "holes_filled_mm2": holes_mm2,
            "dice": float(2 * tp / (2 * tp + fp + fn)),
            "missed_pct": float(100 * fn / denom),
            "false_pct": float(100 * fp / denom),
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "largest_missed_mm2": float(largest),
            "fragments_recall_below_half": int(
                sum(x < PASS_RULES["fragment_recall_min"] for x in recalls)
            ),
        }
    fails = tuple(
        name
        for name, bad in (
            ("missed > 2 %", s["missed_pct"] > PASS_RULES["missed_pct_max"]),
            ("fragment recall < 0.5", s["fragments_recall_below_half"] > 0),
            ("false > 10 %", s["false_pct"] > PASS_RULES["false_pct_max"]),
            ("precision < 0.9", s["precision"] < PASS_RULES["precision_min"]),
        )
        if bad
    )
    return TissueScore(
        verdict="PASS" if not fails else "FAIL", fails=fails, **s, **location
    )


def near_fill_bleed(
    *,
    mask: np.ndarray,
    blank: np.ndarray,
    factor: int = 2,
    iterations: int = 8,
    pixel_um: float = 8.0,
) -> tuple[float, float]:
    """Return (mask area on the near-blank ring, mask area), both mm2.

    ``blank`` is a known blank-glass region on a grid ``factor`` times coarser
    than ``mask``; the ring is ``iterations`` dilation steps around it, outside
    it (8 steps of 16 um = 128 um in the HyReCo check).
    """
    m, b = np.asarray(mask, dtype=bool), np.asarray(blank, dtype=bool)
    ring = ndimage.binary_dilation(b, iterations=iterations) & ~b
    fine = np.kron(ring, np.ones((factor, factor), dtype=bool))
    near = np.zeros(m.shape, dtype=bool)
    hh, ww = min(m.shape[0], fine.shape[0]), min(m.shape[1], fine.shape[1])
    near[:hh, :ww] = fine[:hh, :ww]
    a = (float(pixel_um) / 1000) ** 2
    return float((m & near).sum() * a), float(m.sum() * a)


def _score_value(score: TissueScore | Mapping[str, Any], key: str) -> Any:
    return getattr(score, key) if isinstance(score, TissueScore) else score[key]


def summarize_scores(
    scores: Sequence[TissueScore | Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarise slide scores: strict metrics first, the SCOUT count second.

    Returns ``n``; the Dice distribution (mean, sd with n - 1, median, 10th
    percentile, min, max); ``floods`` (false above 10 %), ``missed_over_2pct``,
    ``fragment_fails``; and ``scout_passes``.

    Raises:
        ContractError: for an empty sequence.
    """
    if not scores:
        raise ContractError("summarize_scores needs at least one score.")
    dice = np.array([float(_score_value(s, "dice")) for s in scores])
    false = [float(_score_value(s, "false_pct")) for s in scores]
    missed = [float(_score_value(s, "missed_pct")) for s in scores]
    fails = [tuple(_score_value(s, "fails")) for s in scores]
    verdicts = [_score_value(s, "verdict") for s in scores]
    return {
        "n": len(scores),
        "dice": {
            "mean": round(float(dice.mean()), 4),
            "sd": round(float(dice.std(ddof=1)), 4) if len(dice) > 1 else 0.0,
            "median": round(float(np.median(dice)), 4),
            "p10": round(float(np.percentile(dice, 10)), 4),
            "min": round(float(dice.min()), 4),
            "max": round(float(dice.max()), 4),
        },
        "floods": sum(v > FLOOD_FALSE_PCT for v in false),
        "missed_over_2pct": sum(v > PASS_RULES["missed_pct_max"] for v in missed),
        "fragment_fails": sum("fragment recall < 0.5" in f for f in fails),
        "scout_passes": sum(v == "PASS" for v in verdicts),
    }


def auroc(labels: Sequence[bool], scores: Sequence[float]) -> float | None:
    """Return the exact AUROC (Mann-Whitney, ties count half), or None if one class.

    Used for the flood alarm: label = slide floods, score = its e_ood area U.
    """
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    pos, neg = s[y][:, None], s[~y][None, :]
    wins = (pos > neg).sum() + 0.5 * (pos == neg).sum()
    return round(float(wins / (y.sum() * (~y).sum())), 4)


def evaluate_predictions(
    *,
    predictions_dir: str | Path,
    outlines_dir: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Score every ``whole predict`` output in a folder against ASAP XML outlines.

    Each ``<slide>.qc.json`` and ``<slide>.mask.png`` in ``predictions_dir`` is
    matched with ``<slide>.xml`` in ``outlines_dir``; the outline is rasterised at
    8 um over the mask grid with the slide's level-0 mpp recorded in the QC file.
    With ``output_dir`` it writes ``scores.csv`` and ``evaluation.json`` there.

    Raises:
        ContractError: when no prediction has a matching outline, or
            ``output_dir`` already holds results (they are never overwritten).
    """
    from PIL import Image

    from whole.targets import outline_polygons_um, rasterize_outline, read_asap_outline

    pred, outlines = Path(predictions_dir), Path(outlines_dir)
    out = None if output_dir is None else Path(output_dir)
    if out is not None and (out / "evaluation.json").exists():
        raise ContractError(f"{out / 'evaluation.json'} exists; results are kept.")
    rows: dict[str, dict[str, Any]] = {}
    for qc_path in sorted(pred.glob("*.qc.json")):
        name = qc_path.name.removesuffix(".qc.json")
        xml = outlines / f"{name}.xml"
        mask_path = pred / f"{name}.mask.png"
        if not xml.exists() or not mask_path.exists():
            continue
        qc = json.loads(qc_path.read_text())
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("1"), dtype=bool)
        outline, _ = read_asap_outline(path=xml)
        polygons = outline_polygons_um(
            outline=outline, mpp_x=qc["slide"]["mpp_x"], mpp_y=qc["slide"]["mpp_y"]
        )
        reference = rasterize_outline(polygons=polygons, pixel_um=8.0, shape=mask.shape)
        score = score_tissue_mask(mask=mask, reference=reference)
        rows[name] = score.to_dict() | {"model": qc["model"]["name"]}
    if not rows:
        raise ContractError("No prediction in the folder has a matching outline.")
    report = {"summary": summarize_scores(list(rows.values())), "rows": rows}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        keys = ["slide", "model", "verdict", "dice", "missed_pct", "false_pct"]
        keys += ["flood", "precision", "missed_mm2", "false_mm2", "fails"]
        with (out / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(keys)
            for name, row in rows.items():
                values = [name]
                for k in keys[1:-1]:
                    v = row[k]
                    if k in _CSV_DECIMALS and isinstance(v, float):
                        v = round(v, _CSV_DECIMALS[k])
                    values.append(v)
                writer.writerow([*values, ";".join(row["fails"])])
        with (out / "evaluation.json").open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    return report
