"""Tokens, outlines, scores and the command line on inputs with known answers."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from whole.cli import main
from whole.encoders.kaiko import KaikoTokenEncoder
from whole.errors import ContractError
from whole.evaluation import (
    auroc,
    evaluate_predictions,
    near_fill_bleed,
    score_tissue_mask,
    summarize_scores,
)
from whole.pipeline import mask_to_geojson
from whole.targets import (
    outline_polygons_um,
    rasterize_outline,
    read_asap_outline,
    tissue_targets,
)
from whole.tokens import (
    HannTokenBlender,
    SlideReader,
    hann_weights,
    target_extent,
    tile_starts,
)

_XML = """<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
<Annotation Name="a" Type="Polygon" PartOfGroup="tissue"><Coordinates>
<Coordinate Order="0" X="0" Y="0"/><Coordinate Order="1" X="640" Y="0"/>
<Coordinate Order="2" X="640" Y="640"/><Coordinate Order="3" X="0" Y="640"/>
</Coordinates></Annotation>
<Annotation Name="h" Type="Polygon" PartOfGroup="hole"><Coordinates>
<Coordinate Order="0" X="160" Y="160"/><Coordinate Order="1" X="320" Y="160"/>
<Coordinate Order="2" X="320" Y="320"/><Coordinate Order="3" X="160" Y="320"/>
</Coordinates></Annotation>
<Annotation Name="dot" Type="Dot" PartOfGroup="tissue"><Coordinates>
<Coordinate Order="0" X="5" Y="5"/></Coordinates></Annotation>
</Annotations></ASAP_Annotations>
"""
_PX8_MM2 = (8.0 / 1000) ** 2  # area of one 8 um pixel, computed as the scorer does


@pytest.fixture
def outline_um(tmp_path):
    path = tmp_path / "slide.xml"
    path.write_text(_XML)
    outline, counts = read_asap_outline(path=path)
    assert counts == {"types": {"Polygon": 2, "Dot": 1}, "tissue": 1, "hole": 1}
    # level-0 pixels of 0.5 um: the square is 320 um wide, the hole 80 um at 80 um
    return outline_polygons_um(outline=outline, mpp_x=0.5, mpp_y=0.5)


# ------------------------------------------------------------------ tokens
def test_extent_rounds_halves_away_from_zero_on_exact_decimals():
    # a real slide: 23,552 x 19,712 level-0 pixels at 0.9109542245502164 um
    assert target_extent(count=23552, base_mpp=0.9109542245502164, target_mpp=4) == 5364
    assert target_extent(count=19712, base_mpp=0.9109542245502164, target_mpp=4) == 4489
    assert target_extent(count=5, base_mpp=2.0, target_mpp=4.0) == 3  # 2.5 -> 3
    assert target_extent(count=9, base_mpp=0.5, target_mpp=4.0) == 1  # 1.125 -> 1
    assert target_extent(count=1, base_mpp=0.25, target_mpp=4.0) == 1  # never 0


def test_tile_starts_cover_the_extent_with_half_overlap():
    assert tile_starts(extent=300) == [0, 112, 224]
    assert tile_starts(extent=224) == [0, 112]
    assert tile_starts(extent=1) == [0]
    with pytest.raises(ContractError):
        tile_starts(extent=0)
    with pytest.raises(ContractError):
        tile_starts(extent=10, tile=8, overlap=8)


def test_hann_weights_sum_to_one_across_half_overlap():
    w = hann_weights(28)[..., 0]
    assert w.shape == (28, 28)
    # a 1-D window plus its copy shifted by half sums to one
    w1 = np.sin(np.pi * (np.arange(28) + 0.5) / 28) ** 2
    np.testing.assert_allclose(w1[14:] + w1[:14], 1.0, atol=1e-6)
    np.testing.assert_allclose(w, np.outer(w1, w1), atol=1e-6)


def test_hann_blender_equals_a_naive_full_grid_blend():
    rng = np.random.default_rng(0)
    side, step, dim = 28, 14, 8
    height_px, width_px = 300, 420
    row_starts = [y // 8 for y in tile_starts(extent=height_px)]
    col_starts = [x // 8 for x in tile_starts(extent=width_px)]
    rows, columns = height_px // 8, width_px // 8
    total_rows, total_cols = row_starts[-1] + side, col_starts[-1] + side
    tiles = {}
    for r in row_starts:
        for c in col_starts:
            t = rng.standard_normal((side, side, dim)).astype(np.float32)
            tiles[r, c] = t / np.linalg.norm(t, axis=-1, keepdims=True)
    blender = HannTokenBlender(
        rows=rows, columns=columns, dim=dim, side=side, total_columns=total_cols
    )
    for (r, c), t in tiles.items():
        blender.add(row=r, column=c, tokens=t)
    got = blender.finish()

    weights = hann_weights(side)
    total = np.zeros((total_rows, total_cols, dim))
    weight = np.zeros((total_rows, total_cols, 1))
    for (r, c), t in tiles.items():
        total[r : r + side, c : c + side] += t * weights
        weight[r : r + side, c : c + side] += weights
    mean = (total / weight)[:rows, :columns]
    expected = mean / np.linalg.norm(mean, axis=-1, keepdims=True)
    assert got.dtype == np.float16 and got.shape == (rows, columns, dim)
    assert step == 112 // 8
    np.testing.assert_allclose(got.astype(np.float64), expected, atol=2e-3)
    with pytest.raises(ContractError):
        blender.add(row=0, column=0, tokens=tiles[0, 0])


def test_kaiko_encoder_refuses_tiles_that_are_not_uint8():
    encoder = KaikoTokenEncoder(network=torch.nn.Identity())
    with pytest.raises(ContractError, match="uint8"):
        encoder(torch.rand(1, 16, 16, 3))
    with pytest.raises(ContractError, match="multiples"):
        encoder(torch.zeros(1, 12, 16, 3, dtype=torch.uint8))
    assert encoder.describe()["matches_paper_weights"] is None


# ------------------------------------------------------------------ outlines
def test_raster_and_targets_follow_the_pixel_centre_rule(outline_um):
    raster = rasterize_outline(
        polygons=outline_um, pixel_um=8.0, shape=(48, 48), tile=16
    )
    expected = np.zeros((48, 48), dtype=bool)
    expected[:40, :40] = True  # 320 um / 8 um = 40 pixels
    expected[10:20, 10:20] = False  # hole 80 to 160 um
    np.testing.assert_array_equal(raster, expected)
    whole = rasterize_outline(polygons=outline_um, pixel_um=8.0, shape=(48, 48))
    np.testing.assert_array_equal(raster, whole)

    targets = tissue_targets(polygons=outline_um, extent=(12, 12))
    assert targets.share.dtype == np.float16 and targets.share.shape == (12, 12)
    assert targets.ref.shape == (48, 48)
    np.testing.assert_array_equal(targets.ref, expected)
    # token (2, 2) covers 64 to 96 um: the hole covers 80 to 96 um, a quarter of it
    assert float(targets.share[2, 2]) == pytest.approx(0.75)
    assert float(targets.share[0, 0]) == 1.0 and float(targets.share[11, 11]) == 0.0
    with pytest.raises(ContractError):
        tissue_targets(polygons=outline_um, extent=(2, 2), token_um=30.0)


def test_an_island_in_a_smaller_rings_hole_is_kept():
    import shapely

    # ring 0 to 800 um with a hole 40 to 760 um (net area 121,600 um2) and an island
    # 80 to 720 um (409,600 um2) inside the hole: the island sorts first by area
    ring = shapely.Polygon(
        [(0, 0), (800, 0), (800, 800), (0, 800)],
        holes=[[(40, 40), (760, 40), (760, 760), (40, 760)]],
    )
    island = shapely.box(80, 80, 720, 720)
    polygons = tuple(sorted([ring, island], key=lambda p: -p.area))
    assert polygons[0] is island
    expected = np.ones((100, 100), dtype=bool)  # ring exterior, 100 x 100 of 8 um
    expected[5:95, 5:95] = False  # hole: centres inside 40 to 760 um
    expected[10:90, 10:90] = True  # island: centres inside 80 to 720 um
    assert expected.sum() == 8300
    for tile in (1024, 16):
        raster = rasterize_outline(
            polygons=polygons, pixel_um=8.0, shape=(100, 100), tile=tile
        )
        np.testing.assert_array_equal(raster, expected)


def test_bad_outlines_and_raster_sizes_are_refused(tmp_path, outline_um):
    truncated = tmp_path / "truncated.xml"
    truncated.write_text(_XML[:200])
    with pytest.raises(ContractError):
        read_asap_outline(path=truncated)
    no_order = tmp_path / "no_order.xml"
    no_order.write_text(_XML.replace('Order="1" ', "", 1))
    with pytest.raises(ContractError):
        read_asap_outline(path=no_order)
    with pytest.raises(ContractError):
        tissue_targets(polygons=outline_um, extent=(2, 2), raster_um=0.0)


# ------------------------------------------------------------------ scores
def test_score_known_answers():
    reference = np.zeros((200, 200), dtype=bool)
    reference[50:150, 50:150] = True  # 10,000 pixels
    perfect = score_tissue_mask(mask=reference, reference=reference)
    assert perfect.verdict == "PASS" and perfect.dice == 1.0 and perfect.fails == ()
    assert not perfect.flood

    missed = reference.copy()
    missed[50:53, 50:150] = False  # 300 pixels, 3 %
    score = score_tissue_mask(mask=missed, reference=reference)
    assert score.missed_pct == 3.0 and score.verdict == "FAIL"
    assert score.fails == ("missed > 2 %",)
    assert score.missed_mm2 == 300 * _PX8_MM2

    flood = reference.copy()
    flood[0:20, :] = True  # 4,000 false pixels, 40 %
    score = score_tissue_mask(mask=flood, reference=reference)
    assert score.false_pct == 40.0 and score.flood
    assert "false > 10 %" in score.fails and "precision < 0.9" in score.fails
    # the flood lies at least 31 rows (248 um) from found tissue: all of it is far
    assert score.false_beyond128_tissue_mm2 == 4000 * _PX8_MM2

    island = reference.copy()
    island[160:170, 160:200] = True  # a 400-pixel (0.0256 mm2) fragment
    fragment_ref = island.copy()
    fragment_ref[175:200, 0:80] = True  # 2,000 px = 0.128 mm2 fragment, all missed
    score = score_tissue_mask(mask=island, reference=fragment_ref)
    assert score.fragments_recall_below_half == 1
    assert "fragment recall < 0.5" in score.fails

    summary = summarize_scores(
        [perfect, score_tissue_mask(mask=flood, reference=reference)]
    )
    assert summary["n"] == 2 and summary["floods"] == 1 and summary["scout_passes"] == 1
    assert summary["dice"]["max"] == 1.0
    assert "whole" not in summary


def test_near_fill_bleed():
    blank = np.zeros((10, 10), dtype=bool)
    blank[4:6, 4:6] = True
    mask = np.zeros((20, 20), dtype=bool)
    mask[6:8, 8:12] = True  # 8 pixels on the ring (one 16 um step from blank)
    bleed, total = near_fill_bleed(mask=mask, blank=blank, iterations=1)
    assert total == 8 * _PX8_MM2
    assert bleed == 8 * _PX8_MM2


def _dice(mask, reference):
    tp, fn = int((mask & reference).sum()), int((~mask & reference).sum())
    fp = int((mask & ~reference).sum())
    return 2 * tp / (2 * tp + fn + fp)


def test_scores_keep_full_precision_and_rules_read_unrounded_values():
    reference = np.ones((200, 200), dtype=bool)  # 40,000 pixels
    mask = reference.copy()
    mask[:4, :] = False
    mask[4, 0] = False  # 801 pixels missed: 2.0025 %, which rounds to 2.00
    score = score_tissue_mask(mask=mask, reference=reference)
    assert score.missed_pct == 100 * 801 / 40000
    assert score.dice == _dice(mask, reference)
    assert score.fails == ("missed > 2 %",) and score.verdict == "FAIL"
    assert score.to_dict()["dice"] == score.dice


def test_summary_averages_unrounded_dice():
    reference = np.ones((100, 100), dtype=bool)
    scores = []
    # Dice 0.99995 and 0.99945: rounded before averaging, the mean would be 0.9996
    for missed in (1, 11):
        mask = reference.copy()
        mask.flat[:missed] = False
        scores.append(score_tissue_mask(mask=mask, reference=reference))
    assert summarize_scores(scores)["dice"]["mean"] == 0.9997


def test_evaluation_rounds_only_the_csv(tmp_path):
    from PIL import Image

    pred, outlines, out = tmp_path / "pred", tmp_path / "outlines", tmp_path / "out"
    pred.mkdir(), outlines.mkdir()
    (outlines / "s.xml").write_text(_XML)
    outline, _ = read_asap_outline(path=outlines / "s.xml")
    polygons = outline_polygons_um(outline=outline, mpp_x=1.0, mpp_y=1.0)
    reference = rasterize_outline(polygons=polygons, pixel_um=8.0, shape=(100, 100))
    mask = reference.copy()
    mask[np.nonzero(reference)[0][:7], np.nonzero(reference)[1][:7]] = False
    Image.fromarray(mask.astype(np.uint8) * 255).save(pred / "s.mask.png")
    qc = {"slide": {"mpp_x": 1.0, "mpp_y": 1.0}, "model": {"name": "whole1"}}
    (pred / "s.qc.json").write_text(json.dumps(qc))

    report = evaluate_predictions(
        predictions_dir=pred, outlines_dir=outlines, output_dir=out
    )
    exact = _dice(mask, reference)
    assert round(exact, 4) != exact
    assert report["rows"]["s"]["dice"] == exact
    assert (
        json.loads((out / "evaluation.json").read_text())["rows"]["s"]["dice"] == exact
    )
    header, row = (out / "scores.csv").read_text().splitlines()
    cells = dict(zip(header.split(","), row.split(","), strict=True))
    assert cells["dice"] == str(round(exact, 4))


def test_scores_of_an_empty_reference_are_strict_json():
    empty = np.zeros((10, 10), dtype=bool)
    json.dumps(
        score_tissue_mask(mask=empty, reference=empty).to_dict(), allow_nan=False
    )


def test_auroc_counts_ties_as_half():
    assert auroc([True, False, False], [0.9, 0.1, 0.2]) == 1.0
    assert auroc([True, False], [0.5, 0.5]) == 0.5
    assert auroc([False, False], [0.1, 0.2]) is None


def test_geojson_keeps_holes_in_level0_pixels():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    mask[4:6, 4:6] = False
    geo = mask_to_geojson(mask=mask, mpp_x=0.5, mpp_y=0.5)
    assert len(geo["features"]) == 1
    feature = geo["features"][0]
    assert feature["properties"]["classification"]["name"] == "Tissue"
    rings = feature["geometry"]["coordinates"]
    assert len(rings) == 2  # outer ring and one hole
    xs = [x for x, _ in rings[0]]
    # 8 um pixels at 0.5 um per level-0 pixel: 16 px each; edges at 2 and 8 pixels
    assert min(xs) == pytest.approx(2 * 16, abs=8) and max(xs) == pytest.approx(
        8 * 16, abs=8
    )


# ------------------------------------------------------------------ command line
def test_cli_help_and_list_models(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    assert "list-models" in capsys.readouterr().out
    assert main(["list-models", "--verify"]) == 0
    out = capsys.readouterr().out
    models = [line.split()[0] for line in out.splitlines()[1:]]
    assert sorted(models) == ["whole1"] * 3 + ["whole2"] * 3 + ["whole2a"] * 3
    assert "FAIL" not in out
    assert main(["list-models", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {(r["model"], r["seed"]) for r in rows} == {
        (m, s)
        for m in ("whole1", "whole2", "whole2a")
        for s in (5122026, 20261207, 20261208)
    }


def test_cli_reports_errors_in_one_line(tmp_path, capsys):
    code = main(
        [
            "predict",
            str(tmp_path / "missing.svs"),
            "--model",
            "whole1",
            "--seed",
            "1",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("whole predict:") and "Traceback" not in err
    assert not (tmp_path / "out").exists()


def test_missing_or_unreadable_slides_fail_in_one_line(tmp_path, capsys):
    pytest.importorskip("openslide")
    with pytest.raises(ContractError, match="slide not found"):
        SlideReader(tmp_path / "missing.svs")
    bad = tmp_path / "bad.svs"
    bad.write_bytes(b"not a slide")
    with pytest.raises(ContractError, match="cannot read"):
        SlideReader(bad)
    tokens = tmp_path / "tokens.npy"
    np.save(tokens, np.zeros((4, 4, 384), np.float16))
    out = tmp_path / "out"
    args = ["predict", str(bad), "--model", "whole1", "--tokens", str(tokens)]
    assert main([*args, "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("whole predict: bad.svs: OpenSlide cannot read")
    assert "Traceback" not in err
