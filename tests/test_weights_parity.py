"""The shipped weights: checksums, loading, and parity with the paper's code.

``tests/fixtures/parity_reference.npz`` holds the outputs of the paper's own code
and checkpoints on a synthetic 16 x 24 token grid (written by
``scripts/export_release_weights.py``). Every shipped model must reproduce them.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from whole.errors import ContractError, WeightsError
from whole.inference import ChunkedHaloPredictor
from whole.models.whole2 import apply_open_set_withdrawal, slide_anchor_difference
from whole.weights import (
    list_models,
    load_checkpoint,
    load_model,
    read_manifest,
    sha256_file,
    weights_dir,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "parity_reference.npz"
SEEDS = (5122026, 20261207, 20261208)
TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def reference():
    with np.load(FIXTURE) as data:
        return {key: data[key] for key in data.files}


def test_checksums_match_the_manifest_and_sha256sums():
    folder = weights_dir()
    rows = list_models(verify=True)
    # 3 models x 3 seeds; WHOLE2A rows point at their seed's WHOLE2 file
    assert len(rows) == 9 and all(row["verified"] for row in rows)
    assert len({row["file"] for row in rows}) == 6
    for row in rows:
        if row["model"] == "whole2a":
            assert row["file"].startswith("whole2_")
    listed = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        listed[name] = digest
    for row in rows:
        assert listed[row["file"]] == row["sha256"] == sha256_file(folder / row["file"])
    assert listed["manifest.json"] == sha256_file(folder / "manifest.json")


def test_manifest_records_parity_and_no_encoder_weights():
    manifest = read_manifest()
    assert manifest["format"] == "whole-weights/1"
    assert "not shipped" in manifest["encoder_licence"]
    for key, result in manifest["parity"]["validation_grid"].items():
        if isinstance(result, dict):
            assert result["logits_max_abs_diff"] < TOLERANCE, key
            assert result.get("prototype_id_mismatches", 0) == 0, key
    for path in ROOT.rglob("*"):
        if path.is_file() and not {".git", ".venv"} & set(path.parts):
            # the encoder (about 87 MB) is never shipped: no file is that large,
            # and no file is a kaiko weights file by name
            assert path.stat().st_size < 5_000_000, path
            assert not (
                path.name.lower().startswith("kaiko")
                and path.suffix in (".pt", ".pth", ".bin", ".safetensors")
            ), path


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", ["whole1", "whole2"])
def test_shipped_models_reproduce_the_paper_code(reference, kind, seed):
    grid = reference["grid"]
    key = f"{kind}_seed{seed}"
    model = load_model(kind, seed=seed)
    assert model.seed == seed
    for rows in (5, 192):  # 5-row blocks, then one pass (used for WHOLE2A below)
        pred = ChunkedHaloPredictor(model=model.network, rows=rows).predict(tokens=grid)
        diff = np.abs(pred.logits - reference[f"{key}__logits"]).max()
        assert diff < TOLERANCE, (rows, diff)
        if kind == "whole2":
            assert np.abs(pred.e_ood - reference[f"{key}__e_ood"]).max() < TOLERANCE
            np.testing.assert_array_equal(
                pred.prototype_id, reference[f"{key}__prototype_id"]
            )
    if kind == "whole2":
        # the paper ran WHOLE2A on one-pass outputs; its gate has slope 1 / 0.015,
        # so it is compared on the one-pass prediction
        anchors = slide_anchor_difference(tokens=grid, withdrawal=model.withdrawal)
        assert np.abs(anchors.s_diff - reference[f"{key}__s_diff"]).max() < TOLERANCE
        z_open, _ = apply_open_set_withdrawal(
            logits=pred.logits,
            e_ood=pred.e_ood,
            s_diff=anchors.s_diff,
            withdrawal=model.withdrawal,
        )
        assert np.abs(z_open - reference[f"{key}__z_open"]).max() < TOLERANCE


def test_whole2a_runs_from_the_whole2_file_with_each_seeds_estimator():
    samplings = {}
    for seed in SEEDS:
        model = load_model("whole2a", seed=seed)
        assert model.open_set is not None and model.calibration is not None
        samplings[seed] = model.withdrawal.sampling
    assert samplings == {
        5122026: "all_tokens",
        20261207: "row_subsampled",
        20261208: "row_subsampled",
    }


def test_bad_names_seeds_and_files_are_refused(tmp_path):
    with pytest.raises(ContractError):
        load_model("whole3")
    with pytest.raises(ContractError):
        load_model("whole1", seed=1)
    row = next(r for r in list_models() if r["model"] == "whole1")
    copy = tmp_path / row["file"]
    shutil.copy(weights_dir() / row["file"], copy)
    with pytest.raises(ContractError):
        load_model("whole2a", path=copy)
    data = bytearray(copy.read_bytes())
    data[len(data) // 2] ^= 0xFF  # flip one byte in the middle of the file
    copy.write_bytes(bytes(data))
    with pytest.raises(WeightsError):
        load_checkpoint(copy, expected_sha256=row["sha256"])
