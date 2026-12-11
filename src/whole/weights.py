"""The shipped WHOLE decoder weights: registry, SHA-256 checks and loading.

Six checkpoints ship in ``weights/`` (about 2.6 MB each): WHOLE1 and WHOLE2 for
seeds 5122026 (primary), 20261207 and 20261208. WHOLE2A is WHOLE2 plus the
withdrawal settings embedded in the same WHOLE2 checkpoint (the frozen linear
token probe, the two global anchors and the validation calibration), so it needs
no file of its own. ``manifest.json`` lists every file with its SHA-256;
``SHA256SUMS`` repeats them for ``sha256sum -c``.

A checkpoint is a ``torch.save`` dict of plain values and tensors, read with
``torch.load(weights_only=True)``: ``format``, ``model`` ("whole1" or
``"whole2"``), ``seed``, ``epoch``, ``config`` (constructor arguments),
``state_dict``, ``training``, ``encoder`` and, for WHOLE2, ``calibration`` and
``whole2a``. No optimizer state and no machine paths are stored.

The weights folder is found in this order: the ``WHOLE_WEIGHTS_DIR`` environment
variable, ``whole/weights`` inside an installed wheel, then ``weights/`` at the
root of a source checkout.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from whole.errors import ContractError, WeightsError
from whole.models.whole1 import WHOLE1
from whole.models.whole2 import WHOLE2, WHOLE2A, OodCalibration, OpenSetWithdrawal

__all__ = (
    "CHECKPOINT_FORMAT",
    "MODEL_NAMES",
    "LoadedModel",
    "build_checkpoint",
    "list_models",
    "load_checkpoint",
    "load_model",
    "read_manifest",
    "sha256_file",
    "verify_weights",
    "weights_dir",
)

CHECKPOINT_FORMAT = "whole-weights/1"
MODEL_NAMES = ("whole1", "whole2", "whole2a")
_FILE_MODEL = {"whole1": "whole1", "whole2": "whole2", "whole2a": "whole2"}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def weights_dir() -> Path:
    """Return the folder holding ``manifest.json`` (see the module docstring).

    Raises:
        WeightsError: when no candidate folder holds a manifest.
    """
    candidates = []
    if os.environ.get("WHOLE_WEIGHTS_DIR"):
        candidates.append(Path(os.environ["WHOLE_WEIGHTS_DIR"]))
    here = Path(__file__).resolve().parent
    candidates += [here / "weights", here.parents[1] / "weights"]
    for folder in candidates:
        if (folder / "manifest.json").is_file():
            return folder
    raise WeightsError(
        "No weights folder with manifest.json found; set WHOLE_WEIGHTS_DIR."
    )


def read_manifest(folder: str | Path | None = None) -> dict[str, Any]:
    """Return the parsed ``manifest.json`` of ``folder`` (default: ``weights_dir()``)."""
    root = weights_dir() if folder is None else Path(folder)
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def _entry(
    manifest: dict[str, Any], name: str, seed: int | None
) -> tuple[int, dict[str, Any]]:
    """Return (seed, file entry) of a model name and seed from the manifest."""
    if name not in MODEL_NAMES:
        raise ContractError(f"model must be one of {MODEL_NAMES}, not {name!r}.")
    family = manifest["models"][_FILE_MODEL[name]]
    chosen = int(family["default_seed"]) if seed is None else int(seed)
    files = family["files"]
    if str(chosen) not in files:
        raise ContractError(
            f"{name} has no seed {chosen}; shipped seeds: {sorted(map(int, files))}."
        )
    return chosen, files[str(chosen)]


def list_models(
    *, folder: str | Path | None = None, verify: bool = False
) -> list[dict[str, Any]]:
    """Return one row per (model, seed): file, epoch, size, SHA-256, check result."""
    root = weights_dir() if folder is None else Path(folder)
    manifest = read_manifest(root)
    rows = []
    for name in MODEL_NAMES:
        family = manifest["models"][_FILE_MODEL[name]]
        for seed, entry in sorted(family["files"].items()):
            row = {
                "model": name,
                "seed": int(seed),
                "default": int(seed) == int(family["default_seed"]),
                "epoch": entry["epoch"],
                "file": entry["file"],
                "bytes": entry["bytes"],
                "sha256": entry["sha256"],
            }
            if verify:
                row["verified"] = sha256_file(root / entry["file"]) == entry["sha256"]
            rows.append(row)
    return rows


def verify_weights(folder: str | Path | None = None) -> dict[str, bool]:
    """Check every shipped file against the manifest; return {file: ok}."""
    root = weights_dir() if folder is None else Path(folder)
    manifest = read_manifest(root)
    out = {}
    for family in manifest["models"].values():
        for entry in family["files"].values():
            path = root / entry["file"]
            out[entry["file"]] = path.is_file() and sha256_file(path) == entry["sha256"]
    return out


def load_checkpoint(
    path: str | Path, *, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Read a release checkpoint safely (``weights_only=True``).

    Raises:
        WeightsError: when the file is missing, fails ``expected_sha256``, or is
            not a release checkpoint.
    """
    path = Path(path)
    if not path.is_file():
        raise WeightsError(f"{path} does not exist.")
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise WeightsError(f"{path.name} fails its SHA-256 check.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format") != CHECKPOINT_FORMAT
    ):
        raise WeightsError(f"{path.name} is not a {CHECKPOINT_FORMAT} checkpoint.")
    return checkpoint


def _array(value: Any, dtype: Any) -> np.ndarray:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    return tensor.detach().cpu().numpy().astype(dtype)


def _withdrawal(entry: dict[str, Any]) -> OpenSetWithdrawal:
    scalars = {
        k: v
        for k, v in entry.items()
        if k not in ("anchor_w", "anchor_b", "global_glass", "global_tissue")
        and k in OpenSetWithdrawal.__dataclass_fields__
    }
    return OpenSetWithdrawal(
        anchor_w=_array(entry["anchor_w"], np.float32),
        anchor_b=float(entry["anchor_b"]),
        global_glass=_array(entry["global_glass"], np.float64),
        global_tissue=_array(entry["global_tissue"], np.float64),
        **scalars,
    )


@dataclass(frozen=True, eq=False)
class LoadedModel:
    """A ready decoder with its identity: name, seed, epoch, file and settings.

    ``network`` is the WHOLE1 or WHOLE2 module (eval mode, on ``device``);
    ``withdrawal`` and ``calibration`` are set for WHOLE2 and WHOLE2A, and
    ``open_set`` is the WHOLE2A wrapper when ``name == "whole2a"``.
    """

    name: str
    seed: int
    epoch: int
    file: str
    sha256: str
    network: torch.nn.Module
    calibration: OodCalibration | None
    withdrawal: OpenSetWithdrawal | None
    open_set: WHOLE2A | None
    metadata: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        """Return the model's identity for a QC record."""
        return {
            "name": self.name,
            "seed": self.seed,
            "epoch": self.epoch,
            "file": self.file,
            "sha256": self.sha256,
            "parameters": int(sum(p.numel() for p in self.network.parameters())),
            "calibration": None
            if self.calibration is None
            else self.calibration.to_dict(),
            "whole2a": (
                None
                if self.withdrawal is None or self.name != "whole2a"
                else self.withdrawal.to_dict()
            ),
        }


def network_from_checkpoint(checkpoint: dict[str, Any]) -> torch.nn.Module:
    """Build the decoder a checkpoint describes and load its weights strictly."""
    kind = checkpoint["model"]
    if kind == "whole1":
        network: torch.nn.Module = WHOLE1(**checkpoint["config"])
    elif kind == "whole2":
        network = WHOLE2(**checkpoint["config"])
    else:
        raise WeightsError(f"Unknown checkpoint model {kind!r}.")
    network.load_state_dict(checkpoint["state_dict"], strict=True)
    return network.eval()


def load_model(
    name: str = "whole2a",
    *,
    seed: int | None = None,
    device: str = "cpu",
    folder: str | Path | None = None,
    path: str | Path | None = None,
) -> LoadedModel:
    """Load a shipped model (or a release checkpoint at ``path``), SHA-256 checked.

    ``name`` is "whole1", "whole2" or "whole2a"; ``seed`` picks one of the three
    shipped seeds (default: the primary seed 5122026).

    Raises:
        ContractError: for an unknown name or seed, or WHOLE2A from a WHOLE1 file.
        WeightsError: for a missing or corrupted file.
    """
    if path is not None:
        checkpoint = load_checkpoint(path)
        file, digest = Path(path).name, sha256_file(path)
        chosen = int(checkpoint["seed"])
    else:
        root = weights_dir() if folder is None else Path(folder)
        chosen, entry = _entry(read_manifest(root), name, seed)
        checkpoint = load_checkpoint(
            root / entry["file"], expected_sha256=entry["sha256"]
        )
        file, digest = entry["file"], entry["sha256"]
    if _FILE_MODEL.get(name) != checkpoint["model"]:
        raise ContractError(f"{file} holds {checkpoint['model']}, not {name}.")
    network = network_from_checkpoint(checkpoint).to(device)
    calibration = withdrawal = open_set = None
    if checkpoint.get("calibration"):
        calibration = OodCalibration(**checkpoint["calibration"])
    if checkpoint.get("whole2a"):
        withdrawal = _withdrawal(checkpoint["whole2a"])
    if name == "whole2a":
        if withdrawal is None:
            raise ContractError(
                f"{file} has no WHOLE2A settings; calibrate it first (whole calibrate)."
            )
        open_set = WHOLE2A(
            model=network, withdrawal=withdrawal, calibration=calibration
        )
    metadata = {
        k: v
        for k, v in checkpoint.items()
        if k not in ("state_dict", "whole2a", "calibration")
    }
    return LoadedModel(
        name=name,
        seed=chosen,
        epoch=int(checkpoint["epoch"]),
        file=file,
        sha256=digest,
        network=network,
        calibration=calibration,
        withdrawal=withdrawal,
        open_set=open_set,
        metadata=metadata,
    )


def build_checkpoint(
    *,
    model: str,
    seed: int,
    epoch: int,
    config: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    training: dict[str, Any],
    encoder: dict[str, Any],
    calibration: dict[str, Any] | None = None,
    whole2a: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a release checkpoint dict (tensors made contiguous float32 copies).

    A WHOLE2 checkpoint saved during training has no ``calibration`` or
    ``whole2a`` yet; ``whole calibrate`` adds them from validation slides.

    Raises:
        ContractError: for an unknown model, or calibration on a WHOLE1 checkpoint.
    """
    if model not in ("whole1", "whole2"):
        raise ContractError("model must be 'whole1' or 'whole2'.")
    if model == "whole1" and (calibration is not None or whole2a is not None):
        raise ContractError("Only WHOLE2 checkpoints carry calibration and whole2a.")
    checkpoint: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "model": model,
        "seed": int(seed),
        "epoch": int(epoch),
        "config": dict(config),
        "state_dict": {
            k: v.detach().cpu().contiguous().clone() for k, v in state_dict.items()
        },
        "training": dict(training),
        "encoder": dict(encoder),
    }
    if calibration is not None:
        checkpoint["calibration"] = dict(calibration)
    if whole2a is not None:
        checkpoint["whole2a"] = dict(whole2a)
    return checkpoint
