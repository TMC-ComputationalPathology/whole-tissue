"""Export the paper's checkpoints as release weights and prove parity with the paper code.

Usage::

    python -B scripts/export_release_weights.py --config export_config.json --repo .

The config (kept outside the repository; it names local files) gives:

- ``anchor_linear``: the linear token probe (``.npz`` with ``w`` (384) and ``b``);
- ``token_root`` and ``train_slides`` (sorted ids with the ``rows``/``cols`` crop
  of each grid) for the global WHOLE2A anchors, and ``anchor_sets`` ({name: step}:
  every ``step``-th training slide);
- ``whole1`` and ``whole2``: one entry per seed with ``seed``, ``epoch``, ``path``
  and, for WHOLE2, ``calibration`` (``tau_ood``, ``u_cut_mm2``), ``tau_open``,
  ``sampling``, ``anchor_set`` and ``reference`` (``single_seed`` or ``three_seeds``:
  which research script it ran with);
- ``reference_sources``: the paper's research scripts (``whole1``, ``whole2`` and
  ``whole2a_all_tokens`` for the first seed, ``three_seeds`` for the script that ran
  all three); their model classes, inference and WHOLE2A functions and anchor blocks
  are read from the source text with ``ast`` and run unchanged (nothing is imported,
  so their side effects never run). ``PAPER_NAMES`` lists what those scripts call
  WHOLE1, WHOLE2 and WHOLE2A;
- ``validation_grid`` and optional ``paper_slide``: real token grids for parity.

It writes ``weights/*.pt``, ``weights/manifest.json`` (with the parity results,
no machine paths), ``weights/SHA256SUMS`` and ``tests/fixtures/parity_reference.npz``
(the paper code's outputs on a synthetic grid, which the test suite checks the
shipped weights against). Nothing is overwritten: the weights folder must hold
no checkpoints yet.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whole.evaluation import score_tissue_mask
from whole.inference import ChunkedHaloPredictor, upsample_logits_to_mask
from whole.models.whole2 import (
    apply_open_set_withdrawal,
    fit_global_anchors,
    slide_anchor_difference,
)
from whole.training import _encoder_record
from whole.weights import (
    build_checkpoint,
    load_model,
    sha256_file,
)

# research checkpoint key -> release key, for WHOLE2's Prototype parameters
WHOLE2_KEYS = {
    "proto_h": "prototypes_context",
    "proto_tok": "prototypes_token",
    "seg_w": "prototype_logits",
    "seg_b": "logit_bias",
}
# What the research scripts call the paper's models; these strings only find their
# definitions in the research source text (the single-seed WHOLE1 script calls its
# class "Decoder" and its inference "infer").
PAPER_NAMES = {
    "whole1": "PlainDecoder",
    "whole1_infer": "infer_plain",
    "whole2": "SparseSegmentDecoderR2",
    "whole2_infer": "infer_r2",
    "whole2a_anchors": "slide_glass_minus_tissue",
    "whole2a": "apply_option2a",
}
WHOLE1_CONFIG = {"dim": 384, "width": 128, "blocks": 4}
WHOLE2_CONFIG = {
    "dim": 384,
    "width": 128,
    "sub_dim": 32,
    "blocks": 4,
    "prototypes": 64,
    "temperature": 0.2,
    "token_anchor": 0.2,
}
TRAINING = {
    "whole1": {
        "loss": "generalised cross entropy, soft targets, q 0.7",
        "epochs": 20,
        "crops_per_slide": 32,
        "batch_size": 32,
        "crop": 64,
        "counted": 56,
        "optimizer": "AdamW lr 1e-3 wd 1e-4, 500 warm-up steps, cosine",
        "precision": "bfloat16 autocast in training, float32 at inference",
        "train_slides": 339,
        "selection": "middle of the longest run of epochs within one pass of the "
        "best balanced validation pass rate (77 validation slides)",
    },
    "whole2": {
        "loss": "GCE q 0.7 + 0.3 x mean e_ood + 1e-3 x mean gate",
        "epochs": 20,
        "crops_per_slide": 32,
        "batch_size": 32,
        "crop": 64,
        "counted": 56,
        "optimizer": "AdamW lr 1e-3 wd 1e-4, 500 warm-up steps, cosine",
        "precision": "bfloat16 autocast in training, float32 at inference",
        "train_slides": 339,
        "selection": "best validation passes then Dice among epochs 16 to 20",
    },
}
SYNTHETIC_SEED = 20261208  # definition: fixture generator seed
SYNTHETIC_SHAPE = (16, 24)  # definition: small enough for the test suite


# ---------------------------------------------------------------- paper code, by ast
def _literal_assigns(tree: ast.Module) -> list[ast.stmt]:
    """Top-level assignments whose values are literals (the scripts' constants)."""
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            out.append(node)
    return out


def paper_namespace(source: Path, names: list[str], **extra: Any) -> dict[str, Any]:
    """Run a paper script's literal constants and the named defs; return the namespace."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    chosen = _literal_assigns(tree) + [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names
    ]
    missing = set(names) - {
        n.name for n in chosen if isinstance(n, ast.FunctionDef | ast.ClassDef)
    }
    if missing:
        raise SystemExit(f"{source.name} lacks {sorted(missing)}")
    namespace: dict[str, Any] = {
        "np": np,
        "torch": torch,
        "nn": nn,
        "TF": TF,
        "ndi": ndi,
        "math": __import__("math"),
        "FM": SimpleNamespace(DEVICE="cpu"),
    } | extra
    module = ast.Module(body=chosen, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


def paper_block(source: Path, first: str, last: str) -> str:
    """Return the dedented source lines from the line holding ``first`` to ``last``."""
    lines = source.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if first in line)
    end = next(i for i in range(start, len(lines)) if last in lines[i])
    return textwrap.dedent("\n".join(lines[start : end + 1]))


# ---------------------------------------------------------------- inputs
def load_paper_state(path: Path, kind: str) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "whole2":
        return {WHOLE2_KEYS.get(k, k): v for k, v in state.items()}
    return dict(state)


def token_grid(root: Path, name: str, rows: int, cols: int) -> np.ndarray:
    return np.load(root / name / "tokens.npy", mmap_mode="r")[:rows, :cols]


def synthetic_grid(prototypes: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Glass-like and tissue-like tokens around the Prototypes, plus an off-manifold block."""
    rng = np.random.default_rng(SYNTHETIC_SEED)
    rows, cols = SYNTHETIC_SHAPE
    unit = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)
    order = np.argsort(logits)
    glass, tissue = order[:8], order[-8:]
    grid = np.empty((rows, cols, 384), np.float64)
    for i in range(rows):
        for j in range(cols):
            k = glass[rng.integers(8)] if j < 8 else tissue[rng.integers(8)]
            grid[i, j] = unit[k] + 0.03 * rng.standard_normal(384)
    grid[4:9, 14:19] = rng.standard_normal((5, 5, 384))
    grid /= np.linalg.norm(grid, axis=-1, keepdims=True)
    return grid.astype(np.float16)


# ---------------------------------------------------------------- anchors
def global_anchors(config: dict[str, Any], sources: dict[str, Path]) -> dict[str, Any]:
    """Each anchor set twice: the release function and the paper's own block."""
    root = Path(config["token_root"])
    probe = np.load(config["anchor_linear"])
    w3, b3 = probe["w"].astype(np.float32), float(probe["b"])
    slides = config["train_slides"]
    crops = {s["name"]: (s["rows"], s["cols"]) for s in slides}
    names = [s["name"] for s in slides]
    blocks = {
        17: (
            sources["whole2a_all_tokens"],
            "sum_Gg = torch.zeros",
            "mu_T_global = TF.",
        ),
        16: (sources["three_seeds"], "sum_G = torch.zeros(D", "mu_T_gl_t = TF."),
    }
    out = {}
    for set_name, step in config["anchor_sets"].items():
        chosen = names[::step]
        glass, tissue = fit_global_anchors(
            grids=(token_grid(root, n, *crops[n]) for n in chosen),
            linear_weight=w3,
            linear_bias=b3,
        )
        source, first, last = blocks[step]
        namespace = {
            "np": np,
            "torch": torch,
            "TF": TF,
            "D": 384,
            "FM": SimpleNamespace(DEVICE="cpu"),
            "F": SimpleNamespace(s8=lambda n: token_grid(root, n, *crops[n])),
            "train_names": names,
            "w3_t": torch.from_numpy(w3),
            "b3": b3,
            "b3_val": b3,
        }
        exec(paper_block(source, first, last), namespace)
        paper_g = namespace.get("mu_G_global", namespace.get("mu_G_gl_t")).numpy()
        paper_t = namespace.get("mu_T_global", namespace.get("mu_T_gl_t")).numpy()
        out[set_name] = {
            "glass": glass,
            "tissue": tissue,
            "slides": len(chosen),
            "step": step,
            "max_abs_diff_vs_paper_block": float(
                max(np.abs(glass - paper_g).max(), np.abs(tissue - paper_t).max())
            ),
        }
        print(
            f"anchors {set_name}: {len(chosen)} slides, cos(G, T) "
            f"{float(glass @ tissue):.4f}, vs paper block "
            f"{out[set_name]['max_abs_diff_vs_paper_block']:.2e}"
        )
    return {"w": w3, "b": b3, "sets": out}


# ---------------------------------------------------------------- paper models
def paper_models(sources: dict[str, Path]) -> dict[str, dict[str, Any]]:
    w1 = paper_namespace(sources["whole1"], ["LN", "Decoder", "infer"], M=4)
    w2 = paper_namespace(
        sources["whole2"], ["sparsemax", "LN", PAPER_NAMES["whole2"], "infer"]
    )
    w2a = paper_namespace(
        sources["whole2a_all_tokens"],
        [PAPER_NAMES["whole2a_anchors"], PAPER_NAMES["whole2a"]],
    )
    three = paper_namespace(
        sources["three_seeds"], ["sparsemax", "LN", *PAPER_NAMES.values()]
    )
    return {"whole1": w1, "whole2": w2, "whole2a_all_tokens": w2a, "three_seeds": three}


def paper_decoder(ns: dict[str, dict[str, Any]], kind: str, entry: dict[str, Any]):
    """The paper's own network for an entry, with its own checkpoint loaded."""
    reference = entry["reference"]
    state = torch.load(entry["path"], map_location="cpu", weights_only=True)
    zeros = np.zeros(384, np.float32)
    if kind == "whole1":
        net = (
            ns["whole1"]["Decoder"](zeros, 0.0)
            if reference == "single_seed"
            else ns["three_seeds"][PAPER_NAMES["whole1"]](zeros, 0.0)
        )
    else:
        net = (
            ns["whole2"][PAPER_NAMES["whole2"]]()
            if reference == "single_seed"
            else ns["three_seeds"][PAPER_NAMES["whole2"]]()
        )
    net.load_state_dict(state, strict=True)
    return net.eval()


def paper_infer(ns, kind, entry, net, tokens):
    """The paper's own chunked inference: (logits, e_ood, Prototype map or None)."""
    single = entry["reference"] == "single_seed"
    if kind == "whole1":
        z = (
            ns["whole1"]["infer"](net, tokens)
            if single
            else ns["three_seeds"][PAPER_NAMES["whole1_infer"]](net, tokens)
        )
        return z, None, None
    infer = (
        ns["whole2"]["infer"]
        if single
        else ns["three_seeds"][PAPER_NAMES["whole2_infer"]]
    )
    z, e, s, _ = infer(net, tokens, want_seg=True)
    return z, e, s


def paper_whole2a(ns, entry, tokens, z, e, w3, b3, anchors):
    """The paper's own WHOLE2A: (s_diff, logits)."""
    w3_t = torch.from_numpy(w3)
    g = torch.from_numpy(anchors["glass"])
    t = torch.from_numpy(anchors["tissue"])
    tokens16 = np.asarray(tokens, np.float16)
    if entry["sampling"] == "all_tokens":
        code = ns["whole2a_all_tokens"]
        s_diff, _, _ = code[PAPER_NAMES["whole2a_anchors"]](tokens16, w3_t, b3, g, t)
        z_open, _, _, _ = code[PAPER_NAMES["whole2a"]](z, e, s_diff, entry["tau_open"])
    else:
        code = ns["three_seeds"]
        s_diff = code[PAPER_NAMES["whole2a_anchors"]](tokens16, w3_t, b3, g, t)
        z_open = code[PAPER_NAMES["whole2a"]](z, e, s_diff, entry["tau_open"])
    return s_diff, z_open


# ---------------------------------------------------------------- release side
def release_outputs(model, tokens, rows=192):
    pred = ChunkedHaloPredictor(model=model.network, rows=rows).predict(tokens=tokens)
    out = {
        "logits": pred.logits,
        "e_ood": pred.e_ood,
        "prototype_id": pred.prototype_id,
    }
    if model.withdrawal is not None:
        anchors = slide_anchor_difference(tokens=tokens, withdrawal=model.withdrawal)
        z_open, _ = apply_open_set_withdrawal(
            logits=pred.logits,
            e_ood=pred.e_ood,
            s_diff=anchors.s_diff,
            withdrawal=model.withdrawal,
        )
        out |= {"s_diff": anchors.s_diff, "z_open": z_open}
    return out


def diff(a, b) -> float:
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def compare(release: dict, paper: dict) -> dict[str, Any]:
    out = {}
    for key in ("logits", "e_ood", "s_diff", "z_open"):
        if paper.get(key) is not None:
            out[f"{key}_max_abs_diff"] = diff(release[key], paper[key])
    if paper.get("prototype_id") is not None:
        out["prototype_id_mismatches"] = int(
            (release["prototype_id"] != paper["prototype_id"]).sum()
        )
    for key in ("logits", "z_open"):
        if paper.get(key) is not None:
            a = upsample_logits_to_mask(logits=release[key])
            b = upsample_logits_to_mask(logits=paper[key])
            out[f"{key}_mask_8um_mismatches"] = int((a != b).sum())
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    repo = args.repo.resolve()
    weights = repo / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    if any(weights.glob("*.pt")):
        raise SystemExit(
            f"{weights} already holds checkpoints; nothing is overwritten."
        )
    sources = {k: Path(v) for k, v in config["reference_sources"].items()}
    torch.set_num_threads(min(32, torch.get_num_threads()))

    anchors = global_anchors(config, sources)
    w3, b3 = anchors["w"], anchors["b"]
    encoder = _encoder_record()
    manifest: dict[str, Any] = {
        "format": "whole-weights/1",
        "encoder": encoder,
        "encoder_licence": "Kaiko Non-Commercial Public License v1 (not shipped)",
        "models": {},
        "global_anchors": {
            name: {
                "training_slides": s["slides"],
                "every_nth_slide": s["step"],
                "every_nth_token": 4,
                "max_abs_diff_vs_paper_code": s["max_abs_diff_vs_paper_block"],
            }
            for name, s in anchors["sets"].items()
        },
    }

    # 1. checkpoints
    for kind in ("whole1", "whole2"):
        files = {}
        for entry in config[kind]:
            state = load_paper_state(Path(entry["path"]), kind)
            extra: dict[str, Any] = {}
            if kind == "whole2":
                chosen = anchors["sets"][entry["anchor_set"]]
                extra = {
                    "calibration": {
                        "tau_ood": entry["calibration"]["tau_ood"],
                        "u_cut_mm2": entry["calibration"]["u_cut_mm2"],
                        "percentile": 99.5,
                        "subsample": 16,
                        "max_flagged": 1,
                        "token_area_mm2": 0.032**2,
                    },
                    "whole2a": {
                        "anchor_w": torch.from_numpy(w3.copy()),
                        "anchor_b": b3,
                        "global_glass": torch.from_numpy(chosen["glass"].copy()),
                        "global_tissue": torch.from_numpy(chosen["tissue"].copy()),
                        "tau_open": entry["tau_open"],
                        "s_open": 0.015,
                        "kappa": 80.0,
                        "e_window": 9,
                        "d_window": 3,
                        "shrinkage_tokens": 100.0,
                        "tissue_quantile": 0.5,
                        "tissue_floor": 2.0,
                        "min_positive_tokens": 50,
                        "sampling": entry["sampling"],
                        "target_rows": 128,
                        "chunk_rows": 256,
                    },
                }
            checkpoint = build_checkpoint(
                model=kind,
                seed=entry["seed"],
                epoch=entry["epoch"],
                config=WHOLE1_CONFIG if kind == "whole1" else WHOLE2_CONFIG,
                state_dict=state,
                training=TRAINING[kind] | {"seed": entry["seed"]},
                encoder=encoder,
                **extra,
            )
            name = f"{kind}_kaiko_vits8_seed{entry['seed']}.pt"
            torch.save(checkpoint, weights / name)
            files[str(entry["seed"])] = {
                "file": name,
                "epoch": entry["epoch"],
                "bytes": (weights / name).stat().st_size,
                "sha256": sha256_file(weights / name),
                "paper_checkpoint_sha256": hashlib.sha256(
                    Path(entry["path"]).read_bytes()
                ).hexdigest(),
            }
            if kind == "whole2":
                files[str(entry["seed"])] |= {
                    "whole2a_sampling": entry["sampling"],
                    "tau_ood": entry["calibration"]["tau_ood"],
                    "u_cut_mm2": entry["calibration"]["u_cut_mm2"],
                    "tau_open": entry["tau_open"],
                }
            print(f"wrote {name} ({files[str(entry['seed'])]['bytes']} bytes)")
        manifest["models"][kind] = {"default_seed": 5122026, "files": files}
    manifest["models"]["whole2a"] = {
        "uses": "whole2",
        "note": "WHOLE2A runs from the WHOLE2 checkpoint of the same seed",
    }
    (weights / "manifest.json").write_text(json.dumps(manifest, indent=1))

    # 2. parity: paper code + paper checkpoint against release code + release file
    ns = paper_models(sources)
    w2_first = load_paper_state(Path(config["whole2"][0]["path"]), "whole2")
    grid = synthetic_grid(
        w2_first["prototypes_token"].numpy(), w2_first["prototype_logits"].numpy()
    )
    fixture: dict[str, np.ndarray] = {"grid": grid}
    parity: dict[str, Any] = {"synthetic_grid": {}, "validation_grid": {}}
    val = config["validation_grid"]
    val_tokens = np.asarray(
        token_grid(Path(config["token_root"]), val["name"], val["rows"], val["cols"])
    )
    for kind in ("whole1", "whole2"):
        for entry in config[kind]:
            key = f"{kind}_seed{entry['seed']}"
            net = paper_decoder(ns, kind, entry)
            release = load_model(kind, seed=entry["seed"], folder=weights)
            for label, tokens in (
                ("synthetic_grid", grid),
                ("validation_grid", val_tokens),
            ):
                z, e, s = paper_infer(ns, kind, entry, net, tokens)
                paper = {"logits": z, "e_ood": e, "prototype_id": s}
                if kind == "whole2":
                    s_diff, z_open = paper_whole2a(
                        ns,
                        entry,
                        tokens,
                        z,
                        e,
                        w3,
                        b3,
                        anchors["sets"][entry["anchor_set"]],
                    )
                    paper |= {"s_diff": s_diff, "z_open": z_open}
                result = compare(release_outputs(release, tokens), paper)
                if label == "synthetic_grid":
                    for name, value in paper.items():
                        if value is not None:
                            fixture[f"{key}__{name}"] = np.asarray(value)
                    # the test suite also runs 5-row chunks against this reference
                    chunked = release_outputs(release, grid, rows=5)
                    result["chunked_5_rows_logits_max_abs_diff"] = diff(
                        chunked["logits"], z
                    )
                parity[label][key] = result
                print(label, key, result)
            stored = val.get("stored_paper_logits", {}).get(key)
            if stored:
                z_gpu = np.load(stored)
                z_cpu = release_outputs(release, val_tokens)["logits"]
                h, w = (
                    min(z_gpu.shape[0], z_cpu.shape[0]),
                    min(z_gpu.shape[1], z_cpu.shape[1]),
                )
                a = upsample_logits_to_mask(logits=z_cpu[:h, :w])
                b = upsample_logits_to_mask(logits=z_gpu[:h, :w])
                parity["validation_grid"][key]["vs_paper_gpu_logits"] = {
                    "logits_max_abs_diff": diff(z_cpu[:h, :w], z_gpu[:h, :w]),
                    "mask_8um_mismatches": int((a != b).sum()),
                    "mask_8um_pixels": int(a.size),
                }
                print(
                    "  vs paper GPU logits",
                    parity["validation_grid"][key]["vs_paper_gpu_logits"],
                )
    parity["validation_grid"]["slide"] = val["label"]
    fixtures = repo / "tests" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fixtures / "parity_reference.npz", **fixture)

    # 3. the paper's showcase slide, end to end, against the paper's own numbers
    if config.get("paper_slide"):
        ps = config["paper_slide"]
        tokens = np.asarray(
            token_grid(Path(config["token_root"]), ps["name"], ps["rows"], ps["cols"])
        )
        result = {"slide": ps["label"]}
        for entry in config["whole2"]:
            seed = str(entry["seed"])
            model = load_model("whole2a", seed=entry["seed"], folder=weights)
            out = release_outputs(model, tokens)
            row = {}
            for label, key in (("whole2", "logits"), ("whole2a", "z_open")):
                mask = upsample_logits_to_mask(logits=out[key])
                ref = np.unpackbits(np.load(ps["ref8"]), count=mask.size).reshape(
                    mask.shape
                )
                score = score_tissue_mask(mask=mask, reference=ref.astype(bool))
                row[label] = {  # rounded for reading, as in scores.csv
                    "dice": round(score.dice, 4),
                    "false_pct": round(score.false_pct, 2),
                    "false_mm2": round(score.false_mm2, 4),
                    "missed_pct": round(score.missed_pct, 2),
                    "paper": ps["paper"][seed][label],
                }
                paper_file = ps.get("paper_mask", {}).get(seed, {}).get(label)
                if paper_file:
                    shape = tuple(ps["paper_mask_shape"])
                    paper_mask = (
                        np.unpackbits(np.load(paper_file), count=int(np.prod(shape)))
                        .reshape(shape)
                        .astype(bool)
                    )
                    mine = mask[: shape[0], : shape[1]]
                    row[label]["mask_8um_mismatches_vs_paper"] = int(
                        (mine != paper_mask).sum()
                    )
                    row[label]["mask_8um_pixels"] = int(paper_mask.size)
            before, after = row["whole2"]["false_mm2"], row["whole2a"]["false_mm2"]
            row["false_area_reduction_pct"] = round(100 * (before - after) / before, 1)
            result[seed] = row
            print("paper slide", seed, row)
        parity["paper_slide"] = result

    manifest["parity"] = parity
    (weights / "manifest.json").write_text(json.dumps(manifest, indent=1))
    lines = [
        f"{sha256_file(p)}  {p.name}\n"
        for p in sorted(weights.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (weights / "SHA256SUMS").write_text("".join(lines))
    print("done")


if __name__ == "__main__":
    main()
