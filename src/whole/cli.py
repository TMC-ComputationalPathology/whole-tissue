"""Command line: ``whole predict``, ``eval``, ``tokens``, ``train``, ``calibrate``, ``list-models``.

Run ``whole <command> --help`` for each command's options.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

__all__ = ("build_parser", "main")


def _add_encoder_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("encoder (kaiko ViT-S/8, non-commercial licence)")
    group.add_argument(
        "--encoder-weights",
        type=Path,
        help="local timm state dict for vit_small_patch8_224 (default: torch.hub)",
    )
    group.add_argument(
        "--encoder-source",
        default="torch-hub",
        choices=["torch-hub"],
        help="where to fetch the encoder when no weights file is given",
    )
    group.add_argument(
        "--encoder-dtype",
        default="auto",
        choices=["auto", "float32", "bfloat16"],
        help="encoder precision; auto is bfloat16 on CUDA (as in the paper), else float32",
    )
    group.add_argument("--batch-size", type=int, default=16, help="tiles per batch")
    group.add_argument("--workers", type=int, default=4, help="tile reading threads")
    group.add_argument(
        "--slide-mpp",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="level-0 microns per pixel when the slide does not record it",
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the ``whole`` argument parser with its six commands."""
    from whole import __version__

    parser = argparse.ArgumentParser(
        prog="whole",
        description=(
            "WHOLE: WSI Histology Outlining from Latent Embeddings. Tissue masks, "
            "Prototype maps and an open-set alarm from frozen kaiko ViT-S/8 tokens."
        ),
    )
    parser.add_argument("--version", action="version", version=f"whole {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list-models", help="list the shipped models")
    listing.add_argument("--verify", action="store_true", help="check every SHA-256")
    listing.add_argument("--json", action="store_true", help="print JSON")

    predict = commands.add_parser("predict", help="predict tissue on whole slides")
    predict.add_argument("slides", nargs="+", type=Path, help="slide files")
    predict.add_argument(
        "--model", default="whole2a", choices=["whole1", "whole2", "whole2a"]
    )
    predict.add_argument("--seed", type=int, help="shipped seed (default 5122026)")
    predict.add_argument("--checkpoint", type=Path, help="a release checkpoint file")
    predict.add_argument("--out", type=Path, required=True, help="output folder")
    predict.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    predict.add_argument("--tokens", type=Path, help="reuse a saved token grid (.npy)")
    predict.add_argument("--zarr", action="store_true", help="also write <slide>.zarr")
    predict.add_argument(
        "--save-tokens",
        action="store_true",
        help="put the token grid in the Zarr store",
    )
    predict.add_argument(
        "--allow-tf32", action="store_true", help="let CUDA use TF32 in the decoder"
    )
    predict.add_argument("--no-overlay", action="store_true", help="skip overlay PNG")
    predict.add_argument("--progress", action="store_true", help="print tile rows")
    _add_encoder_options(predict)

    evaluate = commands.add_parser("eval", help="score predictions against outlines")
    evaluate.add_argument("predictions", type=Path, help="a `whole predict` folder")
    evaluate.add_argument(
        "--outlines",
        type=Path,
        required=True,
        help="folder of <slide>.xml ASAP outlines",
    )
    evaluate.add_argument("--out", type=Path, help="folder for scores.csv and JSON")

    tokens = commands.add_parser("tokens", help="extract and save a slide's token grid")
    tokens.add_argument("slides", nargs="+", type=Path, help="slide files")
    tokens.add_argument("--out", type=Path, required=True, help="token root folder")
    tokens.add_argument(
        "--outlines",
        type=Path,
        help="folder of <slide>.xml outlines: also save share.npy",
    )
    tokens.add_argument("--device", default="auto")
    tokens.add_argument("--progress", action="store_true")
    _add_encoder_options(tokens)

    train = commands.add_parser("train", help="train WHOLE1 or WHOLE2 on saved tokens")
    train.add_argument("--model", required=True, choices=["whole1", "whole2"])
    train.add_argument("--tokens", type=Path, required=True, help="token root folder")
    train.add_argument(
        "--slides",
        type=Path,
        required=True,
        help="text file: one training slide id per line",
    )
    train.add_argument("--out", type=Path, required=True, help="checkpoint folder")
    train.add_argument("--seed", type=int, default=5122026)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--device", default="auto")
    train.add_argument(
        "--probe",
        type=Path,
        help="WHOLE2 release checkpoint holding the linear probe (default: shipped)",
    )

    calibrate = commands.add_parser(
        "calibrate",
        help="fit the e_ood alarm and WHOLE2A settings on validation tokens",
    )
    calibrate.add_argument("checkpoint", type=Path, help="a WHOLE2 epoch checkpoint")
    calibrate.add_argument(
        "--tokens", type=Path, required=True, help="token root folder"
    )
    calibrate.add_argument(
        "--val-slides",
        type=Path,
        required=True,
        help="text file of validation slide ids",
    )
    calibrate.add_argument(
        "--anchor-slides",
        type=Path,
        required=True,
        help="text file of training slide ids for the global anchors (about 20)",
    )
    calibrate.add_argument("--out", type=Path, required=True, help="output checkpoint")
    calibrate.add_argument("--probe", type=Path, help="checkpoint holding the probe")
    calibrate.add_argument(
        "--sampling", default="all_tokens", choices=["all_tokens", "row_subsampled"]
    )
    calibrate.add_argument("--device", default="auto")
    return parser


def _device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _probe(path: Path | None):
    from whole.training import probe_from_checkpoint
    from whole.weights import read_manifest, weights_dir

    if path is None:
        family = read_manifest()["models"]["whole2"]
        entry = family["files"][str(family["default_seed"])]
        path = weights_dir() / entry["file"]
    return probe_from_checkpoint(path)


def _list_models(args: argparse.Namespace) -> int:
    from whole.weights import list_models

    rows = list_models(verify=args.verify)
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"{'model':8} {'seed':>9} {'epoch':>5} {'MB':>5}  {'sha256':16}  file")
    for row in rows:
        mark = " (default)" if row["default"] else ""
        check = (
            "" if "verified" not in row else ("  ok" if row["verified"] else "  FAIL")
        )
        print(
            f"{row['model']:8} {row['seed']:>9} {row['epoch']:>5} "
            f"{row['bytes'] / 1e6:>5.2f}  {row['sha256'][:16]}  {row['file']}{mark}{check}"
        )
    return 0 if all(row.get("verified", True) for row in rows) else 1


def _encoder(args: argparse.Namespace, device: str):
    from whole.encoders.kaiko import load_kaiko_encoder

    return load_kaiko_encoder(
        weights=args.encoder_weights,
        source=args.encoder_source,
        device=device,
        dtype=args.encoder_dtype,
    )


def _predict(args: argparse.Namespace) -> int:
    from whole.pipeline import predict_slide
    from whole.weights import load_model

    device = _device(args.device)
    model = load_model(args.model, seed=args.seed, device=device, path=args.checkpoint)
    encoder = None if args.tokens else _encoder(args, device)
    if args.tokens and len(args.slides) != 1:
        print("--tokens takes exactly one slide.", file=sys.stderr)
        return 2
    for slide in args.slides:
        prediction = predict_slide(
            slide,
            model=model,
            out_dir=args.out,
            encoder=encoder,
            device=device,
            slide_mpp=tuple(args.slide_mpp) if args.slide_mpp else None,
            tokens_path=args.tokens,
            batch_size=args.batch_size,
            workers=args.workers,
            allow_tf32=args.allow_tf32,
            save_tokens=args.save_tokens,
            zarr=args.zarr,
            overlay=not args.no_overlay,
            progress=args.progress,
        )
        qc = prediction.qc
        flag = qc.get("e_ood", {}).get("flagged")
        print(
            f"{slide.name}: tissue {qc['mask']['tissue_mm2']} mm2"
            + ("" if flag is None else f", e_ood alarm {'ON' if flag else 'off'}")
            + (
                f", WHOLE2A removed {qc['whole2a']['removed_mask_mm2']} mm2"
                if "whole2a" in qc
                else ""
            )
        )
    return 0


def _eval(args: argparse.Namespace) -> int:
    from whole.evaluation import evaluate_predictions

    report = evaluate_predictions(
        predictions_dir=args.predictions,
        outlines_dir=args.outlines,
        output_dir=args.out,
    )
    print(json.dumps(report["summary"], indent=1))
    return 0


def _tokens(args: argparse.Namespace) -> int:
    import numpy as np

    from whole.targets import outline_polygons_um, read_asap_outline, tissue_targets
    from whole.tokens import SlideReader, extract_tokens

    device = _device(args.device)
    encoder = _encoder(args, device)
    for slide in args.slides:
        folder = args.out / slide.stem
        if (folder / "tokens.npy").exists():
            print(f"{slide.name}: tokens exist, kept", file=sys.stderr)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        mpp = tuple(args.slide_mpp) if args.slide_mpp else None
        with SlideReader(slide, mpp=mpp) as reader:
            grid = extract_tokens(
                reader=reader,
                encoder=encoder,
                batch_size=args.batch_size,
                workers=args.workers,
                progress=args.progress,
            )
            info = grid.describe() | {
                "slide": reader.describe(),
                "encoder": encoder.describe(),
            }
        np.save(folder / "tokens.npy", grid.tokens)
        if args.outlines is not None:
            outline, _ = read_asap_outline(path=args.outlines / f"{slide.stem}.xml")
            polygons = outline_polygons_um(
                outline=outline, mpp_x=reader.mpp_x, mpp_y=reader.mpp_y
            )
            share = tissue_targets(
                polygons=polygons, extent=grid.tokens.shape[:2]
            ).share
            np.save(folder / "share.npy", share)
        (folder / "grid.json").write_text(json.dumps(info, indent=1))
        print(f"{slide.name}: tokens {list(grid.tokens.shape)}")
    return 0


def _train(args: argparse.Namespace) -> int:
    from whole.training import TrainConfig, train

    weight, bias = _probe(args.probe)
    config = TrainConfig(
        model=args.model,
        token_root=str(args.tokens),
        train_slides=_ids(args.slides),
        out_dir=str(args.out),
        linear_weight=weight.tolist(),
        linear_bias=bias,
        seed=args.seed,
        epochs=args.epochs,
        workers=args.workers,
        device=args.device,
    )
    saved = train(config)
    print(f"saved {len(saved)} checkpoints in {args.out}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    import numpy as np

    from whole.training import calibrate_whole2a

    weight, bias = _probe(args.probe)
    root = args.tokens
    val = {
        n: np.load(root / n / "tokens.npy", mmap_mode="r")
        for n in _ids(args.val_slides)
    }
    train_grids = [
        np.load(root / n / "tokens.npy", mmap_mode="r")
        for n in _ids(args.anchor_slides)
    ]
    result = calibrate_whole2a(
        checkpoint=args.checkpoint,
        val_grids=val,
        train_grids=train_grids,
        linear_weight=weight,
        linear_bias=bias,
        out_path=args.out,
        device=_device(args.device),
        sampling=args.sampling,
    )
    print(json.dumps(result, indent=1))
    return 0


_COMMANDS = {
    "list-models": _list_models,
    "predict": _predict,
    "eval": _eval,
    "tokens": _tokens,
    "train": _train,
    "calibrate": _calibrate,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``whole`` command line; return its exit status."""
    from whole.errors import WholeError

    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except WholeError as error:
        print(f"whole {args.command}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
