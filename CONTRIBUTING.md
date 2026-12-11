# Contributing

Thank you for helping. Bug reports, questions and pull requests are welcome
through the issue tracker.

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .
pytest -q          # CPU only, no network, under 30 s
```

- Keep every test runnable on a CPU without network access or slide files.
- A change to the decoders or to WHOLE2A must keep `tests/test_weights_parity.py`
  passing: the shipped weights have to reproduce the paper's outputs.
- Never commit slides, token grids or encoder weights. The kaiko ViT-S/8 weights
  are under a non-commercial licence and must not be redistributed
  ([MODEL_LICENSES.md](MODEL_LICENSES.md)).
- Write ASCII text only (plain hyphens, no long dashes) and name the
  denominator of every percentage ("12 of 57 slides").
- Call the WHOLE2 units "Prototypes".

## Releasing new weights

`scripts/export_release_weights.py` builds release checkpoints from training
checkpoints and checks them against reference code. Its config names local
files, so keep it outside the repository.
