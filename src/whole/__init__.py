"""WHOLE: WSI Histology Outlining from Latent Embeddings.

Tissue detection on frozen kaiko ViT-S/8 tokens (4 mpp, 32 um): three decoders
from the paper "No Tissue Left Behind".

- ``WHOLE1``: the plain spatial context decoder;
- ``WHOLE2``: the Prototype-based sparse decoder with a built-in 384-d e_ood alarm;
- ``WHOLE2A``: WHOLE2 with zero-retraining open-set glass withdrawal.

Quick use::

    from whole import predict_slide
    result = predict_slide("slide.svs", model="whole2a", out_dir="out/")

``load_model`` gives a ready decoder from the shipped weights; ``predict_tokens``
runs it on a saved token grid. Public names load on first use, so importing
``whole`` stays fast.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "1.0.0"

_HOME = {
    "WHOLE1": "whole.models.whole1",
    "WHOLE2": "whole.models.whole2",
    "WHOLE2A": "whole.models.whole2",
    "load_model": "whole.weights",
    "list_models": "whole.weights",
    "predict_slide": "whole.pipeline",
    "predict_tokens": "whole.pipeline",
    "score_tissue_mask": "whole.evaluation",
    "summarize_scores": "whole.evaluation",
}

__all__ = ("__version__", *sorted(_HOME))


def __getattr__(name: str) -> Any:
    """Import a public name's module on first use."""
    if name not in _HOME:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_HOME[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public names in interactive discovery."""
    return sorted(set(globals()) | set(__all__))
