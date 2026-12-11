"""The paper's three decoders: WHOLE1, WHOLE2 and WHOLE2A."""

from whole.models.common import DecoderOutput, sparsemax
from whole.models.whole1 import WHOLE1
from whole.models.whole2 import (
    WHOLE2,
    WHOLE2A,
    OodCalibration,
    OpenSetWithdrawal,
    apply_open_set_withdrawal,
    slide_anchor_difference,
)

__all__ = (
    "WHOLE1",
    "WHOLE2",
    "WHOLE2A",
    "DecoderOutput",
    "OodCalibration",
    "OpenSetWithdrawal",
    "apply_open_set_withdrawal",
    "slide_anchor_difference",
    "sparsemax",
)
