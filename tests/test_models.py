"""WHOLE1, WHOLE2 and WHOLE2A building blocks on synthetic inputs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from whole.errors import ContractError
from whole.inference import (
    ChunkedHaloPredictor,
    active_prototypes,
    tf32_disabled,
    upsample_logits_to_mask,
)
from whole.models import (
    WHOLE1,
    WHOLE2,
    OodCalibration,
    OpenSetWithdrawal,
    apply_open_set_withdrawal,
    sparsemax,
)
from whole.models.common import DecoderOutput


def _grid(rows: int, columns: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((rows, columns, 384))
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float16)


def _params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_parameter_counts_match_the_paper():
    torch.manual_seed(0)
    assert _params(WHOLE1(linear_weight=np.zeros(384), linear_bias=0.0)) == 641_410
    assert _params(WHOLE2()) == 641_089


def test_sparsemax_known_answers():
    p = sparsemax(torch.tensor([[2.0, 0.0], [0.5, 0.0]]))
    torch.testing.assert_close(p, torch.tensor([[1.0, 0.0], [0.75, 0.25]]))
    q = sparsemax(torch.randn(50, 64) * 5)
    torch.testing.assert_close(q.sum(-1), torch.ones(50))
    assert (q >= 0).all() and (q == 0).any()


def test_whole1_shapes_and_linear_start():
    torch.manual_seed(0)
    w = np.random.default_rng(1).standard_normal(384).astype(np.float32)
    model = WHOLE1(linear_weight=w, linear_bias=0.5).eval()
    x = torch.from_numpy(_grid(10, 12)).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        out = model(x)
    assert isinstance(out, DecoderOutput)
    assert out.logits.shape == (1, 10, 12) and out.e_ood is None
    # the context head starts at zero, so the decoder starts as the linear probe
    expected = torch.einsum("bchw,c->bhw", x, torch.from_numpy(w)) + 0.5
    torch.testing.assert_close(out.logits, expected, atol=1e-4, rtol=1e-4)


def test_whole2_outputs_are_sparse_and_bounded():
    torch.manual_seed(0)
    model = WHOLE2().eval()
    x = torch.from_numpy(_grid(9, 11)).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        out = model(x, return_alpha=True)
    assert out.logits.shape == (1, 9, 11)
    assert out.e_ood.shape == (1, 9, 11) and (out.e_ood >= 0).all()
    assert (out.e_ood <= 2).all()  # 1 - cosine
    assert out.prototype_id.dtype in (torch.int64, torch.long)
    assert int(out.prototype_id.max()) < 64
    alpha = out.alpha  # (1, rows, columns, 64)
    assert alpha.shape == (1, 9, 11, 64)
    torch.testing.assert_close(alpha.sum(-1), torch.ones(1, 9, 11), atol=1e-5, rtol=0)
    assert (alpha == 0).float().mean() > 0.5  # sparsemax leaves most weights at zero


def test_chunked_prediction_equals_one_pass():
    torch.manual_seed(0)
    for model in (WHOLE1(linear_weight=np.ones(384) / 20, linear_bias=0.0), WHOLE2()):
        tokens = _grid(23, 7, seed=3)
        one = ChunkedHaloPredictor(model=model, rows=1000).predict(tokens=tokens)
        for rows in (1, 5, 8):
            part = ChunkedHaloPredictor(model=model, rows=rows).predict(tokens=tokens)
            np.testing.assert_allclose(part.logits, one.logits, atol=1e-5)
            if one.e_ood is not None:
                np.testing.assert_allclose(part.e_ood, one.e_ood, atol=1e-5)
                assert part.prototype_id.dtype == np.uint8
        with pytest.raises(ContractError):
            ChunkedHaloPredictor(model=model, halo=model.reach - 1)


def test_prototype_ids_outside_uint8_are_refused():
    class Wide(torch.nn.Module):
        reach = 0

        def forward(self, x):
            b, _, h, w = x.shape
            ids = torch.full((b, h, w), 300, dtype=torch.long)
            return DecoderOutput(torch.zeros(b, h, w), torch.zeros(b, h, w), ids, None)

    with pytest.raises(ContractError, match="0 to 255"):
        ChunkedHaloPredictor(model=Wide()).predict(tokens=_grid(2, 2))


def test_tf32_setting_is_restored():
    def state():
        b = torch.backends
        owners = [
            o for o in (b.cuda.matmul, b.cudnn.conv) if hasattr(o, "fp32_precision")
        ]
        if owners:
            return tuple(o.fp32_precision for o in owners)
        return (b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32)

    before = state()
    with tf32_disabled(allow=True):
        inside = state()
        assert all(v in ("tf32", True) for v in inside)
    assert state() == before
    with pytest.raises(RuntimeError), tf32_disabled(allow=True):
        raise RuntimeError("restored even on error")
    assert state() == before


def test_mask_is_four_times_the_grid():
    z = np.full((3, 5), -1.0, np.float32)
    z[1, 2] = 4.0
    mask = upsample_logits_to_mask(logits=z)
    assert mask.shape == (12, 20)
    assert mask[4:8, 8:12].all() and not mask[:2].any()
    assert upsample_logits_to_mask(logits=np.ones((2, 2), np.float32)).all()


def test_active_prototypes_count_shares():
    ids = np.zeros(1000, np.uint8)
    ids[:4] = 1  # 0.4 %: below the 0.5 % share
    ids[4:20] = 2  # 1.6 %
    assert active_prototypes(prototype_id=ids) == 2


def test_alarm_flags_area_above_cut():
    calibration = OodCalibration(tau_ood=0.4, u_cut_mm2=0.002)
    e = np.zeros((4, 4), np.float32)
    e[0, :2] = 0.5  # 2 tokens of 0.001024 mm2 = 0.002048 mm2
    flag = calibration.flag(e)
    assert flag["u_mm2"] == round(2 * 0.032**2, 3) and flag["flagged"]
    assert not calibration.flag(np.zeros((4, 4)))["flagged"]


def _withdrawal(tau_open: float = 0.3) -> OpenSetWithdrawal:
    return OpenSetWithdrawal(
        anchor_w=np.zeros(384, np.float32),
        anchor_b=0.0,
        global_glass=np.eye(384)[0],
        global_tissue=np.eye(384)[1],
        tau_open=tau_open,
    )


def test_whole2a_can_only_pull_toward_glass():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 5, (20, 20)).astype(np.float32)
    e = rng.uniform(0, 1, (20, 20)).astype(np.float32)
    s = rng.normal(0, 0.1, (20, 20)).astype(np.float32)
    z_open, penalty = apply_open_set_withdrawal(
        logits=z, e_ood=e, s_diff=s, withdrawal=_withdrawal()
    )
    assert (penalty >= 0).all() and (z_open <= z + 1e-6).all()
    # tokens leaning to tissue everywhere: nothing changes
    z_same, penalty = apply_open_set_withdrawal(
        logits=z, e_ood=e, s_diff=-np.abs(s), withdrawal=_withdrawal()
    )
    np.testing.assert_array_equal(z_same, z)
    assert not penalty.any()
    # the paper's worked token: e_loc 0.3844, d 0.147, tau 0.2633; the gate is
    # sigmoid((0.3844 - 0.2633) / 0.015) = sigmoid(8.07) = 0.99969, so the shift
    # is 80 x 0.147 x 0.99969 = 11.756 and z' = 5.90 - 11.756 = -5.856 (paper: -5.86)
    gate = 1 / (1 + np.exp(-(0.3844 - 0.2633) / 0.015))
    z_one, _ = apply_open_set_withdrawal(
        logits=np.full((3, 3), 5.90, np.float32),
        e_ood=np.full((3, 3), 0.3844, np.float32),
        s_diff=np.full((3, 3), 0.147, np.float32),
        withdrawal=_withdrawal(0.2633),
    )
    assert float(z_one[1, 1]) == pytest.approx(5.90 - 80 * 0.147 * gate, abs=1e-4)
    assert round(float(z_one[1, 1]), 2) == -5.86
    with pytest.raises(ContractError):
        apply_open_set_withdrawal(
            logits=z, e_ood=e[:5], s_diff=s, withdrawal=_withdrawal()
        )
