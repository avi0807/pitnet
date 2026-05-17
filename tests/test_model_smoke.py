"""Smoke tests for model.py.

Run from project root:

    python -m pytest tests/test_model_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import (  # noqa: E402
    N_BINS,
    N_HARMONICS,
    N_INSTRUMENTS,
    N_PITCHES,
    ModelConfig,
    PITNet,
    count_parameters,
)


def test_forward_shapes_default_config():
    model = PITNet().eval()
    x = torch.randn(2, N_HARMONICS, 64, N_BINS)
    with torch.inference_mode():
        out = model(x)
    assert set(out.keys()) == {"note", "onset", "offset", "instrument", "instrument_clip"}
    assert out["note"].shape == (2, 64, N_PITCHES)
    assert out["onset"].shape == (2, 64, N_PITCHES)
    assert out["offset"].shape == (2, 64, N_PITCHES)
    assert out["instrument"].shape == (2, 64, N_INSTRUMENTS)
    assert out["instrument_clip"].shape == (2, N_INSTRUMENTS)
    for v in out.values():
        assert v.dtype == torch.float32
        assert torch.isfinite(v).all()


def test_handles_variable_time_dimension():
    model = PITNet().eval()
    for T in (37, 128, 251, 512):
        x = torch.randn(1, N_HARMONICS, T, N_BINS)
        with torch.inference_mode():
            out = model(x)
        assert out["note"].shape == (1, T, N_PITCHES)
        assert out["onset"].shape == (1, T, N_PITCHES)
        assert out["offset"].shape == (1, T, N_PITCHES)
        assert out["instrument"].shape == (1, T, N_INSTRUMENTS)
        assert out["instrument_clip"].shape == (1, N_INSTRUMENTS)


def test_freq_to_pitch_initialized_with_identity_prior():
    model = PITNet()
    w = model.freq_to_pitch.weight.detach()       # (N_PITCHES, N_BINS)
    # Each pitch's three "owned" freq bins should have weight near 1/3.
    for p in (0, 40, 87):
        owned = w[p, p * 3 : p * 3 + 3]
        assert (owned > 0.2).all(), f"pitch {p} owned bins too small: {owned}"
        # Bins outside the owned window should be much smaller.
        unowned = torch.cat([w[p, : p * 3], w[p, p * 3 + 3 :]])
        assert unowned.abs().mean() < 0.1


def test_param_budget_is_lightweight():
    model = PITNet()
    trainable, _ = count_parameters(model)
    # Lightweight target: comfortably under 3M, ideally under 1M.
    assert trainable < 3_000_000, f"too heavy: {trainable:,}"
    # Also assert lower bound to catch accidental layer drops.
    assert trainable > 200_000, f"suspiciously small: {trainable:,}"


def test_backward_pass_runs_and_grads_flow():
    model = PITNet()
    model.train()
    x = torch.randn(2, N_HARMONICS, 32, N_BINS, requires_grad=False)
    target_note = torch.zeros(2, 32, N_PITCHES)
    target_onset = torch.zeros(2, 32, N_PITCHES)
    target_offset = torch.zeros(2, 32, N_PITCHES)
    target_inst = torch.zeros(2, 32, N_INSTRUMENTS)
    target_clip = torch.zeros(2, N_INSTRUMENTS)

    out = model(x)
    bce = torch.nn.BCEWithLogitsLoss()
    loss = (bce(out["note"], target_note)
            + bce(out["onset"], target_onset)
            + bce(out["offset"], target_offset)
            + bce(out["instrument"], target_inst)
            + bce(out["instrument_clip"], target_clip))
    loss.backward()

    grads = [p.grad for p in model.stem.parameters() if p.grad is not None]
    assert grads, "no grads in stem"
    assert all(torch.isfinite(g).all() for g in grads)


def test_input_validation_rejects_wrong_channels():
    model = PITNet().eval()
    x = torch.randn(1, 3, 64, N_BINS)
    with pytest.raises(ValueError):
        model(x)


def test_input_validation_rejects_wrong_freq():
    model = PITNet().eval()
    x = torch.randn(1, N_HARMONICS, 64, 128)
    with pytest.raises(ValueError):
        model(x)


def test_smaller_config_works():
    cfg = ModelConfig(
        stem_channels=16,
        backbone_channels=(24, 32),
        freq_dilations=(1, 2),
        inst_channels=64,
        inst_conformer_blocks=1,
    )
    model = PITNet(cfg).eval()
    x = torch.randn(1, N_HARMONICS, 64, N_BINS)
    with torch.inference_mode():
        out = model(x)
    assert out["note"].shape == (1, 64, N_PITCHES)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
