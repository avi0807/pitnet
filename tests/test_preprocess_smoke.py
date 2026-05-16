"""Smoke tests for preprocess.py without needing the Slakh dataset.

Run from project root:

    python -m pytest tests/test_preprocess_smoke.py -v

Or directly:

    python tests/test_preprocess_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess import (  # noqa: E402
    Config,
    HCQTExtractor,
    midi_to_targets,
    n_frames_from_audio,
)


def _gpu_available() -> bool:
    try:
        import torch  # noqa: F401
        return torch.cuda.is_available()
    except ImportError:
        return False


def _make_synth_audio(cfg: Config, duration: float = 1.5) -> np.ndarray:
    rng = np.random.default_rng(0)
    return 0.1 * rng.standard_normal(int(cfg.sr * duration)).astype(np.float32)


def test_hcqt_cpu_shape_and_dtype():
    cfg = Config()
    y = _make_synth_audio(cfg)
    expected_T = n_frames_from_audio(y, cfg)

    extractor = HCQTExtractor(cfg, device="cpu")
    hcqt = extractor(y)

    assert hcqt.dtype == np.float32, hcqt.dtype
    assert hcqt.shape == (expected_T, cfg.n_bins, len(cfg.harmonics)), hcqt.shape
    assert np.isfinite(hcqt).all()
    # dB scale with ref=max -> max value should sit at 0
    assert hcqt.max() <= 1e-3


@pytest.mark.skipif(not _gpu_available(), reason="CUDA not available")
def test_hcqt_gpu_matches_cpu_shape():
    cfg = Config()
    y = _make_synth_audio(cfg)
    expected_T = n_frames_from_audio(y, cfg)

    gpu = HCQTExtractor(cfg, device="cuda")
    out = gpu(y)

    assert out.dtype == np.float32
    assert out.shape == (expected_T, cfg.n_bins, len(cfg.harmonics)), out.shape
    assert np.isfinite(out).all()
    assert out.max() <= 1e-3


def test_midi_targets_shapes_and_alignment(tmp_path):
    import pretty_midi

    cfg = Config()
    pm = pretty_midi.PrettyMIDI()

    piano = pretty_midi.Instrument(program=0, is_drum=False)  # GM family 0
    piano.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=0.5))   # C4
    piano.notes.append(pretty_midi.Note(velocity=80, pitch=72, start=0.5, end=1.0))   # C5
    pm.instruments.append(piano)

    drums = pretty_midi.Instrument(program=0, is_drum=True)
    drums.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.1))
    pm.instruments.append(drums)

    midi_path = tmp_path / "tiny.mid"
    pm.write(str(midi_path))

    n_frames = int(round(1.5 * cfg.sr / cfg.hop_length))
    note_t, onset_t, inst_t = midi_to_targets(str(midi_path), n_frames, cfg)

    assert note_t.shape == (n_frames, cfg.n_pitches)
    assert onset_t.shape == (n_frames, cfg.n_pitches)
    assert inst_t.shape == (n_frames, cfg.n_instruments)

    # C4 = MIDI 60 -> bin 60 - 21 = 39
    assert note_t[:, 39].sum() > 0
    assert onset_t[0, 39] == 1.0

    # C5 = MIDI 72 -> bin 51, onset around frame round(0.5 * sr / hop)
    onset_frame = int(round(0.5 * cfg.sr / cfg.hop_length))
    assert onset_t[onset_frame, 51] == 1.0

    # Piano: GM family 0; drums: class 16
    assert inst_t[:, 0].sum() > 0
    assert inst_t[:, cfg.drum_class_idx].sum() > 0

    # Drums must NOT contribute to pitch heads (kick pitch 36 -> bin 15)
    assert note_t[:, 15].sum() == 0


if __name__ == "__main__":
    test_hcqt_cpu_shape_and_dtype()
    print("test_hcqt_cpu_shape_and_dtype: ok")

    if _gpu_available():
        test_hcqt_gpu_matches_cpu_shape()
        print("test_hcqt_gpu_matches_cpu_shape: ok")
    else:
        print("test_hcqt_gpu_matches_cpu_shape: skipped (no CUDA)")

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        test_midi_targets_shapes_and_alignment(Path(d))
    print("test_midi_targets_shapes_and_alignment: ok")
