"""Smoke tests for dataset.py.

Runs against synthetic in-memory npz files so it doesn't depend on the full
preprocessing run finishing. To exercise the real dataset, run the __main__
block of dataset.py instead.

    python -m pytest tests/test_dataset_smoke.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import (  # noqa: E402
    AugmentConfig,
    DataModuleConfig,
    DB_FLOOR,
    N_BINS,
    N_HARMONICS,
    N_INSTRUMENTS,
    N_PITCHES,
    SlakhDataModule,
    SlakhHCQTDataset,
    _pitch_shift,
)


def _make_fake_track(path: Path, T: int = 600, pitch_idx: int = 39) -> None:
    """Write one synthetic preprocessed npz with a single sustained note.

    pitch_idx=39 == MIDI 60 (C4). Frequency bin = 39 * 3 + 1 = 118.
    """
    rng = np.random.default_rng(0)
    hcqt = (rng.uniform(low=DB_FLOOR, high=-30.0,
                        size=(T, N_BINS, N_HARMONICS)).astype(np.float32))

    note = np.zeros((T, N_PITCHES), dtype=np.float32)
    onset = np.zeros((T, N_PITCHES), dtype=np.float32)
    offset = np.zeros((T, N_PITCHES), dtype=np.float32)
    inst = np.zeros((T, N_INSTRUMENTS), dtype=np.float32)

    note[:, pitch_idx] = 1.0
    onset[0, pitch_idx] = 1.0
    offset[T - 1, pitch_idx] = 1.0
    inst[:, 0] = 1.0  # piano family

    np.savez_compressed(
        path, hcqt=hcqt,
        note_targets=note, onset_targets=onset,
        offset_targets=offset, instrument_targets=inst,
    )


def _build_fake_dataset_root(tmp_path: Path,
                             n_train: int = 2,
                             n_val: int = 1,
                             n_test: int = 1) -> Path:
    for split, n in (("train", n_train), ("validation", n_val), ("test", n_test)):
        d = tmp_path / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            _make_fake_track(d / f"Track{i:05d}.npz", T=600)

    # Stats: pretend per-channel mean/std were computed.
    stats = {
        "n_samples": 600 * N_BINS * n_train,
        "n_channels": N_HARMONICS,
        "mean": [-50.0] * N_HARMONICS,
        "std": [10.0] * N_HARMONICS,
        "config": {},
    }
    (tmp_path / "stats.json").write_text(json.dumps(stats))
    return tmp_path


def test_train_item_shapes_and_normalization(tmp_path):
    root = _build_fake_dataset_root(tmp_path)
    ds = SlakhHCQTDataset(root, "train", chunk_frames=128,
                          train_chunks_per_track=4,
                          augment=None, seed=0)
    assert len(ds) == 2 * 4
    sample = ds[0]
    assert sample["hcqt"].shape == (N_HARMONICS, 128, N_BINS)
    assert sample["note"].shape == (128, N_PITCHES)
    assert sample["onset"].shape == (128, N_PITCHES)
    assert sample["offset"].shape == (128, N_PITCHES)
    assert sample["instrument"].shape == (128, N_INSTRUMENTS)
    assert sample["instrument_clip"].shape == (N_INSTRUMENTS,)
    for v in sample.values():
        assert v.dtype == torch.float32
    # After z-score with mean=-50, std=10 on values in [-80, -30],
    # the rough range is [-3, +2].
    assert sample["hcqt"].abs().max() < 5.0
    # Track-level instrument target should match max over time of the frame target.
    # (No mixup in this test, so the targets are still binary 0/1.)
    expected = sample["instrument"].max(dim=0).values.float()
    assert torch.equal(sample["instrument_clip"], expected)


def test_val_index_is_deterministic_and_covers_track(tmp_path):
    root = _build_fake_dataset_root(tmp_path, n_val=1)
    ds = SlakhHCQTDataset(root, "validation", chunk_frames=128,
                          hop_frames=128, augment=None)
    # T=600, chunk=128, stride=128 -> floor((600-128)/128) + 1 = 4 chunks
    assert len(ds) == 4
    s0 = ds[0]["hcqt"]
    s0_again = ds[0]["hcqt"]
    assert torch.equal(s0, s0_again)


def test_short_track_is_padded(tmp_path):
    d = tmp_path / "train"
    d.mkdir(parents=True)
    _make_fake_track(d / "Track00000.npz", T=64)  # shorter than chunk
    (tmp_path / "validation").mkdir()
    _make_fake_track(tmp_path / "validation" / "Track99999.npz", T=64)
    (tmp_path / "test").mkdir()
    _make_fake_track(tmp_path / "test" / "Track99998.npz", T=64)
    (tmp_path / "stats.json").write_text(json.dumps({
        "n_samples": 1, "n_channels": N_HARMONICS,
        "mean": [-50.0] * N_HARMONICS, "std": [10.0] * N_HARMONICS, "config": {},
    }))

    ds = SlakhHCQTDataset(tmp_path, "validation", chunk_frames=128, augment=None)
    sample = ds[0]
    assert sample["hcqt"].shape == (N_HARMONICS, 128, N_BINS)


def test_pitch_shift_translates_labels_in_lockstep():
    T, P, F, C = 8, N_PITCHES, N_BINS, N_HARMONICS
    note = np.zeros((T, P), dtype=np.float32)
    onset = np.zeros((T, P), dtype=np.float32)
    offset = np.zeros((T, P), dtype=np.float32)
    note[:, 40] = 1.0
    onset[0, 40] = 1.0
    offset[T - 1, 40] = 1.0
    hcqt = np.full((T, F, C), fill_value=-30.0, dtype=np.float32)  # nonzero baseline
    hcqt[:, 40 * 3 + 1, :] = -10.0                                 # active bin = 121

    h2, n2, o2, off2 = _pitch_shift(hcqt, note, onset, offset, semitones=2)
    # Pitch index moved up by 2; freq bin moved by 2 * 3 = 6.
    assert n2[:, 42].sum() == T
    assert o2[0, 42] == 1.0
    assert off2[T - 1, 42] == 1.0
    assert n2[:, 40].sum() == 0
    # The active bin carried from 121 -> 127.
    assert h2[0, 42 * 3 + 1, 0] == -10.0
    # The vacated low bins (0..5) are filled with the dB floor, NOT zero.
    assert (h2[0, :6, 0] == DB_FLOOR).all()
    # Original bin 121's content is gone (overwritten by what was at bin 115).
    assert h2[0, 40 * 3 + 1, 0] == -30.0


def test_data_module_and_loader_run_one_batch(tmp_path):
    root = _build_fake_dataset_root(tmp_path, n_train=2, n_val=1, n_test=1)
    cfg = DataModuleConfig(
        data_dir=str(root),
        chunk_frames=128,
        train_chunks_per_track=2,
        batch_size=2,
        num_workers=0,  # 0 so pytest doesn't spawn worker procs
        augment=AugmentConfig(),  # leave defaults on
    )
    dm = SlakhDataModule(cfg)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["hcqt"].shape == (2, N_HARMONICS, 128, N_BINS)
    assert batch["note"].shape == (2, 128, N_PITCHES)
    assert batch["onset"].shape == (2, 128, N_PITCHES)
    assert batch["offset"].shape == (2, 128, N_PITCHES)
    assert batch["instrument"].shape == (2, 128, N_INSTRUMENTS)
    assert batch["instrument_clip"].shape == (2, N_INSTRUMENTS)


def test_mixup_combines_two_chunks(tmp_path):
    """Mixup should produce instrument_clip targets richer than either source."""
    # Build a fake dataset where each track has a different instrument set.
    for split, n in (("train", 4), ("validation", 1), ("test", 1)):
        d = tmp_path / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            # Vary which instrument each track activates.
            T = 600
            hcqt = (np.random.default_rng(i).uniform(
                low=-80.0, high=-30.0, size=(T, N_BINS, N_HARMONICS))
                .astype(np.float32))
            note = np.zeros((T, N_PITCHES), dtype=np.float32)
            onset = np.zeros((T, N_PITCHES), dtype=np.float32)
            offset = np.zeros((T, N_PITCHES), dtype=np.float32)
            inst = np.zeros((T, N_INSTRUMENTS), dtype=np.float32)
            note[:, 39 + i] = 1.0
            onset[0, 39 + i] = 1.0
            offset[T - 1, 39 + i] = 1.0
            inst[:, i % N_INSTRUMENTS] = 1.0
            np.savez_compressed(d / f"Track{i:05d}.npz", hcqt=hcqt,
                                note_targets=note, onset_targets=onset,
                                offset_targets=offset, instrument_targets=inst)
    (tmp_path / "stats.json").write_text(json.dumps({
        "n_samples": 1, "n_channels": N_HARMONICS,
        "mean": [-50.0] * N_HARMONICS, "std": [10.0] * N_HARMONICS, "config": {},
    }))

    aug = AugmentConfig(
        pitch_shift_prob=0, freq_mask_prob=0, time_mask_prob=0,
        gain_prob=0, harmonic_mask_prob=0,
        mixup_prob=1.0, mixup_alpha=0.5,
    )
    ds = SlakhHCQTDataset(tmp_path, "train", chunk_frames=128,
                          train_chunks_per_track=4,
                          augment=aug, seed=7)
    # With mixup_prob=1, every train sample mixes two random tracks. Soft
    # labels mean the clip target is no longer strictly {0, 1} — and at least
    # one mix should produce two non-zero classes (mass spread across two
    # instrument labels).
    n_multi_class = 0
    for i in range(8):
        sample = ds[i]
        nonzero = (sample["instrument_clip"] > 1e-6).sum().item()
        if nonzero >= 2:
            n_multi_class += 1
    assert n_multi_class >= 1, "mixup never produced multi-instrument clips"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
