"""
Slakh HCQT dataset for PyTorch.

Reads the v2 preprocessed npz layout produced by `preprocess.py`:

    <data_dir>/
        train/        TrackNNNNN.npz   (hcqt, note_targets, onset_targets, instrument_targets)
        validation/   ...
        test/         ...
        stats.json    per-channel HCQT mean/std over the train split

Each __getitem__ returns a dict of tensors:

    hcqt        : (C=6, T, F=264) float32   — z-score normalized
    note        : (T, 88)         float32   — binary
    onset       : (T, 88)         float32   — binary
    instrument  : (T, 17)         float32   — binary

T = chunk_frames (default 256, ~6 seconds at hop=512, sr=22050).

Training mode draws random crops and (optionally) pitch-shifts and SpecAugments.
Validation/test mode draws deterministic, contiguous, non-overlapping crops.

Pitch shift in HCQT space is a free augmentation: a +k semitone shift means
rolling the frequency axis by +k * bins_per_semitone (= 3) bins and rolling
the pitch label axes by +k. Vacated regions are zero-filled.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# ============================================================================
# Configuration
# ============================================================================

# These match preprocess.py's Config; we re-declare here to keep the
# dataset module self-contained at training time.
N_HARMONICS = 6
N_BINS = 264
BINS_PER_SEMITONE = 3
N_PITCHES = 88
N_INSTRUMENTS = 17
DB_FLOOR = -80.0  # HCQT is dB-scaled, ref=max -> values in [-80, 0]


@dataclass
class AugmentConfig:
    """Augmentation knobs. Set probabilities to 0 to disable any of them."""
    # Pitch shift: integer semitones in [-max_semitones, +max_semitones].
    pitch_shift_prob: float = 0.5
    pitch_shift_max_semitones: int = 5

    # SpecAugment-style frequency masking: zero out contiguous bin block.
    freq_mask_prob: float = 0.5
    freq_mask_max_bins: int = 24
    freq_mask_count: int = 2

    # SpecAugment-style time masking: zero out contiguous frame block.
    time_mask_prob: float = 0.5
    time_mask_max_frames: int = 16
    time_mask_count: int = 2

    # Per-harmonic channel masking. Zeros out a random subset of harmonic
    # channels in HCQT input. Forces robust timbre representation.
    harmonic_mask_prob: float = 0.3
    harmonic_mask_max: int = 2          # at most this many of the 6 channels

    # Gain jitter: add a random dB offset to hcqt before normalization.
    # Range widened from 6 -> 12 dB to span real-world recording level differences.
    gain_prob: float = 0.5
    gain_db_range: float = 12.0  # +/- this many dB

    # Mixup: combine two chunks linearly. Helps both pitch and instrument
    # tasks, and synthesizes new instrument combinations from the existing data.
    mixup_prob: float = 0.5
    mixup_alpha: float = 0.4            # Beta(alpha, alpha) for mixing weight


# ============================================================================
# Stats / normalization
# ============================================================================

def load_stats(stats_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) as float32 arrays of shape (n_channels,)."""
    with open(stats_path) as f:
        s = json.load(f)
    mean = np.asarray(s["mean"], dtype=np.float32)
    std = np.asarray(s["std"], dtype=np.float32)
    if mean.shape != std.shape or mean.shape != (N_HARMONICS,):
        raise ValueError(
            f"stats.json shape mismatch: mean={mean.shape}, std={std.shape}, "
            f"expected ({N_HARMONICS},)"
        )
    # Guard against zero std (would NaN out).
    std = np.maximum(std, 1e-6)
    return mean, std


# ============================================================================
# Augmentation primitives (numpy, applied on a chunk before tensor conversion)
# ============================================================================

def _pitch_shift(
    hcqt: np.ndarray,        # (T, F, C)
    note: np.ndarray,        # (T, P)
    onset: np.ndarray,       # (T, P)
    offset: np.ndarray,      # (T, P)
    semitones: int,
    bins_per_semitone: int = BINS_PER_SEMITONE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift HCQT frequency axis and pitch label axes by `semitones`.

    Vacated bins / pitch slots are zero-filled in the input but for HCQT,
    which is dB-scaled, "zero" means full energy — the right floor is the
    dB floor (-80 dB). Note/onset/offset labels are filled with 0.0 (silence).
    """
    if semitones == 0:
        return hcqt, note, onset, offset

    bin_shift = semitones * bins_per_semitone

    # HCQT: shift along F axis (axis=1), fill with DB_FLOOR.
    shifted_hcqt = np.full_like(hcqt, fill_value=DB_FLOOR)
    if bin_shift > 0:
        if bin_shift < hcqt.shape[1]:
            shifted_hcqt[:, bin_shift:, :] = hcqt[:, :-bin_shift, :]
    else:
        s = -bin_shift
        if s < hcqt.shape[1]:
            shifted_hcqt[:, :-s, :] = hcqt[:, s:, :]

    # Labels: shift along pitch axis (axis=1), fill with 0.0.
    def _shift_label(arr: np.ndarray, n: int) -> np.ndarray:
        out = np.zeros_like(arr)
        if n == 0:
            return arr
        if n > 0:
            if n < arr.shape[1]:
                out[:, n:] = arr[:, :-n]
        else:
            s = -n
            if s < arr.shape[1]:
                out[:, :-s] = arr[:, s:]
        return out

    return (
        shifted_hcqt,
        _shift_label(note, semitones),
        _shift_label(onset, semitones),
        _shift_label(offset, semitones),
    )


def _spec_augment(
    hcqt: np.ndarray,         # (T, F, C)
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero out random contiguous freq and time blocks. In-place safe (we copy)."""
    out = hcqt
    T, F, _ = out.shape

    if cfg.freq_mask_prob > 0 and rng.random() < cfg.freq_mask_prob:
        out = out.copy() if out is hcqt else out
        for _ in range(cfg.freq_mask_count):
            w = int(rng.integers(0, cfg.freq_mask_max_bins + 1))
            if w == 0:
                continue
            f0 = int(rng.integers(0, max(1, F - w)))
            out[:, f0:f0 + w, :] = DB_FLOOR

    if cfg.time_mask_prob > 0 and rng.random() < cfg.time_mask_prob:
        out = out.copy() if out is hcqt else out
        for _ in range(cfg.time_mask_count):
            w = int(rng.integers(0, cfg.time_mask_max_frames + 1))
            if w == 0:
                continue
            t0 = int(rng.integers(0, max(1, T - w)))
            out[t0:t0 + w, :, :] = DB_FLOOR

    return out


def _gain_jitter(
    hcqt: np.ndarray,
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add a random dB offset. HCQT is in dB so this is just scalar addition."""
    if cfg.gain_prob <= 0 or rng.random() >= cfg.gain_prob:
        return hcqt
    db = float(rng.uniform(-cfg.gain_db_range, cfg.gain_db_range))
    return hcqt + db


def _harmonic_mask(
    hcqt: np.ndarray,                   # (T, F, C)
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero out a random subset of harmonic channels (last axis)."""
    if cfg.harmonic_mask_prob <= 0 or rng.random() >= cfg.harmonic_mask_prob:
        return hcqt
    C = hcqt.shape[-1]
    n_drop = int(rng.integers(1, min(cfg.harmonic_mask_max, C - 1) + 1))
    drop_idx = rng.choice(C, size=n_drop, replace=False)
    out = hcqt.copy()
    out[..., drop_idx] = DB_FLOOR
    return out


# ============================================================================
# Core dataset
# ============================================================================

class SlakhHCQTDataset(Dataset):
    """One-track-per-file Slakh HCQT dataset.

    Parameters
    ----------
    data_dir : path to the v2 output root (containing train/ validation/ test/).
    split    : "train" | "validation" | "test".
    chunk_frames : window length in CQT frames.
    hop_frames   : stride between deterministic chunks (val/test only). Defaults to chunk_frames (no overlap).
    train_chunks_per_track : how many random crops per track in training-mode __len__.
    augment  : AugmentConfig or None. If None, augmentation is disabled.
    stats_path : optional override; defaults to data_dir/stats.json.
    seed     : base seed for reproducible epoch-level randomness.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        chunk_frames: int = 256,
        hop_frames: Optional[int] = None,
        train_chunks_per_track: int = 8,
        augment: Optional[AugmentConfig] = None,
        stats_path: Optional[str | Path] = None,
        seed: int = 0,
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"unknown split {split!r}")

        self.data_dir = Path(data_dir)
        self.split = split
        self.chunk_frames = int(chunk_frames)
        self.hop_frames = int(hop_frames) if hop_frames is not None else self.chunk_frames
        self.train_chunks_per_track = int(train_chunks_per_track)
        self.augment = augment if (augment is not None and split == "train") else None
        self.seed = int(seed)

        split_dir = self.data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"split directory not found: {split_dir}")

        # Two storage layouts supported, in priority order:
        #  1. mmap-able directories: <split>/<track_id>/{hcqt,note_targets,...}.npy
        #  2. compressed npz:        <split>/<track_id>.npz
        # Layout (1) is much faster (no decompression per fetch). Convert with
        # `python convert_to_mmap.py --data_dir <data_dir>`.
        track_dirs = sorted(
            d for d in split_dir.iterdir()
            if d.is_dir() and (d / "hcqt.npy").exists()
        )
        if track_dirs:
            self.files: list[Path] = track_dirs
            self.layout = "mmap"
        else:
            self.files = sorted(split_dir.glob("Track*.npz"))
            self.layout = "npz"
        if not self.files:
            raise FileNotFoundError(f"no preprocessed tracks in {split_dir}")

        # Stats (per-channel mean/std for z-score normalization).
        sp = Path(stats_path) if stats_path else self.data_dir / "stats.json"
        if not sp.exists():
            raise FileNotFoundError(
                f"stats.json missing at {sp}. Re-run preprocess.py to compute it."
            )
        self.mean, self.std = load_stats(sp)

        # Track lengths via npz header (no full decompress). Cached per-split.
        cache_path = self.data_dir / f".lengths_{split}.json"
        self.track_lengths: list[int] = self._build_track_lengths(self.files, cache_path)

        # Deterministic index for val/test.
        if split != "train":
            self.det_index: list[tuple[int, int]] = []
            for ti, T in enumerate(self.track_lengths):
                if T < self.chunk_frames:
                    self.det_index.append((ti, 0))   # one short chunk; pad later
                    continue
                for s in range(0, T - self.chunk_frames + 1, self.hop_frames):
                    self.det_index.append((ti, s))
        else:
            self.det_index = []

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _peek_T(path: Path) -> int:
        """Read T (number of frames) without loading the full data array.

        Handles both layouts:
        - mmap dir: read the .npy header of hcqt.npy.
        - npz:      open the zip member and read the embedded .npy header.
        """
        from numpy.lib import format as npy_fmt

        if path.is_dir():
            with open(path / "hcqt.npy", "rb") as f:
                version = npy_fmt.read_magic(f)
                shape, _fortran, _dtype = npy_fmt._read_array_header(f, version)
            return int(shape[0])

        # npz layout: open the zip and read the .npy header from inside.
        import zipfile
        with zipfile.ZipFile(path, "r") as zf:
            with zf.open("hcqt.npy") as f:
                version = npy_fmt.read_magic(f)
                shape, _fortran, _dtype = npy_fmt._read_array_header(f, version)
        return int(shape[0])

    @classmethod
    def _build_track_lengths(
        cls,
        files: Sequence[Path],
        cache_path: Optional[Path] = None,
    ) -> list[int]:
        """Get T per file, using a JSON cache when available."""
        cache: dict[str, int] = {}
        if cache_path is not None and cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text())
            except Exception:
                cache = {}

        lengths: list[int] = []
        dirty = False
        from tqdm import tqdm
        iterator = files
        # Only show progress when we have to actually peek a meaningful number of files.
        to_peek = sum(1 for f in files if str(f) not in cache)
        if to_peek > 50:
            iterator = tqdm(files, desc="indexing", unit="track")

        for f in iterator:
            key = str(f)
            if key in cache:
                lengths.append(cache[key])
                continue
            try:
                T = cls._peek_T(f)
            except Exception as e:
                raise RuntimeError(f"failed to read header from {f}: {e}") from e
            cache[key] = T
            lengths.append(T)
            dirty = True

        if dirty and cache_path is not None:
            try:
                cache_path.write_text(json.dumps(cache))
            except Exception:
                pass  # cache is best-effort; ignore write failures

        return lengths

    def _load_chunk(
        self,
        track_idx: int,
        start: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Slice a (chunk_frames, ...) chunk out of one track. Pads at end if short.

        On the mmap layout the slice goes through np.load(mmap_mode='r'), so
        only the relevant pages are read from disk. The on-disk dtypes may be
        compact (float16 hcqt, uint8 targets) — we always cast back to float32
        on the way out so downstream code is dtype-agnostic.

        Returns (hcqt, note, onset, offset, instrument). For backward
        compatibility, offset_targets.npy is optional: if missing we fall
        back to a zeros array of the right shape.
        """
        path = self.files[track_idx]
        T_chunk = self.chunk_frames

        if self.layout == "mmap":
            arrs = {
                "hcqt": np.load(path / "hcqt.npy", mmap_mode="r"),
                "note": np.load(path / "note_targets.npy", mmap_mode="r"),
                "onset": np.load(path / "onset_targets.npy", mmap_mode="r"),
                "instrument": np.load(path / "instrument_targets.npy", mmap_mode="r"),
            }
            offset_path = path / "offset_targets.npy"
            if offset_path.exists():
                arrs["offset"] = np.load(offset_path, mmap_mode="r")
            else:
                arrs["offset"] = None  # filled below

            T_full = arrs["hcqt"].shape[0]
            end = start + T_chunk
            if end <= T_full:
                hcqt = np.array(arrs["hcqt"][start:end])
                note = np.array(arrs["note"][start:end])
                onset = np.array(arrs["onset"][start:end])
                if arrs["offset"] is not None:
                    offset = np.array(arrs["offset"][start:end])
                else:
                    offset = np.zeros_like(onset)
                inst = np.array(arrs["instrument"][start:end])
            else:
                hcqt_full = np.array(arrs["hcqt"][start:T_full])
                note_full = np.array(arrs["note"][start:T_full])
                onset_full = np.array(arrs["onset"][start:T_full])
                if arrs["offset"] is not None:
                    offset_full = np.array(arrs["offset"][start:T_full])
                else:
                    offset_full = np.zeros_like(onset_full)
                inst_full = np.array(arrs["instrument"][start:T_full])
                pad = T_chunk - hcqt_full.shape[0]
                hcqt = np.pad(hcqt_full, ((0, pad), (0, 0), (0, 0)),
                              mode="constant", constant_values=DB_FLOOR)
                note = np.pad(note_full, ((0, pad), (0, 0)), mode="constant")
                onset = np.pad(onset_full, ((0, pad), (0, 0)), mode="constant")
                offset = np.pad(offset_full, ((0, pad), (0, 0)), mode="constant")
                inst = np.pad(inst_full, ((0, pad), (0, 0)), mode="constant")
        else:
            # Legacy npz path. Decompresses the full array; slow.
            with np.load(path) as data:
                T_full = data["hcqt"].shape[0]
                has_offset = "offset_targets" in data.files
                end = start + T_chunk
                if end <= T_full:
                    hcqt = np.array(data["hcqt"][start:end])
                    note = np.array(data["note_targets"][start:end])
                    onset = np.array(data["onset_targets"][start:end])
                    inst = np.array(data["instrument_targets"][start:end])
                    offset = (np.array(data["offset_targets"][start:end])
                              if has_offset else np.zeros_like(onset))
                else:
                    hcqt_full = np.array(data["hcqt"][start:T_full])
                    note_full = np.array(data["note_targets"][start:T_full])
                    onset_full = np.array(data["onset_targets"][start:T_full])
                    inst_full = np.array(data["instrument_targets"][start:T_full])
                    offset_full = (np.array(data["offset_targets"][start:T_full])
                                   if has_offset else np.zeros_like(onset_full))
                    pad = T_chunk - hcqt_full.shape[0]
                    hcqt = np.pad(hcqt_full, ((0, pad), (0, 0), (0, 0)),
                                  mode="constant", constant_values=DB_FLOOR)
                    note = np.pad(note_full, ((0, pad), (0, 0)), mode="constant")
                    onset = np.pad(onset_full, ((0, pad), (0, 0)), mode="constant")
                    offset = np.pad(offset_full, ((0, pad), (0, 0)), mode="constant")
                    inst = np.pad(inst_full, ((0, pad), (0, 0)), mode="constant")

        # Always emit float32 so augmentations + the model see a consistent dtype.
        return (hcqt.astype(np.float32, copy=False),
                note.astype(np.float32, copy=False),
                onset.astype(np.float32, copy=False),
                offset.astype(np.float32, copy=False),
                inst.astype(np.float32, copy=False))

    def _normalize(self, hcqt: np.ndarray) -> np.ndarray:
        """Per-channel z-score on the channel axis (last)."""
        # hcqt: (T, F, C); broadcast (C,) over the first two dims.
        return (hcqt - self.mean) / self.std

    # -- Dataset protocol ---------------------------------------------------

    def __len__(self) -> int:
        if self.split == "train":
            return len(self.files) * self.train_chunks_per_track
        return len(self.det_index)

    # -- one-chunk pipeline (random or deterministic) ----------------------

    def _draw_random_chunk(self, rng: np.random.Generator):
        """Pick a random (track_idx, start) and load one chunk + per-chunk aug.

        Returns dict of numpy arrays, BEFORE normalization, so that mixup
        (if enabled) can combine the dB-scaled HCQT directly. Normalization
        happens once at the end.
        """
        track_idx = int(rng.integers(0, len(self.files)))
        T_full = self.track_lengths[track_idx]
        if T_full > self.chunk_frames:
            start = int(rng.integers(0, T_full - self.chunk_frames + 1))
        else:
            start = 0

        hcqt, note, onset, offset, inst = self._load_chunk(track_idx, start)

        if self.augment is not None:
            cfg = self.augment
            # Pitch shift
            if cfg.pitch_shift_prob > 0 and rng.random() < cfg.pitch_shift_prob:
                k = int(rng.integers(-cfg.pitch_shift_max_semitones,
                                     cfg.pitch_shift_max_semitones + 1))
                hcqt, note, onset, offset = _pitch_shift(hcqt, note, onset, offset, k)
            # Per-harmonic channel masking (in dB space, before gain jitter)
            hcqt = _harmonic_mask(hcqt, cfg, rng)
            # Gain jitter
            hcqt = _gain_jitter(hcqt, cfg, rng)
            # SpecAugment freq/time masks
            hcqt = _spec_augment(hcqt, cfg, rng)

        return {"hcqt": hcqt, "note": note, "onset": onset,
                "offset": offset, "instrument": inst}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.split == "train":
            # Per-sample RNG keyed by idx + module seed (worker-safe).
            rng = np.random.default_rng(seed=(self.seed * 1_000_003 + idx) & 0xFFFFFFFF)
            sample = self._draw_random_chunk(rng)

            # Mixup: blend with another random chunk, label-by-label.
            if (self.augment is not None
                    and self.augment.mixup_prob > 0
                    and rng.random() < self.augment.mixup_prob):
                # Convert dB to linear amplitude before mixing, then back to dB.
                # This is closer to what physically happens when two sources mix.
                sample2 = self._draw_random_chunk(rng)
                lam = float(rng.beta(self.augment.mixup_alpha, self.augment.mixup_alpha))
                amp1 = np.power(10.0, sample["hcqt"] / 20.0)
                amp2 = np.power(10.0, sample2["hcqt"] / 20.0)
                amp_mix = lam * amp1 + (1.0 - lam) * amp2
                sample["hcqt"] = (20.0 * np.log10(np.maximum(amp_mix, 1e-8)))
                # Labels: linear interpolation (soft labels). Standard mixup,
                # works correctly with BCE: a frame containing 0.5 piano +
                # 0.5 strings will train the model to output ~0.5 for each.
                # Note that for binary 0/1 inputs this collapses cleanly:
                #   both 1: 1.0; both 0: 0.0; mixed: lam or (1-lam).
                for k in ("note", "onset", "offset", "instrument"):
                    sample[k] = (
                        lam * sample[k] + (1.0 - lam) * sample2[k]
                    ).astype(np.float32)
        else:
            track_idx, start = self.det_index[idx]
            hcqt, note, onset, offset, inst = self._load_chunk(track_idx, start)
            sample = {"hcqt": hcqt, "note": note, "onset": onset,
                      "offset": offset, "instrument": inst}

        hcqt = sample["hcqt"]

        # Clip to dB range (mixup / gain may have pushed values outside) and normalize.
        np.clip(hcqt, DB_FLOOR, 0.0, out=hcqt) if hcqt.flags.writeable else \
            np.clip(hcqt, DB_FLOOR, 0.0)
        hcqt = self._normalize(hcqt)

        # (T, F, C) -> (C, T, F) channel-first for Conv2d.
        hcqt_cf = np.transpose(hcqt, (2, 0, 1)).copy()

        # Track-level instrument target: take the max over time of the (possibly
        # soft, after mixup) per-frame target. Keeps soft-label semantics from
        # mixup: if a frame has 0.5 piano, the clip can have 0.5 piano too.
        inst_clip = sample["instrument"].max(axis=0).astype(np.float32)

        return {
            "hcqt":            torch.from_numpy(hcqt_cf),
            "note":            torch.from_numpy(sample["note"]),
            "onset":           torch.from_numpy(sample["onset"]),
            "offset":          torch.from_numpy(sample["offset"]),
            "instrument":      torch.from_numpy(sample["instrument"]),
            "instrument_clip": torch.from_numpy(inst_clip),
        }


# ============================================================================
# DataLoader factory + Lightning DataModule
# ============================================================================

def make_dataloader(
    dataset: SlakhHCQTDataset,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    if shuffle is None:
        shuffle = (dataset.split == "train")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(dataset.split == "train"),
        persistent_workers=(num_workers > 0),
    )


@dataclass
class DataModuleConfig:
    data_dir: str
    chunk_frames: int = 256
    train_chunks_per_track: int = 8
    batch_size: int = 8
    num_workers: int = 4
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    seed: int = 0


class SlakhDataModule:
    """Light wrapper that prepares the three datasets / dataloaders.

    Not a `lightning.pytorch.LightningDataModule` to avoid coupling the dataset
    code to Lightning's lifecycle. Wrap this from a LightningModule's
    train_dataloader/val_dataloader/test_dataloader if you go that route.
    """

    def __init__(self, cfg: DataModuleConfig):
        self.cfg = cfg
        self.train_ds: Optional[SlakhHCQTDataset] = None
        self.val_ds: Optional[SlakhHCQTDataset] = None
        self.test_ds: Optional[SlakhHCQTDataset] = None

    def setup(self):
        c = self.cfg
        self.train_ds = SlakhHCQTDataset(
            c.data_dir, "train",
            chunk_frames=c.chunk_frames,
            train_chunks_per_track=c.train_chunks_per_track,
            augment=c.augment,
            seed=c.seed,
        )
        self.val_ds = SlakhHCQTDataset(
            c.data_dir, "validation",
            chunk_frames=c.chunk_frames,
            augment=None,
            seed=c.seed,
        )
        self.test_ds = SlakhHCQTDataset(
            c.data_dir, "test",
            chunk_frames=c.chunk_frames,
            augment=None,
            seed=c.seed,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return make_dataloader(self.train_ds, self.cfg.batch_size, self.cfg.num_workers)

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return make_dataloader(self.val_ds, self.cfg.batch_size, self.cfg.num_workers,
                               shuffle=False)

    def test_dataloader(self) -> DataLoader:
        assert self.test_ds is not None
        return make_dataloader(self.test_ds, self.cfg.batch_size, self.cfg.num_workers,
                               shuffle=False)


# ============================================================================
# CLI sanity check
# ============================================================================

def _summary(name: str, ds: SlakhHCQTDataset) -> None:
    print(f"{name}: {len(ds.files)} tracks, {len(ds)} chunks "
          f"(chunk_frames={ds.chunk_frames}, layout={ds.layout})")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    ap.add_argument("--chunk_frames", type=int, default=256)
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()

    cfg = DataModuleConfig(
        data_dir=args.data_dir,
        chunk_frames=args.chunk_frames,
        augment=AugmentConfig() if not args.no_augment else AugmentConfig(
            pitch_shift_prob=0, freq_mask_prob=0, time_mask_prob=0, gain_prob=0,
        ),
    )
    dm = SlakhDataModule(cfg)
    dm.setup()
    _summary("train",      dm.train_ds)
    _summary("validation", dm.val_ds)
    _summary("test",       dm.test_ds)

    # Pull one training batch to verify shapes and dtypes.
    loader = dm.train_dataloader()
    batch = next(iter(loader))
    print("\nOne training batch:")
    for k, v in batch.items():
        print(f"  {k:>16}: shape={tuple(v.shape)} dtype={v.dtype}")
    print(f"\nhcqt stats: mean={batch['hcqt'].mean():.3f} std={batch['hcqt'].std():.3f}"
          f" min={batch['hcqt'].min():.2f} max={batch['hcqt'].max():.2f}")
    print(f"note positive rate:            {batch['note'].mean():.5f}")
    print(f"onset positive rate:           {batch['onset'].mean():.5f}")
    print(f"offset positive rate:          {batch['offset'].mean():.5f}")
    print(f"instrument positive rate:      {batch['instrument'].mean():.5f}")
    print(f"instrument_clip positive rate: {batch['instrument_clip'].mean():.5f}")
