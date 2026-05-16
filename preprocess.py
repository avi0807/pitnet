"""
Slakh2100 preprocessing v2: HCQT features + factorized targets.

Replaces the legacy `slakh_preprocessing.py` (mel + 8 channels + replicated
instrument target) with a representation tailored for lightweight pitch tasks.

Features
--------
hcqt : (T, 264, 6) float32
    Harmonic Constant-Q Transform. 6 harmonics x 88 semitones x 3 bins/semitone.
    Pitch-aligned: MIDI note `n` always maps to bin (n - 21) * 3 + 1.
    dB-scaled with a per-track reference (max across all harmonics).

Targets (factorized)
--------------------
note_targets       : (T, 88) float32   — MIDI 21..108 frame activity (binary)
onset_targets      : (T, 88) float32   — MIDI 21..108 onset frames (binary)
instrument_targets : (T, 17) float32   — GM family activity per frame (binary)

Instrument classes (17 total):
    0..15  : General MIDI families (program // 8)
        0  Piano,            1  Chromatic Percussion, 2  Organ,
        3  Guitar,           4  Bass,                 5  Strings,
        6  Ensemble,         7  Brass,                8  Reed,
        9  Pipe,            10  Synth Lead,          11  Synth Pad,
       12  Synth Effects,   13  Ethnic,              14  Percussive,
       15  Sound Effects
    16     : Drums

Backends
--------
GPU (default, if a CUDA device is visible): nnAudio.CQT2010v2 — ~10x faster.
CPU fallback: librosa.cqt.
Choose explicitly with --device cuda | cpu.

Slakh layout expected
---------------------
INPUT_DIR/
    train/        TrackNNNNN/ {mix.flac | mix.wav}, all_src.mid, metadata.yaml
    validation/   ...
    test/         ...

Output layout
-------------
OUTPUT_DIR/
    train/        TrackNNNNN.npz
    validation/   TrackNNNNN.npz
    test/         TrackNNNNN.npz
    stats.json    per-channel HCQT mean/std (over train split)

Run
---
    python preprocess.py --input_dir /path/to/slakh2100_flac_redux \
                         --output_dir /path/to/slakh_preprocessed_v2

Optionally:
    --device cuda|cpu|auto  --hop_length 512  --sr 22050  --n_jobs 1
    --test_mode  --max_tracks 10  --onset_width 0
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ============================================================================
# 1. Configuration
# ============================================================================

@dataclass
class Config:
    sr: int = 22050
    hop_length: int = 512          # ~23 ms per frame at sr=22050
    n_bins: int = 264              # 88 semitones * 3 bins/semitone
    bins_per_octave: int = 36      # 12 * 3
    fmin_midi: int = 21            # A0
    harmonics: tuple = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
    n_pitches: int = 88            # MIDI 21..108
    n_instruments: int = 17        # 16 GM families + drums
    drum_class_idx: int = 16

    overwrite: bool = False
    random_seed: int = 42

    # Optional onset target widening (frames). 0 = single-frame onsets.
    onset_width: int = 0

    @property
    def fmin_hz(self) -> float:
        # A0 = 27.5 Hz
        import librosa
        return float(librosa.midi_to_hz(self.fmin_midi))


# ============================================================================
# 2. HCQT extractor (GPU via nnAudio, CPU via librosa)
# ============================================================================

def _max_safe_bins(fmin: float, bins_per_octave: int, sr: int,
                   margin_bins: int = 1) -> int:
    """Largest CQT bin count whose top bin stays strictly below Nyquist.

    nnAudio refuses to build kernels above Nyquist; librosa zero-fills.
    We compute the exact safe bin count and zero-pad up to the configured
    n_bins so all harmonics share a common shape.
    """
    nyquist = sr / 2.0
    if fmin >= nyquist:
        return 0
    # top_bin_freq = fmin * 2^((n_bins - 1) / bpo) < nyquist
    # n_bins - 1 < bpo * log2(nyquist / fmin)
    max_n = math.floor(bins_per_octave * math.log2(nyquist / fmin))
    return max(0, max_n - margin_bins)


class HCQTExtractor:
    """Stateful HCQT extractor that holds CQT kernels for reuse.

    Build once per worker process. Calling `__call__(y)` returns
    a (T, n_bins, n_harmonics) float32 array, dB-scaled with ref=max.

    Per-harmonic bin count is automatically capped below Nyquist; bins
    above Nyquist are zero-padded so all harmonics share the (n_bins) shape.
    """

    def __init__(self, cfg: Config, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self._gpu_modules: Optional[list] = None
        self._torch = None

        # Per-harmonic effective bin count (the rest is zero-padded).
        self._h_bins: list[int] = []
        for h in cfg.harmonics:
            safe = _max_safe_bins(cfg.fmin_hz * h, cfg.bins_per_octave, cfg.sr)
            self._h_bins.append(min(cfg.n_bins, safe))
        # nnAudio also refuses n_bins == 0; guard against pathological configs.
        if any(b <= 0 for b in self._h_bins):
            bad = [(h, b) for h, b in zip(cfg.harmonics, self._h_bins) if b <= 0]
            raise ValueError(
                f"Harmonic(s) {bad} have no valid CQT bins below Nyquist at "
                f"sr={cfg.sr}. Either raise sr or drop those harmonics."
            )

        if device == "cuda":
            try:
                import torch
                from nnAudio.features.cqt import CQT2010v2
            except ImportError as e:
                raise RuntimeError(
                    "GPU backend requested but missing dependency. "
                    "Install with: pip install nnAudio torch"
                ) from e

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "device='cuda' but torch.cuda.is_available() is False"
                )

            self._torch = torch
            modules = []
            for h, eff_bins in zip(cfg.harmonics, self._h_bins):
                m = CQT2010v2(
                    sr=cfg.sr,
                    hop_length=cfg.hop_length,
                    fmin=cfg.fmin_hz * h,
                    n_bins=eff_bins,
                    bins_per_octave=cfg.bins_per_octave,
                    output_format="Magnitude",
                    verbose=False,
                ).to("cuda").eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                modules.append(m)
            self._gpu_modules = modules

    # -- backends -----------------------------------------------------------

    def _pad_to_n_bins(self, arr: np.ndarray) -> np.ndarray:
        """Right-pad bins axis with zeros up to cfg.n_bins."""
        F = arr.shape[0]
        target = self.cfg.n_bins
        if F == target:
            return arr
        if F > target:
            return arr[:target]
        pad_width = ((0, target - F),) + ((0, 0),) * (arr.ndim - 1)
        return np.pad(arr, pad_width, mode="constant", constant_values=0.0)

    def _hcqt_cpu(self, y: np.ndarray) -> np.ndarray:
        import librosa
        cqts = []
        for h, eff_bins in zip(self.cfg.harmonics, self._h_bins):
            cqt = np.abs(librosa.cqt(
                y=y,
                sr=self.cfg.sr,
                hop_length=self.cfg.hop_length,
                fmin=self.cfg.fmin_hz * h,
                n_bins=eff_bins,
                bins_per_octave=self.cfg.bins_per_octave,
            )).astype(np.float32)            # (F_eff, T)
            cqts.append(self._pad_to_n_bins(cqt))   # (n_bins, T)
        return np.stack(cqts, axis=0)         # (H, n_bins, T)

    def _hcqt_gpu(self, y: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            wave = torch.from_numpy(y).float().unsqueeze(0).to("cuda", non_blocking=True)
            outs = []
            for m in self._gpu_modules:
                # CQT2010v2 returns (batch, F_eff, T) magnitude.
                spec = m(wave).squeeze(0).contiguous()      # (F_eff, T)
                arr = spec.detach().cpu().numpy().astype(np.float32, copy=False)
                outs.append(self._pad_to_n_bins(arr))       # (n_bins, T)
            return np.stack(outs, axis=0)                   # (H, n_bins, T)

    # -- public -------------------------------------------------------------

    def __call__(self, y: np.ndarray) -> np.ndarray:
        if self.device == "cuda":
            stack = self._hcqt_gpu(y)
        else:
            stack = self._hcqt_cpu(y)

        # dB scale with shared reference across harmonics.
        import librosa
        ref = float(stack.max()) + 1e-10
        stack_db = librosa.amplitude_to_db(stack, ref=ref).astype(np.float32)

        # Reorder (H, F, T) -> (T, F, H)
        hcqt = np.transpose(stack_db, (2, 1, 0)).copy()
        H = len(self.cfg.harmonics)
        assert hcqt.shape[1] == self.cfg.n_bins and hcqt.shape[2] == H, \
            f"unexpected hcqt shape {hcqt.shape}"
        return hcqt


def n_frames_from_audio(y: np.ndarray, cfg: Config) -> int:
    """Number of CQT frames a librosa-style CQT will emit for audio of length len(y).

    nnAudio matches this when called with default center=True / pad_mode='reflect'.
    """
    return 1 + len(y) // cfg.hop_length


# ============================================================================
# 3. MIDI -> factorized targets
# ============================================================================

def midi_to_targets(
    midi_path: str,
    n_frames: int,
    cfg: Config,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convert MIDI to (note, onset, instrument) targets aligned to CQT frames.

    Returns None on parse failure.
    """
    import pretty_midi

    note_t = np.zeros((n_frames, cfg.n_pitches), dtype=np.float32)
    onset_t = np.zeros((n_frames, cfg.n_pitches), dtype=np.float32)
    inst_t = np.zeros((n_frames, cfg.n_instruments), dtype=np.float32)

    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return None

    frames_per_sec = cfg.sr / cfg.hop_length

    for inst in pm.instruments:
        is_drum = bool(inst.is_drum)
        if is_drum:
            inst_class = cfg.drum_class_idx
        else:
            # General MIDI family = program // 8 (16 families, 0..15)
            inst_class = int(inst.program) // 8
            if not (0 <= inst_class < cfg.drum_class_idx):
                continue

        for note in inst.notes:
            sf = int(round(note.start * frames_per_sec))
            ef = int(round(note.end * frames_per_sec))
            sf = max(0, min(sf, n_frames - 1))
            ef = max(sf + 1, min(ef, n_frames))

            inst_t[sf:ef, inst_class] = 1.0

            if is_drum:
                continue
            pitch_idx = int(note.pitch) - cfg.fmin_midi
            if not (0 <= pitch_idx < cfg.n_pitches):
                continue

            note_t[sf:ef, pitch_idx] = 1.0
            if cfg.onset_width > 0:
                lo = max(0, sf - cfg.onset_width)
                hi = min(n_frames, sf + cfg.onset_width + 1)
                onset_t[lo:hi, pitch_idx] = 1.0
            else:
                onset_t[sf, pitch_idx] = 1.0

    return note_t, onset_t, inst_t


# ============================================================================
# 4. Per-track processing
# ============================================================================

def find_audio_path(track_dir: Path) -> Optional[Path]:
    for name in ("mix.flac", "mix.wav"):
        p = track_dir / name
        if p.exists():
            return p
    return None


def process_track(
    track_dir: str,
    out_path: str,
    cfg_dict: dict,
    extractor: Optional[HCQTExtractor] = None,
) -> str:
    """Process a single Slakh track to a compressed npz file.

    `extractor` is reused across calls in single-process mode. In worker
    processes (multi-process CPU mode), pass None and we'll lazily build one.
    """
    import librosa  # noqa: F401

    cfg = Config(**cfg_dict)
    track_dir = Path(track_dir)
    out_path = Path(out_path)
    track_id = track_dir.name

    if out_path.exists() and not cfg.overwrite:
        return f"skip {track_id}"

    audio_path = find_audio_path(track_dir)
    midi_path = track_dir / "all_src.mid"

    if audio_path is None:
        return f"no_audio {track_id}"
    if not midi_path.exists():
        return f"no_midi {track_id}"

    if extractor is None:
        extractor = HCQTExtractor(cfg, device="cpu")

    try:
        y, _sr = librosa.load(str(audio_path), sr=cfg.sr, mono=True)
        if y.size == 0:
            return f"empty_audio {track_id}"

        hcqt = extractor(y)                        # (T, 264, 6)
        T = hcqt.shape[0]
        del y
        gc.collect()

        targets = midi_to_targets(str(midi_path), T, cfg)
        if targets is None:
            return f"bad_midi {track_id}"
        note_t, onset_t, inst_t = targets

        assert note_t.shape == (T, cfg.n_pitches)
        assert onset_t.shape == (T, cfg.n_pitches)
        assert inst_t.shape == (T, cfg.n_instruments)

        # Atomic write. Note: np.savez_compressed appends ".npz" to any path
        # that doesn't already end in ".npz", so we keep ".npz" as the actual
        # suffix on the temp file (e.g. "Track00001.tmp.npz") to avoid the
        # double-suffix trap.
        tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_path,
            hcqt=hcqt,
            note_targets=note_t,
            onset_targets=onset_t,
            instrument_targets=inst_t,
        )
        os.replace(tmp_path, out_path)

        del hcqt, note_t, onset_t, inst_t
        gc.collect()
        return f"ok {track_id}"

    except Exception as e:
        tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
        for p in (tmp_path, out_path):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        return f"err {track_id}: {type(e).__name__}: {e}"


# Worker top-level function for multiprocessing (CPU mode only).
def _worker_process_track(args):
    track_dir, out_path, cfg_dict = args
    return process_track(track_dir, out_path, cfg_dict, extractor=None)


# ============================================================================
# 5. HCQT statistics over the train split
# ============================================================================

def compute_train_stats(train_dir: Path) -> dict:
    """Per-channel mean/std of HCQT over all train tracks (Welford-style)."""
    files = sorted(train_dir.glob("*.npz"))
    if not files:
        return {}

    n_channels = None
    total = 0
    mean = None
    M2 = None

    for f in tqdm(files, desc="stats", unit="track"):
        try:
            with np.load(f) as data:
                hcqt = data["hcqt"].astype(np.float64)  # (T, F, C)
        except Exception:
            continue

        c = hcqt.shape[-1]
        if n_channels is None:
            n_channels = c
            mean = np.zeros(c, dtype=np.float64)
            M2 = np.zeros(c, dtype=np.float64)

        flat = hcqt.reshape(-1, c)
        n_new = flat.shape[0]
        if n_new == 0:
            continue

        batch_mean = flat.mean(axis=0)
        batch_var = flat.var(axis=0)

        delta = batch_mean - mean
        new_total = total + n_new
        mean = mean + delta * (n_new / new_total)
        M2 = M2 + batch_var * n_new + (delta ** 2) * total * n_new / new_total
        total = new_total

    if total == 0 or mean is None:
        return {}

    var = M2 / total
    std = np.sqrt(np.maximum(var, 1e-12))

    return {
        "n_samples": int(total),
        "n_channels": int(n_channels),
        "mean": mean.astype(np.float32).tolist(),
        "std": std.astype(np.float32).tolist(),
    }


# ============================================================================
# 6. Main
# ============================================================================

SPLITS = ("train", "validation", "test")


def discover_tracks(input_dir: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        split_dir = input_dir / split
        if not split_dir.exists():
            continue
        for child in sorted(split_dir.iterdir()):
            if child.is_dir() and find_audio_path(child) is not None:
                out[split].append(child)
    return out


def resolve_device(arg: str) -> str:
    """Pick 'cuda' or 'cpu' based on user arg + availability."""
    if arg == "cpu":
        return "cpu"
    if arg in ("cuda", "auto"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        if arg == "cuda":
            print("WARNING: --device cuda requested but CUDA not available; "
                  "falling back to CPU.", file=sys.stderr)
        return "cpu"
    raise ValueError(f"unknown --device {arg!r}")


# Defaults for this workstation. WSL path-translates D:\ -> /mnt/d/.
# Override on the command line if you move the data.
DEFAULT_INPUT_DIR = "/mnt/d/slakh2100_flac_redux/slakh2100_flac_redux"
DEFAULT_OUTPUT_DIR = "/mnt/d/slakh_preprocessed_v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default=DEFAULT_INPUT_DIR,
                    help=f"Slakh root containing train/ validation/ test/ "
                         f"(default: {DEFAULT_INPUT_DIR})")
    ap.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR,
                    help=f"Destination for preprocessed .npz files "
                         f"(default: {DEFAULT_OUTPUT_DIR})")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="HCQT backend. auto = use cuda if available.")
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--hop_length", type=int, default=512)
    ap.add_argument("--n_jobs", type=int, default=0,
                    help="CPU worker processes. 0=auto (1 on GPU, "
                         "max(1, cpu_count//2) on CPU). Ignored on GPU.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--onset_width", type=int, default=0,
                    help="Frames of symmetric onset widening (0 = single frame)")
    ap.add_argument("--test_mode", action="store_true")
    ap.add_argument("--max_tracks", type=int, default=4)
    ap.add_argument("--skip_stats", action="store_true")
    args = ap.parse_args()

    cfg = Config(
        sr=args.sr,
        hop_length=args.hop_length,
        overwrite=args.overwrite,
        onset_width=args.onset_width,
    )
    np.random.seed(cfg.random_seed)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists():
        print(f"ERROR: input_dir not found: {input_dir}", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        (output_dir / s).mkdir(exist_ok=True)

    device = resolve_device(args.device)
    if device == "cuda":
        n_jobs = 1  # one CUDA context only
        if args.n_jobs not in (0, 1):
            print("NOTE: ignoring --n_jobs on GPU (single process).")
    else:
        n_jobs = args.n_jobs if args.n_jobs > 0 else max(1, (os.cpu_count() or 2) // 2)

    print("Configuration:")
    for k, v in asdict(cfg).items():
        print(f"  {k}: {v}")
    print(f"  device:     {device}")
    print(f"  n_jobs:     {n_jobs}")
    print(f"  input_dir:  {input_dir}")
    print(f"  output_dir: {output_dir}")

    print("\nScanning tracks...")
    tracks = discover_tracks(input_dir)
    total = sum(len(v) for v in tracks.values())
    print(f"Found tracks: train={len(tracks['train'])}, "
          f"validation={len(tracks['validation'])}, test={len(tracks['test'])} "
          f"(total {total})")
    if total == 0:
        print("ERROR: no tracks discovered. Expected layout: "
              "<input_dir>/{train,validation,test}/TrackNNNNN/", file=sys.stderr)
        return 1

    if args.test_mode:
        for s in SPLITS:
            tracks[s] = tracks[s][: args.max_tracks]
        new_total = sum(len(v) for v in tracks.values())
        print(f"TEST MODE: processing only {new_total} tracks "
              f"({args.max_tracks} per split)")

    jobs: list[tuple[Path, Path]] = []
    for split in SPLITS:
        for td in tracks[split]:
            out_path = output_dir / split / f"{td.name}.npz"
            jobs.append((td, out_path))

    cfg_dict = asdict(cfg)
    counters: dict[str, int] = {}
    first_errors: list[str] = []

    def tally(status: str) -> None:
        head = status.split(" ", 1)[0]
        counters[head] = counters.get(head, 0) + 1
        if head not in ("ok", "skip") and len(first_errors) < 10:
            first_errors.append(status)

    if device == "cuda" or n_jobs == 1:
        # Single process: build extractor once, reuse for every track.
        extractor = HCQTExtractor(cfg, device=device)

        # Print effective bin counts so the Nyquist truncation is visible.
        print("\nHarmonic bin allocation (zero-padded to n_bins):")
        for h, eff in zip(cfg.harmonics, extractor._h_bins):
            top = cfg.fmin_hz * h * (2 ** ((eff - 1) / cfg.bins_per_octave))
            tag = " (truncated)" if eff < cfg.n_bins else ""
            print(f"  h={h:>4}: {eff:3d}/{cfg.n_bins} bins, top {top:>7.1f} Hz{tag}")
        print()

        for td, out_path in tqdm(jobs, desc="preprocess", unit="track"):
            status = process_track(str(td), str(out_path), cfg_dict, extractor)
            tally(status)
    else:
        # CPU multiprocessing.
        worker_args = [(str(td), str(out_path), cfg_dict) for td, out_path in jobs]
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(_worker_process_track, wa) for wa in worker_args]
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc="preprocess", unit="track"):
                tally(fut.result())

    print("\nSummary:")
    for k, v in sorted(counters.items()):
        print(f"  {k}: {v}")
    if first_errors:
        print("\nFirst errors:")
        for e in first_errors:
            print(f"  {e}")

    if not args.skip_stats:
        print("\nComputing HCQT stats over train split...")
        stats = compute_train_stats(output_dir / "train")
        if stats:
            stats["config"] = cfg_dict
            with open(output_dir / "stats.json", "w") as f:
                json.dump(stats, f, indent=2)
            print(f"Saved stats.json ({stats['n_samples']:,} samples)")
        else:
            print("WARNING: no train tracks found, skipping stats.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
