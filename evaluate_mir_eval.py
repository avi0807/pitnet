"""
Note-level evaluation with mir_eval — the metric every AMT paper reports.

Pipeline:
1. Run the model on each test track end-to-end (variable length supported).
2. Decode frame-level (note, onset) predictions into note events using a
   simple onset-anchored decoder:
       - A note starts where onset_prob >= onset_thr AND note_prob >= note_thr.
       - It ends when note_prob falls below note_thr for >= min_off_frames.
3. Score predictions vs ground-truth note intervals with mir_eval.transcription:
       - Onset-only F1 (50ms onset tolerance — the standard).
       - Onset+Offset F1 (50ms onset, 50ms or 20% of duration offset tolerance).

Both metrics are reported per pitch and aggregated.

Ground-truth notes are reconstructed from the preprocessed targets:
    note_targets : (T, 88) — frame activity for each pitch
    onset_targets: (T, 88) — onset frame for each pitch

We treat each contiguous run of `note_targets[:, p] == 1` as one ground-truth
note for pitch p, with start = run start, end = run end.

Usage
-----
    python evaluate_mir_eval.py --ckpt outputs/checkpoints/best.ckpt \\
                                --thresholds outputs/checkpoints/thresholds.json
    python evaluate_mir_eval.py --ckpt ... --note_thr 0.6 --onset_thr 0.4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from dataset import N_HARMONICS, SlakhHCQTDataset, load_stats
from model import N_PITCHES
from train import PITNetLitModule

try:
    import mir_eval  # type: ignore
except ImportError:
    mir_eval = None


# Same as preprocess.py
DEFAULT_SR = 22050
DEFAULT_HOP = 512
DEFAULT_FMIN_MIDI = 21


# ============================================================================
# Track-level inference
# ============================================================================

@torch.inference_mode()
def predict_track(
    model: torch.nn.Module,
    track_dir: Path,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    chunk_frames: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict (note_probs, onset_probs) for a full track.

    We chunk the time axis to keep memory bounded but emit results for the
    whole track. Chunks are non-overlapping at this length (variable T is fine).
    """
    hcqt_full = np.array(np.load(track_dir / "hcqt.npy", mmap_mode="r"),
                         dtype=np.float32)
    # z-score per channel
    hcqt_full = (hcqt_full - mean) / std

    T = hcqt_full.shape[0]
    note_p = np.zeros((T, N_PITCHES), dtype=np.float32)
    onset_p = np.zeros((T, N_PITCHES), dtype=np.float32)

    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    for s in range(0, T, chunk_frames):
        e = min(s + chunk_frames, T)
        # (T_chunk, F, C) -> (1, C, T_chunk, F)
        chunk = np.transpose(hcqt_full[s:e], (2, 0, 1))
        x = torch.from_numpy(np.ascontiguousarray(chunk)).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            out = model(x)
        note_p[s:e] = torch.sigmoid(out["note"]).float().cpu().numpy()[0]
        onset_p[s:e] = torch.sigmoid(out["onset"]).float().cpu().numpy()[0]

    return note_p, onset_p


# ============================================================================
# Decoding: frames -> note events
# ============================================================================

def decode_notes_pred(
    note_probs: np.ndarray,             # (T, P)
    onset_probs: np.ndarray,            # (T, P)
    note_thr: float,
    onset_thr: float,
    min_off_frames: int = 1,
    frames_per_sec: float = DEFAULT_SR / DEFAULT_HOP,
    fmin_midi: int = DEFAULT_FMIN_MIDI,
) -> tuple[np.ndarray, np.ndarray]:
    """Onset-anchored decoder: returns (intervals, pitches).

    intervals : (N, 2) start/end seconds.
    pitches   : (N,) MIDI numbers.
    """
    T, P = note_probs.shape
    intervals: list[tuple[float, float]] = []
    midi_pitches: list[int] = []

    for p in range(P):
        on = onset_probs[:, p] >= onset_thr
        active = note_probs[:, p] >= note_thr
        i = 0
        while i < T:
            if on[i]:
                start = i
                # Walk forward while the note remains active (or grace period).
                off_count = 0
                j = i + 1
                while j < T:
                    if active[j]:
                        off_count = 0
                    else:
                        off_count += 1
                        if off_count >= min_off_frames:
                            break
                    j += 1
                end = j - off_count
                if end > start:
                    intervals.append((start / frames_per_sec, end / frames_per_sec))
                    midi_pitches.append(fmin_midi + p)
                i = max(end, i + 1)
            else:
                i += 1

    if not intervals:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(intervals, dtype=np.float32), np.asarray(midi_pitches, dtype=np.int64)


def decode_notes_truth(
    note_targets: np.ndarray,           # (T, P) binary
    frames_per_sec: float = DEFAULT_SR / DEFAULT_HOP,
    fmin_midi: int = DEFAULT_FMIN_MIDI,
) -> tuple[np.ndarray, np.ndarray]:
    """Each contiguous run of '1's in note_targets[:, p] is one note for pitch p."""
    T, P = note_targets.shape
    intervals: list[tuple[float, float]] = []
    midi_pitches: list[int] = []
    for p in range(P):
        col = note_targets[:, p].astype(bool)
        if not col.any():
            continue
        # Find rising/falling edges.
        diff = np.diff(np.concatenate(([False], col, [False])).astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends):
            if e > s:
                intervals.append((s / frames_per_sec, e / frames_per_sec))
                midi_pitches.append(fmin_midi + p)
    if not intervals:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(intervals, dtype=np.float32), np.asarray(midi_pitches, dtype=np.int64)


# ============================================================================
# mir_eval scoring
# ============================================================================

def score_track(
    pred_intervals: np.ndarray,
    pred_pitches: np.ndarray,
    ref_intervals: np.ndarray,
    ref_pitches: np.ndarray,
) -> dict:
    """Two metrics: onset-only and onset+offset, both at the mir_eval defaults."""
    if mir_eval is None:
        raise RuntimeError(
            "mir_eval not installed. `pip install mir_eval` to compute "
            "note-level F1."
        )

    # mir_eval expects pitches in Hz, not MIDI.
    pred_hz = 440.0 * (2.0 ** ((pred_pitches.astype(np.float64) - 69) / 12.0))
    ref_hz = 440.0 * (2.0 ** ((ref_pitches.astype(np.float64) - 69) / 12.0))

    # Onset-only
    p_on, r_on, f_on, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, pred_intervals, pred_hz,
        onset_tolerance=0.05,
        offset_ratio=None,
    )
    # Onset + offset (50ms onset, 20% offset or 50ms whichever larger)
    p_ono, r_ono, f_ono, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, pred_intervals, pred_hz,
        onset_tolerance=0.05,
        offset_ratio=0.2,
        offset_min_tolerance=0.05,
    )

    return {
        "onset": {
            "precision": float(p_on),
            "recall": float(r_on),
            "f1": float(f_on),
            "n_pred": int(len(pred_intervals)),
            "n_ref": int(len(ref_intervals)),
        },
        "onset_offset": {
            "precision": float(p_ono),
            "recall": float(r_ono),
            "f1": float(f_ono),
        },
    }


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints/best.ckpt")
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--note_thr", type=float, default=None)
    ap.add_argument("--onset_thr", type=float, default=None)
    ap.add_argument("--thresholds", default=None,
                    help="Optional JSON from calibrate_thresholds.py. Overrides "
                         "--note_thr / --onset_thr.")
    ap.add_argument("--min_off_frames", type=int, default=1,
                    help="Frames below note_thr before declaring offset.")
    ap.add_argument("--max_tracks", type=int, default=None,
                    help="Optional cap for quick checks.")
    args = ap.parse_args()

    if mir_eval is None:
        print("ERROR: mir_eval not installed. Run: pip install mir_eval",
              file=sys.stderr)
        return 1

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1

    # Resolve thresholds.
    note_thr = args.note_thr if args.note_thr is not None else 0.5
    onset_thr = args.onset_thr if args.onset_thr is not None else 0.5
    if args.thresholds:
        payload = json.loads(Path(args.thresholds).read_text())
        note_thr = float(payload["note"])
        onset_thr = float(payload["onset"])

    print(f"Decoding thresholds: note_thr={note_thr:.3f} onset_thr={onset_thr:.3f}")

    device = torch.device(args.device)
    print(f"Loading {ckpt_path}")
    lit = PITNetLitModule.load_from_checkpoint(str(ckpt_path), map_location=device)
    lit.eval().to(device)

    # We bypass the chunking dataset and operate on whole tracks directly.
    data_dir = Path(args.data_dir)
    split_dir = data_dir / args.split
    track_dirs = sorted(d for d in split_dir.iterdir()
                        if d.is_dir() and (d / "hcqt.npy").exists())
    if args.max_tracks:
        track_dirs = track_dirs[: args.max_tracks]

    mean, std = load_stats(data_dir / "stats.json")
    print(f"Tracks: {len(track_dirs)}")

    per_track: list[dict] = []
    for td in tqdm(track_dirs, desc="mir_eval", unit="track"):
        note_p, onset_p = predict_track(
            lit.model, td, mean, std, device, chunk_frames=512,
        )
        pred_int, pred_p = decode_notes_pred(
            note_p, onset_p, note_thr=note_thr, onset_thr=onset_thr,
            min_off_frames=args.min_off_frames,
        )
        nt = np.asarray(np.load(td / "note_targets.npy", mmap_mode="r"),
                        dtype=np.float32).reshape(-1, N_PITCHES)
        ref_int, ref_p = decode_notes_truth(nt)
        scores = score_track(pred_int, pred_p, ref_int, ref_p)
        scores["track_id"] = td.name
        per_track.append(scores)

    # Aggregate (macro across tracks).
    def agg(metric: str) -> dict:
        f1 = np.array([t[metric]["f1"] for t in per_track])
        p = np.array([t[metric]["precision"] for t in per_track])
        r = np.array([t[metric]["recall"] for t in per_track])
        return {
            "f1_mean": float(np.mean(f1)),
            "f1_median": float(np.median(f1)),
            "precision_mean": float(np.mean(p)),
            "recall_mean": float(np.mean(r)),
            "n_tracks": len(per_track),
        }

    summary = {
        "thresholds": {"note": note_thr, "onset": onset_thr,
                       "min_off_frames": args.min_off_frames},
        "split": args.split,
        "n_tracks": len(per_track),
        "onset_only": agg("onset"),
        "onset_offset": agg("onset_offset"),
        "per_track": per_track,
    }

    print("\nNote-level mir_eval results")
    print("-" * 60)
    print(f"  Onset-only  F1 (mean):       {summary['onset_only']['f1_mean']:.4f}")
    print(f"  Onset-only  F1 (median):     {summary['onset_only']['f1_median']:.4f}")
    print(f"  Onset+Offset F1 (mean):      {summary['onset_offset']['f1_mean']:.4f}")
    print(f"  Onset+Offset F1 (median):    {summary['onset_offset']['f1_median']:.4f}")
    print(f"  Tracks evaluated:            {len(per_track)}")

    out_path = ckpt_path.parent / f"mir_eval_{args.split}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
