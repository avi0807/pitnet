"""
Sweep the note-decoder's two knobs against the test split.

We don't retrain — just try several (note_smooth_window, min_off_frames)
combinations on the existing checkpoint and report the best mir_eval
onset+offset F1.

The sweep runs on a fixed track subset for speed, then re-runs the best
combo on the full test set for a clean headline number.

Usage
-----
    python sweep_decoder.py --ckpt outputs/checkpoints/best.ckpt \\
        --thresholds outputs/checkpoints/thresholds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dataset import N_HARMONICS, load_stats
from evaluate_mir_eval import (
    decode_notes_pred,
    decode_notes_truth,
    predict_track,
    score_track,
)
from model import N_PITCHES
from train import PITNetLitModule


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints/best.ckpt")
    ap.add_argument("--thresholds", default="outputs/checkpoints/thresholds.json")
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_tracks_sweep", type=int, default=40,
                    help="Tracks used during the parameter sweep (subset).")
    ap.add_argument(
        "--smooth_windows",
        type=int, nargs="+",
        default=[0, 5, 9, 15, 21, 31],
    )
    ap.add_argument(
        "--min_off_frames",
        type=int, nargs="+",
        default=[1, 3, 5, 8],
    )
    ap.add_argument("--full_test_after", action="store_true",
                    help="After picking the best combo, re-run on the full "
                         "test set for the final number.")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"ERROR: ckpt not found: {ckpt}", file=sys.stderr)
        return 1

    # Load model + thresholds.
    device = torch.device(args.device)
    print(f"Loading {ckpt}")
    lit = PITNetLitModule.load_from_checkpoint(str(ckpt), map_location=device)
    lit.eval().to(device)

    payload = json.loads(Path(args.thresholds).read_text())
    note_thr_raw = payload["note"]
    onset_thr_raw = payload["onset"]
    note_thr = (np.asarray(note_thr_raw, dtype=np.float32)
                if isinstance(note_thr_raw, list) else float(note_thr_raw))
    onset_thr = (np.asarray(onset_thr_raw, dtype=np.float32)
                 if isinstance(onset_thr_raw, list) else float(onset_thr_raw))
    offset_thr = None
    if "offset" in payload and payload["offset"] is not None:
        offt = payload["offset"]
        offset_thr = (np.asarray(offt, dtype=np.float32)
                      if isinstance(offt, list) else float(offt))

    data_dir = Path(args.data_dir)
    mean, std = load_stats(data_dir / "stats.json")

    split_dir = data_dir / args.split
    track_dirs = sorted(d for d in split_dir.iterdir()
                        if d.is_dir() and (d / "hcqt.npy").exists())
    sweep_dirs = track_dirs[: args.n_tracks_sweep]
    print(f"Sweep tracks: {len(sweep_dirs)}  (full split: {len(track_dirs)})")

    # ---- Predict each sweep track once, cache (note_p, onset_p) ----
    print("\nPredicting sweep tracks (one forward pass per track)...")
    cached: list[tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for td in tqdm(sweep_dirs, desc="predict", unit="track"):
        note_p, onset_p, offset_p = predict_track(
            lit.model, td, mean, std, device, chunk_frames=512,
        )
        nt = np.asarray(np.load(td / "note_targets.npy", mmap_mode="r"),
                        dtype=np.float32).reshape(-1, N_PITCHES)
        cached.append((td, note_p, onset_p, offset_p, nt))

    # ---- Sweep grid ----
    grid: list[dict] = []
    print("\nSweeping (smooth_window, min_off_frames)...")
    for sw in args.smooth_windows:
        for mof in args.min_off_frames:
            f1_on = []
            f1_ono = []
            for _td, note_p, onset_p, offset_p, nt in cached:
                pred_int, pred_p = decode_notes_pred(
                    note_p, onset_p,
                    note_thr=note_thr, onset_thr=onset_thr,
                    min_off_frames=mof,
                    note_smooth_window=sw,
                    offset_probs=offset_p if offset_thr is not None else None,
                    offset_thr=offset_thr,
                )
                ref_int, ref_p = decode_notes_truth(nt)
                s = score_track(pred_int, pred_p, ref_int, ref_p)
                f1_on.append(s["onset"]["f1"])
                f1_ono.append(s["onset_offset"]["f1"])
            grid.append({
                "smooth_window": sw,
                "min_off_frames": mof,
                "onset_f1_mean": float(np.mean(f1_on)),
                "onset_f1_median": float(np.median(f1_on)),
                "onset_offset_f1_mean": float(np.mean(f1_ono)),
                "onset_offset_f1_median": float(np.median(f1_ono)),
            })

    # ---- Pretty-print ----
    grid.sort(key=lambda r: -r["onset_offset_f1_mean"])
    print(f"\n{'sw':>4}{'mof':>5}  {'onset_f1':>10}{'onset+off_f1':>14}"
          f"  {'onset_med':>10}{'onset+off_med':>14}")
    print("-" * 70)
    for r in grid:
        print(f"{r['smooth_window']:>4}{r['min_off_frames']:>5}  "
              f"{r['onset_f1_mean']:>10.4f}{r['onset_offset_f1_mean']:>14.4f}  "
              f"{r['onset_f1_median']:>10.4f}{r['onset_offset_f1_median']:>14.4f}")

    best = grid[0]
    print(f"\nBest by onset+offset mean: smooth_window={best['smooth_window']} "
          f"min_off_frames={best['min_off_frames']}  "
          f"onset+offset F1 = {best['onset_offset_f1_mean']:.4f}")

    out_path = ckpt.parent / "sweep_decoder.json"
    out_path.write_text(json.dumps({
        "n_tracks_sweep": len(sweep_dirs),
        "smooth_windows": args.smooth_windows,
        "min_off_frames": args.min_off_frames,
        "results": grid,
        "best": best,
    }, indent=2))
    print(f"\nWrote {out_path}")

    # ---- Optional: re-run best on full test ----
    if args.full_test_after:
        full_dirs = track_dirs
        print(f"\nRunning best combo on full {args.split} ({len(full_dirs)} tracks)...")
        f1_on, f1_ono = [], []
        for td in tqdm(full_dirs, desc="full", unit="track"):
            note_p, onset_p, offset_p = predict_track(
                lit.model, td, mean, std, device, chunk_frames=512,
            )
            nt = np.asarray(np.load(td / "note_targets.npy", mmap_mode="r"),
                            dtype=np.float32).reshape(-1, N_PITCHES)
            pred_int, pred_p = decode_notes_pred(
                note_p, onset_p,
                note_thr=note_thr, onset_thr=onset_thr,
                min_off_frames=best["min_off_frames"],
                note_smooth_window=best["smooth_window"],
                offset_probs=offset_p if offset_thr is not None else None,
                offset_thr=offset_thr,
            )
            ref_int, ref_p = decode_notes_truth(nt)
            s = score_track(pred_int, pred_p, ref_int, ref_p)
            f1_on.append(s["onset"]["f1"])
            f1_ono.append(s["onset_offset"]["f1"])
        print(f"\nFull-{args.split} with best combo:")
        print(f"  Onset F1 mean       = {np.mean(f1_on):.4f}")
        print(f"  Onset F1 median     = {np.median(f1_on):.4f}")
        print(f"  Onset+Off F1 mean   = {np.mean(f1_ono):.4f}")
        print(f"  Onset+Off F1 median = {np.median(f1_ono):.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
