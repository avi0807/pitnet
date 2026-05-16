"""
Run Spotify's basic-pitch on the Slakh test split for an apples-to-apples
note-level comparison.

basic-pitch is instrument-agnostic, so we only score note-level transcription
(no instrument F1). Same mir_eval setup as evaluate_mir_eval.py.

We need the original audio for basic-pitch (it has its own feature extractor).
The script accepts a `--audio_root` pointing at Slakh (where mix.flac lives) and
reads the corresponding ground-truth notes from the preprocessed dataset.

Setup
-----
    pip install basic-pitch tensorflow

If you want to skip the comparison entirely (e.g., no TF in the env), just
don't run this script; the paper can still report our numbers without
basic-pitch's row.

Usage
-----
    python baseline_basic_pitch.py \\
        --audio_root /home/avi/slakh \\
        --preprocessed_root /mnt/d/slakh_preprocessed_v2 \\
        --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from evaluate_mir_eval import decode_notes_truth, score_track
from model import N_PITCHES


def find_audio_path(track_dir: Path) -> Path | None:
    for name in ("mix.flac", "mix.wav"):
        p = track_dir / name
        if p.exists():
            return p
    return None


def _resolve_model_path() -> str:
    """Pick the ONNX weights if present (modern TF breaks the saved-model load),
    otherwise fall back to whatever basic-pitch's default is.
    """
    from basic_pitch import (
        ICASSP_2022_MODEL_PATH,
    )
    # Newer basic-pitch (>=0.4) ships ONNX weights as a sibling. Try common names.
    candidates = [
        Path(str(ICASSP_2022_MODEL_PATH) + ".onnx"),
        Path(str(ICASSP_2022_MODEL_PATH).rsplit("/", 1)[0]) / "nmp.onnx",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(ICASSP_2022_MODEL_PATH)


def predict_with_basic_pitch(audio_path: Path):
    """Returns (intervals, midi_pitches) for a single audio file."""
    # Imported lazily so the rest of the project doesn't depend on tensorflow.
    from basic_pitch.inference import predict

    model_path = predict_with_basic_pitch._model_path  # cached on first call
    _, _, note_events = predict(str(audio_path), model_or_model_path=model_path)

    if not note_events:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    intervals = np.array([(ev[0], ev[1]) for ev in note_events], dtype=np.float32)
    pitches = np.array([int(round(ev[2])) for ev in note_events], dtype=np.int64)
    return intervals, pitches


# Resolve the model path once and cache as a function attribute.
predict_with_basic_pitch._model_path = None  # type: ignore[attr-defined]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_root", required=True,
                    help="Slakh root with train/validation/test/<TrackNNNNN>/mix.flac")
    ap.add_argument("--preprocessed_root", default="/mnt/d/slakh_preprocessed_v2",
                    help="Preprocessed root (used for ground-truth note_targets).")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_tracks", type=int, default=None)
    ap.add_argument("--out", default="outputs/basic_pitch_eval.json")
    args = ap.parse_args()

    audio_split = Path(args.audio_root) / args.split
    pre_split = Path(args.preprocessed_root) / args.split
    if not audio_split.exists():
        print(f"ERROR: {audio_split} not found", file=sys.stderr)
        return 1
    if not pre_split.exists():
        print(f"ERROR: {pre_split} not found (need preprocessed targets)",
              file=sys.stderr)
        return 1

    # Match audio dir <-> preprocessed dir by track id (TrackNNNNN).
    pre_dirs = {d.name: d for d in pre_split.iterdir()
                if d.is_dir() and (d / "note_targets.npy").exists()}

    track_pairs: list[tuple[Path, Path]] = []
    for ad in sorted(audio_split.iterdir()):
        if not ad.is_dir():
            continue
        if ad.name not in pre_dirs:
            continue
        if find_audio_path(ad) is None:
            continue
        track_pairs.append((ad, pre_dirs[ad.name]))

    if args.max_tracks:
        track_pairs = track_pairs[: args.max_tracks]

    if not track_pairs:
        print("No matching (audio, preprocessed) pairs found.", file=sys.stderr)
        return 1

    print(f"Tracks to evaluate: {len(track_pairs)}")
    print("Loading basic-pitch (TensorFlow). First track will be slow.")

    # Resolve the model path once at startup so we get one clear log line.
    predict_with_basic_pitch._model_path = _resolve_model_path()  # type: ignore[attr-defined]
    print(f"basic-pitch model: {predict_with_basic_pitch._model_path}")

    per_track: list[dict] = []
    for ad, pd in tqdm(track_pairs, desc="basic-pitch", unit="track"):
        audio_path = find_audio_path(ad)
        if audio_path is None:
            continue
        try:
            pred_int, pred_p = predict_with_basic_pitch(audio_path)
        except Exception as e:
            print(f"  warning: skipping {ad.name}: {type(e).__name__}: {e}")
            continue
        nt = np.asarray(np.load(pd / "note_targets.npy", mmap_mode="r"),
                        dtype=np.float32).reshape(-1, N_PITCHES)
        ref_int, ref_p = decode_notes_truth(nt)
        scores = score_track(pred_int, pred_p, ref_int, ref_p)
        scores["track_id"] = ad.name
        per_track.append(scores)

    if not per_track:
        print("No tracks scored.", file=sys.stderr)
        return 1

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
        "model": "basic-pitch (Spotify)",
        "split": args.split,
        "n_tracks": len(per_track),
        "onset_only": agg("onset"),
        "onset_offset": agg("onset_offset"),
        "per_track": per_track,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))

    print("\nbasic-pitch on Slakh", args.split)
    print("-" * 60)
    print(f"  Onset-only F1 (mean):     {summary['onset_only']['f1_mean']:.4f}")
    print(f"  Onset-only F1 (median):   {summary['onset_only']['f1_median']:.4f}")
    print(f"  Onset+Offset F1 (mean):   {summary['onset_offset']['f1_mean']:.4f}")
    print(f"  Tracks evaluated:         {len(per_track)}")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
