"""
Regenerate onset_targets.npy (with width=1, i.e. 3-frame pulses) and add
offset_targets.npy for each preprocessed track, without touching the HCQT
or note/instrument arrays.

Reads MIDI from the original Slakh root, writes the new label .npy files
into the same per-track directories as the existing preprocessed data.

Why
---
The model was originally trained with single-frame onset pulses and no
offset head. Single-frame onsets are extremely sparse (~0.3% positive)
and offer brittle gradients; widened to 3 frames they're easier to learn.
A dedicated offset head replaces the brittle frame-prob falloff for note
end detection.

This script avoids redoing HCQT (~1.5 hr) by only rewriting the two label
files we need to change.

Usage
-----
    python regen_targets.py \\
        --slakh_root /mnt/d/slakh2100_flac_redux/slakh2100_flac_redux \\
        --preprocessed_root /mnt/d/slakh_preprocessed_v2 \\
        --onset_width 1 --n_jobs 4
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Match preprocess.py exactly.
SR = 22050
HOP_LENGTH = 512
N_PITCHES = 88
FMIN_MIDI = 21


def regenerate_one(
    track_id: str,
    midi_path: str,
    track_out_dir: str,
    onset_width: int,
) -> str:
    """Worker: regenerate onset and offset target arrays for one track."""
    import pretty_midi

    out_dir = Path(track_out_dir)
    if not out_dir.is_dir():
        return f"missing_dir {track_id}"

    hcqt_npy = out_dir / "hcqt.npy"
    if not hcqt_npy.exists():
        return f"missing_hcqt {track_id}"

    # Read T from hcqt.npy header without loading the full array.
    from numpy.lib import format as npy_fmt
    with open(hcqt_npy, "rb") as f:
        version = npy_fmt.read_magic(f)
        shape, _fortran, _dtype = npy_fmt._read_array_header(f, version)
    n_frames = int(shape[0])

    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception as e:
        return f"bad_midi {track_id}: {e}"

    onset = np.zeros((n_frames, N_PITCHES), dtype=np.uint8)
    offset = np.zeros((n_frames, N_PITCHES), dtype=np.uint8)

    frames_per_sec = SR / HOP_LENGTH

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            sf = int(round(note.start * frames_per_sec))
            ef = int(round(note.end * frames_per_sec))
            sf = max(0, min(sf, n_frames - 1))
            ef = max(0, min(ef, n_frames - 1))
            pitch_idx = int(note.pitch) - FMIN_MIDI
            if not (0 <= pitch_idx < N_PITCHES):
                continue

            # Onset: widened pulse centered on sf.
            if onset_width > 0:
                lo = max(0, sf - onset_width)
                hi = min(n_frames, sf + onset_width + 1)
                onset[lo:hi, pitch_idx] = 1
            else:
                onset[sf, pitch_idx] = 1

            # Offset: same widening for symmetry. Skip notes whose end frame
            # equals the start frame (zero-length).
            if ef <= sf:
                continue
            if onset_width > 0:
                lo = max(0, ef - onset_width)
                hi = min(n_frames, ef + onset_width + 1)
                offset[lo:hi, pitch_idx] = 1
            else:
                offset[ef, pitch_idx] = 1

    # Atomic writes (npy_safe pattern: write to .tmp.npy, rename).
    for name, arr in (("onset_targets", onset), ("offset_targets", offset)):
        final = out_dir / f"{name}.npy"
        tmp = out_dir / f"{name}.tmp.npy"
        np.save(tmp, arr, allow_pickle=False)
        os.replace(tmp, final)

    return f"ok {track_id}"


def _worker(args):
    return regenerate_one(*args)


SPLITS = ("train", "validation", "test")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slakh_root", required=True,
                    help="Root containing train/validation/test/<TrackNNNNN>/all_src.mid")
    ap.add_argument("--preprocessed_root", required=True,
                    help="Root with mmap-able per-track .npy directories.")
    ap.add_argument("--onset_width", type=int, default=1,
                    help="Half-width of onset/offset pulses in frames "
                         "(0 = single-frame). Default 1 -> 3-frame pulses.")
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--max_tracks", type=int, default=None)
    args = ap.parse_args()

    slakh_root = Path(args.slakh_root)
    pre_root = Path(args.preprocessed_root)
    if not slakh_root.exists():
        print(f"ERROR: {slakh_root} not found", file=sys.stderr)
        return 1
    if not pre_root.exists():
        print(f"ERROR: {pre_root} not found", file=sys.stderr)
        return 1

    jobs: list[tuple[str, str, str, int]] = []
    for split in SPLITS:
        slakh_split = slakh_root / split
        pre_split = pre_root / split
        if not slakh_split.exists() or not pre_split.exists():
            continue
        for ad in sorted(slakh_split.iterdir()):
            if not ad.is_dir():
                continue
            track_dir = pre_split / ad.name
            midi_path = ad / "all_src.mid"
            if not track_dir.is_dir() or not midi_path.exists():
                continue
            jobs.append((ad.name, str(midi_path), str(track_dir), args.onset_width))

    if args.max_tracks:
        jobs = jobs[: args.max_tracks]

    print(f"Regenerating onset+offset targets for {len(jobs)} tracks "
          f"(onset_width={args.onset_width}, n_jobs={args.n_jobs})")

    counters: dict[str, int] = {}
    first_errors: list[str] = []

    def tally(s: str) -> None:
        head = s.split(" ", 1)[0]
        counters[head] = counters.get(head, 0) + 1
        if head != "ok" and len(first_errors) < 10:
            first_errors.append(s)

    if args.n_jobs <= 1:
        for j in tqdm(jobs, desc="regen", unit="track"):
            tally(_worker(j))
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(_worker, j) for j in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc="regen", unit="track"):
                tally(fut.result())

    print("\nSummary:")
    for k, v in sorted(counters.items()):
        print(f"  {k}: {v}")
    if first_errors:
        print("\nFirst issues:")
        for e in first_errors:
            print(f"  {e}")

    # Drop length-cache JSONs since track lengths haven't changed but inferencing
    # `evaluate_mir_eval.py` etc. won't notice; cache is keyed on track dir.
    return 0 if counters.get("ok", 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
