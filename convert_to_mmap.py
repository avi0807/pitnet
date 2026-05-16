"""
One-time conversion: turn the compressed .npz preprocessed dataset into a
parallel directory of uncompressed, mmap-able .npy files with compact dtypes.

Why
---
Compressed npz cannot be memory-mapped, so every training fetch decompresses
an entire 50 MB track to read 6 seconds of data. Switching to mmap-able
.npy files drops per-fetch cost from ~5 sec to a few ms.

Compaction
----------
HCQT is dB values in [-80, 0]; float16 has more than enough precision.
All three target arrays are strictly binary; uint8 stores them exactly.

Result: ~24 MB / track uncompressed (vs ~50 MB compressed npz) and ~60 GB
total (vs ~81 GB) for the full dataset. The dataset loader casts back to
float32 on the fly when it slices a chunk.

Layouts
-------
Input (from preprocess.py):
    <input_dir>/
        train/        Track00001.npz   (compressed; float32 throughout)
        validation/   ...
        test/         ...
        stats.json

Output:
    <output_dir>/
        train/
            Track00001/
                hcqt.npy                # float16
                note_targets.npy        # uint8
                onset_targets.npy       # uint8
                instrument_targets.npy  # uint8
        ...
        stats.json    (copied)

If --output_dir is omitted, files are written next to the source .npz files
(in-place conversion). Pair with --delete_npz to keep peak disk usage low.

Usage
-----
    # In place on D:, delete each .npz right after its .npy is written:
    python convert_to_mmap.py \
        --input_dir /mnt/d/slakh_preprocessed_v2 \
        --n_jobs 4 \
        --delete_npz
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Source array name -> (dtype to cast to, fill range check).
DTYPE_MAP: dict[str, np.dtype] = {
    "hcqt":               np.float16,    # dB values in [-80, 0]
    "note_targets":       np.uint8,      # binary
    "onset_targets":      np.uint8,      # binary
    "instrument_targets": np.uint8,      # binary
}
SPLITS = ("train", "validation", "test")


def _cast(name: str, arr: np.ndarray) -> np.ndarray:
    target = DTYPE_MAP[name]
    if name == "hcqt":
        # Clip to the dB floor before float16 cast so denorms can't happen.
        clipped = np.clip(arr, -80.0, 0.0)
        return clipped.astype(np.float16, copy=False)
    # Targets: round-trip through bool to be defensive against fp noise.
    return (arr > 0.5).astype(np.uint8, copy=False)


def convert_one(npz_path: str, out_track_dir: str, delete_npz: bool = False) -> str:
    p = Path(npz_path)
    out_dir = Path(out_track_dir)
    track_id = p.stem

    if out_dir.is_dir() and all((out_dir / f"{a}.npy").exists() for a in DTYPE_MAP):
        if delete_npz and p.exists():
            try:
                p.unlink()
            except Exception:
                pass
        return f"skip {track_id}"

    out_dir.mkdir(parents=True, exist_ok=True)

    # Defensive: clean up any orphans from a previous failed run before writing.
    # np.save appends '.npy' if the path doesn't end with it, which previously
    # produced '<name>.npy.tmp.npy' files; nuke them.
    for a in DTYPE_MAP:
        for orphan in (out_dir / f"{a}.tmp.npy",
                       out_dir / f"{a}.npy.tmp",
                       out_dir / f"{a}.npy.tmp.npy"):
            if orphan.exists():
                try:
                    orphan.unlink()
                except Exception:
                    pass

    try:
        with np.load(p) as data:
            for name in DTYPE_MAP:
                arr = _cast(name, np.asarray(data[name]))
                final = out_dir / f"{name}.npy"
                # IMPORTANT: tmp path MUST end in .npy so np.save doesn't add it.
                tmp = out_dir / f"{name}.tmp.npy"
                np.save(tmp, arr, allow_pickle=False)
                os.replace(tmp, final)
        if delete_npz:
            p.unlink()
        return f"ok {track_id}"
    except Exception as e:
        # Cleanup partial files (both correct and historical buggy names).
        for a in DTYPE_MAP:
            for suffix in (".npy", ".tmp.npy", ".npy.tmp", ".npy.tmp.npy"):
                f = out_dir / f"{a}{suffix}"
                if f.exists():
                    try:
                        f.unlink()
                    except Exception:
                        pass
        return f"err {track_id}: {type(e).__name__}: {e}"


def _worker(args):
    return convert_one(*args)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", "--data_dir", required=True,
                    help="Existing preprocessed root with train/validation/test/.")
    ap.add_argument("--output_dir", default=None,
                    help="Destination root. Default: same as --input_dir.")
    ap.add_argument("--n_jobs", type=int, default=1,
                    help="Parallel workers (CPU-bound decompress + cast + write).")
    ap.add_argument("--delete_npz", action="store_true",
                    help="After successful conversion, delete the source .npz.")
    args = ap.parse_args()

    input_dir = Path(os.path.expanduser(args.input_dir))
    output_dir = Path(os.path.expanduser(args.output_dir)) if args.output_dir \
        else input_dir
    if not input_dir.exists():
        print(f"ERROR: input_dir not found: {input_dir}", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, bool]] = []
    for split in SPLITS:
        in_split = input_dir / split
        if not in_split.exists():
            continue
        out_split = output_dir / split
        out_split.mkdir(parents=True, exist_ok=True)
        for f in sorted(in_split.glob("Track*.npz")):
            track_dir = out_split / f.stem
            jobs.append((str(f), str(track_dir), args.delete_npz))

    if not jobs:
        print(f"No Track*.npz files found under {input_dir}.")
        return 1

    print(f"Converting {len(jobs)} tracks.")
    print(f"  input_dir:  {input_dir}")
    print(f"  output_dir: {output_dir}")
    print(f"  n_jobs:     {args.n_jobs}")
    print(f"  delete_npz: {args.delete_npz}")
    print(f"  dtypes:     "
          f"hcqt=float16, note/onset/instrument_targets=uint8")

    counters: dict[str, int] = {}
    first_err: list[str] = []

    def tally(s: str) -> None:
        head = s.split(" ", 1)[0]
        counters[head] = counters.get(head, 0) + 1
        if head == "err" and len(first_err) < 5:
            first_err.append(s)

    if args.n_jobs <= 1:
        for j in tqdm(jobs, desc="convert", unit="track"):
            tally(_worker(j))
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(_worker, j) for j in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc="convert", unit="track"):
                tally(fut.result())

    print("\nSummary:")
    for k, v in sorted(counters.items()):
        print(f"  {k}: {v}")
    if first_err:
        print("\nFirst errors:")
        for e in first_err:
            print(f"  {e}")

    # Copy stats.json so the new output dir is self-sufficient.
    src_stats = input_dir / "stats.json"
    dst_stats = output_dir / "stats.json"
    if src_stats.exists() and src_stats != dst_stats and not dst_stats.exists():
        shutil.copy2(src_stats, dst_stats)
        print(f"\nCopied stats.json -> {dst_stats}")

    # Drop stale length caches; they were keyed to the .npz paths.
    for split in SPLITS:
        cache = output_dir / f".lengths_{split}.json"
        if cache.exists():
            try:
                cache.unlink()
            except Exception:
                pass

    return 0 if counters.get("err", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
