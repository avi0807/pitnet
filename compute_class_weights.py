"""
Compute per-class pos_weight for the instrument frame head from the train split.

pos_weight is what BCEWithLogitsLoss multiplies positive logits by, effectively
upweighting the gradient for rare classes. The standard formula is:

    pos_weight[c] = neg_count[c] / pos_count[c]

For a class that's positive 0.5% of the time, this is ~200; for a class that's
positive 50% of the time, this is ~1.

We clip the upper bound so very-rare classes don't dominate. Default cap = 50.

The result is saved to <data_dir>/class_weights.json so train.py can reload it.

Usage
-----
    python compute_class_weights.py --data_dir /mnt/d/slakh_preprocessed_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max_pos_weight", type=float, default=50.0,
                    help="Clip pos_weight at this value to avoid runaway weights "
                         "from extremely rare classes.")
    ap.add_argument("--out", default=None,
                    help="Output path for the JSON. Default: <data_dir>/class_weights.json.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    split_dir = data_dir / args.split
    if not split_dir.exists():
        print(f"ERROR: {split_dir} not found.", file=sys.stderr)
        return 1

    # Track-level mmap layout: <split>/<track_id>/instrument_targets.npy
    track_dirs = sorted(d for d in split_dir.iterdir()
                        if d.is_dir() and (d / "instrument_targets.npy").exists())
    if not track_dirs:
        print(f"ERROR: no track dirs found under {split_dir}.", file=sys.stderr)
        return 1

    pos_count: np.ndarray | None = None
    total_frames = 0

    for td in tqdm(track_dirs, desc="counting", unit="track"):
        arr = np.load(td / "instrument_targets.npy", mmap_mode="r")
        # arr shape: (T, n_instruments). dtype may be uint8.
        if pos_count is None:
            pos_count = np.zeros(arr.shape[-1], dtype=np.int64)
        pos_count += (np.asarray(arr) > 0).sum(axis=0).astype(np.int64)
        total_frames += arr.shape[0]

    assert pos_count is not None
    neg_count = total_frames - pos_count
    raw_pos_weight = neg_count / np.maximum(pos_count, 1)
    pos_rate = pos_count / max(total_frames, 1)

    capped = np.minimum(raw_pos_weight, args.max_pos_weight).astype(np.float32)

    out_path = Path(args.out) if args.out else (data_dir / "class_weights.json")
    payload = {
        "n_classes": int(pos_count.shape[0]),
        "total_frames": int(total_frames),
        "max_pos_weight_cap": float(args.max_pos_weight),
        "pos_count": pos_count.tolist(),
        "neg_count": neg_count.tolist(),
        "pos_rate": pos_rate.tolist(),
        "pos_weight_raw": raw_pos_weight.tolist(),
        "pos_weight_capped": capped.tolist(),
    }
    out_path.write_text(json.dumps(payload, indent=2))

    # Pretty-print summary.
    print(f"\nWrote {out_path}")
    print(f"\nTotal frames: {total_frames:,}")
    print(f"\n{'class':>4}  {'pos_rate':>10}  {'raw_pw':>10}  {'capped_pw':>12}")
    for i, (rate, raw, cap) in enumerate(zip(pos_rate, raw_pos_weight, capped)):
        flag = " *" if raw > args.max_pos_weight else "  "
        print(f"{i:>4}  {rate * 100:>9.2f}%  {raw:>10.2f}  {cap:>12.2f}{flag}")
    print("\n* = capped at --max_pos_weight")
    return 0


if __name__ == "__main__":
    sys.exit(main())
