"""Quick inspector for a single preprocessed .npz file.

Usage:
    python inspect_npz.py path/to/train_Track01333.npz
"""
import sys
import numpy as np
from pathlib import Path


def inspect(path: str) -> None:
    p = Path(path)
    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    print(f"File: {p}")
    print(f"Size on disk: {p.stat().st_size / 1024**2:.2f} MB\n")

    data = np.load(str(p))
    keys = list(data.keys())
    print(f"Keys in archive ({len(keys)}): {keys}\n")

    for k in keys:
        arr = data[k]
        print(f"  {k}")
        print(f"    shape: {arr.shape}")
        print(f"    dtype: {arr.dtype}")
        print(f"    min/max: {float(arr.min()):.4f} / {float(arr.max()):.4f}")
        print(f"    mean: {float(arr.mean()):.4f}")
        # For binary targets, report positive rate
        unique_vals = np.unique(arr) if arr.size < 10_000_000 else None
        if unique_vals is not None and len(unique_vals) <= 5:
            print(f"    unique values: {unique_vals.tolist()}")
            if set(unique_vals.tolist()).issubset({0.0, 1.0}):
                print(f"    positive rate: {float(arr.mean()):.6f}")
        print()

    # Schema sanity checks. Supports both the v1 and v2 layouts.
    v2 = {
        "hcqt":               (None, 264, 6),
        "note_targets":       (None, 88),
        "onset_targets":      (None, 88),
        "instrument_targets": (None, 17),
    }
    v1 = {
        "audio_features":     (None, 264, 8),
        "note_targets":       (None, 264, 1),
        "onset_targets":      (None, 264, 1),
        "instrument_targets": (None, 264, 34),
    }
    expected = v2 if "hcqt" in keys else v1
    label = "v2 (HCQT)" if expected is v2 else "v1 (mel)"
    print(f"Schema check ({label}):")
    for k, exp in expected.items():
        if k not in keys:
            print(f"  MISSING: {k}")
            continue
        actual = data[k].shape
        ok = (
            len(actual) == len(exp)
            and all(e is None or a == e for a, e in zip(actual, exp))
        )
        flag = "ok" if ok else "MISMATCH"
        exp_str = "(" + ",".join("T" if e is None else str(e) for e in exp) + ")"
        print(f"  {flag}: {k} -> expected {exp_str}, got {actual}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_npz.py <file.npz>")
        sys.exit(1)
    inspect(sys.argv[1])
