"""
Per-class threshold calibration for the trained model.

Sweeps a fine grid of sigmoid thresholds on the validation split, picking the
threshold that maximizes F1 per class (for the multi-label heads) or globally
(for the single-binary heads). Saves to <ckpt_dir>/thresholds.json and
re-evaluates the test split using the calibrated thresholds.

The streaming sweep accumulates TP/FP/FN at every candidate threshold in one
pass, so memory is bounded regardless of dataset size.

Usage
-----
    python calibrate_thresholds.py --ckpt outputs/checkpoints/best.ckpt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SlakhHCQTDataset
from evaluate import INSTRUMENT_NAMES, _fmt_pct
from model import N_INSTRUMENTS, N_PITCHES
from train import PITNetLitModule


# ============================================================================
# Streaming sweep
# ============================================================================

class ThresholdSweep:
    """TP/FP/FN at K thresholds * C classes, accumulated across batches.

    Stores three (K, C) int64 arrays. Memory is K * C * 24 bytes — tiny.
    """

    def __init__(self, n_classes: int, thresholds: np.ndarray):
        self.n = int(n_classes)
        self.thr = np.asarray(thresholds, dtype=np.float32)
        K = len(self.thr)
        self.tp = np.zeros((K, self.n), dtype=np.int64)
        self.fp = np.zeros((K, self.n), dtype=np.int64)
        self.fn = np.zeros((K, self.n), dtype=np.int64)
        self.total = 0

    def update(self, probs: np.ndarray, targets: np.ndarray) -> None:
        """probs, targets: (..., C). probs are sigmoid outputs, targets are binary."""
        flat_p = probs.reshape(-1, self.n)
        flat_t = (targets.reshape(-1, self.n) > 0.5)
        self.total += flat_p.shape[0]
        for i, t in enumerate(self.thr):
            pred = flat_p >= t
            self.tp[i] += (pred & flat_t).sum(axis=0)
            self.fp[i] += (pred & ~flat_t).sum(axis=0)
            self.fn[i] += (~pred & flat_t).sum(axis=0)

    # -- aggregates ---------------------------------------------------------

    def f1_grid(self) -> np.ndarray:
        """(K, C) F1 grid."""
        eps = 1e-12
        precision = self.tp / np.maximum(self.tp + self.fp, eps)
        recall = self.tp / np.maximum(self.tp + self.fn, eps)
        return 2 * precision * recall / np.maximum(precision + recall, eps)

    def best_per_class(self) -> tuple[np.ndarray, np.ndarray]:
        f1 = self.f1_grid()                       # (K, C)
        idx = f1.argmax(axis=0)                   # (C,)
        return self.thr[idx], f1[idx, np.arange(self.n)]

    def best_micro(self) -> tuple[float, float]:
        """Single threshold maximizing micro F1 across all classes."""
        eps = 1e-12
        tp = self.tp.sum(axis=1)
        fp = self.fp.sum(axis=1)
        fn = self.fn.sum(axis=1)
        precision = tp / np.maximum(tp + fp, eps)
        recall = tp / np.maximum(tp + fn, eps)
        f1 = 2 * precision * recall / np.maximum(precision + recall, eps)
        i = int(f1.argmax())
        return float(self.thr[i]), float(f1[i])


# ============================================================================
# Inference
# ============================================================================

@torch.inference_mode()
def run_split(
    lit: PITNetLitModule,
    loader: DataLoader,
    device: torch.device,
    sweeps: dict[str, ThresholdSweep],
) -> None:
    """Stream the dataloader once, updating each task's ThresholdSweep."""
    lit.eval()
    lit.to(device)
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    for batch in tqdm(loader, desc="sweep", unit="batch"):
        hcqt = batch["hcqt"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            out = lit.model(hcqt)

        probs = {
            "note":            torch.sigmoid(out["note"]).float().cpu().numpy(),
            "onset":           torch.sigmoid(out["onset"]).float().cpu().numpy(),
            "instrument":      torch.sigmoid(out["instrument"]).float().cpu().numpy(),
            "instrument_clip": torch.sigmoid(out["instrument_clip"]).float().cpu().numpy(),
        }
        targets = {
            "note":            batch["note"].numpy(),
            "onset":           batch["onset"].numpy(),
            "instrument":      batch["instrument"].numpy(),
            "instrument_clip": batch["instrument_clip"].numpy(),
        }
        for task, sweep in sweeps.items():
            sweep.update(probs[task], targets[task])


# ============================================================================
# Test-time evaluation with given thresholds
# ============================================================================

class FixedThreshStats:
    """Same shape as ThresholdSweep but with one fixed threshold per class."""

    def __init__(self, thresholds: np.ndarray):
        self.thr = np.asarray(thresholds, dtype=np.float32)
        self.n = len(self.thr)
        self.tp = np.zeros(self.n, dtype=np.int64)
        self.fp = np.zeros(self.n, dtype=np.int64)
        self.fn = np.zeros(self.n, dtype=np.int64)
        self.total = 0

    def update(self, probs: np.ndarray, targets: np.ndarray) -> None:
        flat_p = probs.reshape(-1, self.n)
        flat_t = (targets.reshape(-1, self.n) > 0.5)
        self.total += flat_p.shape[0]
        pred = flat_p >= self.thr
        self.tp += (pred & flat_t).sum(axis=0)
        self.fp += (pred & ~flat_t).sum(axis=0)
        self.fn += (~pred & flat_t).sum(axis=0)

    def metrics(self) -> dict:
        eps = 1e-12
        precision = self.tp / np.maximum(self.tp + self.fp, eps)
        recall = self.tp / np.maximum(self.tp + self.fn, eps)
        f1 = 2 * precision * recall / np.maximum(precision + recall, eps)

        # Micro
        tp_s, fp_s, fn_s = self.tp.sum(), self.fp.sum(), self.fn.sum()
        m_p = tp_s / max(tp_s + fp_s, eps)
        m_r = tp_s / max(tp_s + fn_s, eps)
        m_f1 = 2 * m_p * m_r / max(m_p + m_r, eps)

        return {
            "macro": {
                "f1": float(f1.mean()),
                "precision": float(precision.mean()),
                "recall": float(recall.mean()),
            },
            "micro": {"f1": float(m_f1), "precision": float(m_p), "recall": float(m_r)},
            "per_class": [
                {"f1": float(f1[i]), "precision": float(precision[i]),
                 "recall": float(recall[i]),
                 "support": int(self.tp[i] + self.fn[i])}
                for i in range(self.n)
            ],
        }


@torch.inference_mode()
def eval_with_thresholds(
    lit: PITNetLitModule,
    loader: DataLoader,
    device: torch.device,
    thresholds: dict,
) -> dict:
    """Streaming eval at the calibrated thresholds."""
    stats: dict[str, FixedThreshStats] = {}
    # Wrap scalar thresholds (note, onset) as 1-class arrays for uniformity.
    for task, thr in thresholds.items():
        thr_arr = np.atleast_1d(np.asarray(thr, dtype=np.float32))
        stats[task] = FixedThreshStats(thr_arr)

    lit.eval()
    lit.to(device)
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    for batch in tqdm(loader, desc="eval", unit="batch"):
        hcqt = batch["hcqt"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            out = lit.model(hcqt)
        probs = {
            "note":            torch.sigmoid(out["note"]).float().cpu().numpy(),
            "onset":           torch.sigmoid(out["onset"]).float().cpu().numpy(),
            "instrument":      torch.sigmoid(out["instrument"]).float().cpu().numpy(),
            "instrument_clip": torch.sigmoid(out["instrument_clip"]).float().cpu().numpy(),
        }
        targets = {
            "note":            batch["note"].numpy(),
            "onset":           batch["onset"].numpy(),
            "instrument":      batch["instrument"].numpy(),
            "instrument_clip": batch["instrument_clip"].numpy(),
        }
        for task in stats:
            # For scalar-thr tasks, reshape to (..., 1) for FixedThreshStats.
            p, t = probs[task], targets[task]
            if stats[task].n == 1 and p.ndim > 1 and p.shape[-1] != 1:
                p = p.reshape(-1, 1)
                t = t.reshape(-1, 1)
            stats[task].update(p, t)

    return {task: s.metrics() for task, s in stats.items()}


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints/best.ckpt")
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_thresholds", type=int, default=37,
                    help="Threshold candidates between 0.05 and 0.95.")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1
    out_dir = ckpt_path.parent

    candidates = np.linspace(0.05, 0.95, args.n_thresholds)
    device = torch.device(args.device)

    print(f"Loading {ckpt_path}")
    lit = PITNetLitModule.load_from_checkpoint(str(ckpt_path), map_location=device)

    # ---- Calibrate on validation ----
    val_ds = SlakhHCQTDataset(args.data_dir, "validation", augment=None, seed=0)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        shuffle=False, pin_memory=(device.type == "cuda"),
    )
    print(f"\nValidation chunks: {len(val_ds)}")

    sweeps = {
        "note":            ThresholdSweep(N_PITCHES, candidates),
        "onset":           ThresholdSweep(N_PITCHES, candidates),
        "instrument":      ThresholdSweep(N_INSTRUMENTS, candidates),
        "instrument_clip": ThresholdSweep(N_INSTRUMENTS, candidates),
    }
    run_split(lit, val_loader, device, sweeps)

    # Decide threshold strategy per task:
    #   - Single-binary tasks (note, onset): one global threshold (best micro F1).
    #   - Multi-label (instrument, instrument_clip): per-class thresholds.
    note_thr, note_f1 = sweeps["note"].best_micro()
    onset_thr, onset_f1 = sweeps["onset"].best_micro()
    inst_thrs, inst_per_class_f1 = sweeps["instrument"].best_per_class()
    clip_thrs, clip_per_class_f1 = sweeps["instrument_clip"].best_per_class()

    thresholds_payload = {
        "note": float(note_thr),
        "onset": float(onset_thr),
        "instrument": inst_thrs.astype(float).tolist(),
        "instrument_clip": clip_thrs.astype(float).tolist(),
        "instrument_names": INSTRUMENT_NAMES,
        "n_thresholds_swept": len(candidates),
    }
    thr_path = out_dir / "thresholds.json"
    thr_path.write_text(json.dumps(thresholds_payload, indent=2))
    print(f"\nSaved {thr_path}")

    # ---- Pretty-print calibrated thresholds ----
    print("\nCalibrated thresholds (from val F1):")
    print(f"  note:  thr={note_thr:.3f}  micro_f1={note_f1:.4f}")
    print(f"  onset: thr={onset_thr:.3f}  micro_f1={onset_f1:.4f}")
    print(f"\n{'class':<18}{'inst_thr':>10}{'inst_f1':>10}{'clip_thr':>12}{'clip_f1':>10}")
    print("-" * 60)
    for i, name in enumerate(INSTRUMENT_NAMES):
        print(f"{name:<18}{inst_thrs[i]:>10.3f}{inst_per_class_f1[i]:>10.4f}"
              f"{clip_thrs[i]:>12.3f}{clip_per_class_f1[i]:>10.4f}")

    # ---- Apply on test ----
    print("\n" + "=" * 70)
    print("Test split with calibrated thresholds")
    print("=" * 70)
    test_ds = SlakhHCQTDataset(args.data_dir, "test", augment=None, seed=0)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        shuffle=False, pin_memory=(device.type == "cuda"),
    )
    print(f"Test chunks: {len(test_ds)}")
    test_metrics = eval_with_thresholds(
        lit, test_loader, device,
        thresholds={
            "note": note_thr,
            "onset": onset_thr,
            "instrument": inst_thrs,
            "instrument_clip": clip_thrs,
        },
    )

    print("\nHeadline (test, calibrated):")
    for task in ("note", "onset", "instrument", "instrument_clip"):
        m = test_metrics[task]
        macro = m["macro"]; micro = m["micro"]
        print(f"  {task:<18} macro_f1={_fmt_pct(macro['f1'])}  "
              f"micro_f1={_fmt_pct(micro['f1'])}")

    print("\nPer-instrument (test, calibrated):")
    print(f"{'class':<18}{'thr':>6}{'precision':>12}{'recall':>10}{'f1':>10}{'support':>14}")
    print("-" * 72)
    pc = test_metrics["instrument"]["per_class"]
    order = np.argsort([p["f1"] for p in pc])
    total = max(test_metrics["instrument"]["per_class"][0]["support"], 1) if pc else 1
    # Use instrument total samples = same across classes; just use first nonzero support row
    sample_total = sum(p["support"] for p in pc)  # rough proxy; not used below
    for i in order:
        p = pc[i]
        print(f"{INSTRUMENT_NAMES[i]:<18}{inst_thrs[i]:>6.3f}"
              f"{_fmt_pct(p['precision']):>12}"
              f"{_fmt_pct(p['recall']):>10}"
              f"{_fmt_pct(p['f1']):>10}"
              f"{p['support']:>14,}")

    # Save full breakdown
    summary = {
        "thresholds": thresholds_payload,
        "test_metrics": test_metrics,
    }
    out_path = out_dir / "eval_test_calibrated.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
