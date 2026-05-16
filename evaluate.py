"""
Offline evaluator for a trained PIT-Net checkpoint.

Loads `outputs/checkpoints/best.ckpt`, runs it over the validation and test
splits with no augmentation, and reports the metrics that actually matter
for the paper:

* Frame-level macro AND micro F1 for note, onset, instrument, instrument_clip.
* Per-instrument F1 breakdown (so we know which classes drag macro down).
* Per-instrument support (positive rate) so the breakdown is interpretable.
* Threshold sweep: same F1s computed at thresholds {0.3, 0.4, 0.5, 0.6, 0.7}
  to pick the best operating point per task.
* Per-pitch macro frame F1 for the note head (sanity).

It does NOT yet compute mir_eval note-level F1 with onset tolerance — that
needs a small note-decoding step (group consecutive note-active frames per
pitch into note events). Easy to add once we know the basic numbers.

Usage
-----
    python evaluate.py --ckpt outputs/checkpoints/best.ckpt
    python evaluate.py --ckpt outputs/checkpoints/best.ckpt --split test
    python evaluate.py --ckpt outputs/checkpoints/best.ckpt --batch_size 16

Output
------
Pretty-printed tables to stdout, plus a JSON summary at
    <ckpt_dir>/eval_<split>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SlakhHCQTDataset
from model import N_INSTRUMENTS, N_PITCHES
from train import PITNetLitModule


# General MIDI family names for the 17 instrument classes.
# 0..15 = GM family (program // 8), 16 = drums.
INSTRUMENT_NAMES = [
    "Piano", "Chromatic Perc.", "Organ", "Guitar",
    "Bass", "Strings", "Ensemble", "Brass",
    "Reed", "Pipe", "Synth Lead", "Synth Pad",
    "Synth Effects", "Ethnic", "Percussive", "Sound Effects",
    "Drums",
]
assert len(INSTRUMENT_NAMES) == N_INSTRUMENTS


# ============================================================================
# Streaming confusion-matrix accumulator
# ============================================================================

class BinaryStats:
    """Accumulates TP/FP/FN per class to compute precision/recall/F1.

    Works for a single binary head (shape (...,)) or a multi-label head
    (shape (..., C)) by reducing to a final (C,) summary.
    """

    def __init__(self, n_classes: Optional[int] = None):
        self.n = n_classes
        # Lazily initialized after first update.
        self.tp: Optional[np.ndarray] = None
        self.fp: Optional[np.ndarray] = None
        self.fn: Optional[np.ndarray] = None
        self.support: Optional[np.ndarray] = None     # per-class true positive count
        self.total: int = 0                           # total samples (for support rate)

    def update(self, probs: np.ndarray, targets: np.ndarray, threshold: float):
        """probs, targets: (..., C) or (...,) for binary single."""
        if probs.ndim == 1 or self.n is None and probs.ndim == 1:
            probs = probs[:, None]
            targets = targets[:, None]
        if self.n is None:
            self.n = probs.shape[-1]
            self.tp = np.zeros(self.n, dtype=np.int64)
            self.fp = np.zeros(self.n, dtype=np.int64)
            self.fn = np.zeros(self.n, dtype=np.int64)
            self.support = np.zeros(self.n, dtype=np.int64)

        preds = probs >= threshold
        targets_b = targets > 0.5

        # Flatten everything except the last (class) axis.
        preds = preds.reshape(-1, self.n)
        targets_b = targets_b.reshape(-1, self.n)

        self.tp += (preds & targets_b).sum(axis=0)
        self.fp += (preds & ~targets_b).sum(axis=0)
        self.fn += (~preds & targets_b).sum(axis=0)
        self.support += targets_b.sum(axis=0)
        self.total += preds.shape[0]

    # -- aggregates ---------------------------------------------------------

    def per_class(self) -> dict[str, np.ndarray]:
        eps = 1e-12
        precision = self.tp / np.maximum(self.tp + self.fp, eps)
        recall = self.tp / np.maximum(self.tp + self.fn, eps)
        f1 = 2 * precision * recall / np.maximum(precision + recall, eps)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": self.support.astype(np.int64),
        }

    def macro(self) -> dict[str, float]:
        pc = self.per_class()
        return {k: float(np.mean(v)) for k, v in pc.items() if k != "support"}

    def micro(self) -> dict[str, float]:
        eps = 1e-12
        tp = self.tp.sum()
        fp = self.fp.sum()
        fn = self.fn.sum()
        precision = tp / max(tp + fp, eps)
        recall = tp / max(tp + fn, eps)
        f1 = 2 * precision * recall / max(precision + recall, eps)
        return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


# ============================================================================
# Eval loop
# ============================================================================

@torch.inference_mode()
def evaluate_one_split(
    lit: PITNetLitModule,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
) -> dict:
    """Run model over the full split and accumulate per-task stats at each threshold."""
    # One BinaryStats per (task, threshold) pair.
    stats: dict[str, dict[float, BinaryStats]] = {
        "note":            {t: BinaryStats() for t in thresholds},
        "onset":           {t: BinaryStats() for t in thresholds},
        "instrument":      {t: BinaryStats() for t in thresholds},
        "instrument_clip": {t: BinaryStats() for t in thresholds},
    }

    lit.eval()
    lit.to(device)
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    for batch in tqdm(loader, desc="evaluating", unit="batch"):
        hcqt = batch["hcqt"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            out = lit.model(hcqt)

        # Move predictions to CPU once per batch as float32, then per-threshold sweeps
        # are pure numpy.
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

        for task, task_probs in probs.items():
            for t in thresholds:
                stats[task][t].update(task_probs, targets[task], threshold=t)

    return stats


# ============================================================================
# Reporting
# ============================================================================

def _fmt_pct(x: float) -> str:
    return f"{x * 100:5.2f}"


def _print_threshold_sweep(stats: dict, thresholds: list[float]) -> None:
    """One row per (task, threshold), showing macro/micro F1."""
    print("\nThreshold sweep (frame-level F1)")
    print("-" * 78)
    header = f"{'task':<18}{'thr':>6}{'macro_f1':>12}{'micro_f1':>12}" \
             f"{'macro_p':>12}{'macro_r':>12}"
    print(header)
    print("-" * 78)
    for task in ("note", "onset", "instrument", "instrument_clip"):
        for t in thresholds:
            s = stats[task][t]
            macro = s.macro()
            micro = s.micro()
            print(f"{task:<18}{t:>6.2f}"
                  f"{_fmt_pct(macro['f1']):>12}"
                  f"{_fmt_pct(micro['f1']):>12}"
                  f"{_fmt_pct(macro['precision']):>12}"
                  f"{_fmt_pct(macro['recall']):>12}")
        print("-" * 78)


def _print_per_instrument(stats_at_05: BinaryStats) -> None:
    pc = stats_at_05.per_class()
    print("\nPer-instrument frame F1 at threshold 0.5")
    print("-" * 70)
    print(f"{'class':<18}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>14}")
    print("-" * 70)
    # Sort by F1 ascending — the failures rise to the top.
    order = np.argsort(pc["f1"])
    total_support = max(int(stats_at_05.total), 1)
    for i in order:
        name = INSTRUMENT_NAMES[i]
        rate = pc["support"][i] / total_support
        print(f"{name:<18}"
              f"{_fmt_pct(pc['precision'][i]):>10}"
              f"{_fmt_pct(pc['recall'][i]):>10}"
              f"{_fmt_pct(pc['f1'][i]):>10}"
              f"{int(pc['support'][i]):>10} ({rate * 100:4.1f}%)")
    print("-" * 70)


def _summary_dict(stats: dict, thresholds: list[float]) -> dict:
    out: dict = {"thresholds": thresholds, "tasks": {}}
    for task in ("note", "onset", "instrument", "instrument_clip"):
        out["tasks"][task] = {}
        for t in thresholds:
            s = stats[task][t]
            out["tasks"][task][f"thr_{t:.2f}"] = {
                "macro": s.macro(),
                "micro": s.micro(),
            }
    # Per-instrument breakdown at 0.5
    inst_05 = stats["instrument"][0.5]
    pc = inst_05.per_class()
    out["per_instrument_frame_at_0.5"] = {
        INSTRUMENT_NAMES[i]: {
            "precision": float(pc["precision"][i]),
            "recall": float(pc["recall"][i]),
            "f1": float(pc["f1"][i]),
            "support_frames": int(pc["support"][i]),
            "support_rate": float(pc["support"][i]) / max(int(inst_05.total), 1),
        }
        for i in range(N_INSTRUMENTS)
    }
    return out


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints/best.ckpt")
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    ap.add_argument("--split", choices=("validation", "test", "both"), default="both")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--chunk_frames", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.3, 0.4, 0.5, 0.6, 0.7],
        help="Sigmoid thresholds to evaluate. Default sweeps {.3,.4,.5,.6,.7}.",
    )
    ap.add_argument("--output_dir", default=None,
                    help="Directory to write eval JSONs. Default: ckpt's parent.")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    print(f"Loading checkpoint: {ckpt_path}")
    lit = PITNetLitModule.load_from_checkpoint(str(ckpt_path), map_location=device)
    lit.eval()

    # Decide which splits to run.
    splits = ("validation", "test") if args.split == "both" else (args.split,)

    aggregate_summary: dict[str, dict] = {}
    for split in splits:
        print(f"\n{'=' * 80}\nEvaluating split: {split}\n{'=' * 80}")
        ds = SlakhHCQTDataset(
            data_dir=args.data_dir,
            split=split,
            chunk_frames=args.chunk_frames,
            augment=None,
            seed=0,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
        print(f"chunks: {len(ds)}")

        stats = evaluate_one_split(lit, loader, device, args.thresholds)
        _print_threshold_sweep(stats, args.thresholds)
        _print_per_instrument(stats["instrument"][0.5])

        summary = _summary_dict(stats, args.thresholds)
        aggregate_summary[split] = summary

        out_path = out_dir / f"eval_{split}.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {out_path}")

    # Combined summary
    combined_path = out_dir / "eval_summary.json"
    combined_path.write_text(json.dumps(aggregate_summary, indent=2))
    print(f"\nWrote combined: {combined_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
