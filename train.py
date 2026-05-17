"""
Training script for PIT-Net (PyTorch Lightning).

Trains the lightweight HCQT-based multi-task model from `model.py` on the
preprocessed Slakh dataset emitted by `preprocess.py` and consumed by
`dataset.py`.

Run
---
    python train.py --data_dir /mnt/d/slakh_preprocessed_v2

All hyperparameters have sensible defaults; override on the command line.
See `python train.py --help` for the full list.

Outputs
-------
    <output_dir>/
        config.json                       # snapshot of effective config
        checkpoints/
            best.ckpt                     # best by val_inst_frame_f1
            last.ckpt                     # latest epoch
        tb/                               # TensorBoard logs

Resume
------
    python train.py --data_dir ... --resume <output_dir>/checkpoints/last.ckpt

Loss design
-----------
- note            : BCEWithLogitsLoss with pos_weight (~6% positives)
- onset           : focal loss, gamma=2 (~0.3% positives)
- instrument      : BCEWithLogitsLoss with pos_weight (~19% positives)
- instrument_clip : plain BCEWithLogitsLoss (~40% positives)

Total loss = sum of weighted task losses. Optional homoscedastic uncertainty
weighting (Kendall et al. 2018) via --uncertainty_weighting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics.classification import BinaryF1Score, MultilabelF1Score

from dataset import (
    AugmentConfig,
    DataModuleConfig,
    SlakhDataModule,
)
from model import (
    N_INSTRUMENTS,
    N_PITCHES,
    ModelConfig,
    PITNet,
    count_parameters,
    parameter_breakdown,
)


# ============================================================================
# Loss functions
# ============================================================================

def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: Optional[float] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Focal BCE loss (Lin et al. 2017), numerically stable from logits.

    L = - alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is sigmoid(logits) for positives, 1 - sigmoid(logits) for negatives.
    Uses F.binary_cross_entropy_with_logits as the stable base.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    # p_t computed without redoing sigmoid: exp(-bce) is p_t for both classes.
    pt = torch.exp(-bce)
    focal = (1.0 - pt) ** gamma * bce
    if alpha is not None:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        focal = alpha_t * focal
    if reduction == "mean":
        return focal.mean()
    if reduction == "sum":
        return focal.sum()
    return focal


# ============================================================================
# Lightning module
# ============================================================================

@dataclass
class LossConfig:
    note_pos_weight: float = 4.0
    inst_pos_weight: float = 2.0
    onset_focal_gamma: float = 1.0
    onset_focal_alpha: float = 0.75
    offset_focal_gamma: float = 1.0   # offsets share onset-style imbalance
    offset_focal_alpha: float = 0.75

    # Per-task loss weights in the total objective.
    w_note: float = 1.0
    w_onset: float = 1.0
    w_offset: float = 1.0
    w_inst_frame: float = 1.5         # primary target for "instrument detection"
    w_inst_clip: float = 0.5

    uncertainty_weighting: bool = False

    # Optional: path to a JSON produced by compute_class_weights.py.
    # If set, instrument-frame BCE uses per-class pos_weight (length 17)
    # instead of the scalar `inst_pos_weight`. The same vector is shared
    # with the instrument_clip head.
    inst_class_weights_path: Optional[str] = None


class PITNetLitModule(L.LightningModule):
    """Lightning wrapper around `PITNet` with multi-task loss + metrics."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        loss_cfg: LossConfig,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-2,
        warmup_steps: int = 1000,
        max_steps: Optional[int] = None,
        threshold: float = 0.5,
    ):
        super().__init__()
        # On checkpoint reload, Lightning passes the hyperparameter dict back
        # as kwargs, so dataclass args may arrive as plain dicts. Coerce them
        # so downstream `asdict(...)` and attribute access keep working.
        if isinstance(model_cfg, dict):
            model_cfg = ModelConfig(**model_cfg)
        if isinstance(loss_cfg, dict):
            loss_cfg = LossConfig(**loss_cfg)

        # Lightning's hyperparameter saving (logged + restored from ckpt)
        self.save_hyperparameters({
            "model_cfg": asdict(model_cfg),
            "loss_cfg": asdict(loss_cfg),
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "max_steps": max_steps,
            "threshold": threshold,
        })
        self.model = PITNet(model_cfg)
        self.loss_cfg = loss_cfg
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.threshold = threshold

        # Pos-weight buffers (so they move with .to(device))
        self.register_buffer(
            "note_pos_weight",
            torch.tensor(loss_cfg.note_pos_weight, dtype=torch.float32),
            persistent=False,
        )
        # Instrument pos_weight: per-class vector if a class-weights file
        # was supplied, otherwise a scalar broadcast across the 17 classes.
        if loss_cfg.inst_class_weights_path is not None:
            cw_path = Path(loss_cfg.inst_class_weights_path)
            if not cw_path.exists():
                raise FileNotFoundError(
                    f"inst_class_weights_path not found: {cw_path}. "
                    "Run compute_class_weights.py first."
                )
            payload = json.loads(cw_path.read_text())
            cw = torch.tensor(payload["pos_weight_capped"], dtype=torch.float32)
            if cw.shape != (N_INSTRUMENTS,):
                raise ValueError(
                    f"class weights file has wrong shape {cw.shape}, "
                    f"expected ({N_INSTRUMENTS},)."
                )
        else:
            cw = torch.full(
                (N_INSTRUMENTS,), loss_cfg.inst_pos_weight, dtype=torch.float32
            )
        self.register_buffer("inst_pos_weight", cw, persistent=False)

        # Optional homoscedastic uncertainty weighting params (Kendall 2018):
        # log(sigma^2) per task. Loss term: 0.5 * exp(-log_var) * L + 0.5 * log_var.
        if loss_cfg.uncertainty_weighting:
            # [note, onset, offset, inst_frame, inst_clip]
            self.log_vars = nn.Parameter(torch.zeros(5))
        else:
            self.log_vars = None

        # Metrics. Frame-level binary F1 per head, plus per-instrument macro F1.
        # We instantiate once for train and once for val/test to keep state separate.
        def _frame_inst_metric():
            return MultilabelF1Score(
                num_labels=N_INSTRUMENTS, threshold=threshold, average="macro"
            )

        def _frame_pitch_metric():
            return BinaryF1Score(threshold=threshold)

        self.train_f1_note = _frame_pitch_metric()
        self.train_f1_onset = _frame_pitch_metric()
        self.train_f1_offset = _frame_pitch_metric()
        self.train_f1_inst = _frame_inst_metric()

        self.val_f1_note = _frame_pitch_metric()
        self.val_f1_onset = _frame_pitch_metric()
        self.val_f1_offset = _frame_pitch_metric()
        self.val_f1_inst = _frame_inst_metric()
        self.val_f1_inst_clip = MultilabelF1Score(
            num_labels=N_INSTRUMENTS, threshold=threshold, average="macro"
        )

        self.test_f1_note = _frame_pitch_metric()
        self.test_f1_onset = _frame_pitch_metric()
        self.test_f1_offset = _frame_pitch_metric()
        self.test_f1_inst = _frame_inst_metric()
        self.test_f1_inst_clip = MultilabelF1Score(
            num_labels=N_INSTRUMENTS, threshold=threshold, average="macro"
        )

    # -- forward ------------------------------------------------------------

    def forward(self, hcqt: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.model(hcqt)

    # -- loss ---------------------------------------------------------------

    def _compute_losses(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        l_note = F.binary_cross_entropy_with_logits(
            out["note"], batch["note"],
            pos_weight=self.note_pos_weight,
        )
        l_onset = focal_bce_with_logits(
            out["onset"], batch["onset"],
            gamma=self.loss_cfg.onset_focal_gamma,
            alpha=self.loss_cfg.onset_focal_alpha,
        )
        l_offset = focal_bce_with_logits(
            out["offset"], batch["offset"],
            gamma=self.loss_cfg.offset_focal_gamma,
            alpha=self.loss_cfg.offset_focal_alpha,
        )
        l_inst_frame = F.binary_cross_entropy_with_logits(
            out["instrument"], batch["instrument"],
            pos_weight=self.inst_pos_weight,
        )
        l_inst_clip = F.binary_cross_entropy_with_logits(
            out["instrument_clip"], batch["instrument_clip"],
            pos_weight=self.inst_pos_weight,
        )
        return {
            "note": l_note,
            "onset": l_onset,
            "offset": l_offset,
            "inst_frame": l_inst_frame,
            "inst_clip": l_inst_clip,
        }

    def _combine_losses(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        cfg = self.loss_cfg
        if self.log_vars is not None:
            keys = ("note", "onset", "offset", "inst_frame", "inst_clip")
            total = 0.0
            for i, k in enumerate(keys):
                s = self.log_vars[i]
                total = total + 0.5 * torch.exp(-s) * losses[k] + 0.5 * s
            return total
        return (
            cfg.w_note * losses["note"]
            + cfg.w_onset * losses["onset"]
            + cfg.w_offset * losses["offset"]
            + cfg.w_inst_frame * losses["inst_frame"]
            + cfg.w_inst_clip * losses["inst_clip"]
        )

    # -- training step -----------------------------------------------------

    def training_step(self, batch, batch_idx):
        out = self(batch["hcqt"])
        losses = self._compute_losses(out, batch)
        total = self._combine_losses(losses)

        # Update streaming F1s with the predicted probabilities.
        with torch.no_grad():
            note_p = torch.sigmoid(out["note"])
            onset_p = torch.sigmoid(out["onset"])
            offset_p = torch.sigmoid(out["offset"])
            inst_p = torch.sigmoid(out["instrument"])

            self.train_f1_note.update(note_p, batch["note"].int())
            self.train_f1_onset.update(onset_p, batch["onset"].int())
            self.train_f1_offset.update(offset_p, batch["offset"].int())
            self.train_f1_inst.update(
                inst_p.reshape(-1, N_INSTRUMENTS),
                batch["instrument"].reshape(-1, N_INSTRUMENTS).int(),
            )

        # Log per-task losses and total. (sync_dist for multi-GPU, no-op on single.)
        self.log("train/loss", total, prog_bar=True, on_step=True, on_epoch=True)
        for k, v in losses.items():
            self.log(f"train/loss_{k}", v, on_step=False, on_epoch=True)

        if self.log_vars is not None:
            for i, k in enumerate(("note", "onset", "offset", "inst_frame", "inst_clip")):
                self.log(f"train/log_var_{k}", self.log_vars[i],
                         on_step=False, on_epoch=True)

        return total

    def on_train_epoch_end(self):
        self.log("train/f1_note", self.train_f1_note.compute(), prog_bar=False)
        self.log("train/f1_onset", self.train_f1_onset.compute(), prog_bar=False)
        self.log("train/f1_offset", self.train_f1_offset.compute(), prog_bar=False)
        self.log("train/f1_inst_frame", self.train_f1_inst.compute(), prog_bar=False)
        self.train_f1_note.reset()
        self.train_f1_onset.reset()
        self.train_f1_offset.reset()
        self.train_f1_inst.reset()

    # -- validation step ---------------------------------------------------

    def validation_step(self, batch, batch_idx):
        out = self(batch["hcqt"])
        losses = self._compute_losses(out, batch)
        total = self._combine_losses(losses)

        note_p = torch.sigmoid(out["note"])
        onset_p = torch.sigmoid(out["onset"])
        offset_p = torch.sigmoid(out["offset"])
        inst_p = torch.sigmoid(out["instrument"])
        clip_p = torch.sigmoid(out["instrument_clip"])

        self.val_f1_note.update(note_p, batch["note"].int())
        self.val_f1_onset.update(onset_p, batch["onset"].int())
        self.val_f1_offset.update(offset_p, batch["offset"].int())
        self.val_f1_inst.update(
            inst_p.reshape(-1, N_INSTRUMENTS),
            batch["instrument"].reshape(-1, N_INSTRUMENTS).int(),
        )
        self.val_f1_inst_clip.update(clip_p, batch["instrument_clip"].int())

        self.log("val/loss", total, prog_bar=True, on_epoch=True, sync_dist=True)
        for k, v in losses.items():
            self.log(f"val/loss_{k}", v, on_epoch=True, sync_dist=True)
        return total

    def on_validation_epoch_end(self):
        f1_note = self.val_f1_note.compute()
        f1_onset = self.val_f1_onset.compute()
        f1_offset = self.val_f1_offset.compute()
        f1_inst = self.val_f1_inst.compute()
        f1_clip = self.val_f1_inst_clip.compute()

        # Primary checkpoint metric: instrument frame F1 (the project goal).
        self.log("val/f1_note",       f1_note,   prog_bar=False)
        self.log("val/f1_onset",      f1_onset,  prog_bar=False)
        self.log("val/f1_offset",     f1_offset, prog_bar=False)
        self.log("val/f1_inst_frame", f1_inst,   prog_bar=True)
        self.log("val/f1_inst_clip",  f1_clip,   prog_bar=False)

        self.val_f1_note.reset()
        self.val_f1_onset.reset()
        self.val_f1_offset.reset()
        self.val_f1_inst.reset()
        self.val_f1_inst_clip.reset()

    # -- test step ---------------------------------------------------------

    def test_step(self, batch, batch_idx):
        out = self(batch["hcqt"])
        note_p = torch.sigmoid(out["note"])
        onset_p = torch.sigmoid(out["onset"])
        offset_p = torch.sigmoid(out["offset"])
        inst_p = torch.sigmoid(out["instrument"])
        clip_p = torch.sigmoid(out["instrument_clip"])

        self.test_f1_note.update(note_p, batch["note"].int())
        self.test_f1_onset.update(onset_p, batch["onset"].int())
        self.test_f1_offset.update(offset_p, batch["offset"].int())
        self.test_f1_inst.update(
            inst_p.reshape(-1, N_INSTRUMENTS),
            batch["instrument"].reshape(-1, N_INSTRUMENTS).int(),
        )
        self.test_f1_inst_clip.update(clip_p, batch["instrument_clip"].int())

    def on_test_epoch_end(self):
        self.log("test/f1_note",       self.test_f1_note.compute())
        self.log("test/f1_onset",      self.test_f1_onset.compute())
        self.log("test/f1_offset",     self.test_f1_offset.compute())
        self.log("test/f1_inst_frame", self.test_f1_inst.compute())
        self.log("test/f1_inst_clip",  self.test_f1_inst_clip.compute())
        self.test_f1_note.reset()
        self.test_f1_onset.reset()
        self.test_f1_offset.reset()
        self.test_f1_inst.reset()
        self.test_f1_inst_clip.reset()

    # -- optim --------------------------------------------------------------

    def configure_optimizers(self):
        # Decay only weights of Linear/Conv; skip biases and norms.
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower() or "log_vars" in n:
                no_decay.append(p)
            else:
                decay.append(p)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay,    "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.learning_rate,
            betas=(0.9, 0.95),
        )

        # Warmup -> cosine decay.
        def lr_lambda(step: int) -> float:
            if self.warmup_steps > 0 and step < self.warmup_steps:
                return float(step) / float(max(1, self.warmup_steps))
            if self.max_steps is None or self.max_steps <= self.warmup_steps:
                return 1.0
            progress = (step - self.warmup_steps) / float(
                max(1, self.max_steps - self.warmup_steps))
            progress = min(1.0, max(0.0, progress))
            # Cosine to ~10% of peak LR.
            import math
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


# ============================================================================
# Argparse / main
# ============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train PIT-Net on preprocessed Slakh.",
    )

    # --- Data ---
    p.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2")
    p.add_argument("--chunk_frames", type=int, default=256)
    p.add_argument("--train_chunks_per_track", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)

    # --- Optimizer ---
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--max_epochs", type=int, default=80)

    # --- Loss weighting ---
    p.add_argument("--w_note", type=float, default=1.0)
    p.add_argument("--w_onset", type=float, default=1.0)
    p.add_argument("--w_offset", type=float, default=1.0)
    p.add_argument("--w_inst_frame", type=float, default=1.5)
    p.add_argument("--w_inst_clip", type=float, default=0.5)
    p.add_argument("--note_pos_weight", type=float, default=4.0)
    p.add_argument("--inst_pos_weight", type=float, default=2.0,
                   help="Scalar pos_weight for instrument heads. Ignored when "
                        "--inst_class_weights_path is set.")
    p.add_argument("--inst_class_weights_path", default=None,
                   help="Path to JSON from compute_class_weights.py. If set, "
                        "instrument heads use per-class pos_weight from that file.")
    p.add_argument("--onset_focal_gamma", type=float, default=1.0)
    p.add_argument("--onset_focal_alpha", type=float, default=0.75)
    p.add_argument("--offset_focal_gamma", type=float, default=1.0)
    p.add_argument("--offset_focal_alpha", type=float, default=0.75)
    p.add_argument("--uncertainty_weighting", action="store_true",
                   help="Use homoscedastic uncertainty weighting (Kendall 2018) "
                        "instead of fixed task weights.")

    # --- Trainer / runtime ---
    p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--precision", default="bf16-mixed",
                   help="Lightning precision spec, e.g. 'bf16-mixed', '32-true', '16-mixed'")
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--devices", default="auto")
    p.add_argument("--patience", type=int, default=15,
                   help="Early stopping patience (epochs).")
    p.add_argument("--gradient_clip_val", type=float, default=1.0)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None,
                   help="Path to a .ckpt to resume from.")
    p.add_argument("--limit_train_batches", type=float, default=1.0)
    p.add_argument("--limit_val_batches", type=float, default=1.0)
    p.add_argument("--smoke_test", action="store_true",
                   help="Run 2 epochs on tiny limit_*_batches for end-to-end check.")
    p.add_argument("--skip_test", action="store_true",
                   help="Skip the test-split evaluation after fit completes.")

    return p.parse_args()


def build_model_cfg() -> ModelConfig:
    """Currently uses defaults. Add CLI passthroughs here if you want to tune."""
    return ModelConfig()


def main() -> int:
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    # Use Tensor Cores for fp32 matmul on Ampere+. Cheap accuracy/speed tradeoff.
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    log_dir = output_dir / "tb"

    # ---------------------------------------------------------------- model
    model_cfg = build_model_cfg()
    loss_cfg = LossConfig(
        note_pos_weight=args.note_pos_weight,
        inst_pos_weight=args.inst_pos_weight,
        onset_focal_gamma=args.onset_focal_gamma,
        onset_focal_alpha=args.onset_focal_alpha,
        offset_focal_gamma=args.offset_focal_gamma,
        offset_focal_alpha=args.offset_focal_alpha,
        w_note=args.w_note,
        w_onset=args.w_onset,
        w_offset=args.w_offset,
        w_inst_frame=args.w_inst_frame,
        w_inst_clip=args.w_inst_clip,
        uncertainty_weighting=args.uncertainty_weighting,
        inst_class_weights_path=args.inst_class_weights_path,
    )

    # ---------------------------------------------------------------- data
    aug = AugmentConfig()  # all defaults on
    data_cfg = DataModuleConfig(
        data_dir=args.data_dir,
        chunk_frames=args.chunk_frames,
        train_chunks_per_track=args.train_chunks_per_track,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=aug,
        seed=args.seed,
    )
    dm = SlakhDataModule(data_cfg)
    dm.setup()

    # ----------------------------------------------------------- max_steps
    # Compute approximate total optimizer steps for the cosine schedule.
    steps_per_epoch = max(1, len(dm.train_ds) // max(1, args.batch_size))
    if args.smoke_test:
        max_epochs = 2
    else:
        max_epochs = args.max_epochs
    total_steps = (steps_per_epoch * max_epochs) // max(1, args.accumulate_grad_batches)

    lit = PITNetLitModule(
        model_cfg=model_cfg,
        loss_cfg=loss_cfg,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_steps=total_steps,
    )

    trainable, total = count_parameters(lit.model)
    print(f"\nModel: {trainable:,} trainable / {total:,} total params\n")
    print(parameter_breakdown(lit.model))
    print()

    # --------------------------------------------------------- callbacks
    ckpt_best = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best",
        monitor="val/f1_inst_frame",
        mode="max",
        save_top_k=3,
        save_last=True,
        save_weights_only=False,
        verbose=True,
    )
    ckpt_best.CHECKPOINT_NAME_LAST = "last"

    early = EarlyStopping(
        monitor="val/f1_inst_frame",
        mode="max",
        patience=args.patience,
        verbose=True,
    )
    lr_mon = LearningRateMonitor(logging_interval="step")

    logger = TensorBoardLogger(save_dir=str(output_dir), name="tb", version="")

    # ---------------------------------------------------------- trainer
    devices = args.devices
    if isinstance(devices, str) and devices.isdigit():
        devices = int(devices)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator=args.accelerator,
        devices=devices,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[ckpt_best, early, lr_mon],
        logger=logger,
        log_every_n_steps=20,
        deterministic=False,
        limit_train_batches=(2 if args.smoke_test else args.limit_train_batches),
        limit_val_batches=(2 if args.smoke_test else args.limit_val_batches),
        enable_model_summary=True,
    )

    # ---------------------------------------------------------- snapshot
    snapshot = {
        "args": vars(args),
        "model_cfg": asdict(model_cfg),
        "loss_cfg": asdict(loss_cfg),
        "augment": asdict(aug),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "max_epochs": max_epochs,
        "n_train_chunks": len(dm.train_ds),
        "n_val_chunks": len(dm.val_ds),
        "n_test_chunks": len(dm.test_ds),
    }
    (output_dir / "config.json").write_text(json.dumps(snapshot, indent=2, default=str))

    # ---------------------------------------------------------- fit
    trainer.fit(
        lit,
        train_dataloaders=dm.train_dataloader(),
        val_dataloaders=dm.val_dataloader(),
        ckpt_path=args.resume,
    )

    # ---------------------------------------------------------- test
    if args.skip_test or args.smoke_test:
        print("\n=== Skipping test pass (--skip_test or --smoke_test) ===")
    else:
        print("\n=== Testing best checkpoint on test split ===")
        trainer.test(
            lit,
            dataloaders=dm.test_dataloader(),
            ckpt_path=ckpt_best.best_model_path or "best",
        )

    print(f"\nDone. Outputs in: {output_dir.resolve()}")
    print(f"Best ckpt: {ckpt_best.best_model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
