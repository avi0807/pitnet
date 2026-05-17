"""Smoke test for train.py wiring.

Verifies that:
- focal_bce_with_logits returns sensible numbers
- PITNetLitModule constructs, runs a training_step, and a validation_step
- A miniature Lightning Trainer can drive 1 batch of train + val without errors

Doesn't run on the real dataset; uses synthetic tensors directly.

    python -m pytest tests/test_train_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import N_BINS, N_HARMONICS, N_INSTRUMENTS, N_PITCHES, ModelConfig  # noqa: E402
from train import LossConfig, PITNetLitModule, focal_bce_with_logits  # noqa: E402


class _SyntheticBatchDS(Dataset):
    """One-tensor-per-sample synthetic dataset matching the real key set."""

    def __init__(self, n: int = 4, T: int = 32):
        self.n = n
        self.T = T

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        T = self.T
        rng = torch.Generator().manual_seed(idx)
        return {
            "hcqt": torch.randn(N_HARMONICS, T, N_BINS, generator=rng),
            "note": torch.zeros(T, N_PITCHES),
            "onset": torch.zeros(T, N_PITCHES),
            "offset": torch.zeros(T, N_PITCHES),
            "instrument": torch.zeros(T, N_INSTRUMENTS),
            "instrument_clip": torch.zeros(N_INSTRUMENTS),
        }


def test_focal_loss_matches_bce_when_gamma_zero():
    logits = torch.randn(8, 5, requires_grad=False)
    targets = torch.randint(0, 2, (8, 5)).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="mean"
    )
    focal = focal_bce_with_logits(logits, targets, gamma=0.0)
    assert torch.allclose(bce, focal, atol=1e-6), (bce, focal)


def test_focal_loss_downweights_easy_negatives():
    # Confident negatives (large negative logit, target=0) should contribute
    # near-zero loss with gamma=2; without focal they'd contribute small but nonzero.
    logits = torch.full((1, 1), -10.0)
    targets = torch.zeros(1, 1)
    plain = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="mean"
    )
    focal = focal_bce_with_logits(logits, targets, gamma=2.0)
    assert focal < plain
    assert focal < 1e-6


def test_lit_module_constructs_and_steps():
    lit = PITNetLitModule(
        model_cfg=ModelConfig(),
        loss_cfg=LossConfig(),
        warmup_steps=0,
        max_steps=10,
    )
    lit.train()
    batch = _SyntheticBatchDS(n=2, T=16)[0]
    # Add batch dim.
    batch = {k: v.unsqueeze(0) for k, v in batch.items()}
    loss = lit.training_step(batch, batch_idx=0)
    assert torch.isfinite(loss)
    assert loss.requires_grad


def test_lit_module_runs_one_trainer_step(tmp_path):
    lit = PITNetLitModule(
        model_cfg=ModelConfig(
            stem_channels=16,
            backbone_channels=(24, 32),
            freq_dilations=(1, 2),
            inst_channels=48,
            inst_conformer_blocks=1,
        ),
        loss_cfg=LossConfig(),
        warmup_steps=0,
        max_steps=4,
    )
    train_ds = _SyntheticBatchDS(n=4, T=16)
    val_ds = _SyntheticBatchDS(n=2, T=16)

    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
        limit_train_batches=2,
        limit_val_batches=1,
    )
    trainer.fit(
        lit,
        DataLoader(train_ds, batch_size=2),
        DataLoader(val_ds, batch_size=1),
    )


def test_uncertainty_weighting_combiner_runs():
    lit = PITNetLitModule(
        model_cfg=ModelConfig(),
        loss_cfg=LossConfig(uncertainty_weighting=True),
        warmup_steps=0,
        max_steps=10,
    )
    fake = {
        "note": torch.tensor(0.5, requires_grad=True),
        "onset": torch.tensor(0.7, requires_grad=True),
        "offset": torch.tensor(0.6, requires_grad=True),
        "inst_frame": torch.tensor(0.3, requires_grad=True),
        "inst_clip": torch.tensor(0.2, requires_grad=True),
    }
    total = lit._combine_losses(fake)
    assert torch.isfinite(total)
    total.backward()
    assert lit.log_vars.grad is not None
