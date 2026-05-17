"""
PIT-Net: lightweight multi-task music transcription + instrument ID.

Input
-----
hcqt : (B, 6, T, 264) float32
    Harmonic CQT, z-score normalized, channel-first. T is variable.

Outputs (logits, no sigmoid — apply BCEWithLogitsLoss / focal loss externally)
------------------------------------------------------------------------------
note            : (B, T, 88)
onset           : (B, T, 88)
instrument      : (B, T, 17)
instrument_clip : (B, 17)        — track-level pooling of frame predictions

Architecture (~750k–900k params, two-branch with cross-task conditioning)
-------------------------------------------------------------------------
1. Stem: 3x3 conv lifts 6 channels -> base width.
2. Backbone: stack of depthwise-separable conv blocks at full F resolution.
   - Frequency-dilated DW kernels widen harmonic receptive field cheaply.
   - Squeeze-and-Excitation per block (channel-wise gating).
   - DropPath (stochastic depth) for regularization.
3. Pitch branch: refinement conv -> learnable Linear(264 -> 88) projection
   (initialized with an identity-style prior so each output pitch starts by
   averaging its three corresponding frequency bins) -> separate 1x1 heads
   for note and onset.
   - Onset-conditioned frames: detached onset probabilities are fed back as
     an extra channel into the note head (Hawthorne 2018 trick).
4. Instrument branch: freq-strided conv -> multi-scale frequency pooling
   (4 + 16 + 64 bands) -> 2 Conformer blocks over time -> Linear(C -> 17).
   - Note-activity conditioning: a single channel summarizing pitch activity
     is concatenated to the time features before the head.
5. Track-level instrument head: temporal max-pool over frame-level instrument
   logits, giving a (B, 17) clip prediction trained against the union of
   instruments present in the chunk.

No positional embeddings. The Conformer's depthwise temporal conv supplies
relative position info, so the model accepts any sequence length at inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Configuration
# ============================================================================

N_HARMONICS = 6
N_BINS = 264
N_PITCHES = 88
N_INSTRUMENTS = 17
BINS_PER_SEMITONE = 3   # n_bins (264) / n_pitches (88) = 3


@dataclass
class ModelConfig:
    # Backbone
    stem_channels: int = 32
    backbone_channels: tuple = (48, 48, 64, 64, 96, 96)   # one entry per block
    freq_dilations: tuple = (1, 2, 1, 4, 1, 4)            # F-axis dilation per block
    backbone_dropout: float = 0.05
    se_reduction: int = 4
    drop_path_max: float = 0.1                            # linearly scaled across blocks

    # Pitch branch
    pitch_refine_channels: int = 32
    pitch_refine_kernel: tuple = (3, 5)
    pitch_dropout: float = 0.1

    # Instrument branch
    inst_channels: int = 96
    inst_freq_stride: int = 4              # downsample F before pooling
    inst_pool_bands: tuple = (4, 16, 64)   # multi-scale pyramid pool sizes
    inst_conformer_blocks: int = 2
    inst_conformer_heads: int = 4
    inst_conformer_ff_mult: int = 4
    inst_conformer_kernel: int = 15        # depthwise conv kernel along time
    inst_dropout: float = 0.1


# ============================================================================
# Building blocks
# ============================================================================

class DropPath(nn.Module):
    """Stochastic depth per sample (Huang et al. 2016 / Larsson 2017).

    Drops the residual branch with prob `p` during training; at inference,
    behaves as identity. Scaled-up survivors keep activation magnitude.
    """

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        # Per-sample mask broadcast over the rest of the dims.
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: per-channel gating from global pooled stats."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = F.gelu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise (3 x 3 with optional freq dilation) + pointwise + BN + GELU + SE.

    Residual when in_ch == out_ch, with stochastic depth.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        freq_dilation: int = 1,
        dropout: float = 0.0,
        se_reduction: int = 4,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.use_residual = in_ch == out_ch

        pad_t = 1
        pad_f = freq_dilation
        self.dw = nn.Conv2d(
            in_ch, in_ch,
            kernel_size=(3, 3),
            padding=(pad_t, pad_f),
            dilation=(1, freq_dilation),
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.se = SEBlock(out_ch, reduction=se_reduction)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.se(x)
        x = self.drop(x)
        if self.use_residual:
            x = self.drop_path(x) + residual
        return x


class ConformerBlock(nn.Module):
    """Macaron-style Conformer block, lite.

    Layout: 0.5 * FFN -> MHSA -> Conv module -> 0.5 * FFN -> LN.
    Sequence-first signature: (B, T, C). No positional embeddings; the conv
    module supplies relative position via depthwise temporal convolution.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        ff_mult: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # FFN 1 (Macaron)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

        # MHSA (using F.scaled_dot_product_attention for FlashAttention path)
        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_out = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

        # Conv module (depthwise temporal conv with GLU)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv_in = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.conv_dw = nn.Conv1d(
            dim, dim,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=dim,
        )
        self.conv_bn = nn.BatchNorm1d(dim)
        self.conv_out = nn.Conv1d(dim, dim, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        # FFN 2 (Macaron)
        self.norm_ff2 = nn.LayerNorm(dim)
        self.ff2 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

        self.final_norm = nn.LayerNorm(dim)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)        # (3, B, H, T, D)
        q, k, v = qkv.unbind(dim=0)
        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).reshape(B, T, C)
        return self.attn_out(attn)

    def _conv_module(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                   # (B, C, T)
        x = self.conv_in(x)                     # (B, 2C, T)
        x = F.glu(x, dim=1)                     # (B, C, T)
        x = self.conv_dw(x)
        x = self.conv_bn(x)
        x = F.silu(x)
        x = self.conv_out(x)
        x = self.conv_drop(x)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self._attention(self.norm_attn(x))
        x = x + self._conv_module(self.norm_conv(x))
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.final_norm(x)


# ============================================================================
# Model
# ============================================================================

class PITNet(nn.Module):
    """Two-branch lightweight transcription + instrument ID model."""

    def __init__(self, cfg: Optional[ModelConfig] = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg

        if len(cfg.backbone_channels) != len(cfg.freq_dilations):
            raise ValueError("backbone_channels and freq_dilations must align")

        # ---- Stem ---------------------------------------------------------
        self.stem = nn.Sequential(
            nn.Conv2d(N_HARMONICS, cfg.stem_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cfg.stem_channels),
            nn.GELU(),
        )

        # ---- Backbone -----------------------------------------------------
        # Linearly scale DropPath rate from 0 to drop_path_max across the stack.
        n_blocks = len(cfg.backbone_channels)
        dp_rates = [
            cfg.drop_path_max * (i / max(n_blocks - 1, 1))
            for i in range(n_blocks)
        ]
        layers = []
        in_ch = cfg.stem_channels
        for i, (out_ch, dil) in enumerate(zip(cfg.backbone_channels, cfg.freq_dilations)):
            layers.append(DepthwiseSeparableConv2d(
                in_ch, out_ch,
                freq_dilation=dil,
                dropout=cfg.backbone_dropout,
                se_reduction=cfg.se_reduction,
                drop_path=dp_rates[i],
            ))
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)
        self.backbone_out_ch = in_ch

        # ---- Pitch branch -------------------------------------------------
        ph_k = cfg.pitch_refine_kernel
        self.pitch_refine = nn.Sequential(
            nn.Conv2d(
                in_ch, cfg.pitch_refine_channels,
                kernel_size=ph_k,
                padding=(ph_k[0] // 2, ph_k[1] // 2),
                bias=False,
            ),
            nn.BatchNorm2d(cfg.pitch_refine_channels),
            nn.GELU(),
            nn.Dropout2d(cfg.pitch_dropout),
        )
        # Learnable freq->pitch projection. (B, C, T, 264) @ (264, 88) -> (B, C, T, 88).
        self.freq_to_pitch = nn.Linear(N_BINS, N_PITCHES, bias=False)

        # Onset predicts directly from pitch features.
        self.onset_head = nn.Conv2d(cfg.pitch_refine_channels, 1, kernel_size=1)

        # Offset predicts directly from pitch features (parallel to onset).
        # Replaces the brittle frame-prob falloff for note end detection.
        self.offset_head = nn.Conv2d(cfg.pitch_refine_channels, 1, kernel_size=1)

        # Note head consumes pitch features + (detached) onset probabilities
        # as an extra channel — Onsets-and-Frames conditioning.
        self.note_head = nn.Conv2d(cfg.pitch_refine_channels + 1, 1, kernel_size=1)

        # ---- Instrument branch -------------------------------------------
        # Freq-strided conv before pooling.
        self.inst_proj = nn.Sequential(
            nn.Conv2d(
                in_ch, cfg.inst_channels,
                kernel_size=(3, cfg.inst_freq_stride * 2 - 1),
                stride=(1, cfg.inst_freq_stride),
                padding=(1, cfg.inst_freq_stride - 1),
                bias=False,
            ),
            nn.BatchNorm2d(cfg.inst_channels),
            nn.GELU(),
        )

        # Multi-scale frequency pyramid pooling. Concatenates pooled views
        # at multiple band resolutions, then 1x1 conv collapses to inst_channels.
        bands_total = sum(cfg.inst_pool_bands)
        # Each band representation is mean-pooled along F to band size, then
        # the (C, T, band_total) tensor is collapsed across bands by a Linear.
        self.inst_pool_bands = tuple(cfg.inst_pool_bands)
        self.inst_pool_collapse = nn.Linear(bands_total, 1, bias=False)

        # Note-activity conditioning: one extra scalar per (B, T) appended to
        # the time-feature vector. Implemented as a Linear(C+1 -> C) before
        # the conformer stack so the conformer sees full inst_channels dim.
        self.inst_note_inject = nn.Linear(cfg.inst_channels + 1, cfg.inst_channels)

        self.inst_blocks = nn.ModuleList([
            ConformerBlock(
                dim=cfg.inst_channels,
                num_heads=cfg.inst_conformer_heads,
                ff_mult=cfg.inst_conformer_ff_mult,
                conv_kernel=cfg.inst_conformer_kernel,
                dropout=cfg.inst_dropout,
            )
            for _ in range(cfg.inst_conformer_blocks)
        ])
        self.inst_head = nn.Linear(cfg.inst_channels, N_INSTRUMENTS)

        # ---- Init ---------------------------------------------------------
        self._init_weights()
        self._init_freq_to_pitch_identity()

    # -- weight init --------------------------------------------------------

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _init_freq_to_pitch_identity(self) -> None:
        """Initialize freq_to_pitch so each pitch p starts by averaging the 3
        CQT bins centered on it. Standard `_init_weights` overrides this with
        random init, so we apply this AFTER the generic init.
        """
        with torch.no_grad():
            w = torch.zeros(N_PITCHES, N_BINS)
            for p in range(N_PITCHES):
                lo = p * BINS_PER_SEMITONE
                hi = lo + BINS_PER_SEMITONE
                w[p, lo:hi] = 1.0 / BINS_PER_SEMITONE
            # Add small noise to break exact symmetry (lets each pitch differentiate).
            w = w + 0.01 * torch.randn_like(w)
            self.freq_to_pitch.weight.copy_(w)

    # -- helpers ------------------------------------------------------------

    def _multi_scale_pool(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T, F') -> (B, C, T) via pyramid pooling + learned collapse.

        Pools to several band counts, concatenates along F, and collapses
        with a learned linear over the band-total axis.
        """
        T = x.size(2)
        pooled = []
        for n_bands in self.inst_pool_bands:
            # adaptive_avg_pool2d on (T_dim, F_dim) -> (T, n_bands)
            pooled.append(F.adaptive_avg_pool2d(x, (T, n_bands)))
        # Concat along F-axis: (B, C, T, sum(bands))
        cat = torch.cat(pooled, dim=-1)
        # Collapse F-axis with a learned 1D linear -> (B, C, T, 1)
        out = self.inst_pool_collapse(cat)
        return out.squeeze(-1)

    # -- forward ------------------------------------------------------------

    def forward(self, hcqt: torch.Tensor) -> dict[str, torch.Tensor]:
        if hcqt.dim() != 4 or hcqt.size(1) != N_HARMONICS or hcqt.size(-1) != N_BINS:
            raise ValueError(
                f"expected hcqt shape (B, {N_HARMONICS}, T, {N_BINS}), got {tuple(hcqt.shape)}"
            )

        x = self.stem(hcqt)                              # (B, C0, T, 264)
        x = self.backbone(x)                             # (B, Cb, T, 264)

        # ---- Pitch branch -------------------------------------------------
        p = self.pitch_refine(x)                         # (B, Cp, T, 264)
        p = self.freq_to_pitch(p)                        # (B, Cp, T, 88)

        onset_logits = self.onset_head(p).squeeze(1)     # (B, T, 88)
        offset_logits = self.offset_head(p).squeeze(1)   # (B, T, 88)

        # Onsets-and-Frames conditioning: append detached onset probs as a
        # channel into the note head so frames know where notes start.
        onset_probs = torch.sigmoid(onset_logits).detach().unsqueeze(1)  # (B, 1, T, 88)
        note_input = torch.cat([p, onset_probs], dim=1)  # (B, Cp+1, T, 88)
        note_logits = self.note_head(note_input).squeeze(1)              # (B, T, 88)

        # ---- Instrument branch -------------------------------------------
        i = self.inst_proj(x)                            # (B, Ci, T, F')
        i = self._multi_scale_pool(i)                    # (B, Ci, T)
        i = i.transpose(1, 2).contiguous()               # (B, T, Ci)

        # Note-activity conditioning: pitch tells the instrument branch
        # where to look in time. We use the detached *note* logits' average
        # activity as a one-channel hint.
        note_activity = torch.sigmoid(note_logits).detach().mean(dim=-1, keepdim=True)  # (B, T, 1)
        i = torch.cat([i, note_activity], dim=-1)        # (B, T, Ci+1)
        i = self.inst_note_inject(i)                     # (B, T, Ci)

        for block in self.inst_blocks:
            i = block(i)

        inst_logits = self.inst_head(i)                  # (B, T, 17)

        # Track-level instrument prediction: max-pool over time gives a
        # "this clip contains instrument k" signal.
        inst_clip_logits, _ = inst_logits.max(dim=1)     # (B, 17)

        return {
            "note": note_logits,
            "onset": onset_logits,
            "offset": offset_logits,
            "instrument": inst_logits,
            "instrument_clip": inst_clip_logits,
        }


# ============================================================================
# Utilities
# ============================================================================

def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def parameter_breakdown(model: PITNet) -> str:
    """Pretty per-submodule param count for budgeting."""
    rows = []
    for name in (
        "stem", "backbone",
        "pitch_refine", "freq_to_pitch",
        "onset_head", "offset_head", "note_head",
        "inst_proj", "inst_pool_collapse", "inst_note_inject",
        "inst_blocks", "inst_head",
    ):
        sub = getattr(model, name)
        n = sum(p.numel() for p in sub.parameters())
        rows.append((name, n))
    width = max(len(r[0]) for r in rows)
    lines = [f"{name:>{width}}: {n:>9,}" for name, n in rows]
    total = sum(n for _, n in rows)
    lines.append("-" * (width + 11))
    lines.append(f"{'total':>{width}}: {total:>9,}")
    return "\n".join(lines)


# ============================================================================
# CLI sanity check
# ============================================================================

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=256, help="time frames for the test")
    ap.add_argument("--B", type=int, default=2, help="batch size for the test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = ModelConfig()
    model = PITNet(cfg).to(args.device)
    trainable, total = count_parameters(model)
    print(f"Trainable params: {trainable:,}")
    print(f"Total params:     {total:,}")
    print()
    print("Per-submodule:")
    print(parameter_breakdown(model))
    print()

    x = torch.randn(args.B, N_HARMONICS, args.T, N_BINS, device=args.device)
    model.eval()
    with torch.inference_mode():
        out = model(x)
    print(f"Input:  {tuple(x.shape)}")
    for k, v in out.items():
        print(f"  {k:>16}: {tuple(v.shape)} dtype={v.dtype}")

    # Variable-length check.
    x2 = torch.randn(1, N_HARMONICS, 137, N_BINS, device=args.device)
    with torch.inference_mode():
        out2 = model(x2)
    print(f"\nVariable T check (T=137):")
    for k, v in out2.items():
        print(f"  {k:>16}: {tuple(v.shape)}")
