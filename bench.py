"""
Inference cost benchmarks for PIT-Net.

Reports:
- Trainable parameter count (split by submodule).
- FLOPs per second of audio at the operating sequence length.
- Wall-clock latency on CPU and (if available) GPU, with warmup + repetition.
- Realtime factor: how many seconds of audio can the model process in 1 sec.

The numbers go into the paper's "lightweight" claim, so we do this carefully.

Usage
-----
    python bench.py
    python bench.py --ckpt outputs/checkpoints/best.ckpt
    python bench.py --device cpu        # force CPU only
    python bench.py --T 256             # frames per forward (default ~6 sec audio)
    python bench.py --n_iter 100        # latency repetitions
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, median

import torch

from model import (
    N_BINS,
    N_HARMONICS,
    PITNet,
    count_parameters,
    parameter_breakdown,
)


# ============================================================================
# FLOPs (best-effort)
# ============================================================================

def try_count_flops(model: torch.nn.Module, input_shape: tuple[int, ...]) -> int | None:
    """Try several FLOP counters; return None if none work."""
    x = torch.zeros(*input_shape)

    # 1) fvcore
    try:
        from fvcore.nn import FlopCountAnalysis
        with torch.no_grad():
            return int(FlopCountAnalysis(model, x).total())
    except Exception:
        pass

    # 2) ptflops
    try:
        from ptflops import get_model_complexity_info
        macs, _ = get_model_complexity_info(
            model, input_shape[1:], as_strings=False, print_per_layer_stat=False,
            verbose=False,
        )
        return int(macs * 2)
    except Exception:
        pass

    # 3) thop
    try:
        from thop import profile
        with torch.no_grad():
            macs, _ = profile(model, inputs=(x,), verbose=False)
        return int(macs * 2)
    except Exception:
        pass

    return None


# ============================================================================
# Latency
# ============================================================================

def time_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    n_warmup: int,
    n_iter: int,
    device: torch.device,
) -> dict:
    model.eval()
    sync = (
        (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    )

    with torch.inference_mode():
        for _ in range(n_warmup):
            model(x)
        sync()
        times: list[float] = []
        for _ in range(n_iter):
            sync()
            t0 = time.perf_counter()
            model(x)
            sync()
            times.append(time.perf_counter() - t0)

    return {
        "mean_ms": mean(times) * 1000,
        "median_ms": median(times) * 1000,
        "min_ms": min(times) * 1000,
        "max_ms": max(times) * 1000,
        "stdev_ms": (sum((t - mean(times)) ** 2 for t in times) / max(len(times) - 1, 1)) ** 0.5 * 1000,
    }


def realtime_factor(
    median_ms: float, T: int, hop_length: int, sr: int
) -> float:
    """Seconds of audio processed per second of wall time."""
    audio_seconds = T * hop_length / sr
    return audio_seconds / (median_ms / 1000.0)


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="Optional checkpoint path. If omitted, uses random weights "
                         "(parameter count + FLOPs are unaffected).")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--T", type=int, default=256,
                    help="Frames per forward. 256 frames at hop=512, sr=22050 ~= 5.95 sec.")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--n_warmup", type=int, default=5)
    ap.add_argument("--n_iter", type=int, default=50)
    ap.add_argument("--hop_length", type=int, default=512)
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--out", default=None,
                    help="Optional JSON output path. Default: outputs/bench.json.")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else Path("outputs/bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Build model.
    model = PITNet()
    if args.ckpt:
        from train import PITNetLitModule
        ckpt = Path(args.ckpt)
        if not ckpt.exists():
            print(f"ERROR: checkpoint not found at {ckpt}", file=sys.stderr)
            return 1
        # Load weights only; we don't need the trainer state for benchmarking.
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        # Strip Lightning's "model." prefix.
        sd = {k.removeprefix("model."): v for k, v in sd.items() if k.startswith("model.")}
        missing = model.load_state_dict(sd, strict=False)
        if missing.missing_keys or missing.unexpected_keys:
            print(f"  state_dict loaded with missing={len(missing.missing_keys)} "
                  f"unexpected={len(missing.unexpected_keys)}")
    model.eval()

    # Parameter budget.
    trainable, total = count_parameters(model)
    bytes_fp32 = total * 4
    bytes_fp16 = total * 2

    print("Parameter budget")
    print("-" * 60)
    print(f"  trainable:   {trainable:>10,}")
    print(f"  total:       {total:>10,}")
    print(f"  size (fp32): {bytes_fp32 / 1024**2:>10.2f} MB")
    print(f"  size (fp16): {bytes_fp16 / 1024**2:>10.2f} MB")
    print()
    print(parameter_breakdown(model))

    # FLOPs at the operating shape.
    flops_input_shape = (1, N_HARMONICS, args.T, N_BINS)
    flops = try_count_flops(model, flops_input_shape)
    if flops is None:
        print("\nFLOP counter not available (try `pip install fvcore`).")
    else:
        audio_seconds = args.T * args.hop_length / args.sr
        flops_per_sec = flops / audio_seconds
        print(f"\nFLOPs per forward (T={args.T}, B=1): {flops:>14,}  ({flops/1e6:.2f} MFLOPs)")
        print(f"FLOPs per second of audio:           {flops_per_sec:>14,.0f}  "
              f"({flops_per_sec/1e6:.2f} MFLOPs/sec)")

    # Latency.
    devices: list[torch.device] = []
    if args.device in ("auto", "cpu") or args.device == "cpu":
        devices.append(torch.device("cpu"))
    if args.device in ("auto", "cuda") and torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    latency: dict[str, dict] = {}
    for d in devices:
        m = model.to(d)
        x = torch.randn(args.batch_size, N_HARMONICS, args.T, N_BINS, device=d)
        print(f"\nLatency on {d.type}:")
        timings = time_forward(m, x, args.n_warmup, args.n_iter, d)
        rtf = realtime_factor(timings["median_ms"], args.T, args.hop_length, args.sr)
        for k, v in timings.items():
            print(f"  {k:>10}: {v:>8.2f}")
        print(f"  realtime factor: {rtf:.1f}x  "
              f"(can process {rtf:.1f} sec of audio per sec of wall time)")
        latency[d.type] = {**timings, "realtime_factor": rtf}

    # Save summary
    summary = {
        "params": {
            "trainable": int(trainable),
            "total": int(total),
            "fp32_bytes": bytes_fp32,
            "fp16_bytes": bytes_fp16,
        },
        "flops_per_forward": int(flops) if flops else None,
        "flops_per_second_of_audio": (
            int(flops / (args.T * args.hop_length / args.sr)) if flops else None
        ),
        "latency": latency,
        "config": {
            "T": args.T,
            "batch_size": args.batch_size,
            "hop_length": args.hop_length,
            "sr": args.sr,
            "n_warmup": args.n_warmup,
            "n_iter": args.n_iter,
            "ckpt": args.ckpt,
        },
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
