"""
End-to-end audio -> MIDI + instrument timeline.

Loads any audio file, computes HCQT, runs the trained model, decodes notes
into MIDI and instruments into a per-class time-segmented timeline, and
writes:

    <output_dir>/<stem>.mid           # pitch transcription, one program per
                                       # detected GM family
    <output_dir>/<stem>.instruments.json   # instrument timeline + clip prediction
    <output_dir>/<stem>.pianoroll.png      # optional piano-roll figure

Usage
-----
    python transcribe.py path/to/audio.flac \\
        --ckpt outputs/checkpoints/best.ckpt \\
        --thresholds outputs/checkpoints/thresholds.json

    python transcribe.py path/to/audio.wav --no_plot
    python transcribe.py path/to/audio.mp3 --output_dir results/

The HCQT computation matches preprocess.py exactly so there's no domain shift.
Long audio is processed in overlapping chunks; outputs are stitched with a
linear cross-fade in the overlap region.

Notes
-----
- This is a transcription tool: results on real recordings will differ from
  the Slakh test numbers in the paper because Slakh is synthetic.
- Instrument timeline uses a longer median-filter smoothing window than the
  per-frame head, since instrument identity is stable over hundreds of ms.
- MIDI program selection: each predicted instrument gets a representative GM
  program (family * 8). Drums get channel 10 in the MIDI file.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from dataset import load_stats
from evaluate_mir_eval import decode_notes_pred
from model import N_BINS, N_HARMONICS, N_INSTRUMENTS, N_PITCHES
from preprocess import Config as PreprocConfig, HCQTExtractor, n_frames_from_audio
from train import PITNetLitModule


# Same family names used in the paper (matches evaluate.py).
INSTRUMENT_NAMES = [
    "Piano", "Chromatic Perc.", "Organ", "Guitar",
    "Bass", "Strings", "Ensemble", "Brass",
    "Reed", "Pipe", "Synth Lead", "Synth Pad",
    "Synth Effects", "Ethnic", "Percussive", "Sound Effects",
    "Drums",
]
assert len(INSTRUMENT_NAMES) == N_INSTRUMENTS

# Representative GM program per family (family * 8 puts us at the canonical
# anchor of each GM bank — Acoustic Grand for Piano, Acoustic Bass for Bass,
# etc.). Drums (class 16) is special: channel 10 in MIDI.
GM_PROGRAM_PER_FAMILY = [i * 8 for i in range(16)]


@dataclass
class TranscribeConfig:
    chunk_frames: int = 512        # ~12 sec at hop=512
    overlap_frames: int = 64       # crossfade region between chunks
    instrument_smooth_window: int = 21   # ~0.5 sec median filter on inst probs
    note_min_off_frames: int = 2
    inst_min_segment_frames: int = 11    # ~0.25 sec minimum instrument segment


# ============================================================================
# Inference: audio -> per-frame probabilities (note, onset, instrument)
# ============================================================================

@torch.inference_mode()
def predict_audio(
    audio: np.ndarray,
    sr: int,
    lit: PITNetLitModule,
    extractor: HCQTExtractor,
    mean: np.ndarray,
    std: np.ndarray,
    cfg: TranscribeConfig,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run the model end-to-end on a (possibly long) audio array.

    We compute HCQT once over the whole signal (cheap on GPU), then run the
    model in overlapping chunks with linear cross-fade.

    Returns
    -------
    dict with float32 arrays:
        note            : (T, 88)
        onset           : (T, 88)
        offset          : (T, 88)
        instrument      : (T, 17)
        instrument_clip : (17,)
    """
    # 1. HCQT (T, F, C) in dB. Same dtype/range as preprocess.py.
    hcqt = extractor(audio.astype(np.float32))
    np.clip(hcqt, -80.0, 0.0, out=hcqt)
    # Normalize.
    hcqt = ((hcqt - mean) / std).astype(np.float32)
    T = hcqt.shape[0]

    # 2. Allocate outputs.
    note_p = np.zeros((T, N_PITCHES), dtype=np.float32)
    onset_p = np.zeros((T, N_PITCHES), dtype=np.float32)
    offset_p = np.zeros((T, N_PITCHES), dtype=np.float32)
    inst_p = np.zeros((T, N_INSTRUMENTS), dtype=np.float32)
    weight = np.zeros((T,), dtype=np.float32)
    inst_clip_logits_max = -np.inf * np.ones(N_INSTRUMENTS, dtype=np.float32)

    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # 3. Walk in overlapping chunks.
    step = max(1, cfg.chunk_frames - cfg.overlap_frames)
    starts = list(range(0, max(T - cfg.overlap_frames, 1), step))
    if starts and starts[-1] + cfg.chunk_frames < T:
        starts.append(max(0, T - cfg.chunk_frames))

    for s in tqdm(starts, desc="model", unit="chunk", leave=False):
        e = min(s + cfg.chunk_frames, T)
        chunk = hcqt[s:e]                                     # (T_c, F, C)
        # (T_c, F, C) -> (1, C, T_c, F)
        x = torch.from_numpy(np.transpose(chunk, (2, 0, 1))).unsqueeze(0)
        x = x.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            out = lit.model(x)

        chunk_note = torch.sigmoid(out["note"]).float().cpu().numpy()[0]
        chunk_onset = torch.sigmoid(out["onset"]).float().cpu().numpy()[0]
        chunk_offset = (torch.sigmoid(out["offset"]).float().cpu().numpy()[0]
                        if "offset" in out else None)
        chunk_inst = torch.sigmoid(out["instrument"]).float().cpu().numpy()[0]
        # Track-level: aggregate via max of clip_logits across chunks.
        clip_logits = out["instrument_clip"].float().cpu().numpy()[0]
        inst_clip_logits_max = np.maximum(inst_clip_logits_max, clip_logits)

        # Triangular window for cross-fading.
        L = chunk_note.shape[0]
        w = np.ones(L, dtype=np.float32)
        ramp = min(cfg.overlap_frames, L // 2)
        if ramp > 0:
            ramp_in = np.linspace(0, 1, ramp, dtype=np.float32)
            ramp_out = np.linspace(1, 0, ramp, dtype=np.float32)
            if s > 0:
                w[:ramp] = ramp_in
            if e < T:
                w[-ramp:] = ramp_out

        note_p[s:e] += chunk_note * w[:, None]
        onset_p[s:e] += chunk_onset * w[:, None]
        if chunk_offset is not None:
            offset_p[s:e] += chunk_offset * w[:, None]
        inst_p[s:e] += chunk_inst * w[:, None]
        weight[s:e] += w

    # Avoid division by zero on tail samples; mask is always >= 1 for covered frames.
    weight = np.maximum(weight, 1e-6)
    note_p /= weight[:, None]
    onset_p /= weight[:, None]
    offset_p /= weight[:, None]
    inst_p /= weight[:, None]

    # Clip-level: convert pooled logits to probability.
    inst_clip_p = 1.0 / (1.0 + np.exp(-inst_clip_logits_max))

    return {
        "note": note_p,
        "onset": onset_p,
        "offset": offset_p,
        "instrument": inst_p,
        "instrument_clip": inst_clip_p,
    }


# ============================================================================
# Instrument timeline: smoothed per-class segments
# ============================================================================

def _median_filter_1d(x: np.ndarray, window: int) -> np.ndarray:
    """Causal-symmetric median over `window` samples along axis 0."""
    if window <= 1:
        return x
    half = window // 2
    pad = ((half, half),) + ((0, 0),) * (x.ndim - 1)
    padded = np.pad(x, pad, mode="edge")
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = np.median(padded[i:i + window], axis=0)
    return out


def instrument_timeline(
    inst_p: np.ndarray,                # (T, 17) probabilities
    thresholds: np.ndarray,            # (17,) per-class
    smooth_window: int,
    min_segment_frames: int,
    frames_per_sec: float,
) -> list[dict]:
    """Convert per-frame instrument probs to a list of (instr, start, end) segments."""
    smoothed = _median_filter_1d(inst_p, smooth_window)
    active = smoothed >= thresholds                        # (T, 17) bool

    segments: list[dict] = []
    T, C = active.shape
    for c in range(C):
        col = active[:, c]
        if not col.any():
            continue
        diff = np.diff(np.concatenate(([False], col, [False])).astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends):
            if e - s < min_segment_frames:
                continue
            mean_conf = float(smoothed[s:e, c].mean())
            segments.append({
                "instrument": INSTRUMENT_NAMES[c],
                "class_idx": int(c),
                "start_sec": float(s / frames_per_sec),
                "end_sec": float(e / frames_per_sec),
                "duration_sec": float((e - s) / frames_per_sec),
                "mean_confidence": mean_conf,
            })

    segments.sort(key=lambda d: (d["start_sec"], d["class_idx"]))
    return segments


# ============================================================================
# MIDI writing
# ============================================================================

def write_midi(
    intervals: np.ndarray,            # (N, 2) seconds
    pitches: np.ndarray,              # (N,) MIDI numbers
    instruments_present: list[int],   # class indices found in the timeline
    out_path: Path,
) -> None:
    """Write a MIDI file with one program per detected non-drum instrument family.

    Note assignment is naive: we don't know which instrument plays which note,
    so we put all transcribed notes on the *first* non-drum instrument program
    detected (or Acoustic Grand Piano if none). Drums get their own track only
    if present in the timeline.

    For per-instrument note attribution, we'd need the model to predict which
    instrument is responsible for each pitch — that's outside our current scope.
    """
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()

    # Pick the primary non-drum program for the pitch transcription track.
    non_drum = [c for c in instruments_present if c != 16]
    if non_drum:
        primary_family = non_drum[0]
        primary_program = GM_PROGRAM_PER_FAMILY[primary_family]
        primary_name = INSTRUMENT_NAMES[primary_family]
    else:
        primary_program = 0  # Acoustic Grand Piano fallback
        primary_name = "Piano (default)"

    pitch_track = pretty_midi.Instrument(
        program=primary_program, is_drum=False, name=primary_name
    )
    for (s, e), p in zip(intervals, pitches):
        if e <= s:
            continue
        pitch_track.notes.append(pretty_midi.Note(
            velocity=80, pitch=int(p), start=float(s), end=float(e)
        ))
    pm.instruments.append(pitch_track)

    # Drum track if drums were detected — we don't transcribe drum hits per se,
    # so the drum track is left empty. Including it documents the prediction.
    if 16 in instruments_present:
        drum_track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        pm.instruments.append(drum_track)

    pm.write(str(out_path))


# ============================================================================
# Optional piano-roll figure
# ============================================================================

def render_pianoroll(
    note_p: np.ndarray,                  # (T, 88) probs
    onset_p: np.ndarray,                 # (T, 88) probs
    inst_p: np.ndarray,                  # (T, 17) probs
    intervals: np.ndarray,               # (N, 2) decoded note intervals (sec)
    pitches: np.ndarray,                 # (N,) MIDI
    inst_segments: list[dict],
    frames_per_sec: float,
    fmin_midi: int,
    out_path: Path,
) -> None:
    """Three-panel figure: HCQT-like piano roll, predicted notes, instrument bars."""
    import matplotlib.pyplot as plt

    T = note_p.shape[0]
    duration_sec = T / frames_per_sec
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1.5]})

    # Panel 1: predicted note probabilities
    axes[0].imshow(
        note_p.T, aspect="auto", origin="lower",
        extent=(0, duration_sec, fmin_midi, fmin_midi + N_PITCHES),
        cmap="magma", vmin=0, vmax=1,
    )
    axes[0].set_ylabel("MIDI pitch")
    axes[0].set_title("Note probability (frame head)")

    # Panel 2: decoded note events
    for (s, e), p in zip(intervals, pitches):
        axes[1].plot([s, e], [p, p], color="C0", linewidth=2)
    axes[1].set_ylim(fmin_midi, fmin_midi + N_PITCHES)
    axes[1].set_ylabel("MIDI pitch")
    axes[1].set_title("Decoded note events")

    # Panel 3: instrument timeline
    palette = plt.cm.tab20(np.linspace(0, 1, N_INSTRUMENTS))
    yticks: list[float] = []
    ylabels: list[str] = []
    drawn_classes: set[int] = set()
    for seg in inst_segments:
        c = seg["class_idx"]
        y = c
        axes[2].barh(
            y=y, width=seg["end_sec"] - seg["start_sec"],
            left=seg["start_sec"], color=palette[c], alpha=0.8, height=0.7,
        )
        if c not in drawn_classes:
            yticks.append(y)
            ylabels.append(INSTRUMENT_NAMES[c])
            drawn_classes.add(c)
    axes[2].set_yticks(yticks)
    axes[2].set_yticklabels(ylabels)
    axes[2].set_ylim(-0.5, N_INSTRUMENTS - 0.5)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Detected instruments (median-smoothed)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


# ============================================================================
# CLI
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help="Path to audio file (FLAC/WAV/MP3/etc.)")
    ap.add_argument("--ckpt", default="outputs/checkpoints/best.ckpt")
    ap.add_argument("--thresholds", default="outputs/checkpoints/thresholds.json")
    ap.add_argument("--data_dir", default="/mnt/d/slakh_preprocessed_v2",
                    help="For loading stats.json (z-score normalization).")
    ap.add_argument("--output_dir", default="outputs/transcriptions")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_plot", action="store_true",
                    help="Skip the piano-roll PNG.")
    ap.add_argument("--chunk_frames", type=int, default=512)
    ap.add_argument("--overlap_frames", type=int, default=64)
    ap.add_argument("--smooth_window", type=int, default=21,
                    help="Median filter (frames) on instrument probs (~0.5 sec).")
    ap.add_argument("--min_inst_segment_frames", type=int, default=11)
    ap.add_argument("--note_smooth_window", type=int, default=0,
                    help="Median filter (frames) on note_probs before offset "
                         "detection. Off by default (didn't help on Slakh).")
    ap.add_argument("--decoder", choices=("auto", "offset_head", "frame_falloff", "hybrid"),
                    default="frame_falloff",
                    help="Note end detection. 'frame_falloff' (default) is the "
                         "production decoder; offset-head variants are kept for ablation.")
    args = ap.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"ERROR: audio not found: {audio_path}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = audio_path.stem

    # Load model + thresholds.
    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"ERROR: checkpoint not found: {ckpt}", file=sys.stderr)
        return 1
    thr_path = Path(args.thresholds)
    if not thr_path.exists():
        print(f"ERROR: thresholds not found: {thr_path}\n"
              "Run calibrate_thresholds.py first.", file=sys.stderr)
        return 1
    thresholds = json.loads(thr_path.read_text())
    note_thr_raw = thresholds["note"]
    onset_thr_raw = thresholds["onset"]
    note_thr = (np.asarray(note_thr_raw, dtype=np.float32)
                if isinstance(note_thr_raw, list) else float(note_thr_raw))
    onset_thr = (np.asarray(onset_thr_raw, dtype=np.float32)
                 if isinstance(onset_thr_raw, list) else float(onset_thr_raw))
    offset_thr = None
    if "offset" in thresholds and thresholds["offset"] is not None:
        off_raw = thresholds["offset"]
        offset_thr = (np.asarray(off_raw, dtype=np.float32)
                      if isinstance(off_raw, list) else float(off_raw))
    inst_thrs = np.asarray(thresholds["instrument"], dtype=np.float32)

    print(f"Loading {ckpt}")
    device = torch.device(args.device)
    lit = PITNetLitModule.load_from_checkpoint(str(ckpt), map_location=device)
    lit.eval().to(device)

    # HCQT extractor + per-channel stats.
    pcfg = PreprocConfig()
    print(f"Building HCQT extractor on {device.type}")
    extractor = HCQTExtractor(pcfg, device=device.type if device.type == "cuda" else "cpu")
    mean, std = load_stats(Path(args.data_dir) / "stats.json")

    # Load audio.
    import librosa
    print(f"Loading audio: {audio_path}")
    y, sr = librosa.load(str(audio_path), sr=pcfg.sr, mono=True)
    print(f"  duration: {len(y) / sr:.2f} sec  | sample rate: {sr} Hz")

    cfg = TranscribeConfig(
        chunk_frames=args.chunk_frames,
        overlap_frames=args.overlap_frames,
        instrument_smooth_window=args.smooth_window,
        inst_min_segment_frames=args.min_inst_segment_frames,
    )

    out = predict_audio(y, sr, lit, extractor, mean, std, cfg, device)

    # Decode notes.
    frames_per_sec = pcfg.sr / pcfg.hop_length
    intervals, pitches = decode_notes_pred(
        out["note"], out["onset"],
        note_thr=note_thr, onset_thr=onset_thr,
        min_off_frames=cfg.note_min_off_frames,
        frames_per_sec=frames_per_sec,
        fmin_midi=pcfg.fmin_midi,
        note_smooth_window=args.note_smooth_window,
        offset_probs=out["offset"] if offset_thr is not None else None,
        offset_thr=offset_thr,
        decoder_mode=args.decoder,
    )

    # Decode instruments.
    inst_segments = instrument_timeline(
        out["instrument"], inst_thrs,
        smooth_window=cfg.instrument_smooth_window,
        min_segment_frames=cfg.inst_min_segment_frames,
        frames_per_sec=frames_per_sec,
    )

    # Clip-level top instruments.
    clip_p = out["instrument_clip"]
    top_clip = sorted(
        [(INSTRUMENT_NAMES[i], float(clip_p[i])) for i in range(N_INSTRUMENTS)],
        key=lambda kv: -kv[1],
    )

    # Write MIDI.
    instruments_present = sorted({s["class_idx"] for s in inst_segments})
    midi_path = out_dir / f"{stem}.mid"
    write_midi(intervals, pitches, instruments_present, midi_path)

    # Write JSON summary.
    json_path = out_dir / f"{stem}.instruments.json"
    json_path.write_text(json.dumps({
        "audio": str(audio_path),
        "duration_sec": float(len(y) / sr),
        "n_notes": int(len(intervals)),
        "instrument_segments": inst_segments,
        "clip_predictions_sorted": [
            {"instrument": name, "probability": p} for name, p in top_clip
        ],
    }, indent=2))

    # Optional plot.
    if not args.no_plot:
        try:
            png_path = out_dir / f"{stem}.pianoroll.png"
            render_pianoroll(
                out["note"], out["onset"], out["instrument"],
                intervals, pitches, inst_segments,
                frames_per_sec=frames_per_sec, fmin_midi=pcfg.fmin_midi,
                out_path=png_path,
            )
        except ImportError:
            print("matplotlib not available; skipping piano-roll figure.")
        except Exception as e:
            print(f"plot failed: {type(e).__name__}: {e}")

    # Pretty-print summary.
    print(f"\nNotes detected: {len(intervals)}")
    print(f"\nInstrument segments: {len(inst_segments)}")
    if inst_segments:
        unique = sorted({s["instrument"] for s in inst_segments})
        print(f"  Active instruments: {', '.join(unique)}")
    print("\nClip-level top-5 predictions:")
    for name, p in top_clip[:5]:
        print(f"  {name:<18} {p:.3f}")

    print(f"\nWrote:")
    print(f"  {midi_path}")
    print(f"  {json_path}")
    if not args.no_plot:
        print(f"  {out_dir / (stem + '.pianoroll.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
