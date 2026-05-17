# PIT-Net

A lightweight (~0.76M-parameter) multi-task model for **polyphonic music
transcription and frame-level instrument identification** on Slakh2100.

Trained on synthetic mixtures from the [Slakh2100](https://www.slakh.com/)
dataset, the model takes a Harmonic Constant-Q Transform of the audio and
produces:

- **Note activity** per pitch (MIDI 21–108)
- **Note onsets** per pitch
- **Frame-level instrument** activity (16 General MIDI families + drums)
- **Clip-level instrument** prediction (track-level pooling)

It runs in a single forward pass at **48× realtime on CPU / 400× on GPU**.

## Headline numbers (Slakh2100 test, 151 tracks)

| Metric | Value |
|---|---|
| Trainable parameters | **755,217** (~0.76M) |
| Disk size (fp16) | 1.44 MB |
| FLOPs / sec of audio | 1.49 GFLOPs |
| Note onset F1 (mir_eval, 50 ms tol.) | **0.447** |
| Note onset+offset F1 (mir_eval) | 0.202 |
| Frame note F1 (calibrated, micro) | 0.710 |
| Frame instrument F1 (calibrated, micro) | 0.665 |
| Clip-level instrument F1 (calibrated, micro) | 0.753 |

### Comparison vs. published baselines

| Model | Year | Params | Onset F1 | Inst F1 (micro) |
|---|---|---|---|---|
| basic-pitch (Spotify) | 2022 | 17k | 0.324 | n/a |
| **PIT-Net (this repo)** | 2026 | **0.76M** | **0.447** | **0.665 / 0.753** |
| MT3 | 2022 | 60M | ~0.78 (paper) | ~0.72 |
| YourMT3+ | 2024 | 70M+ | ~0.80 (paper) | ~0.74 |

basic-pitch was evaluated with the same `mir_eval` script on the same Slakh
test split (`baseline_basic_pitch.py`). MT3 / YourMT3+ numbers are quoted from
the original papers.

## Repository structure

```
preprocess.py             # Slakh -> HCQT + factorized targets (.npz output)
convert_to_mmap.py        # one-time: .npz -> uncompressed mmap-able .npy dirs
dataset.py                # PyTorch Dataset + augmentations (mixup, pitch-shift,
                          #  spec-augment, harmonic masking, gain jitter)
model.py                  # PITNet architecture
train.py                  # Lightning training loop (focal/BCE losses, cosine LR)
compute_class_weights.py  # per-class pos_weight from training set frequencies
calibrate_thresholds.py   # per-class threshold calibration on val
evaluate.py               # frame-level F1 sweep + per-instrument breakdown
evaluate_mir_eval.py      # note-level F1 with onset tolerance
baseline_basic_pitch.py   # Spotify basic-pitch on the same evaluation script
bench.py                  # parameter count, FLOPs, CPU/GPU latency
transcribe.py             # audio -> MIDI + instrument timeline
inspect_npz.py            # quick sanity inspector for preprocessed files
tests/                    # pytest smoke tests (model, dataset, preprocess, train)
SETUP.md                  # WSL/Linux environment setup
requirements.txt          # runtime deps
requirements-dev.txt      # tooling (pytest, ruff, jupyter, fvcore)
```

## Setup

See `SETUP.md` for the full WSL setup. Short version:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install torch==2.3.1 torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## End-to-end pipeline

```bash
# 1. Preprocess Slakh into HCQT npz files (~1.5 hr on GPU)
python preprocess.py \
    --input_dir /path/to/slakh2100_flac_redux \
    --output_dir /path/to/slakh_preprocessed_v2

# 2. Convert to fast mmap-able layout with compact dtypes (~17 min)
python convert_to_mmap.py \
    --input_dir /path/to/slakh_preprocessed_v2 \
    --n_jobs 4 --delete_npz

# 3. Compute per-class pos_weights for the instrument head
python compute_class_weights.py \
    --data_dir /path/to/slakh_preprocessed_v2

# 4. Train (~5 hr on a 6 GB consumer GPU)
python train.py \
    --data_dir /path/to/slakh_preprocessed_v2 \
    --inst_class_weights_path /path/to/slakh_preprocessed_v2/class_weights.json \
    --max_epochs 40

# 5. Calibrate per-class thresholds on val + evaluate on test
python calibrate_thresholds.py \
    --ckpt outputs/checkpoints/best.ckpt

# 6. Note-level mir_eval F1 (the AMT-standard metric)
python evaluate_mir_eval.py \
    --ckpt outputs/checkpoints/best.ckpt \
    --thresholds outputs/checkpoints/thresholds.json

# 7. Inference cost benchmarks
python bench.py --ckpt outputs/checkpoints/best.ckpt

# 8. Transcribe an arbitrary audio file
python transcribe.py path/to/audio.flac
```

## Architecture

PIT-Net has three components:

1. **Stem + backbone**: 6-block depthwise-separable CNN with frequency-dilated
   kernels and squeeze-and-excitation gating, preserving full time and
   frequency resolution.
2. **Pitch branch**: small refinement conv, then a learned `Linear(264, 88)`
   projection from CQT bins onto the MIDI grid (initialized with an
   identity-style prior). Two 1×1 heads predict note activity and onsets,
   with onset probabilities fed back as a conditioning channel into the note
   head (the Onsets-and-Frames trick).
3. **Instrument branch**: stride-down to a multi-scale frequency pyramid
   (4 + 16 + 64 bands), pool, then a 2-block Conformer encoder over time. A
   detached note-activity signal from the pitch branch is concatenated as
   conditioning. The frame-level instrument head produces `(T, 17)` logits;
   max-pooling over time gives a `(17,)` clip-level prediction.

Augmentations include free pitch-shift in HCQT space, SpecAugment time/freq
masks, per-harmonic channel masking, gain jitter, and mixup between random
chunks. The instrument-frame loss uses per-class `pos_weight` derived from
training-set frequencies (capped at 50× to stabilize rare-class gradients).

## Limitations

- **Synthetic training data.** All training is on Slakh's rendered MIDI
  samples. Generalization to real recordings (MAPS, MAESTRO, MusicNet) is
  not yet evaluated.
- **No per-note instrument attribution.** The model predicts which pitches
  are sounding and which instruments are playing, but does not link
  individual notes to specific instruments. The MIDI written by
  `transcribe.py` puts all notes on a single program.
- **Onset+offset F1 is weak (0.20).** The model includes a dedicated
  offset head, but at decode time we use a frame-prob falloff strategy —
  the offset head's broader, lower-confidence predictions did not improve
  note-event F1 over the frame-falloff baseline (see `evaluate_mir_eval.py
  --decoder ...` for the ablation).
- **Three rare instrument classes** (Sound Effects, Ethnic, Percussive)
  remain low-F1 even after per-class weighting, because their support in
  Slakh is below 1%.

## License

Code: MIT.

## Citation

If you use this work, please cite:

```
@misc{pitnet-2026,
  title  = {PIT-Net: Lightweight Polyphonic Transcription with Multi-Instrument Identification},
  author = {Pandey, Avi},
  year   = {2026},
  url    = {https://github.com/avi0807/Polyphonic-Instrument-Transcription-Network},
}
```
