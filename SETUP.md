# Environment setup (WSL / Linux)

This project targets Python 3.11 and PyTorch 2.3+. Tested on Ubuntu 22.04 under WSL2.

## 1. System packages (one time)

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev build-essential ffmpeg libsndfile1
```

`ffmpeg` and `libsndfile1` are needed by `librosa` / `soundfile` for FLAC and other formats.

## 2. Create the virtual environment

From the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

## 3. Install PyTorch (pick one)

CUDA 12.1 (recommended if you have an NVIDIA GPU):

```bash
pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```

CPU only:

```bash
pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
```

## 4. Install the rest

```bash
pip install -r requirements.txt
```

For development tools (pytest, ruff, jupyter):

```bash
pip install -r requirements-dev.txt
```

## 5. Verify

```bash
python -c "import torch, torchaudio, librosa, pretty_midi, lightning; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

Expected output (GPU machine):
```
torch 2.3.1+cu121 cuda True
```

## 6. Inspect a preprocessed .npz file

After downloading one file from Drive into the project root:

```bash
python inspect_npz.py train_Track01496.npz
```

## Notes

- Keep the project on the WSL filesystem (e.g. `~/projects/pit-net`) for fast I/O.
  Working directly out of `/mnt/c/...` is significantly slower for training.
- If you also need the legacy TensorFlow code path to run, install
  `tensorflow==2.15` in a separate venv to avoid CUDA conflicts with PyTorch.
