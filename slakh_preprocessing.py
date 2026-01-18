"""
Slakh2100 Preprocessing Pipeline for Multi-Instrument Music Transcription

This module preprocesses Slakh2100 dataset (audio + MIDI) into a format suitable
for training a multi-instrument automatic music transcription model.

Target Model Specifications:
- Input shape: (T, 264, 8) - time frames, mel bins, feature channels
- Note targets: (T, 264, 1) - binary multi-label (note activity)
- Onset targets: (T, 264, 1) - binary multi-label (note onsets)
- Instrument targets: (T, 264, 34) - binary multi-label (instrument classes)

Design Decisions:
1. Mel resolution fixed at 264 bins (fmin=30Hz, fmax=11000Hz)
2. 8 feature channels: log_mel, delta, delta2, pcen, centroid, flatness, rolloff, rms
3. Time alignment: MIDI times converted to frame indices using SR/HOP_LENGTH
4. Mel-bin mapping: MIDI pitch -> Hz -> nearest mel bin (argmin)
5. Instrument encoding: 34 classes (0-33), drums mapped to class 33
6. Multi-label binary encoding (not categorical softmax)
7. Deterministic preprocessing with fixed random seeds  
8. Disk-efficient storage using npz compression with float32
"""

import os
import numpy as np
import librosa
import pretty_midi
import warnings
import gc
import shutil
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, Optional

warnings.filterwarnings('ignore')

# ==========================================
# 1. CONFIGURATION
# ==========================================

# Source Data (Your extracted raw dataset)
INPUT_DIR = r"C:\Users\Avi Pandey\Documents\research\pitnet\datasets\slakh2100_flac_redux"

# Path to output directory
OUTPUT_DIR = r"D:\Slakh_Preprocessed"
# Fallback to local directory if D: drive is not available
if not os.path.exists(os.path.splitdrive(OUTPUT_DIR)[0]):
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "slakh_preprocessed_test")
    print(f"WARNING: D: drive not found. Using local test directory: {OUTPUT_DIR}")

# Temporary Workspace on C: Drive (Crucial for stability)
# Creating a temp buffer prevents "Invalid argument" errors on the pendrive
TEMP_WORK_DIR = r"C:\Users\Avi Pandey\Documents\research\pitnet\slakhbuffer"

CONFIG = {
    'SR': 22050,              # Sample rate (Hz) - matches Basic Pitch standard
    'N_FFT': 2048,            # FFT window size
    'HOP_LENGTH': 512,        # Hop length between frames (samples)
    'N_MELS': 264,            # Number of mel bins (FIXED - DO NOT CHANGE)
    'FMIN': 30,               # Minimum frequency (Hz) for mel scale
    'FMAX': 11000,            # Maximum frequency (Hz) for mel scale
    'N_INSTRUMENTS': 34,      # Number of instrument classes (0-33)
    'DRUM_CLASS_IDX': 33,     # Drum instruments mapped to class 33
    'N_JOBS': 1,              # Keep 1 for memory safety
    'OVERWRITE': False,       # Whether to overwrite existing preprocessed files
    'RANDOM_SEED': 42,        # Random seed for deterministic preprocessing
    'TEST_MODE': False,       # If True, process only first MAX_TRACKS tracks
    'MAX_TRACKS': 10,         # Maximum tracks to process in TEST_MODE
}

# Set random seeds for reproducibility
np.random.seed(CONFIG['RANDOM_SEED'])

# ==========================================
# 2. AUDIO FEATURE EXTRACTION
# ==========================================

def get_audio_features(audio_path: str, config: dict) -> Tuple[np.ndarray, int]:
    """
    Extract 8-channel audio features from audio file.
    
    Feature Channels (8 total):
    0. log_mel: Log-magnitude mel spectrogram (dB scale, normalized by max)
    1. delta: First-order temporal derivative of log_mel
    2. delta2: Second-order temporal derivative of log_mel
    3. pcen: Per-channel energy normalization (temporal smoothing)
    4. centroid: Spectral centroid (normalized, broadcasted to all mel bins)
    5. flatness: Spectral flatness (broadcasted to all mel bins)
    6. rolloff: Spectral rolloff (normalized, broadcasted to all mel bins)
    7. rms: Root mean square energy (normalized, broadcasted to all mel bins)
    
    Args:
        audio_path: Path to audio file (.wav or .flac)
        config: Configuration dictionary
        
    Returns:
        features: (T, 264, 8) float32 array
        n_frames: Number of time frames T
        
    Raises:
        RuntimeError: If audio loading fails
        AssertionError: If feature shape is incorrect
    """
    # Load audio
    try:
        y, sr = librosa.load(audio_path, sr=config['SR'], mono=True)
    except Exception as e:
        raise RuntimeError(f"Audio Load Error: {e}")
    
    # Verify sample rate
    assert sr == config['SR'], f"Sample rate mismatch: expected {config['SR']}, got {sr}"
    
    # ===== Channel 0: Log Mel Spectrogram =====
    # Base representation: power spectrogram converted to dB scale
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=config['N_FFT'],
        hop_length=config['HOP_LENGTH'],
        n_mels=config['N_MELS'],
        fmin=config['FMIN'],
        fmax=config['FMAX'],
        power=2.0  # Power spectrogram
    )
    # Convert to dB scale, normalized by maximum value
    # This ensures values are in a reasonable range for neural networks
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    
    # ===== Channel 1: Delta (First-order derivative) =====
    # Captures temporal dynamics (velocity of spectral change)
    delta = librosa.feature.delta(log_mel, width=9)
    
    # ===== Channel 2: Delta-Delta (Second-order derivative) =====
    # Captures acceleration of spectral change
    delta2 = librosa.feature.delta(log_mel, order=2, width=9)
    
    # ===== Channel 3: PCEN (Per-Channel Energy Normalization) =====
    # Temporal smoothing that adapts to local energy levels
    # Scaling by 2^31 is a librosa convention to work with integer-like values
    # PCEN handles the scaling internally, so this is safe
    pcen = librosa.pcen(mel_spec * (2**31), gain=0.6, bias=10, power=0.5, time_constant=0.4)
    
    # ===== Channels 4-7: Spectral Features (Broadcasted) =====
    # These are 1D features (T,) that we broadcast to (264, T) to match mel bins
    # This allows the model to use global spectral properties at each frequency
    
    # Channel 4: Spectral Centroid (brightness indicator)
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=config['N_FFT'], hop_length=config['HOP_LENGTH']
    )[0]  # Remove singleton dimension
    # Normalize to [0, 1] range for stability
    centroid_min, centroid_max = np.min(centroid), np.max(centroid)
    centroid_norm = (centroid - centroid_min) / (centroid_max - centroid_min + 1e-6)
    centroid_tile = np.tile(centroid_norm, (config['N_MELS'], 1))
    del centroid, centroid_norm
    
    # Channel 5: Spectral Flatness (noise vs. tone indicator)
    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=config['N_FFT'], hop_length=config['HOP_LENGTH']
    )[0]
    # Flatness is already in [0, 1] range, no normalization needed
    flatness_tile = np.tile(flatness, (config['N_MELS'], 1))
    del flatness
    
    # Channel 6: Spectral Rolloff (frequency below which 85% of energy is contained)
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=config['N_FFT'], hop_length=config['HOP_LENGTH']
    )[0]
    # Normalize to [0, 1] range
    rolloff_min, rolloff_max = np.min(rolloff), np.max(rolloff)
    rolloff_norm = (rolloff - rolloff_min) / (rolloff_max - rolloff_min + 1e-6)
    rolloff_tile = np.tile(rolloff_norm, (config['N_MELS'], 1))
    del rolloff, rolloff_norm
    
    # Channel 7: RMS Energy (overall loudness)
    rms = librosa.feature.rms(
        y=y, frame_length=config['N_FFT'], hop_length=config['HOP_LENGTH']
    )[0]
    # Normalize to [0, 1] range
    rms_min, rms_max = np.min(rms), np.max(rms)
    rms_norm = (rms - rms_min) / (rms_max - rms_min + 1e-6)
    rms_tile = np.tile(rms_norm, (config['N_MELS'], 1))
    del rms, rms_norm
    
    # Clean up raw audio to save memory
    del y
    gc.collect()
    
    # Stack features: shape (8, 264, T)
    features = np.stack([
        log_mel,      # Channel 0
        delta,        # Channel 1
        delta2,       # Channel 2
        pcen,         # Channel 3
        centroid_tile,  # Channel 4
        flatness_tile,  # Channel 5
        rolloff_tile,   # Channel 6
        rms_tile        # Channel 7
    ], axis=0)
    
    # Transpose to (T, 264, 8) - time, frequency, channels
    features = np.transpose(features, (2, 1, 0)).astype(np.float32)
    n_frames = features.shape[0]
    
    # Explicit shape assertion
    assert features.shape == (n_frames, config['N_MELS'], 8), \
        f"Feature shape mismatch: expected (T, 264, 8), got {features.shape}"
    
    return features, n_frames


# ==========================================
# 3. MIDI TO TARGET CONVERSION
# ==========================================

def midi_note_to_mel_bin(midi_note: int, mel_freqs: np.ndarray) -> int:
    """
    Map MIDI note number to mel bin index.
    
    Algorithm:
    1. Convert MIDI note to Hz using standard formula: f = 440 * 2^((note-69)/12)
    2. Find nearest mel bin using argmin of absolute difference
    
    Args:
        midi_note: MIDI note number (0-127)
        mel_freqs: Array of mel bin center frequencies (Hz)
        
    Returns:
        bin_idx: Mel bin index (0 to N_MELS-1)
    """
    hz = librosa.midi_to_hz(midi_note)
    bin_idx = np.abs(mel_freqs - hz).argmin()
    return bin_idx


def get_targets(midi_path: str, n_frames: int, config: dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Convert MIDI file to target arrays for note, onset, and instrument prediction.
    
    Target Shapes:
    - note_targets: (T, 264, 1) - binary, 1.0 if note is active at (t, f)
    - onset_targets: (T, 264, 1) - binary, 1.0 if note onset occurs at (t, f)
    - instrument_targets: (T, 264, 34) - binary, 1.0 if instrument class is active at (t, f)
    
    Time Alignment:
    - MIDI time (seconds) -> frame index: frame = int(time * SR / HOP_LENGTH)
    - Uses truncation (int) to ensure consistent alignment with audio features
    
    Instrument Mapping:
    - Non-drum instruments: class_idx = program % 34 (0-32)
    - Drum instruments: class_idx = 33
    - Total: 34 classes (0-33)
    
    Multi-label Encoding:
    - Multiple instruments can be active at the same (t, f) location
    - Each instrument class is independent (binary classification per class)
    
    Args:
        midi_path: Path to MIDI file
        n_frames: Number of time frames (must match audio features)
        config: Configuration dictionary
        
    Returns:
        note_targets: (T, 264, 1) float32 array, or None if MIDI parsing fails
        onset_targets: (T, 264, 1) float32 array, or None if MIDI parsing fails
        instrument_targets: (T, 264, 34) float32 array, or None if MIDI parsing fails
    """
    # Initialize target arrays
    note_targets = np.zeros((n_frames, config['N_MELS'], 1), dtype=np.float32)
    onset_targets = np.zeros((n_frames, config['N_MELS'], 1), dtype=np.float32)
    instrument_targets = np.zeros((n_frames, config['N_MELS'], config['N_INSTRUMENTS']), dtype=np.float32)
    
    # Load MIDI file
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception as e:
        return None, None, None
    
    # Compute mel bin center frequencies (Hz)
    # These are used to map MIDI pitches to mel bins
    mel_freqs = librosa.mel_frequencies(
        n_mels=config['N_MELS'],
        fmin=config['FMIN'],
        fmax=config['FMAX']
    )
    
    # Process each instrument track
    for inst in pm.instruments:
        # Determine instrument class index
        if inst.is_drum:
            # All drum instruments mapped to class 33
            class_idx = config['DRUM_CLASS_IDX']
        else:
            # Non-drum instruments: use program number modulo 34
            # This maps 128 MIDI programs to 33 classes (0-32)
            class_idx = inst.program % (config['N_INSTRUMENTS'] - 1)
        
        # Process each note in this instrument
        for note in inst.notes:
            # Convert MIDI time (seconds) to frame indices
            # Using int() truncation ensures consistent alignment with librosa features
            start_frame = int(note.start * config['SR'] / config['HOP_LENGTH'])
            end_frame = int(note.end * config['SR'] / config['HOP_LENGTH'])
            
            # Clamp to valid range
            start_frame = max(0, start_frame)
            end_frame = min(n_frames, end_frame)
            
            # Skip if note is outside time range
            if start_frame >= n_frames or start_frame >= end_frame:
                continue
            
            # Map MIDI pitch to mel bin
            bin_idx = midi_note_to_mel_bin(note.pitch, mel_freqs)
            
            # Verify bin index is valid
            if not (0 <= bin_idx < config['N_MELS']):
                continue
            
            # Set note activity (entire note duration)
            note_targets[start_frame:end_frame, bin_idx, 0] = 1.0
            
            # Set onset (only at note start)
            onset_targets[start_frame, bin_idx, 0] = 1.0
            
            # Set instrument class (entire note duration)
            instrument_targets[start_frame:end_frame, bin_idx, class_idx] = 1.0
    
    # Explicit shape assertions
    assert note_targets.shape == (n_frames, config['N_MELS'], 1), \
        f"Note target shape mismatch: expected (T, 264, 1), got {note_targets.shape}"
    assert onset_targets.shape == (n_frames, config['N_MELS'], 1), \
        f"Onset target shape mismatch: expected (T, 264, 1), got {onset_targets.shape}"
    assert instrument_targets.shape == (n_frames, config['N_MELS'], config['N_INSTRUMENTS']), \
        f"Instrument target shape mismatch: expected (T, 264, 34), got {instrument_targets.shape}"
    
    return note_targets, onset_targets, instrument_targets


# ==========================================
# 4. TRACK PROCESSING
# ==========================================

def process_track(track_path: str, save_dir: str, config: dict) -> str:
    """
    Process a single track: extract features and targets, save to .npz file.
    
    Args:
        track_path: Path to track directory (contains mix.wav/flac and all_src.mid)
        save_dir: Directory to save preprocessed .npz file
        config: Configuration dictionary
        
    Returns:
        status: Status message string
    """
    track_id = os.path.basename(track_path)
    
    # Output paths
    final_path = os.path.join(save_dir, f"{track_id}.npz")
    temp_path = os.path.join(TEMP_WORK_DIR, f"{track_id}.npz")
    
    # Skip if already processed
    if not config['OVERWRITE'] and os.path.exists(final_path):
        return f"Skipped: {track_id}"
    
    # Find audio file (Slakh Redux uses .flac, but check .wav first)
    audio_path = os.path.join(track_path, 'mix.wav')
    if not os.path.exists(audio_path):
        audio_path = os.path.join(track_path, 'mix.flac')
    
    # Find MIDI file
    midi_path = os.path.join(track_path, 'all_src.mid')
    
    # Verify files exist
    if not os.path.exists(audio_path):
        return f"Missing Audio: {track_id}"
    if not os.path.exists(midi_path):
        return f"Missing MIDI: {track_id}"
    
    try:
        # Extract audio features
        features, n_frames = get_audio_features(audio_path, config)
        
        # Extract targets from MIDI
        note_t, onset_t, inst_t = get_targets(midi_path, n_frames, config)
        
        # Verify MIDI parsing succeeded
        if note_t is None:
            return f"Bad MIDI: {track_id}"
        
        # Verify time alignment: features and targets must have same T dimension
        assert features.shape[0] == n_frames == note_t.shape[0] == onset_t.shape[0] == inst_t.shape[0], \
            f"Time dimension mismatch: features={features.shape[0]}, targets={note_t.shape[0]}"
        
        # Verify feature shape
        assert features.shape == (n_frames, config['N_MELS'], 8), \
            f"Feature shape error: expected (T, 264, 8), got {features.shape}"
        
        # Verify target shapes
        assert note_t.shape == (n_frames, config['N_MELS'], 1), \
            f"Note target shape error: expected (T, 264, 1), got {note_t.shape}"
        assert onset_t.shape == (n_frames, config['N_MELS'], 1), \
            f"Onset target shape error: expected (T, 264, 1), got {onset_t.shape}"
        assert inst_t.shape == (n_frames, config['N_MELS'], config['N_INSTRUMENTS']), \
            f"Instrument target shape error: expected (T, 264, 34), got {inst_t.shape}"
        
        # Save to temporary location (fast local disk)
        np.savez_compressed(
            temp_path,
            audio_features=features,
            note_targets=note_t,
            onset_targets=onset_t,
            instrument_targets=inst_t
        )
        
        # Move to final location (atomic operation)
        shutil.move(temp_path, final_path)
        
        # Cleanup memory
        del features, note_t, onset_t, inst_t
        gc.collect()
        
        return f"Success: {track_id}"
        
    except AssertionError as e:
        # Shape assertion failed
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        return f"Shape Error {track_id}: {str(e)}"
    except Exception as e:
        # Other errors
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        return f"Error {track_id}: {str(e)}"


# ==========================================
# 5. SANITY CHECK UTILITIES
# ==========================================

def inspect_sample(npz_path: str, config: dict = None) -> dict:
    """
    Inspect a preprocessed sample file to verify correctness.
    
    Args:
        npz_path: Path to .npz file
        config: Configuration dictionary (optional)
        
    Returns:
        info: Dictionary with inspection results
    """
    if config is None:
        config = CONFIG
    
    data = np.load(npz_path)
    
    features = data['audio_features']
    note_t = data['note_targets']
    onset_t = data['onset_targets']
    inst_t = data['instrument_targets']
    
    info = {
        'file': npz_path,
        'shapes': {
            'audio_features': features.shape,
            'note_targets': note_t.shape,
            'onset_targets': onset_t.shape,
            'instrument_targets': inst_t.shape,
        },
        'dtypes': {
            'audio_features': str(features.dtype),
            'note_targets': str(note_t.dtype),
            'onset_targets': str(onset_t.dtype),
            'instrument_targets': str(inst_t.dtype),
        },
        'ranges': {
            'audio_features': (float(np.min(features)), float(np.max(features))),
            'note_targets': (float(np.min(note_t)), float(np.max(note_t))),
            'onset_targets': (float(np.min(onset_t)), float(np.max(onset_t))),
            'instrument_targets': (float(np.min(inst_t)), float(np.max(inst_t))),
        },
        'statistics': {
            'note_activity_rate': float(np.mean(note_t)),
            'onset_rate': float(np.mean(onset_t)),
            'instrument_activity_rate': float(np.mean(inst_t)),
            'unique_instruments': int(np.sum(np.any(inst_t > 0, axis=(0, 1)))),
        },
        'validation': {
            'time_alignment': features.shape[0] == note_t.shape[0] == onset_t.shape[0] == inst_t.shape[0],
            'feature_shape_correct': features.shape[1:] == (config['N_MELS'], 8),
            'note_shape_correct': note_t.shape[1:] == (config['N_MELS'], 1),
            'onset_shape_correct': onset_t.shape[1:] == (config['N_MELS'], 1),
            'instrument_shape_correct': inst_t.shape[1:] == (config['N_MELS'], config['N_INSTRUMENTS']),
            'binary_targets': (np.all(np.isin(note_t, [0.0, 1.0])) and
                              np.all(np.isin(onset_t, [0.0, 1.0])) and
                              np.all(np.isin(inst_t, [0.0, 1.0]))),
        }
    }
    
    return info


def print_inspection(info: dict):
    """Print inspection results in a readable format."""
    print(f"\n=== Inspection: {os.path.basename(info['file'])} ===")
    print("\nShapes:")
    for key, shape in info['shapes'].items():
        print(f"  {key}: {shape}")
    print("\nData Types:")
    for key, dtype in info['dtypes'].items():
        print(f"  {key}: {dtype}")
    print("\nValue Ranges:")
    for key, (min_val, max_val) in info['ranges'].items():
        print(f"  {key}: [{min_val:.4f}, {max_val:.4f}]")
    print("\nStatistics:")
    for key, val in info['statistics'].items():
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        else:
            print(f"  {key}: {val}")
    print("\nValidation:")
    for key, val in info['validation'].items():
        status = "PASS" if val else "FAIL"
        print(f"  {status} {key}: {val}")


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # Create output directories
    try:
        Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    except (OSError, PermissionError) as e:
        print(f"ERROR: Cannot create output directory {OUTPUT_DIR}")
        print(f"Error: {e}")
        print("Please check the path and permissions.")
        exit(1)
    
    try:
        Path(TEMP_WORK_DIR).mkdir(parents=True, exist_ok=True)
    except (OSError, PermissionError) as e:
        print(f"ERROR: Cannot create temp directory {TEMP_WORK_DIR}")
        print(f"Error: {e}")
        print("Please check the path and permissions.")
        exit(1)
    
    # Create split directories
    for split in ['train', 'validation', 'test']:
        Path(os.path.join(OUTPUT_DIR, split)).mkdir(exist_ok=True)
    
    # Scan for track directories
    print(f"Scanning tracks in {INPUT_DIR}...")
    all_track_dirs = []
    for root, dirs, files in os.walk(INPUT_DIR):
        if 'mix.wav' in files or 'mix.flac' in files:
            all_track_dirs.append(root)
    
    print(f"Found {len(all_track_dirs)} tracks.")
    
    # TEST MODE: Limit tracks for testing (if enabled)
    if CONFIG['TEST_MODE'] and len(all_track_dirs) > CONFIG['MAX_TRACKS']:
        print(f"\nTEST MODE: Processing only first {CONFIG['MAX_TRACKS']} tracks")
        all_track_dirs = all_track_dirs[:CONFIG['MAX_TRACKS']]
    
    print(f"Configuration:")
    print(f"  Sample Rate: {CONFIG['SR']} Hz")
    print(f"  Hop Length: {CONFIG['HOP_LENGTH']} samples")
    print(f"  Mel Bins: {CONFIG['N_MELS']}")
    print(f"  Frequency Range: {CONFIG['FMIN']}-{CONFIG['FMAX']} Hz")
    print(f"  Instrument Classes: {CONFIG['N_INSTRUMENTS']}")
    print(f"  Random Seed: {CONFIG['RANDOM_SEED']}")
    print(f"\nProcessing buffer: {TEMP_WORK_DIR} -> {OUTPUT_DIR}")
    print("Starting SEQUENTIAL processing...\n")
    
    failure_count = 0
    success_count = 0
    skipped_count = 0
    
    # Process each track
    for track_path in tqdm(all_track_dirs, unit="track"):
        # Determine split from path
        if 'validation' in track_path or 'valid' in track_path:
            split = 'validation'
        elif 'test' in track_path:
            split = 'test'
        else:
            split = 'train'
        
        save_dir = os.path.join(OUTPUT_DIR, split)
        
        # Process track
        result = process_track(track_path, save_dir, CONFIG)
        
        # Track statistics
        if "Success" in result:
            success_count += 1
        elif "Skipped" in result:
            skipped_count += 1
        else:
            failure_count += 1
            if failure_count <= 5:  # Show first 5 failures
                tqdm.write(f"FAILURE: {result}")
            elif failure_count == 6:
                tqdm.write("... (Suppressing further error logs) ...")
        
        # Periodic garbage collection
        if success_count % 10 == 0:
            gc.collect()
    
    # Clean up temporary directory
    try:
        shutil.rmtree(TEMP_WORK_DIR)
    except:
        pass
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Processing Summary:")
    print(f"  Total tracks: {len(all_track_dirs)}")
    print(f"  Successful: {success_count}")
    print(f"  Skipped: {skipped_count}")
    print(f"  Failed: {failure_count}")
    print(f"{'='*60}")
    
    # Optional: Run sanity check on first successful file
    if success_count > 0:
        print("\nRunning sanity check on first processed file...")
        for split in ['train', 'validation', 'test']:
            split_dir = os.path.join(OUTPUT_DIR, split)
            if os.path.exists(split_dir):
                npz_files = list(Path(split_dir).glob("*.npz"))
                if npz_files:
                    sample_path = str(npz_files[0])
                    info = inspect_sample(sample_path)
                    print_inspection(info)
                    break
