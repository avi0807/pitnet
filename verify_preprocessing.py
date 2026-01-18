"""Quick verification script for preprocessed files"""
import numpy as np
from pathlib import Path
from slakh_preprocessing import inspect_sample, print_inspection, CONFIG

# Find all processed files
output_dir = Path("slakh_preprocessed_test")
all_files = []
for split in ['train', 'validation', 'test']:
    split_dir = output_dir / split
    if split_dir.exists():
        all_files.extend(list(split_dir.glob("*.npz")))

print(f"Found {len(all_files)} preprocessed files\n")

# Verify first few files
errors = []
for i, npz_file in enumerate(all_files[:5]):
    print(f"\n{'='*60}")
    print(f"Verifying file {i+1}/{min(5, len(all_files))}: {npz_file.name}")
    print(f"{'='*60}")
    
    try:
        data = np.load(str(npz_file))
        features = data['audio_features']
        note_t = data['note_targets']
        onset_t = data['onset_targets']
        inst_t = data['instrument_targets']
        
        # Check shapes
        T, F, C = features.shape
        assert features.shape == (T, CONFIG['N_MELS'], 8), f"Wrong feature shape: {features.shape}"
        assert note_t.shape == (T, CONFIG['N_MELS'], 1), f"Wrong note shape: {note_t.shape}"
        assert onset_t.shape == (T, CONFIG['N_MELS'], 1), f"Wrong onset shape: {onset_t.shape}"
        assert inst_t.shape == (T, CONFIG['N_MELS'], CONFIG['N_INSTRUMENTS']), f"Wrong instrument shape: {inst_t.shape}"
        
        # Check time alignment
        assert features.shape[0] == note_t.shape[0] == onset_t.shape[0] == inst_t.shape[0], "Time dimension mismatch"
        
        # Check binary targets
        assert np.all(np.isin(note_t, [0.0, 1.0])), "Note targets not binary"
        assert np.all(np.isin(onset_t, [0.0, 1.0])), "Onset targets not binary"
        assert np.all(np.isin(inst_t, [0.0, 1.0])), "Instrument targets not binary"
        
        # Check dtypes
        assert features.dtype == np.float32, f"Wrong dtype: {features.dtype}"
        assert note_t.dtype == np.float32, f"Wrong dtype: {note_t.dtype}"
        assert onset_t.dtype == np.float32, f"Wrong dtype: {onset_t.dtype}"
        assert inst_t.dtype == np.float32, f"Wrong dtype: {inst_t.dtype}"
        
        print("PASS: All checks passed!")
        print(f"  Time frames: {T}")
        print(f"  Note activity: {np.mean(note_t):.4f}")
        print(f"  Onset rate: {np.mean(onset_t):.4f}")
        print(f"  Unique instruments: {np.sum(np.any(inst_t > 0, axis=(0, 1)))}")
        
    except Exception as e:
        errors.append((npz_file.name, str(e)))
        print(f"FAIL: ERROR: {e}")

print(f"\n{'='*60}")
if errors:
    print(f"Found {len(errors)} errors:")
    for filename, error in errors:
        print(f"  {filename}: {error}")
else:
    print("All files verified successfully!")
print(f"{'='*60}")

