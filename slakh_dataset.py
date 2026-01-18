# """
# slakh_dataset.py - Data Pipeline for Mobile-Pitch AMT System

# Implements Harmonic CQT feature extraction and cross-stem mixing 
# augmentation for the Slakh2100 dataset.
# """

# import os
# import glob
# import numpy as np
# import librosa
# import tensorflow as tf
# from pathlib import Path
# from typing import Dict, Tuple, List
# import soundfile as sf


# class HarmonicCQT:
#     """
#     Harmonic Constant-Q Transform with multi-harmonic stacking.
    
#     Extracts CQT features at multiple harmonic frequencies to capture
#     overtone structure important for pitch and timbre analysis.
#     """
    
#     def __init__(
#         self,
#         sr: int = 22050,
#         hop_length: int = 256,
#         n_bins: int = 264,  # 88 notes * 3 bins per semitone
#         bins_per_semitone: int = 3,
#         harmonics: List[float] = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
#     ):
#         self.sr = sr
#         self.hop_length = hop_length
#         self.n_bins = n_bins
#         self.bins_per_semitone = bins_per_semitone
#         self.harmonics = harmonics
#         self.n_harmonics = len(harmonics)
        
#         # Calculate fmin (MIDI note 21 = A0 = 27.5 Hz)
#         self.fmin = librosa.midi_to_hz(21)
    
#     def __call__(self, audio: np.ndarray) -> np.ndarray:
#         """
#         Extract harmonic CQT features from audio.
        
#         Args:
#             audio: Audio signal (1D numpy array)
            
#         Returns:
#             Harmonic CQT: Shape (Time, Freq, n_harmonics)
#         """
#         # Ensure audio is mono
#         if len(audio.shape) > 1:
#             audio = librosa.to_mono(audio.T)
        
#         harmonic_cqts = []
        
#         for harmonic in self.harmonics:
#             # Adjust fmin for each harmonic
#             fmin_harmonic = self.fmin * harmonic
            
#             # Compute CQT for this harmonic
#             cqt = np.abs(librosa.cqt(
#                 audio,
#                 sr=self.sr,
#                 hop_length=self.hop_length,
#                 n_bins=self.n_bins,
#                 bins_per_octave=12 * self.bins_per_semitone,
#                 fmin=fmin_harmonic
#             ))
            
#             # Convert to log scale for better dynamic range
#             cqt = librosa.amplitude_to_db(cqt, ref=np.max)
            
#             # Normalize to [0, 1]
#             cqt = (cqt - cqt.min()) / (cqt.max() - cqt.min() + 1e-8)
            
#             harmonic_cqts.append(cqt)
        
#         # Stack along channel dimension: (Freq, Time) -> (Time, Freq, Channels)
#         harmonic_stack = np.stack(harmonic_cqts, axis=-1)
#         harmonic_stack = np.transpose(harmonic_stack, (1, 0, 2))
        
#         return harmonic_stack.astype(np.float32)


# class SlakhDataset:
#     """
#     Slakh2100 dataset loader with cross-stem mixing augmentation.
    
#     Slakh instrument mapping (34 classes):
#     0-8: Piano, Chromatic Percussion, Organ, Guitar, Bass, Strings, Ensemble, Brass, Reed
#     9-16: Pipe, Synth Lead, Synth Pad, Synth Effects, Ethnic, Percussive, Sound Effects, Drums
#     Plus additional granular categories up to 34.
#     """
    
#     # Simplified Slakh instrument programs to class mapping
#     INSTRUMENT_CLASSES = 34  # Total number of instrument classes in Slakh
    
#     def __init__(
#         self,
#         slakh_root: str,
#         split: str = 'train',
#         sr: int = 22050,
#         duration: float = 5.0,  # 5 second chunks
#         hop_length: int = 256,
#         n_bins: int = 264,
#         bins_per_semitone: int = 3,
#         mix_stems: int = 4  # Number of random stems to mix
#     ):
#         """
#         Args:
#             slakh_root: Root directory of Slakh2100 dataset
#             split: 'train', 'validation', or 'test'
#             sr: Sample rate
#             duration: Duration of audio chunks in seconds
#             hop_length: Hop length for CQT
#             n_bins: Number of frequency bins
#             bins_per_semitone: Bins per semitone
#             mix_stems: Number of stems to randomly mix
#         """
#         self.slakh_root = Path(slakh_root)
#         self.split = split
#         self.sr = sr
#         self.duration = duration
#         self.hop_length = hop_length
#         self.n_bins = n_bins
#         self.mix_stems = mix_stems
        
#         # Initialize HarmonicCQT
#         self.cqt_extractor = HarmonicCQT(
#             sr=sr,
#             hop_length=hop_length,
#             n_bins=n_bins,
#             bins_per_semitone=bins_per_semitone
#         )
        
#         # Get track directories
#         self.track_dirs = self._get_track_dirs()
        
#         # Calculate number of frames
#         self.n_samples = int(duration * sr)
#         self.n_frames = self.n_samples // hop_length
        
#     def _get_track_dirs(self) -> List[Path]:
#         """Get list of track directories for the split."""
#         split_dir = self.slakh_root / self.split
#         track_dirs = sorted(list(split_dir.glob('Track*')))
#         return track_dirs
    
#     def _load_stem(self, stem_path: Path) -> Tuple[np.ndarray, int]:
#         """Load an audio stem."""
#         audio, sr = sf.read(str(stem_path))
#         if sr != self.sr:
#             audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)
        
#         # Convert to mono if stereo
#         if len(audio.shape) > 1:
#             audio = librosa.to_mono(audio.T)
            
#         return audio, self.sr
    
#     def _get_instrument_class(self, stem_name: str) -> int:
#         """
#         Map stem filename to instrument class.
#         This is a simplified mapping. In production, parse metadata.yaml
#         """
#         # Extract instrument program from stem name
#         # Format typically: "S01_bass.wav"
#         # For this example, use simple hashing to distribute across 34 classes
#         stem_id = stem_name.split('_')[0] if '_' in stem_name else stem_name
#         instrument_class = hash(stem_id) % self.INSTRUMENT_CLASSES
#         return instrument_class
    
#     def _create_targets(
#         self,
#         audio: np.ndarray,
#         instrument_classes: List[int]
#     ) -> Dict[str, np.ndarray]:
#         """
#         Create note, onset, and instrument targets.
        
#         For this implementation, we use a simplified approach.
#         In production, parse MIDI files from Slakh metadata.
#         """
#         # Number of time frames
#         n_frames = len(audio) // self.hop_length
        
#         # Initialize targets
#         note_target = np.zeros((n_frames, self.n_bins, 1), dtype=np.float32)
#         onset_target = np.zeros((n_frames, self.n_bins, 1), dtype=np.float32)
#         instrument_target = np.zeros((n_frames, self.n_bins, self.INSTRUMENT_CLASSES), dtype=np.float32)
        
#         # Simple onset detection for demonstration
#         # In production, use MIDI annotations
#         onset_env = librosa.onset.onset_strength(
#             y=audio,
#             sr=self.sr,
#             hop_length=self.hop_length
#         )
        
#         # Threshold for onset detection
#         onset_frames = librosa.onset.onset_detect(
#             onset_envelope=onset_env,
#             sr=self.sr,
#             hop_length=self.hop_length
#         )
        
#         # Mark onsets (broadcast across frequency bins)
#         for onset_frame in onset_frames:
#             if onset_frame < n_frames:
#                 onset_target[onset_frame, :, 0] = 1.0
        
#         # Simple energy-based note activity
#         # In production, use precise MIDI note annotations
#         spec = np.abs(librosa.stft(audio, hop_length=self.hop_length))
#         note_activity = spec > (spec.mean() + spec.std())
        
#         # Resize to match n_bins
#         if note_activity.shape[0] < self.n_bins:
#             pad = self.n_bins - note_activity.shape[0]
#             note_activity = np.pad(note_activity, ((0, pad), (0, 0)), mode='constant')
#         else:
#             note_activity = note_activity[:self.n_bins, :]
        
#         # Trim or pad to n_frames
#         if note_activity.shape[1] > n_frames:
#             note_activity = note_activity[:, :n_frames]
#         elif note_activity.shape[1] < n_frames:
#             pad = n_frames - note_activity.shape[1]
#             note_activity = np.pad(note_activity, ((0, 0), (0, pad)), mode='constant')
        
#         note_target[:, :, 0] = note_activity.T.astype(np.float32)
        
#         # Instrument classes (one-hot encoding across active frequencies)
#         for inst_class in instrument_classes:
#             instrument_target[:, :, inst_class] = note_target[:, :, 0]
        
#         return {
#             'note': note_target,
#             'onset': onset_target,
#             'instrument': instrument_target
#         }
    
#     def generator(self):
#         """
#         Python generator for creating mixed audio samples.
#         Yields (features, targets) tuples.
#         """
#         while True:
#             # Randomly select tracks to mix
#             selected_tracks = np.random.choice(
#                 len(self.track_dirs),
#                 size=min(self.mix_stems, len(self.track_dirs)),
#                 replace=False
#             )
            
#             mixed_audio = None
#             instrument_classes = []
            
#             for track_idx in selected_tracks:
#                 track_dir = self.track_dirs[track_idx]
                
#                 # Get all stems in track
#                 stem_files = list((track_dir / 'stems').glob('*.wav'))
#                 if not stem_files:
#                     continue
                
#                 # Randomly select one stem from this track
#                 stem_file = np.random.choice(stem_files)
                
#                 # Load stem
#                 audio, _ = self._load_stem(stem_file)
                
#                 # Random crop to duration
#                 if len(audio) > self.n_samples:
#                     start = np.random.randint(0, len(audio) - self.n_samples)
#                     audio = audio[start:start + self.n_samples]
#                 else:
#                     # Pad if too short
#                     audio = np.pad(audio, (0, self.n_samples - len(audio)), mode='constant')
                
#                 # Mix stems
#                 if mixed_audio is None:
#                     mixed_audio = audio
#                 else:
#                     mixed_audio += audio
                
#                 # Track instrument class
#                 instrument_class = self._get_instrument_class(stem_file.stem)
#                 instrument_classes.append(instrument_class)
            
#             if mixed_audio is None:
#                 continue
            
#             # Normalize mixed audio
#             mixed_audio = mixed_audio / (np.abs(mixed_audio).max() + 1e-8)
            
#             # Extract features
#             features = self.cqt_extractor(mixed_audio)
            
#             # Create targets
#             targets = self._create_targets(mixed_audio, instrument_classes)
            
#             # Ensure all targets have same time dimension
#             min_frames = min(features.shape[0], targets['note'].shape[0])
#             features = features[:min_frames]
#             targets = {k: v[:min_frames] for k, v in targets.items()}
            
#             yield features, targets
    
#     def create_tf_dataset(self, batch_size: int = 4) -> tf.data.Dataset:
#         """
#         Create TensorFlow dataset from generator.
        
#         Args:
#             batch_size: Batch size
            
#         Returns:
#             tf.data.Dataset
#         """
#         output_signature = (
#             tf.TensorSpec(shape=(None, self.n_bins, 8), dtype=tf.float32),
#             {
#                 'note': tf.TensorSpec(shape=(None, self.n_bins, 1), dtype=tf.float32),
#                 'onset': tf.TensorSpec(shape=(None, self.n_bins, 1), dtype=tf.float32),
#                 'instrument': tf.TensorSpec(shape=(None, self.n_bins, self.INSTRUMENT_CLASSES), dtype=tf.float32)
#             }
#         )
        
#         dataset = tf.data.Dataset.from_generator(
#             self.generator,
#             output_signature=output_signature
#         )
        
#         # Batch and prefetch
#         dataset = dataset.batch(batch_size)
#         dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
#         return dataset


# def test_dataset():
#     """Test the dataset pipeline."""
#     print("Testing dataset pipeline...")
    
#     # Create dummy dataset (replace with actual path)
#     dataset = SlakhDataset(
#         slakh_root='/path/to/slakh2100',
#         split='train',
#         duration=2.0,  # Shorter for testing
#         mix_stems=2
#     )
    
#     # Create TF dataset
#     tf_dataset = dataset.create_tf_dataset(batch_size=2)
    
#     # Get one batch
#     for features, targets in tf_dataset.take(1):
#         print(f"Features shape: {features.shape}")
#         print(f"Note target shape: {targets['note'].shape}")
#         print(f"Onset target shape: {targets['onset'].shape}")
#         print(f"Instrument target shape: {targets['instrument'].shape}")
#         break
    
#     print("Dataset test completed successfully!")


# if __name__ == '__main__':
#     test_dataset()