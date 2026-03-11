# Project PIT-Net: Research & Development Log

This document chronicles the development of PIT-Net, a multi-task neural network for simultaneous music transcription and instrument identification. The project began by attempting to modify Spotify's open-source `basic-pitch` model and culminated in the creation of a new, custom "two-stream" architecture to overcome the challenges encountered.

## Phase 1: Initial Setup & Baseline (Sept 17, 2025)

Our first step was to establish a working baseline and prepare the environment for new feature development.

* **Environment Setup:** Cloned the original `spotify/basic-pitch` repository and created a Python virtual environment (`venv`).
* **Dataset Acquisition:** Identified the need for a multi-instrument dataset. Downloaded the test set of **Slakh2100** and organized it into a `datasets/` directory.
* **Data Loader v1:** Created the first version of `slakh_dataset.py`. This initial script was a proof-of-concept to load the `.yaml` metadata and `.flac` audio files.
* **Troubleshooting & Key Fixes:**
    * **Issue:** `UnicodeError` when handling file paths on Windows.
    * **Fix:** Adopted the best practice of using forward slashes (`/`) in all path strings.
    * **Issue:** `ModuleNotFoundError: No module named 'yaml'`.
    * **Fix:** Identified and installed the missing dependency with `pip install PyYAML`.
* **Outcome:** Successfully created a standalone script capable of reading the Slakh2100 dataset. The next step was to integrate this with the model.

## Phase 2: The Debugging Marathon (Sept 18-22, 2025)

This phase involved connecting the data loader to the model via a `train.py` script and fixing a cascade of complex errors stemming from environment, versioning, and architectural incompatibilities.

### Environment & Installation Issues

* **Issue:** `ModuleNotFoundError: No module named 'tensorflow'`.
* **Diagnosis:** Realized the virtual environment was not active in the new terminal session.
* **Fix:** Activated the `venv` with `.\venv\Scripts\activate`. This was a recurring theme and a key learning about Python environments.

* **Issue:** `ModuleNotFoundError: No module named 'basic_pitch.model'`.
* **Diagnosis:** The Python interpreter could not find the local `basic-pitch` package.
* **Fix:** Ran the recommended `pip install -e ".[dev]"` command to install the project in "editable" mode, which correctly links the package to the environment.

* **Issue:** The `pip install -e ".[dev]"` command itself failed with a cryptic `No module named pip` error deep in the setup script.
* **Diagnosis:** The virtual environment itself was corrupted.
* **Fix:** Performed a "hard reset" by deleting the `venv` folder, creating a new one (`python -m venv venv`), and re-running the installation. When this failed again, we diagnosed a deeper issue with the system's Python installation and switched to a more robust manual installation of core libraries (`pip install tensorflow librosa ...`).

### Keras Version Incompatibility

The `basic-pitch` codebase was written for an older version of TensorFlow/Keras. This led to a series of runtime errors when building the model.

* **Issue:** `AttributeError: 'tuple' object has no attribute 'rank'`.
* **Diagnosis:** Modern Keras uses `len(shape)` to get the number of dimensions, not the old `.rank` attribute.
* **Fix:** Patched the `basic_pitch/layers/signal.py` file, changing `input_shape.rank` to `len(input_shape)`.

* **Issue:** `ValueError: A KerasTensor cannot be used as input to a TensorFlow function`. This occurred multiple times.
* **Diagnosis:** The old code used raw `tf.` functions (like `tf.expand_dims`) on symbolic Keras tensors, which is forbidden in modern Keras.
* **Fix:** Systematically replaced all instances of raw TensorFlow functions with their equivalent Keras Layers (e.g., `tf.keras.layers.Reshape`).

## Phase 3: The "Clean Slate" & First Stable Model (Sept 22-25, 2025)

After fighting the legacy codebase, we made a crucial strategic decision: **abandon patching the old model and build a new, simple, and modern architecture from scratch.** This led to the creation of `final_train.py`.

* **New Architecture:** Designed and implemented a simple, multi-task CNN from the ground up. This new script was self-contained and did not rely on the problematic `basic_pitch/models.py`.
* **New Errors & Fixes:**
    * **Issue:** `ValueError: not enough values to unpack`. The new model expected a 2D spectrogram, but the data loader provided a 1D waveform.
    * **Fix:** Added a `tf.signal.stft` operation inside a `Lambda` layer as the first step in the model, converting audio to a spectrogram internally.
    * **Issue:** `ValueError` on `metrics`. The multi-output model required a dictionary for metrics, not a list.
    * **Fix:** Changed `metrics=['accuracy']` to a dictionary mapping each output name to the desired metric.
* **Milestone:** The new, simple model successfully started training, proving the "clean slate" approach was correct.

## Phase 4: Research & Iteration (Sept 26 - Oct 5, 2025)

With a stable training script, the project moved into the experimental research phase.

### Experiment 1: The Simple Model
* **Observation:** The training was stable, but the `instruments_accuracy` remained at 0%.
* **Analysis:** The model was too simple (had too low a capacity) to learn the difficult instrument classification task. It successfully learned to predict silence but failed at the core research goal.

### Experiment 2: The "Medium-Sized" Model
* **Hypothesis:** A larger model with more layers and filters is needed.
* **Action:** Created a new Git branch (`experiment-medium-model`) to isolate the experiment. Replaced the `build_model` function with a deeper and wider version.
* **Observation:** The training was unstable, and the `loss` exploded to extremely high values.
* **Analysis:** The larger model was too powerful for the initial learning rate, causing training divergence.

### Experiment 3: The "Two-Stream" Model & Final Stabilization
* **Hypothesis:** The instrument task was failing because `MaxPooling` layers were destroying the timbral information needed for classification. A specialized architecture was required.
* **Action:** Designed and implemented a **"two-stream" architecture**.
    * A **shallow stream** with a **GRU (RNN) layer** connects to the early, high-resolution features for instrument identification.
    * A **deep stream** continues to use `MaxPooling` to learn abstract features for note transcription.
* **Observation:** The training was still unstable, with the `instruments_accuracy` starting at 0% and failing to improve.
* **Final Diagnosis:** A fundamental conceptual error was identified. The model was using `softmax` and `categorical_crossentropy` (for single-label classification), but the data was multi-label (a track can have multiple instruments).
* **The Definitive Fix:**
    1.  Changed the instrument head's activation function to **`sigmoid`**.
    2.  Changed the instrument head's loss function to **`binary_crossentropy`**.
* **Milestone:** The model successfully trained for all 50 epochs. The `val_instruments_accuracy` reached **42.3%**, and the final test set accuracy was **37.5%**. This proved the two-stream, multi-label architecture was a successful approach.

### Final Step: Inference
* **Action:** Created a final `inference.py` script to load the trained model and transcribe a new audio file.
* **Observation:** The first inference run on a simple piano piece correctly predicted "Piano" but failed to detect any notes.
* **Analysis:** The model is still undertrained and too cautious, requiring further experimentation (e.g., more epochs, architectural tweaks) to improve transcription quality. This provides a clear path for future work.

## Final Codebase Summary
* **`slakh_dataset.py`:** A robust data loader class that reads audio and metadata from the Slakh2100 dataset, generates real piano roll and onset labels, and creates an efficient `tf.data.Dataset` pipeline.
* **`final_train.py`:** The main, self-contained training script. It defines the final "two-stream" model architecture, configures a stable optimizer and callbacks, and runs the complete training and evaluation loop.
* **`inference.py`:** A script to load the trained model weights and perform transcription and instrument identification on a new audio file, saving the result as a MIDI file.
