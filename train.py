"""
Training script for multi-task music transcription model.

Features:
- Binary Cross-Entropy loss for all three heads
- AdamW optimizer
- Optional homoscedastic uncertainty weighting
- GPU-friendly training
- Model checkpointing and callbacks
"""

import os
import argparse
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import optimizers, callbacks
import numpy as np
from typing import Dict, Optional

from model import build_model, count_parameters
from dataset import build_datasets


class LossLogger(keras.callbacks.Callback):
    """
    Callback to log individual loss components during training.
    
    Keras names multi-output losses as: {output_name}_{loss_name}
    For example: 'note_loss', 'onset_loss', 'instrument_loss'
    Total loss is stored as 'loss'.
    
    Logs:
    - Total loss (sum of all task losses)
    - Note loss
    - Onset loss
    - Instrument loss
    """
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        # Extract individual losses from logs
        # Keras names multi-output losses as '{output_name}_{loss_name}'
        note_loss = logs.get('note_loss', 0.0)
        onset_loss = logs.get('onset_loss', 0.0)
        instrument_loss = logs.get('instrument_loss', 0.0)
        total_loss = logs.get('loss', note_loss + onset_loss + instrument_loss)
        
        # Log individual losses
        print(f"\n[Epoch {epoch+1}] Loss breakdown:")
        print(f"  Total loss: {total_loss:.6f}")
        print(f"  Note loss: {note_loss:.6f}")
        print(f"  Onset loss: {onset_loss:.6f}")
        print(f"  Instrument loss: {instrument_loss:.6f}")
        
        # Update logs for TensorBoard (with 'individual_' prefix to avoid conflicts)
        logs['individual_total_loss'] = total_loss
        logs['individual_note_loss'] = note_loss
        logs['individual_onset_loss'] = onset_loss
        logs['individual_instrument_loss'] = instrument_loss


class HomoscedasticUncertaintyLoss(keras.losses.Loss):
    """
    Homoscedastic uncertainty weighting for multi-task learning.
    
    Automatically learns the relative weighting between tasks:
    L_total = sum_i (1 / (2 * sigma_i^2) * L_i + log(sigma_i))
    
    where sigma_i is the learnable uncertainty parameter for task i.
    """
    
    def __init__(self, base_loss_fn, name: str = "homoscedastic_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.base_loss_fn = base_loss_fn
        # Initialize log(sigma^2) as trainable variable
        # We use log(sigma^2) for numerical stability
        self.log_var = self.add_weight(
            name='log_var',
            shape=(),
            initializer='zeros',
            trainable=True
        )
    
    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Compute weighted loss.
        
        Args:
            y_true: Ground truth targets
            y_pred: Model predictions
            
        Returns:
            Weighted loss value
        """
        # Base loss
        base_loss = self.base_loss_fn(y_true, y_pred)
        
        # Weight: 1 / (2 * sigma^2) = 0.5 * exp(-log_var)
        precision = 0.5 * tf.exp(-self.log_var)
        
        # Weighted loss + regularization term
        weighted_loss = precision * base_loss + 0.5 * self.log_var
        
        return weighted_loss


def create_losses(use_uncertainty_weighting: bool = False) -> Dict[str, keras.losses.Loss]:
    """
    Create loss functions for each output head.
    
    Args:
        use_uncertainty_weighting: Whether to use homoscedastic uncertainty weighting
        
    Returns:
        Dictionary of loss functions: {note, onset, instrument}
    """
    # Base BCE loss
    bce_loss = keras.losses.BinaryCrossentropy(from_logits=False, reduction='sum_over_batch_size')
    
    if use_uncertainty_weighting:
        # Use homoscedastic uncertainty weighting
        losses = {
            'note': HomoscedasticUncertaintyLoss(bce_loss, name='note_loss'),
            'onset': HomoscedasticUncertaintyLoss(bce_loss, name='onset_loss'),
            'instrument': HomoscedasticUncertaintyLoss(bce_loss, name='instrument_loss')
        }
    else:
        # Simple BCE loss for each head
        losses = {
            'note': bce_loss,
            'onset': bce_loss,
            'instrument': bce_loss
        }
    
    return losses


def create_metrics() -> Dict[str, list]:
    """
    Create metrics for each output head.
    
    Returns:
        Dictionary of metric lists: {note, onset, instrument}
    """
    metrics = {
        'note': [
            keras.metrics.BinaryAccuracy(name='note_acc'),
            keras.metrics.Precision(name='note_precision'),
            keras.metrics.Recall(name='note_recall')
        ],
        'onset': [
            keras.metrics.BinaryAccuracy(name='onset_acc'),
            keras.metrics.Precision(name='onset_precision'),
            keras.metrics.Recall(name='onset_recall')
        ],
        'instrument': [
            keras.metrics.BinaryAccuracy(name='instrument_acc'),
            keras.metrics.Precision(name='instrument_precision'),
            keras.metrics.Recall(name='instrument_recall')
        ]
    }
    return metrics


def train(
    data_dir: str,
    output_dir: str = './checkpoints',
    batch_size: int = 8,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    num_mobilevit_blocks: int = 3,
    num_heads: int = 4,
    dropout: float = 0.1,
    use_uncertainty_weighting: bool = False,
    shuffle_buffer_size: int = 1000,
    prefetch: int = tf.data.AUTOTUNE,
    seed: Optional[int] = 42,
    resume_from: Optional[str] = None
):
    """
    Train the multi-task music transcription model.
    
    Training pipeline:
    1. Loads preprocessed .npz files via tf.data.Dataset
    2. Builds model with CNN frontend + MobileViT backbone
    3. Uses AdamW optimizer with BCE losses for all tasks
    4. Optionally uses homoscedastic uncertainty weighting
    5. Handles variable-length sequences with padded batching
    6. Logs individual losses (note, onset, instrument) and total loss
    7. Saves checkpoints and TensorBoard logs
    
    Note on padding:
    - Batches contain variable-length sequences padded to T_max
    - Padding values are 0.0 for both features and targets
    - BCE loss on padded positions (target=0.0) is well-behaved
    - No explicit masking needed for BCE loss with 0.0 targets
    
    Args:
        data_dir: Directory containing preprocessed .npz files
            Expected structure: data_dir/{train,validation,test}/*.npz
        output_dir: Directory to save checkpoints and logs (default: './checkpoints')
        batch_size: Batch size for training (default: 8)
            Note: Actual batch shape is (batch_size, T_max, 264, 8)
        epochs: Number of training epochs (default: 100)
        learning_rate: Initial learning rate for AdamW (default: 1e-3)
        weight_decay: Weight decay (L2 regularization) for AdamW (default: 1e-4)
        hidden_dim: Hidden dimension for MobileViT blocks (default: 128)
        num_mobilevit_blocks: Number of MobileViT blocks to stack (default: 3)
        num_heads: Number of attention heads in MobileViT (default: 4)
        dropout: Dropout rate for regularization (default: 0.1)
        use_uncertainty_weighting: If True, use homoscedastic uncertainty weighting
            for automatic task balancing (default: False)
        shuffle_buffer_size: Buffer size for dataset shuffling (default: 1000)
        prefetch: Number of batches to prefetch (default: AUTOTUNE)
        seed: Random seed for reproducibility (default: 42)
        resume_from: Path to checkpoint file to resume training from (optional)
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    # Set random seeds for reproducibility
    if seed is not None:
        tf.random.set_seed(seed)
        np.random.seed(seed)
    
    # GPU configuration
    print("\n=== GPU Configuration ===")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
            # Enable memory growth to avoid allocating all memory at once
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"  Warning: Could not set memory growth: {e}")
    else:
        print("No GPU found. Training will use CPU (may be slow).")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    log_dir = os.path.join(output_dir, 'logs')
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Build datasets
    print("\n=== Building Datasets ===")
    train_dataset, val_dataset, test_dataset = build_datasets(
        data_dir=data_dir,
        batch_size=batch_size,
        shuffle_buffer_size=shuffle_buffer_size,
        prefetch=prefetch,
        seed=seed
    )
    
    # Build model
    print("\n=== Building Model ===")
    model = build_model(
        input_shape=(None, 264, 8),
        hidden_dim=hidden_dim,
        num_mobilevit_blocks=num_mobilevit_blocks,
        num_heads=num_heads,
        dropout=dropout
    )
    
    # Count parameters
    num_params = count_parameters(model)
    print(f"Total trainable parameters: {num_params:,}")
    print(f"Parameter budget: < 3M (target)")
    print(f"Budget status: {'✓' if num_params < 3_000_000 else '✗'}")
    
    # Resume from checkpoint if specified
    if resume_from is not None:
        print(f"\nLoading checkpoint from {resume_from}...")
        model.load_weights(resume_from)
    
    # Create losses
    print("\n=== Creating Losses ===")
    loss_fn = create_losses(use_uncertainty_weighting=use_uncertainty_weighting)
    if use_uncertainty_weighting:
        print("Using homoscedastic uncertainty weighting")
    else:
        print("Using standard BCE loss")
    
    # Create metrics
    metrics = create_metrics()
    
    # Compile model
    print("\n=== Compiling Model ===")
    optimizer = optimizers.AdamW(
        learning_rate=learning_rate,
        weight_decay=weight_decay
    )
    
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics
    )
    
    # Custom callback to save checkpoints every N epochs
    class PeriodicCheckpoint(callbacks.Callback):
        def __init__(self, filepath, period=10):
            super().__init__()
            self.filepath = filepath
            self.period = period
        
        def on_epoch_end(self, epoch, logs=None):
            if (epoch + 1) % self.period == 0:
                filepath = self.filepath.format(epoch=epoch + 1)
                self.model.save_weights(filepath)
                print(f"\nSaved checkpoint: {filepath}")
    
    # Create callbacks
    print("\n=== Setting Up Callbacks ===")
    callback_list = [
        # Loss logging callback (logs individual losses)
        LossLogger(),
        # Periodic checkpointing (every 10 epochs)
        PeriodicCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'model_epoch_{epoch:03d}.h5'),
            period=10
        ),
        # Best model checkpoint
        callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'best_model.h5'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        # TensorBoard logging
        callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        ),
        # Learning rate reduction
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        # Early stopping
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    # Training
    print("\n=== Starting Training ===")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Weight decay: {weight_decay}")
    print(f"Output directory: {output_dir}")
    
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callback_list,
        verbose=1
    )
    
    # Save final model
    final_model_path = os.path.join(output_dir, 'final_model.h5')
    print(f"\nSaving final model to {final_model_path}...")
    model.save_weights(final_model_path)
    
    # Save model architecture as JSON
    model_json_path = os.path.join(output_dir, 'model_architecture.json')
    with open(model_json_path, 'w') as f:
        f.write(model.to_json())
    
    print("\n=== Training Complete ===")
    print(f"Final model saved to: {final_model_path}")
    print(f"Model architecture saved to: {model_json_path}")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    print(f"TensorBoard logs saved to: {log_dir}")
    
    return model, history


def main():
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(
        description='Train multi-task music transcription model'
    )
    
    # Data arguments
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Directory containing preprocessed .npz files (with train/validation/test subdirs)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./checkpoints',
        help='Directory to save checkpoints and logs (default: ./checkpoints)'
    )
    
    # Training arguments
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for training (default: 8)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs (default: 100)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=1e-3,
        help='Initial learning rate (default: 1e-3)'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-4,
        help='Weight decay for AdamW (default: 1e-4)'
    )
    
    # Model arguments
    parser.add_argument(
        '--hidden_dim',
        type=int,
        default=128,
        help='Hidden dimension for MobileViT blocks (default: 128)'
    )
    parser.add_argument(
        '--num_mobilevit_blocks',
        type=int,
        default=3,
        help='Number of MobileViT blocks (default: 3)'
    )
    parser.add_argument(
        '--num_heads',
        type=int,
        default=4,
        help='Number of attention heads (default: 4)'
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.1,
        help='Dropout rate (default: 0.1)'
    )
    
    # Other arguments
    parser.add_argument(
        '--use_uncertainty_weighting',
        action='store_true',
        help='Use homoscedastic uncertainty weighting for multi-task learning'
    )
    parser.add_argument(
        '--shuffle_buffer_size',
        type=int,
        default=1000,
        help='Buffer size for dataset shuffling (default: 1000)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Path to checkpoint to resume from (optional)'
    )
    
    args = parser.parse_args()
    
    # Run training
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        num_mobilevit_blocks=args.num_mobilevit_blocks,
        num_heads=args.num_heads,
        dropout=args.dropout,
        use_uncertainty_weighting=args.use_uncertainty_weighting,
        shuffle_buffer_size=args.shuffle_buffer_size,
        seed=args.seed,
        resume_from=args.resume_from
    )


if __name__ == "__main__":
    # If run directly, use test data directory
    test_data_dir = "slakh_preprocessed_test"
    if os.path.exists(test_data_dir):
        print("Running training with test data directory...")
        train(
            data_dir=test_data_dir,
            output_dir='./test_checkpoints',
            batch_size=2,
            epochs=5,
            learning_rate=1e-3,
            hidden_dim=128,
            num_mobilevit_blocks=3,
            num_heads=4,
            dropout=0.1,
            use_uncertainty_weighting=False,
            seed=42
        )
    else:
        print("Test data directory not found. Please run with --data_dir argument.")
        print("Example:")
        print("  python train.py --data_dir /path/to/preprocessed/data --epochs 100")
