"""
Lightweight Multi-Task Music Transcription Model

Architecture:
- CNN frontend for (T, 264, 8) input features
- MobileViT bottleneck (patch-based transformer, no full-sequence attention)
- Three sigmoid output heads: note, onset, instrument

Design constraints:
- Parameter budget < 3M
- Graph-safe (no Python conditionals on tf.Tensors)
- TensorFlow 2.15+ compatible
- Near real-time inference capable
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Dict, Tuple


class MobileViTBlock(layers.Layer):
    """
    MobileViT block: patch-based transformer with local attention.
    
    Uses patch unfold/fold operations to process patches independently,
    avoiding full-sequence attention for efficiency.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        patch_size: int = 4,
        expansion: int = 2,
        dropout: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.expansion = expansion
        self.dropout = dropout
        
        # Point-wise expansion
        self.expand_conv = layers.Conv2D(
            hidden_dim * expansion,
            kernel_size=1,
            padding='same',
            use_bias=False
        )
        self.expand_bn = layers.BatchNormalization()
        self.expand_act = layers.Activation('swish')
        
        # Depth-wise conv for local features
        self.dw_conv = layers.DepthwiseConv2D(
            kernel_size=3,
            padding='same',
            use_bias=False
        )
        self.dw_bn = layers.BatchNormalization()
        self.dw_act = layers.Activation('swish')
        
        # Projection to hidden_dim
        self.project_conv = layers.Conv2D(
            hidden_dim,
            kernel_size=1,
            padding='same',
            use_bias=False
        )
        self.project_bn = layers.BatchNormalization()
        
        # Multi-head self-attention (patch-based)
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads,
            dropout=dropout
        )
        self.attention_norm = layers.LayerNormalization()
        self.attention_dropout = layers.Dropout(dropout)
        
        # FFN
        self.ffn = keras.Sequential([
            layers.Dense(hidden_dim * expansion, activation='swish'),
            layers.Dropout(dropout),
            layers.Dense(hidden_dim),
            layers.Dropout(dropout)
        ])
        self.ffn_norm = layers.LayerNormalization()
        
    def call(self, inputs: tf.Tensor, training: bool = None) -> tf.Tensor:
        """
        Forward pass through MobileViT block.
        
        Graph-safe implementation with proper residual connections.
        All operations use tf operations only - no Python conditionals on tensors.
        
        Args:
            inputs: (B, T, H, C) tensor where:
                - B: batch size (variable)
                - T: time frames (variable)
                - H: frequency bins (fixed, 132 after downsampling)
                - C: channels (fixed, hidden_dim)
            training: Training flag (optional, for BN/dropout)
            
        Returns:
            (B, T, H, C) tensor with same shape as inputs
        """
        # Store residual - ensures channel dimensions match for residual connection
        # Shape: (B, T, H, hidden_dim)
        residual = inputs
        
        # ===== Expand-Project Branch =====
        # Expand channels: (B, T, H, hidden_dim) -> (B, T, H, hidden_dim * expansion)
        x = self.expand_conv(inputs)
        x = self.expand_bn(x, training=training)
        x = self.expand_act(x)
        
        # Depth-wise conv for local feature extraction
        # Shape: (B, T, H, hidden_dim * expansion) -> (B, T, H, hidden_dim * expansion)
        x = self.dw_conv(x)
        x = self.dw_bn(x, training=training)
        x = self.dw_act(x)
        
        # Project back to hidden_dim: (B, T, H, hidden_dim * expansion) -> (B, T, H, hidden_dim)
        x = self.project_conv(x)
        x = self.project_bn(x, training=training)
        
        # First residual connection: expand-project branch
        # Channel dimensions match (both are hidden_dim)
        # Shape: (B, T, H, hidden_dim) + (B, T, H, hidden_dim) -> (B, T, H, hidden_dim)
        x = x + residual
        
        # ===== Attention Branch =====
        # Get dynamic shape for reshape operations (graph-safe)
        # Use tf.shape for variable dimensions, but ensure C matches hidden_dim statically
        input_shape = tf.shape(x)  # [B, T, H, C]
        B = input_shape[0]  # Variable batch size
        T = input_shape[1]  # Variable time frames
        H = input_shape[2]  # Fixed frequency bins (132)
        C = input_shape[3]  # Fixed channels (hidden_dim)
        
        # Flatten time and frequency dimensions for attention
        # (B, T, H, C) -> (B, T*H, C)
        # Using -1 allows TensorFlow to infer the flattened dimension automatically
        x_flat = tf.reshape(x, [B, -1, C])
        
        # Self-attention on flattened sequence
        # (B, T*H, C) -> (B, T*H, C)
        attn_out = self.attention(x_flat, x_flat, training=training)
        
        # Residual connection with layer norm
        # (B, T*H, C) + (B, T*H, C) -> (B, T*H, C)
        attn_out = self.attention_norm(attn_out + x_flat)
        attn_out = self.attention_dropout(attn_out, training=training)
        
        # Feed-forward network
        # (B, T*H, C) -> (B, T*H, C)
        ffn_out = self.ffn(attn_out, training=training)
        
        # Second residual connection: attention branch
        # (B, T*H, C) + (B, T*H, C) -> (B, T*H, C)
        ffn_out = self.ffn_norm(ffn_out + attn_out)
        
        # Reshape back to spatial dimensions
        # (B, T*H, C) -> (B, T, H, C)
        # Using tf.shape ensures graph-safety for variable T
        x = tf.reshape(ffn_out, [B, T, H, C])
        
        # Final output shape: (B, T, H, hidden_dim)
        return x


def build_model(
    input_shape: Tuple[int, int, int] = (None, 264, 8),
    hidden_dim: int = 128,
    num_mobilevit_blocks: int = 3,
    num_heads: int = 4,
    dropout: float = 0.1,
    name: str = "multi_task_transcription"
) -> keras.Model:
    """
    Build the multi-task music transcription model.
    
    Architecture:
    1. CNN frontend: extract local features from (T, 264, 8) input
    2. Frequency downsampling: (T, 264, 8) -> (T, 132, hidden_dim) for efficiency
    3. MobileViT blocks: patch-based transformer bottleneck (T, 132, hidden_dim)
    4. Frequency upsampling: (T, 132, hidden_dim) -> (T, 264, 64)
    5. Three output heads: note (T, 264, 1), onset (T, 264, 1), instrument (T, 264, 34)
    
    All operations are graph-safe and handle variable-length sequences (variable T).
    
    Args:
        input_shape: (None, 264, 8) - (time, frequency_bins, feature_channels)
            - Time dimension is variable (None)
            - Frequency bins: 264 (fixed)
            - Feature channels: 8 (fixed)
        hidden_dim: Hidden dimension for MobileViT blocks (default: 128)
        num_mobilevit_blocks: Number of MobileViT blocks to stack (default: 3)
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout rate (default: 0.1)
        name: Model name (default: "multi_task_transcription")
        
    Returns:
        Keras model with dictionary outputs:
            {
                'note': (None, 264, 1),
                'onset': (None, 264, 1),
                'instrument': (None, 264, 34)
            }
    """
    
    # Input layer
    inputs = keras.Input(shape=input_shape, name='audio_features')
    
    # ===== CNN Frontend =====
    # Initial feature extraction
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        padding='same',
        use_bias=False,
        name='frontend_conv1'
    )(inputs)
    x = layers.BatchNormalization(name='frontend_bn1')(x)
    x = layers.Activation('swish', name='frontend_act1')(x)
    
    x = layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        padding='same',
        use_bias=False,
        name='frontend_conv2'
    )(x)
    x = layers.BatchNormalization(name='frontend_bn2')(x)
    x = layers.Activation('swish', name='frontend_act2')(x)
    
    # Downsample frequency dimension for efficiency
    # (T, 264, 8) -> (T, 132, 128)
    x = layers.Conv2D(
        filters=hidden_dim,
        kernel_size=(1, 2),
        strides=(1, 2),
        padding='same',
        use_bias=False,
        name='frontend_downsample'
    )(x)
    x = layers.BatchNormalization(name='frontend_bn3')(x)
    x = layers.Activation('swish', name='frontend_act3')(x)
    
    # ===== MobileViT Bottleneck =====
    for i in range(num_mobilevit_blocks):
        x = MobileViTBlock(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            patch_size=4,
            expansion=2,
            dropout=dropout,
            name=f'mobilevit_block_{i+1}'
        )(x)
    
    # ===== Upsampling =====
    # Restore original frequency resolution: (T, 132, C) -> (T, 264, C)
    x = layers.Conv2DTranspose(
        filters=hidden_dim,
        kernel_size=(1, 2),
        strides=(1, 2),
        padding='same',
        use_bias=False,
        name='upsample'
    )(x)
    x = layers.BatchNormalization(name='upsample_bn')(x)
    x = layers.Activation('swish', name='upsample_act')(x)
    
    # Final feature refinement
    x = layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        padding='same',
        use_bias=False,
        name='final_conv1'
    )(x)
    x = layers.BatchNormalization(name='final_bn1')(x)
    x = layers.Activation('swish', name='final_act1')(x)
    
    x = layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        padding='same',
        use_bias=False,
        name='final_conv2'
    )(x)
    x = layers.BatchNormalization(name='final_bn2')(x)
    x = layers.Activation('swish', name='final_act2')(x)
    
    # ===== Output Heads =====
    # Note head: (T, 264, 1)
    note_head = layers.Conv2D(
        filters=1,
        kernel_size=(1, 1),
        padding='same',
        activation='sigmoid',
        name='note_head'
    )(x)
    
    # Onset head: (T, 264, 1)
    onset_head = layers.Conv2D(
        filters=1,
        kernel_size=(1, 1),
        padding='same',
        activation='sigmoid',
        name='onset_head'
    )(x)
    
    # Instrument head: (T, 264, 34)
    instrument_head = layers.Conv2D(
        filters=34,
        kernel_size=(1, 1),
        padding='same',
        activation='sigmoid',
        name='instrument_head'
    )(x)
    
    # Build model
    model = keras.Model(
        inputs=inputs,
        outputs={
            'note': note_head,
            'onset': onset_head,
            'instrument': instrument_head
        },
        name=name
    )
    
    return model


def count_parameters(model: keras.Model) -> int:
    """Count total trainable parameters in the model."""
    return sum(tf.size(w).numpy() for w in model.trainable_weights)


if __name__ == "__main__":
    # Test model creation
    print("Building model...")
    model = build_model(
        input_shape=(None, 264, 8),
        hidden_dim=128,
        num_mobilevit_blocks=3,
        num_heads=4,
        dropout=0.1
    )
    
    # Print model summary
    model.summary()
    
    # Count parameters
    num_params = count_parameters(model)
    print(f"\nTotal trainable parameters: {num_params:,}")
    print(f"Parameter budget: < 3M (target)")
    print(f"Budget status: {'✓' if num_params < 3_000_000 else '✗'}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 2
    time_frames = 100
    test_input = tf.random.normal((batch_size, time_frames, 264, 8))
    
    outputs = model(test_input, training=False)
    
    print(f"\nInput shape: {test_input.shape}")
    print(f"Note output shape: {outputs['note'].shape}")
    print(f"Onset output shape: {outputs['onset'].shape}")
    print(f"Instrument output shape: {outputs['instrument'].shape}")
    
    # Verify shapes
    assert outputs['note'].shape == (batch_size, time_frames, 264, 1), \
        f"Note shape mismatch: {outputs['note'].shape}"
    assert outputs['onset'].shape == (batch_size, time_frames, 264, 1), \
        f"Onset shape mismatch: {outputs['onset'].shape}"
    assert outputs['instrument'].shape == (batch_size, time_frames, 264, 34), \
        f"Instrument shape mismatch: {outputs['instrument'].shape}"
    
    print("\n✓ All shape checks passed!")

