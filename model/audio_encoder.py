"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUDIO ENCODER — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Encodes audio features (MFCCs, mel-spectrogram, etc.) into a fixed-size
embedding vector for emotion recognition.

Two encoder variants:
  1. CNN1D: Custom 1D convolutional network over handcrafted audio features
     - Efficient, lightweight, works well with MFCC/mel features
     - 3 conv blocks with batch norm, ReLU, and pooling
     
  2. Wav2Vec2: Pretrained self-supervised model (facebook/wav2vec2-base)
     - State-of-the-art speech representation learning
     - Requires raw waveform input (not handcrafted features)
     - Better performance but significantly more compute

Default: CNN1D (more practical for the combined feature pipeline)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1DBlock(nn.Module):
    """
    Single 1D convolutional block with batch normalization.
    
    Conv1D → BatchNorm → ReLU → MaxPool → Dropout
    
    This block extracts temporal patterns from audio features at 
    progressively coarser time scales.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        pool_size: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(pool_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, in_channels, time_steps)
        Returns:
            (batch, out_channels, time_steps // pool_size)
        """
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class AudioEncoderCNN1D(nn.Module):
    """
    1D CNN encoder for handcrafted audio features.
    
    Takes combined audio features (MFCCs + deltas + chroma + ZCR + RMS)
    and produces a fixed-size embedding through hierarchical convolutions.
    
    Architecture:
      Input: (batch, 134, T) — 134 audio feature dims × T time frames
      Conv Block 1: 134 → 128, pool/2
      Conv Block 2: 128 → 256, pool/2
      Conv Block 3: 256 → 512, pool/2
      Global Average Pool → 512
      Linear projection → embedding_dim (256)
    
    Args:
        input_dim: Number of input audio features (default: 134)
        embedding_dim: Output embedding dimension (default: 256)
        dropout: Dropout probability (default: 0.3)
    """

    def __init__(
        self,
        input_dim: int = 134,
        embedding_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim

        # Convolutional blocks
        self.conv_blocks = nn.Sequential(
            CNN1DBlock(input_dim, 128, kernel_size=5, pool_size=2, dropout=dropout * 0.5),
            CNN1DBlock(128, 256, kernel_size=3, pool_size=2, dropout=dropout * 0.5),
            CNN1DBlock(256, 512, kernel_size=3, pool_size=2, dropout=dropout * 0.5),
        )

        # Global average pooling is applied in forward()

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(512, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Audio features (batch, feature_dim, time_steps)
            
        Returns:
            Audio embedding (batch, embedding_dim)
        """
        # Pass through conv blocks
        x = self.conv_blocks(x)  # (B, 512, T')

        # Global average pooling across time
        x = x.mean(dim=2)  # (B, 512)

        # Project to embedding space
        x = self.projection(x)  # (B, embedding_dim)

        return x


class AudioEncoderWav2Vec2(nn.Module):
    """
    Audio encoder using pretrained wav2vec 2.0.
    
    Uses facebook/wav2vec2-base (95M params) for self-supervised 
    speech representation. Requires raw waveform input.
    
    Architecture:
      wav2vec2-base → mean pooling → Linear → embedding_dim
    
    Note: This encoder expects raw waveform input, not handcrafted features.
    The CNN1D encoder is preferred when using preprocessed features.
    
    Args:
        model_name: HuggingFace wav2vec2 model (default: "facebook/wav2vec2-base")
        embedding_dim: Output embedding dimension (default: 256)
        dropout: Dropout probability (default: 0.3)
        freeze_feature_extractor: Whether to freeze the CNN feature extractor (default: True)
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        embedding_dim: int = 256,
        dropout: float = 0.3,
        freeze_feature_extractor: bool = True,
    ):
        super().__init__()

        from transformers import Wav2Vec2Model

        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        self.hidden_size = self.wav2vec2.config.hidden_size  # 768

        # Freeze feature extractor (CNN layers)
        if freeze_feature_extractor:
            self.wav2vec2.feature_extractor._freeze_parameters()

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Raw audio waveform (batch, samples) or
               Audio features (batch, feature_dim, time_steps)
               
        Returns:
            Audio embedding (batch, embedding_dim)
        """
        # If 3D input (features), flatten or mean-pool first
        if x.dim() == 3:
            x = x.mean(dim=1)  # Average features → (B, T)

        # wav2vec2 expects (batch, raw_waveform_samples)
        outputs = self.wav2vec2(x, return_dict=True)

        # Mean pool over time dimension
        hidden_states = outputs.last_hidden_state  # (B, T', 768)
        pooled = hidden_states.mean(dim=1)  # (B, 768)

        # Project to embedding dimension
        embedding = self.projection(pooled)  # (B, embedding_dim)

        return embedding


class AudioEncoder(nn.Module):
    """
    Unified audio encoder wrapper.
    
    Selects between CNN1D and wav2vec2 based on configuration.
    Default: CNN1D (works with preprocessed features).
    
    Args:
        encoder_type: "cnn1d" or "wav2vec2"
        input_dim: Input feature dimension (for CNN1D)
        embedding_dim: Output embedding dimension
        dropout: Dropout probability
    """

    def __init__(
        self,
        encoder_type: str = "cnn1d",
        input_dim: int = 134,
        embedding_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.encoder_type = encoder_type

        if encoder_type == "cnn1d":
            self.encoder = AudioEncoderCNN1D(
                input_dim=input_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
        elif encoder_type == "wav2vec2":
            self.encoder = AudioEncoderWav2Vec2(
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown audio encoder type: {encoder_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Audio features (batch, feature_dim, time_steps) for CNN1D
               or raw waveform (batch, samples) for wav2vec2
               
        Returns:
            Audio embedding (batch, embedding_dim)
        """
        return self.encoder(x)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STANDALONE TEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("Testing AudioEncoder (CNN1D)...")

    encoder = AudioEncoder(encoder_type="cnn1d", input_dim=134, embedding_dim=256)

    # Simulated MFCC features: (batch, features, time_steps)
    batch_size = 4
    x = torch.randn(batch_size, 134, 94)

    with torch.no_grad():
        output = encoder(x)

    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")

    total_params = sum(p.numel() for p in encoder.parameters())
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable:,}")
    print("  ✓ AudioEncoder (CNN1D) test passed!")
