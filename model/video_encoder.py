"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VIDEO ENCODER — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Encodes video frames (face crops) into a fixed-size embedding vector.

Architecture:
  1. Pretrained ResNet-50 (or EfficientNet-B0) backbone on ImageNet
     - Extracts spatial features from each face frame
     - Removes final classification layer
     - Output: 2048-dim (ResNet-50) or 1280-dim (EfficientNet-B0)
     
  2. Temporal Aggregation:
     - Mean Pooling: Average across all frames (default)
     - LSTM: Capture temporal dynamics in facial expressions
     
  3. Projection: Linear → embedding_dim (256)

The encoder processes face crops from multiple frames per utterance
to capture dynamic facial expressions over time.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class VideoEncoder(nn.Module):
    """
    Video encoder using pretrained CNN + temporal aggregation.
    
    Processes a sequence of face frames and produces a single 
    embedding vector per utterance.
    
    Args:
        backbone: CNN architecture ("resnet50" or "efficientnet")
        embedding_dim: Output embedding dimension (default: 256)
        temporal_agg: Temporal aggregation method ("mean" or "lstm")
        dropout: Dropout probability (default: 0.3)
        freeze_backbone: Whether to freeze backbone weights (default: True)
        unfreeze_last_n: Number of final backbone layers to unfreeze (default: 2)
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        embedding_dim: int = 256,
        temporal_agg: str = "mean",
        dropout: float = 0.3,
        freeze_backbone: bool = True,
        unfreeze_last_n: int = 2,
    ):
        super().__init__()

        self.backbone_name = backbone
        self.embedding_dim = embedding_dim
        self.temporal_agg = temporal_agg

        # Initialize backbone
        if backbone == "resnet50":
            self._init_resnet50(freeze_backbone, unfreeze_last_n)
        elif backbone == "efficientnet":
            self._init_efficientnet(freeze_backbone)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Temporal aggregation
        if temporal_agg == "lstm":
            self.temporal_module = nn.LSTM(
                input_size=self.backbone_dim,
                hidden_size=self.backbone_dim // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
                dropout=0,
            )
            temporal_out_dim = self.backbone_dim  # bidirectional doubles hidden_size
        elif temporal_agg == "mean":
            self.temporal_module = None
            temporal_out_dim = self.backbone_dim
        else:
            raise ValueError(f"Unknown temporal aggregation: {temporal_agg}")

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(temporal_out_dim, temporal_out_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(temporal_out_dim // 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def _init_resnet50(self, freeze: bool, unfreeze_last_n: int):
        """Initialize ResNet-50 backbone."""
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        resnet = models.resnet50(weights=weights)

        # Remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.backbone_dim = 2048

        if freeze:
            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N layers (e.g., layer4, avgpool)
            layers = list(self.backbone.children())
            for layer in layers[-unfreeze_last_n:]:
                for param in layer.parameters():
                    param.requires_grad = True

    def _init_efficientnet(self, freeze: bool):
        """Initialize EfficientNet-B0 backbone."""
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        efficientnet = models.efficientnet_b0(weights=weights)

        # Remove classifier
        self.backbone = efficientnet.features
        self.backbone_pool = nn.AdaptiveAvgPool2d(1)
        self.backbone_dim = 1280

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Unfreeze last 2 feature blocks
            for param in list(self.backbone.children())[-2:]:
                for p in param.parameters():
                    p.requires_grad = True

    def extract_frame_features(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Extract spatial features from face frames using the backbone.
        
        Args:
            frames: (batch * num_frames, 3, H, W) — stacked face frames
            
        Returns:
            Frame features (batch * num_frames, backbone_dim)
        """
        if self.backbone_name == "efficientnet":
            features = self.backbone(frames)
            features = self.backbone_pool(features)
            features = features.flatten(1)
        else:
            features = self.backbone(frames)
            features = features.flatten(1)

        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through video encoder.
        
        Args:
            x: Face frame sequences (batch, num_frames, 3, H, W)
            
        Returns:
            Video embedding (batch, embedding_dim)
        """
        batch_size, num_frames, C, H, W = x.shape

        # Reshape: (B * T, C, H, W) for batch processing through CNN
        x_flat = x.reshape(batch_size * num_frames, C, H, W)

        # Extract per-frame features
        frame_features = self.extract_frame_features(x_flat)  # (B*T, backbone_dim)

        # Reshape back: (B, T, backbone_dim)
        frame_features = frame_features.reshape(batch_size, num_frames, -1)

        # Temporal aggregation
        if self.temporal_agg == "lstm" and self.temporal_module is not None:
            # LSTM over time dimension
            lstm_out, (hidden, cell) = self.temporal_module(frame_features)
            # Use last hidden state from both directions
            # hidden shape: (num_layers * 2, batch, hidden_size)
            temporal_embedding = torch.cat(
                [hidden[-2], hidden[-1]], dim=1
            )  # (B, backbone_dim)
        else:
            # Mean pooling across frames
            temporal_embedding = frame_features.mean(dim=1)  # (B, backbone_dim)

        # Project to embedding space
        video_embedding = self.projection(temporal_embedding)  # (B, embedding_dim)

        return video_embedding

    def get_num_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_num_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STANDALONE TEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("Testing VideoEncoder (ResNet-50 + Mean Pool)...")

    encoder = VideoEncoder(
        backbone="resnet50",
        embedding_dim=256,
        temporal_agg="mean",
        dropout=0.3,
    )

    # Simulated face frame sequence: (batch, frames, channels, H, W)
    batch_size = 2
    num_frames = 15
    x = torch.randn(batch_size, num_frames, 3, 224, 224)

    with torch.no_grad():
        output = encoder(x)

    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Total params:     {encoder.get_num_total_params():,}")
    print(f"  Trainable params: {encoder.get_num_trainable_params():,}")

    # Test LSTM variant
    print("\nTesting VideoEncoder (ResNet-50 + LSTM)...")
    encoder_lstm = VideoEncoder(
        backbone="resnet50",
        embedding_dim=256,
        temporal_agg="lstm",
    )

    with torch.no_grad():
        output_lstm = encoder_lstm(x)

    print(f"  Output shape: {output_lstm.shape}")
    print("  ✓ VideoEncoder tests passed!")
