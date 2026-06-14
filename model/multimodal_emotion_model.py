"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MULTIMODAL EMOTION MODEL — Full Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Wraps all modality-specific encoders + fusion module into a single nn.Module.

Architecture:
  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐
  │ Text Input  │    │ Audio Input  │    │ Video Input  │
  │ (ids, mask) │    │ (MFCC feat)  │    │ (face frames)│
  └──────┬──────┘    └──────┬───────┘    └──────┬───────┘
         │                  │                    │
  ┌──────▼──────┐    ┌──────▼───────┐    ┌──────▼───────┐
  │   RoBERTa   │    │    CNN1D     │    │  ResNet-50   │
  │   Encoder   │    │   Encoder    │    │   + Pool     │
  └──────┬──────┘    └──────┬───────┘    └──────┬───────┘
         │                  │                    │
    (B, 256)           (B, 256)             (B, 256)
         │                  │                    │
         └─────────┬────────┘────────────────────┘
                   │
          ┌────────▼────────┐
          │  Cross-Modal    │
          │   Attention     │
          │    Fusion       │
          └────────┬────────┘
                   │
              (B, 768)
                   │
          ┌────────▼────────┐
          │   Classifier    │
          │  768→256→7      │
          └────────┬────────┘
                   │
              (B, 7) logits

Supports:
  - Full multimodal inference (text + audio + video)
  - Unimodal inference (any single modality)
  - Bimodal inference (any two modalities)
  - Missing modalities handled with zero embeddings
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple

from .text_encoder import TextEncoder
from .audio_encoder import AudioEncoder
from .video_encoder import VideoEncoder
from .fusion import FusionModule


class MultimodalEmotionModel(nn.Module):
    """
    Complete multimodal emotion recognition model.
    
    Combines text, audio, and video encoders with a fusion module
    to predict emotions from multimodal inputs.
    
    Args:
        text_model_name: HuggingFace model for text (default: "roberta-base")
        audio_encoder_type: Audio encoder type (default: "cnn1d")
        audio_input_dim: Audio feature dimension (default: 134)
        video_backbone: Video CNN backbone (default: "resnet50")
        video_temporal_agg: Temporal aggregation (default: "mean")
        embedding_dim: Per-modality embedding size (default: 256)
        hidden_dim: Fusion hidden size (default: 256)
        num_classes: Number of emotion classes (default: 7)
        fusion_type: Fusion strategy (default: "attention")
        dropout: Dropout probability (default: 0.3)
    """

    def __init__(
        self,
        text_model_name: str = "roberta-base",
        audio_encoder_type: str = "cnn1d",
        audio_input_dim: int = 134,
        video_backbone: str = "resnet50",
        video_temporal_agg: str = "mean",
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        num_classes: int = 7,
        fusion_type: str = "attention",
        dropout: float = 0.3,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # --- Modality Encoders ---
        self.text_encoder = TextEncoder(
            model_name=text_model_name,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        self.audio_encoder = AudioEncoder(
            encoder_type=audio_encoder_type,
            input_dim=audio_input_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        self.video_encoder = VideoEncoder(
            backbone=video_backbone,
            embedding_dim=embedding_dim,
            temporal_agg=video_temporal_agg,
            dropout=dropout,
        )

        # --- Fusion + Classifier ---
        self.fusion = FusionModule(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            fusion_type=fusion_type,
            dropout=dropout,
        )

    def forward(
        self,
        text_input_ids: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        video_frames: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the full multimodal pipeline.
        
        Any modality can be None, in which case a zero embedding
        is used as a placeholder. This allows for:
          - Unimodal baselines (e.g., text-only)
          - Handling missing data at inference time
        
        Args:
            text_input_ids: Token IDs (B, max_length) or None
            text_attention_mask: Attention mask (B, max_length) or None
            audio_features: Audio features (B, feat_dim, time) or None
            video_frames: Face frames (B, num_frames, 3, H, W) or None
            
        Returns:
            Emotion logits (B, num_classes)
        """
        # Determine batch size from any available input
        batch_size = self._get_batch_size(
            text_input_ids, audio_features, video_frames
        )
        device = self._get_device(
            text_input_ids, audio_features, video_frames
        )

        # --- Text Encoding ---
        if text_input_ids is not None and text_attention_mask is not None:
            text_emb = self.text_encoder(text_input_ids, text_attention_mask)
        else:
            text_emb = torch.zeros(
                batch_size, self.embedding_dim, device=device
            )

        # --- Audio Encoding ---
        if audio_features is not None:
            audio_emb = self.audio_encoder(audio_features)
        else:
            audio_emb = torch.zeros(
                batch_size, self.embedding_dim, device=device
            )

        # --- Video Encoding ---
        if video_frames is not None:
            video_emb = self.video_encoder(video_frames)
        else:
            video_emb = torch.zeros(
                batch_size, self.embedding_dim, device=device
            )

        # --- Fusion + Classification ---
        logits = self.fusion(text_emb, audio_emb, video_emb)

        return logits

    def encode_modalities(
        self,
        text_input_ids: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        video_frames: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode each modality separately (useful for analysis/visualization).
        
        Returns:
            Tuple of (text_emb, audio_emb, video_emb), each (B, embedding_dim)
        """
        batch_size = self._get_batch_size(
            text_input_ids, audio_features, video_frames
        )
        device = self._get_device(
            text_input_ids, audio_features, video_frames
        )

        text_emb = (
            self.text_encoder(text_input_ids, text_attention_mask)
            if text_input_ids is not None and text_attention_mask is not None
            else torch.zeros(batch_size, self.embedding_dim, device=device)
        )

        audio_emb = (
            self.audio_encoder(audio_features)
            if audio_features is not None
            else torch.zeros(batch_size, self.embedding_dim, device=device)
        )

        video_emb = (
            self.video_encoder(video_frames)
            if video_frames is not None
            else torch.zeros(batch_size, self.embedding_dim, device=device)
        )

        return text_emb, audio_emb, video_emb

    def _get_batch_size(self, *tensors) -> int:
        """Infer batch size from the first non-None tensor."""
        for t in tensors:
            if t is not None:
                return t.shape[0]
        return 1

    def _get_device(self, *tensors) -> torch.device:
        """Infer device from the first non-None tensor."""
        for t in tensors:
            if t is not None:
                return t.device
        return torch.device("cpu")

    def get_model_summary(self) -> Dict[str, int]:
        """Get parameter counts for each component."""
        summary = {
            "text_encoder_total": sum(
                p.numel() for p in self.text_encoder.parameters()
            ),
            "text_encoder_trainable": sum(
                p.numel() for p in self.text_encoder.parameters() if p.requires_grad
            ),
            "audio_encoder_total": sum(
                p.numel() for p in self.audio_encoder.parameters()
            ),
            "audio_encoder_trainable": sum(
                p.numel() for p in self.audio_encoder.parameters() if p.requires_grad
            ),
            "video_encoder_total": sum(
                p.numel() for p in self.video_encoder.parameters()
            ),
            "video_encoder_trainable": sum(
                p.numel() for p in self.video_encoder.parameters() if p.requires_grad
            ),
            "fusion_total": sum(
                p.numel() for p in self.fusion.parameters()
            ),
            "fusion_trainable": sum(
                p.numel() for p in self.fusion.parameters() if p.requires_grad
            ),
        }

        summary["total_params"] = sum(p.numel() for p in self.parameters())
        summary["trainable_params"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        return summary


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FACTORY FUNCTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_model_from_config(config: dict) -> MultimodalEmotionModel:
    """
    Build a MultimodalEmotionModel from a config dictionary.
    
    Args:
        config: Configuration dict (loaded from config.yaml)
        
    Returns:
        Initialized MultimodalEmotionModel
    """
    model_config = config.get("model", {})

    model = MultimodalEmotionModel(
        text_model_name=model_config.get("text_encoder", "roberta-base"),
        audio_encoder_type=model_config.get("audio_encoder", "cnn1d"),
        audio_input_dim=134,  # MFCCs(40*3) + chroma(12) + ZCR(1) + RMS(1) = 134
        video_backbone=model_config.get("video_encoder", "resnet50"),
        video_temporal_agg=model_config.get("temporal_agg", "mean"),
        embedding_dim=model_config.get("embedding_dim", 256),
        hidden_dim=model_config.get("hidden_dim", 256),
        num_classes=model_config.get("num_classes", 7),
        fusion_type=model_config.get("fusion_type", "attention"),
        dropout=model_config.get("dropout", 0.3),
    )

    return model


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STANDALONE TEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    print("Testing MultimodalEmotionModel...")
    print("=" * 60)

    model = MultimodalEmotionModel(
        text_model_name="roberta-base",
        audio_encoder_type="cnn1d",
        video_backbone="resnet50",
        embedding_dim=256,
        num_classes=7,
        fusion_type="attention",
    )

    batch_size = 2

    # Simulated inputs
    text_ids = torch.randint(0, 50265, (batch_size, 128))
    text_mask = torch.ones(batch_size, 128, dtype=torch.long)
    audio = torch.randn(batch_size, 134, 94)
    video = torch.randn(batch_size, 15, 3, 224, 224)

    # Full multimodal forward pass
    print("\n[1] Full multimodal forward pass...")
    with torch.no_grad():
        logits = model(text_ids, text_mask, audio, video)
    print(f"  Logits shape: {logits.shape}")
    probs = torch.softmax(logits, dim=-1)
    print(f"  Predictions: {probs.argmax(dim=-1)}")

    # Text-only forward pass
    print("\n[2] Text-only forward pass...")
    with torch.no_grad():
        logits_text = model(text_input_ids=text_ids, text_attention_mask=text_mask)
    print(f"  Logits shape: {logits_text.shape}")

    # Audio-only forward pass
    print("\n[3] Audio-only forward pass...")
    with torch.no_grad():
        logits_audio = model(audio_features=audio)
    print(f"  Logits shape: {logits_audio.shape}")

    # Model summary
    print("\n[4] Model Summary:")
    summary = model.get_model_summary()
    for key, value in summary.items():
        print(f"  {key:<30s} {value:>12,}")

    print("\n  ✓ MultimodalEmotionModel tests passed!")
