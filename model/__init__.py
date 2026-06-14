"""
Model package for Multimodal Emotion Recognition.

Submodules:
  - text_encoder: RoBERTa-based text embedding
  - audio_encoder: CNN1D / wav2vec2 audio embedding
  - video_encoder: ResNet-50 / EfficientNet face frame embedding
  - fusion: Cross-modal attention fusion module
  - multimodal_emotion_model: Full multimodal pipeline
"""

from .text_encoder import TextEncoder
from .audio_encoder import AudioEncoder
from .video_encoder import VideoEncoder
from .fusion import FusionModule
from .multimodal_emotion_model import MultimodalEmotionModel

__all__ = [
    "TextEncoder",
    "AudioEncoder",
    "VideoEncoder",
    "FusionModule",
    "MultimodalEmotionModel",
]
