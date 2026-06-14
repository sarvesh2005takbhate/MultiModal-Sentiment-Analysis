"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TEXT ENCODER — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Encodes text (dialogue/utterances) using a pretrained RoBERTa model.

Architecture:
  1. Pretrained RoBERTa-base (125M params) from HuggingFace
  2. Extract [CLS] token embedding (768-dim)
  3. Linear projection: 768 → embedding_dim (256)
  4. LayerNorm + Dropout for regularization

The [CLS] token in RoBERTa captures the global sentence-level representation,
which is well-suited for classification tasks like emotion detection from text.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class TextEncoder(nn.Module):
    """
    Text encoder using pretrained RoBERTa.
    
    Takes tokenized text (input_ids + attention_mask) and produces
    a fixed-size embedding vector for each utterance.
    
    Args:
        model_name: HuggingFace model identifier (default: "roberta-base")
        embedding_dim: Output embedding dimension (default: 256)
        dropout: Dropout probability (default: 0.3)
        freeze_layers: Number of transformer layers to freeze (default: 8)
            Freezing early layers preserves general language understanding
            while allowing later layers to adapt to emotion-specific features.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        embedding_dim: int = 256,
        dropout: float = 0.3,
        freeze_layers: int = 8,
    ):
        super().__init__()

        self.model_name = model_name
        self.embedding_dim = embedding_dim

        # Load pretrained RoBERTa
        self.config = AutoConfig.from_pretrained(model_name)
        self.roberta = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.config.hidden_size  # 768 for roberta-base

        # Freeze early layers for efficient fine-tuning
        # Freezing embeddings
        for param in self.roberta.embeddings.parameters():
            param.requires_grad = False

        # Freeze specified number of encoder layers
        if hasattr(self.roberta, "encoder"):
            for i, layer in enumerate(self.roberta.encoder.layer):
                if i < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        # Projection head: [CLS] embedding → target dimension
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through the text encoder.
        
        Args:
            input_ids: Token IDs (batch_size, max_length)
            attention_mask: Attention mask (batch_size, max_length)
            
        Returns:
            Text embedding (batch_size, embedding_dim)
        """
        # Get RoBERTa outputs
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        # Extract [CLS] token representation (first token)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # (B, 768)

        # Project to target dimension
        text_embedding = self.projection(cls_embedding)  # (B, embedding_dim)

        return text_embedding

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
    print("Testing TextEncoder...")

    encoder = TextEncoder(
        model_name="roberta-base",
        embedding_dim=256,
        dropout=0.3,
        freeze_layers=8,
    )

    # Simulated tokenized input
    batch_size = 4
    max_length = 128
    input_ids = torch.randint(0, 50265, (batch_size, max_length))
    attention_mask = torch.ones(batch_size, max_length, dtype=torch.long)

    with torch.no_grad():
        output = encoder(input_ids, attention_mask)

    print(f"  Input shape:  ({batch_size}, {max_length})")
    print(f"  Output shape: {output.shape}")
    print(f"  Total params:     {encoder.get_num_total_params():,}")
    print(f"  Trainable params: {encoder.get_num_trainable_params():,}")
    print("  ✓ TextEncoder test passed!")
