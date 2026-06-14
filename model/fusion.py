"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FUSION MODULE — Multimodal Emotion Recognition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Fuses embeddings from text, audio, and video encoders for emotion classification.

Two fusion strategies:
  1. Cross-Modal Attention (default):
     - Each modality attends to the others via multi-head attention
     - Captures inter-modal relationships (e.g., contradictions between
       what someone says vs. how they sound)
     - More expressive but computationally heavier
     
  2. Simple MLP:
     - Concatenate all embeddings and pass through MLP
     - Simpler but effective baseline

Final classifier: Linear(fusion_dim → hidden → num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CROSS-MODAL ATTENTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class CrossModalAttention(nn.Module):
    """
    Cross-modal attention mechanism for multimodal fusion.
    
    Each modality embedding attends to all other modality embeddings
    using scaled dot-product attention. This allows the model to learn
    which modalities are most informative for each sample.
    
    For example:
      - When someone says "I'm fine" (text=neutral) but sounds angry 
        (audio=angry), the attention should weight audio more heavily.
      - When someone has a clear smile (video=happy), facial cues 
        should reinforce text/audio signals.
    
    Architecture:
      Input: 3 modality embeddings of shape (B, D)
      Stack → (B, 3, D)
      Multi-head self-attention across the 3 modality tokens
      Output: attended features (B, 3, D) → flatten → (B, 3*D)
    
    Args:
        embedding_dim: Dimension of each modality embedding (256)
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout on attention weights (default: 0.1)
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        assert embedding_dim % num_heads == 0, \
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"

        self.head_dim = embedding_dim // num_heads

        # Query, Key, Value projections for each modality
        self.W_q = nn.Linear(embedding_dim, embedding_dim)
        self.W_k = nn.Linear(embedding_dim, embedding_dim)
        self.W_v = nn.Linear(embedding_dim, embedding_dim)

        # Output projection
        self.W_o = nn.Linear(embedding_dim, embedding_dim)

        # Layer norm and dropout
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

        # Modality-specific learnable embeddings
        # These help the model distinguish between text/audio/video tokens
        self.modality_embeddings = nn.Parameter(
            torch.randn(3, embedding_dim) * 0.02
        )

    def forward(
        self,
        text_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        video_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply cross-modal attention.
        
        Args:
            text_emb:  (batch, embedding_dim)
            audio_emb: (batch, embedding_dim)
            video_emb: (batch, embedding_dim)
            
        Returns:
            Fused representation (batch, 3 * embedding_dim)
        """
        batch_size = text_emb.shape[0]

        # Stack modalities: (B, 3, D)
        x = torch.stack([text_emb, audio_emb, video_emb], dim=1)

        # Add modality-specific embeddings
        x = x + self.modality_embeddings.unsqueeze(0)

        # Compute Q, K, V: (B, 3, D)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape for multi-head attention: (B, num_heads, 3, head_dim)
        Q = Q.reshape(batch_size, 3, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.reshape(batch_size, 3, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.reshape(batch_size, 3, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, H, 3, 3)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attended = torch.matmul(attn_weights, V)  # (B, H, 3, head_dim)

        # Reshape back: (B, 3, D)
        attended = attended.permute(0, 2, 1, 3).reshape(batch_size, 3, self.embedding_dim)

        # Output projection + residual connection
        attended = self.W_o(attended)
        x = self.layer_norm(x + attended)

        # Flatten: (B, 3*D)
        fused = x.reshape(batch_size, -1)

        return fused


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MLP FUSION (BASELINE)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MLPFusion(nn.Module):
    """
    Simple MLP fusion: concatenate + feedforward.
    
    Concatenates all modality embeddings and processes through 
    a feedforward network. Simple but effective baseline.
    
    Args:
        embedding_dim: Dimension of each modality embedding (256)
        num_modalities: Number of modalities (3)
        dropout: Dropout probability
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_modalities: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()

        input_dim = embedding_dim * num_modalities

        self.fusion_net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(input_dim),
        )

    def forward(
        self,
        text_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        video_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            text_emb:  (batch, embedding_dim)
            audio_emb: (batch, embedding_dim)
            video_emb: (batch, embedding_dim)
            
        Returns:
            Fused representation (batch, 3 * embedding_dim)
        """
        # Simple concatenation
        fused = torch.cat([text_emb, audio_emb, video_emb], dim=1)
        fused = self.fusion_net(fused)
        return fused


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FUSION MODULE WITH CLASSIFIER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class FusionModule(nn.Module):
    """
    Complete fusion + classification module.
    
    Fuses multimodal embeddings and classifies into emotion categories.
    
    Architecture:
      Fusion (Attention or MLP) → Linear(768 → 256) → ReLU → Dropout → Linear(256 → 7)
    
    Args:
        embedding_dim: Per-modality embedding dimension (256)
        hidden_dim: Hidden layer size (256)
        num_classes: Number of emotion classes (7)
        fusion_type: "attention" or "mlp"
        dropout: Dropout probability (0.3)
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        num_classes: int = 7,
        fusion_type: str = "attention",
        dropout: float = 0.3,
    ):
        super().__init__()

        self.fusion_type = fusion_type
        fusion_dim = embedding_dim * 3  # 768

        # Select fusion strategy
        if fusion_type == "attention":
            self.fusion = CrossModalAttention(
                embedding_dim=embedding_dim,
                num_heads=4,
                dropout=dropout * 0.33,
            )
        elif fusion_type == "mlp":
            self.fusion = MLPFusion(
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        text_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        video_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse modalities and classify emotion.
        
        Args:
            text_emb:  (batch, embedding_dim)
            audio_emb: (batch, embedding_dim)
            video_emb: (batch, embedding_dim)
            
        Returns:
            Logits (batch, num_classes)
        """
        # Fuse modalities
        fused = self.fusion(text_emb, audio_emb, video_emb)  # (B, 768)

        # Classify
        logits = self.classifier(fused)  # (B, num_classes)

        return logits

    def get_attention_weights(
        self,
        text_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        video_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get cross-modal attention weights for interpretability.
        Only available when fusion_type="attention".
        
        Returns:
            Attention weights (batch, num_heads, 3, 3) or None
        """
        if self.fusion_type != "attention":
            return None

        batch_size = text_emb.shape[0]
        x = torch.stack([text_emb, audio_emb, video_emb], dim=1)
        x = x + self.fusion.modality_embeddings.unsqueeze(0)

        Q = self.fusion.W_q(x).reshape(
            batch_size, 3, self.fusion.num_heads, self.fusion.head_dim
        ).permute(0, 2, 1, 3)
        K = self.fusion.W_k(x).reshape(
            batch_size, 3, self.fusion.num_heads, self.fusion.head_dim
        ).permute(0, 2, 1, 3)

        scale = math.sqrt(self.fusion.head_dim)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attn_weights = F.softmax(attn_scores, dim=-1)

        return attn_weights


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STANDALONE TEST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    batch_size = 4
    embedding_dim = 256

    text_emb = torch.randn(batch_size, embedding_dim)
    audio_emb = torch.randn(batch_size, embedding_dim)
    video_emb = torch.randn(batch_size, embedding_dim)

    # Test attention fusion
    print("Testing FusionModule (Cross-Modal Attention)...")
    fusion_attn = FusionModule(
        embedding_dim=256, hidden_dim=256,
        num_classes=7, fusion_type="attention",
    )
    logits = fusion_attn(text_emb, audio_emb, video_emb)
    print(f"  Output shape: {logits.shape}")

    attn_weights = fusion_attn.get_attention_weights(text_emb, audio_emb, video_emb)
    print(f"  Attention weights shape: {attn_weights.shape}")

    # Test MLP fusion
    print("\nTesting FusionModule (MLP)...")
    fusion_mlp = FusionModule(
        embedding_dim=256, hidden_dim=256,
        num_classes=7, fusion_type="mlp",
    )
    logits_mlp = fusion_mlp(text_emb, audio_emb, video_emb)
    print(f"  Output shape: {logits_mlp.shape}")

    total = sum(p.numel() for p in fusion_attn.parameters())
    print(f"\n  Attention fusion params: {total:,}")
    total_mlp = sum(p.numel() for p in fusion_mlp.parameters())
    print(f"  MLP fusion params:      {total_mlp:,}")
    print("  ✓ FusionModule tests passed!")
