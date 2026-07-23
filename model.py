# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 19:50:47 2026

@author: marwa
"""
# ─────────────────────────────────────────────────────────────────────────────
# Multi-modal fusion model: frozen DNABERT-2 + MLP expression + cross-attention
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

class ExpressionEncoder(nn.Module):
    """
    MLP encoder for RNA-seq expression vectors.

    Maps: (batch, n_genes) → (batch, hidden_dim)

    This is a 3-layer MLP with batch normalization and dropout.
    Batch norm stabilizes training when input features have very different scales
    (gene expression values range from 0 to ~15 in log space, but some genes
    are much noisier than others).
    """

    def __init__(self, n_genes: int = 1000, hidden_dim: int = 256):
        super().__init__()

        self.encoder = nn.Sequential(
            # Layer 1: n_genes → 512
            nn.Linear(n_genes, 512),
            nn.BatchNorm1d(512),   # normalize each feature across the batch
            nn.ReLU(),
            nn.Dropout(0.5),       # randomly zero 50% of activations during training
                                   # prevents overfitting — essential with ~1000 TCGA samples

            # Layer 2: 512 → 256
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),

            # Layer 3: 256 → 256 (same dimension — refining the representation)
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: expression vector, shape (batch, n_genes)
        Returns:
            embedding, shape (batch, 256)
        """
        return self.encoder(x)


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion: expression queries sequence.

    The expression embedding asks: 'given what I see in RNA-seq,
    which parts of the sequence context matter most?'

    Equation: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    where Q = expression embedding (what we're asking about)
          K = sequence embedding (what's being indexed)
          V = sequence embedding (what's being retrieved)

    Uses multi-head attention with 4 heads:
    Instead of one attention over the full 256 dims, we run 4 parallel attentions
    each over 64 dims, then concatenate. Each head learns to attend to a
    different aspect of the sequence-expression relationship.
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 4):
        super().__init__()

        # Project both embeddings to the same dimension for attention
        # DNABERT-2 outputs 768-dim; we project down to hidden_dim for efficiency
        self.seq_projection = nn.Linear(768, hidden_dim)

        # nn.MultiheadAttention implements multi-head attention
        # batch_first=True means input shape is (batch, seq_len, dim)
        # not (seq_len, batch, dim) — the older PyTorch convention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )

        # Layer norm stabilizes the output of attention
        # (same as in transformer blocks in DNABERT-2 itself)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # Feed-forward network after attention — standard transformer pattern
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self,
        expr_embedding: torch.Tensor,   # shape: (batch, 256) — from ExpressionEncoder
        seq_embedding: torch.Tensor,    # shape: (batch, 768) — from frozen DNABERT-2
    ) -> torch.Tensor:
        """
        Returns:
            fused: shape (batch, 256)
        """
        # Project sequence embedding from 768 to 256
        seq_proj = self.seq_projection(seq_embedding)  # (batch, 256)

        # MultiheadAttention expects shape (batch, sequence_length, embed_dim)
        # We have single vectors, so sequence_length = 1
        # Unsqueeze adds a dimension: (batch, 256) → (batch, 1, 256)
        query = expr_embedding.unsqueeze(1)  # (batch, 1, 256) — expression asks questions
        key = seq_proj.unsqueeze(1)          # (batch, 1, 256) — sequence provides keys
        value = seq_proj.unsqueeze(1)        # (batch, 1, 256) — sequence provides values

        # attn_output shape: (batch, 1, 256)
        # attn_weights shape: (batch, 1, 1) — attention over a single position
        attn_output, attn_weights = self.attention(query, key, value)

        # Remove the sequence_length dimension we added: (batch, 1, 256) → (batch, 256)
        attn_output = attn_output.squeeze(1)

        # Residual connection + layer norm: add back the original expression embedding
        # This is standard in transformers — helps gradients flow during training
        fused = self.layer_norm(attn_output + expr_embedding)

        # Feed-forward refinement + another residual
        fused = self.layer_norm(fused + self.ffn(fused))

        return fused  # (batch, 256)


class MultiModalPAM50Classifier(nn.Module):
    """
    Full multi-modal model for PAM50 subtype classification.

    Architecture:
        Sequence branch: frozen DNABERT-2 (called externally) → 768-dim
        Expression branch: ExpressionEncoder → 256-dim
        Fusion: CrossAttentionFusion → 256-dim
        Classifier: 256 → 128 → 4 classes
    """

    def __init__(self, n_genes: int = 1000, hidden_dim: int = 256, num_heads: int = 4):
        super().__init__()

        self.expression_encoder = ExpressionEncoder(n_genes=n_genes, hidden_dim=hidden_dim)
        self.fusion = CrossAttentionFusion(hidden_dim=hidden_dim, num_heads=num_heads)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 4),  # 4 PAM50 subtypes
        )

    def forward(
        self,
        expression: torch.Tensor,      # (batch, n_genes)
        sequence_embedding: torch.Tensor,  # (batch, 768) — precomputed DNABERT-2 CLS tokens
    ) -> Dict[str, torch.Tensor]:
        """
        Returns a dictionary with logits and intermediate representations.
        Returning the intermediate reps is important for later UMAP visualization
        and SHAP analysis — you want to be able to extract the fused embedding.
        """
        # Encode expression
        expr_encoded = self.expression_encoder(expression)   # (batch, 256)

        # Fuse via cross-attention
        # Note: sequence_embedding comes in as 768-dim from the frozen DNABERT-2
        # The fusion layer handles the 768→256 projection internally
        fused = self.fusion(expr_encoded, sequence_embedding)  # (batch, 256)

        # Classify
        logits = self.classifier(fused)  # (batch, 4)

        return {
            'logits': logits,
            'fused_embedding': fused,    # for UMAP visualization
            'expr_embedding': expr_encoded,  # for ablation study
        }