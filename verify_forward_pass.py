# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 19:51:32 2026

@author: marwa
"""
# ─────────────────────────────────────────────────────────────────────────────
# Run this first. If it prints "Forward pass verified" with the right shapes,
# the architecture is correct. Only then load real data.
# ─────────────────────────────────────────────────────────────────────────────

import torch
from model import MultiModalPAM50Classifier

def verify_forward_pass():
    """
    Test the model with random tensors to confirm shapes are correct.
    This catches shape errors before you spend time loading real data.
    """
    batch_size = 8
    n_genes = 1000

    # Create random tensors mimicking real data shapes
    fake_expression = torch.randn(batch_size, n_genes)
    fake_sequence_embedding = torch.randn(batch_size, 768)  # DNABERT-2 output size

    # Initialize model
    model = MultiModalPAM50Classifier(n_genes=n_genes, hidden_dim=256, num_heads=4)

    # Set to eval mode for the forward pass check
    # (BatchNorm behaves differently in train vs eval — in eval it uses running stats)
    model.eval()

    with torch.no_grad():  # no_grad disables gradient tracking — faster for inference
        outputs = model(fake_expression, fake_sequence_embedding)

    # Check output shapes
    print("=== Forward pass verification ===")
    print(f"Input expression shape:     {fake_expression.shape}")
    print(f"Input sequence emb shape:   {fake_sequence_embedding.shape}")
    print(f"Logits shape:               {outputs['logits'].shape}")
    print(f"Fused embedding shape:      {outputs['fused_embedding'].shape}")
    print(f"Expression embedding shape: {outputs['expr_embedding'].shape}")

    # Expected shapes
    assert outputs['logits'].shape == (batch_size, 4), \
        f"Expected (8, 4) logits, got {outputs['logits'].shape}"
    assert outputs['fused_embedding'].shape == (batch_size, 256), \
        f"Expected (8, 256) fused embedding, got {outputs['fused_embedding'].shape}"

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("\n✓ Forward pass verified — architecture is correct")

if __name__ == '__main__':
    verify_forward_pass()