# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 19:49:38 2026

@author: marwa
"""
# ──────────────────────────────────────────────────────────────────────────
# Data loading for TCGA BRCA multi-modal classifier
# ─────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Dict

# ── STEP 1: Load expression data ─────────────────────────────────────────────
# We use the TCGA BRCA RNA-seq gene expression data (RSEM log2 TPM).
# Download from: https://xenabrowser.net/datapages/
# File: TCGA-BRCA.htseq_fpkm-uq.tsv (genes × samples)

def load_expression_data(expr_path: str, clinical_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load and preprocess TCGA BRCA RNA-seq expression data.

    Returns:
        expr_filtered: DataFrame of shape (n_samples, n_genes)
            samples are rows, genes are columns, values are log2(TPM+1)
        labels: Series of PAM50 subtype labels per sample
    """
    # Load expression matrix — UCSC Xena format is genes × samples
    expr = pd.read_csv(expr_path, sep='\t', index_col=0)
    expr = expr.T  # transpose to samples × genes

    # Load clinical data with PAM50 labels
    clinical = pd.read_csv(clinical_path, sep='\t', index_col=0)

    # PAM50 labels are in the 'PAM50Call_RNAseq' column in TCGA clinical files
    # Keep only samples that have both expression data and PAM50 labels
    common_samples = expr.index.intersection(clinical.index)
    expr = expr.loc[common_samples]
    labels = clinical.loc[common_samples, 'PAM50Call_RNAseq']

    # Drop samples with missing PAM50 labels
    valid_mask = labels.notna()
    expr = expr[valid_mask]
    labels = labels[valid_mask]

    # Feature selection: keep top 1000 most variable genes
    # This reduces noise and makes training faster
    # np.var computes variance across samples for each gene
    gene_variances = np.var(expr.values, axis=0)
    top_1000_idx = np.argsort(gene_variances)[-1000:]  # indices of top 1000
    expr_filtered = expr.iloc[:, top_1000_idx]

    return expr_filtered, labels


# ── STEP 2: Encode PAM50 labels as integers ───────────────────────────────────
# PyTorch CrossEntropyLoss expects integer class indices (0, 1, 2, 3)
# not strings like 'LumA', 'LumB', 'Her2', 'Basal'

def encode_labels(labels: pd.Series) -> Tuple[np.ndarray, LabelEncoder]:
    """
    Convert PAM50 string labels to integer class indices.

    Returns:
        encoded: numpy array of integers (0=Basal, 1=Her2, 2=LumA, 3=LumB)
            (LabelEncoder sorts alphabetically)
        encoder: fitted LabelEncoder (needed to decode predictions later)
    """
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    print(f"Class mapping: {dict(zip(encoder.classes_, range(len(encoder.classes_))))}")
    return encoded, encoder


# ── STEP 3: PyTorch Dataset class ────────────────────────────────────────────
# A Dataset must implement __len__ and __getitem__
# __getitem__ returns one (input, label) pair for a given index

class BRCAMultiModalDataset(Dataset):
    """
    Dataset returning paired (sequence_embedding, expression_vector, label).

    For now, sequence_embedding is a precomputed 768-dim DNABERT-2 CLS token.
    We'll add the live DNABERT-2 encoding in a later step once we verify the
    architecture works with precomputed embeddings first.
    """

    def __init__(
        self,
        expression_matrix: np.ndarray,    # shape: (n_samples, 1000)
        sequence_embeddings: np.ndarray,   # shape: (n_samples, 768)
        labels: np.ndarray,                # shape: (n_samples,) integers
    ):
        # Store as float32 tensors — PyTorch's default precision
        # Float64 (Python default) wastes memory and is slower on GPU
        self.expression = torch.tensor(expression_matrix, dtype=torch.float32)
        self.sequences = torch.tensor(sequence_embeddings, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)  # long = int64, required for CrossEntropyLoss

    def __len__(self) -> int:
        # Called internally by DataLoader to know dataset size
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Returns a dictionary — cleaner than a tuple when you have 3+ inputs
        return {
            'expression': self.expression[idx],   # shape: (1000,)
            'sequence': self.sequences[idx],       # shape: (768,)
            'label': self.labels[idx],             # scalar
        }