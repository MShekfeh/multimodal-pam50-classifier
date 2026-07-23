# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 19:41:11 2026

@author: marwa
"""

from build_promoter_embeddings import *
from pathlib import Path
import numpy as np
import pandas as pd
import torch

device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = Path('data')

selected_genes = pd.read_csv(DATA_DIR / 'selected_genes.csv', header=0).iloc[:,0].tolist()
tss_df         = pd.read_csv(DATA_DIR / 'tss_coordinates.csv')

# Sequence extraction (fast — ~30 seconds)
from pyfaidx import Fasta
genome    = Fasta('data/hg38.fa')
sequences = extract_promoter_sequences(tss_df, genome)
print(f'First key in sequences: {list(sequences.keys())[0]}')
print(f'First item in selected_genes: {selected_genes[0]}')
print(f'Key formats match: {list(sequences.keys())[0] in selected_genes}')

# DNABERT-2 inference (slow — skip if gene_embeddings.npy already exists)
import os
if os.path.exists(DATA_DIR / 'gene_embeddings.npy'):
    print('\nLoading cached gene embeddings...')
    gene_embeddings = np.load(
        DATA_DIR / 'gene_embeddings.npy', allow_pickle=True
    ).item()
    print(f'Loaded {len(gene_embeddings)} embeddings')
    print(f'First key in gene_embeddings: {list(gene_embeddings.keys())[0]}')
else:
    gene_embeddings = compute_dnabert2_embeddings(sequences, device)
    np.save(DATA_DIR / 'gene_embeddings.npy', gene_embeddings)

# Per-sample matrix
sample_embeddings, sample_ids = build_sample_embeddings(
    expr_path       = 'data/TCGA-BRCA-expression.csv',
    clinical_path   = 'data/TCGA-BRCA-clinical.csv',
    gene_embeddings = gene_embeddings,
    selected_genes  = selected_genes,
)

np.save(DATA_DIR / 'sequence_embeddings.npy', sample_embeddings)
pd.Series(sample_ids).to_csv(DATA_DIR / 'sample_order.csv', index=False)

print(f'\n✓ Complete.')
print(f'  sequence_embeddings.npy  shape={sample_embeddings.shape}')
print(f'  sample_order.csv         {len(sample_ids)} samples')
