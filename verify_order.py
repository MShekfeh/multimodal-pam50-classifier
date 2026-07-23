# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 14:35:19 2026

@author: marwa
"""

#The `sequence_embeddings.npy` matrix has 1059 rows.
#The expression matrix also has 1059 tumor samples after filtering.
#These must be in the same order or the model will train on mismatched pairs.

import numpy as np
import pandas as pd

# Load sample order from the promoter pipeline
pipeline_order = pd.read_csv('data/sample_order.csv', header=0).iloc[:,0].tolist()

# Reproduce the sample order from the expression matrix
# (exactly as load_and_prepare_data does it)
expr     = pd.read_csv('data/TCGA-BRCA-expression.csv', index_col=0)
clinical = pd.read_csv('data/TCGA-BRCA-clinical.csv', index_col=0)

pam50_col = [c for c in clinical.columns
             if 'pam50' in c.lower() or 'subtype' in c.lower()][0]
labels = clinical[pam50_col]

expr.index   = expr.index.str[:12]
labels.index = labels.index.str[:12]

common     = expr.index.intersection(labels.index)
expr       = expr.loc[common]
labels     = labels.loc[common]
tumor_mask = labels.isin(['LumA', 'LumB', 'Her2', 'Basal'])
expr       = expr[tumor_mask]
train_order = expr.index.tolist()

# Check alignment
pipeline_order_12 = [s[:12] for s in pipeline_order]
matches = sum(p == t for p, t in zip(pipeline_order_12, train_order))
print(f'Samples in pipeline order: {len(pipeline_order)}')
print(f'Samples in training order: {len(train_order)}')
print(f'Matching: {matches} / {len(train_order)}')

if matches == len(train_order):
    print('✓ Orders match — safe to proceed')
else:
    print('✗ ORDER MISMATCH — must reindex before training')
