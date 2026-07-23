# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 13:27:41 2026

@author: marwa
"""
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
import umap
import matplotlib.pyplot as plt

from model import MultiModalPAM50Classifier
from data import BRCAMultiModalDataset

# ── Rebuild the exact Run C data (real expression + real sequence) ──────────
# Mirrors load_and_prepare_data() with run_mode == "C" — no zeroing, no shuffling.

expr = pd.read_csv("data/TCGA-BRCA-expression.csv", index_col=0)
clinical = pd.read_csv("data/TCGA-BRCA-clinical.csv", index_col=0)

pam50_col = [c for c in clinical.columns
             if 'pam50' in c.lower() or 'subtype' in c.lower()][0]
labels = clinical[pam50_col]

expr.index   = expr.index.str[:12]
labels.index = labels.index.str[:12]
common = expr.index.intersection(labels.index)
expr   = expr.loc[common]
labels = labels.loc[common]

tumor_subtypes = ['LumA', 'LumB', 'Her2', 'Basal']
mask = labels.isin(tumor_subtypes)
expr   = expr[mask]
labels = labels[mask]

n_genes = 1000
gene_var  = expr.var(axis=0)
top_genes = gene_var.nlargest(n_genes).index
expr_mat  = expr[top_genes].values.astype(np.float32)

encoder = LabelEncoder()
y = encoder.fit_transform(labels)
class_names = encoder.classes_.tolist()
print(f"Class mapping: {dict(zip(class_names, range(len(class_names))))}")

seq_emb = np.load('data/sequence_embeddings.npy').astype(np.float32)
assert seq_emb.shape[0] == len(y), "Row mismatch — re-check Step 1 alignment."

dataset = BRCAMultiModalDataset(expr_mat, seq_emb, y)

# shuffle=False is essential here — we need embedding rows in the same order
# as the labels we append below, or points get colored with the wrong class.
full_loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

# ── Build model and load the Run C checkpoint ────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = MultiModalPAM50Classifier(
    n_genes=n_genes,
    hidden_dim=256,
    num_heads=4,
).to(device)

model.load_state_dict(torch.load('best_model_runC.pt', map_location=device))
model.eval()

# ── Extract fused embeddings for every sample ─────────────────────────────────
all_fused, all_labels = [], []

with torch.no_grad():
    for batch in full_loader:
        expression = batch['expression'].to(device)
        sequence   = batch['sequence'].to(device)
        outputs = model(expression, sequence)
        all_fused.append(outputs['fused_embedding'].cpu().numpy())
        all_labels.append(batch['label'].numpy())

fused  = np.concatenate(all_fused)
labels_arr = np.concatenate(all_labels)
print(f"Fused embedding matrix shape: {fused.shape}")

# ── UMAP + plot ────────────────────────────────────────────────────────────
reducer   = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
embedding = reducer.fit_transform(fused)

fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
for i, name in enumerate(class_names):
    m = labels_arr == i
    ax.scatter(embedding[m, 0], embedding[m, 1],
               c=colors[i], label=name, alpha=0.7, s=20)
ax.legend()
ax.set_title('UMAP of Run C fused embeddings — PAM50 subtypes')
plt.savefig('figures/umap_fused_embeddings.png', dpi=150, bbox_inches='tight')
print("Saved figures/umap_fused_embeddings.png")