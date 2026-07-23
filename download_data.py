# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 20:05:18 2026

@author: marwa
"""
import xenaPython as xena
import pandas as pd
import numpy as np

host = "https://gdc.xenahubs.net"

# ── Expression data ───────────────────────────────────────────────────────────
print("Fetching sample list...")
dataset_expr = "TCGA-BRCA.htseq_counts.tsv"
samples = xena.dataset_samples(host, dataset_expr, None)
print(f"Found {len(samples)} samples")

# Fetch top variable genes — we'll get all genes then select top 1000
print("Fetching gene list...")
genes = xena.dataset_field(host, dataset_expr)
print(f"Found {len(genes)} genes — fetching expression values (this takes 2–3 min)...")

# Fetch in chunks to avoid timeout
chunk_size = 2000
all_data = {}
for i in range(0, min(len(genes), 20000), chunk_size):
    gene_chunk = genes[i:i+chunk_size]
    values = xena.dataset_fetch(host, dataset_expr, samples, gene_chunk)
    for gene, vals in zip(gene_chunk, values):
        all_data[gene] = vals
    print(f"  Fetched {min(i+chunk_size, 20000)}/{min(len(genes), 20000)} genes")

expr_df = pd.DataFrame(all_data, index=samples)
expr_df = np.log2(expr_df + 1)   # log2 normalize
expr_df.to_csv("data/TCGA-BRCA-expression.csv")
print("Expression saved.")

# ── Clinical / PAM50 labels ───────────────────────────────────────────────────
print("Fetching clinical data...")
dataset_clin = "TCGA-BRCA.GDC_phenotype.tsv"
fields = xena.dataset_field(host, dataset_clin)
clin_values = xena.dataset_fetch(host, dataset_clin, samples, fields)
clin_df = pd.DataFrame(dict(zip(fields, clin_values)), index=samples)
clin_df.to_csv("data/TCGA-BRCA-clinical.csv")
print("Clinical saved.")
print("Done.")