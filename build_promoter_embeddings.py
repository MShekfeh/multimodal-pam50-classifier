# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 10:50:06 2026

@author: marwa
"""


# ─────────────────────────────────────────────────────────────────────────────
# Builds real DNABERT-2 promoter embeddings for the top 1000 variable genes.
# Output: data/sequence_embeddings.npy — shape (n_samples, 768)
#         Drop-in replacement for the random placeholder in train.py
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import torch
import os
import time
from pathlib import Path
from pyfaidx import Fasta
from transformers import AutoTokenizer, AutoModel

# ── Configuration ─────────────────────────────────────────────────────────────
PROMOTER_UPSTREAM   = 2000      # bp upstream of TSS to extract
PROMOTER_DOWNSTREAM = 200       # bp downstream of TSS (captures core promoter)
SEQ_LENGTH          = 200       # what DNABERT-2 was fine-tuned on in Project 2
BATCH_SIZE          = 16        # sequences per DNABERT-2 forward pass
GENOME_FASTA        = "data/hg38.fa"   # path to reference genome (downloaded below)
MODEL_NAME          = "zhihan1996/DNABERT-2-117M"
DATA_DIR            = Path("data")

# ── Step 1: Load expression data and recover selected genes ───────────────────
def get_selected_genes(expr_path: str, n_genes: int = 1000) -> list:
    print("Loading expression matrix to recover selected genes...")
    expr = pd.read_csv(expr_path, index_col=0)

    gene_var  = expr.var(axis=0)
    top_genes = gene_var.nlargest(n_genes).index.tolist()
    print(f"  Selected {len(top_genes)} genes")
    print(f"  First 5: {top_genes[:5]}")

    # Detect ID format
    if top_genes[0].startswith('ENSG'):
        print(f"  ID format: Ensembl gene IDs with version suffix")
        print(f"  Will strip version before querying BioMart")
    else:
        print(f"  ID format: gene symbols (HGNC)")

    pd.Series(top_genes).to_csv(DATA_DIR / "selected_genes.csv", index=False)
    print(f"  Saved to data/selected_genes.csv")
    return top_genes

# ── Step 2: Fetch TSS coordinates from Ensembl via BioMart ───────────────────
import requests
import time

def fetch_tss_coordinates(gene_names: list) -> pd.DataFrame:
    """
    Query Ensembl REST API directly for TSS coordinates.
    More reliable than pybiomart for batch gene queries.
    """
    print("\nQuerying Ensembl REST API for TSS coordinates...")

    # Strip version suffixes: 'ENSG00000166509.12' → 'ENSG00000166509'
    clean_ids = [g.split('.')[0] for g in gene_names]
    id_map    = {clean: orig for clean, orig in zip(clean_ids, gene_names)}

    BASE_URL = "https://rest.ensembl.org/lookup/id"
    HEADERS  = {"Content-Type": "application/json", "Accept": "application/json"}

    records  = []
    failures = 0

    # Ensembl REST allows max 1000 IDs per POST request
    # We batch in chunks of 200 to be safe
    chunk_size = 200
    chunks = [clean_ids[i:i+chunk_size]
              for i in range(0, len(clean_ids), chunk_size)]

    for chunk_num, chunk in enumerate(chunks):
        print(f"  Querying chunk {chunk_num+1}/{len(chunks)} "
              f"({len(chunk)} genes)...")

        payload = {"ids": chunk}

        try:
            response = requests.post(
                BASE_URL,
                headers = HEADERS,
                json    = payload,
                timeout = 60,
            )

            if response.status_code != 200:
                print(f"  Warning: HTTP {response.status_code} for chunk {chunk_num+1}")
                failures += len(chunk)
                continue

            data = response.json()

            for ensembl_id, info in data.items():
                if info is None:
                    failures += 1
                    continue

                chrom  = info.get('seq_region_name', '')
                start  = info.get('start', None)
                end    = info.get('end',   None)
                strand = info.get('strand', None)
                symbol = info.get('display_name', ensembl_id)

                # Keep only standard chromosomes
                standard = [str(i) for i in range(1, 23)] + ['X', 'Y']
                if chrom not in standard:
                    failures += 1
                    continue

                # TSS = start for forward strand, end for reverse strand
                # Ensembl start/end are always low→high regardless of strand
                if strand == 1:
                    tss = start
                else:
                    tss = end

                records.append({
                    'ensembl_id':  ensembl_id,
                    'original_id': id_map.get(ensembl_id, ensembl_id),
                    'gene_name':   symbol,
                    'chromosome':  chrom,
                    'tss':         tss,
                    'strand':      strand,
                })

        except requests.exceptions.Timeout:
            print(f"  Timeout on chunk {chunk_num+1} — skipping")
            failures += len(chunk)

        except Exception as e:
            print(f"  Error on chunk {chunk_num+1}: {e}")
            failures += len(chunk)

        # Be polite to Ensembl — max 15 requests/sec for REST API
        time.sleep(0.1)

    result = pd.DataFrame(records)
    print(f"  Retrieved coordinates for {len(result)} genes")
    print(f"  Failed/skipped: {failures}")
    if len(result) > 0:
        print(f"  Sample output:\n{result.head()}")

    return result
# ── Step 3: Download reference genome (hg38) ──────────────────────────────────
def download_genome_if_needed():
    """
    Download hg38 reference genome if not already present.
    File is ~3GB compressed, ~10GB uncompressed.
    Only needs to happen once.
    """
    if os.path.exists(GENOME_FASTA):
        print(f"\nGenome already downloaded: {GENOME_FASTA}")
        return

    print("\nDownloading hg38 reference genome (~3GB — runs once, takes 10–20 min)...")
    print("  Source: UCSC Genome Browser")

    os.makedirs(DATA_DIR, exist_ok=True)

    # Download and decompress
    os.system(
        "wget -q --show-progress "
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz "
        f"-O {GENOME_FASTA}.gz"
    )
    print("  Decompressing...")
    os.system(f"gunzip {GENOME_FASTA}.gz")

    # Build pyfaidx index for random access
    print("  Building index...")
    os.system(f"samtools faidx {GENOME_FASTA}")

    print(f"  Genome ready: {GENOME_FASTA}")


# ── Step 4: Extract promoter sequences ───────────────────────────────────────
def extract_promoter_sequences(
    tss_df: pd.DataFrame,
    genome: Fasta,
) -> dict:
    """
    Extract promoter sequences keyed by original versioned Ensembl ID
    (e.g. 'ENSG00000166509.12') so keys match the selected_genes list.
    """
    complement = str.maketrans('ACGTacgt', 'TGCAtgca')
    sequences  = {}
    skipped    = 0

    for _, row in tss_df.iterrows():
        # Use original_id as key — matches the versioned IDs in selected_genes
        key    = row['original_id']          # e.g. 'ENSG00000166509.12'
        chrom  = f"chr{row['chromosome']}"
        tss    = int(row['tss'])
        strand = int(row['strand'])

        if strand == 1:
            start = max(1, tss - PROMOTER_UPSTREAM)
            end   = tss + PROMOTER_DOWNSTREAM
        else:
            start = max(1, tss - PROMOTER_DOWNSTREAM)
            end   = tss + PROMOTER_UPSTREAM

        try:
            seq = str(genome[chrom][start-1:end]).upper()

            if strand == -1:
                seq = seq.translate(complement)[::-1]

            n_fraction = seq.count('N') / len(seq)
            if n_fraction > 0.1:
                skipped += 1
                continue

            sequences[key] = seq

        except (KeyError, ValueError):
            skipped += 1

    print(f"  Extracted sequences for {len(sequences)} genes ({skipped} skipped)")
    return sequences
# ── Step 5: Run DNABERT-2 inference ──────────────────────────────────────────
def compute_dnabert2_embeddings(
    sequences: dict,
    device: torch.device,
) -> dict:
    """
    Run frozen DNABERT-2 on each promoter sequence.
    Extracts the CLS token (position 0) as the sequence embedding.

    Returns dict: gene_name → 768-dim numpy array
    """
    print(f"\nLoading DNABERT-2 ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model     = AutoModel.from_pretrained(MODEL_NAME,     trust_remote_code=True)
    model     = model.to(device)
    model.eval()    # freeze batch norm, disable dropout
    print(f"  Model loaded on {device}")

    gene_names = list(sequences.keys())
    seq_list   = list(sequences.values())

    # Truncate sequences to SEQ_LENGTH
    # DNABERT-2 handles variable length but we keep 200bp for consistency
    # with Project 2 — same window the CNN and DNABERT-2 were fine-tuned on
    seq_list = [s[:SEQ_LENGTH] for s in seq_list]

    embeddings = {}
    n_batches  = (len(seq_list) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"  Running inference on {len(seq_list)} sequences "
          f"({n_batches} batches of {BATCH_SIZE})...")

    for i in range(0, len(seq_list), BATCH_SIZE):
        batch_genes = gene_names[i:i+BATCH_SIZE]
        batch_seqs  = seq_list[i:i+BATCH_SIZE]

        # Tokenize — DNABERT-2 uses k-mer tokenization internally
        inputs = tokenizer(
            batch_seqs,
            return_tensors  = "pt",
            padding         = True,    # pad to longest in batch
            truncation      = True,
            max_length      = 512,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # outputs.last_hidden_state shape: (batch, seq_len, 768)
        # Position 0 = CLS token = summary of the whole sequence
        cls_embeddings = outputs[0][:, 0, :]  # outputs[0] = last hidden state, shape (batch, seq_len, 768)
        cls_embeddings = cls_embeddings.cpu().numpy()

        for gene, emb in zip(batch_genes, cls_embeddings):
            embeddings[gene] = emb

        if (i // BATCH_SIZE + 1) % 10 == 0:
            print(f"    Batch {i//BATCH_SIZE + 1}/{n_batches}")

    print(f"  Done. Embeddings computed for {len(embeddings)} genes.")
    return embeddings


# ── Step 6: Build per-sample embedding matrix ─────────────────────────────────
def build_sample_embeddings(
    expr_path:        str,
    clinical_path:    str,
    gene_embeddings:  dict,
    selected_genes:   list,
) -> np.ndarray:
    """
    For each tumor sample, compute its sequence embedding as an
    expression-weighted average of its genes' promoter embeddings.

    Logic:
        For sample s with expression vector e (1000 genes):
            seq_emb[s] = sum(e[g] * emb[g] for g in genes if g in emb)
                         / sum(e[g] for g in genes if g in emb)

    This means: genes that are highly expressed in this sample contribute
    more to the sequence embedding. The embedding reflects which promoter
    sequences are most active in this tumor.

    Returns array of shape (n_samples, 768) in the same sample order
    as the expression matrix after filtering.
    """
    print("\nBuilding per-sample sequence embeddings...")

    # Reload and filter expression exactly as in train.py
    expr     = pd.read_csv(expr_path, index_col=0)
    clinical = pd.read_csv(clinical_path, index_col=0)

    pam50_col = [c for c in clinical.columns
                 if 'pam50' in c.lower() or 'subtype' in c.lower()][0]
    labels = clinical[pam50_col]

    expr.index   = expr.index.str[:12]
    labels.index = labels.index.str[:12]

    common = expr.index.intersection(labels.index)
    expr   = expr.loc[common]
    labels = labels.loc[common]

    tumor_mask = labels.isin(['LumA', 'LumB', 'Her2', 'Basal'])
    expr       = expr[tumor_mask]

    # Use only the selected genes in the same order as training
    available_genes = [g for g in selected_genes if g in gene_embeddings
                       and g in expr.columns]
    print(f"  Genes with both expression and embedding: {len(available_genes)}"
          f" / {len(selected_genes)}")

    expr_sub   = expr[available_genes].values.astype(np.float32)  # (n_samples, n_avail)
    emb_matrix = np.stack(
        [gene_embeddings[g] for g in available_genes]
    )  # (n_avail, 768)

    # Expression-weighted average: (n_samples, n_avail) × (n_avail, 768)
    # Each sample gets a weighted sum of gene embeddings
    weights      = expr_sub                              # (n_samples, n_avail)
    weight_sums  = weights.sum(axis=1, keepdims=True)   # (n_samples, 1)
    weight_sums  = np.clip(weight_sums, 1e-8, None)     # avoid divide by zero

    sample_embeddings = (weights @ emb_matrix) / weight_sums  # (n_samples, 768)

    print(f"  Sample embedding matrix shape: {sample_embeddings.shape}")
    print(f"  Expected: ({len(expr)}, 768)")

    return sample_embeddings, expr.index.tolist()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Step 1: Get selected genes
    selected_genes = get_selected_genes("data/TCGA-BRCA-expression.csv")

    # Step 2: Fetch TSS coordinates from Ensembl
    tss_df = fetch_tss_coordinates(selected_genes)
    tss_df.to_csv(DATA_DIR / "tss_coordinates.csv", index=False)

    # Step 3: Download genome if needed
    download_genome_if_needed()

    # Step 4: Extract promoter sequences
    print("\nExtracting promoter sequences from hg38...")
    genome    = Fasta(GENOME_FASTA)
    sequences = extract_promoter_sequences(tss_df, genome)

    # Save sequences for inspection
    pd.DataFrame(
        {'gene': list(sequences.keys()), 'sequence': list(sequences.values())}
    ).to_csv(DATA_DIR / "promoter_sequences.csv", index=False)
    print(f"  Saved to data/promoter_sequences.csv")

    # Step 5: Compute DNABERT-2 embeddings
    gene_embeddings = compute_dnabert2_embeddings(sequences, device)
    np.save(
        DATA_DIR / "gene_embeddings.npy",
        {g: e for g, e in gene_embeddings.items()}
    )

    # Step 6: Build per-sample matrix
    sample_embeddings, sample_ids = build_sample_embeddings(
        expr_path     = "data/TCGA-BRCA-expression.csv",
        clinical_path = "data/TCGA-BRCA-clinical.csv",
        gene_embeddings  = gene_embeddings,
        selected_genes   = selected_genes,
    )

    # Save final output — this is the drop-in replacement for the random array
    np.save(DATA_DIR / "sequence_embeddings.npy", sample_embeddings)
    pd.Series(sample_ids).to_csv(DATA_DIR / "sample_order.csv", index=False)

    print(f"\n✓ Pipeline complete.")
    print(f"  Saved: data/sequence_embeddings.npy  shape={sample_embeddings.shape}")
    print(f"  Saved: data/sample_order.csv  ({len(sample_ids)} samples)")
    print(f"\n  To use in training, replace the random embedding line in train.py:")
    print(f"    seq_emb = np.random.randn(n_samples, 768)  ← delete this")
    print(f"    seq_emb = np.load('data/sequence_embeddings.npy')  ← add this")

if __name__ == '__main__':
    main()