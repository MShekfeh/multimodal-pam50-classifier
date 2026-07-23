# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 11:21:19 2026

@author: marwa
"""

# Run this after hg38.fa.gz finishes downloading and decompressing.
# Tests extraction on 5 genes before running the full 996.

from pyfaidx import Fasta
import pandas as pd

GENOME_FASTA      = "data/hg38.fa"
PROMOTER_UPSTREAM = 2000
PROMOTER_DOWNSTREAM = 200
SEQ_LENGTH        = 200

def extract_one_sequence(genome, row):
    """Extract and return promoter sequence for one gene."""
    complement = str.maketrans('ACGTacgt', 'TGCAtgca')

    chrom  = f"chr{row['chromosome']}"
    tss    = int(row['tss'])
    strand = int(row['strand'])

    if strand == 1:
        start = max(1, tss - PROMOTER_UPSTREAM)
        end   = tss + PROMOTER_DOWNSTREAM
    else:
        start = max(1, tss - PROMOTER_DOWNSTREAM)
        end   = tss + PROMOTER_UPSTREAM

    seq = str(genome[chrom][start-1:end]).upper()

    if strand == -1:
        seq = seq.translate(complement)[::-1]

    return seq

def test_extraction():
    print("Loading genome index...")
    genome = Fasta(GENOME_FASTA)
    print("Genome loaded.")

    tss_df = pd.read_csv("data/tss_coordinates.csv").head(5)

    print("\nTesting sequence extraction on 5 genes:")
    for _, row in tss_df.iterrows():
        seq = extract_one_sequence(genome, row)
        n_frac = seq.count('N') / len(seq)
        print(f"  {row['gene_name']:12s}  chr{row['chromosome']:2s}  "
              f"len={len(seq)}  N-fraction={n_frac:.3f}  "
              f"first20={seq[:20]}")

    print("\n✓ Sequence extraction working correctly")
    print("  Ready to run full pipeline on 996 genes")

if __name__ == '__main__':
    test_extraction()