# Multi-modal PAM50 Breast Cancer Subtype Classifier

## Biological Question

Does DNA promoter sequence context add predictive information about breast
cancer molecular subtype (PAM50) beyond what gene expression alone already
provides — and if not, why does the fusion mechanism fail to use it?

## Dataset

* **Source:** TCGA-BRCA, downloaded via `TCGAbiolinks` (R)
* **Samples:** 1,059 tumor samples with a called PAM50 subtype
(Basal: 197, Her2: 82, LumA: 571, LumB: 209)
* **Expression:** log2-normalized RNA-seq, top 1,000 most variable genes
* **Sequence:** 2,200bp promoter region (2,000bp upstream + 200bp downstream
of TSS) for the top 1,000 variable genes, pulled from hg38 via the Ensembl
REST API + `pyfaidx`, embedded with DNABERT-2, and averaged per sample
weighted by each gene's expression

## What I Built

A two-branch multi-modal classifier:

* **Expression branch:** 3-layer MLP (1000 → 512 → 256 → 256) with
BatchNorm and dropout, encoding the expression vector
* **Sequence branch:** frozen DNABERT-2 CLS embeddings (768-dim),
projected to 256-dim
* **Fusion:** cross-attention (expression as query, sequence as key/value),
followed by a residual connection, LayerNorm, and a feed-forward block
* **Output:** 4-class softmax over PAM50 subtypes

Trained with class-weighted cross-entropy (Her2 is the minority class,
\~7x fewer samples than LumA), AdamW, `ReduceLROnPlateau`, and early
stopping on validation AUROC (patience = 8).

**Architecture note:** the cross-attention layer collapses each sample's
sequence information into a single 768-dim vector before attention runs,
so there is only one key/value token. Softmax over a single key always
returns weight 1.0 regardless of the query — this fusion layer performs
expression-conditioned gating of sequence, not selective multi-token
attention. This is documented explicitly because it's the likely
explanation for the ablation result below, and because a more accurate
description matters for how this project is discussed.

## Key Result

A four-arm ablation study, isolating what each branch contributes:

|Run|Description|Val AUROC|
|-|-|-|
|A|Expression only (sequence branch zeroed)|0.972|
|B|Sequence only (expression branch zeroed)|0.773|
|C|Full fusion (both real)|0.969|
|D|Edge-randomization null — sequence embeddings shuffled across samples, expression-label pairing kept intact|0.971|



**\*Note: an earlier Week 7 baseline using random-noise sequence embeddings**

**(rather than zeros) scored AUROC 0.932 with visible overfitting (train**

**loss → 0.001, val loss climbing to 1.48). Week 8's Run A (0.972) uses a**

**zero-baseline instead — a cleaner, symmetric "no information" condition**

**for the ablation — plus increased dropout and early stopping, which is**

**why the two numbers aren't directly comparable.\***



**Sequence carries real, independent signal** (Run B: 0.773 on a 4-class
task with zero expression information). **But fusion does not improve on
expression alone** (C ≈ A), and the null model (Run D) confirms the fusion
layer is not using sample-specific sequence-expression pairing at all —
scrambling that pairing barely moves performance (0.971 vs 0.969).

This is a genuine negative result, not a failed experiment: sequence has
signal, but this fusion architecture cannot access it once a stronger
signal (expression) is available. See "Biological Interpretation" below
for why.

## Figure

!\[UMAP of fused embeddings](figures/umap\_fused\_embeddings.png)

UMAP of the fused embedding space (Run C model) colored by PAM50 subtype.
Basal-like and HER2-enriched form tight, fully separated clusters. LumA
and LumB show real boundary overlap — which mirrors the clinical reality
that these two subtypes are the hardest to distinguish even by a
pathologist, since the distinction rests on proliferation markers (e.g.
Ki67) that sit on a continuum rather than a sharp molecular line.

## Biological Interpretation

PAM50 subtypes were originally defined from expression data, so a model
seeing expression alone is expected to perform strongly — the 0.972
baseline confirms the pipeline is correct, not that sequence is
uninformative. The sequence-only result (0.773) shows that static
promoter context — which genes' regulatory architecture is even primed
to be active — correlates meaningfully with subtype independent of
directly measured transcription. That's a real, independent biological
signal (e.g., consistent with the idea that some subtype differences are
partly encoded in stable regulatory architecture rather than purely
transient expression state).

The failure of fusion to exploit that signal is best explained
architecturally: with only one sequence token available to attend over,
the fusion layer can only globally gate sequence in or out — it has no
mechanism to selectively rely on sequence in cases where expression is
ambiguous (e.g., HER2-low tumors, where sequence-level amplification
status and expression level can genuinely disagree) while relying on
expression elsewhere. A natural next step is to feed all \~1,000
individual gene-promoter embeddings as separate tokens instead of one
pre-averaged vector, giving real multi-token attention a chance to
selectively use sequence where it matters.

## Methods

* Expression: top 1,000 variable genes by variance, log2-normalized
* Sequence: DNABERT-2 (`zhihan1996/DNABERT-2-117M`), CLS token, frozen
weights, per-gene promoter embeddings averaged per sample (expression-weighted)
* Train/val split: 80/20, seed = 42
* Optimizer: AdamW, lr = 1e-3, weight decay = 1e-4
* Scheduler: ReduceLROnPlateau (patience = 5, factor = 0.5)
* Early stopping: patience = 8 on validation AUROC
* Loss: class-weighted CrossEntropyLoss
* Metric: macro-averaged one-vs-rest AUROC (chosen so the minority Her2
class counts equally, rather than being swamped by the much larger
LumA class)
* Per-sample sequence embeddings are an \*\*expression-weighted average\*\* of

gene promoter embeddings, rather than a simple average — genes with higher

expression in a given sample contribute more to that sample's sequence

embedding. This means the embedding reflects which promoter sequences are

most transcriptionally active in that specific tumor, not just which genes were selected across the dataset as a whole.

## How to Run

```bash
conda activate genomics-ml

# Build promoter sequence embeddings (one-time, \\\~hours due to hg38 download + DNABERT-2 inference)
python build\\\_promoter\\\_embeddings.py

# Run each ablation arm — edit CONFIG\\\["run\\\_mode"] in train.py to "A", "B", "C", or "D"
python train.py

# Generate the UMAP figure from the Run C checkpoint
python run\\\_umap.py
```

## Files

* `model.py` — `ExpressionEncoder`, `CrossAttentionFusion`, `MultiModalPAM50Classifier`
* `data.py` — `BRCAMultiModalDataset`
* `train.py` — training loop, four-arm ablation runner (`CONFIG\\\["run\\\_mode"]`)
* `build\\\_promoter\\\_embeddings.py` — TSS lookup → sequence extraction → DNABERT-2 inference → per-sample embedding matrix
* `run\\\_umap.py` — loads a checkpoint, extracts fused embeddings, generates the UMAP figure
* `verify\\\_forward\\\_pass.py` — shape sanity check for the model
* `figures/umap\\\_fused\\\_embeddings.png` — UMAP figure referenced above
* `requirements.txt` — Python dependencies

\---

*Part of a 9-month genomics ML + complex systems portfolio.
Companion blog post: "What Does a Multi-modal Genomics Model Learn That
Neither Branch Learns Alone?"*

