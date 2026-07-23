# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, random_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
import wandb
from model import MultiModalPAM50Classifier
from data import BRCAMultiModalDataset

CONFIG = {
    "n_genes":       1000,
    "hidden_dim":    256,
    "num_heads":     4,
    "batch_size":    32,
    "learning_rate": 1e-3,
    "weight_decay":  1e-4,
    "epochs":        50,
    "val_fraction":  0.2,
    "seed":          42,
    "patience":      8,
    "run_mode":      "D",   # <-- CHANGE THIS ONE LINE for each of the 4 runs: "A", "B", "C", "D"
}
 
RUN_NAMES = {
    "A": "multimodal-pam50-expression-only",
    "B": "multimodal-pam50-sequence-only",
    "C": "multimodal-pam50-full-fusion",
    "D": "multimodal-pam50-edge-randomization-null",
}

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

def load_and_prepare_data(expr_path: str, clinical_path: str, run_mode: str):
    print("Loading expression matrix (this takes ~1 min for a large CSV)...")
    expr = pd.read_csv(expr_path, index_col=0)
    print(f"  Expression shape: {expr.shape}")
 
    print("Loading clinical data...")
    clinical = pd.read_csv(clinical_path, index_col=0)
 
    pam50_col = [c for c in clinical.columns
                 if 'pam50' in c.lower() or 'subtype' in c.lower()]
    if not pam50_col:
        print(f"  Available columns: {clinical.columns.tolist()}")
        raise ValueError("No PAM50 column found — check column names above")
    pam50_col = pam50_col[0]
    print(f"  Using PAM50 column: '{pam50_col}'")
 
    labels = clinical[pam50_col]
 
    expr.index    = expr.index.str[:12]
    labels.index  = labels.index.str[:12]
 
    common = expr.index.intersection(labels.index)
    expr   = expr.loc[common]
    labels = labels.loc[common]
    print(f"  Samples matched between expression and clinical: {len(common)}")
 
    tumor_subtypes = ['LumA', 'LumB', 'Her2', 'Basal']
    mask = labels.isin(tumor_subtypes)
    expr   = expr[mask]
    labels = labels[mask]
    print(f"  Tumor samples after dropping Normal and NA: {len(labels)}")
    print(f"  Label distribution:\n{labels.value_counts().to_string()}")
 
    gene_var  = expr.var(axis=0)
    top_genes = gene_var.nlargest(CONFIG['n_genes']).index
    expr_mat  = expr[top_genes].values.astype(np.float32)
 
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    print(f"\n  Class mapping: {dict(zip(encoder.classes_, range(len(encoder.classes_))))}")
 
    class_counts  = np.bincount(y)
    class_weights = len(y) / (len(class_counts) * class_counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    print(f"\n  Class weights: {dict(zip(encoder.classes_, class_weights.numpy().round(3)))}")
 
    # ── Real sequence embeddings (replaces the Week 7 random placeholder) ────
    # This file's row order was verified in Step 1 to match expr's row order
    # AFTER the same filtering (common samples, tumor-only). Since we rebuild
    # expr/labels identically here, row i of seq_emb == row i of expr_mat here too.
    seq_emb_full = np.load('data/sequence_embeddings.npy').astype(np.float32)
    assert seq_emb_full.shape[0] == len(y), (
        f"Row count mismatch: sequence_embeddings.npy has {seq_emb_full.shape[0]} rows, "
        f"but filtered labels have {len(y)}. Re-run Step 1 verification before proceeding."
    )
 
    n_samples = len(y)
 
    # ── Branch by run_mode ────────────────────────────────────────────────────
    if run_mode == "A":
        # Expression only: zero out sequence branch (not random noise this time —
        # zeros are a cleaner "no information" input than noise, and match the
        # zeroing convention we use for Run B, so A and B are symmetric ablations)
        seq_emb = np.zeros((n_samples, 768), dtype=np.float32)
        print("\n  Run A: EXPRESSION ONLY — sequence branch zeroed")
 
    elif run_mode == "B":
        # Sequence only: zero out expression branch
        expr_mat = np.zeros_like(expr_mat)
        seq_emb  = seq_emb_full
        print("\n  Run B: SEQUENCE ONLY — expression branch zeroed")
 
    elif run_mode == "C":
        # Full fusion: both real
        seq_emb = seq_emb_full
        print("\n  Run C: FULL FUSION — real expression + real sequence")
 
    elif run_mode == "D":
    # Edge-randomization null: shuffle SEQUENCE rows relative to expression/label,
    # preserving the normal expression→label relationship (so the expression
    # branch behaves as it does in Run C) while destroying sample-specific
    # sequence-expression pairing. Sequence's marginal statistics across the
    # cohort are preserved — only which sample gets which sequence is randomized.
        rng = np.random.default_rng(CONFIG['seed'])
        perm = rng.permutation(n_samples)
        seq_emb = seq_emb_full[perm]   # expr_mat and labels stay in original order
        print("\n  Run D: EDGE-RANDOMIZATION NULL — sequence rows shuffled relative "
          "to expression/label")
 
    else:
        raise ValueError(f"Unknown run_mode: {run_mode}. Must be 'A', 'B', 'C', or 'D'.")
 
    return expr_mat, seq_emb, y, encoder, class_weights
 

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        expression = batch['expression'].to(device)
        sequence   = batch['sequence'].to(device)
        labels     = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(expression, sequence)
        loss    = criterion(outputs['logits'], labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, criterion, device, class_names):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            expression = batch['expression'].to(device)
            sequence   = batch['sequence'].to(device)
            labels     = batch['label'].to(device)

            outputs = model(expression, sequence)
            loss    = criterion(outputs['logits'], labels)
            total_loss += loss.item()

            all_logits.append(outputs['logits'].cpu())
            all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    probs = torch.softmax(all_logits, dim=1).numpy()
    preds = all_logits.argmax(dim=1).numpy()
    true  = all_labels.numpy()

    accuracy       = (preds == true).mean()
    true_bin       = label_binarize(true, classes=range(len(class_names)))
    auroc          = roc_auc_score(true_bin, probs, multi_class='ovr', average='macro')

    return total_loss / len(loader), accuracy, auroc


def main():
    set_seed(CONFIG['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    print(f"Run mode: {CONFIG['run_mode']} ({RUN_NAMES[CONFIG['run_mode']]})")
 
    expr, seq_emb, labels, encoder, class_weights = load_and_prepare_data(
        expr_path     = "data/TCGA-BRCA-expression.csv",
        clinical_path = "data/TCGA-BRCA-clinical.csv",
        run_mode      = CONFIG['run_mode'],
    )
    class_names = encoder.classes_.tolist()
 
    dataset = BRCAMultiModalDataset(expr, seq_emb, labels)
    n_val   = int(len(dataset) * CONFIG['val_fraction'])
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(CONFIG['seed'])
    )
    print(f"\nTrain: {n_train} samples | Val: {n_val} samples")
 
    train_loader = DataLoader(train_set, batch_size=CONFIG['batch_size'],
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=CONFIG['batch_size'],
                              shuffle=False, num_workers=0)
 
    model = MultiModalPAM50Classifier(
        n_genes    = CONFIG['n_genes'],
        hidden_dim = CONFIG['hidden_dim'],
        num_heads  = CONFIG['num_heads'],
    ).to(device)
 
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = CONFIG['learning_rate'],
        weight_decay = CONFIG['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )
 
    wandb.init(
        project = "genomics-ml",
        name    = RUN_NAMES[CONFIG['run_mode']],
        config  = CONFIG
    )
 
    checkpoint_path = f"best_model_run{CONFIG['run_mode']}.pt"
 
    best_val_auroc = 0.0
    epochs_without_improvement = 0
    print(f"\n{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'Val Acc':>8} {'Val AUROC':>10}")
    print("─" * 52)
 
    for epoch in range(1, CONFIG['epochs'] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_auroc = evaluate(
            model, val_loader, criterion, device, class_names
        )
        scheduler.step(val_loss)
 
        print(f"{epoch:>5}  {train_loss:>10.4f}  {val_loss:>9.4f}  "
              f"{val_acc:>7.3f}  {val_auroc:>9.3f}")
 
        wandb.log({
            "train_loss": train_loss,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
            "val_auroc":  val_auroc,
            "lr":         optimizer.param_groups[0]['lr'],
        })
 
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"         ✓ Best AUROC: {val_auroc:.3f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= CONFIG["patience"]:
                print(f"\nEarly stopping at epoch {epoch} — no improvement for {CONFIG['patience']} epochs")
                break
 
    wandb.finish()
    print(f"\nDone. Run {CONFIG['run_mode']} best validation AUROC: {best_val_auroc:.3f}")
    print(f"Checkpoint saved to: {checkpoint_path}")
 
if __name__ == '__main__':
    main()
 