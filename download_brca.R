# download_brca.R
# Produces two clean CSVs that our Python code will read directly

if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
if (!requireNamespace("TCGAbiolinks", quietly = TRUE)) BiocManager::install("TCGAbiolinks")

library(TCGAbiolinks)
library(SummarizedExperiment)

# ── Step 1: Download RNA-seq ──────────────────────────────────────────────────
# This queries GDC and downloads STAR counts for all BRCA samples
# First run takes 10–20 min (downloads ~2GB); subsequent runs use cache

query <- GDCquery(
  project           = "TCGA-BRCA",
  data.category     = "Transcriptome Profiling",
  data.type         = "Gene Expression Quantification",
  workflow.type     = "STAR - Counts"
)

GDCdownload(query, method = "api", files.per.chunk = 20)
brca_data <- GDCprepare(query)

# ── Step 2: Extract and normalize expression ──────────────────────────────────
# unstranded = total read counts (both strands), standard for TCGA
expr_raw <- assay(brca_data, "unstranded")          # genes × samples matrix
expr_log  <- log2(expr_raw + 1)                      # log2 normalize
expr_t    <- t(expr_log)                             # transpose: samples × genes

cat("Expression matrix dimensions:", dim(expr_t), "\n")
# Should print: ~1200 samples, ~60000 genes

# ── Step 3: Extract PAM50 labels ──────────────────────────────────────────────
clinical <- as.data.frame(colData(brca_data))

# Check which column has PAM50 — name varies slightly by TCGAbiolinks version
pam50_col <- grep("PAM50|pam50|subtype", colnames(clinical), 
                  ignore.case = TRUE, value = TRUE)
cat("PAM50 columns found:", pam50_col, "\n")

# Use the first match; print the label distribution so we can verify
labels <- clinical[, pam50_col[1], drop = FALSE]
cat("Label distribution:\n")
print(table(labels[,1], useNA = "always"))

# ── Step 4: Save to CSV ───────────────────────────────────────────────────────
# Save to the same data/ folder your project uses
out_dir <- "C:/Users/marwa/OneDrive/Desktop/"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

write.csv(expr_t,  file.path(out_dir, "TCGA-BRCA-expression.csv"))
write.csv(labels,  file.path(out_dir, "TCGA-BRCA-clinical.csv"))

cat("\nFiles written to", out_dir, "\n")
cat("Expression file size:", 
    round(file.size(file.path(out_dir, "TCGA-BRCA-expression.csv")) / 1e6, 1), "MB\n")


#############

if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install("TCGAbiolinks", ask = FALSE)
BiocManager::install("SummarizedExperiment", ask = FALSE)
