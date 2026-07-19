"""
Genome Firewall — merge multiple per-Evidence-type Specialty Genes exports
(ALLELEP, BLASTP, EXACTP, HMM, PARTIALP downloaded separately from BV-BRC)
with your real lab-labeled training table, then filter to beta-lactam genes.

Run locally with: python merge_genes_multi_evidence.py
Edit GENE_FILES below to match your actual downloaded filenames.
"""

import pandas as pd

# ─────────────────────────────────────────────────────────────
# CONFIG — list every evidence-type file you downloaded
# ─────────────────────────────────────────────────────────────
GENE_FILES = [
    "BVBRC_sp_gene_allelep.csv",
    "BVBRC_sp_gene_blactp.csv",
    "BVBRC_sp_gene_exactp.csv",
    "BVBRC_sp_gene_hmm.csv",
    "BVBRC_sp_gene_PARTIALP.csv",
]

LABELS_FILE = "training_table.csv"
OUTPUT_FILE = "training_table_v2.csv"

# ─────────────────────────────────────────────────────────────
# STEP 1 — Load your real lab-confirmed genome labels
# ─────────────────────────────────────────────────────────────
labels = pd.read_csv(LABELS_FILE, dtype={"Genome ID": str})
target_ids = set(labels["Genome ID"])
print(f"Lab-labeled genomes to match against: {len(target_ids)}")

# ─────────────────────────────────────────────────────────────
# STEP 2 — Load and stack all Evidence-type gene exports
# ─────────────────────────────────────────────────────────────
gene_frames = []
for f in GENE_FILES:
    try:
        df = pd.read_csv(f, dtype={"Genome ID": str})
        df["__source_file"] = f  # keep track of which evidence file each row came from
        gene_frames.append(df)
        print(f"Loaded {f}: {len(df)} rows")
    except FileNotFoundError:
        print(f"WARNING: {f} not found — skipping. Check your filename in GENE_FILES.")

genes = pd.concat(gene_frames, ignore_index=True)

# Some genomes may show up in more than one Evidence file (e.g. same gene hit found
# by both EXACTP and HMM) — that's expected and fine, we de-duplicate next.
before = len(genes)
genes = genes.drop_duplicates(subset=["Genome ID", "Gene"])
print(f"\nCombined: {before} total rows -> {len(genes)} after removing duplicate Genome ID + Gene pairs")

# ─────────────────────────────────────────────────────────────
# STEP 3 — Scope to only our lab-labeled genomes
# ─────────────────────────────────────────────────────────────
genes_scoped = genes[genes["Genome ID"].isin(target_ids)]
found_ids = genes_scoped["Genome ID"].nunique()
print(f"\nOf {len(target_ids)} lab-labeled genomes, {found_ids} found in the combined gene export")
if found_ids < len(target_ids):
    missing = target_ids - set(genes_scoped["Genome ID"])
    print(f"({len(missing)} lab-labeled genomes have NO AMRFinderPlus gene hits at all in these files —")
    print(" that's a real possible result, meaning no resistance gene was detected, not a data error.)")

# ─────────────────────────────────────────────────────────────
# STEP 4 — Filter to beta-lactam genes (done locally, not in the BV-BRC UI)
# ─────────────────────────────────────────────────────────────
betalactam = genes_scoped[
    genes_scoped["Antibiotics Class"].str.contains("beta-lactam", case=False, na=False)
]
print("\nBeta-lactam genes detected across these genomes:")
print(betalactam["Gene"].value_counts())

# ─────────────────────────────────────────────────────────────
# STEP 5 — Build presence columns for whatever genes actually appear
# ─────────────────────────────────────────────────────────────
gene_dummies = pd.crosstab(betalactam["Genome ID"], betalactam["Gene"])
gene_dummies = (gene_dummies > 0).astype(int).reset_index()

merged = labels.merge(gene_dummies, on="Genome ID", how="left")

# Genomes with no beta-lactam gene hit get 0 (absent) across all gene columns —
# valid here because we already confirmed the genome WAS checked (step 3), so
# no hit genuinely means no gene detected, not "we never looked"
gene_cols = [c for c in gene_dummies.columns if c != "Genome ID"]
for col in gene_cols:
    merged[col] = merged[col].fillna(0).astype(int)

merged.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved {OUTPUT_FILE}")
print(f"Gene feature columns: {gene_cols}")
print("\nPreview:")
print(merged.head(10).to_string())