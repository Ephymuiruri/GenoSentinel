"""
Genome Firewall — BV-BRC data merge script
Combines:
  - Specialty Genes export(s)  -> gene presence/absence per genome
  - AMR Phenotypes export(s)   -> real lab-confirmed resistant/susceptible labels
into one training table: one row per genome, gene flags + drug labels.

Run locally with: python build_training_table.py
Edit the file paths in the CONFIG section below to match your downloaded CSVs.
"""

import pandas as pd

# ─────────────────────────────────────────────────────────────
# CONFIG — edit these to match your actual downloaded file names
# ─────────────────────────────────────────────────────────────
SPECIALTY_GENES_FILES = [
    "BVBRC_sp_gene.csv",
    # add more here if you export other genes separately, e.g. "specialty_genes_blaCTXM.csv"
]

AMR_PHENOTYPE_FILES = [
    "BVBRC_genome_amr.csv",
    # these can also be a single combined file with multiple antibiotics in it — the
    # script handles either case
]

# Gene name -> feature column mapping. str.contains() so blaTEM-1, blaTEM-116, etc.
# all count as "has_blaTEM". Add more genes here as you export them.
GENE_PATTERNS = {
    "has_blaTEM": "blaTEM",
    "has_blaSHV": "blaSHV",
    "has_blaCTXM": "blaCTX-M",
}

OUTPUT_FILE = "training_table.csv"

# ─────────────────────────────────────────────────────────────
# STEP 1 — Load and combine Specialty Genes files
# ─────────────────────────────────────────────────────────────
gene_frames = []
for f in SPECIALTY_GENES_FILES:
    df = pd.read_csv(f, dtype={"Genome ID": str})  # force string — avoids float corruption
    df = df[["Genome ID", "Gene"]].dropna(subset=["Genome ID"])
    gene_frames.append(df)

genes = pd.concat(gene_frames, ignore_index=True)

# Build one presence flag column per gene pattern
for col_name, pattern in GENE_PATTERNS.items():
    genes[col_name] = genes["Gene"].str.contains(pattern, case=False, na=False).astype(int)

# Collapse to one row per genome: if ANY row for that genome matched a gene, flag = 1
gene_cols = list(GENE_PATTERNS.keys())
gene_flags = genes.groupby("Genome ID")[gene_cols].max().reset_index()

print(f"Specialty genes: {len(gene_flags)} unique genomes with gene data")

# ─────────────────────────────────────────────────────────────
# STEP 2 — Load and combine AMR Phenotype files
# ─────────────────────────────────────────────────────────────
pheno_frames = []
for f in AMR_PHENOTYPE_FILES:
    df = pd.read_csv(f, dtype={"Genome ID": str})
    pheno_frames.append(df)

phenotypes = pd.concat(pheno_frames, ignore_index=True)

# Keep ONLY real lab-confirmed rows — this is the critical filter from our earlier
# discussion. Drops any row where Evidence isn't exactly "Laboratory Method".
before = len(phenotypes)
phenotypes = phenotypes[phenotypes["Evidence"] == "Laboratory Method"]
print(f"AMR phenotypes: kept {len(phenotypes)} of {before} rows after filtering to real lab data")

# Keep only clean Resistant/Susceptible calls — drop Intermediate/blank, they're not
# useful for a binary classifier and would just add noise
phenotypes = phenotypes[phenotypes["Resistant Phenotype"].isin(["Resistant", "Susceptible"])]

# Some genomes may have duplicate rows for the same antibiotic (e.g. tested twice,
# different method). If they disagree, we drop them as unreliable rather than guessing.
dedup = phenotypes.groupby(["Genome ID", "Antibiotic"])["Resistant Phenotype"].nunique()
conflicting = dedup[dedup > 1]
if len(conflicting) > 0:
    print(f"Warning: {len(conflicting)} genome/antibiotic pairs have conflicting lab results — dropping them")
    conflict_keys = conflicting.index
    phenotypes = phenotypes.set_index(["Genome ID", "Antibiotic"])
    phenotypes = phenotypes.drop(index=conflict_keys, errors="ignore").reset_index()

# Pivot: one column per antibiotic, values = Resistant/Susceptible
label_table = phenotypes.pivot_table(
    index="Genome ID",
    columns="Antibiotic",
    values="Resistant Phenotype",
    aggfunc="first"
).reset_index()

# Rename antibiotic columns to clean, script-friendly names
label_table = label_table.rename(columns={
    "ampicillin": "label_ampicillin",
    "ampicillin/sulbactam": "label_ampicillin_sulbactam",
})

print(f"AMR phenotypes: {len(label_table)} unique genomes with at least one real lab label")

# ─────────────────────────────────────────────────────────────
# STEP 3 — Merge gene data + labels on Genome ID
# ─────────────────────────────────────────────────────────────
merged = label_table.merge(gene_flags, on="Genome ID", how="left")

# Genomes with no gene-data match likely have no resistance gene detected at all —
# treat missing as 0 (absent), not as unknown, since BV-BRC's gene export only lists
# genes that WERE found.
for col in gene_cols:
    merged[col] = merged[col].fillna(0).astype(int)

# ─────────────────────────────────────────────────────────────
# STEP 4 — Report overlap and save
# ─────────────────────────────────────────────────────────────
has_any_label = merged[[c for c in merged.columns if c.startswith("label_")]].notna().any(axis=1)
print(f"\nFinal training table: {len(merged)} genomes with real lab labels + gene data")
print(f"({has_any_label.sum()} of those have at least one non-missing label)")

merged.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved to {OUTPUT_FILE}")
print("\nPreview:")
print(merged.head(10).to_string())