import pandas as pd

genes = pd.read_csv("BVBRC_sp_gene.csv", dtype={"Genome ID": str})
labels = pd.read_csv("training_table.csv", dtype={"Genome ID": str})

tested_ids = set(labels["Genome ID"])
gene_ids = set(genes["Genome ID"])
overlap = tested_ids & gene_ids

print(f"Lab-tested genomes: {len(tested_ids)}")
print(f"Genomes in blaTEM export: {len(gene_ids)}")
print(f"Overlap (appear in both): {len(overlap)}")

print("\nLabel balance (full column, not just preview):")
print(labels["label_ampicillin"].value_counts(dropna=False))
print(labels["label_ampicillin_sulbactam"].value_counts(dropna=False))