#!/usr/bin/env python3
"""
Extract resistance genes from all BV-BRC gene files for training genomes.
Unions across all six detection methods to maximize coverage.
Outputs: data/training_table_with_genes.csv
"""

import csv
import collections
import os

# Step 1: Load which genomes we're training on (from your existing training table)
training_genomes = set()
with open('data/training_table.csv') as f:
    reader = csv.DictReader(f)
    for row in reader:
        training_genomes.add(row['Genome ID'])

print(f"Loaded {len(training_genomes)} training genomes")

# Step 2: Define the gene files to read (all six sources)
gene_files = [
    'data/BVBRC_sp_gene.csv',
    'data/BVBRC_sp_gene_exactp.csv',
    'data/BVBRC_sp_gene_allelep.csv',
    'data/BVBRC_sp_gene_blactp.csv',
    'data/BVBRC_sp_gene_hmm.csv',
    'data/BVBRC_sp_gene_PARTIALP.csv',
]

# Step 3: Union genes across all files
# genes_by_genome[genome_id] = {set of unique gene names found}
genes_by_genome = collections.defaultdict(set)
gene_sources = collections.defaultdict(lambda: collections.defaultdict(set))  # track which file found each gene

for gene_file in gene_files:
    if not os.path.exists(gene_file):
        print(f"Warning: {gene_file} not found, skipping")
        continue

    source_name = gene_file.split('_')[-1].replace('.csv', '')
    print(f"\nReading {gene_file} ({source_name})...")

    with open(gene_file) as f:
        reader = csv.DictReader(f)
        rows_for_training = 0

        for row in reader:
            # Extract genome ID (handle quoted values)
            genome_id = str(row.get('Genome ID', '')).strip().strip('"')

            # Only process if in training set
            if genome_id not in training_genomes:
                continue

            rows_for_training += 1

            # Extract gene name (handle quoted values, skip blanks)
            gene = str(row.get('Gene', '')).strip().strip('"')
            if gene and gene != 'nan':
                genes_by_genome[genome_id].add(gene)
                gene_sources[genome_id][gene].add(source_name)

    print(f"  → Found {rows_for_training} rows matching training genomes")

# Step 4: Summary stats
print(f"\n{'='*60}")
print(f"UNION RESULTS:")
print(f"{'='*60}")
genomes_with_genes = sum(1 for g in training_genomes if genes_by_genome[g])
print(f"Genomes with ≥1 gene: {genomes_with_genes} / {len(training_genomes)}")

all_genes = collections.Counter()
for genome_id in training_genomes:
    for gene in genes_by_genome[genome_id]:
        all_genes[gene] += 1

print(f"Distinct genes found: {len(all_genes)}")
print(f"\nTop 20 genes (by frequency across genomes):")
for gene, count in all_genes.most_common(20):
    print(f"  {count:2d}x  {gene}")

# Step 5: Read original training table and add gene columns
print(f"\n{'='*60}")
print("Rebuilding training table with genes...")
print(f"{'='*60}")

rows_out = []
with open('data/training_table.csv') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames

    for row in reader:
        genome_id = row['Genome ID']
        genes = genes_by_genome.get(genome_id, set())

        # Add one column per gene (1 if present, 0 if not)
        for gene in sorted(all_genes.keys()):
            row[f'has_{gene}'] = 1 if gene in genes else 0

        rows_out.append(row)

# Step 6: Write new table with gene columns
output_file = 'data/training_table_with_genes.csv'
with open(output_file, 'w', newline='') as f:
    # Fieldnames: original columns + one column per gene
    output_fieldnames = fieldnames + [f'has_{gene}' for gene in sorted(all_genes.keys())]
    writer = csv.DictWriter(f, fieldnames=output_fieldnames)
    writer.writeheader()
    writer.writerows(rows_out)

print(f"\nWrote {len(rows_out)} rows to {output_file}")
print(f"Columns: {len(output_fieldnames)} (original + {len(all_genes)} gene indicators)")
print(f"\nDone! New file: {output_file}")
