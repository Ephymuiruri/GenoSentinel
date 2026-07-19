#!/usr/bin/env python3
"""
Rebuild training_table.csv with real gene data from two partial but
complementary sources: the REST API fetch and the FTPS fetch.

Why two sources?
  - The REST API includes "antibiotics_class" field (e.g. "Beta-lactam"),
    which the FTPS .spgene.tab files do not have.
  - The FTPS fetch went further (280K rows vs 120K), so it has more
    genome coverage in its partial state.
  - Unioning them covers more genomes than either alone, and we keep
    whatever "antibiotics_class" info we do have from the API source.

Output: data/training_table_with_all_genes.csv
  Columns: Genome ID, label_ampicillin, label_ampicillin_sulbactam,
           plus one 0/1 column per distinct gene found across all sources

This is the table predictor.py will train on next.
"""

import csv
import collections
import os

AMR_TSV_FILE = "data/BVBRC_amr_ecoli_all.tsv"
GARBAGE_ANTIBIOTIC_VALUES = {"publicatiion"}
# Antibiotics loaded from the old per-drug CSVs via load_labels() — never
# also sourced from the bulk TSV, so there is exactly one source of truth
# for each. Keys are the raw antibiotic strings as they appear in the TSV's
# `antibiotic` column, so this set can be checked directly against that file.
EXISTING_DRUG_ANTIBIOTIC_NAMES = {"ampicillin", "ampicillin/sulbactam"}
MIN_RESISTANT_FOR_NEW_DRUG = 10
MIN_SUSCEPTIBLE_FOR_NEW_DRUG = 10


def sanitize_antibiotic_name(name):
    """Turns a raw BV-BRC antibiotic string into a column/dict-key-safe form,
    e.g. "piperacillin/tazobactam" -> "piperacillin_tazobactam",
    "amoxicillin/clavulanic acid" -> "amoxicillin_clavulanic_acid"."""
    safe = name.strip().lower()
    for ch in ("/", " ", "-"):
        safe = safe.replace(ch, "_")
    return safe


def load_labels(fn):
    """Load clean (non-blank, non-Intermediate) labels from a BV-BRC export."""
    genomes = {}
    with open(fn) as f:
        for row in csv.DictReader(f):
            gid = row['Genome ID'].strip('"')
            phen = row['Resistant Phenotype'].strip()
            method = row['Laboratory Typing Method'].strip()
            if phen not in ('Resistant', 'Susceptible'):
                continue
            existing = genomes.get(gid)
            if existing is None:
                genomes[gid] = phen
            else:
                # Rare case: same genome tested twice with conflicting results.
                # Prefer MIC/Broth-dilution over Disk-diffusion (confirmatory
                # test beats screening test). If both same method, keep first.
                prev_phen = existing
                is_new_conf = method in ('Broth dilution', 'MIC')
                if prev_phen != phen:
                    # Only override if new is confirmatory and previous wasn't
                    prev_method = 'Disk diffusion'  # conservative assumption
                    is_prev_conf = prev_method in ('Broth dilution', 'MIC')
                    if is_new_conf and not is_prev_conf:
                        genomes[gid] = phen
    return genomes


def load_labels_from_amr_tsv(fn):
    """Load clean (non-blank, non-Intermediate) per-(genome, antibiotic)
    labels from BV-BRC's bulk AMR TSV (tab-delimited, lowercase columns,
    every antibiotic mixed together in one `antibiotic` column — unlike
    load_labels()'s one-file-per-drug shape).

    Returns dict[antibiotic_raw_name -> dict[genome_id -> phenotype]].
    ampicillin / ampicillin-sulbactam are deliberately skipped here — those
    two drugs keep coming from load_labels() against the original per-drug
    CSVs exclusively, so there is never a second, possibly-divergent source
    of truth for them.

    Uses the exact same duplicate-conflict resolution as load_labels() (prefer
    Broth dilution/MIC over Disk diffusion/Agar dilution), including that
    function's known prev_method-hardcoded-to-'Disk diffusion' limitation —
    left as-is here too, for consistency, not fixed as a side effect.
    """
    genomes_by_antibiotic = collections.defaultdict(dict)
    with open(fn, newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            antibiotic = row['antibiotic'].strip()
            if not antibiotic or antibiotic in GARBAGE_ANTIBIOTIC_VALUES:
                continue
            if antibiotic in EXISTING_DRUG_ANTIBIOTIC_NAMES:
                continue

            gid = row['genome_id'].strip('"')
            phen = row['resistant_phenotype'].strip()
            method = row['laboratory_typing_method'].strip()
            if phen not in ('Resistant', 'Susceptible'):
                continue

            genomes = genomes_by_antibiotic[antibiotic]
            existing = genomes.get(gid)
            if existing is None:
                genomes[gid] = phen
            else:
                # Same conflict-resolution rule as load_labels(): confirmatory
                # test (Broth dilution/MIC) beats screening test (Disk
                # diffusion/Agar dilution); if both same method, keep first.
                prev_phen = existing
                is_new_conf = method in ('Broth dilution', 'MIC')
                if prev_phen != phen:
                    prev_method = 'Disk diffusion'  # conservative assumption
                    is_prev_conf = prev_method in ('Broth dilution', 'MIC')
                    if is_new_conf and not is_prev_conf:
                        genomes[gid] = phen
    return genomes_by_antibiotic


def load_genes_from_api(fn):
    """Load genes from REST API CSV (has antibiotics_class field)."""
    genes_by_genome = collections.defaultdict(set)
    with open(fn) as f:
        for row in csv.DictReader(f):
            gid = row['genome_id']
            gene = row['gene'].strip()
            if gid and gene and gene != 'nan':
                genes_by_genome[gid].add(gene)
    return genes_by_genome


def load_genes_from_ftps(fn):
    """Load genes from FTPS .spgene.tab (tab-delimited, already filtered to
    Antibiotic Resistance rows by the fetch script)."""
    genes_by_genome = collections.defaultdict(set)
    with open(fn) as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            gid = row['genome_id']
            gene = row['gene'].strip()
            if gid and gene and gene != 'nan':
                genes_by_genome[gid].add(gene)
    return genes_by_genome


def main():
    # Load labels — same universe as the original training_table.csv. This
    # path is untouched by the multi-drug expansion below: ampicillin and
    # ampicillin/sulbactam always come from these two original per-drug
    # files, never from the bulk AMR TSV, so there is exactly one source of
    # truth for each and today's output for these two columns is preserved.
    amp_labels = load_labels('data/BVBRC_genome_ampicillin.csv')
    sulb_labels = load_labels('data/BVBRC_genome_ampicillin_sulbactum.csv')

    # Build a master label dict: gid -> (amp_label, sulb_label or None)
    all_gids = set(amp_labels.keys()) | set(sulb_labels.keys())
    labels = {gid: (amp_labels.get(gid), sulb_labels.get(gid))
              for gid in all_gids}

    print(f"Total genomes with at least one label: {len(labels)}")
    print(f"  Ampicillin only: {sum(1 for (a, s) in labels.values() if a and not s)}")
    print(f"  Sulbactam only: {sum(1 for (a, s) in labels.values() if not a and s)}")
    print(f"  Both: {sum(1 for (a, s) in labels.values() if a and s)}")

    # Load every other antibiotic's labels from the bulk AMR TSV (ampicillin/
    # ampicillin-sulbactam are excluded from this dict by
    # load_labels_from_amr_tsv() itself — see its docstring).
    new_drug_labels_by_antibiotic = {}
    if os.path.exists(AMR_TSV_FILE):
        print(f"\nLoading additional drug labels from {AMR_TSV_FILE}...")
        new_drug_labels_by_antibiotic = load_labels_from_amr_tsv(AMR_TSV_FILE)
        print(f"  {len(new_drug_labels_by_antibiotic)} distinct antibiotics found "
              f"(excluding ampicillin/ampicillin-sulbactam and known garbage values)")
    else:
        print(f"\n{AMR_TSV_FILE} not found — skipping multi-drug expansion, "
              f"output will only have the original 2 drug labels.")

    # Load genes from both sources
    print("\nLoading genes from REST API...")
    api_genes = load_genes_from_api('data/genes_from_api.csv')
    print(f"  {len(api_genes)} genomes with at least one gene")

    print("Loading genes from FTPS...")
    ftps_genes = load_genes_from_ftps('data/genes_from_ftps.tab')
    print(f"  {len(ftps_genes)} genomes with at least one gene")

    # Union the two sources per genome
    all_genes = collections.defaultdict(set)
    for gid in set(api_genes.keys()) | set(ftps_genes.keys()):
        all_genes[gid] |= api_genes.get(gid, set())
        all_genes[gid] |= ftps_genes.get(gid, set())

    print(f"  Union of both sources: {len(all_genes)} genomes with at least one gene")

    # Cross-check: how many labeled genomes now have a gene?
    labeled_with_genes = {gid for gid in labels if gid in all_genes}
    print(f"\nLabeled genomes with a gene hit: {len(labeled_with_genes)}")

    # Collect all distinct genes
    all_distinct_genes = set()
    for genes_set in all_genes.values():
        all_distinct_genes |= genes_set
    print(f"Distinct genes across all sources: {len(all_distinct_genes)}")

    # Apply the rebuild-stage minimum-sample filter to every new-drug
    # candidate: only keep an antibiotic as a training column if, among
    # genomes that ALSO have gene data (the same universe the output table
    # is scoped to), it has enough R and enough S to be worth training on.
    # This keeps the wide long tail of barely-tested antibiotics (BV-BRC
    # simply doesn't have much E. coli AMR data for many drugs, e.g.
    # vancomycin/linezolid aren't normally tested against gram-negatives —
    # expected, not a gap) from bloating the output with near-empty columns.
    kept_new_drugs = {}   # sanitized_name -> (raw_antibiotic_name, genome->phenotype dict)
    excluded_new_drugs = []
    for raw_antibiotic, genome_labels in new_drug_labels_by_antibiotic.items():
        scoped = {gid: phen for gid, phen in genome_labels.items() if gid in all_genes}
        n_r = sum(1 for phen in scoped.values() if phen == 'Resistant')
        n_s = sum(1 for phen in scoped.values() if phen == 'Susceptible')
        if n_r >= MIN_RESISTANT_FOR_NEW_DRUG and n_s >= MIN_SUSCEPTIBLE_FOR_NEW_DRUG:
            kept_new_drugs[sanitize_antibiotic_name(raw_antibiotic)] = (raw_antibiotic, scoped)
        else:
            excluded_new_drugs.append((raw_antibiotic, n_r, n_s))

    print(f"\nNew drugs kept (>= {MIN_RESISTANT_FOR_NEW_DRUG} R and "
          f">= {MIN_SUSCEPTIBLE_FOR_NEW_DRUG} S among gene-matched genomes): "
          f"{len(kept_new_drugs)}")
    for sanitized_name, (raw_antibiotic, scoped) in sorted(kept_new_drugs.items()):
        n_r = sum(1 for phen in scoped.values() if phen == 'Resistant')
        n_s = sum(1 for phen in scoped.values() if phen == 'Susceptible')
        print(f"  {raw_antibiotic}: {n_r} R / {n_s} S -> label_{sanitized_name}")

    if excluded_new_drugs:
        print(f"\nNew drugs excluded (below threshold): {len(excluded_new_drugs)}")
        for raw_antibiotic, n_r, n_s in sorted(excluded_new_drugs, key=lambda t: -(t[1] + t[2])):
            print(f"  {raw_antibiotic}: {n_r} R / {n_s} S")

    # Build output: one row per genome that has gene data AND at least one
    # label, across ampicillin/ampicillin-sulbactam OR any kept new drug.
    # (Today's ampicillin-only genome set is a strict subset of this — no
    # genome that had a row before loses it now.)
    output_file = 'data/training_table_with_all_genes.csv'
    labeled_gids = set(labels.keys())
    for _, scoped in kept_new_drugs.values():
        labeled_gids |= set(scoped.keys())
    output_genomes = [gid for gid in labeled_gids if gid in all_genes]

    new_drug_label_cols = [f'label_{name}' for name in sorted(kept_new_drugs.keys())]
    fieldnames = ['Genome ID', 'label_ampicillin', 'label_ampicillin_sulbactam']
    fieldnames.extend(new_drug_label_cols)
    fieldnames.extend([f'has_{g}' for g in sorted(all_distinct_genes)])

    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for gid in sorted(output_genomes):
            amp_label, sulb_label = labels.get(gid, (None, None))
            row = {
                'Genome ID': gid,
                'label_ampicillin': amp_label or '',
                'label_ampicillin_sulbactam': sulb_label or '',
            }
            for sanitized_name, (_, scoped) in kept_new_drugs.items():
                row[f'label_{sanitized_name}'] = scoped.get(gid, '')
            for gene in all_distinct_genes:
                row[f'has_{gene}'] = 1 if gene in all_genes[gid] else 0
            writer.writerow(row)

    print(f"\nWrote {len(output_genomes)} genomes to {output_file}")
    print(f"  Columns: Genome ID + {2 + len(new_drug_label_cols)} labels "
          f"+ {len(all_distinct_genes)} gene indicators")

    # Summary by label
    with open(output_file) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    amp_r = sum(1 for r in rows if r['label_ampicillin'] == 'Resistant')
    amp_s = sum(1 for r in rows if r['label_ampicillin'] == 'Susceptible')
    sulb_r = sum(1 for r in rows if r['label_ampicillin_sulbactam'] == 'Resistant')
    sulb_s = sum(1 for r in rows if r['label_ampicillin_sulbactam'] == 'Susceptible')

    print(f"\nAmpicillin: {amp_r} R / {amp_s} S")
    print(f"Ampicillin/Sulbactam: {sulb_r} R / {sulb_s} S")


if __name__ == "__main__":
    main()
