#!/usr/bin/env python3
"""
Fetch every antibiotic susceptibility test result for E. coli (taxon 562)
from BV-BRC's bulk AMR dump on the anonymous FTPS mirror.

Why this file instead of the genome_amr REST API or per-genome files:
  - The FTPS genome folders (see fetch_genes_ftps.py) have per-genome
    annotation files, but NO per-genome AMR/susceptibility file — that
    data isn't part of the per-genome file set at all.
  - BV-BRC instead publishes ONE global file with every genome x every
    antibiotic test result ever recorded, at:
      ftp://ftp.bv-brc.org/RELEASE_NOTES/PATRIC_genomes_AMR.txt  (~142MB)
    same pattern as the genome_lineage / genome_metadata global dumps in
    that same directory. One download, no pagination, no query language
    quirks to fight (unlike the REST API's limit(a,b) and eq() gotchas
    documented in fetch_genes_api.py).
  - Confirmed by hand: file is tab-separated, columns are genome_id,
    genome_name, taxon_id, antibiotic, resistant_phenotype, measurement,
    measurement_sign, measurement_value, measurement_unit,
    laboratory_typing_method, laboratory_typing_method_version,
    laboratory_typing_platform, vendor, testing_standard,
    testing_standard_year, source. taxon_id 562 == Escherichia coli.

Output:
  data/BVBRC_amr_ecoli_all.tsv   every AMR test row for E. coli genomes,
                                  all antibiotics (not just ampicillin)
  Prints the distinct list of antibiotics found, with row counts, so you
  can see at a glance which drugs actually have E. coli test data.
"""

import csv
import subprocess
import sys

FTPS_HOST = "ftp.bv-brc.org"
SOURCE_URL = f"ftp://{FTPS_HOST}/RELEASE_NOTES/PATRIC_genomes_AMR.txt"
OUTPUT_PATH = "data/BVBRC_amr_ecoli_all.tsv"
ECOLI_TAXON_ID = "562"
CURL_TIMEOUT_SECONDS = 300  # 142MB over anonymous FTPS; give it real headroom


def stream_source():
    """
    Streams the bulk AMR file from FTPS via curl, yielding decoded lines.
    curl's stdout is piped directly rather than buffered to disk first —
    142MB fits fine in memory as a byte stream, and we only keep the ~562
    (E. coli) subset in the end anyway.
    """
    proc = subprocess.Popen(
        ["curl", "-s", "--ftp-ssl", "-k", "--max-time", str(CURL_TIMEOUT_SECONDS), SOURCE_URL],
        stdout=subprocess.PIPE,
    )
    for raw_line in proc.stdout:
        yield raw_line.decode("utf-8", errors="replace")
    proc.wait()
    if proc.returncode != 0:
        print(f"WARNING: curl exited with code {proc.returncode} — output may be truncated",
              file=sys.stderr)


def main():
    fieldnames = ["genome_id", "genome_name", "taxon_id", "antibiotic",
                  "resistant_phenotype", "measurement", "measurement_sign",
                  "measurement_value", "measurement_unit",
                  "laboratory_typing_method", "laboratory_typing_method_version",
                  "laboratory_typing_platform", "vendor", "testing_standard",
                  "testing_standard_year", "source"]

    antibiotic_counts = {}
    n_ecoli_rows = 0
    n_total_rows = 0

    print(f"Streaming {SOURCE_URL} ...")
    lines = stream_source()
    header_line = next(lines, None)
    if header_line is None:
        print("ERROR: no data received from FTPS mirror", file=sys.stderr)
        sys.exit(1)

    with open(OUTPUT_PATH, "w", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()

        reader = csv.DictReader(lines, fieldnames=fieldnames, delimiter="\t")
        for row in reader:
            n_total_rows += 1
            if row.get("taxon_id") != ECOLI_TAXON_ID:
                continue
            n_ecoli_rows += 1
            writer.writerow(row)

            abx = row.get("antibiotic", "").strip()
            if abx:
                antibiotic_counts[abx] = antibiotic_counts.get(abx, 0) + 1

            if n_ecoli_rows % 50000 == 0:
                print(f"  {n_total_rows} rows scanned, {n_ecoli_rows} E. coli rows kept so far")

    print(f"\nDone. Scanned {n_total_rows} total AMR rows (all species).")
    print(f"Wrote {n_ecoli_rows} E. coli (taxon 562) rows to {OUTPUT_PATH}")
    print(f"\nDistinct antibiotics tested against E. coli: {len(antibiotic_counts)}")
    for abx, count in sorted(antibiotic_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {abx:45s} {count:>8d} test records")


if __name__ == "__main__":
    main()
