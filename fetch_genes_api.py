#!/usr/bin/env python3
"""
Fetch sp_gene resistance-gene data from the BV-BRC public REST API for every
genome we have a clean ampicillin / ampicillin-sulbactam label for.

Why not the CSV export UI: the web UI's specialty-gene search can't be scoped
to an arbitrary genome ID list, so it always downloads far more than needed.
The REST API (https://www.bv-brc.org/api/doc/) supports in(genome_id,(...)),
which lets us fetch exactly the genomes we have labels for.

Key facts confirmed by hand before writing this:
  - No auth token needed for public data.
  - The server hard-caps any single response at 25,000 rows, regardless of
    the limit() requested — so we must page with limit(offset,count) and
    read the Content-Range header to know when a genome-ID batch is done.
  - select() silently does not restrict fields on this collection, so we
    fetch full rows and pick fields out client-side instead.
  - sp_gene mixes Antibiotic Resistance, Virulence Factor, and Drug Target
    rows — just 2 genome IDs unfiltered returned 6,129 rows. Filtering with
    eq(property,"Antibiotic Resistance") (value MUST be double-quoted in
    the query string, or the filter silently matches nothing) cuts that to
    ~580 rows for the same 2 genomes — the ~10x reduction is what makes
    fetching thousands of genomes tractable at all.

Output: data/genes_from_api.csv  (genome_id, gene, evidence, product, function,
                                   antibiotics_class, antibiotics)
"""

import csv
import json
import time
import urllib.request
import urllib.error

BASE = "https://www.bv-brc.org/api/sp_gene/"
GENOME_ID_BATCH = 5           # small: even AMR-filtered rows can be ~300/genome
PAGE_SIZE = 5000              # rows per page within a batch
SLEEP_BETWEEN_REQUESTS = 0.3  # be polite to a public server
PROPERTY_FILTER = 'eq(property,"Antibiotic%20Resistance")'


def load_label_genome_ids():
    ids = set()
    for fn in [
        "data/BVBRC_genome_ampicillin.csv",
        "data/BVBRC_genome_ampicillin_sulbactum.csv",
    ]:
        with open(fn) as f:
            for row in csv.DictReader(f):
                if row["Resistant Phenotype"].strip() in ("Resistant", "Susceptible"):
                    ids.add(row["Genome ID"].strip('"'))
    return sorted(ids)


def fetch_page(genome_ids_batch, start):
    # Confirmed by hand: limit(a,b) means "rows from index a up to index b"
    # (NOT offset,count) — e.g. limit(10,20) returns 10 rows, Content-Range
    # "items 20-30". limit(0,5000) with only 1307 total returns [] because
    # it's asking for the (nonexistent) row at index 5000.
    end = start + PAGE_SIZE
    id_list = ",".join(genome_ids_batch)
    url = (f"{BASE}?in(genome_id,({id_list}))&{PROPERTY_FILTER}"
           f"&limit({start},{end})")
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content_range = resp.headers.get("Content-Range", "")
        body = resp.read()
    rows = json.loads(body) if body else []
    total = None
    if "/" in content_range:
        total = int(content_range.rsplit("/", 1)[1])
    return rows, total


def fetch_batch(genome_ids_batch):
    all_rows = []
    start = 0
    while True:
        rows, total = fetch_page(genome_ids_batch, start)
        all_rows.extend(rows)
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        if total is None or start + len(rows) >= total or not rows:
            break
        start += len(rows)
    return all_rows


def main():
    genome_ids = load_label_genome_ids()
    print(f"Genomes to fetch genes for: {len(genome_ids)}")

    fieldnames = ["genome_id", "gene", "evidence", "product", "function",
                  "antibiotics_class", "antibiotics"]

    out_path = "data/genes_from_api.csv"
    seen_keys = set()
    n_written = 0

    with open(out_path, "w", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        for i in range(0, len(genome_ids), GENOME_ID_BATCH):
            batch = genome_ids[i:i + GENOME_ID_BATCH]
            try:
                rows = fetch_batch(batch)
            except urllib.error.URLError as e:
                print(f"  batch {i}-{i+len(batch)}: FAILED ({e}), skipping")
                continue

            for r in rows:
                gene = r.get("gene", "").strip()
                if not gene:
                    continue
                key = (r.get("genome_id"), gene, r.get("evidence"))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                writer.writerow({
                    "genome_id": r.get("genome_id", ""),
                    "gene": gene,
                    "evidence": r.get("evidence", ""),
                    "product": r.get("product", ""),
                    "function": r.get("function", ""),
                    "antibiotics_class": r.get("antibiotics_class", ""),
                    "antibiotics": r.get("antibiotics", ""),
                })
                n_written += 1

            done = min(i + GENOME_ID_BATCH, len(genome_ids))
            print(f"  {done}/{len(genome_ids)} genomes queried, "
                  f"{n_written} gene rows written so far")

    print(f"\nDone. Wrote {n_written} gene rows to {out_path}")


if __name__ == "__main__":
    main()
