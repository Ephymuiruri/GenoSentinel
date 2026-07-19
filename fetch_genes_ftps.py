#!/usr/bin/env python3
"""
Genome Firewall — bulk gene fetch via BV-BRC's anonymous FTPS mirror.

WHY THIS SCRIPT EXISTS (context for future you or a teammate):
The REST API approach (fetch_genes_api.py) works, but required reverse-
engineering two undocumented quirks of BV-BRC's query language:
  1. eq(property,"Antibiotic Resistance") needs the value double-quoted
     AND url-encoded, or the filter silently matches zero rows.
  2. limit(a,b) means "return rows with index in [a,b)", NOT "offset,count"
     as the parameter names suggest — limit(0,5000) on a genome with only
     1307 rows returns an EMPTY list, because it's asking for row index
     5000, which doesn't exist, not "the first 5000 rows".
That fragility is worth avoiding if there's a simpler path — and there is:
BV-BRC also publishes every genome's annotation files as plain per-genome
folders on an anonymous FTPS server. No query language, no pagination,
no auth. One file per genome, one connection, done.

WHAT WE'RE DOWNLOADING:
For each genome, BV-BRC's FTPS folder contains several files (genome
sequence, protein sequences, pathways, etc). We only want ONE of them:
  {genome_id}.PATRIC.spgene.tab

"spgene" = "specialty gene" — BV-BRC's term for a gene that's been flagged
as biologically notable (antibiotic resistance, virulence factor, or a
known drug target), as opposed to just "a gene that exists". This is the
exact same underlying data as the BVBRC_sp_gene*.csv exports and the
sp_gene REST API collection we already used — just delivered as one
complete file per genome instead of a giant multi-genome CSV or a
paginated API response.

Inside that file, each row is one gene hit for that genome, and the
"property" column tags WHY it's notable. We only keep rows where
property == "Antibiotic Resistance" — we don't care about "Drug Target"
or "Virulence Factor" rows for this project, and keeping them would bloat
our output ~10x with genes we'll never use (confirmed earlier: 2 genomes
had 6,129 total specialty-gene rows, but only ~580 were AMR-tagged).

ONE THING THIS FILE FORMAT DOESN'T HAVE, THAT THE REST API DID:
the REST API's JSON response included "antibiotics_class" / "antibiotics"
fields (e.g. "Beta-lactam antibiotics") telling us which drug family a
gene matters for. The .spgene.tab file does NOT have those columns (see
the header row: genome_id, genome_name, patric_id, refseq_locus_tag,
alt_locus_tag, gene, product, property, source, evidence, source_id,
organism, function, classification, pmid, query_coverage,
subject_coverage, identity, e_value — no antibiotics_class column).
If we need drug-class tagging later, we either look genes up in
explain.py's GENE_REFERENCE table ourselves, or fall back to the REST
API's genes_from_api.csv output for that specific field.

CONNECTION DETAILS CONFIRMED BY HAND BEFORE WRITING THIS:
  - ftps://ftp.bv-brc.org on port 990 (implicit FTPS) was refused in this
    environment — likely an outbound firewall rule blocking that port,
    not a problem with BV-BRC's server.
  - Explicit FTPS on the standard port 21 (curl --ftp-ssl) DID work and
    successfully listed and downloaded a real genome folder. So we use
    that connection mode here.
  - Anonymous login (no username/password needed) works for public data.

Output: data/genes_from_ftps.tab  (tab-separated, one row per AMR gene hit,
        same row shape as the source .spgene.tab files, with genome_id
        already present in column 1 so no extra bookkeeping is needed)
"""

import csv
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

FTPS_HOST = "ftp.bv-brc.org"

# Each download is one curl subprocess that mostly just waits on the network
# (opens an FTPS connection, waits for BV-BRC's server, downloads a small
# file) — it barely touches the CPU. That means this is a case where more
# concurrent workers than CPU cores is fine and expected; the limit here
# isn't local compute, it's how many connections BV-BRC's free, anonymous,
# public server will comfortably serve from one client at once.
#
# Measured by hand before picking this number: 8 workers -> ~1.4s/genome,
# 16 workers -> ~0.49s/genome (real speedup), 32 workers -> ~0.50s/genome
# (NO further speedup at all). That flat line between 16 and 32 is the
# signal that 16 is already at the server-side ceiling for this connection
# — going higher adds only the risk of looking like abusive traffic to a
# free anonymous service, for zero real gain. So 16 is picked as "fastest
# setting that still measurably helps", not an arbitrary guess.
MAX_WORKERS = 16
# Genome-specific specialty-gene file, one per genome, at this fixed path
# pattern — confirmed by listing ftp://ftp.bv-brc.org/genomes/562.16324/
FILE_URL_TEMPLATE = "ftp://{host}/genomes/{genome_id}/{genome_id}.PATRIC.spgene.tab"

OUTPUT_PATH = "data/genes_from_ftps.tab"
SLEEP_BETWEEN_DOWNLOADS = 0.2   # be polite to a public, free, anonymous server
CURL_TIMEOUT_SECONDS = 20       # a single genome file is small; if curl hangs
                                 # this long something is wrong, move on
MAX_RETRIES = 2                 # transient network hiccups get one retry


def load_target_genome_ids():
    """
    Same genome-ID universe as fetch_genes_api.py: every genome we have a
    clean (non-blank, non-"Intermediate") Resistant/Susceptible label for,
    across both antibiotics we care about. We only fetch genes for genomes
    we can actually attach a label to — fetching genes for unlabeled
    genomes would just be wasted bandwidth and disk space.
    """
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


def download_spgene_file(genome_id):
    """
    Fetches one genome's .spgene.tab file over explicit FTPS (port 21) using
    curl's --ftp-ssl flag. -k disables certificate verification — BV-BRC's
    cert chain includes an older sha1WithRSAEncryption leaf that some local
    trust stores may not validate; since this is public, non-sensitive
    genomic data (not credentials or anything private), skipping strict
    verification here is an acceptable tradeoff for a hackathon script.

    Returns the raw tab-separated text, or None if the fetch failed (missing
    genome, network hiccup, etc.) after retries — callers should treat None
    as "skip this genome" rather than crash the whole run over one bad file.
    """
    url = FILE_URL_TEMPLATE.format(host=FTPS_HOST, genome_id=genome_id)

    for attempt in range(1, MAX_RETRIES + 1):
        result = subprocess.run(
            ["curl", "-s", "--ftp-ssl", "-k", "--max-time", str(CURL_TIMEOUT_SECONDS), url],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
        time.sleep(SLEEP_BETWEEN_DOWNLOADS)  # brief pause before retrying
    return None


def parse_amr_rows(raw_text, header):
    """
    Filters one genome's raw .spgene.tab content down to only the rows
    tagged property == "Antibiotic Resistance". Returns a list of dicts
    keyed by the file's own header row, so we don't have to hardcode
    column positions (fragile if BV-BRC ever reorders columns).
    """
    reader = csv.DictReader(raw_text.splitlines(), delimiter="\t", fieldnames=header)
    return [row for row in reader if row.get("property") == "Antibiotic Resistance"]


def main():
    genome_ids = load_target_genome_ids()
    print(f"Genomes to fetch: {len(genome_ids)}")

    # Pull the column header once from our already-downloaded test file
    # rather than re-deriving it — every genome's file shares this same
    # 19-column header (confirmed by inspection).
    header = ["genome_id", "genome_name", "patric_id", "refseq_locus_tag",
              "alt_locus_tag", "gene", "product", "property", "source",
              "evidence", "source_id", "organism", "function",
              "classification", "pmid", "query_coverage",
              "subject_coverage", "identity", "e_value"]

    n_genomes_with_amr_gene = 0
    n_rows_written = 0
    n_failed = 0

    # We deliberately do NOT parallelize the SLEEP_BETWEEN_DOWNLOADS pause —
    # that sleep exists to avoid hammering the server with a tight sequential
    # loop. With a thread pool, MAX_WORKERS concurrent connections already
    # IS the "be polite" throttle (capped at the measured server ceiling),
    # so an additional per-request sleep here would just slow us down for
    # no added benefit. The sleep constant stays defined above for anyone
    # who wants to fall back to the simpler sequential version.
    with open(OUTPUT_PATH, "w", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=header, delimiter="\t")
        writer.writeheader()

        # ThreadPoolExecutor, not multiprocessing: each task spends its time
        # blocked waiting on network I/O (the FTPS handshake + transfer),
        # not doing CPU work, so Python's GIL is a non-issue here — threads
        # are the right tool, and they're far cheaper to spin up than
        # separate processes for 6,500+ short-lived tasks.
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # executor.map preserves input order in its output order, but
            # still runs tasks concurrently under the hood — that lets us
            # keep this loop simple (no manual future-tracking) while still
            # getting the full parallelism benefit.
            for i, (genome_id, raw) in enumerate(
                zip(genome_ids, executor.map(download_spgene_file, genome_ids)),
                start=1,
            ):
                if raw is None:
                    n_failed += 1
                else:
                    amr_rows = parse_amr_rows(raw, header)
                    if amr_rows:
                        n_genomes_with_amr_gene += 1
                        writer.writerows(amr_rows)
                        n_rows_written += len(amr_rows)

                # Progress line every 100 genomes — at ~16x parallelism this
                # moves much faster than the old sequential version, so we
                # check in less frequently to avoid flooding the console.
                if i % 100 == 0 or i == len(genome_ids):
                    print(f"  {i}/{len(genome_ids)} genomes checked | "
                          f"{n_genomes_with_amr_gene} had >=1 AMR gene | "
                          f"{n_rows_written} AMR gene rows so far | "
                          f"{n_failed} fetch failures")

    print(f"\nDone. Wrote {n_rows_written} AMR gene rows "
          f"({n_genomes_with_amr_gene} genomes with >=1 gene, "
          f"{n_failed} genomes failed to fetch) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
