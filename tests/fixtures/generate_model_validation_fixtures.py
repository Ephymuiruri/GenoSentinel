#!/usr/bin/env python3
"""
ONE-OFF fixture generation script — NOT run automatically by pytest.

Fetches real gene data for a small, hand-picked set of real BV-BRC genome
IDs via the already-validated, trusted-source FTPS pipeline
(fetch_genes_ftps.download_spgene_file / parse_amr_rows — same functions
used to build the real training data this session, no new fetch mechanism
invented here), and writes the result to a committed fixture file:
tests/fixtures/known_gene_cases.json.

Why fetch-once-cache-as-fixture rather than live-fetch-every-test-run:
BV-BRC is a free, public server — the standard test suite should never
depend on network access or risk hammering it on every CI run. This
script is the deliberate, occasional exception: run it by hand
(`python3 tests/fixtures/generate_model_validation_fixtures.py`) whenever
the fixture needs refreshing, then commit the resulting JSON. The actual
pytest suite (tests/test_model_validation.py) only ever reads that
committed file.

Genome selection (both confirmed by manually inspecting
data/training_table_with_all_genes.csv before picking):
  - 562.144151: real BV-BRC lab-confirmed AMPICILLIN RESISTANT genome,
    carries "OXA-48"/"OXA-48 family" — a beta-lactamase with a verified
    entry in explain.py's GENE_REFERENCE (breaks down ampicillin, poorly
    inhibited by sulbactam). This is the "known gene -> known verdict"
    textbook-mechanism ground truth case.
  - 562.145036: real BV-BRC lab-confirmed AMPICILLIN SUSCEPTIBLE genome,
    manually confirmed to carry ZERO beta-lactamase-family genes (no
    CTX-M/TEM/OXA-48/CMY/NDM) among its 131 real AMR-tagged gene hits —
    a genuinely clean susceptible case, notably rarer in this dataset
    than expected (most "Susceptible"-labeled genomes still carry SOME
    gene with a bla-like name from housekeeping/intrinsic annotations;
    this one was hand-verified not to).
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import fetch_genes_ftps as ftps  # noqa: E402


CASES = [
    {
        "genome_id": "562.144151",
        "real_lab_label_ampicillin": "Resistant",
        "note": (
            "Real BV-BRC lab-confirmed Resistant genome carrying OXA-48/"
            "OXA-48 family, a documented beta-lactamase (see GENE_REFERENCE "
            "in explain.py). Ground truth: textbook mechanism + real label agree."
        ),
    },
    {
        "genome_id": "562.145036",
        "real_lab_label_ampicillin": "Susceptible",
        "note": (
            "Real BV-BRC lab-confirmed Susceptible genome, manually verified "
            "to carry zero beta-lactamase-family genes among its 131 real "
            "AMR-tagged hits. Rarer than expected in this dataset (see the "
            "test file's docstring on why a real-data \"clean susceptible\" "
            "case is asserted more loosely than the textbook case)."
        ),
    },
]


def main():
    output = []
    for case in CASES:
        genome_id = case["genome_id"]
        print(f"Fetching {genome_id} from BV-BRC FTPS (trusted source)...")
        raw = ftps.download_spgene_file(genome_id)
        if raw is None:
            print(f"  FAILED to fetch {genome_id} — skipping, not writing a fixture for it")
            continue

        header = raw.splitlines()[0].split("\t")
        amr_rows = ftps.parse_amr_rows(raw, header)
        genes = sorted({row["gene"] for row in amr_rows if row.get("gene")})
        print(f"  Fetched {len(amr_rows)} AMR rows, {len(genes)} distinct genes")

        output.append({
            "genome_id": genome_id,
            "genes": genes,
            "real_lab_label_ampicillin": case["real_lab_label_ampicillin"],
            "note": case["note"],
            "source": "BV-BRC anonymous FTPS mirror (ftp.bv-brc.org), Antibiotic Resistance-tagged rows only",
        })

    out_path = Path(__file__).parent / "known_gene_cases.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote {len(output)} case(s) to {out_path}")


if __name__ == "__main__":
    main()
