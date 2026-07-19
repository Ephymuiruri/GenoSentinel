"""
Tests for rebuild_training_table.py's load_labels / load_genes_from_api /
load_genes_from_ftps — the logic that unions BV-BRC's REST API and FTPS
gene fetches against clean Resistant/Susceptible labels.

rebuild_training_table.py's module-level code has no `if __name__` guard
around a print-only summary block, but main() itself IS gated — so
`import rebuild_training_table` is safe (doesn't run main(), doesn't touch
the real multi-megabyte data files).
"""

import csv

import pytest


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


LABEL_FIELDNAMES = ["Genome ID", "Resistant Phenotype", "Laboratory Typing Method"]


class TestLoadLabels:
    def test_keeps_only_resistant_and_susceptible(self, tmp_path):
        import rebuild_training_table as rtt

        path = tmp_path / "labels.csv"
        write_csv(path, LABEL_FIELDNAMES, [
            {"Genome ID": "G1", "Resistant Phenotype": "Resistant", "Laboratory Typing Method": "MIC"},
            {"Genome ID": "G2", "Resistant Phenotype": "Susceptible", "Laboratory Typing Method": "MIC"},
            {"Genome ID": "G3", "Resistant Phenotype": "Intermediate", "Laboratory Typing Method": "MIC"},
            {"Genome ID": "G4", "Resistant Phenotype": "", "Laboratory Typing Method": ""},
        ])
        labels = rtt.load_labels(str(path))
        assert labels == {"G1": "Resistant", "G2": "Susceptible"}

    def test_strips_quoted_genome_id(self, tmp_path):
        import rebuild_training_table as rtt

        path = tmp_path / "labels.csv"
        write_csv(path, LABEL_FIELDNAMES, [
            {"Genome ID": '"G1"', "Resistant Phenotype": "Resistant", "Laboratory Typing Method": "MIC"},
        ])
        labels = rtt.load_labels(str(path))
        assert labels == {"G1": "Resistant"}

    def test_duplicate_genome_new_confirmatory_overrides(self, tmp_path):
        """Documented, intended behavior: when the SAME genome appears twice
        with conflicting phenotypes, and the second (later) row used a
        confirmatory method (Broth dilution/MIC), it overrides the first."""
        import rebuild_training_table as rtt

        path = tmp_path / "labels.csv"
        write_csv(path, LABEL_FIELDNAMES, [
            {"Genome ID": "G1", "Resistant Phenotype": "Susceptible", "Laboratory Typing Method": "Disk diffusion"},
            {"Genome ID": "G1", "Resistant Phenotype": "Resistant", "Laboratory Typing Method": "MIC"},
        ])
        labels = rtt.load_labels(str(path))
        assert labels["G1"] == "Resistant"

    def test_duplicate_genome_known_bug_prev_method_assumed_disk_diffusion(self, tmp_path):
        """
        REGRESSION-PINS A KNOWN BUG, does not endorse it as correct:
        load_labels() hardcodes `prev_method = 'Disk diffusion'` (see
        rebuild_training_table.py) instead of tracking what method actually
        produced the currently-stored label. So if the FIRST row seen for a
        genome was already confirmatory (MIC) and a LATER conflicting row is
        Disk diffusion (non-confirmatory), the code still treats the
        previous entry as if it were Disk diffusion and does NOT protect
        the earlier MIC-backed result from being silently overwritten by a
        worse-quality later reading, because `is_new_conf` is False here so
        the override is correctly skipped in THIS specific order — but the
        bug means the function can never actually detect a real
        "previous was already confirmatory" case, it just always assumes
        the opposite. This test locks in the current (buggy) code path so a
        future fix is a deliberate, visible change here, not silent drift.
        """
        import rebuild_training_table as rtt

        path = tmp_path / "labels.csv"
        write_csv(path, LABEL_FIELDNAMES, [
            {"Genome ID": "G1", "Resistant Phenotype": "Resistant", "Laboratory Typing Method": "MIC"},
            {"Genome ID": "G1", "Resistant Phenotype": "Susceptible", "Laboratory Typing Method": "Disk diffusion"},
        ])
        labels = rtt.load_labels(str(path))
        # Current (buggy) behavior: new row is NOT confirmatory, so it does not
        # override -- the MIC-backed "Resistant" survives, but only by luck of
        # this particular ordering, not because the code correctly identified
        # the first row as confirmatory.
        assert labels["G1"] == "Resistant"

    def test_agreeing_duplicates_keep_the_shared_value(self, tmp_path):
        import rebuild_training_table as rtt

        path = tmp_path / "labels.csv"
        write_csv(path, LABEL_FIELDNAMES, [
            {"Genome ID": "G1", "Resistant Phenotype": "Resistant", "Laboratory Typing Method": "Disk diffusion"},
            {"Genome ID": "G1", "Resistant Phenotype": "Resistant", "Laboratory Typing Method": "MIC"},
        ])
        labels = rtt.load_labels(str(path))
        assert labels["G1"] == "Resistant"


class TestLoadGenesFromApi:
    def test_basic_union_by_genome(self, tmp_path):
        import rebuild_training_table as rtt

        path = tmp_path / "genes_api.csv"
        write_csv(path, ["genome_id", "gene"], [
            {"genome_id": "G1", "gene": "CTX-M-15"},
            {"genome_id": "G1", "gene": "TEM-1"},
            {"genome_id": "G2", "gene": "sul1"},
        ])
        genes = rtt.load_genes_from_api(str(path))
        assert genes["G1"] == {"CTX-M-15", "TEM-1"}
        assert genes["G2"] == {"sul1"}

    def test_blank_and_nan_genes_excluded(self, tmp_path):
        import rebuild_training_table as rtt

        path = tmp_path / "genes_api.csv"
        write_csv(path, ["genome_id", "gene"], [
            {"genome_id": "G1", "gene": ""},
            {"genome_id": "G1", "gene": "nan"},
            {"genome_id": "G1", "gene": "CTX-M-15"},
        ])
        genes = rtt.load_genes_from_api(str(path))
        assert genes["G1"] == {"CTX-M-15"}


class TestLoadGenesFromFtps:
    def test_tab_delimited_union_by_genome(self, tmp_path):
        import rebuild_training_table as rtt

        path = tmp_path / "genes_ftps.tab"
        with open(path, "w", newline="") as f:
            f.write("genome_id\tgene\n")
            f.write("G1\tCTX-M-15\n")
            f.write("G1\tompF\n")
            f.write("G2\ttetC\n")
        genes = rtt.load_genes_from_ftps(str(path))
        assert genes["G1"] == {"CTX-M-15", "ompF"}
        assert genes["G2"] == {"tetC"}
