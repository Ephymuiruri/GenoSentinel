"""
Tests for app.py's gene-matching logic: detected_gene_names, evidence_tag,
and match_pasted_genes (the pasted-gene-list feature, extracted from
module-level Streamlit code into a pure function as part of this test-suite
work — see the plan's refactor note).
"""

import pandas as pd
import pytest


GENE_COLS = ["has_CTX-M-15", "has_TEM-1", "has_ompF", "has_sul1"]


class TestDetectedGeneNames:
    def test_strips_has_prefix(self):
        import app
        row = pd.Series({"has_CTX-M-15": 1, "has_TEM-1": 0, "has_ompF": 1, "has_sul1": 0})
        result = app.detected_gene_names(row, GENE_COLS)
        assert result == ["CTX-M-15", "ompF"]

    def test_no_genes_detected(self):
        import app
        row = pd.Series({c: 0 for c in GENE_COLS})
        assert app.detected_gene_names(row, GENE_COLS) == []

    def test_all_genes_detected(self):
        import app
        row = pd.Series({c: 1 for c in GENE_COLS})
        result = app.detected_gene_names(row, GENE_COLS)
        assert set(result) == {"CTX-M-15", "TEM-1", "ompF", "sul1"}


class TestEvidenceTag:
    def test_with_detected_genes(self):
        import app
        row = pd.Series({"has_CTX-M-15": 1, "has_TEM-1": 0, "has_ompF": 0, "has_sul1": 0})
        tag = app.evidence_tag(row, GENE_COLS)
        assert tag == "Known resistance gene(s) detected: CTX-M-15"

    def test_no_genes(self):
        import app
        row = pd.Series({c: 0 for c in GENE_COLS})
        tag = app.evidence_tag(row, GENE_COLS)
        assert tag == "No known resistance gene detected in this dataset"


class TestMatchPastedGenes:
    """The extracted pure function backing the "paste a gene list" UI
    feature. Matching is case-insensitive EXACT match on the bare gene
    name — not substring matching."""

    def test_exact_match_comma_separated(self):
        import app
        row, unmatched = app.match_pasted_genes("CTX-M-15, TEM-1", GENE_COLS)
        assert row["has_CTX-M-15"] == 1
        assert row["has_TEM-1"] == 1
        assert row["has_ompF"] == 0
        assert row["has_sul1"] == 0
        assert unmatched == []

    def test_newline_separated(self):
        import app
        row, unmatched = app.match_pasted_genes("CTX-M-15\nTEM-1\nompF", GENE_COLS)
        assert row["has_CTX-M-15"] == 1
        assert row["has_TEM-1"] == 1
        assert row["has_ompF"] == 1
        assert unmatched == []

    def test_case_insensitive_match(self):
        import app
        row, unmatched = app.match_pasted_genes("ctx-m-15, TEM-1", GENE_COLS)
        assert row["has_CTX-M-15"] == 1
        assert row["has_TEM-1"] == 1
        assert unmatched == []

    def test_unmatched_gene_is_reported_not_silently_dropped(self):
        """This is the Gap-1 regression test — a gene the model wasn't
        trained on must show up in `unmatched`, never just vanish."""
        import app
        row, unmatched = app.match_pasted_genes(
            "CTX-M-15, blaOXA-99-madeup, ompF", GENE_COLS
        )
        assert row["has_CTX-M-15"] == 1
        assert row["has_ompF"] == 1
        assert unmatched == ["blaOXA-99-madeup"]

    def test_substring_is_not_a_match(self):
        """Matching must be exact, not substring — pasting "CTX-M" alone
        should NOT light up the "CTX-M-15" column; that would silently
        over-match a more specific real-world variant the model wasn't
        actually trained to recognize under that exact name."""
        import app
        row, unmatched = app.match_pasted_genes("CTX-M", GENE_COLS)
        assert row["has_CTX-M-15"] == 0
        assert unmatched == ["CTX-M"]

    def test_empty_input(self):
        import app
        row, unmatched = app.match_pasted_genes("", GENE_COLS)
        assert all(row[c] == 0 for c in GENE_COLS)
        assert unmatched == []

    def test_whitespace_and_blank_tokens_ignored(self):
        import app
        row, unmatched = app.match_pasted_genes("CTX-M-15,  , \n\nTEM-1", GENE_COLS)
        assert row["has_CTX-M-15"] == 1
        assert row["has_TEM-1"] == 1
        assert unmatched == []
