"""
Tests for fetch_genes_ftps.py's parse_amr_rows — the pure function that
filters a genome's raw .spgene.tab content down to only rows tagged
property == "Antibiotic Resistance". This is the ~10x noise-reduction step
found and relied on this session (2 genomes had 6,129 total specialty-gene
rows; only ~580 were AMR-tagged) — Drug Target and Virulence Factor rows
must never leak through.
"""

HEADER = [
    "genome_id", "genome_name", "patric_id", "refseq_locus_tag",
    "alt_locus_tag", "gene", "product", "property", "source",
    "evidence", "source_id", "organism", "function",
    "classification", "pmid", "query_coverage",
    "subject_coverage", "identity", "e_value",
]


def make_row(genome_id="G1", gene="CTX-M-15", property_="Antibiotic Resistance"):
    """Builds one raw tab-separated data line matching HEADER's column order."""
    fields = {
        "genome_id": genome_id, "genome_name": "Test genome", "patric_id": "p1",
        "refseq_locus_tag": "rlt1", "alt_locus_tag": "", "gene": gene,
        "product": "Test product", "property": property_, "source": "CARD",
        "evidence": "BLASTP", "source_id": "sid1", "organism": "E. coli",
        "function": "test function", "classification": "", "pmid": "",
        "query_coverage": "100", "subject_coverage": "100",
        "identity": "100", "e_value": "0",
    }
    return "\t".join(fields[col] for col in HEADER)


class TestParseAmrRows:
    def test_keeps_only_antibiotic_resistance_rows(self):
        import fetch_genes_ftps as ftps

        raw = "\n".join([
            make_row(gene="CTX-M-15", property_="Antibiotic Resistance"),
            make_row(gene="fabI", property_="Drug Target"),
            make_row(gene="fimA", property_="Virulence Factor"),
            make_row(gene="TEM-1", property_="Antibiotic Resistance"),
        ])
        rows = ftps.parse_amr_rows(raw, HEADER)
        genes = [r["gene"] for r in rows]
        assert genes == ["CTX-M-15", "TEM-1"]

    def test_empty_input_returns_empty_list(self):
        import fetch_genes_ftps as ftps

        assert ftps.parse_amr_rows("", HEADER) == []

    def test_no_amr_rows_returns_empty_list(self):
        import fetch_genes_ftps as ftps

        raw = "\n".join([
            make_row(gene="fabI", property_="Drug Target"),
            make_row(gene="fimA", property_="Virulence Factor"),
        ])
        assert ftps.parse_amr_rows(raw, HEADER) == []

    def test_header_line_in_raw_text_is_harmlessly_excluded(self):
        """
        Documents non-obvious current behavior: parse_amr_rows is called
        with the FULL raw file content (including the source file's own
        tab-separated header line) and a hardcoded `header` list passed as
        `fieldnames=` to csv.DictReader. Because `fieldnames` is given
        explicitly, DictReader does NOT auto-skip the first line as a
        header — it parses it as a data row too, where every field's value
        becomes literally its own column name (e.g. {"property": "property"}).
        This happens to be harmless here ONLY because "property" != "Antibiotic
        Resistance", so that synthetic row gets filtered out by the same
        check as any other non-AMR row. Pinned here so a future change to
        the filter condition doesn't silently let a garbage row through.
        """
        import fetch_genes_ftps as ftps

        raw_with_own_header = "\t".join(HEADER) + "\n" + make_row(gene="CTX-M-15")
        rows = ftps.parse_amr_rows(raw_with_own_header, HEADER)
        assert len(rows) == 1
        assert rows[0]["gene"] == "CTX-M-15"

    def test_preserves_all_columns_from_header(self):
        import fetch_genes_ftps as ftps

        raw = make_row(gene="CTX-M-15", genome_id="562.29007")
        rows = ftps.parse_amr_rows(raw, HEADER)
        assert len(rows) == 1
        assert set(rows[0].keys()) == set(HEADER)
        assert rows[0]["genome_id"] == "562.29007"
