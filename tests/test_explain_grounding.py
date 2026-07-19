"""
Tests for explain.py's grounding/refusal guarantee — the core safety
property of the whole explanation layer: a gene without a verified
GENE_REFERENCE entry must NEVER reach the LLM. This is meant to be a
hard, code-level guarantee, not just a prompt instruction, so these tests
assert on whether the (mocked) API was called at all, not just on the
text that came back.
"""

import pytest


GROUNDED_GENE_VARIANTS = [
    # (pasted/detected name, expected GENE_REFERENCE key it should match)
    ("blaNDM-1", "blaNDM"),
    ("blaTEM-1", "blaTEM"),
    ("blaSHV-12", "blaSHV"),
    ("blaCTXM-15", "blaCTXM"),
    ("CTX-M-15", "CTX-M"),
    ("CTX-M family", "CTX-M"),
    ("TEM-1", "TEM"),
    ("TEM family", "TEM"),
    ("OXA-48 family", "OXA-48"),
    ("CMY-2", "CMY"),
    ("CMY/CMY-2/CFE/LAT family", "CMY"),
    ("ompF", "ompF"),
]

UNGROUNDED_GENES = [
    "blaT-6",
    "smeA",
    "bla",          # generic, deliberately excluded per explain.py's comment
    "sul1",
    "sul2",
    "tetC",
    "blaOXA-99-madeup",  # not a real gene, should never match anything
]


class TestLookupReference:
    """lookup_reference is pure logic — no API involved, no mocking needed."""

    @pytest.mark.parametrize("gene_name,expected_key", GROUNDED_GENE_VARIANTS)
    def test_grounded_genes_match(self, gene_name, expected_key):
        import explain
        ref = explain.lookup_reference(gene_name)
        assert ref is not None, f"expected {gene_name!r} to match a GENE_REFERENCE entry"
        assert "mechanism" in ref and "source" in ref

    @pytest.mark.parametrize("gene_name", UNGROUNDED_GENES)
    def test_ungrounded_genes_return_none(self, gene_name):
        """This is the regression guard on the refusal boundary: if someone
        loosens the matching logic or adds a careless GENE_REFERENCE entry
        later, this test catches genes that should stay refused suddenly
        matching something."""
        import explain
        assert explain.lookup_reference(gene_name) is None


class TestExplainGeneHardRefusal:
    """The key safety property: explain_gene() must not just SAY it won't
    guess for an ungrounded gene — it must never call the API at all in
    that case. Verified here via the mock's call count, not just the
    returned text."""

    @pytest.mark.parametrize("gene_name", UNGROUNDED_GENES)
    def test_api_never_called_for_ungrounded_gene(self, gene_name, mock_openai_client):
        import explain
        result = explain.explain_gene(gene_name, "Ampicillin", "No-Call")
        mock_openai_client.assert_not_called()
        assert "No verified reference" in result

    @pytest.mark.parametrize("gene_name,expected_key", GROUNDED_GENE_VARIANTS)
    def test_api_is_called_for_grounded_gene(self, gene_name, expected_key, mock_openai_client):
        import explain
        result = explain.explain_gene(gene_name, "Ampicillin", "Likely Resistant")
        mock_openai_client.assert_called_once()
        assert result == "This is a mocked LLM response."

    def test_grounded_gene_prompt_contains_the_reference_mechanism_text(self, mock_openai_client):
        """Confirms the actual reference text (not the LLM's own knowledge)
        is what gets sent as grounding material."""
        import explain
        explain.explain_gene("blaNDM-1", "Ampicillin", "Likely Resistant")
        sent_messages = mock_openai_client.call_args.kwargs["messages"]
        user_content = sent_messages[1]["content"]
        assert "Metallo-beta-lactamase" in user_content  # from GENE_REFERENCE["blaNDM"]["mechanism"]
        assert "NCBI Reference Gene Catalog" in user_content


class TestAnswerQuestion:
    """answer_question() always calls the API (no grounding-table gate to
    short-circuit on) — this is a known, disclosed asymmetry versus
    explain_gene()'s hard refusal. Tests here just confirm the evidence
    dict is passed through faithfully, not that grounding is enforced."""

    def test_calls_api_with_evidence_in_prompt(self, mock_openai_client):
        import explain
        evidence = {
            "detected_genes": "CTX-M-15, TEM-1",
            "probability": "0.89",
            "verdict": "Likely Resistant",
            "no_call_low": 0.4,
            "no_call_high": 0.6,
        }
        explain.answer_question("Why is this resistant?", evidence)
        mock_openai_client.assert_called_once()
        sent_messages = mock_openai_client.call_args.kwargs["messages"]
        user_content = sent_messages[1]["content"]
        assert "CTX-M-15, TEM-1" in user_content
        assert "0.89" in user_content


class TestSummarizeDrugPanel:
    """Covers the safety boundary described in the function's own
    docstring: never rank drugs, never recommend, always disclose
    lab-confirmation requirement. Since only ONE definition of this
    function should exist now (the duplicate found during exploration
    was removed as part of this test-suite work), a basic call test also
    doubles as a regression check that the dedupe didn't break anything."""

    def test_empty_results_short_circuits_without_calling_api(self, mock_openai_client):
        import explain
        result = explain.summarize_drug_panel("TEST.001", [])
        mock_openai_client.assert_not_called()
        assert result == "No drug results available to summarize."

    def test_calls_api_and_system_prompt_forbids_ranking_and_recommending(self, mock_openai_client):
        import explain
        drug_results = [
            {"drug_name": "Ampicillin", "verdict": "Likely Resistant",
             "probability": 0.89, "evidence": "Known resistance gene(s) detected: CTX-M-15"},
            {"drug_name": "Ampicillin/Sulbactam", "verdict": "No-Call",
             "probability": 0.52, "evidence": "No known resistance gene detected in this dataset"},
        ]
        explain.summarize_drug_panel("TEST.001", drug_results)
        mock_openai_client.assert_called_once()

        sent_messages = mock_openai_client.call_args.kwargs["messages"]
        system_content = sent_messages[0]["content"]
        # Regression guard on the actual safety rules, not just "it was called"
        assert "never rank" in system_content.lower() or "rank the drugs" in system_content.lower()
        assert "recommend" in system_content.lower()
        assert "laboratory" in system_content.lower()

    def test_per_drug_results_appear_in_the_user_prompt(self, mock_openai_client):
        import explain
        drug_results = [
            {"drug_name": "Ampicillin", "verdict": "Likely Resistant",
             "probability": 0.89, "evidence": "Known resistance gene(s) detected: CTX-M-15"},
        ]
        explain.summarize_drug_panel("TEST.001", drug_results)
        sent_messages = mock_openai_client.call_args.kwargs["messages"]
        user_content = sent_messages[1]["content"]
        assert "Ampicillin" in user_content
        assert "0.89" in user_content
        assert "CTX-M-15" in user_content


def test_summarize_drug_panel_is_defined_exactly_once():
    """Regression test for the duplicate-definition bug found during
    exploration: explain.py used to define summarize_drug_panel twice
    (identical bodies, second silently shadowing the first). This asserts
    the dedupe stuck — if the duplicate reappears, Python doesn't error on
    it (the second def just wins silently), so this needs an explicit
    source-level check rather than relying on import-time failure."""
    import ast
    import explain

    with open(explain.__file__) as f:
        tree = ast.parse(f.read())

    definitions = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "summarize_drug_panel"
    ]
    assert len(definitions) == 1, (
        f"expected exactly one summarize_drug_panel definition, found {len(definitions)}"
    )
