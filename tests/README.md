# Genome Firewall — Test Suite

## Running the tests

```bash
source venv/bin/activate
pytest
```

All tests run offline — no real network calls to OpenAI or BV-BRC happen in the standard run (both are mocked; see `conftest.py`).

## Generating a coverage / results report

```bash
pytest --cov=. --cov-report=html --junitxml=report.xml
```

This produces:
- `htmlcov/index.html` — browsable coverage report (open in a browser)
- `report.xml` — CI-standard JUnit results, importable by most CI dashboards

## What's covered

| File | What it tests |
|---|---|
| `test_classify.py` | The three separate `classify()` implementations (`app.py`, `predictor.py`, `predictor_v2.py`) — pinned as-is (different string casing by design decision, not unified) |
| `test_gene_matching.py` | `app.py`'s `detected_gene_names`, `evidence_tag`, and `match_pasted_genes` (the "paste a gene list" feature) |
| `test_explain_grounding.py` | **The core safety test** — confirms `explain.py` never calls the OpenAI API for a gene without a verified `GENE_REFERENCE` entry, and that the multi-drug summarizer's system prompt actually forbids ranking/recommending |
| `test_rebuild_training_table.py` | Label-conflict resolution and gene-union logic from `rebuild_training_table.py`, including a documented known bug (see the test's docstring) |
| `test_ftps_parsing.py` | `fetch_genes_ftps.py`'s AMR-row filtering (the ~10x noise-reduction step) |
| `test_fetch_genes_api.py` / `test_fetch_genes_ftps.py` | Network/subprocess-calling code, fully mocked — covers the `limit(a,b)` pagination-index quirk and retry logic |
| `test_model_validation.py` | Model-performance validation against **two ground-truth types**: textbook `GENE_REFERENCE` mechanisms (synthetic gene vectors) and real BV-BRC lab-confirmed genomes (cached fixture, fetched once — see below) |

## The model-validation fixture

`tests/fixtures/known_gene_cases.json` contains real gene data for two hand-picked, real BV-BRC genome IDs (one lab-confirmed Resistant, one lab-confirmed Susceptible), fetched **once** via the trusted BV-BRC FTPS pipeline and committed to the repo — the standard test run never re-fetches this live.

To regenerate it (only needed if you want fresh genome examples):

```bash
python3 tests/fixtures/generate_model_validation_fixtures.py
```

This is a deliberate one-off script, not run automatically by pytest.
