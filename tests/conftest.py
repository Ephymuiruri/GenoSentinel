"""
Shared pytest fixtures for the Genome Firewall test suite.

Key design point: explain.py raises RuntimeError at import time if
OPENAI_API_KEY isn't set (see explain.py's module-level check). Since
app.py and summarizer_agent.py both import explain.py, ANY test that
imports any of these three modules would crash before the test even runs,
unless the env var is set first. The autouse fixture below runs before
every single test in the suite for exactly this reason — it's not specific
to explain.py's own tests.

No test in this suite makes a real OpenAI API call — see mock_openai_client
below, used by any test that exercises an LLM-calling code path.
"""

import sys
from pathlib import Path

import pytest

# Make the repo root importable (tests/ is one level below app.py, explain.py, etc.)
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def dummy_openai_key(monkeypatch):
    """Prevents explain.py's import-time RuntimeError in every test, not just
    ones that specifically exercise the LLM layer."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-for-pytest-not-real")


@pytest.fixture
def mock_openai_client(mocker):
    """
    Patches explain.client.chat.completions.create so tests never make a
    real network call to OpenAI. Returns the Mock object so a test can both
    assert call counts (e.g. "the API was never called for an ungrounded
    gene") and inspect what prompt was actually sent.

    Usage:
        def test_something(mock_openai_client):
            mock_openai_client.return_value = make_fake_response("some text")
            ...
            mock_openai_client.assert_called_once()
            sent_prompt = mock_openai_client.call_args.kwargs["messages"][1]["content"]
    """
    import explain  # imported here, after dummy_openai_key has already run

    mock = mocker.patch.object(explain.client.chat.completions, "create")
    mock.return_value = make_fake_response("This is a mocked LLM response.")
    return mock


def make_fake_response(text):
    """Builds a fake object shaped like OpenAI's ChatCompletion response,
    matching the .choices[0].message.content.strip() access pattern used
    throughout explain.py."""
    class FakeMessage:
        content = text

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    return FakeResponse()


@pytest.fixture
def small_training_table(tmp_path):
    """
    A tiny, hand-built training table (5 genomes) shaped exactly like
    data/training_table_with_all_genes.csv but small enough to reason about
    by hand in a test. Covers: a clear resistant+gene-positive case, a
    resistant+gene-negative case (the "no signal, correctly no-call" case
    found to be the majority pattern in the real data), a clean susceptible
    case, and a genome missing the sulbactam label (real data has this —
    not every genome was tested against every drug).

    Returns the path to the written CSV.
    """
    import pandas as pd

    rows = [
        {
            "Genome ID": "TEST.001", "label_ampicillin": "Resistant",
            "label_ampicillin_sulbactam": "Resistant",
            "has_CTX-M-15": 1, "has_TEM-1": 1, "has_ompF": 0, "has_sul1": 0,
        },
        {
            "Genome ID": "TEST.002", "label_ampicillin": "Resistant",
            "label_ampicillin_sulbactam": "",
            "has_CTX-M-15": 0, "has_TEM-1": 0, "has_ompF": 0, "has_sul1": 0,
        },
        {
            "Genome ID": "TEST.003", "label_ampicillin": "Susceptible",
            "label_ampicillin_sulbactam": "Susceptible",
            "has_CTX-M-15": 0, "has_TEM-1": 0, "has_ompF": 1, "has_sul1": 0,
        },
        {
            "Genome ID": "TEST.004", "label_ampicillin": "Resistant",
            "label_ampicillin_sulbactam": "Resistant",
            "has_CTX-M-15": 0, "has_TEM-1": 1, "has_ompF": 0, "has_sul1": 1,
        },
        {
            "Genome ID": "TEST.005", "label_ampicillin": "Susceptible",
            "label_ampicillin_sulbactam": "",
            "has_CTX-M-15": 0, "has_TEM-1": 0, "has_ompF": 1, "has_sul1": 0,
        },
    ]
    path = tmp_path / "small_training_table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
