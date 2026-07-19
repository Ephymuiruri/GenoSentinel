"""
Regression tests for the three separate classify() implementations
(app.py, predictor.py, predictor_v2.py). All three use the same 0.4/0.6
no-call thresholds, but were written independently during the hackathon
and return different string casing/formats.

Per an explicit decision made during planning: this suite PINS each
module's current behavior exactly as-is, rather than unifying them into
one shared implementation. If someone later refactors these into a common
module, these tests will fail and need deliberate updating — that's the
point of a regression test: it should catch drift, not silently pass
through a behavior change.
"""

import pytest


class TestAppClassify:
    """app.py: returns Title-Case strings, takes only `prob` (thresholds
    are fixed module constants, not parameters)."""

    def test_boundary_values(self):
        import app
        assert app.classify(0.39) == "Likely Susceptible"
        assert app.classify(0.40) == "No-Call"          # low bound, inclusive
        assert app.classify(0.50) == "No-Call"
        assert app.classify(0.60) == "No-Call"          # high bound, inclusive
        assert app.classify(0.61) == "Likely Resistant"

    def test_extremes(self):
        import app
        assert app.classify(0.0) == "Likely Susceptible"
        assert app.classify(1.0) == "Likely Resistant"


class TestPredictorClassify:
    """predictor.py (n=47 evaluator): returns lowercase snake_case strings,
    accepts optional low/high overrides."""

    def test_boundary_values(self):
        import predictor
        assert predictor.classify(0.39) == "likely_susceptible"
        assert predictor.classify(0.40) == "no_call"
        assert predictor.classify(0.50) == "no_call"
        assert predictor.classify(0.60) == "no_call"
        assert predictor.classify(0.61) == "likely_resistant"

    def test_custom_thresholds(self):
        import predictor
        # Confirms the low/high parameters actually take effect — app.py's
        # classify has no equivalent (thresholds are fixed constants there).
        assert predictor.classify(0.25, low=0.2, high=0.3) == "no_call"
        assert predictor.classify(0.15, low=0.2, high=0.3) == "likely_susceptible"
        assert predictor.classify(0.35, low=0.2, high=0.3) == "likely_resistant"


class TestPredictorV2Classify:
    """predictor_v2.py (n=1,556 evaluator): same lowercase snake_case
    convention as predictor.py — the two were kept consistent with each
    other, just not with app.py."""

    def test_boundary_values(self):
        import predictor_v2
        assert predictor_v2.classify(0.39) == "likely_susceptible"
        assert predictor_v2.classify(0.40) == "no_call"
        assert predictor_v2.classify(0.50) == "no_call"
        assert predictor_v2.classify(0.60) == "no_call"
        assert predictor_v2.classify(0.61) == "likely_resistant"

    def test_custom_thresholds(self):
        import predictor_v2
        assert predictor_v2.classify(0.25, low=0.2, high=0.3) == "no_call"


def test_all_three_agree_on_boundary_LOCATION_even_though_strings_differ():
    """Cross-module sanity check: even though the return strings differ,
    all three modules should agree on WHERE the no-call band starts and
    ends (0.4 and 0.6) — this catches the case where someone changes one
    module's threshold constant without updating the others."""
    import app
    import predictor
    import predictor_v2

    for prob in [0.4, 0.5, 0.6]:
        assert "no" in app.classify(prob).lower().replace("-", "_")
        assert predictor.classify(prob) == "no_call"
        assert predictor_v2.classify(prob) == "no_call"

    for prob in [0.39]:
        assert "susceptible" in app.classify(prob).lower()
        assert "susceptible" in predictor.classify(prob)
        assert "susceptible" in predictor_v2.classify(prob)

    for prob in [0.61]:
        assert "resistant" in app.classify(prob).lower()
        assert "resistant" in predictor.classify(prob)
        assert "resistant" in predictor_v2.classify(prob)
