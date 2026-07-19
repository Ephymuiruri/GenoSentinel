"""
Tests for fetch_genes_api.py's fetch_page/fetch_batch — mocked against
urllib.request.urlopen so no real network call ever reaches BV-BRC's
server in the standard test run.

The main thing worth protecting here: limit(a,b) on BV-BRC's API means
"rows from index a up to index b", NOT "offset,count" as the parameter
names would suggest to most people (this was reverse-engineered by hand
during the session, after limit(0,5000) silently returned [] for a
genome with only 1307 total rows). fetch_batch's pagination-termination
logic depends on getting this right, or it either loops forever or stops
one page too early.
"""

import json

import pytest


class FakeHTTPResponse:
    """Minimal stand-in for the object urllib.request.urlopen returns,
    supporting the `with urlopen(...) as resp:` context-manager usage and
    the .headers.get(...) / .read() calls fetch_page makes on it."""

    def __init__(self, body_rows, content_range):
        self._body = json.dumps(body_rows).encode()
        self.headers = {"Content-Range": content_range}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


class TestFetchPage:
    def test_parses_rows_and_total_from_content_range(self, mocker):
        import fetch_genes_api as api

        fake_rows = [{"genome_id": "G1", "gene": "CTX-M-15"}]
        mocker.patch(
            "fetch_genes_api.urllib.request.urlopen",
            return_value=FakeHTTPResponse(fake_rows, "items 0-1/1"),
        )
        rows, total = api.fetch_page(["G1"], 0)
        assert rows == fake_rows
        assert total == 1

    def test_empty_body_returns_empty_list(self, mocker):
        import fetch_genes_api as api

        mocker.patch(
            "fetch_genes_api.urllib.request.urlopen",
            return_value=FakeHTTPResponse([], "items 5000-5000/1307"),
        )
        rows, total = api.fetch_page(["G1"], 5000)
        # This is the exact real-world case that revealed the limit()
        # semantics bug: asking for index 5000 on a 1307-row result set
        # returns an empty page, NOT an error.
        assert rows == []
        assert total == 1307

    def test_missing_content_range_yields_none_total(self, mocker):
        import fetch_genes_api as api

        mocker.patch(
            "fetch_genes_api.urllib.request.urlopen",
            return_value=FakeHTTPResponse([{"gene": "x"}], ""),
        )
        rows, total = api.fetch_page(["G1"], 0)
        assert total is None

    def test_url_uses_index_range_not_offset_count(self, mocker):
        """Direct regression test on the limit(start, end) semantics —
        confirms fetch_page builds `end = start + PAGE_SIZE`, not
        `end = PAGE_SIZE` (which would be the "offset,count" reading)."""
        import fetch_genes_api as api

        captured_urls = []

        def fake_urlopen(req, timeout=None):
            captured_urls.append(req.full_url)
            return FakeHTTPResponse([], "items 10-20/1307")

        mocker.patch("fetch_genes_api.urllib.request.urlopen", side_effect=fake_urlopen)
        api.fetch_page(["G1"], 10)
        assert f"limit(10,{10 + api.PAGE_SIZE})" in captured_urls[0]


class TestFetchBatch:
    def test_single_page_stops_when_total_reached(self, mocker):
        import fetch_genes_api as api

        fake_rows = [{"genome_id": "G1", "gene": "CTX-M-15"}]
        mocker.patch(
            "fetch_genes_api.fetch_page",
            return_value=(fake_rows, len(fake_rows)),
        )
        mocker.patch("fetch_genes_api.time.sleep")  # skip the real 0.3s delay in tests
        result = api.fetch_batch(["G1"])
        assert result == fake_rows

    def test_multi_page_pagination_terminates_correctly(self, mocker):
        """Simulates a batch whose total (25) exceeds one page's worth of
        rows (10 per page here), confirming fetch_batch keeps requesting
        until start + len(rows) >= total, then stops — this is the exact
        loop condition that depends on limit()'s index-range semantics."""
        import fetch_genes_api as api

        page_1 = [{"gene": f"g{i}"} for i in range(10)]
        page_2 = [{"gene": f"g{i}"} for i in range(10, 20)]
        page_3 = [{"gene": f"g{i}"} for i in range(20, 25)]

        call_count = {"n": 0}

        def fake_fetch_page(genome_ids_batch, start):
            call_count["n"] += 1
            if start == 0:
                return page_1, 25
            elif start == 10:
                return page_2, 25
            elif start == 20:
                return page_3, 25
            raise AssertionError(f"unexpected start={start}, pagination did not terminate")

        mocker.patch("fetch_genes_api.fetch_page", side_effect=fake_fetch_page)
        mocker.patch("fetch_genes_api.time.sleep")
        result = api.fetch_batch(["G1"])
        assert len(result) == 25
        assert call_count["n"] == 3  # exactly 3 pages, no infinite loop, no early stop

    def test_empty_first_page_stops_immediately(self, mocker):
        import fetch_genes_api as api

        mocker.patch("fetch_genes_api.fetch_page", return_value=([], 0))
        mocker.patch("fetch_genes_api.time.sleep")
        result = api.fetch_batch(["G1"])
        assert result == []


class TestLoadLabelGenomeIds:
    def test_filters_and_sorts(self, tmp_path, monkeypatch):
        import csv
        import fetch_genes_api as api

        (tmp_path / "data").mkdir()
        amp_path = tmp_path / "data" / "BVBRC_genome_ampicillin.csv"
        sulb_path = tmp_path / "data" / "BVBRC_genome_ampicillin_sulbactum.csv"

        with open(amp_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["Genome ID", "Resistant Phenotype"])
            w.writeheader()
            w.writerow({"Genome ID": "G2", "Resistant Phenotype": "Resistant"})
            w.writerow({"Genome ID": "G1", "Resistant Phenotype": "Susceptible"})
            w.writerow({"Genome ID": "G3", "Resistant Phenotype": "Intermediate"})

        with open(sulb_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["Genome ID", "Resistant Phenotype"])
            w.writeheader()
            w.writerow({"Genome ID": "G4", "Resistant Phenotype": "Resistant"})

        monkeypatch.chdir(tmp_path)
        ids = api.load_label_genome_ids()
        assert ids == ["G1", "G2", "G4"]  # sorted, G3 excluded (Intermediate)
