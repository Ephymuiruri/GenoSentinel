"""
Tests for fetch_genes_ftps.py's download_spgene_file — mocked against
subprocess.run so the standard test run never shells out to real curl or
hits BV-BRC's live FTPS server.
"""

import pytest


class FakeCompletedProcess:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class TestDownloadSpgeneFile:
    def test_successful_fetch_returns_stdout(self, mocker):
        import fetch_genes_ftps as ftps

        mocker.patch(
            "fetch_genes_ftps.subprocess.run",
            return_value=FakeCompletedProcess(returncode=0, stdout="genome_id\tgene\nG1\tCTX-M-15\n"),
        )
        mocker.patch("fetch_genes_ftps.time.sleep")
        result = ftps.download_spgene_file("G1")
        assert result == "genome_id\tgene\nG1\tCTX-M-15\n"

    def test_nonzero_returncode_retries_then_returns_none(self, mocker):
        import fetch_genes_ftps as ftps

        run_mock = mocker.patch(
            "fetch_genes_ftps.subprocess.run",
            return_value=FakeCompletedProcess(returncode=1, stdout=""),
        )
        mocker.patch("fetch_genes_ftps.time.sleep")
        result = ftps.download_spgene_file("NONEXISTENT.999")
        assert result is None
        assert run_mock.call_count == ftps.MAX_RETRIES

    def test_empty_stdout_treated_as_failure(self, mocker):
        import fetch_genes_ftps as ftps

        mocker.patch(
            "fetch_genes_ftps.subprocess.run",
            return_value=FakeCompletedProcess(returncode=0, stdout="   "),
        )
        mocker.patch("fetch_genes_ftps.time.sleep")
        result = ftps.download_spgene_file("G1")
        assert result is None

    def test_succeeds_on_second_attempt_after_first_failure(self, mocker):
        """Confirms the retry loop actually retries rather than giving up
        after one failure — real transient network hiccups are the reason
        MAX_RETRIES exists at all."""
        import fetch_genes_ftps as ftps

        responses = [
            FakeCompletedProcess(returncode=1, stdout=""),
            FakeCompletedProcess(returncode=0, stdout="genome_id\tgene\nG1\tTEM-1\n"),
        ]
        mocker.patch("fetch_genes_ftps.subprocess.run", side_effect=responses)
        mocker.patch("fetch_genes_ftps.time.sleep")
        result = ftps.download_spgene_file("G1")
        assert result == "genome_id\tgene\nG1\tTEM-1\n"

    def test_url_contains_correct_genome_id_path(self, mocker):
        import fetch_genes_ftps as ftps

        captured_calls = []

        def fake_run(cmd, **kwargs):
            captured_calls.append(cmd)
            return FakeCompletedProcess(returncode=0, stdout="data\n")

        mocker.patch("fetch_genes_ftps.subprocess.run", side_effect=fake_run)
        mocker.patch("fetch_genes_ftps.time.sleep")
        ftps.download_spgene_file("562.29007")
        url_arg = captured_calls[0][-1]  # url is the last element in the curl arg list
        assert "562.29007" in url_arg
        assert url_arg.endswith("562.29007.PATRIC.spgene.tab")


class TestLoadTargetGenomeIds:
    def test_filters_and_sorts(self, tmp_path, monkeypatch):
        import csv
        import fetch_genes_ftps as ftps

        (tmp_path / "data").mkdir()
        amp_path = tmp_path / "data" / "BVBRC_genome_ampicillin.csv"
        sulb_path = tmp_path / "data" / "BVBRC_genome_ampicillin_sulbactum.csv"

        with open(amp_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["Genome ID", "Resistant Phenotype"])
            w.writeheader()
            w.writerow({"Genome ID": "G2", "Resistant Phenotype": "Susceptible"})
            w.writerow({"Genome ID": "G1", "Resistant Phenotype": "Resistant"})

        with open(sulb_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["Genome ID", "Resistant Phenotype"])
            w.writeheader()
            w.writerow({"Genome ID": "G3", "Resistant Phenotype": ""})

        monkeypatch.chdir(tmp_path)
        ids = ftps.load_target_genome_ids()
        assert ids == ["G1", "G2"]
