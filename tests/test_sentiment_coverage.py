import json

import pytest

from rl_stocks.data.providers.sentiment_coverage import END, probe


def test_news_probe_is_bounded_and_excludes_private_text():
    class Client:
        def get(self, path, params, **kwargs):
            assert path == "/news" and not kwargs
            assert params["end"][:10] <= END
            return {"news": [{"headline": "PRIVATE", "created_at": "a", "updated_at": "b"}],
                    "next_page_token": "PRIVATE"}

    report = probe(Client(), {"AAPL"})
    assert report["returned_rows"] == len(report["queries"]) == 14
    assert "PRIVATE" not in json.dumps(report)
    assert all(r["more"] and r["timestamp_pairs"] == 1 for r in report["queries"])
    assert not report["model_input_enabled"]


def test_missing_news_is_not_neutral_or_authorized_for_training():
    class Client:
        def get(self, *args, **kwargs):
            return {"news": []}

    result = probe(Client(), set())
    assert result["returned_rows"] == 0 and not result["model_input_enabled"]
    with pytest.raises(ValueError):
        probe(type("Bad", (), {"get": lambda *a, **kw: {}})(), set())


def test_sec_discovery_requires_complete_quarters_and_respects_cutoff(tmp_path, monkeypatch):
    from rl_stocks.data.providers import sentiment_coverage as coverage

    monkeypatch.setattr(coverage, "candidates", lambda raw, stocks: {"AAPL": "1"})
    monkeypatch.setattr(coverage, "YEARS", [2020])

    def read(path, sha, symbols, forms):
        assert set(symbols) == {"1"} and forms == {"8-K"}
        if sha != "q4":
            return {"records": []}
        return {"records": [dict(cik="1", filed="2020-12-02", accession="a"),
                            dict(cik="1", filed="2020-12-03", accession="b")]}

    monkeypatch.setattr(coverage, "read_master", read)
    for quarter in range(1, 5):
        sha = f"q{quarter}"
        folder = tmp_path / "sec-masters" / sha
        folder.mkdir(parents=True)
        receipt = dict(quarter=f"2020{sha}", archive_sha256=sha)
        (folder / "acquisition-test.json").write_text(json.dumps(receipt))
        if quarter == 3:
            with pytest.raises(ValueError, match="all training"):
                coverage.sec(tmp_path, {"AAPL"})
    result = coverage.sec(tmp_path, {"AAPL"})
    assert result["counts"] == {"AAPL": {"2020": 1}}
    assert not result["historical_identity_verified"] and not result["model_input_enabled"]
