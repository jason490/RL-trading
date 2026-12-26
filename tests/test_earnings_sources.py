import hashlib

import pytest

from rl_stocks.data.providers.sec.earnings import index_url, inspect_exhibit, inspect_index

ROW = dict(cik="320193", accession="0000320193-18-000005", filed="2018-02-01",
           filing_directory_cik="320193", form="8-K")
TABLE = '<tr><td>2</td><td>Release</td><td><a href="q1.htm">q1</a></td><td>EX-99.1</td></tr>'
DOC = """<html>Form 8-K - Current report SEC Accession No. 0000320193-18-000005
Filing Date 2018-02-01 Accepted 2018-02-01 16:30:17
Item 2.02: Results (Filer) CIK: 0000320193 <table>""" + TABLE + "</table></html>"


def document(tmp_path, text):
    path = tmp_path / "doc.htm"
    path.write_text(text)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_acceptance_and_assumed_availability_remain_distinct(tmp_path):
    result = inspect_index(*document(tmp_path, DOC), ROW)
    assert result["accepted_source"] == "2018-02-01 16:30:17"
    assert result["available_time"] == "2018-02-05T14:30:00Z"
    assert result["exact_first_publication_verified"] is False
    assert result["availability_reconstructed"]
    assert result["exhibit"] == "https://www.sec.gov/Archives/edgar/data/320193/000032019318000005/q1.htm"
    assert inspect_index(*document(tmp_path, DOC.replace("2.02", "5.07")), ROW)["exhibit"] is None
    assert inspect_index(*document(tmp_path, DOC.replace("99.1", "99.2")), ROW)["exhibit"] is None


@pytest.mark.parametrize("bad", [
    DOC.replace("2018-02-01 16", "2024-02-01 16"),
    DOC.replace("320193", "320194"), DOC.replace("Form 8-K", "Form 8-K/A"),
    DOC.replace("CIK: 0000320193", "CIK: 0000320194"),
    DOC.replace("q1.htm", "https://invalid.example/test.htm"),
    DOC.replace("q1.htm", "../test.htm"), DOC.replace(TABLE, TABLE*2),
    DOC.replace("Accepted", "Received"), DOC.replace("Filing Date 2018", "Filing Date 2017"),
])
def test_missing_timing_identity_revision_or_unsafe_exhibit(tmp_path, bad):
    with pytest.raises(ValueError):
        inspect_index(*document(tmp_path, bad), ROW)


def test_rejects_cross_directory_unverified_or_post_window_master():
    for change in [dict(form="8-K/A"), dict(filing_directory_cik="1"), dict(filed="2024-02-01")]:
        with pytest.raises(ValueError):
            index_url({**ROW, **change})


def test_content_hints_exclude_scripts_and_detect_mutation(tmp_path):
    path, sha = document(tmp_path, "<p>AAPL Results sales</p><script>FAKE</script>")
    result = inspect_exhibit(path, sha, "AAPL")
    assert result["ticker_mention"] and result["financial_language"] and result["results_language"]
    assert not inspect_exhibit(path, sha, "FAKE")["ticker_mention"]
    path.write_text("changed")
    with pytest.raises(ValueError):
        inspect_exhibit(path, sha, "AAPL")


def test_conference_times_are_descriptive_only(tmp_path):
    text = "Release at 08:30. Webcast starts at 2:00 PT / 5:00 ET."
    review = inspect_exhibit(*document(tmp_path, text), "AAPL")
    assert review["clock_mentions"] == 3
    assert review["clock_mentions_after_call_language"] == 2
    assert "available_time" not in review


def test_annual_filing_must_identify_original_and_unique_primary(tmp_path):
    from rl_stocks.data.providers.sec.earnings import inspect_annual

    row = dict(ROW, form="10-K")
    table = TABLE.replace(">2<", ">1<").replace("EX-99.1", "10-K")
    html = DOC.replace(TABLE, table).replace("8-K", "10-K").replace("Item 2.02: Results", "")
    result = inspect_annual(*document(tmp_path, html), row)
    assert result["primary"].endswith("/000032019318000005/q1.htm")
    assert result["available_time"] == "2018-02-05T14:30:00Z"
    assert not result["exact_first_publication_verified"]
    for bad in (html.replace("Form 10-K", "Form 10-K/A"), html.replace(table, table * 2),
                html.replace("q1.htm", "https://invalid.example/q1.htm"),
                html.replace("CIK: 0000320193", "CIK: 0000320194")):
        with pytest.raises(ValueError):
            inspect_annual(*document(tmp_path, bad), row)
    with pytest.raises(ValueError):
        inspect_annual(*document(tmp_path, html), ROW)


def test_original_reader_requires_exact_receipt_and_immutable_content(tmp_path):
    import json

    from rl_stocks.data.providers.sec.earnings import original_reader

    url = index_url(ROW)
    sha = hashlib.sha256(b"html").hexdigest()
    base = tmp_path / sha
    base.mkdir()
    source = base / "filing.htm"
    source.write_bytes(b"html")
    record = dict(sha256=sha, bytes=4, retrieved_utc="2026-12-26T00:00:00Z")
    evidence = dict(record, source_url=url, cik=ROW["cik"], accession=ROW["accession"])
    (base / "receipt.json").write_text(json.dumps(evidence))
    fetch = original_reader(tmp_path, {}, accepted={url: record})
    assert fetch(url, ROW) == (source, sha)
    with pytest.raises(ValueError):
        original_reader(tmp_path, {})
    with pytest.raises(ValueError):
        original_reader(tmp_path, {}, accepted={}, user_agent="test")
    with pytest.raises(ValueError, match="changed"):
        original_reader(tmp_path, {}, accepted={url: dict(record, retrieved_utc="later")})(url, ROW)
    with pytest.raises(ValueError):
        fetch(url, dict(ROW, cik="123"))
    source.write_bytes(b"edit")
    with pytest.raises(ValueError):
        fetch(url, ROW)
