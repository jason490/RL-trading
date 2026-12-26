"""Review original 8-K indexes and earnings exhibit candidates without admitting features."""

from datetime import date
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin

from rl_stocks.data.providers.sec.filing_index import _Rows, primary_html
from rl_stocks.data.providers.sec.html_source import acquire_filing_html, validate_endpoint
from rl_stocks.data.providers.sec.html_stock_type import _Text
from rl_stocks.data.providers.sec.lineage import conservative_availability
from rl_stocks.inference.bundle import checksum


def _read(path, sha):
    with Path(path).open("rb") as stream:
        raw = stream.read(20_000_001)
    if len(raw) > 20_000_000 or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("original SEC document checksum mismatch")
    return raw.decode("utf-8-sig")


def _text(html):
    parser = _Text()
    parser.feed(html)
    return " ".join(" ".join(parser.parts).split())


def index_url(row, *, form="8-K"):
    cik, accession = row["cik"], row["accession"]
    if (form not in ("8-K", "10-K") or row["form"] != form or row["filing_directory_cik"] != cik
            or not date(2016, 1, 1) <= date.fromisoformat(row["filed"]) <= date(2020, 12, 2)
            or int(accession[11:13]) != int(row["filed"][2:4])):
        raise ValueError("original training-period filing in the same directory required")
    base = f'https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace("-", "")}/'
    return validate_endpoint(base + accession + "-index.htm", cik, accession)


def _index_identity(path, sha, row, form):
    url = index_url(row, form=form)
    html = _read(path, sha)
    text = _text(html)
    accepted = re.findall(r"\bAccepted (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\b", text)
    if (re.findall(r"\bSEC Accession No\. (\d{10}-\d\d-\d{6})", text) != [row["accession"]]
            or re.findall(r"\bFiling Date (\d{4}-\d\d-\d\d)", text) != [row["filed"]]
            or re.findall(r"\(Filer\) CIK\s*:\s*0*(\d+)\b", text) != [row["cik"]]
            or not re.search(rf"\bForm {form}\s+-", text) or len(accepted) != 1
            or not "2016-01-01" <= accepted[0][:10] <= "2020-12-02"):
        raise ValueError("index identity, items or acceptance unverified")
    return url, html, text, accepted[0]


def inspect_annual(path, sha, row):
    """Link a historical observation to a unique original 10-K, excluding amendments."""
    url, _, _, accepted = _index_identity(path, sha, row, "10-K")
    primary = primary_html(path, sha, cik=row["cik"], accession=row["accession"], form="10-K")
    return dict(index=url, primary=primary, accepted_source=accepted,
                **conservative_availability(row["filed"], accepted))


def inspect_index(path, sha, row):
    url, html, text, accepted = _index_identity(path, sha, row, "8-K")
    items = re.findall(r"\bItem (\d+\.\d\d)\s*:", text)
    if not items:
        raise ValueError("filing items required")
    table = _Rows()
    table.feed(html)
    choices = []
    if "2.02" in items:
        for cells in table.rows:
            if len(cells) < 4 or cells[3]["text"] != "EX-99.1":
                continue
            links = cells[2]["hrefs"]
            if len(links) != 1 or ".." in links[0] or not links[0]:
                raise ValueError("unique original HTML exhibit link required")
            choices.append(validate_endpoint(urljoin(url, links[0]), row["cik"], row["accession"]))
    if len(choices) > 1:
        raise ValueError("ambiguous EX-99.1")
    return dict(items=items, accepted_source=accepted, exhibit=choices[0] if choices else None,
                **conservative_availability(row["filed"], accepted))


def inspect_exhibit(path, sha, symbol):
    text = _text(_read(path, sha))
    clocks = list(re.finditer(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b", text))
    call = re.compile(r"\b(?:teleconference|webcast|call|replay)\b", re.I)
    near_call = sum(bool(call.search(text[max(0, m.start()-90):m.start()])) for m in clocks)
    return dict(words=len(text.split()), text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                clock_mentions=len(clocks), clock_mentions_after_call_language=near_call,
                results_language=bool(re.search(r"\b(?:results|earnings)\b", text, re.I)),
                ticker_mention=bool(re.search(r"\b" + re.escape(symbol) + r"\b", text)),
                financial_language=bool(re.search(r"\b(?:revenue[s]?|net income|sales)\b", text, re.I)))


def original_reader(cache, sources, *, accepted=None, user_agent=None):
    """Use a frozen URL inventory offline or an identified serialized collector."""
    if (accepted is None) == (user_agent is None):
        raise ValueError("choose exactly one source mode")

    def fetch(url, row):
        validate_endpoint(url, row["cik"], row["accession"])
        if accepted is None:
            path, receipt, _ = acquire_filing_html(cache, url=url, cik=row["cik"],
                                                  accession=row["accession"], user_agent=user_agent)
        else:
            sha = accepted[url]["sha256"]
            if not re.fullmatch(r"[a-f0-9]{64}", sha):
                raise ValueError("original SHA256 required")
            path = cache / sha / "filing.htm"
            receipt = json.loads((path.parent / "receipt.json").read_bytes())
        if (receipt["source_url"] != url or receipt["cik"] != row["cik"]
                or receipt["accession"] != row["accession"] or path.parent.name != checksum(path)
                or receipt["sha256"] != path.parent.name or path.stat().st_size != receipt["bytes"]):
            raise ValueError("original receipt mismatch")
        sources[url] = {k: receipt[k] for k in ("sha256", "retrieved_utc", "bytes")}
        if accepted is not None and sources[url] != accepted[url]:
            raise ValueError("original receipt changed")
        return path, receipt["sha256"]

    return fetch
