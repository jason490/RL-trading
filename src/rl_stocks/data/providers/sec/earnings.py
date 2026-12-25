"""Review original 8-K indexes and earnings exhibit candidates without admitting features."""

from datetime import date
import hashlib
from pathlib import Path
import re
from urllib.parse import urljoin

from rl_stocks.data.providers.sec.filing_index import _Rows
from rl_stocks.data.providers.sec.html_source import validate_endpoint
from rl_stocks.data.providers.sec.html_stock_type import _Text
from rl_stocks.data.providers.sec.lineage import conservative_availability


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


def index_url(row):
    cik, accession = row["cik"], row["accession"]
    if (row["form"] != "8-K" or row["filing_directory_cik"] != cik
            or not date(2016, 1, 1) <= date.fromisoformat(row["filed"]) <= date(2020, 12, 2)
            or int(accession[11:13]) != int(row["filed"][2:4])):
        raise ValueError("original training-period 8-K in the same directory required")
    base = f'https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace("-", "")}/'
    return validate_endpoint(base + accession + "-index.htm", cik, accession)


def inspect_index(path, sha, row):
    url = index_url(row)
    html = _read(path, sha)
    text = _text(html)
    accepted = re.findall(r"\bAccepted (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\b", text)
    items = re.findall(r"\bItem (\d+\.\d\d)\s*:", text)
    if (re.findall(r"\bSEC Accession No\. (\d{10}-\d\d-\d{6})", text) != [row["accession"]]
            or re.findall(r"\bFiling Date (\d{4}-\d\d-\d\d)", text) != [row["filed"]]
            or re.findall(r"\(Filer\) CIK\s*:\s*0*(\d+)\b", text) != [row["cik"]]
            or not re.search(r"\bForm 8-K\s+-", text) or not items or len(accepted) != 1
            or not "2016-01-01" <= accepted[0][:10] <= "2020-12-02"):
        raise ValueError("index identity, items or acceptance unverified")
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
    return dict(items=items, accepted_source=accepted[0], exhibit=choices[0] if choices else None,
                **conservative_availability(row["filed"], accepted[0]))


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
