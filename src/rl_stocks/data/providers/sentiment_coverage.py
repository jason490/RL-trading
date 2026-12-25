"""Bounded source checks only. No text, news labels or scores enter a model."""

from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path

from rl_stocks.core.contracts import UNIVERSE, digest
from rl_stocks.data.providers.sec.master import CURRENT_REPORT_FORMS, read_master
from rl_stocks.inference.bundle import checksum

TICKERS = "93050f93c3540af9af80a05885d562fcf4e7de4e8e5acce0944a2891bcfbec48"
YEARS = range(2016, 2021)
END = "2020-12-02"


def news_queries(stocks):
    symbols = ",".join(sorted(set(stocks) | set(UNIVERSE)))
    for year in YEARS:
        end = END if year == 2020 else f"{year}-12-31"
        yield dict(symbols=symbols, start=f"{year}-01-01T00:00:00Z", end=end + "T23:59:59Z",
                   limit=50, sort="asc", include_content="false")
    for month in ("2018-01", "2020-03", "2020-11"):
        for params in ({}, {"symbols": "AAPL"}, {"symbols": "SPY"}):
            yield dict(start=month + "-01", end=month + "-28", limit=5, sort="desc", **params)


def probe(client, stocks):
    results = []
    for query in news_queries(stocks):
        receipt = dict(query=query, received_at=None)
        data = client.get("/news", query.copy())
        receipt["received_at"] = datetime.now(UTC).isoformat()
        if not isinstance(data.get("news"), list) or len(data["news"]) > query["limit"]:
            raise ValueError("invalid news page")
        rows = data["news"]
        receipt.update(count=len(rows), more=bool(data.get("next_page_token")),
                       timestamp_pairs=sum(bool(r.get("created_at") and r.get("updated_at")) for r in rows),
                       response_sha256=digest(data))
        results.append(receipt)
    return dict(queries=results, returned_rows=sum(v["count"] for v in results), first_pages_only=True,
                endpoint="https://data.alpaca.markets/v1beta1/news", model_input_enabled=False)


def alpaca(stocks):
    from alpaca.data.historical.news import NewsClient

    from rl_stocks.data.providers.alpaca.credentials import credentials
    from rl_stocks.data.providers.alpaca.transport import BoundedSession

    client = NewsClient(*credentials(), raw_data=True)
    client._session.close()
    client._session = BoundedSession()
    client._retry = 0
    try:
        return probe(client, stocks)
    finally:
        client._session.close()


def candidates(raw, stocks):
    path = Path(raw) / "sec-identity-candidates" / TICKERS / "company_tickers.json"
    if checksum(path) != TICKERS:
        raise ValueError("ticker source mismatch")
    ids = {}
    for entry in json.loads(path.read_bytes()).values():
        name, cik = entry["ticker"], str(entry["cik_str"])
        if name in stocks:
            if name in ids or cik in ids.values():
                raise ValueError("ambiguous candidate CIK")
            ids[name] = cik
    return ids


def sec(raw, stocks):
    """Count potential current reports. Do not infer issuer continuity or earnings."""
    ids = candidates(raw, stocks)
    symbols = {v: k for k, v in ids.items()}
    expected = {f"{y}q{q}" for y in YEARS for q in range(1, 5)}
    hashes, seen, counts = {}, set(), Counter()
    for receipt in sorted((Path(raw) / "sec-masters").glob("*/acquisition-*.json")):
        source = json.loads(receipt.read_bytes())
        quarter = source["quarter"]
        if quarter not in expected:
            continue
        sha = source["archive_sha256"]
        if quarter in hashes or receipt.parent.name != sha:
            raise ValueError("duplicate quarter or mismatched master path")
        hashes[quarter] = sha
        data = read_master(receipt.parent / "archive.zip", sha, symbols, forms=CURRENT_REPORT_FORMS)
        for row in data["records"]:
            filed = row["filed"]
            if not "2016-01-01" <= filed <= END:
                continue
            key = row["cik"], row["accession"]
            if key in seen:
                raise ValueError("repeated current report")
            seen.add(key)
            counts[symbols[row["cik"]], int(filed[:4])] += 1
    if set(hashes) != expected:
        raise ValueError("all training master archives required")
    return dict(master_hashes=hashes, ticker_sha256=TICKERS, candidate_ciks=ids, form="8-K",
                counts={s: {str(y): counts[s, y] for y in YEARS} for s in sorted(stocks)},
                through=END, total=len(seen), historical_identity_verified=False,
                content_checked=False, discovery_only=True, model_input_enabled=False)
