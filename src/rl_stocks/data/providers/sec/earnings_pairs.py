"""Evidence for pairs of delayed releases. No inference of continuous security identity."""

from datetime import datetime, timedelta
import re

import exchange_calendars as xc

from rl_stocks.data.providers.sec.earnings import _read, _text
from rl_stocks.data.providers.sec.lineage import conservative_availability


def wording(path, sha, symbol, *, annual=False):
    """Report explicit exchange language and guidance mentions, never a tone score."""
    if not re.fullmatch(r"[A-Z]{1,5}", symbol):
        raise ValueError("plain pilot symbol required")
    text = _text(_read(path, sha))
    if annual:
        exchange = r"(?i:Nasdaq(?: Stock Market LLC| Global Select Market)|New York Stock Exchange)"
        ticker = r'(?i:(?:ticker )?symbol) [“"]?' + symbol + r'(?![A-Za-z0-9-]|\.[A-Za-z0-9])'
        middle = r"[^.;]{0,90}?"
        pattern = (r"(?i:\bcommon stock) " + middle +
                   rf"(?:({exchange}){middle}{ticker}|{ticker}{middle}({exchange}))")
        names = {a or b for a, b in re.findall(pattern, text)}
        venues = {"NASDAQ" if x.upper().startswith("NASDAQ") else "NYSE" for x in names}
    else:
        venues = set(re.findall(r"\((NYSE|NASDAQ):\s*" + symbol + r"\)", text))
    if len(venues) > 1:
        raise ValueError("ambiguous venue")
    return dict(exchange=next(iter(venues), None),
                guidance_mention=not annual and bool(re.search(r"\b(?:guidance|outlook)\b", text, re.I)))


def review_pair(annual, previous, current):
    """Examine each event at its own reconstructed cutoff, including earlier evidence only."""
    if annual["form"] != "10-K":
        raise ValueError("original annual filing required")
    rows = (annual, previous, current)
    if (len({(r["symbol"], r["cik"]) for r in rows}) != 1
            or len({r["accession"] for r in rows}) != 3
            or not previous["filed"] < current["filed"]
            or any(not r.get("exhibit") or "2.02" not in r["items"] for r in rows[1:])):
        raise ValueError("distinct original issuer releases required")
    for r in rows:
        timing = conservative_availability(r["filed"], r["accepted_source"])
        if any(r[k] != v for k, v in timing.items()):
            raise ValueError("reconstructed availability changed")
    if previous["available_time"] >= current["available_time"]:
        raise ValueError("previous release must be available first")

    def evidence(event, visible):
        # Do not consult a later annual report to resolve an earlier release.
        known = [r for r in visible if r["available_time"] <= event["available_time"]]
        venues = {r["exchange"] for r in known if r["exchange"]}
        if len(venues) > 1:
            raise ValueError("conflicting exchange evidence requires review")
        return dict(accession=event["accession"], available_time=event["available_time"],
                    exchange=next(iter(venues), None), guidance_mention=event["guidance_mention"],
                    evidence=[r["accession"] for r in known if r["exchange"]])

    return dict(symbol=current["symbol"], cik=current["cik"],
                previous=evidence(previous, rows[:2]), current=evidence(current, rows),
                historical_price_link_verified=False, validity_interval_inferred=False,
                model_inputs_enabled=False)


def trade_dates(event, calendar):
    """The event can affect a close decision only after the assumed dissemination delay."""
    start = max(datetime.fromisoformat(event[k]).date() for k in ("filed", "accepted_source"))
    sessions = xc.get_calendar("XNYS", start=start.isoformat(), end=(start+timedelta(days=30)).isoformat())
    days = [s for s in sessions.sessions if s.date() > start]
    result = {}
    for lag in (2, 3, 5):
        available = sessions.session_open(days[lag-1]).to_pydatetime()
        if lag == 2 and available != datetime.fromisoformat(event["available_time"]):
            raise ValueError("baseline cutoff changed")
        expected_execution = sessions.session_open(days[lag]).to_pydatetime()
        for (decision, opening), (_, execution) in zip(calendar, calendar[1:]):
            if decision >= available:
                if opening != available or execution != expected_execution or execution <= decision:
                    raise ValueError("noncausal schedule")
                result[str(lag)] = dict(decision=decision.isoformat(), execution=execution.isoformat())
                break
        else:
            raise ValueError("incomplete trading calendar")
    return result


def guidance_period(path, sha, symbol):
    """Recognize only reviewed phrases in this source pilot. No inference from filing dates."""
    text = _text(_read(path, sha))
    rules = {
        "AAPL": ("revenue", r"providing the following guidance for its fiscal (20\d\d) "
                 r"(first|second|third|fourth) quarter: • revenue between"),
        "AMZN": ("net sales", r"(First|Second|Third|Fourth) Quarter (20\d\d) Guidance • Net sales"),
        "AMT": ("annual outlook", r"FULL YEAR (20\d\d) OUTLOOK The following full year"),
        "APD": ("adjusted EPS", r"Fiscal (20\d\d) adjusted EPS guidance of"),
    }
    metric, pattern = rules[symbol]
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError("one reviewed guidance phrase required")
    parts = matches[0].groups()
    year = next(s for s in parts if s.isnumeric())
    ordinal = next((s.lower() for s in parts if not s.isnumeric()), None)
    quarter = None if not ordinal else ("first", "second", "third", "fourth").index(ordinal) + 1
    return dict(metric=metric, fiscal_year=int(year), fiscal_quarter=quarter, offset=matches[0].start())


def compare_periods(previous, current):
    same = all(previous[k] == current[k] for k in ("metric", "fiscal_year", "fiscal_quarter"))
    return dict(previous=previous, current=current, same_metric_and_period=same,
                accounting_basis_verified=False, revision_feature_enabled=False)
