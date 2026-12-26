from datetime import datetime
from hashlib import sha256

import pytest

from rl_stocks.data.providers.sec.earnings_pairs import review_pair, trade_dates, wording
from rl_stocks.data.providers.sec.lineage import conservative_availability


def event(day, venue, *, symbol="AAPL", form="8-K"):
    accepted = day + " 16:30:00"
    return dict(symbol=symbol, form=form, cik="320193", accession=day, filed=day, accepted_source=accepted,
                exchange=venue, exhibit="exhibit", items=["2.02"], guidance_mention=True,
                **conservative_availability(day, accepted))


def test_later_annual_cannot_backfill_earlier_release():
    annual = event("2017-11-03", "NASDAQ", form="10-K")
    prior = event("2017-11-02", None)
    later = event("2018-02-01", None)
    pair = review_pair(annual, prior, later)
    assert pair["previous"]["evidence"] == [] and pair["previous"]["exchange"] is None
    assert pair["current"]["exchange"] == "NASDAQ"
    assert not pair["model_inputs_enabled"] and not pair["historical_price_link_verified"]
    assert review_pair(event("2016-10-26", "NASDAQ", form="10-K"), prior, later)["previous"]["exchange"] == "NASDAQ"
    for invalid in (dict(prior, cik="2"), dict(prior, symbol="ABC"), dict(prior, items=["8.01"]),
                    dict(prior, accession=later["accession"]), dict(prior, available_time="2015"),
                    dict(prior, exchange="NYSE"), dict(prior, exhibit=None)):
        with pytest.raises(ValueError):
            review_pair(annual, invalid, later)
    with pytest.raises(ValueError):
        review_pair(annual, later, prior)


def test_ticker_mentions_are_not_exchange_evidence(tmp_path):
    def scan(text, annual=False):
        path = tmp_path / "document"
        path.write_text(text)
        return wording(path, sha256(path.read_bytes()).hexdigest(), "AMT", annual=annual)

    assert scan("AMT Asset Subs, NYSE, symbol AMT <script>(NYSE: AMT)</script>")["exchange"] is None
    assert scan("(NYSE: AMT.A) or (NYSE: AMT-P)")["exchange"] is None
    assert scan("(NYSE:AMT) Outlook") == {"exchange": "NYSE", "guidance_mention": True}
    with pytest.raises(ValueError):
        scan("(NYSE: AMT) (NASDAQ: AMT)")
    clause = "common stock (ticker symbol AMT) is listed on the New York Stock Exchange."
    assert scan(clause, True)["exchange"] == "NYSE"
    assert scan(clause.replace("AMT", "AMT-A"), True)["exchange"] is None
    assert scan(clause.replace("common", "preferred"), True)["exchange"] is None


def test_delayed_trades_wait_for_the_next_open_and_require_full_calendar():
    row = event("2018-02-01", None)
    bars = [tuple(datetime.fromisoformat(f"2018-02-{d:02}T{t}:00+00:00") for t in ("21:15", "14:30"))
            for d in (2, 5, 6, 7, 8, 9)]
    plan = trade_dates(row, bars)
    assert [s["execution"][:10] for s in plan.values()] == ["2018-02-06", "2018-02-07", "2018-02-09"]
    with pytest.raises(ValueError):
        trade_dates(row, bars[:-1])
    with pytest.raises(ValueError):
        trade_dates(dict(row, available_time="2018-02-02T14:30:00Z"), bars)
    with pytest.raises(ValueError):
        trade_dates(row, bars[:1] + bars[2:])


def test_guidance_period_changes_do_not_become_revisions(tmp_path):
    from rl_stocks.data.providers.sec.earnings_pairs import compare_periods, guidance_period

    def parse(text, symbol):
        path = tmp_path / "release"
        path.write_text(text)
        return guidance_period(path, sha256(path.read_bytes()).hexdigest(), symbol)

    earlier = parse("Fourth Quarter 2017 Guidance • Net sales", "AMZN")
    later = parse("First Quarter 2018 Guidance • Net sales", "AMZN")
    assert not compare_periods(earlier, later)["same_metric_and_period"]
    assert earlier["fiscal_quarter"] == 4 and later["fiscal_quarter"] == 1
    annual = "Fiscal 2018 adjusted EPS guidance of"
    same = parse(annual, "APD")
    result = compare_periods(same, parse("Update. " + annual, "APD"))
    assert result["same_metric_and_period"] and not result["revision_feature_enabled"]
    assert not compare_periods(same, dict(same, metric="GAAP EPS"))["same_metric_and_period"]
    for text in ("no guidance", annual + " ... " + annual):
        with pytest.raises(ValueError, match="one reviewed"):
            parse(text, "APD")
