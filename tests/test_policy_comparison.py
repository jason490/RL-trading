import csv
from io import StringIO
import json

import pytest

from rl_stocks.evaluation.policy_breadth import OUTPUT, check_run, source
from rl_stocks.reporting.policy_comparison import COMBINED, comparison, leaders, stability
from rl_stocks.reporting.sector_explorer import csv_table, page


def test_matching_coverage_and_sector_winners():
    report = comparison()
    table = csv_table(report)
    assert table == (OUTPUT/"symbols.csv").read_text()
    symbols = {r["symbol"]: r for r in csv.DictReader(StringIO(table))}
    assert len(symbols) == 111
    assert symbols["QQQ"]["best_net"] == "holding"
    assert symbols["VTR"]["best_net"] == "policy" and symbols["VTR"]["policy_seeds_ahead"] == "3"
    assert symbols["MSFT"]["best_net"] == "directional-separated"
    assert symbols["C"]["best_net"] == "cash-separated"
    sectors = stability(report)
    assert sectors == (OUTPUT/"sectors.csv").read_text()
    rows = list(csv.DictReader(StringIO(sectors)))
    assert sum(int(r["additional_stocks"]) for r in rows) == 85
    assert {r["sector"] for r in rows if r["overlap"] == "True"} == {
        "financials", "real_estate", "technology", "utilities"}
    assert leaders(dict(a=dict(net=1., holding=1.), b=dict(net=1., holding=1.))) == [
        "a", "b", "holding"]


def test_separate_study_does_not_change_the_earlier_explorer():
    report = comparison()
    html = page(report, labels=COMBINED)
    assert "https://" not in html and "__AUDIT__" not in html
    value = json.loads(html.split('id="source">')[1].split("</script>")[0])
    assert value["labels"] == COMBINED
    assert value["rows"]["transfer"]["policy"]["strongest_month"] == "2020-03"
    with pytest.raises(ValueError):
        page(report)


def test_check_against_model_return_and_prior_drawdown():
    data = source()
    assert not data["passed"] and not data["retired_test_access"]
    expected = data["results"]["11"]["transfer"]["policy"]["symbols"]["VTR"]
    row = dict(zip(("net", "holding", "drawdown", "holding_drawdown", "short"),
                   (v*100 for v in expected[:5]), strict=True))
    check_run(row, expected)
    with pytest.raises(AssertionError):
        check_run(dict(row, short=row["short"]+.001), expected)
    for group, summary in data["gates"]["seed_mean"]["groups"].items():
        assert not summary["passed"] and summary["checks"]["drawdown"]
        assert summary["comparisons"]["holding"]["without_month"] < -.02
        assert all(len(data["results"][str(seed)][group]["policy"]["history"]["monthly_cumulative"]) == 36
                   for seed in data["seeds"])
