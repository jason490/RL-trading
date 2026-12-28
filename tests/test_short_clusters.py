import pytest

from rl_stocks.evaluation.short_clusters import indices, summarize


def test_inventory_at_previous_close_and_strict_majority():
    rows = {k: dict(rows=[dict(session=str(i), quantity=v) for i, v in enumerate(path)])
            for k, path in enumerate(([-1, -1, 1, -1], [0, -1, 0, -1]))}
    assert indices(rows)[1] == [2]
    rows[1]["rows"][3]["session"] = "9"
    with pytest.raises(ValueError):
        indices(rows)


def test_pool_sums_across_dates_then_averages_across_seeds_including_empty():
    x = dict(long=-1, short=3, net=2, holding=-1, excess=3)
    r = summarize([{"2020-06-11": x, "2020-06-12": x}, {"2020-06-11": x}, {}])
    assert r["all"]["distinct_dates"] == 2 and r["all"]["windows"] == 3
    assert r["all"]["excess"] == 3 and r["without_june_11"]["excess"] == 1
    assert r["excluding_june"]["short"] == 0
