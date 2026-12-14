"""Arithmetic behind the metro report."""
import pandas as pd
import pytest

import metro


def _monthly(values, end="2026-10-31"):
    return pd.Series(values, index=pd.date_range(end=end, periods=len(values), freq="ME"), dtype=float)


def test_pct_change_compares_the_same_month():
    s = _monthly([100.0] + [105.0] * 11 + [110.0])
    assert metro.pct_change(s, 1) == pytest.approx(0.10)


def test_pct_change_needs_enough_history():
    assert metro.pct_change(_monthly([100.0] * 6), 1) is None


def test_pct_change_refuses_to_bridge_a_gap():
    s = pd.Series([100.0, 120.0], index=pd.to_datetime(["2020-01-31", "2026-10-31"]))
    assert metro.pct_change(s, 1) is None


def test_monthly_payment_matches_standard_amortisation():
    assert metro.monthly_payment(500_000, 6.0, 0.20) == pytest.approx(2398.20, abs=0.01)


def test_derive_computes_months_of_supply_and_yield():
    series = {"inventory": [["2026-10-31", 1000]], "sales": [["2026-10-31", 200]],
              "value": [["2026-10-31", 400_000]], "rent": [["2026-10-31", 2000]]}
    metro.derive(series, {})
    assert series["months_supply"] == [["2026-10-31", 5.0]]
    assert series["gross_yield"] == [["2026-10-31", 0.06]]


def test_render_cannot_be_broken_out_of_by_data(tmp_path):
    template, out = tmp_path / "t.html", tmp_path / "o.html"
    template.write_text("<script>__DATA__</script>")
    metro.render({"x": "</script><b>"}, template, out)
    assert out.read_text().count("</script>") == 1


def test_compare_with_zillow_rebases_both_to_100():
    quarters = ["2016-03-31", "2016-06-30", "2017-03-31", "2017-06-30", "2017-09-30"]
    series = {"value": [[d, v] for d, v in zip(quarters, [200, 210, 220, 230, 240])],
              "fhfa": [[d, v] for d, v in zip(quarters, [100, 100, 150, 150, 150])]}
    metro.compare_with_zillow(series)
    assert series["zillow_index"][0] == ["2016-03-31", 100.0] and series["fhfa_index"][0] == ["2016-03-31", 100.0]
    assert series["fhfa_index"][-1][1] == 150.0 and series["zillow_index"][-1][1] == 120.0
    assert series["zillow_yoy"][0] == ["2017-03-31", 10.0]


def test_compare_with_zillow_needs_both_series():
    series = {"value": [["2026-01-31", 1.0]]}
    metro.compare_with_zillow(series)
    assert "fhfa_index" not in series


def test_fhfa_change_comes_from_the_index_not_the_files_own_column(tmp_path, monkeypatch):
    # The file's yoy_pct column is deliberately wrong; the index itself says +10%.
    df = pd.DataFrame({"level": "metro", "place_id": "34980", "year": [2025, 2026],
                       "quarter": [3, 3], "period": pd.to_datetime(["2025-07-01", "2026-07-01"]),
                       "hpi": [100.0, 110.0], "yoy_pct": [None, 99.0]})
    df.to_parquet(tmp_path / metro.CONFIG["fhfa"]["filename"])
    monkeypatch.setattr(metro, "DATA", tmp_path)
    out = metro.fhfa_series()
    assert out["fhfa"][-1] == ["2026-09-30", 110.0]
    assert out["fhfa_yoy"] == [["2026-09-30", 10.0]]


def test_peer_cities_derive_supply_and_yield(monkeypatch):
    dates = pd.date_range("2026-01-31", periods=3, freq="ME")
    def frame(values):
        return pd.DataFrame({"RegionName": ["Austin, TX"], **{d.strftime("%Y-%m-%d"): [v] for d, v in zip(dates, values)}})
    monkeypatch.setattr(metro, "FRAMES", {"value": frame([400000, 400000, 400000]), "rent": frame([2000, 2000, 2000]),
                                           "inventory": frame([1000, 1000, 1000]), "sales": frame([250, 250, 200])})
    monkeypatch.setattr(metro, "cached", lambda *a: None)
    pop = pd.DataFrame({"CBSA": ["12420"], "LSAD": ["Metropolitan Statistical Area"],
                        "POPESTIMATE2024": [1000], "POPESTIMATE2025": [1020], "DOMESTICMIG2025": [10], "INTERNATIONALMIG2025": [5]})
    monkeypatch.setattr(metro.pd, "read_csv", lambda *a, **k: pop)
    monkeypatch.setitem(metro.CFG, "peers", [{"name": "Austin", "zillow": "Austin, TX", "cbsa": "12420"}])
    out = metro.peer_cities()[0]
    assert out["series"]["months_supply"][-1] == ["2026-03-31", 5.0]
    assert out["series"]["gross_yield"][-1] == ["2026-03-31", 0.06]
    assert out["population"]["growth"] == 0.02 and out["population"]["domestic_per_1000"] == 9.8
