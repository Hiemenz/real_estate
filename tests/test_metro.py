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
