"""National lookup figures."""
import pandas as pd
import pytest

import lookup


def test_value_fields_compares_the_same_month():
    cols = [d.strftime("%Y-%m-%d") for d in pd.date_range(end="2026-10-31", periods=37, freq="ME")]
    df = pd.DataFrame([[100.0] * 24 + [110.0] * 12 + [121.0]], columns=cols)
    dates, fields, history = lookup.value_fields(df, cols)
    assert fields["chg1"][0] == pytest.approx(0.10)
    assert fields["chg3"][0] == pytest.approx(0.21)
    assert pd.isna(fields["chg5"][0])
    assert dates[-1] == "2026-10-31" and len(history.columns) == len(dates)


def test_parse_incomes_reads_median_household_income():
    row = "47  37 " + "1 " * 18 + "80803 78423 83183 Davidson County TN"
    state = "47   0 " + "1 " * 18 + "70000 1 1 Tennessee TN"
    assert lookup.parse_incomes(f"{state}\n{row}") == {"47037": 80803}
