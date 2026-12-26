import pandas as pd

from names import in_states, year_earlier


def test_state_filter_ignores_letters_in_city_names():
    names = pd.Series(["gary, in", "linden, nj", "austin, tx", None])
    assert in_states(names, ["in"]).tolist() == [True, False, False, False]


def test_year_earlier_matches_the_calendar_across_a_gap():
    periods = pd.Series(pd.to_datetime(["2025-01-01", "2025-03-01", "2026-01-01", "2026-02-01"]))
    out = year_earlier(periods, pd.Series([1.0, 3.0, 5.0, 6.0]))
    assert out.iloc[2] == 1.0 and out.isna().tolist() == [True, True, False, True]
