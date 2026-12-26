"""Helpers for Realtor.com's "city, st" market names."""
import pandas as pd


def state_of(names: pd.Series) -> pd.Series:
    """The state after the last comma; NaN when there is none."""
    return names.str.extract(r",\s*([A-Za-z]{2})\s*$")[0]


def in_states(names: pd.Series, states: list[str]) -> pd.Series:
    return state_of(names).isin(states)


def year_earlier(periods: pd.Series, values: pd.Series) -> pd.Series:
    """Each row's value from the same month a year before, NaN if that month is
    absent. Counting back 12 rows is wrong when months are missing."""
    by_month = pd.Series(values.values, index=periods.values)
    by_month = by_month[~by_month.index.duplicated()]
    wanted = pd.DatetimeIndex(periods) - pd.DateOffset(years=1)
    return pd.Series(by_month.reindex(wanted).values, index=values.index)
