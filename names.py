"""Helpers for Realtor.com's "city, st" market names."""
import pandas as pd


def state_of(names: pd.Series) -> pd.Series:
    """The state after the last comma; NaN when there is none."""
    return names.str.extract(r",\s*([A-Za-z]{2})\s*$")[0]


def in_states(names: pd.Series, states: list[str]) -> pd.Series:
    return state_of(names).isin(states)
