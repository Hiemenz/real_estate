import pandas as pd

from names import in_states


def test_state_filter_ignores_letters_in_city_names():
    names = pd.Series(["gary, in", "linden, nj", "austin, tx", None])
    assert in_states(names, ["in"]).tolist() == [True, False, False, False]
