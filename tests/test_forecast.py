import pandas as pd

import pipeline


def test_falling_prices_never_forecast_below_zero():
    ds = pd.date_range("2022-01-01", periods=36, freq="MS")
    series = pd.DataFrame({"ds": ds, "y": [500_000 - i * 13_500 for i in range(36)]})
    out = pipeline.run_prophet(series, periods=24)
    assert (out["yhat"] > 0).all() and (out[["yhat_lower", "yhat_upper"]] >= 0).all().all()


def test_series_with_negative_values_still_fits():
    ds = pd.date_range("2022-01-01", periods=24, freq="MS")
    out = pipeline.run_prophet(pd.DataFrame({"ds": ds, "y": [i - 12 for i in range(24)]}), periods=3)
    assert len(out) == 27
