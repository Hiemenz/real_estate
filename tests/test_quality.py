import json
from datetime import date

import pandas as pd
import pytest

import fetching
import quality

TODAY = date(2026, 12, 25)
LIMITS = {"realtor_days": 80, "download_days": 45, "fhfa_days": 270, "redfin_days": 80, "zillow_days": 80,
          "manual_days": 90, "fred_days": {"daily": 10, "monthly": 130}}


def history(path, months=(202610, 202611), zips=20, price=300_000):
    rows = [{"postal_code": f"{z:05d}", "month_date_yyyymm": m, "median_listing_price": price}
            for m in months for z in range(zips)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def edit(path, change):
    df = pd.read_csv(path, dtype={"postal_code": str})
    change(df).to_csv(path, index=False)


def test_good_file_passes(tmp_path):
    quality.check_history(history(tmp_path / "a.csv"), "postal_code", today=TODAY)


def test_footnote_line_is_tolerated(tmp_path):
    path = history(tmp_path / "a.csv")
    path.write_text(path.read_text() + "quality note,,\n")
    quality.check_history(path, "postal_code", today=TODAY)


@pytest.mark.parametrize("change, expected", [
    (lambda df: df.iloc[0:0], "no valid month"),
    (lambda df: pd.concat([df, df.head(1)]), "duplicate"),
    (lambda df: df.iloc[:25], "latest month has 5 rows"),
    (lambda df: df.assign(month_date_yyyymm=df.month_date_yyyymm + 100), "future"),
    (lambda df: df.assign(median_listing_price=df.median_listing_price.where(
        df.month_date_yyyymm == 202610, 900_000)), "moved"),
    (lambda df: df.assign(median_listing_price=df.median_listing_price.where(
        df.index % 5 != 0)), "blank"),
    (lambda df: df.assign(month_date_yyyymm="soon"), "no valid month"),
])
def test_broken_files_are_rejected(tmp_path, change, expected):
    path = history(tmp_path / "a.csv")
    edit(path, change)
    with pytest.raises(quality.DataQualityError, match=expected):
        quality.check_history(path, "postal_code", today=TODAY)


def test_file_older_than_the_copy_on_disk_is_rejected(tmp_path):
    old = history(tmp_path / "old.csv")
    new = history(tmp_path / "new.csv", months=(202609, 202610))
    with pytest.raises(quality.DataQualityError, match="copy on disk"):
        quality.check_history(new, "postal_code", previous=old, today=TODAY)


def test_rejected_download_keeps_the_good_copy(tmp_path, monkeypatch):
    class Reply:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        headers = {}
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield b"garbage"

    monkeypatch.setattr(fetching.requests, "get", lambda *a, **k: Reply())
    target = tmp_path / "a.csv"
    target.write_text("good")

    def reject(tmp):
        raise quality.DataQualityError("bad")

    with pytest.raises(quality.DataQualityError):
        fetching.download("http://x", target, check=reject)
    assert target.read_text() == "good"
    assert not (tmp_path / "a.csv.part").exists()


def test_clean_blanks_only_impossible_values():
    df = pd.DataFrame({"median_listing_price": [1.0, 250_000.0],
                       "median_listing_price_yy": [3_899_999.0, 0.04],
                       "zip_name": ["a", "b"]})
    out = quality.clean(df)
    assert out.iloc[0][["median_listing_price", "median_listing_price_yy"]].isna().all()
    assert out.iloc[1].tolist() == [250_000.0, 0.04, "b"]
    assert df["median_listing_price"].iloc[0] == 1.0  # input untouched


def test_stale_inputs_are_reported(tmp_path):
    (tmp_path / "mine_meta.json").write_text(json.dumps({"data_through": "2026-11-01"}))
    (tmp_path / "fetch_meta.json").write_text(json.dumps(
        {"redfin_zip": "2026-10-11T14:00:00+00:00", "zip_history": "2026-12-08T12:00:00+00:00"}))
    pd.DataFrame({"series_id": ["DGS10", "UNRATE"], "freq": ["daily", "monthly"],
                  "date": pd.to_datetime(["2026-11-01", "2026-11-01"]), "value": [4.0, 4.0]}
                 ).to_parquet(tmp_path / "fred_series.parquet")
    pd.DataFrame({"period": pd.to_datetime(["2026-07-01"])}).to_parquet(tmp_path / "fhfa_hpi.parquet")
    found = quality.check_freshness(tmp_path, LIMITS, TODAY)
    assert set(found) == {"download:redfin_zip", "fred:DGS10"}


def test_missing_files_count_as_problems(tmp_path):
    found = quality.run_checks(LIMITS, tmp_path, tmp_path / "none.toml", TODAY)
    assert {"check:freshness", "check:outputs"} <= set(found)


def test_old_hand_entered_figures_are_reported(tmp_path):
    notes = tmp_path / "n.toml"
    notes.write_text('as_of = "2026-01-01"\n')
    assert list(quality.check_metro(tmp_path, notes, LIMITS, TODAY)) == ["manual:notes"]


def test_each_problem_alerts_once(tmp_path, monkeypatch):
    monkeypatch.setattr(quality, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(quality, "run_checks", lambda limits: {"a": "old"})
    monkeypatch.setattr(quality, "check_server", lambda url: {})
    assert quality.main([]) == 1
    assert quality.main([]) == 0
    assert quality.main(["--all"]) == 1


def test_short_download_is_rejected(tmp_path, monkeypatch):
    class Reply:
        headers = {"Content-Length": "100"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield b"half"

    monkeypatch.setattr(fetching.requests, "get", lambda *a, **k: Reply())
    with pytest.raises(IOError, match="bytes"):
        fetching.download("http://x", tmp_path / "a.csv")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("text, expected", [
    ("", "empty"), ("<!DOCTYPE html><p>busy", "web page"), ("a,b\n1,2\n", "no region names"),
    ("RegionName,2026-01-31\nx,1\n", "saved copy"),
])
def test_bad_metro_downloads_are_rejected(tmp_path, text, expected):
    old = tmp_path / "old.csv"
    old.write_text("RegionName,2026-01-31\n" + "x,1\n" * 50)
    new = tmp_path / "new.csv"
    new.write_text(text)
    with pytest.raises(quality.DataQualityError, match=expected):
        quality.check_download(new, "zillow_value", previous=old)
    quality.check_download(old, "zillow_value", previous=old)


def test_old_redfin_data_is_reported(tmp_path):
    (tmp_path / "mine_meta.json").write_text(json.dumps({"data_through": "2026-11-01"}))
    (tmp_path / "fetch_meta.json").write_text("{}")
    pd.DataFrame({"series_id": ["A"], "freq": ["daily"], "date": pd.to_datetime(["2026-12-24"]),
                  "value": [1.0]}).to_parquet(tmp_path / "fred_series.parquet")
    pd.DataFrame({"period": pd.to_datetime(["2026-07-01"])}).to_parquet(tmp_path / "fhfa_hpi.parquet")
    pd.DataFrame({"data_through": pd.to_datetime(["2026-05-31"])}).to_parquet(
        tmp_path / "redfin_zip_scores.parquet")
    assert set(quality.check_freshness(tmp_path, LIMITS, TODAY)) == {"redfin"}


def test_sources_that_disagree_widely_are_reported():
    def zips(prices):
        return [{"list_price": p, "value": 400_000} for p in prices]

    assert quality.check_agreement(zips([500_000] * 30)) == {}  # a steady premium is normal
    assert "agreement" in quality.check_agreement(zips([500_000] * 20 + [2_000_000] * 10))


def test_dead_web_server_is_reported():
    assert "server" in quality.check_server("http://127.0.0.1:1/")
    assert quality.check_server("") == {}


def test_a_problem_that_stays_is_raised_again_after_a_week(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"a": "2000-01-01"}))
    monkeypatch.setattr(quality, "STATE_FILE", state)
    monkeypatch.setattr(quality, "run_checks", lambda limits: {"a": "old"})
    monkeypatch.setattr(quality, "check_server", lambda url: {})
    assert quality.main([]) == 1
    assert quality.main([]) == 0
