#!/usr/bin/env python3
"""Checks that keep bad or old data from being trusted.

    python quality.py          report problems; exit 1 if any is new since last run
    python quality.py --all    exit 1 if there is any problem at all

Three layers: check_history() rejects a bad download before it replaces the good
file, clean() blanks impossible values as they are loaded, and the command above
looks at how old everything is and whether the outputs make sense.
"""
import argparse
import json
import logging
import sys
import tomllib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

ROOT = Path(__file__).parent
DATA = ROOT / "data"
STATE_FILE = DATA / "quality_state.json"
REMIND_DAYS = 7


class DataQualityError(RuntimeError):
    """A download that must not replace the copy we already have."""


# ─── Impossible values ──────────────────────────────────────────────────────

# column → (lowest, highest) believable value. Outside it, the value becomes NaN.
BOUNDS = {
    "median_listing_price": (10_000, 100_000_000),
    "median_listing_price_yy": (-0.9, 5.0),
    "median_days_on_market": (0, 1000),
    "pending_ratio": (0, 10),
    "price_reduced_share": (0, 1),
    "MEDIAN_SALE_PRICE": (10_000, 100_000_000),
    "MEDIAN_SALE_PRICE_YOY": (-0.9, 5.0),
    "MEDIAN_DOM": (0, 1000),
    "MEDIAN_DOM_YOY": (-1000, 1000),
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Blank impossible values, keeping the rest of each row."""
    df = df.copy()
    for col, (low, high) in BOUNDS.items():
        if col not in df.columns:
            continue
        bad = df[col].notna() & ~df[col].between(low, high)
        if bad.any():
            log.info(f"  {col}: blanked {bad.sum():,} value(s) outside {low:,} to {high:,}")
            df[col] = df[col].mask(bad, np.nan)
    return df


# ─── Incoming files ─────────────────────────────────────────────────────────

def check_history(path: Path, key: str, previous: Path | None = None,
                  today: date | None = None) -> None:
    """Raise DataQualityError if a Realtor.com history file looks broken."""
    today = today or date.today()
    cols = [key, "month_date_yyyymm", "median_listing_price"]
    df = pd.read_csv(path, usecols=cols, dtype={key: str}, low_memory=False)
    # The publisher may end the file with a footnote line; it has no month.
    month = df["month_date_yyyymm"].astype(str).str.replace(r"\.0$", "", regex=True)
    df = df.assign(month=pd.to_datetime(month, format="%Y%m", errors="coerce"))
    bad_months = df["month"].isna().sum()
    if df.empty or bad_months > max(1, len(df) * 0.001):
        raise DataQualityError(f"{path.name}: {bad_months:,} of {len(df):,} rows have no valid month")
    df = df.dropna(subset=["month"])

    problems = []
    if df[key].isna().any():
        problems.append(f"rows without a {key}")
    if df.duplicated([key, "month"]).any():
        problems.append(f"duplicate {key} and month rows")
    latest = df["month"].max()
    if latest.date() > today:
        problems.append(f"data dated in the future ({latest:%Y-%m})")

    by_month = df.groupby("month")
    rows, price = by_month.size(), by_month["median_listing_price"].median()
    if len(rows) > 1:
        if rows.iloc[-1] < rows.iloc[-2] * 0.9:
            problems.append(f"latest month has {rows.iloc[-1]:,} rows, the month before {rows.iloc[-2]:,}")
        move = price.iloc[-1] / price.iloc[-2] - 1
        if not abs(move) <= 0.15:
            problems.append(f"national median price moved {move:+.0%} in one month")
    missing = df.loc[df["month"] == latest, "median_listing_price"].isna().mean()
    if missing > 0.05:
        problems.append(f"{missing:.0%} of latest prices are blank")

    if previous is not None and previous.exists():
        old = pd.read_csv(previous, usecols=["month_date_yyyymm"], low_memory=False)
        old_month = pd.to_datetime(
            old["month_date_yyyymm"].astype(str).str.replace(r"\.0$", "", regex=True),
            format="%Y%m", errors="coerce").max()
        if latest < old_month:
            problems.append(f"ends at {latest:%Y-%m}, but the copy on disk reaches {old_month:%Y-%m}")

    if problems:
        raise DataQualityError(f"{path.name}: " + "; ".join(problems))


def check_download(path: Path, name: str, previous: Path | None = None) -> None:
    """Checks for the metro report's downloads: no error pages, and Zillow tables
    must keep their shape."""
    with open(path, "rb") as f:
        head = f.read(512).lstrip().lower()
    if not head:
        raise DataQualityError(f"{name}: empty file")
    if head.startswith((b"<!doctype", b"<html", b"<?xml")):
        raise DataQualityError(f"{name}: got a web page instead of data")
    if not name.startswith("zillow_"):
        return
    df = pd.read_csv(path)
    if "RegionName" not in df.columns or not any(c.startswith("20") for c in df.columns):
        raise DataQualityError(f"{name}: no region names or date columns")
    if previous is not None and previous.exists():
        rows = len(pd.read_csv(previous, usecols=["RegionName"]))
        if len(df) < rows * 0.9:
            raise DataQualityError(f"{name}: {len(df):,} rows, the saved copy has {rows:,}")


# ─── Daily checks ───────────────────────────────────────────────────────────

def age(when, today: date) -> int:
    return (today - pd.Timestamp(when).date()).days


def check_freshness(data: Path, limits: dict, today: date) -> dict:
    """Problems with how old things are, as {stable key: message}."""
    found = {}

    def old(key: str, what: str, when, limit: int) -> None:
        if age(when, today) > limit:
            found[key] = f"{what} is {age(when, today)} days old (limit {limit})"

    mine = json.loads((data / "mine_meta.json").read_text())
    old("realtor", "Realtor.com data month", mine["data_through"], limits["realtor_days"])
    fetched = json.loads((data / "fetch_meta.json").read_text())
    for name, when in fetched.items():
        old(f"download:{name}", f"last download of {name}", when, limits["download_days"])

    fred = pd.read_parquet(data / "fred_series.parquet").dropna(subset=["value"])
    for sid, g in fred.groupby("series_id"):
        old(f"fred:{sid}", f"FRED {sid}", g["date"].max(), limits["fred_days"][g["freq"].iloc[-1]])
    redfin = data / "redfin_zip_scores.parquet"
    if redfin.exists():
        saved = pd.read_parquet(redfin)
        if "data_through" in saved.columns:
            old("redfin", "Redfin data", saved["data_through"].max(), limits["redfin_days"])
    old("fhfa", "FHFA index", pd.read_parquet(data / "fhfa_hpi.parquet")["period"].max(),
        limits["fhfa_days"])
    return found


def check_outputs(data: Path) -> dict:
    found = {}
    scores = pd.read_parquet(data / "market_scores.parquet")
    if len(scores) < 20_000:
        found["scores:rows"] = f"only {len(scores):,} ZIPs were scored"
    if not scores["heat_score"].dropna().between(0, 100).all():
        found["scores:range"] = "heat scores fall outside 0 to 100"
    for col in ("median_listing_price", "median_listing_price_yy"):
        low, high = BOUNDS[col]
        bad = (scores[col].notna() & ~scores[col].between(low, high)).sum()
        if bad:
            found[f"scores:{col}"] = f"{bad:,} ZIPs have an impossible {col}"
    forecasts = pd.read_parquet(data / "forecasts.parquet")
    bad = forecasts.loc[forecasts["is_forecast"].astype(bool) & (forecasts["yhat"] <= 0), "_zip"].nunique()
    if bad:
        found["forecast:negative"] = f"{bad} ZIP forecast(s) predict a price of zero or less"
    return found


def check_agreement(zips: list, limit: float = 0.5, share: float = 0.2) -> dict:
    """Compare Realtor.com's list price with Zillow's value ZIP by ZIP.

    Asking prices normally sit above typical values, so each ZIP is compared with
    the usual ratio across ZIPs, not with 1. Many ZIPs far from it means one
    source is broken or the ZIPs are mismatched.
    """
    ratios = pd.Series([z["list_price"] / z["value"] for z in zips
                        if z.get("list_price") and z.get("value")])
    if len(ratios) < 20:
        return {}
    apart = ((ratios / ratios.median() - 1).abs() > limit).mean()
    if apart <= share:
        return {}
    return {"agreement": f"Realtor.com and Zillow prices are out of line in {apart:.0%} of metro ZIPs"}


def check_server(url: str) -> dict:
    """The pages are only useful if the web server answers."""
    if not url:
        return {}
    try:
        requests.get(url, timeout=10).raise_for_status()
    except requests.RequestException as exc:
        return {"server": f"the web server did not answer at {url}: {type(exc).__name__}"}
    return {}


def check_freshness_safe(data: Path, limits: dict) -> dict:
    try:
        return check_freshness(data, limits, date.today())
    except Exception as exc:
        return {"check:freshness": f"data ages could not be checked: {exc!r}"}


def check_outputs_safe(data: Path) -> dict:
    try:
        return check_outputs(data)
    except Exception as exc:
        return {"check:outputs": f"results could not be checked: {exc!r}"}


def check_metro(data: Path, notes: Path, limits: dict, today: date) -> dict:
    found = {}
    latest = data / "metro" / "latest.json"
    if latest.exists():
        report = json.loads(latest.read_text())
        for name in report["meta"]["failed"]:
            found[f"metro:failed:{name}"] = f"metro report could not load {name}"
        for key in ("value", "rent", "inventory"):
            points = report["series"].get(key)
            if not points:
                found[f"metro:{key}"] = f"metro report has no {key} series"
            elif age(points[-1][0], today) > limits["zillow_days"]:
                found[f"metro:{key}"] = f"Zillow {key} ends {points[-1][0]}"
        found.update(check_agreement(report.get("zips", [])))
    if notes.exists():
        hand = tomllib.loads(notes.read_text())
        dates = {"notes": hand.get("as_of")}
        dates.update({f["short"]: f["published"] for f in hand.get("rate_forecasts", [])})
        for name, when in dates.items():
            if when and age(when, today) > limits["manual_days"]:
                found[f"manual:{name}"] = f"hand-entered {name} dates from {when}; update metro_notes.toml"
    return found


def run_checks(limits: dict, data: Path = DATA, notes: Path = ROOT / "metro_notes.toml",
               today: date | None = None) -> dict:
    today = today or date.today()
    found = {}
    for name, check in (("freshness", lambda: check_freshness(data, limits, today)),
                        ("outputs", lambda: check_outputs(data)),
                        ("metro", lambda: check_metro(data, notes, limits, today))):
        try:
            found.update(check())
        except Exception as exc:  # a missing or unreadable file is itself a problem
            found[f"check:{name}"] = f"the {name} check could not run: {exc!r}"
    return found


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="fail on known problems too")
    args = parser.parse_args(argv)
    from pipeline import CONFIG

    found = run_checks(CONFIG["quality"])
    found.update(check_server(CONFIG["quality"].get("server_url", "")))
    today = date.today()
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    if isinstance(state, list):  # the earlier format held only the keys
        state = {key: today.isoformat() for key in state}
    # A problem is due when new, and again every week that it stays.
    due = {k for k in found if k not in state or age(state[k], today) >= REMIND_DAYS}
    for key, message in sorted(found.items(), key=lambda kv: kv[0] not in due):
        label = "" if key not in due else "NEW " if key not in state else "STILL "
        print(f"{label}data problem: {message}")
    if not found:
        print("All data checks passed.")
    if args.all:
        return 1 if found else 0
    STATE_FILE.write_text(json.dumps(
        {k: today.isoformat() if k in due else state[k] for k in sorted(found)}, indent=2))
    return 1 if due else 0


if __name__ == "__main__":
    sys.exit(main())
