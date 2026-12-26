#!/usr/bin/env python3
"""Single-metro market report: gather free public data, write one HTML page.

    python metro.py            build data/metro/site/index.html

Downloads are change-detected (see fetching.py), so this is cheap to run daily.
Realtor.com ZIP and county history come from the files `pipeline.py fetch`
already keeps in data/. A source that fails is skipped and listed on the page
instead of stopping the build.
"""
import json
import logging
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

import fetching
import davidson
import fred
import lookup
import quality
from pipeline import ALERTS_CFG, CONFIG, FRED_CFG
import notify

log = logging.getLogger(__name__)

ROOT = Path(__file__).parent
CFG = CONFIG["metro"]
DATA = ROOT / "data"
OUT = DATA / "metro"
RAW = OUT / "raw"
SITE = OUT / "site"
START = "2016-01-01"

ZILLOW = "https://files.zillowstatic.com/research/public_csvs/"
TIER = "uc_sfrcondo_tier_0.33_0.67_sm_sa_month"
ZILLOW_METRO = {
    "value": f"zhvi/Metro_zhvi_{TIER}",
    "value_sfr": "zhvi/Metro_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month",
    "value_condo": "zhvi/Metro_zhvi_uc_condo_tier_0.33_0.67_sm_sa_month",
    "value_low": "zhvi/Metro_zhvi_uc_sfrcondo_tier_0.0_0.33_sm_sa_month",
    "value_high": "zhvi/Metro_zhvi_uc_sfrcondo_tier_0.67_1.0_sm_sa_month",
    "rent": "zori/Metro_zori_uc_sfrcondomfr_sm_month",
    "sale_price": "median_sale_price/Metro_median_sale_price_uc_sfrcondo_sm_sa_month",
    "new_con_price": "new_con_median_sale_price/Metro_new_con_median_sale_price_uc_sfrcondo_month",
    "new_con_sales": "new_con_sales_count_raw/Metro_new_con_sales_count_raw_uc_sfrcondo_month",
    "sale_to_list": "median_sale_to_list/Metro_median_sale_to_list_uc_sfrcondo_sm_week",
    "above_list": "pct_sold_above_list/Metro_pct_sold_above_list_uc_sfrcondo_sm_week",
    "days_pending": "med_doz_pending/Metro_med_doz_pending_uc_sfrcondo_sm_month",
    "sales": "sales_count_now/Metro_sales_count_now_uc_sfrcondo_month",
    "inventory": "invt_fs/Metro_invt_fs_uc_sfrcondo_sm_month",
    "new_listings": "new_listings/Metro_new_listings_uc_sfrcondo_sm_month",
    "pending": "new_pending/Metro_new_pending_uc_sfrcondo_sm_month",
    "price_cuts": "perc_listings_price_cut/Metro_perc_listings_price_cut_uc_sfrcondo_sm_month",
    "heat": "market_temp_index/Metro_market_temp_index_uc_sfrcondo_month",
    "income_needed": "new_homeowner_income_needed/Metro_new_homeowner_income_needed_downpayment_0.20_uc_sfrcondo_tier_0.33_0.67_sm_sa_month",
    "forecast": "zhvf_growth/Metro_zhvf_growth_uc_sfrcondo_tier_0.33_0.67_sm_sa_month",
}
POPEST = ("https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/"
          "metro/totals/cbsa-est2025-alldata.csv")
IRS = "https://www.irs.gov/pub/irs-soi/county{}2324.csv"
GAZETTEER = ("https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
             "2025_Gazetteer/2025_Gaz_zcta_national.zip")
HMDA = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"

failed: list[str] = []
FRAMES: dict[str, pd.DataFrame] = {}     # Zillow metro tables, kept for the peer cities
PEER_KEYS = ("value", "rent", "inventory", "sales", "price_cuts", "heat", "sale_to_list", "days_pending")


# ─── Downloading ────────────────────────────────────────────────────────────

def cached(name: str, url: str) -> Path | None:
    """Change-detected download; falls back to the last good copy."""
    path = RAW / f"{name}.csv"
    try:
        fetching.sync_source(
            name, {"url": url, "path": path, "required_columns": [], "sep": ","},
            OUT / "fetch_state.json", CONFIG["fetch"],
            validate=lambda new, *_: quality.check_download(new, name, previous=path))
    except Exception as exc:
        log.warning(f"{name}: {exc}")
        failed.append(name)
    return path if path.exists() else None


def optional(name: str, build, default):
    """Run one section's loader; a failure is recorded, not fatal."""
    try:
        return build()
    except Exception as exc:
        log.warning(f"{name} unavailable: {exc}")
        failed.append(name)
        return default


# ─── Series helpers ─────────────────────────────────────────────────────────

def points(series: pd.Series, digits: int = 4) -> list:
    """Date-indexed series → [[YYYY-MM-DD, value], …] from START."""
    s = series.dropna().sort_index()
    s = s[s.index >= START]
    return [[d.strftime("%Y-%m-%d"), round(float(v), digits)] for d, v in s.items()]


def date_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c[:2] == "20"]


def wide_to_series(row: pd.Series, cols: list[str]) -> pd.Series:
    return pd.Series(row[cols].astype(float).values, index=pd.to_datetime(cols))


def pct_change(series: pd.Series, years: int) -> float | None:
    """Total change over `years`, matched on the calendar rather than position."""
    s = series.dropna()
    if s.empty:
        return None
    then = s[s.index <= s.index[-1] - pd.DateOffset(years=years) + pd.offsets.MonthEnd(0)]
    # Refuse to bridge a gap: the base must be within two months of the target.
    if then.empty or (s.index[-1] - then.index[-1]).days > years * 366 + 62:
        return None
    return round(float(s.iloc[-1] / then.iloc[-1] - 1), 4)


def monthly_payment(price: float, rate_pct: float, down: float) -> float:
    """Principal and interest on a 30-year fixed loan."""
    loan, r = price * (1 - down), rate_pct / 100 / 12
    return loan / 360 if r == 0 else loan * r / (1 - (1 + r) ** -360)


# ─── Sections ───────────────────────────────────────────────────────────────

def zillow_series() -> tuple[dict, dict]:
    series, forecast = {}, {}
    for key, rel in ZILLOW_METRO.items():
        def load():
            path = cached(f"zillow_{key}", ZILLOW + rel + ".csv")
            df = pd.read_csv(path)
            FRAMES[key] = df
            row = df[df["RegionName"] == CFG["zillow_name"]].iloc[0]
            return row, date_columns(df)
        got = optional(f"zillow_{key}", load, None)
        if got is None:
            continue
        row, cols = got
        if key == "forecast":
            forecast = {"base": row["BaseDate"], "growth": {c: float(row[c]) for c in cols}}
        else:
            s = wide_to_series(row, cols)
            if key.endswith(("sale_to_list", "above_list")):
                s = s.resample("ME").last()
            series[key] = points(s)
    return series, forecast


def peer_cities() -> list:
    """The same Zillow measures for each comparison metro, plus population (Census)."""
    popest = pd.read_csv(cached("popest", POPEST), encoding="latin-1", dtype={"CBSA": str})
    popest = popest[popest["LSAD"] == "Metropolitan Statistical Area"].set_index("CBSA")
    last = max(int(c[-4:]) for c in popest.columns if c.startswith("POPESTIMATE"))
    out = []
    for peer in CFG["peers"]:
        found = {}
        for key in PEER_KEYS:
            df = FRAMES.get(key)
            rows = None if df is None else df[df["RegionName"] == peer["zillow"]]
            if rows is not None and len(rows):
                s = wide_to_series(rows.iloc[0], date_columns(df))
                found[key] = s.resample("ME").last() if key.endswith("sale_to_list") else s
        series = {k: points(v) for k, v in found.items() if k in ("value", "rent", "price_cuts", "heat", "sale_to_list", "days_pending")}
        if "inventory" in found and "sales" in found:
            series["months_supply"] = points((found["inventory"] / found["sales"]).dropna(), 2)
        if "value" in found and "rent" in found:
            series["gross_yield"] = points((found["rent"] * 12 / found["value"]).dropna())
        row = popest.loc[peer["cbsa"]]
        pop = int(row[f"POPESTIMATE{last}"])
        out.append({"id": peer["name"].lower(), "name": peer["name"], "series": series, "population": {
            "year": last, "population": pop, "growth": round(float(pop / row[f"POPESTIMATE{last-1}"] - 1), 4),
            "domestic_per_1000": round(float(row[f"DOMESTICMIG{last}"]) / pop * 1000, 2),
            "international_per_1000": round(float(row[f"INTERNATIONALMIG{last}"]) / pop * 1000, 2)}})
    return out


def fred_series(counties: list[str]) -> tuple[dict, dict]:
    cbsa = CFG["cbsa"]
    ids = {
        "mortgage_rate": "MORTGAGE30US",
        "mortgage_15": "MORTGAGE15US",
        "treasury_10": "DGS10",
        "treasury_2": "DGS2",
        "fed_funds": "DFF",
        "list_price": f"MEDLISPRI{cbsa}",
        "list_ppsf": f"MEDLISPRIPERSQUFEE{cbsa}",
        "dom": f"MEDDAYONMAR{cbsa}",
        "unemployment": "NASH947URN",
        "jobs_thousands": "NASH947NA",
        "permits": "NASH947BPPRIV",
        "rental_vacancy_state": f"{CFG['state_abbr']}RVAC",
        "homeownership_state": f"{CFG['state_abbr']}HOWN",
    }

    def get(series_id):
        df = fred.fetch_series(series_id, FRED_CFG["base_url"], FRED_CFG.get("timeout", 60))
        return df.set_index("date")["value"].dropna()

    series = {}
    for key, series_id in ids.items():
        s = optional(f"fred_{series_id}", lambda: get(series_id), None)
        if s is None:
            continue
        # Daily series are thinned to weekly to keep the page small.
        if series_id in ("DGS10", "DGS2", "DFF"):
            s = s.resample("W").last()
            s.index = s.index.where(s.index <= pd.Timestamp.now(), pd.Timestamp.now().normalize())
        series[key] = points(s)
    incomes = {}
    for fips in counties:
        s = optional(f"fred_income_{fips}", lambda: get(f"MHITN{fips}A052NCEN"), None)
        if s is not None and len(s):
            incomes[fips] = {"income": float(s.iloc[-1]), "year": s.index[-1].year}
    return series, incomes


def fed_projections() -> dict:
    """The Fed's year-end projections for its policy rate (FOMC SEP, via FRED)."""
    def get(series_id):
        df = fred.fetch_series(series_id, FRED_CFG["base_url"], FRED_CFG.get("timeout", 60))
        return df.set_index("date")["value"].dropna()

    median, low, high = get("FEDTARMD"), get("FEDTARRL"), get("FEDTARRH")
    longer = get("FEDTARMDLR")
    return {
        "years": [{"year": d.year, "median": float(v), "low": float(low[d]), "high": float(high[d])}
                  for d, v in median.items() if d.year >= datetime.now().year],
        "longer_run": float(longer.iloc[-1]), "released": longer.index[-1].strftime("%Y-%m-%d"),
    }


def fhfa_series() -> dict:
    """FHFA House Price Index for the metro, kept by `pipeline.py fhfa`.

    Quarterly, dated at the quarter's last day. The yearly change is computed from
    the index itself: the file's own yearly-change column does not match it (for
    2026 Q3 the column says +3.2% where the index implies +1.7%), so it is unused.
    """
    df = pd.read_parquet(DATA / CONFIG["fhfa"]["filename"])
    df = df[(df["level"] == "metro") & (df["place_id"].astype(str) == CFG["cbsa"])].dropna(subset=["hpi"])
    when = df["period"] + pd.offsets.QuarterEnd(0)
    index = pd.Series(df["hpi"].values, index=when.values)
    return {"fhfa": points(index, 2), "fhfa_yoy": points(yearly_change(index), 2)}


def yearly_change(s: pd.Series) -> pd.Series:
    """Percent change from the same date a year earlier, matched on the calendar."""
    year_ago = s.reindex(s.index - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0))
    out = pd.Series(s.values / year_ago.values * 100 - 100, index=s.index)
    return out[out.index >= pd.Timestamp(START)].dropna()


def compare_with_zillow(series: dict) -> None:
    """Both price measures on one scale: indexed to 100 at their first shared
    quarter, and as yearly percentage changes."""
    if not series.get("fhfa") or not series.get("value"):
        return
    value = pd.Series({pd.Timestamp(d): v for d, v in series["value"]})
    fhfa = pd.Series({pd.Timestamp(d): v for d, v in series["fhfa"]})
    # Zillow is monthly: take the month each FHFA quarter ends in.
    zillow = value.reindex(fhfa.index)
    both = pd.concat([fhfa, zillow], axis=1, keys=["f", "z"]).dropna()
    both = both[both.index >= pd.Timestamp(START)]
    if both.empty:
        return
    base = both.iloc[0]
    series["fhfa_index"] = points(both["f"] / base["f"] * 100, 1)
    series["zillow_index"] = points(both["z"] / base["z"] * 100, 1)
    # Matched on the calendar, so a missing quarter cannot shift the comparison.
    series["zillow_yoy"] = points(yearly_change(zillow), 2)


def population() -> dict:
    path = cached("popest", POPEST)
    df = pd.read_csv(path, encoding="latin-1", dtype={"STCOU": str, "CBSA": str})
    df = df[df["CBSA"] == CFG["cbsa"]]
    metro = df[df["LSAD"] == "Metropolitan Statistical Area"].iloc[0]
    counties = df[df["LSAD"] == "County or equivalent"]
    years = sorted(int(c[-4:]) for c in df.columns if c.startswith("POPESTIMATE"))

    def row(r, y):
        return {"year": y, "population": int(r[f"POPESTIMATE{y}"]),
                "change": int(r[f"NPOPCHG{y}"]), "domestic": int(r[f"DOMESTICMIG{y}"]),
                "international": int(r[f"INTERNATIONALMIG{y}"]),
                "natural": int(r[f"NATURALCHG{y}"])}

    return {
        "years": [row(metro, y) for y in years],
        "counties": {r["STCOU"]: {"name": r["NAME"].split(" County")[0], **row(r, years[-1]),
                                  "growth": round(r[f"POPESTIMATE{years[-1]}"]
                                                  / r[f"POPESTIMATE{years[-2]}"] - 1, 4)}
                     for _, r in counties.iterrows()},
    }


def migration(counties: list[str]) -> dict:
    """Tax filers moving into and out of the metro, by the other state (IRS)."""
    inside = set(counties)

    def flows(kind, here, there):
        path = cached(f"irs_{kind}", IRS.format(kind))
        df = pd.read_csv(path, dtype=str, encoding="latin-1")
        # The file opens with a byte-order mark, which latin-1 leaves in place.
        df.columns = [c.lstrip("\ufeff").removeprefix("ï»¿") for c in df.columns]
        for p in (here, there):
            df[f"{p}_fips"] = df[f"{p}_statefips"].str.zfill(2) + df[f"{p}_countyfips"].str.zfill(3)
        # State codes above 56 are IRS summary rows, county 000 is a state total.
        df = df[df[f"{here}_fips"].isin(inside) & ~df[f"{there}_fips"].isin(inside)
                & (df[f"{there}_statefips"].astype(int) <= 56)
                & (df[f"{there}_countyfips"].astype(int) > 0)]
        df = df.assign(n=df["n1"].astype(int))
        return df.groupby(f"{there}_state")["n"].sum()

    inflow = flows("inflow", "y2", "y1")
    outflow = flows("outflow", "y1", "y2")
    top = inflow.sort_values(ascending=False).head(10)
    return {
        "period": "2023 to 2024",
        "in_total": int(inflow.sum()), "out_total": int(outflow.sum()),
        "in_out_of_state": int(inflow.drop(CFG["state_abbr"], errors="ignore").sum()),
        "states": [{"state": s, "in": int(v), "out": int(outflow.get(s, 0))} for s, v in top.items()],
    }


def buyers() -> list:
    """Home-purchase loans by occupancy (HMDA). Cash purchases are not in HMDA.

    The aggregation endpoint ignores occupancy, so this counts the loan-level
    file. A published year is counted once and kept.
    """
    path = RAW / "hmda.json"
    years = {r["year"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    this_year = datetime.now().year
    for year in range(this_year - 5, this_year):
        if year in years:
            continue
        with requests.get(HMDA, timeout=300, stream=True, params={
                "msamds": CFG["cbsa"], "years": year, "actions_taken": 1,
                "loan_purposes": 1}) as r:
            if r.status_code == 400:      # year not published yet
                continue
            r.raise_for_status()
            r.raw.decode_content = True
            col = pd.read_csv(r.raw, usecols=["occupancy_type"])["occupancy_type"]
        counts = col.value_counts()
        if len(col):
            years[year] = {"year": year, "primary": int(counts.get(1, 0)),
                           "second": int(counts.get(2, 0)), "investor": int(counts.get(3, 0))}
            path.write_text(json.dumps([years[y] for y in sorted(years)]))
    return [years[y] for y in sorted(years)]


def realtor(filename: str, key: str, keep: set) -> pd.DataFrame:
    """Rows for this metro from a Realtor.com history file kept by pipeline.py."""
    cols = [key, "month_date_yyyymm", "median_listing_price", "median_listing_price_yy",
            "median_listing_price_per_square_foot", "active_listing_count",
            "active_listing_count_yy", "median_days_on_market", "median_days_on_market_yy",
            "new_listing_count", "pending_ratio", "price_reduced_share"]
    chunks = []
    for chunk in pd.read_csv(DATA / filename, usecols=cols, dtype={key: str},
                             chunksize=200_000, low_memory=False):
        chunk = chunk.assign(**{key: chunk[key].str.zfill(5)})
        chunks.append(chunk[chunk[key].isin(keep)])
    df = pd.concat(chunks, ignore_index=True)
    df["period"] = pd.to_datetime(df["month_date_yyyymm"].astype(str).str[:6],
                                  format="%Y%m", errors="coerce")
    return quality.clean(df.dropna(subset=["period"]))


def latest_rows(df: pd.DataFrame, key: str) -> dict:
    if df.empty:
        return {}
    last = df[df["period"] == df["period"].max()]
    return {r[key]: r for r in last.to_dict("records")}


def num(value, digits=4):
    return None if value is None or pd.isna(value) else round(float(value), digits)


def listing_fields(r: dict) -> dict:
    return {"list_price": num(r.get("median_listing_price"), 0),
            "list_price_yy": num(r.get("median_listing_price_yy")),
            "ppsf": num(r.get("median_listing_price_per_square_foot"), 0),
            "active": num(r.get("active_listing_count"), 0),
            "active_yy": num(r.get("active_listing_count_yy")),
            "dom": num(r.get("median_days_on_market"), 0),
            "pending_ratio": num(r.get("pending_ratio")),
            "price_cuts": num(r.get("price_reduced_share"))}


def zip_locations() -> dict:
    """ZIP → (latitude, longitude), from the Census gazetteer (changes yearly)."""
    path = RAW / "zcta.zip"
    if not path.exists():
        r = requests.get(GAZETTEER, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    df = pd.read_csv(path, sep="|", dtype={"GEOID": str})
    df.columns = df.columns.str.strip()
    return {z: (round(lat, 4), round(lon, 4))
            for z, lat, lon in zip(df["GEOID"], df["INTPTLAT"], df["INTPTLONG"])}


def zip_table() -> tuple[list, dict]:
    values = pd.read_csv(cached("zillow_zip_value", ZILLOW + f"zhvi/Zip_zhvi_{TIER}.csv"),
                         dtype={"RegionName": str})
    values = values[values["Metro"] == CFG["zillow_metro"]]
    cols = date_columns(values)
    rents = optional("zillow_zip_rent", lambda: pd.read_csv(
        cached("zillow_zip_rent", ZILLOW + "zori/Zip_zori_uc_sfrcondomfr_sm_month.csv"),
        dtype={"RegionName": str}).set_index("RegionName"), pd.DataFrame())
    zips = set(values["RegionName"].str.zfill(5))
    listings = optional("realtor_zip", lambda: latest_rows(realtor(
        CONFIG["sources"]["zip_history"]["filename"], "postal_code", zips), "postal_code"), {})

    where = optional("census_zip_locations", zip_locations, {})

    rows, history = [], {}
    for _, row in values.iterrows():
        z = row["RegionName"].zfill(5)
        s = wide_to_series(row, cols).dropna()
        if s.empty:
            continue
        rent = rent_1y = None
        if row["RegionName"] in rents.index:
            r = wide_to_series(rents.loc[row["RegionName"]], date_columns(rents)).dropna()
            # A rent figure that stopped updating is not a current rent.
            if len(r) and (s.index[-1] - r.index[-1]).days <= 62:
                rent, rent_1y = float(r.iloc[-1]), pct_change(r, 1)
        value = float(s.iloc[-1])
        rows.append({
            "zip": z, "city": row.get("City"),
            "lat": where.get(z, (None, None))[0], "lon": where.get(z, (None, None))[1],
            "county": str(row.get("CountyName", "")).replace(" County", ""),
            "value": round(value), "chg1": pct_change(s, 1), "chg3": pct_change(s, 3),
            "chg5": pct_change(s, 5), "chg10": pct_change(s, 10),
            "rent": num(rent, 0), "rent_1y": rent_1y,
            "yield": None if rent is None else round(rent * 12 / value, 4),
            **listing_fields(listings.get(z, {})),
        })
        history[z] = points(s[s.index.month.isin([3, 6, 9, 12]) | (s.index == s.index[-1])], 0)
    return rows, history


def county_table(counties: list[str], pop: dict, incomes: dict) -> list:
    listings = optional("realtor_county", lambda: latest_rows(realtor(
        CONFIG["sources"]["county_history"]["filename"], "county_fips", set(counties)),
        "county_fips"), {})

    def values():
        df = pd.read_csv(cached("zillow_county_value", ZILLOW + f"zhvi/County_zhvi_{TIER}.csv"),
                         dtype={"StateCodeFIPS": str, "MunicipalCodeFIPS": str})
        df["fips"] = df["StateCodeFIPS"].str.zfill(2) + df["MunicipalCodeFIPS"].str.zfill(3)
        return {r["fips"]: wide_to_series(r, date_columns(df)).dropna()
                for _, r in df[df["fips"].isin(counties)].iterrows()}
    series = optional("zillow_county_value", values, {})

    rows = []
    for fips in counties:
        s = series.get(fips)
        income = incomes.get(fips, {}).get("income")
        value = None if s is None or s.empty else float(s.iloc[-1])
        info = pop.get("counties", {}).get(fips, {})
        rows.append({
            "county": info.get("name", fips), "population": info.get("population"),
            "pop_growth": info.get("growth"), "domestic_migration": info.get("domestic"),
            "value": num(value, 0), "chg1": None if value is None else pct_change(s, 1),
            "chg5": None if value is None else pct_change(s, 5),
            "income": income,
            "price_to_income": num(value / income, 2) if value and income else None,
            **listing_fields(listings.get(fips, {})),
        })
    return sorted(rows, key=lambda r: -(r["population"] or 0))


# ─── Assembly ───────────────────────────────────────────────────────────────

def derive(series: dict, cfg: dict) -> None:
    """Series computed from other series."""
    def s(name):
        pts = series.get(name, [])
        out = pd.Series([v for _, v in pts], index=pd.to_datetime([d for d, _ in pts]), dtype=float)
        return out.resample("ME").last() if len(out) else out

    mortgage, treasury = s("mortgage_rate"), s("treasury_10")
    if len(mortgage) and len(treasury):
        series["spread"] = points((mortgage - treasury).dropna(), 2)
    value, rate, rent = s("value"), series.get("mortgage_rate"), s("rent")
    if len(value) and rate:
        r = pd.Series([v for _, v in rate], index=pd.to_datetime([d for d, _ in rate]))
        both = pd.concat([value, r.resample("ME").mean()], axis=1, keys=["v", "r"]).dropna()
        series["payment"] = points(both.apply(
            lambda x: monthly_payment(x.v, x.r, cfg["down_payment"])
            + x.v * cfg["property_tax_rate"] / 12
            + cfg["insurance_annual"] / 12 + cfg["hoa_monthly"], axis=1), 0)
    if len(value) and len(rent):
        series["gross_yield"] = points((rent * 12 / value).dropna())
    inv, sales, new = s("inventory"), s("sales"), s("new_listings")
    if len(inv) and len(sales):
        series["months_supply"] = points((inv / sales).dropna(), 2)
    if len(new) and len(sales):
        series["sales_per_listing"] = points((sales / new).dropna(), 3)


def source_table(series: dict, zips: list, pop: dict, mig: dict, hmda: list, local: dict) -> list:
    def through(*names):
        dates = [series[n][-1][0] for n in names if series.get(n)]
        return min(dates) if dates else None

    return [
        {"name": "Zillow Research (values, rents, sales, inventory)", "through": through("value", "inventory", "rent"),
         "cadence": "monthly", "url": "https://www.zillow.com/research/data/"},
        {"name": "Realtor.com (listings, by ZIP and county)", "through": through("dom"),
         "cadence": "monthly", "url": "https://www.realtor.com/research/data/"},
        {"name": "FRED (rates, jobs, unemployment, permits)", "through": through("mortgage_rate"),
         "cadence": "weekly and monthly", "url": "https://fred.stlouisfed.org/"},
        {"name": "Census population estimates", "through": str(pop["years"][-1]["year"]) if pop.get("years") else None,
         "cadence": "yearly", "url": "https://www.census.gov/programs-surveys/popest.html"},
        {"name": "IRS migration", "through": mig.get("period"), "cadence": "yearly",
         "url": "https://www.irs.gov/statistics/soi-tax-stats-migration-data"},
        {"name": "Metro Nashville open data (permits, police reports, short-term rentals)",
         "through": local["months"][-1]["month"] if local.get("months") else None, "cadence": "daily", "url": "https://data.nashville.gov/"},
        {"name": "FHFA House Price Index (repeat-sales)", "through": through("fhfa"),
         "cadence": "quarterly", "url": "https://www.fhfa.gov/data/hpi"},
        {"name": "CFPB HMDA (home loans)", "through": str(hmda[-1]["year"]) if hmda else None,
         "cadence": "yearly", "url": "https://ffiec.cfpb.gov/data-browser/"},
    ]


def build() -> dict:
    for d in (RAW, SITE):
        d.mkdir(parents=True, exist_ok=True)
    failed.clear()

    series, forecast = zillow_series()
    if "value" not in series:
        raise RuntimeError("No home value data for the metro; keeping the previous page")

    pop = optional("popest", population, {})
    counties = sorted(pop.get("counties", {}))
    fred_data, incomes = fred_series(counties)
    series.update(fred_data)
    series.update(optional("fhfa", fhfa_series, {}))
    derive(series, CFG)
    compare_with_zillow(series)

    zips, zip_history = zip_table()
    mig = optional("irs_migration", lambda: migration(counties), {})
    hmda = optional("hmda", buyers, [])
    local = optional("metro_nashville_open_data", lambda: davidson.build(RAW), {})
    peers = optional("peer_cities", peer_cities, [])

    return {
        "meta": {"title": CFG["title"], "built": datetime.now(timezone.utc).isoformat(),
                 "failed": sorted(set(failed)), "assumptions": CFG},
        "series": series, "forecast": forecast,
        "fed": optional("fred_fed_projections", fed_projections, {}),
        "zips": zips, "zip_history": zip_history,
        "davidson": local,
        "peers": peers,
        "counties": county_table(counties, pop, incomes),
        "population": pop.get("years", []), "migration": mig, "buyers": hmda,
        "notes": tomllib.loads((ROOT / "metro_notes.toml").read_text()),
        "sources": source_table(series, zips, pop, mig, hmda, local),
    }


def render(data: dict, template: Path, out: Path) -> None:
    """Inline the data into the template, replacing the file in one step."""
    # "</" would let text inside the JSON close the script element early.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    tmp = out.with_suffix(".part")
    tmp.write_text(template.read_text().replace("__DATA__", payload))
    tmp.replace(out)


def main() -> None:
    try:
        data = build()
        render(data, ROOT / "metro_template.html", SITE / "index.html")
        # Read by metro_alerts.py.
        (OUT / "latest.json").write_text(json.dumps(data, allow_nan=False))
        # National figures for the Look up tab; the report stands without them.
        optional("lookup", lambda: lookup.build(sys.modules[__name__], SITE), None)
    except Exception as exc:
        log.exception("Metro report failed")
        notify.notify_failure(ALERTS_CFG, stage="metro", exc=exc)
        raise
    log.info(f"Saved → {SITE / 'index.html'}"
             + (f" (unavailable: {', '.join(data['meta']['failed'])})" if data["meta"]["failed"] else ""))


if __name__ == "__main__":
    main()
