"""National ZIP and county figures for the report's "Look up" tab.

Written beside the page as lookup/zips0.json … zips9.json (by first digit) and
lookup/counties.json, so the page only loads what a search needs. Called by
metro.py, which is passed in as `m` for its download and series helpers.
"""
import json
from pathlib import Path

import pandas as pd

import quality

COUNTY_RENT = "zori/County_zori_uc_sfrcondomfr_sm_month.csv"
COUNTY_POP = ("https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/"
              "counties/totals/co-est2025-alldata.csv")
SAIPE = ("https://www2.census.gov/programs-surveys/saipe/datasets/2024/"
         "2024-state-and-county/est24all.txt")


def value_fields(df: pd.DataFrame, cols: list[str]) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Latest value, changes and quarterly history for a wide Zillow table.

    Changes compare the same month years apart. A row with nothing in the newest
    month has no current value.
    """
    last = df[cols[-1]]
    out = pd.DataFrame({"value": last.round()})
    for years in (1, 3, 5, 10):
        i = len(cols) - 1 - 12 * years
        out[f"chg{years}"] = (last / df[cols[i]] - 1).round(4) if i >= 0 else float("nan")
    dates = [c for c in cols if c >= "2016" and (c[5:7] in ("03", "06", "09", "12") or c == cols[-1])]
    return dates, out, df[dates].round()


def rent_fields(rents: pd.DataFrame, cols: list[str], value_date: str) -> pd.DataFrame:
    # A rent figure that stopped updating is not a current rent.
    if (pd.Timestamp(value_date) - pd.Timestamp(cols[-1])).days > 62:
        return pd.DataFrame(columns=["rent", "rent_1y"])
    return pd.DataFrame({"rent": rents[cols[-1]].round(),
                         "rent_1y": (rents[cols[-1]] / rents[cols[-13]] - 1).round(4)})


def latest_listings(path: Path, key: str) -> dict:
    """Newest month of a Realtor.com history file, read in pieces."""
    cols = [key, "month_date_yyyymm", "median_listing_price", "median_listing_price_yy",
            "median_listing_price_per_square_foot", "active_listing_count",
            "active_listing_count_yy", "median_days_on_market", "pending_ratio",
            "price_reduced_share"] + (["zip_name"] if key == "postal_code" else [])
    newest, kept = "", []
    for chunk in pd.read_csv(path, usecols=cols, dtype={key: str}, chunksize=200_000,
                             low_memory=False):
        month = chunk["month_date_yyyymm"].astype(str).str.extract(r"^(\d{6})")[0]
        top = month.dropna().max()
        if pd.isna(top) or top < newest:
            continue
        if top > newest:
            newest, kept = top, []
        kept.append(chunk[month == newest])
    df = pd.concat(kept, ignore_index=True).dropna(subset=[key])
    df[key] = df[key].str.zfill(5)
    df = quality.clean(df)
    return {r[key]: r for r in df.to_dict("records")}


def parse_incomes(text: str) -> dict:
    """County FIPS → median household income, from the Census SAIPE text file."""
    out = {}
    for line in text.splitlines():
        t = line.split()
        if len(t) > 20 and t[1] != "0" and t[20].isdigit():
            out[t[0].zfill(2) + t[1].zfill(3)] = int(t[20])
    return out


def clean(record: dict) -> dict:
    """Drop missing values; JSON has no NaN."""
    return {k: v for k, v in record.items()
            if v is not None and not (isinstance(v, float) and v != v)}


def history_list(row) -> list:
    return [None if pd.isna(v) else int(v) for v in row]


def zip_records(m, county_ids: dict) -> tuple[list, dict]:
    values = pd.read_csv(m.cached("zillow_zip_value", m.ZILLOW + f"zhvi/Zip_zhvi_{m.TIER}.csv"),
                         dtype={"RegionName": str})
    values.index = values["RegionName"].str.zfill(5)
    dates, fields, history = value_fields(values, m.date_columns(values))
    rents = pd.read_csv(m.cached("zillow_zip_rent", m.ZILLOW + "zori/Zip_zori_uc_sfrcondomfr_sm_month.csv"),
                        dtype={"RegionName": str})
    rents.index = rents["RegionName"].str.zfill(5)
    fields = fields.join(rent_fields(rents, m.date_columns(rents), dates[-1]))
    fields["yield"] = (fields["rent"] * 12 / fields["value"]).astype(float).round(4)
    listings = m.optional("lookup_zip_listings", lambda: latest_listings(
        m.DATA / m.CONFIG["sources"]["zip_history"]["filename"], "postal_code"), {})

    names = values[["City", "State", "CountyName"]].to_dict("index")
    stats, series = fields.to_dict("index"), dict(zip(history.index, history.values))
    records = {}
    for z in sorted(set(stats) | set(listings)):
        name, listed = names.get(z, {}), listings.get(z, {})
        city, _, state = str(listed.get("zip_name", "")).rpartition(", ")
        city = name.get("City") if pd.notna(name.get("City")) else city.title()
        state = name.get("State") or state.upper()
        record = {"city": city, "state": state,
                  "fips": county_ids.get((state, name.get("CountyName"))),
                  **stats.get(z, {}), **(m.listing_fields(listed) if listed else {})}
        if z in series:
            record["history"] = history_list(series[z])
        records[z] = clean(record)
    return dates, records


def county_records(m) -> tuple[list, dict, dict]:
    values = pd.read_csv(m.cached("zillow_county_value", m.ZILLOW + f"zhvi/County_zhvi_{m.TIER}.csv"),
                         dtype={"StateCodeFIPS": str, "MunicipalCodeFIPS": str})
    values.index = values["StateCodeFIPS"].str.zfill(2) + values["MunicipalCodeFIPS"].str.zfill(3)
    dates, fields, history = value_fields(values, m.date_columns(values))
    ids = {(r.State, r.RegionName): f for f, r in values[["State", "RegionName"]].iterrows()}
    abbr = {f[:2]: s for f, s in values["State"].items()}

    def rents():
        df = pd.read_csv(m.cached("zillow_county_rent", m.ZILLOW + COUNTY_RENT),
                         dtype={"StateCodeFIPS": str, "MunicipalCodeFIPS": str})
        df.index = df["StateCodeFIPS"].str.zfill(2) + df["MunicipalCodeFIPS"].str.zfill(3)
        return rent_fields(df, m.date_columns(df), dates[-1])
    fields = fields.join(m.optional("zillow_county_rent", rents, pd.DataFrame(columns=["rent", "rent_1y"])))
    fields["yield"] = (fields["rent"] * 12 / fields["value"]).astype(float).round(4)

    def population():
        df = pd.read_csv(m.cached("popest_county", COUNTY_POP), encoding="latin-1",
                         dtype={"STATE": str, "COUNTY": str})
        df = df[df["SUMLEV"] == 50]
        return {r["STATE"].zfill(2) + r["COUNTY"].zfill(3): {
            "name": r["CTYNAME"], "population": int(r["POPESTIMATE2025"]),
            "pop_growth": round(r["POPESTIMATE2025"] / r["POPESTIMATE2024"] - 1, 4),
            "domestic": int(r["DOMESTICMIG2025"]), "international": int(r["INTERNATIONALMIG2025"]),
        } for _, r in df.iterrows()}
    pop = m.optional("popest_county", population, {})
    income = m.optional("census_saipe", lambda: parse_incomes(
        m.cached("saipe", SAIPE).read_text(encoding="latin-1")), {})
    listings = m.optional("lookup_county_listings", lambda: latest_listings(
        m.DATA / m.CONFIG["sources"]["county_history"]["filename"], "county_fips"), {})

    stats, series = fields.to_dict("index"), dict(zip(history.index, history.values))
    names = values["RegionName"].to_dict()
    records = {}
    for f in sorted(set(stats) | set(pop)):
        record = {"name": names.get(f), "state": abbr.get(f[:2]), **pop.get(f, {}),
                  **stats.get(f, {}), "income": income.get(f),
                  **(m.listing_fields(listings[f]) if f in listings else {})}
        if record.get("income") and pd.notna(record.get("value")):
            record["price_to_income"] = round(record["value"] / record["income"], 2)
        if f in series:
            record["history"] = history_list(series[f])
        records[f] = clean(record)
    return dates, records, ids


def write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def build(m, site: Path) -> None:
    out = site / "lookup"
    out.mkdir(parents=True, exist_ok=True)
    county_dates, counties, ids = county_records(m)
    zip_dates, zips = zip_records(m, ids)
    for z, record in zips.items():
        if record.get("fips") in counties:
            counties[record["fips"]].setdefault("zips", []).append(z)
    for digit in "0123456789":
        write(out / f"zips{digit}.json", {"dates": zip_dates, "rows": {
            z: r for z, r in zips.items() if z.startswith(digit)}})
    write(out / "counties.json", {"dates": county_dates, "rows": counties})
    m.log.info(f"Lookup files: {len(zips):,} ZIPs, {len(counties):,} counties")
