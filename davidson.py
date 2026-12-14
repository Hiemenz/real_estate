"""Davidson County detail from Metro Nashville's open data (ArcGIS feature services).

Everything is counted on Metro's servers (`outStatistics`), so no individual
record is downloaded. The short-term rental and police layers contain owner
names, phone numbers and victim details, and none of those fields is requested.

Counts are over whole calendar months, newest 12 against the 12 before.
"""
import json
import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

BASE = "https://services2.arcgis.com/HdTo6HJqh92wn4D8/arcgis/rest/services"
PERMITS = "Building_Permits_Issued_2"
POLICE = "Metro_Nashville_Police_Department_Incidents_view"
RENTALS = "Residential_Short_Term_Rental_Permits_view"
MONTHS_SHOWN = 36

# New dwellings; sheds, garages, pools and decks are left out.
SINGLE = {"Single Family Residence"}
MULTI_WORDS = ("Multifamily", "Duplex")
ACCESSORY_HOMES = {"Detached Accessory Dwelling Unit", "Accessory Apartment"}
# FBI offense groups by NIBRS code: murder, robbery, aggravated assault; burglary,
# larceny, motor vehicle theft and arson. Sexual offenses are left out because
# MNPD codes them inconsistently (code 11A has a handful of records a year).
VIOLENT = {"09A", "120", "13A"}
PROPERTY = {"200", "220", "240"} | {f"23{c}" for c in "ABCDEFGH"}
CRIME_LABELS = {"09A": "Murder", "120": "Robbery", "13A": "Aggravated assault",
                "200": "Arson", "220": "Burglary", "240": "Motor vehicle theft",
                **{f"23{c}": "Theft and larceny" for c in "ABCDEFGH"}}


def query(layer: str, **params) -> list:
    """All rows of one aggregate query, following Metro's paging."""
    rows, offset = [], 0
    while True:
        for attempt in range(3):
            try:
                r = requests.get(f"{BASE}/{layer}/FeatureServer/0/query", timeout=120,
                                 params={"f": "json", "resultOffset": offset, **params})
                r.raise_for_status()
                body = r.json()
                if "error" in body:
                    raise RuntimeError(body["error"].get("message", body["error"]))
                break
            except (requests.RequestException, RuntimeError):
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        rows += [f["attributes"] for f in body["features"]]
        if not body.get("exceededTransferLimit"):
            return rows
        offset = len(rows)


def counts(layer: str, where: str, by: str) -> list:
    """Row counts grouped by one or more comma-separated fields."""
    stat = [{"statisticType": "count", "onStatisticField": by.split(",")[0],
             "outStatisticFieldName": "n"}]
    return query(layer, where=where, groupByFieldsForStatistics=by,
                 outStatistics=json.dumps(stat))


def ts(d: date) -> str:
    return f"timestamp '{d:%Y-%m-%d} 00:00:00'"


def between(field: str, start: date, end: date) -> str:
    return f"{field} >= {ts(start)} AND {field} < {ts(end)}"


def shift(d: date, months: int) -> date:
    """First of the month, `months` away from d's month."""
    total = d.year * 12 + d.month - 1 + months
    return date(total // 12, total % 12 + 1, 1)


def home_kind(subtype: str | None) -> str | None:
    if subtype in SINGLE:
        return "single"
    if subtype and subtype.startswith(MULTI_WORDS):
        return "multi"
    if subtype in ACCESSORY_HOMES:
        return "accessory"
    return None


def zip5(value) -> str | None:
    """'37013.0' → '37013'; blanks and junk → None."""
    text = str(value or "").split(".")[0].strip()
    return text if len(text) == 5 and text.isdigit() else None


def crime_kind(code: str | None) -> str | None:
    return "violent" if code in VIOLENT else "property" if code in PROPERTY else None


def blank() -> dict:
    return {"homes": 0, "single": 0, "multi": 0, "accessory": 0, "demolitions": 0,
            "str": 0, "str_non_owner": 0}


def permit_counts(start: date, end: date) -> dict:
    """ZIP → new dwellings permitted by kind, and demolitions, for a window."""
    out: dict = {}
    where = between("Date_Issued", start, end)
    for r in counts(PERMITS, f"Permit_Type_Description = 'Building Residential - New' AND {where}",
                    "ZIP,Permit_Subtype_Description"):
        z, kind = zip5(r["ZIP"]), home_kind(r["Permit_Subtype_Description"])
        if z and kind:
            row = out.setdefault(z, blank())
            row[kind] += r["n"]
            row["homes"] += r["n"]
    for r in counts(PERMITS, f"Permit_Type_Description = 'Building Demolition Permit' AND {where}", "ZIP"):
        if zip5(r["ZIP"]):
            out.setdefault(zip5(r["ZIP"]), blank())["demolitions"] += r["n"]
    return out


def crime_counts(start: date, end: date) -> dict:
    """Countywide offense records by type. Per-ZIP counts are not offered: most
    police records have no ZIP (about 55% of violent and 85% of property ones)."""
    out = {label: 0 for label in CRIME_LABELS.values()}
    for r in counts(POLICE, between("Incident_Occurred", start, end), "Offense_NIBRS"):
        label = CRIME_LABELS.get(r["Offense_NIBRS"])
        if label:
            out[label] += r["n"]
    return out


def rental_counts(today: date) -> dict:
    """Short-term rental permits in force today, by ZIP and owner occupancy."""
    out: dict = {}
    where = f"Permit_Status = 'ISSUED' AND Expiration_Date >= {ts(today)}"
    for r in counts(RENTALS, where, "ZIP,Permit_Subtype_Description"):
        z = zip5(r["ZIP"])
        if z:
            row = out.setdefault(z, blank())
            row["str"] += r["n"]
            if "not owner" in r["Permit_Subtype_Description"].lower() or "non-owner" in r["Permit_Subtype_Description"].lower():
                row["str_non_owner"] += r["n"]
    return out


def month_row(month: date) -> dict:
    end = shift(month, 1)
    homes = sum(r["n"] for r in counts(
        PERMITS, f"Permit_Type_Description = 'Building Residential - New' AND {between('Date_Issued', month, end)}",
        "Permit_Subtype_Description") if home_kind(r["Permit_Subtype_Description"]))
    kinds = {"violent": 0, "property": 0}
    for r in counts(POLICE, between("Incident_Occurred", month, end), "Offense_NIBRS"):
        kind = crime_kind(r["Offense_NIBRS"])
        if kind:
            kinds[kind] += r["n"]
    return {"month": f"{month:%Y-%m}", "homes": homes, **kinds}


def monthly(raw: Path, this_month: date) -> list:
    """Whole months, oldest first. A finished month is fetched once and kept."""
    path = raw / "davidson_months.json"
    kept = json.loads(path.read_text()) if path.exists() else {}
    rows = []
    for back in range(MONTHS_SHOWN, 0, -1):
        month = shift(this_month, -back)
        key = f"{month:%Y-%m}"
        # Late-filed reports change the newest months, so those are re-read.
        if key not in kept or back <= 2:
            kept[key] = month_row(month)
        rows.append(kept[key])
    path.write_text(json.dumps(kept))
    return rows


def build(raw: Path, today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    this_month = today.replace(day=1)
    start, mid = shift(this_month, -12), shift(this_month, -24)

    now_p, prev_p = permit_counts(start, this_month), permit_counts(mid, start)
    crime_now, crime_prev = crime_counts(start, this_month), crime_counts(mid, start)
    rentals = rental_counts(today)

    zips = {}
    for z in sorted(set(now_p) | set(rentals) | set(prev_p)):
        p, pp, s = (d.get(z, blank()) for d in (now_p, prev_p, rentals))
        zips[z] = {"homes": p["homes"], "homes_prev": pp["homes"], "single": p["single"],
                   "multi": p["multi"], "accessory": p["accessory"], "demolitions": p["demolitions"],
                   "str": s["str"], "str_non_owner": s["str_non_owner"]}
    return {
        "from": f"{start:%Y-%m-%d}", "to": f"{this_month:%Y-%m-%d}",
        "zips": zips, "months": monthly(raw, this_month),
        "crime": [{"type": k, "now": crime_now[k], "prev": crime_prev[k],
                   "group": "violent" if k in ("Murder", "Robbery", "Aggravated assault") else "property"}
                  for k in dict.fromkeys(CRIME_LABELS.values())],
        "totals": {k: sum(z[k] for z in zips.values()) for k in next(iter(zips.values()))} if zips else {},
    }
