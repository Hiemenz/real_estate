"""Davidson County open-data grouping, with Metro's server replaced by canned rows."""
from datetime import date

import davidson


def test_zip5_cleans_the_formats_metro_uses():
    assert davidson.zip5("37013.0") == "37013"
    assert davidson.zip5(None) is None and davidson.zip5("") is None and davidson.zip5("3701") is None


def test_shift_crosses_year_ends():
    assert davidson.shift(date(2026, 1, 20), -1) == date(2025, 12, 1)
    assert davidson.shift(date(2026, 12, 1), -24) == date(2024, 12, 1)


def test_only_dwellings_count_as_new_homes():
    kinds = {s: davidson.home_kind(s) for s in
             ["Single Family Residence", "Multifamily, Townhome", "Duplex", "Detached Accessory Dwelling Unit",
              "Accessory Structure, Garage", "Accessory Structure, Pools - Residential", None]}
    assert kinds == {"Single Family Residence": "single", "Multifamily, Townhome": "multi", "Duplex": "multi",
                     "Detached Accessory Dwelling Unit": "accessory", "Accessory Structure, Garage": None,
                     "Accessory Structure, Pools - Residential": None, None: None}


def test_crime_groups_leave_out_inquiries_and_simple_assault():
    assert [davidson.crime_kind(c) for c in ("13A", "13B", "240", "23F", "740", "11A", None)] == \
        ["violent", None, "property", "property", None, None, None]


def test_build_groups_by_zip_and_skips_missing_zips(tmp_path, monkeypatch):
    def fake(layer, where, by):
        if layer == davidson.PERMITS and "New" in where:
            return [{"ZIP": "37206", "Permit_Subtype_Description": "Single Family Residence", "n": 5},
                    {"ZIP": "37206", "Permit_Subtype_Description": "Accessory Structure, Shed / Storage Bldg", "n": 9},
                    {"ZIP": None, "Permit_Subtype_Description": "Duplex", "n": 3}]
        if layer == davidson.PERMITS:
            return [{"ZIP": "37206", "n": 2}]
        if layer == davidson.POLICE:
            return [{"Offense_NIBRS": "13A", "n": 1}]
        return [{"ZIP": "37206", "Permit_Subtype_Description": "Short Term Rental – Not Owner Occupied", "n": 7},
                {"ZIP": "37206", "Permit_Subtype_Description": "Short Term Rental - Owner Occupied", "n": 3}]
    monkeypatch.setattr(davidson, "counts", fake)
    monkeypatch.setattr(davidson, "MONTHS_SHOWN", 3)
    out = davidson.build(tmp_path, today=date(2026, 12, 14))
    assert out["zips"]["37206"]["homes"] == 5 and out["zips"]["37206"]["demolitions"] == 2
    assert {c["type"]: c["now"] for c in out["crime"]}["Aggravated assault"] == 1
    assert "violent" not in out["zips"]["37206"]
    assert (out["zips"]["37206"]["str"], out["zips"]["37206"]["str_non_owner"]) == (10, 7)
    assert [m["month"] for m in out["months"]] == ["2026-09", "2026-10", "2026-11"]
    assert out["from"] == "2025-12-01" and out["to"] == "2026-12-01"
