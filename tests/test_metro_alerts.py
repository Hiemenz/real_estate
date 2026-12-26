"""Threshold alerts fire on crossing, not every day."""
import metro_alerts

DATA = {"series": {"mortgage_rate": [["2026-12-03", 6.5]]},
        "zips": [{"zip": "37206", "value": 500_000, "rent": None}]}


def test_alert_fires_once_then_rearms():
    rules = [{"metric": "mortgage_rate", "below": 6.75}]
    fresh, state = metro_alerts.check(DATA, rules, {})
    assert len(fresh) == 1 and "6.50%" in fresh[0]
    assert metro_alerts.check(DATA, rules, state)[0] == []

    higher = {**DATA, "series": {"mortgage_rate": [["2026-12-10", 7.0]]}}
    _, rearmed = metro_alerts.check(higher, rules, state)
    assert len(metro_alerts.check(DATA, rules, rearmed)[0]) == 1


def test_zip_rule_and_missing_value():
    rules = [{"zip": "37206", "metric": "value", "above": 450_000},
             {"zip": "37206", "metric": "rent", "below": 2000}]
    fresh, _ = metro_alerts.check(DATA, rules, {})
    assert fresh == ["ZIP 37206: typical home value is $500,000, above your level of $450,000"]
