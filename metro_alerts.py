#!/usr/bin/env python3
"""Post to Slack when a metro or ZIP figure crosses a level set in config.

    python metro_alerts.py             check the last build and send new alerts
    python metro_alerts.py --dry-run   print what is true now, send nothing
    python metro_alerts.py --test      send a test message

An alert goes out once when its condition becomes true, and re-arms when it
stops being true. Rules live in [[metro_alerts.rules]]; ZIPs you are watching
belong in the gitignored config.local.toml.
"""
import argparse
import json
import logging
import os
from pathlib import Path

import requests

from pipeline import CONFIG

log = logging.getLogger(__name__)

OUT = Path(__file__).parent / "data" / "metro"
DATA_FILE = OUT / "latest.json"
STATE_FILE = OUT / "alerts_state.json"

LABELS = {
    "mortgage_rate": ("30-year mortgage rate", "{:.2f}%"),
    "months_supply": ("months of inventory", "{:.1f}"),
    "inventory": ("homes for sale", "{:,.0f}"),
    "value": ("typical home value", "${:,.0f}"),
    "sale_price": ("median sale price", "${:,.0f}"),
    "list_price": ("median list price", "${:,.0f}"),
    "rent": ("typical rent", "${:,.0f}"),
    "active": ("active listings", "{:,.0f}"),
    "dom": ("median days on market", "{:.0f}"),
    "price_cuts": ("share of listings with a price cut", "{:.1%}"),
    "chg1": ("1-year value change", "{:+.1%}"),
    "yield": ("gross rent yield", "{:.1%}"),
}


def current(data: dict, rule: dict) -> float | None:
    """The latest value a rule looks at, or None when there isn't one."""
    if "zip" in rule:
        row = next((z for z in data["zips"] if z["zip"] == str(rule["zip"])), {})
        return row.get(rule["metric"])
    points = data["series"].get(rule["metric"])
    return points[-1][1] if points else None


def describe(rule: dict, value: float, side: str) -> str:
    label, fmt = LABELS.get(rule["metric"], (rule["metric"], "{}"))
    place = f"ZIP {rule['zip']}" if "zip" in rule else "Nashville metro"
    return (f"{place}: {label} is {fmt.format(value)}, "
            f"{side} your level of {fmt.format(rule[side])}")


def check(data: dict, rules: list, state: dict) -> tuple[list, dict]:
    """Return alerts that are newly true, and the state to remember."""
    fresh, new_state = [], {}
    for rule in rules:
        for side in ("above", "below"):
            if side not in rule:
                continue
            key = f"{rule.get('zip', 'metro')}:{rule['metric']}:{side}:{rule[side]}"
            value = current(data, rule)
            if value is None:
                log.warning(f"No value for {key}; rule skipped")
                new_state[key] = state.get(key, False)
                continue
            met = value > rule[side] if side == "above" else value < rule[side]
            if met and not state.get(key):
                fresh.append(describe(rule, value, side))
            new_state[key] = met
    return fresh, new_state


def slack_token(cfg: dict) -> str | None:
    """From the environment, else a token file (bare token or a .env file)."""
    if os.environ.get("SLACK_BOT_TOKEN"):
        return os.environ["SLACK_BOT_TOKEN"]
    if not cfg.get("slack_token_file"):
        return None
    text = Path(cfg["slack_token_file"]).expanduser().read_text()
    for line in text.splitlines():
        if line.startswith("SLACK_BOT_TOKEN="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return text.strip() if "=" not in text else None


def send(cfg: dict, text: str) -> None:
    token, channel = slack_token(cfg), cfg.get("slack_channel")
    if not token or not channel:
        raise RuntimeError("Set slack_channel and slack_token_file under [metro_alerts]")
    reply = requests.post("https://slack.com/api/chat.postMessage", timeout=20,
                          headers={"Authorization": f"Bearer {token}"},
                          json={"channel": channel, "text": text}).json()
    if not reply.get("ok"):
        raise RuntimeError(f"Slack refused the message: {reply.get('error')}")


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--test", action="store_true")
    args = parser.parse_args(argv)
    cfg = CONFIG.get("metro_alerts", {})

    if args.test:
        send(cfg, ":house: Test of the Nashville market alerts.")
        return
    data = json.loads(DATA_FILE.read_text())
    state = {} if args.dry_run or not STATE_FILE.exists() else json.loads(STATE_FILE.read_text())
    fresh, new_state = check(data, cfg.get("rules", []), state)
    if args.dry_run:
        print("\n".join(fresh) or "No rule is met right now.")
        return
    if fresh:
        # State is saved only after Slack accepts, so a failed send is retried.
        send(cfg, ":house: *Nashville market alert*\n" + "\n".join(f"• {m}" for m in fresh))
        log.info(f"Sent {len(fresh)} alert(s)")
    STATE_FILE.write_text(json.dumps(new_state, indent=2))


if __name__ == "__main__":
    main()
