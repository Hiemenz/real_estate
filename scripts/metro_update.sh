#!/usr/bin/env bash
# Daily cron entry point for the metro report. Runs after daily_update.sh, which
# keeps the Realtor.com history files this reads.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

exec 200>/tmp/real_estate_metro.lock
flock -n 200 || exit 0

mkdir -p data/metro
# The venv is invoked directly: cron's PATH does not include uv.
.venv/bin/python metro.py > data/metro/metro.log 2>&1
.venv/bin/python metro_alerts.py >> data/metro/metro.log 2>&1

# Serve the ZIP dashboard from the same web server as the metro report.
ln -sfn ../../dashboard.html data/metro/site/dashboard.html

# Last, and not redirected: a new data problem exits non-zero, so run-alerting posts it.
.venv/bin/python quality.py
