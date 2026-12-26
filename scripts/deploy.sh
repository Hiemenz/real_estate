#!/usr/bin/env bash
# Bring this checkout (the one cron runs) up to the merged main branch.
# The cron-generated files in data/ are left as they are.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ "$(git branch --show-current)" == "main" ]] || { echo "Not on main; nothing changed." >&2; exit 1; }
git diff --quiet -- . ':!data' || { echo "Uncommitted code changes; nothing changed." >&2; exit 1; }

before=$(git rev-parse HEAD)
git fetch -q origin main
# Fails without touching anything if main now changes a data file edited here.
git merge -q --ff-only origin/main
if ! .venv/bin/python -m pytest -q -p no:cacheprovider; then
    echo "Tests failed. To go back: git reset --keep $before" >&2
    exit 1
fi
echo "Now at $(git log --oneline -1)"
