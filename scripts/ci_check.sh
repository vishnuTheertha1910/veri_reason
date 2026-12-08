#!/usr/bin/env bash
# Run CI's own steps on a clean clone of HEAD (no artifacts/, no data/, no editable install).
# Only committed files are tested, exactly as in CI. Exit code is non-zero on any failure.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
if [ -x "$repo/.venv/Scripts/python.exe" ]; then
  py="$repo/.venv/Scripts/python.exe"   # Git Bash on Windows
else
  py="$repo/.venv/bin/python"           # Linux / macOS
fi

tmp="$(mktemp -d)"
trap 'cd "$repo" && rm -rf "$tmp"' EXIT

git clone -q "$repo" "$tmp/clone"
cd "$tmp/clone"
export PYTHONPATH="$tmp/clone"          # import the clone's code, not the editable install

"$py" -m ruff check .
"$py" -m ruff format --check .
"$py" -m pytest -m "not data and not nli and not llm" -q -p no:cacheprovider
echo "ci_check: all CI steps passed"
