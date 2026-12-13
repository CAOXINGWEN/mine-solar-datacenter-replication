#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${GOLD_PYTHON:-python3}" reproduce.py all "$@"
