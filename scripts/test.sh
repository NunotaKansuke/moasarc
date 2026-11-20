#!/usr/bin/env bash
# Usage: scripts/test.sh [quick|kepler|slow|all] [extra pytest args]
#   quick (default): everything except the live-NUTS e2e test (~30 s)
#   kepler:          only kepler/eccentricity/LOM tests (~6 s)
#   slow:            PB24160 end-to-end (real data + live NUTS; minutes)
#   all:             quick + slow
set -euo pipefail
cd "$(dirname "$0")/.."
export JAX_ENABLE_X64=1
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
mode="${1:-quick}"; shift || true
case "$mode" in
  quick)  exec python -m pytest tests -q -rs "$@" ;;
  kepler) exec python -m pytest tests -q -rs -k "kepler or lom or eccentric" "$@" ;;
  slow)   exec python -m pytest tests -q -rs -m slow "$@" ;;
  all)    exec python -m pytest tests -q -rs -m "slow or not slow" "$@" ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
