#!/usr/bin/env bash
set -eu
base="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$base${PYTHONPATH:+:$PYTHONPATH}"
exec python -m steer.runner "$@"
