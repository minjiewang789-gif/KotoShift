#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python -m unittest discover -s tests -v
python -m lab.experiment
python -m lab.summarize
python -m lab.export
node tests/parity.cjs
