#!/bin/sh
# Reproduce all results. Arguments go to the simulations, for example: ./reproduce.sh --workers 8
# Raw output is written to output/ (about 430 MB); finished simulations are skipped when the script is started again.
set -e
cd "$(dirname "$0")"
python scripts/simulate.py --all "$@"
python scripts/calibrate.py      # factors
python scripts/tables.py         # main test, comparison, departures, recalibration
python scripts/replication.py    # replication, re-selection, joint bands
python scripts/sampling.py       # sampling variability, seed pairs, profiles
python scripts/probe.py          # role of repair, misstated counts, negligible effects
python scripts/flag.py           # reliability flag
if [ -f data/case_study/panel.csv ]; then python scripts/case_study.py; fi    # the panel is not distributed
python scripts/figures.py
