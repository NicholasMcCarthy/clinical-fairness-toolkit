#!/usr/bin/env bash
set -euo pipefail

# Consolidate run artifacts and rebuild report/figure/table outputs.

python -m cft.cli summarize --outputs outputs/runs --out outputs/results.csv --aggregate-out outputs/results_agg.csv
python scripts/build_report.py
python scripts/pub/pub_figures.py --agg outputs/results_agg.csv --outdir outputs/plots/static
python scripts/pub/pub_figures_plus.py --results outputs/results.csv --agg outputs/results_agg.csv --outdir outputs/plots/static
python scripts/pub/pub_tables.py --agg outputs/results_agg.csv --outdir outputs/pub/tables
