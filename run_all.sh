#!/usr/bin/env bash
# Runs the whole pipeline on Mac/Linux:  bash run_all.sh
set -e
python3 -m pip install -r requirements.txt
python3 src/sql_layer.py
python3 src/eda.py
python3 src/train.py
python3 src/risk_analysis.py
python3 src/export_powerbi.py
echo "Done. Charts and portfolio_scored.csv are in reports/"
