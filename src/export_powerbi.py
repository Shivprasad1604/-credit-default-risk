"""STEP 5 - Export the scored portfolio for the Power BI dashboard.

Run after risk_analysis.py.
Run:  python src/export_powerbi.py
Then in Power BI: Get Data -> Text/CSV -> reports/portfolio_scored.csv
"""
import os

import joblib
import pandas as pd

from preprocess import MODELS_DIR, REPORTS_DIR

COLUMNS = ["customer_id", "LIMIT_BAL", "credit_band", "AGE", "age_group", "EDUCATION",
           "MARRIAGE", "PAY_1", "AVG_UTILIZATION", "TOTAL_DELAY", "PAY_TO_BILL",
           "DEFAULT", "PD", "risk_tier", "exposure", "expected_loss"]


def main():
    df = joblib.load(os.path.join(MODELS_DIR, "scored_portfolio.joblib")).reset_index(drop=True)
    df["customer_id"] = df.index + 1
    df["credit_band"] = pd.cut(df["LIMIT_BAL"], [0, 50000, 150000, 300000, 1e7],
                               labels=["<50k", "50k-150k", "150k-300k", "300k+"], right=False)
    df["age_group"] = pd.cut(df["AGE"], [0, 30, 40, 50, 120],
                             labels=["<30", "30-39", "40-49", "50+"], right=False)
    out = df[COLUMNS].copy()
    out["PD"] = out["PD"].round(4)
    out["AVG_UTILIZATION"] = out["AVG_UTILIZATION"].round(4)
    out["PAY_TO_BILL"] = out["PAY_TO_BILL"].round(4)
    out["expected_loss"] = out["expected_loss"].round(0)
    path = os.path.join(REPORTS_DIR, "portfolio_scored.csv")
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out):,} rows, {len(COLUMNS)} columns)")
    print(out.head().to_string(index=False))


if __name__ == "__main__":
    main()
