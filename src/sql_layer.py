"""STEP 1 - SQL risk profiling.

Loads the raw data into a SQLite database and runs the queries a risk
analyst writes before modelling.
Run:  python src/sql_layer.py
"""
import os
import sqlite3

import pandas as pd

from preprocess import ROOT, load_raw

DB = os.path.join(ROOT, "data", "credit.db")

QUERIES = {
    "Portfolio default rate": """
        SELECT COUNT(*)                         AS total_clients,
               SUM("DEFAULT")                   AS defaulters,
               ROUND(AVG("DEFAULT") * 100, 1)   AS default_rate_pct
        FROM credit_clients;
    """,
    "Default rate by credit-limit band": """
        SELECT CASE WHEN LIMIT_BAL < 50000  THEN '1. <50k'
                    WHEN LIMIT_BAL < 150000 THEN '2. 50k-150k'
                    WHEN LIMIT_BAL < 300000 THEN '3. 150k-300k'
                    ELSE '4. 300k+' END          AS credit_band,
               COUNT(*)                         AS clients,
               ROUND(AVG("DEFAULT") * 100, 1)   AS default_rate_pct
        FROM credit_clients
        GROUP BY credit_band
        ORDER BY credit_band;
    """,
    "Default rate by latest repayment status": """
        SELECT PAY_1                            AS last_repayment_status,
               COUNT(*)                         AS clients,
               ROUND(AVG("DEFAULT") * 100, 1)   AS default_rate_pct
        FROM credit_clients
        GROUP BY PAY_1
        ORDER BY PAY_1;
    """,
    "High-risk segment (2+ months late AND >80% utilised)": """
        SELECT COUNT(*)                         AS high_risk_clients,
               ROUND(AVG("DEFAULT") * 100, 1)   AS default_rate_pct,
               ROUND(AVG(LIMIT_BAL), 0)         AS avg_credit_limit
        FROM credit_clients
        WHERE PAY_1 >= 2
          AND BILL_AMT1 > 0.8 * LIMIT_BAL;
    """,
    "Default rate by education code (raw, before cleaning)": """
        SELECT EDUCATION,
               COUNT(*)                         AS clients,
               ROUND(AVG("DEFAULT") * 100, 1)   AS default_rate_pct
        FROM credit_clients
        GROUP BY EDUCATION
        ORDER BY EDUCATION;
    """,
}


def build_database():
    df = load_raw().rename(columns={"PAY_0": "PAY_1",
                                    "default.payment.next.month": "DEFAULT"})
    with sqlite3.connect(DB) as con:
        df.to_sql("credit_clients", con, if_exists="replace", index=False)
    print(f"Loaded {len(df):,} rows into {DB} -> table 'credit_clients'")


def main():
    build_database()
    with sqlite3.connect(DB) as con:
        for title, sql in QUERIES.items():
            print(f"\n--- {title} ---")
            print(pd.read_sql_query(sql, con).to_string(index=False))


if __name__ == "__main__":
    main()
