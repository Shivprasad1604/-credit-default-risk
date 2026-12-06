"""Shared data loading, cleaning and feature engineering.

Every other script imports from here, so the cleaning rules and the
26-feature list are defined in exactly one place.
"""
import os
import ssl
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_CSV = os.path.join(ROOT, "data", "raw", "UCI_Credit_Card.csv")
MODELS_DIR = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")
MIRROR_URL = ("https://raw.githubusercontent.com/YuChenAmberLu/"
              "Data-Science--Credit-Card-Default/master/UCI_Credit_Card.csv")

BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
DELAY = [f"PAY_{i}" for i in range(1, 7)]

RAW_FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + DELAY + BILL + PAY_AMT
ENGINEERED = ["AVG_UTILIZATION", "TOTAL_DELAY", "PAY_TO_BILL"]
FEATURES = RAW_FEATURES + ENGINEERED          # 23 raw + 3 engineered = 26
TARGET = "DEFAULT"


def load_raw() -> pd.DataFrame:
    """Load the bundled CSV; download it from a mirror if it is missing."""
    if not os.path.exists(RAW_CSV):
        print("[data] Local CSV not found, downloading from mirror...")
        os.makedirs(os.path.dirname(RAW_CSV), exist_ok=True)
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(MIRROR_URL, context=ctx, timeout=60) as r, \
                open(RAW_CSV, "wb") as f:
            f.write(r.read())
    return pd.read_csv(RAW_CSV)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix naming quirks and invalid category codes."""
    df = df.copy()
    df = df.rename(columns={"PAY_0": "PAY_1",
                            "default.payment.next.month": TARGET,
                            "default payment next month": TARGET})
    # Undocumented codes -> existing "others" bucket (keeps every customer)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    # Outliers are deliberately kept: in credit risk they are signal, not error.
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the correlated six-month series into three risk signals."""
    df = df.copy()
    # How maxed-out the customer runs (capped to stop extreme ratios)
    df["AVG_UTILIZATION"] = (df[BILL].mean(axis=1)
                             / df["LIMIT_BAL"].replace(0, 1)).clip(0, 5)
    # Cumulative months late; clip(lower=0) so on-time months don't cancel late ones
    df["TOTAL_DELAY"] = df[DELAY].clip(lower=0).sum(axis=1)
    # Share of the bill actually repaid (+1 avoids divide-by-zero)
    df["PAY_TO_BILL"] = df[PAY_AMT].sum(axis=1) / (df[BILL].sum(axis=1).abs() + 1)
    return df


def load_dataset() -> pd.DataFrame:
    """Full pipeline: raw CSV -> cleaned -> engineered."""
    return engineer(clean(load_raw()))
