"""STEP 4 - SHAP explainability, risk tiers and expected loss.

Run after train.py.
Run:  python src/risk_analysis.py
"""
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from preprocess import FEATURES, MODELS_DIR, REPORTS_DIR, TARGET, load_dataset

warnings.filterwarnings("ignore")
NTD_PER_USD = 32.5        # approximate exchange rate, for reporting only
LGD = 1.0                 # simplifying assumption: nothing is recovered
TIER_CUTS = [0, 0.50, 0.80, 0.95, 1.0]
TIER_NAMES = ["Low", "Medium", "High", "Critical"]


def shap_drivers(model, X_te):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_te)
    imp = (pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(values).mean(axis=0)})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp.to_csv(os.path.join(REPORTS_DIR, "shap_importance.csv"), index=False)

    top = imp.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#55A868")
    ax.set_xlabel("Mean |SHAP value| (impact on default prediction)")
    ax.set_title("Top default drivers (SHAP, tuned XGBoost)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "shap_drivers.png"), dpi=130)
    plt.close()

    shap.summary_plot(values, X_te, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "shap_summary.png"), dpi=130)
    plt.close()
    return imp


def score_portfolio(model, df):
    out = df.copy()
    out["PD"] = model.predict_proba(out[FEATURES])[:, 1]
    out["risk_tier"] = pd.qcut(out["PD"].rank(method="first", pct=True), TIER_CUTS,
                               labels=TIER_NAMES)
    out["exposure"] = out["BILL_AMT1"].clip(lower=0)          # EAD proxy
    out["expected_loss"] = out["PD"] * out["exposure"] * LGD  # EL = PD x EAD x LGD
    return out


def tier_chart(tiers):
    x = np.arange(len(tiers))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, tiers["avg_PD"], w, label="Model predicted PD", color="#4C72B0")
    ax.bar(x + w / 2, tiers["actual_default_rate"], w, label="Actual default rate", color="#C44E52")
    labels = [f"{t}\n({s:.0%})" for t, s in zip(tiers.index, tiers["share"])]
    ax.set_xticks(x, labels)
    for i, (a, b) in enumerate(zip(tiers["avg_PD"], tiers["actual_default_rate"])):
        ax.text(i - w / 2, a + 0.01, f"{a:.0%}", ha="center", fontsize=9)
        ax.text(i + w / 2, b + 0.01, f"{b:.0%}", ha="center", fontsize=9)
    ax.set_ylabel("Default probability")
    ax.set_title("Risk tiers: predicted PD vs actual default rate")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "risk_tiers.png"), dpi=130)
    plt.close()


def main():
    model = joblib.load(os.path.join(MODELS_DIR, "xgb_best.joblib"))
    X_te, _ = joblib.load(os.path.join(MODELS_DIR, "test_split.joblib"))

    imp = shap_drivers(model, X_te)
    print("=== TOP SHAP DRIVERS ===")
    print(imp.head(6).round(3).to_string(index=False))

    scored = score_portfolio(model, load_dataset())
    tiers = scored.groupby("risk_tier", observed=True).agg(
        customers=("PD", "size"), avg_PD=("PD", "mean"),
        actual_default_rate=(TARGET, "mean"), expected_loss=("expected_loss", "sum"))
    tiers["share"] = tiers["customers"] / len(scored)
    tier_chart(tiers)
    print("\n=== RISK TIERS (full portfolio) ===")
    print(tiers.round(3).to_string())

    total_def = scored[TARGET].sum()
    ranked = scored.sort_values("PD", ascending=False)
    for pct in (0.05, 0.20):
        top = ranked.head(int(len(ranked) * pct))
        print(f"Top {pct:.0%} of accounts capture {top[TARGET].sum() / total_def:.0%} of all defaulters")

    total_el = scored["expected_loss"].sum()
    print("\n=== EXPECTED LOSS (EL = PD x EAD x LGD, LGD = 100%) ===")
    print(f"Total: NT${total_el / 1e6:,.1f}M  (~US${total_el / NTD_PER_USD / 1e6:,.1f}M)")
    print(f"At a realistic 70% LGD: ~US${total_el * 0.7 / NTD_PER_USD / 1e6:,.1f}M")

    joblib.dump(scored, os.path.join(MODELS_DIR, "scored_portfolio.joblib"))
    print("\nSaved shap_drivers.png, shap_summary.png, risk_tiers.png")


if __name__ == "__main__":
    main()
