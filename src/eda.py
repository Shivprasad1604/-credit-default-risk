"""STEP 2 - Exploratory data analysis with charts.

Saves six charts to reports/.
Run:  python src/eda.py
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocess import REPORTS_DIR, BILL, clean, load_raw

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})
BLUE, RED, GREEN = "#4C72B0", "#C44E52", "#55A868"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, name))
    plt.close()


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    df = clean(load_raw())
    print(f"Shape: {df.shape} | Missing values: {df.isna().sum().sum()} "
          f"| Default rate: {df['DEFAULT'].mean():.1%}")

    # 1. Class imbalance
    fig, ax = plt.subplots(figsize=(5.5, 4))
    c = df["DEFAULT"].value_counts().sort_index()
    ax.bar(["No default (0)", "Default (1)"], c.values, color=[BLUE, RED])
    for i, v in enumerate(c.values):
        ax.text(i, v + 300, f"{v:,}\n({v / len(df):.1%})", ha="center", fontsize=10)
    ax.set_ylim(0, c.max() * 1.18)
    ax.set_ylabel("Customers")
    ax.set_title("Class imbalance: 22% of customers default")
    save("eda_1_target_balance.png")

    # 2. Default rate by latest repayment status (strongest signal)
    labels = {-2: "No balance", -1: "Paid full", 0: "Revolving", 1: "1 mo late",
              2: "2 mo late", 3: "3 mo late", 4: "4 mo late"}
    g = df[df["PAY_1"].between(-2, 4)].groupby("PAY_1")["DEFAULT"].mean() * 100
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar([labels[i] for i in g.index], g.values,
           color=[RED if i >= 1 else BLUE for i in g.index])
    for i, v in enumerate(g.values):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_ylim(0, g.max() * 1.15)
    ax.set_ylabel("Default rate (%)")
    ax.set_title("Default rate by latest repayment status")
    plt.xticks(rotation=20)
    save("eda_2_repayment_status.png")

    # 3. Credit limit distribution by outcome
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0, 600000, 40)
    ax.hist(df[df.DEFAULT == 0]["LIMIT_BAL"], bins=bins, alpha=0.65, label="No default", color=BLUE)
    ax.hist(df[df.DEFAULT == 1]["LIMIT_BAL"], bins=bins, alpha=0.65, label="Default", color=RED)
    ax.set_xlabel("Credit limit (NT$)")
    ax.set_ylabel("Customers")
    ax.set_title("Credit limit distribution: defaulters cluster at lower limits")
    ax.legend()
    save("eda_3_limit_hist.png")

    # 4. Age by outcome (a weak separator - kept as a negative result)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    bp = ax.boxplot([df[df.DEFAULT == 0]["AGE"], df[df.DEFAULT == 1]["AGE"]],
                    patch_artist=True, widths=0.55)
    ax.set_xticks([1, 2], ["No default", "Default"])
    for patch, col in zip(bp["boxes"], [BLUE, RED]):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.set_ylabel("Age")
    ax.set_title("Age by outcome: weak separator")
    save("eda_4_age_box.png")

    # 5. Correlation of the six bill columns (drove feature engineering)
    corr = df[BILL].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(6), BILL, rotation=45, ha="right")
    ax.set_yticks(range(6), BILL)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("BILL_AMT correlation: highly redundant")
    ax.grid(False)
    fig.colorbar(im, shrink=0.8)
    save("eda_5_corr_heatmap.png")

    # 6. Default rate by credit band and by education
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    band = pd.cut(df["LIMIT_BAL"], [0, 50000, 150000, 300000, 1e7],
                  labels=["<50k", "50-150k", "150-300k", "300k+"], right=False)
    b = df.groupby(band, observed=True)["DEFAULT"].mean() * 100
    axes[0].bar(b.index.astype(str), b.values, color=BLUE)
    for i, v in enumerate(b.values):
        axes[0].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
    axes[0].set_title("Default rate by credit-limit band")
    axes[0].set_ylabel("Default rate (%)")
    e = df.groupby("EDUCATION")["DEFAULT"].mean() * 100
    names = {1: "Grad", 2: "University", 3: "High school", 4: "Others"}
    axes[1].bar([names[i] for i in e.index], e.values, color=GREEN)
    for i, v in enumerate(e.values):
        axes[1].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].set_title("Default rate by education")
    save("eda_6_segments.png")

    print(f"BILL_AMT1 vs BILL_AMT2 correlation: {df['BILL_AMT1'].corr(df['BILL_AMT2']):.3f}")
    print(f"Median age - no default: {df[df.DEFAULT == 0]['AGE'].median():.0f} "
          f"| default: {df[df.DEFAULT == 1]['AGE'].median():.0f}")
    print("Saved 6 EDA charts to reports/")


if __name__ == "__main__":
    main()
