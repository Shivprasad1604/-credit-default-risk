# Credit Card Default Risk & Expected-Loss Model
 https://credit-risk-ledger.streamlit.app/

An end-to-end **credit risk** project: it predicts each customer's **Probability of Default (PD)**, explains the drivers behind each prediction, segments the portfolio into risk tiers, and estimates **expected credit loss** for a **Power BI** dashboard.

**Tools:** Python · SQL (SQLite / MySQL) · pandas · scikit-learn · XGBoost · SHAP · Matplotlib · Power BI

---

## Problem

When a bank issues a credit card it is lending money, and a customer who stops paying is a direct loss. A risk team cannot monitor tens of thousands of accounts equally, so it needs to know:

1. **Who** is likely to default next month?
2. **Why** is the model flagging them?
3. **How much** money is at risk, and where should the team focus?

## Key results

| Metric | Value |
|---|---|
| Records | 30,000 customers |
| Features | 26 (23 raw + 3 engineered) |
| Default rate | 22.1% |
| Final model | XGBoost, tuned with GridSearchCV (5-fold CV) |
| ROC-AUC | **0.782** |
| Gini | **0.563** |
| Recall on defaulters | **62.8%** |
| F1 | 0.509 untuned → **0.534** tuned |
| Risk tiers | Actual default rate **8% → 22% → 51% → 79%** |
| Concentration | Top 20% of accounts capture **53%** of all defaulters |
| Expected loss | **~US$18.6M** (PD × exposure, LGD 100%; an upper bound) |

---

## Dataset

UCI Machine Learning Repository, *Default of Credit Card Clients* (Taiwan, 2005). The CSV is bundled in `data/raw/`.

| Group | Features | Meaning |
|---|---|---|
| Customer | `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Credit limit and profile |
| Repayment status | `PAY_1`–`PAY_6` | Months late in each of the last 6 months |
| Bill amounts | `BILL_AMT1`–`BILL_AMT6` | Monthly bill statement |
| Payment amounts | `PAY_AMT1`–`PAY_AMT6` | Amount actually paid each month |

Repayment codes: −2 no balance, −1 paid in full, 0 revolving credit, 1–8 months late. Target: `DEFAULT` (1 = defaults next month).

---

## Architecture

```
DATA LAYER        UCI CSV (30,000 rows) ─► SQLite ─► SQL risk profiling
                                   │
PROCESSING LAYER  EDA ─► Cleaning ─► Feature engineering ─► Stratified split + scaling
                                   │
MODELLING LAYER   Logistic Regression · Random Forest · XGBoost
                  GridSearchCV (5-fold) ─► tuned XGBoost ─► SHAP
                                   │
OUTPUT LAYER      PD per customer ─► 4 risk tiers ─► Expected loss ─► Power BI
```

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `src/sql_layer.py` | Loads the data into SQLite and runs risk-profiling queries |
| 2 | `src/eda.py` | Six EDA charts |
| 3 | `src/train.py` | Cleaning, features, split, benchmark, grid search, evaluation |
| 4 | `src/risk_analysis.py` | SHAP, risk tiers, expected loss |
| 5 | `src/export_powerbi.py` | Writes `reports/portfolio_scored.csv` for Power BI |

`src/preprocess.py` holds the shared loading, cleaning and feature-engineering code.

---

## 1. SQL profiling

- Default rate falls from **36.1%** (limit under 50k) to **13.7%** (300k and above).
- Customers **2+ months late and over 80% utilised**: 1,355 accounts defaulting at **66.0%**, three times the portfolio rate.

A MySQL version of every query, with table creation and CSV import, is in `sql/queries_mysql.sql`.

## 2. EDA

- **Imbalance:** 78% non-default vs 22% default, so accuracy is misleading.
- **Repayment status is the strongest signal:** 12.8% default rate for on-time payers vs **69.1%** at 2 months late.
- **Redundancy:** `BILL_AMT1–6` correlate at 0.80–0.95.
- **Age does not separate the groups:** median age is 34 for both.

## 3. Cleaning

- Renamed `PAY_0` → `PAY_1` (quirk in the source file).
- Merged undocumented `EDUCATION` codes 0, 5, 6 into 4 ("others") and `MARRIAGE` 0 into 3, keeping every customer.
- Dropped `ID`.
- Kept outliers on purpose: extreme limits, balances and delinquency are signal in credit risk.

## 4. Feature engineering

| Feature | Formula | Captures |
|---|---|---|
| `AVG_UTILIZATION` | mean(BILL_AMT1–6) ÷ LIMIT_BAL, capped at 5 | How maxed-out the customer is |
| `TOTAL_DELAY` | sum of positive PAY_1–6 values | Cumulative delinquency |
| `PAY_TO_BILL` | sum(PAY_AMT) ÷ (sum(BILL_AMT) + 1) | Share of the bill actually repaid |

## 5. Preprocessing

- 80/20 **stratified** split, so both halves keep the 22% default rate.
- `StandardScaler` **fitted on the training set only** to avoid data leakage (used by Logistic Regression).
- **Class weighting** instead of SMOTE (`class_weight="balanced"`, XGBoost `scale_pos_weight = 3.52`), so every training row is a real customer.

## 6. Modelling and tuning

Results on the 20% hold-out set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 76.7% | 0.477 | 56.6% | 0.518 | 0.746 |
| Random Forest | **79.8%** | **0.547** | 48.8% | 0.516 | 0.761 |
| XGBoost (untuned) | 75.4% | 0.456 | 57.6% | 0.509 | 0.755 |
| **XGBoost (tuned)** | 75.7% | 0.464 | **62.8%** | **0.534** | **0.782** |

Grid: `max_depth` [3, 4, 6] × `learning_rate` [0.05, 0.1] × `n_estimators` [200, 400] × `subsample` [0.8, 1.0], scored on F1 with 5-fold CV. Best: depth 3, learning rate 0.05, 200 trees, subsample 1.0.

**Why tuned XGBoost:** Random Forest has the highest accuracy but catches 48.8% of defaulters; tuned XGBoost catches 62.8% and ranks customers best (highest ROC-AUC). A missed default is a capital loss while a false alarm means extra monitoring, so the model was chosen on recall and ranking power, not accuracy.

## 7. SHAP explainability

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | `TOTAL_DELAY` (engineered) | 0.556 |
| 2 | `PAY_1` | 0.267 |
| 3 | `AVG_UTILIZATION` (engineered) | 0.169 |
| 4 | `BILL_AMT1` | 0.131 |
| 5 | `LIMIT_BAL` | 0.122 |

Two of the top three drivers are engineered features. SHAP also gives a reason for each individual prediction, which supports adverse-action explanations in regulated lending.

## 8. Risk tiers

| Tier | Share | Avg predicted PD | Actual default rate |
|---|---|---|---|
| Low | 50% | 24.7% | 7.9% |
| Medium | 30% | 47.5% | 21.7% |
| High | 15% | 76.2% | 51.4% |
| Critical | 5% | 91.3% | 78.9% |

The actual default rate rises at every step, so the model rank-orders the portfolio correctly. The top 5% of accounts capture 18% of defaulters and the top 20% capture 53%.

## 9. Expected loss

```
Expected Loss = PD × EAD × LGD
```

PD from the model, EAD = latest outstanding balance (`BILL_AMT1`), LGD = 100%.
**Total: NT$605.5M ≈ US$18.6M** (≈ US$13.0M at a 70% LGD).

## 10. Power BI

`reports/portfolio_scored.csv` has one row per customer with PD, tier, exposure, expected loss, credit band and age group. Build steps and DAX measures are in `POWERBI_GUIDE.md`.

---

## Project structure

```
credit-risk/
├── data/raw/UCI_Credit_Card.csv     dataset
├── src/
│   ├── preprocess.py                shared loading, cleaning, features
│   ├── sql_layer.py                 step 1: SQL profiling
│   ├── eda.py                       step 2: EDA charts
│   ├── train.py                     step 3: benchmark, tuning, evaluation
│   ├── risk_analysis.py             step 4: SHAP, tiers, expected loss
│   └── export_powerbi.py            step 5: Power BI export
├── sql/queries_mysql.sql            MySQL version of the queries
├── models/                          xgb_best.joblib, scaler.joblib
├── reports/                         charts, metrics, portfolio_scored.csv
├── POWERBI_GUIDE.md
├── requirements.txt
├── run_all.sh / run_all.bat
└── README.md
```

## How to run

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python src/sql_layer.py
python src/eda.py
python src/train.py          # about 1 minute (grid search)
python src/risk_analysis.py
python src/export_powerbi.py
```

Or run everything at once: `bash run_all.sh` (Mac/Linux) or `run_all.bat` (Windows). On Mac, use `python3` if `python` is not found.

---

## Limitations

- **PD is not calibrated.** Class weighting pushes predicted probabilities up: the average PD is 42.6% against an actual default rate of 22.1%. Rankings are reliable, but probabilities overstate risk, so the expected-loss figure is roughly double a calibrated estimate.
- **LGD assumed 100%**, which also makes expected loss an upper bound.
- **EAD ignores undrawn credit** (no credit conversion factor).
- Categorical codes are used as integers rather than one-hot encoded.
- No fairness testing, even though `SEX` raises fair-lending concerns.
- Random split rather than out-of-time validation; data is from Taiwan in 2005.

## Next steps

1. Calibrate PD (Platt scaling or isotonic regression) before using it for expected loss.
2. Add trend features so improving and deteriorating customers are told apart.
3. Choose the decision threshold from the cost of a missed default vs a false alarm.
4. Test for disparate impact and review the use of `SEX`.
5. Validate out-of-time and monitor drift with PSI.
6. Model LGD and EAD separately.

---

## Interactive dashboard (Streamlit)

`app.py` is a web dashboard built on the pipeline's outputs. It has five pages: the portfolio overview, risk tiers with a review-capacity curve and a what-if loss simulator, a searchable watch list, a live scorer with a SHAP explanation, and model metrics. The sidebar filters by tier, credit band and age, and has an LGD slider. Clicking a bar in the credit-limit or age chart filters the whole page. There is a dark and a light theme. The look lives in `ui/`: tokens and chart template in `theme.py`, page styles in `styles.css`, custom widgets in `components/`.

```bash
pip install -r requirements.txt
streamlit run app.py          # or double-click run_app.bat -> http://localhost:8501
```

### Deploy free on Streamlit Community Cloud
1. Push this folder to a public GitHub repo. `models/` and `reports/` must be committed, because the app reads them.
2. Go to https://share.streamlit.io, choose **Create app**, pick the repo, branch `main`, main file `app.py`, and Python 3.12.
3. Click **Deploy**. You get a public `https://<name>.streamlit.app` URL.
