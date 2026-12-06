"""STEP 3 - Preprocess, benchmark three models, tune XGBoost, evaluate.

Saves the tuned model, the test split and a metrics file used by later steps.
Run:  python src/train.py
"""
import json
import os
import warnings

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from preprocess import FEATURES, MODELS_DIR, REPORTS_DIR, TARGET, load_dataset

warnings.filterwarnings("ignore")
SEED = 42


def score(y_true, pred, proba):
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba)}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_dataset()
    X, y = df[FEATURES], df[TARGET]
    print(f"Rows: {len(df):,} | Features: {len(FEATURES)} | Default rate: {y.mean():.1%}")

    # ---- Preprocessing: stratified split, then scale on TRAIN ONLY (no leakage) ----
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    # Imbalance: class weighting (no synthetic borrowers, unlike SMOTE)
    scale_pos = (y_tr == 0).sum() / (y_tr == 1).sum()
    print(f"scale_pos_weight (imbalance ratio): {scale_pos:.2f}")

    # ---- Benchmark: one model per family ----
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                n_jobs=-1, random_state=SEED)
    xgb_base = XGBClassifier(scale_pos_weight=scale_pos, eval_metric="logloss",
                             random_state=SEED, n_jobs=-1)

    results = {}
    lr.fit(X_tr_s, y_tr)          # linear model needs scaled inputs
    results["LogisticRegression"] = score(y_te, lr.predict(X_te_s), lr.predict_proba(X_te_s)[:, 1])
    rf.fit(X_tr, y_tr)            # trees split on thresholds, scaling not needed
    results["RandomForest"] = score(y_te, rf.predict(X_te), rf.predict_proba(X_te)[:, 1])
    xgb_base.fit(X_tr, y_tr)
    results["XGBoost (untuned)"] = score(y_te, xgb_base.predict(X_te), xgb_base.predict_proba(X_te)[:, 1])

    # ---- Hyperparameter tuning: GridSearchCV, 5-fold CV, scored on F1 ----
    grid = {"max_depth": [3, 4, 6],
            "learning_rate": [0.05, 0.1],
            "n_estimators": [200, 400],
            "subsample": [0.8, 1.0]}
    gs = GridSearchCV(
        XGBClassifier(scale_pos_weight=scale_pos, colsample_bytree=0.8,
                      eval_metric="logloss", random_state=SEED, n_jobs=1),
        grid, scoring="f1", cv=5, n_jobs=-1)
    print(f"Grid search: {len(gs.param_grid['max_depth']) * 2 * 2 * 2} combinations x 5 folds...")
    gs.fit(X_tr, y_tr)
    best = gs.best_estimator_
    results["XGBoost (tuned)"] = score(y_te, best.predict(X_te), best.predict_proba(X_te)[:, 1])

    comp = pd.DataFrame(results).T.round(3)
    comp.index.name = "model"
    comp.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"))
    print("\n=== MODEL BENCHMARK (20% hold-out test set) ===")
    print(comp.to_string())
    print(f"\nBest params: {gs.best_params_}")

    tuned = results["XGBoost (tuned)"]
    gini = 2 * tuned["roc_auc"] - 1
    print(f"Tuned XGBoost -> ROC-AUC {tuned['roc_auc']:.3f} | Gini {gini:.3f} | "
          f"Recall {tuned['recall']:.1%} | F1 {results['XGBoost (untuned)']['f1']:.3f} -> {tuned['f1']:.3f}")
    print("\n" + classification_report(y_te, best.predict(X_te),
                                       target_names=["No default", "Default"]))

    # ---- Save artifacts for later steps ----
    joblib.dump(best, os.path.join(MODELS_DIR, "xgb_best.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump((X_te, y_te), os.path.join(MODELS_DIR, "test_split.joblib"))
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump({"benchmark": results, "best_params": gs.best_params_,
                   "gini": gini, "scale_pos_weight": scale_pos}, f, indent=2)
    print("Saved model, scaler, test split and metrics.")


if __name__ == "__main__":
    main()
