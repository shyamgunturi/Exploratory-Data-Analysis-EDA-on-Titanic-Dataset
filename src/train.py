"""Train and compare survival classifiers.

Usage:  python src/train.py
Outputs: models/model.joblib, reports/metrics.json, reports/figures/{confusion_matrix,roc_curve}.png
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import RAW_COLUMNS, TARGET, build_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def models():
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000, C=0.5),
        "Random forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=SEED),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED),
    }


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    X, y = df[RAW_COLUMNS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"])
        results[name] = {m: {"mean": round(float(s[f"test_{m}"].mean()), 3), "std": round(float(s[f"test_{m}"].std()), 3)}
                         for m in ["accuracy", "f1", "roc_auc"]}
        print(f"{name:26s} acc {results[name]['accuracy']['mean']:.3f}  F1 {results[name]['f1']['mean']:.3f}  "
              f"AUC {results[name]['roc_auc']['mean']:.3f}")

    candidates = {k: v for k, v in results.items() if k != "Majority-class baseline"}
    best_name = max(candidates, key=lambda n: candidates[n]["roc_auc"]["mean"])
    best = Pipeline([("prep", build_preprocessor()), ("model", models()[best_name])]).fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred)), 3),
        "recall": round(float(recall_score(y_test, pred)), 3),
        "f1": round(float(f1_score(y_test, pred)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
        "baseline_accuracy": round(float((y_test == y_train.mode()[0]).mean()), 3),
        "test_passengers": int(len(y_test)),
    }
    print(f"\nBest: {best_name}  test {test}")

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(best, ROOT / "models" / "model.joblib", compress=3)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(
        {"cross_validation": results, "best_model": best_name, "test": test,
         "split": "80/20 stratified, seed 42; model chosen by 5-fold CV ROC-AUC on training set only"}, indent=2))

    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Died", "Survived"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_name} — test set")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, name=best_name, ax=ax, curve_kwargs={"color": "#2E5C8A"})
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_title("ROC curve — test set")
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curve.png", dpi=120)


if __name__ == "__main__":
    main()
