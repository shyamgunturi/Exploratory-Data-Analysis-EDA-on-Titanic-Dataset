"""Export an interpretable logistic regression model to JSON for the browser app.

The web app runs entirely client-side (GitHub Pages), so it re-implements the same
preprocessing in JavaScript using the parameters saved here. Parity with
scikit-learn is checked by tests/test_web_model.mjs using vectors saved below.

Usage:  python src/export_web_model.py
Output: web/model.json, web/parity_cases.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL, NUMERIC, RAW_COLUMNS, TARGET, add_features, build_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def main():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    X, y = df[RAW_COLUMNS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipe = Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression(max_iter=1000, C=0.5))])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]

    cols = pipe.named_steps["prep"].named_steps["columns"]
    num = cols.named_transformers_["num"]
    cat = cols.named_transformers_["cat"]
    model = pipe.named_steps["model"]
    coef = model.coef_[0].tolist()

    n_num = len(NUMERIC)
    categories = [list(map(str, c)) for c in cat.named_steps["onehot"].categories_]
    export = {
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "num_medians": num.named_steps["impute"].statistics_.tolist(),
        "num_means": num.named_steps["scale"].mean_.tolist(),
        "num_scales": num.named_steps["scale"].scale_.tolist(),
        "cat_fill": [str(v) for v in cat.named_steps["impute"].statistics_],
        "categories": categories,
        "coef_numeric": coef[:n_num],
        "coef_categorical": [],
        "intercept": float(model.intercept_[0]),
        "test": {
            "accuracy": round(float(accuracy_score(y_test, (proba >= 0.5).astype(int))), 3),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
            "passengers": int(len(y_test)),
        },
    }
    i = n_num
    for cats in categories:
        export["coef_categorical"].append(coef[i:i + len(cats)])
        i += len(cats)

    out = ROOT / "web"
    out.mkdir(exist_ok=True)
    (out / "model.json").write_text(json.dumps(export, indent=1))

    sample = X_test.head(25).copy()
    probs = pipe.predict_proba(sample)[:, 1]
    cases = json.loads(sample.replace({np.nan: None}).to_json(orient="records"))
    for c, p in zip(cases, probs):
        c["expected"] = round(float(p), 6)
    (out / "parity_cases.json").write_text(json.dumps(cases, indent=1))

    # Per-passenger predictions for the explorer table.
    all_proba = pipe.predict_proba(X)[:, 1]
    feats = add_features(df)
    passengers = [
        {"id": int(r.PassengerId), "name": r.Name, "sex": r.Sex, "age": None if pd.isna(r.Age) else float(r.Age),
         "pclass": int(r.Pclass), "fare": round(float(r.Fare), 2), "family": int(r.SibSp + r.Parch),
         "sibsp": int(r.SibSp), "parch": int(r.Parch), "cabin": r.Cabin if isinstance(r.Cabin, str) else None,
         "embarked": r.Embarked if isinstance(r.Embarked, str) else None, "title": t,
         "survived": int(r.Survived), "p": round(float(pr), 3)}
        for r, t, pr in zip(df.itertuples(), feats["Title"], all_proba)
    ]
    (out / "passengers.json").write_text(json.dumps(passengers))
    print("exported", export["test"])


if __name__ == "__main__":
    main()
