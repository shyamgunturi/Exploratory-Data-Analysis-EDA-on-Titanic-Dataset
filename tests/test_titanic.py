import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import RAW_COLUMNS, add_features, build_preprocessor, extract_title  # noqa: E402


@pytest.mark.parametrize("name,title", [
    ("Braund, Mr. Owen Harris", "Mr"),
    ("Heikkinen, Miss. Laina", "Miss"),
    ("Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)", "Rare"),
    ("Moubarek, Master. Gerios", "Master"),
    ("Aubart, Mme. Leontine Pauline", "Mrs"),
    ("no comma here", "Rare"),
])
def test_extract_title(name, title):
    assert extract_title(name) == title


def test_engineered_features():
    df = pd.DataFrame([{"Pclass": 3, "Name": "Doe, Mr. John", "Sex": "male", "Age": None,
                        "SibSp": 1, "Parch": 2, "Fare": 7.25, "Cabin": None, "Embarked": "S"}])
    out = add_features(df).iloc[0]
    assert out["FamilySize"] == 4
    assert out["IsAlone"] == "no"
    assert out["Deck"] == "U"
    assert out["AgeMissing"] == "yes"


def test_preprocessor_leaves_no_missing_values():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    out = build_preprocessor().fit_transform(df[RAW_COLUMNS])
    dense = out.toarray() if hasattr(out, "toarray") else out
    assert dense.shape[0] == len(df)
    assert not pd.isna(dense).any()


def test_model_clearly_beats_baseline():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())["test"]
    assert metrics["accuracy"] >= metrics["baseline_accuracy"] + 0.12
    assert metrics["roc_auc"] > 0.80


def test_model_reflects_known_patterns():
    model = joblib.load(ROOT / "models" / "model.joblib")
    base = {"Name": "Doe, Mrs. Jane", "Sex": "female", "Age": 30, "SibSp": 0, "Parch": 0,
            "Fare": 80.0, "Cabin": "C85", "Embarked": "C", "Pclass": 1}
    rich_woman = pd.DataFrame([base])[RAW_COLUMNS]
    poor_man = pd.DataFrame([{**base, "Name": "Doe, Mr. John", "Sex": "male", "Pclass": 3,
                              "Fare": 7.0, "Cabin": None, "Embarked": "S"}])[RAW_COLUMNS]
    assert model.predict_proba(rich_woman)[0, 1] > 0.8
    assert model.predict_proba(poor_man)[0, 1] < 0.25
