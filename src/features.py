"""Cleaning and feature engineering for the Titanic dataset."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Survived"
RAW_COLUMNS = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
NUMERIC = ["Age", "Fare", "FamilySize", "SibSp", "Parch"]
CATEGORICAL = ["Pclass", "Sex", "Embarked", "Title", "Deck", "IsAlone", "AgeMissing"]

# Group rare honorifics so each title has enough passengers to learn from.
TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare", "Capt": "Rare",
    "Countess": "Rare", "Lady": "Rare", "Sir": "Rare", "Don": "Rare", "Dona": "Rare",
    "Jonkheer": "Rare", "the Countess": "Rare",
}


def extract_title(name: str) -> str:
    """'Braund, Mr. Owen Harris' -> 'Mr'"""
    try:
        raw = name.split(",", 1)[1].split(".", 1)[0].strip()
    except (IndexError, AttributeError):
        return "Rare"
    return TITLE_MAP.get(raw, "Rare")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Title"] = out["Name"].map(extract_title)
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).map({True: "yes", False: "no"})
    out["Deck"] = out["Cabin"].fillna("U").astype(str).str[0].replace({"T": "U"})
    out["AgeMissing"] = out["Age"].isna().map({True: "yes", False: "no"})
    out["Pclass"] = out["Pclass"].astype(str)
    return out


class FeatureAdder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_features(X)


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    columns = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("features", FeatureAdder()), ("columns", columns)])
