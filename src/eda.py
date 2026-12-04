"""Exploratory data analysis: data quality summary, survival rates by group, figures.

Usage:  python src/eda.py
Outputs: reports/eda_summary.json, reports/figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import add_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
BLUE, RED = "#2E5C8A", "#C0392B"


def rate(df, col):
    g = df.groupby(col, observed=True)["Survived"].agg(["mean", "size"])
    return {str(k): {"survival_rate": round(float(v["mean"]), 3), "passengers": int(v["size"])} for k, v in g.iterrows()}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "data" / "train.csv")
    df = add_features(raw)
    df["AgeBand"] = pd.cut(df["Age"], [0, 12, 18, 35, 60, 80], labels=["0-12", "13-18", "19-35", "36-60", "61-80"])

    summary = {
        "passengers": len(df),
        "overall_survival_rate": round(float(df["Survived"].mean()), 3),
        "missing_values_pct": {c: round(float(raw[c].isna().mean() * 100), 1) for c in raw.columns if raw[c].isna().any()},
        "by_sex": rate(df, "Sex"),
        "by_class": rate(df, "Pclass"),
        "by_sex_and_class": {f"{s} / class {p}": v for (s, p), v in
                             df.groupby(["Sex", "Pclass"])["Survived"].mean().round(3).items()},
        "by_title": rate(df, "Title"),
        "by_age_band": rate(df, "AgeBand"),
        "by_family_size": rate(df, "FamilySize"),
        "by_embarked": rate(df, "Embarked"),
    }
    (ROOT / "reports" / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, title in zip(axes, ["Sex", "Pclass", "Title"], ["Sex", "Passenger class", "Title"]):
        order = df.groupby(col)["Survived"].mean().sort_values(ascending=False).index
        sns.barplot(data=df, x=col, y="Survived", order=order, color=BLUE, ax=ax, errorbar=("ci", 95))
        ax.set(title=f"Survival rate by {title.lower()}", xlabel=title, ylabel="Survival rate", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(FIG / "survival_by_group.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    pivot = df.pivot_table(index="Sex", columns="Pclass", values="Survived")
    sns.heatmap(pivot, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False)
    ax.set(title="Survival rate by sex and class", xlabel="Passenger class", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG / "sex_class_heatmap.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="Age", hue="Survived", bins=30, palette={0: RED, 1: BLUE}, alpha=0.6, ax=ax)
    ax.set(title="Age distribution by outcome", xlabel="Age (years)")
    ax.legend(title="", labels=["Survived", "Did not survive"])
    fig.tight_layout()
    fig.savefig(FIG / "age_distribution.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    fam = df.groupby("FamilySize")["Survived"].agg(["mean", "size"]).reset_index()
    ax.bar(fam["FamilySize"], fam["mean"], color=BLUE)
    for _, r in fam.iterrows():
        ax.text(r["FamilySize"], r["mean"] + 0.02, f"n={int(r['size'])}", ha="center", fontsize=8)
    ax.set(title="Survival rate by family size", xlabel="Family size (incl. passenger)", ylabel="Survival rate", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(FIG / "family_size.png", dpi=120)

    print(json.dumps({k: summary[k] for k in ["overall_survival_rate", "by_sex", "by_class"]}, indent=2))


if __name__ == "__main__":
    main()
