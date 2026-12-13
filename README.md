# Titanic Survival — Explainable ML App, Analysis & Prediction

**Live app:** https://shyamgunturi.github.io/Exploratory-Data-Analysis-EDA-on-Titanic-Dataset/

![Would you have survived? app](docs/app-screenshot.png)


## Titanic 2090: a night in four dimensions (preview)

**Live:** https://shyamgunturi.github.io/Exploratory-Data-Analysis-EDA-on-Titanic-Dataset/2090/

A short film of the night of 14–15 April 1912 that you can watch, take the camera of, or step into with a VR headset. RMS Titanic is built entirely in code from her published dimensions (269 m long, 28 m beam, 10.5 m draught): black hull with red antifouling and hundreds of lit portholes, white superstructure, four raked buff funnels, masts and the wireless aerial, 16 lifeboats on davits, and small figures on deck and in the boats (no one is shown in the water). She sits on a flat-calm, moonless sea that reflects the stars and her lights.

The fourth dimension is time, following the sequence accepted from the 1912 inquiries: the iceberg passing to starboard at 11:40 pm, steam venting from the funnels, distress rockets from 12:45 am, lifeboats lowered until 2:05, the bow settling, the forward funnel falling at about 2:15, the lights failing at 2:17, the hull breaking between the third and fourth funnels, the stern rising and sinking at 2:20, and the Carpathia's lights at dawn. Sound is synthesised in the browser. On a VR headset, Enter VR places you in lifeboat No. 7.

Alongside it, the **Manifest** view shows all 891 passengers as lights grouped by class, sex, age or family, and the **Data** panels run the same tested browser model (`web/model.js`), explaining each factor and listing the most similar real passengers. The dataset doesn't record who left in which boat or when, so that order is illustrative and the page says so; totals are real. `tests/test_manifest.mjs` checks the groupings, the timeline and the ship's sinking sequence.

## The app

- **"Would you have survived?"**: build a passenger (class, sex, title, age, fare, family, cabin deck, port) and get a live survival probability
- **Explainable:** every prediction is broken down into how much each factor (sex and title, class, age, family, port) raised or lowered the odds compared with the average passenger. The factors add up exactly to the difference in log-odds, which a test checks
- **Meet real passengers:** load the real profiles of Margaret "Molly" Brown, Benjamin Guggenheim, Thomas Andrews and baby Bertram Dean, and compare the model with history
- **Interactive insights:** survival by sex and class, by age group and by family size, computed live from the data
- **Passenger explorer:** search, filter and sort all 891 passengers, with the model's estimate next to the real outcome and its mistakes highlighted
- **Runs fully in the browser:** the trained logistic regression is exported to JSON (`src/export_web_model.py`) and re-implemented in JavaScript (`web/model.js`). A parity test checks it against scikit-learn to 6 decimal places.


A complete data science workflow on the Titanic passenger dataset (891 passengers): data quality checks, exploratory analysis with clear findings, feature engineering, and a comparison of classification models evaluated on a held-out test set. Everything is reproducible from two scripts, covered by tests, and checked by GitHub Actions on every push.

> **Version 2 (December 2026).** The first version (2024) was a short script that printed basic charts. I rebuilt it into a full analysis and modelling project.

## Key findings

| Group | Survival rate | Passengers |
|---|---|---|
| **All passengers** | **38.4%** | 891 |
| Women | 74.2% | 314 |
| Men | 18.9% | 577 |
| 1st class | 63.0% | 216 |
| 3rd class | 24.2% | 491 |
| Children (0–12) | 58.0% | 69 |
| Travelling alone | 30.4% | 537 |
| Family of 4 | 72.4% | 29 |

1. **"Women and children first" shows clearly in the data.** Women survived at almost 4× the rate of men, and children under 13 at 58%.
2. **Class amplified everything.** 97% of 1st-class women survived, but only 50% of 3rd-class women, and just 13.5% of 3rd-class men.
3. **Title beats age as a signal.** The honorific in each name (Mr, Mrs, Miss, Master) combines sex, age and marital status. "Master" (boys) survived at 57.5%, against 15.7% for "Mr".
4. **Small families did best.** Passengers alone (30%) or in large families of 5+ (≤20%) did worse than families of 2–4 (55–72%).

![Survival by group](reports/figures/survival_by_group.png)

<p float="left">
  <img src="reports/figures/sex_class_heatmap.png" width="48%" />
  <img src="reports/figures/family_size.png" width="48%" />
</p>

**Data quality:** `Cabin` is 77% missing, so I kept only the deck letter plus an "unknown" category. `Age` is 20% missing: I filled it with the median and added an `AgeMissing` flag, so the model can learn whether missing age itself carries information. `Embarked` has 2 missing values, filled with the most common port.

## Modelling

Engineered features: **Title**, **FamilySize**, **IsAlone**, **Deck**, **AgeMissing**. Every preprocessing step lives in one scikit-learn `Pipeline`, so nothing from the test set leaks into training.

5-fold stratified cross-validation on the training set (80%):

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Majority-class baseline | 0.617 | 0.000 | 0.500 |
| Logistic regression | 0.824 | 0.768 | 0.871 |
| Random forest | 0.824 | 0.754 | 0.875 |
| **Gradient boosting** (selected) | 0.823 | 0.756 | **0.891** |

**Held-out test set (179 passengers):** accuracy **82.1%** (vs 61.5% for always predicting "died"), precision 0.81, recall 0.70, F1 0.75, ROC-AUC 0.85.

<p float="left">
  <img src="reports/figures/confusion_matrix.png" width="45%" />
  <img src="reports/figures/roc_curve.png" width="50%" />
</p>

**Honest notes:** the three models perform within about 1% of each other on accuracy, so the gain comes from feature engineering more than the choice of algorithm. Test ROC-AUC (0.85) is a little below the CV estimate (0.89), which is expected with only 179 test passengers. Recall of 0.70 means the model misses about 3 in 10 survivors, mostly men who survived against the odds.

## Run it

```bash
pip install -r requirements.txt
python src/eda.py      # findings -> reports/eda_summary.json, charts -> reports/figures/
python src/train.py    # model comparison -> reports/metrics.json, models/model.joblib
python src/export_web_model.py   # web/model.json + passenger data for the app
python -m pytest -q    # 10 Python tests
node --test tests/*.mjs  # 5 JavaScript tests, including scikit-learn parity
python -m http.server  # then open http://localhost:8000
```

## Project structure

```
data/train.csv            Titanic passenger data (Kaggle "Titanic" competition)
src/features.py           cleaning + feature engineering pipeline
src/eda.py                exploratory analysis and charts
src/train.py              model comparison, evaluation, plots
tests/test_titanic.py     feature, pipeline and model behaviour tests
.github/workflows/ci.yml  runs everything on every push
```

## Tech

Python · pandas · scikit-learn · Matplotlib · seaborn · pytest · GitHub Actions
