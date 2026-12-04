// Browser re-implementation of src/features.py + the exported logistic regression.
// Pure functions only, so tests can run in Node (tests/test_web_model.mjs).

export const TITLE_MAP = {
  Mr: "Mr", Miss: "Miss", Mrs: "Mrs", Master: "Master", Mlle: "Miss", Ms: "Miss", Mme: "Mrs",
  Dr: "Rare", Rev: "Rare", Col: "Rare", Major: "Rare", Capt: "Rare", Countess: "Rare", Lady: "Rare",
  Sir: "Rare", Don: "Rare", Dona: "Rare", Jonkheer: "Rare", "the Countess": "Rare",
};

export function extractTitle(name) {
  if (typeof name !== "string" || !name.includes(",")) return "Rare";
  const afterComma = name.slice(name.indexOf(",") + 1);
  if (!afterComma.includes(".")) return "Rare";
  return TITLE_MAP[afterComma.slice(0, afterComma.indexOf(".")).trim()] ?? "Rare";
}

/** Same engineered features as add_features() in src/features.py. */
export function engineer(p) {
  const familySize = (p.SibSp ?? 0) + (p.Parch ?? 0) + 1;
  let deck = p.Cabin ? String(p.Cabin)[0] : "U";
  if (deck === "T") deck = "U";
  return {
    Age: p.Age ?? null, Fare: p.Fare ?? null, FamilySize: familySize, SibSp: p.SibSp ?? 0, Parch: p.Parch ?? 0,
    Pclass: p.Pclass == null ? null : String(p.Pclass), Sex: p.Sex ?? null, Embarked: p.Embarked ?? null,
    Title: p.Title ?? extractTitle(p.Name), Deck: deck,
    IsAlone: familySize === 1 ? "yes" : "no", AgeMissing: p.Age == null ? "yes" : "no",
  };
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

/** Probability of survival plus each feature's contribution to the log-odds. */
export function predict(model, passenger) {
  const f = engineer(passenger);
  const parts = [];
  let z = model.intercept;
  model.numeric.forEach((name, i) => {
    const raw = f[name] == null || Number.isNaN(f[name]) ? model.num_medians[i] : f[name];
    const scaled = (raw - model.num_means[i]) / model.num_scales[i];
    const c = scaled * model.coef_numeric[i];
    z += c;
    parts.push({ feature: name, value: raw, contribution: c });
  });
  model.categorical.forEach((name, j) => {
    const value = f[name] == null ? model.cat_fill[j] : String(f[name]);
    const k = model.categories[j].indexOf(value);
    const c = k >= 0 ? model.coef_categorical[j][k] : 0;
    z += c;
    parts.push({ feature: name, value, contribution: c });
  });
  return { probability: sigmoid(z), logit: z, parts };
}

/** Average contribution of every feature across a set of passengers (the "average passenger"). */
export function baselineContributions(model, people) {
  const sums = {};
  for (const person of people) {
    for (const p of predict(model, person).parts) sums[p.feature] = (sums[p.feature] ?? 0) + p.contribution;
  }
  return Object.fromEntries(Object.entries(sums).map(([k, v]) => [k, v / people.length]));
}

/**
 * Combine contributions into the human-level factors the UI shows. With a baseline,
 * each factor is measured relative to the average passenger, so the factors add up to
 * (this passenger's log-odds) minus (the average passenger's log-odds).
 */
export function explain(parts, baseline = {}) {
  const groups = {
    "Sex & title": ["Sex", "Title"], "Ticket class": ["Pclass", "Fare", "Deck"], "Age": ["Age", "AgeMissing"],
    "Family on board": ["FamilySize", "SibSp", "Parch", "IsAlone"], "Port of embarkation": ["Embarked"],
  };
  return Object.entries(groups)
    .map(([label, feats]) => ({
      label,
      contribution: parts.filter((p) => feats.includes(p.feature)).reduce((s, p) => s + p.contribution - (baseline[p.feature] ?? 0), 0),
    }))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
}
