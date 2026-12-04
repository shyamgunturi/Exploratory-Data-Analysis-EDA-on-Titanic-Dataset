// Checks that the JavaScript model matches scikit-learn's predictions exactly.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { engineer, explain, extractTitle, predict } from "../web/model.js";

const model = JSON.parse(readFileSync(new URL("../web/model.json", import.meta.url)));
const cases = JSON.parse(readFileSync(new URL("../web/parity_cases.json", import.meta.url)));

test("JS predictions match scikit-learn on 25 held-out passengers", () => {
  for (const c of cases) {
    const { probability } = predict(model, c);
    assert.ok(Math.abs(probability - c.expected) < 1e-6, `${c.Name}: ${probability} vs ${c.expected}`);
  }
});

test("title extraction matches the Python rules", () => {
  assert.equal(extractTitle("Braund, Mr. Owen Harris"), "Mr");
  assert.equal(extractTitle("Aubart, Mme. Leontine Pauline"), "Mrs");
  assert.equal(extractTitle("Rothes, the Countess. of (Lucy)"), "Rare");
  assert.equal(extractTitle("no comma"), "Rare");
});

test("engineered features", () => {
  const f = engineer({ Name: "Doe, Master. Tim", SibSp: 1, Parch: 2, Cabin: "T23", Age: null });
  assert.equal(f.FamilySize, 4);
  assert.equal(f.Deck, "U");
  assert.equal(f.AgeMissing, "yes");
  assert.equal(f.Title, "Master");
});

test("known patterns: first-class woman far likelier to survive than third-class man", () => {
  const woman = predict(model, { Name: "Doe, Mrs. Jane", Sex: "female", Age: 30, SibSp: 1, Parch: 0, Fare: 80, Pclass: 1, Embarked: "C", Cabin: "C85" });
  const man = predict(model, { Name: "Doe, Mr. John", Sex: "male", Age: 30, SibSp: 0, Parch: 0, Fare: 7.25, Pclass: 3, Embarked: "S" });
  assert.ok(woman.probability > 0.85);
  assert.ok(man.probability < 0.15);
  assert.equal(explain(man.parts)[0].label, "Sex & title");
});

test("relative factors add up exactly to the gap from the average passenger", async () => {
  const { baselineContributions } = await import("../web/model.js");
  const people = cases.map((c) => ({ ...c }));
  const base = baselineContributions(model, people);
  const avgLogit = model.intercept + Object.values(base).reduce((a, b) => a + b, 0);
  const me = predict(model, people[0]);
  const total = explain(me.parts, base).reduce((s, f) => s + f.contribution, 0);
  assert.ok(Math.abs(total - (me.logit - avgLogit)) < 1e-9);
});
