// Titanic 2090: groupings must account for every passenger, and survival counts must match the data.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { displayName, groupBy, layout, LENSES, similar } from "../2090/manifest-logic.js";

const people = JSON.parse(readFileSync(new URL("../web/passengers.json", import.meta.url)));

test("every lens places each of the 891 passengers exactly once", () => {
  for (const lens of Object.keys(LENSES)) {
    const groups = groupBy(people, lens);
    assert.equal(groups.reduce((s, g) => s + g.total, 0), 891, lens);
    assert.equal(groups.reduce((s, g) => s + g.survived, 0), 342, lens);
    assert.equal(layout(people, lens).pos.size, 891, lens);
  }
});

test("headline survival rates match the dataset", () => {
  const [first, , third] = groupBy(people, "class");
  assert.deepEqual([first.survived, first.total, third.survived, third.total], [136, 216, 119, 491]);
  const [women, men] = groupBy(people, "sex");
  assert.equal(Math.round(women.rate * 100), 74);
  assert.equal(Math.round(men.rate * 100), 19);
});

test("similar passengers share class and sex when possible", () => {
  const near = similar(people, { Pclass: 3, Sex: "female", Age: 4, SibSp: 1, Parch: 1, Fare: 15 }, 5);
  assert.equal(near.length, 5);
  for (const p of near) { assert.equal(p.pclass, 3); assert.equal(p.sex, "female"); }
});

test("names are shown respectfully, without the title", () => {
  assert.equal(displayName("Braund, Mr. Owen Harris"), "Owen Harris Braund");
  assert.equal(displayName("Cumings, Mrs. John Bradley (Florence Briggs Thayer)"), "Florence Briggs Thayer Cumings");
  assert.equal(displayName('Andrews, Mr. Thomas Jr'), "Thomas Jr Andrews");
});

import { boardingTimes, clock, eventAt, stateAt, FIRST_BOAT, LAST_BOAT, SINKS } from "../2090/manifest-logic.js";

test("the night timeline: clock, events and who is where", () => {
  assert.equal(clock(0), "11:40 pm"); assert.equal(clock(160), "2:20 am"); assert.equal(clock(270), "4:10 am");
  assert.equal(eventAt(150).text, "Last lifeboat lowered");
  const b = boardingTimes(people);
  assert.equal(b.size, 342);
  for (const t of b.values()) assert.ok(t >= FIRST_BOAT && t <= LAST_BOAT);
  const lost = people.find((p) => !p.survived), saved = people.find((p) => p.survived);
  assert.deepEqual(stateAt(lost, SINKS - 1, b), { lifted: 0, lost: 0 });
  assert.equal(stateAt(lost, SINKS + 20, b).lost, 1);
  assert.equal(stateAt(saved, LAST_BOAT + 10, b).lifted, 1);
  assert.equal(stateAt(saved, 0, b).lifted, 0);
});
