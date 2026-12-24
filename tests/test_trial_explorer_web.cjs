"use strict";

const assert = require("node:assert/strict");
const {test} = require("node:test");
const {participants, evaluate, initialThreshold} = require("../web/trial-explorer.js");
const report = require("../artifacts/evaluation.json");
const snapshot = require("../web/trial-explorer.json");
const people = participants(snapshot);

test("all archived operating points agree with the interactive map", () => {
  assert.equal(snapshot.model, report.selected);
  const reference = report.models[report.selected].test;
  for (const point of reference.selective_curve) {
    const result = evaluate(people, Math.round(point.threshold * 1000) / 1000);
    assert.equal(result.accepted, point.retained);
    assert.equal(result.coverage, point.coverage);
    assert.equal(result.accuracy, point.accuracy);
    assert.equal(result.correct + result.wrong + result.withheld, reference.n);
  }
});

test("the map preserves each participant and the fallback's concentration of commands", () => {
  const reference = report.models[report.selected].test.participants;
  const result = evaluate(people, report.threshold);
  assert.equal(result.silent, 17);
  assert.deepEqual(result.rows.filter(row => row.sent).map(r => [r.person, r.hits, r.errors]), [
    ["S010", 1, 0], ["S029", 5, 0], ["S042", 17, 3], ["S081", 1, 0],
  ]);
  for (const {subject, trials, balanced_accuracy} of reference) {
    const samples = people.get("S" + String(subject).padStart(3, "0"));
    assert.equal(samples.length, trials);
    const byHand = [0, 1].map(hand => {
      const cues = snapshot.trials.filter(t => Number(t.id.slice(1, 4)) === subject && t.label === hand);
      return cues.filter(t => Number(t.right_probability >= .5) === hand).length / cues.length;
    });
    assert.equal((byHand[0] + byHand[1]) / 2, balanced_accuracy);
  }
});

test("the exact threshold is inclusive, and no commands means no accuracy", () => {
  const fixture = new Map([["S010", [{confidence: .75, correct: false}, {confidence: .74999, correct: true}]]]);
  assert.deepEqual(evaluate(fixture, .75).rows[0].marks, ["miss", "wait"]);
  assert.equal(evaluate(fixture, .75).accuracy, 0);
  assert.equal(evaluate(fixture, .8).accuracy, null);
});

test("duplicate trial IDs and impossible probabilities cannot enter the plot", () => {
  const changed = structuredClone(snapshot);
  changed.trials[0].id = changed.trials[1].id;
  assert.throws(() => participants(changed), /Incomplete/);
  changed.trials[0].right_probability = 1.01;
  assert.throws(() => participants(changed), /Invalid/);
});

test("links from the portfolio can set only valid trial explorer steps", () => {
  for (let value = 50; value <= 95; value += 2.5) {
    assert.equal(initialThreshold("?trialThreshold=" + value), value);
  }
  for (const search of ["", "?trialThreshold=45", "?trialThreshold=96", "?trialThreshold=51",
                        "?trialThreshold=65abc", "?trialThreshold=50&trialThreshold=60", "?threshold=50"]) {
    assert.equal(initialThreshold(search), 75);
  }
});
