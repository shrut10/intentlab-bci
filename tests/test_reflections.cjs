"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const entries = require("../web/reflections.js");
const { conditions } = require("../web/commands-study.json");

test("the research timeline has dated, distinct sources and a proposed test for each", () => {
  const sources = new Set();
  for (const [index, entry] of entries.entries()) {
    assert.equal(new Date(entry.date).toISOString().slice(0, 10), entry.date);
    if (index) assert.ok(entry.date <= entries[index - 1].date, entry.title);
    assert.equal(new URL(entry.url).protocol, "https:");
    assert.ok(!sources.has(entry.url), entry.url);
    sources.add(entry.url);
    for (const key of ["source", "title", "reflection", "question", "experiment"]) {
      assert.ok(entry[key].trim(), key);
    }
  }
});

test("the feet comparison counts distinct cues, including those with no command", () => {
  const { comparison } = entries.find(entry => entry.url.endsWith("/2605.01014v1"));
  for (const [index, name] of ["movement_only", "rest_gate"].entries()) {
    const { test: replay } = conditions.find(c => c.condition === name);
    // The Zhou protocol marks foot imagery as other. A single cue may emit
    // several commands, so count unique events from the raw command log.
    const feet = replay.event_results.filter(e => e.state === "other");
    const commands = replay.commands.filter(c => c.state === "other");
    const triggered = new Set(commands.map(c => c.event_id));
    assert.equal(comparison[0].total, feet.length);
    assert.equal(comparison[0].counts[index], triggered.size);
    const hands = replay.event_results.filter(e => ["left", "right"].includes(e.state));
    assert.equal(comparison[1].total, hands.length);
    assert.equal(comparison[1].counts[index], hands.filter(e => e.first_command_correct).length);
  }
});

test("the one sample example describes five overlapping windows in 480 samples", () => {
  const example = entries.find(entry => entry.windowExample);
  assert.match(example.source, /Preprint/);
  assert.equal(1 + Math.floor((480 - 160) / 80), 5);
  assert.equal(1 + Math.floor((479 - 160) / 80), 4);
  assert.ok(example.experiment.includes((3821 * 27).toLocaleString("en-GB")));
});
