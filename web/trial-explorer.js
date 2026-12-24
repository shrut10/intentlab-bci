"use strict";

(() => {
  const source = "/static/trial-explorer.json";
  const fallback = 75;

  // Each row is the same person's original 45 trials, sorted by run and cue.
  function participants(data) {
    if (data.model !== "compact_eeg" || data.trials?.length !== 945) {
      throw new Error("Unexpected test data");
    }
    const people = new Map();
    for (const {id, label, right_probability: right} of data.trials) {
      if (!/^S\d{3}-R(04|08|12)-E\d{2}$/.test(id) || ![0, 1].includes(label)
          || !Number.isFinite(right) || right < 0 || right > 1) {
        throw new Error("Invalid prediction");
      }
      const person = id.slice(0, 4);
      if (!people.has(person)) people.set(person, []);
      people.get(person).push({id, confidence: Math.max(right, 1 - right), correct: Number(right >= 0.5) === label});
    }
    for (const trials of people.values()) {
      trials.sort((a, b) => a.id.localeCompare(b.id));
      if (trials.length !== 45 || new Set(trials.map(t => t.id)).size !== 45 ||
          trials.some((t, i) => t.id.slice(5, 8) !== ["R04", "R08", "R12"][Math.floor(i / 15)])) {
        throw new Error("Incomplete test participant");
      }
    }
    return people;
  }

  function evaluate(people, threshold) {
    const rows = [];
    let correct = 0, wrong = 0, withheld = 0, silent = 0;
    for (const [person, trials] of people) {
      const marks = trials.map(t => t.confidence < threshold ? "wait" : t.correct ? "hit" : "miss");
      const hits = marks.filter(mark => mark === "hit").length;
      const errors = marks.filter(mark => mark === "miss").length;
      const sent = hits + errors;
      rows.push({person, marks, hits, errors, sent});
      correct += hits;
      wrong += errors;
      withheld += marks.length - sent;
      if (!sent) silent++;
    }
    const accepted = correct + wrong;
    return {rows, correct, wrong, withheld, silent, accepted,
      accuracy: accepted ? correct / accepted : null, coverage: accepted / (accepted + withheld)};
  }

  // A portfolio link may carry the position of this slider only. Nothing
  // from the URL changes the independent single trial demo or model.
  function initialThreshold(search) {
    const values = new URLSearchParams(search).getAll("trialThreshold");
    if (values.length !== 1 || !/^\d{2}(?:\.5)?$/.test(values[0])) return fallback;
    const n = Number(values[0]);
    return n >= 50 && n <= 95 && n % 2.5 === 0 ? n : fallback;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {participants, evaluate, initialThreshold};
    return;
  }
  const root = document.getElementById("trial-explorer");
  if (!root) return;

  const percent = value => (100 * value).toFixed(1) + "%";
  function difference(change, singular, plural) {
    if (change === 0) return "the same number of " + plural;
    const count = Math.abs(change);
    return `${count} ${change > 0 ? "more" : "fewer"} ${count === 1 ? singular : plural}`;
  }

  function render(people) {
    const baseline = evaluate(people, fallback / 100);
    root.innerHTML = `
      <div class="te-intro">
        <h3>Who gets a response?</h3>
        <p>At 75% confidence, most of the commands came from one person. I added this slider so you can see who else gets a response at 60% and how often the cursor goes the wrong way.</p>
        <div class="te-controls">
          <label for="te-threshold">Minimum confidence <output for="te-threshold" id="te-value"></output></label>
          <input id="te-threshold" type="range" min="50" max="95" step="2.5" value="75" />
          <div class="te-presets">
            <button type="button" value="50">50% · All trials</button>
            <button type="button" value="60">60%</button>
            <button type="button" value="75">75% · Fallback</button>
          </div>
        </div>
        <div class="te-results" role="status" aria-atomic="true">
          <div class="te-legend">
            <span><i class="hit"></i>Correct <b id="te-correct"></b></span>
            <span><i class="miss"></i>Wrong <b id="te-wrong"></b></span>
            <span><i class="wait"></i>Withheld <b id="te-withheld"></b></span>
          </div>
          <p id="te-impact"></p>
          <p id="te-note"></p>
        </div>
      </div>
      <div class="te-plot">
        <p>Each row expands to show one person’s results, with all 45 trials in the order they were recorded.</p>
        <div class="te-head" aria-hidden="true">
          <span>ID</span><span>Run 04</span><span>Run 08</span><span>Run 12</span><span>Sent</span>
        </div>
        <div id="te-rows"></div>
      </div>
      <p class="te-source">The slider works on all 945 <a href="${source}" download>saved predictions</a> from the compact CNN, independently of the replay settings above. If I picked a threshold after seeing these results, I’d need a fresh group of people to test it on.</p>`;
    const get = id => root.querySelector("#te-" + id);
    const input = get("threshold");
    input.value = initialThreshold(window.location.search);
    const presets = root.querySelectorAll(".te-presets button");
    const views = Array.from(people, ([person, trials]) => {
      const detail = document.createElement("details");
      detail.innerHTML = `<summary>
        <span>${person}</span>
        <span class="te-run" aria-hidden="true"></span>
        <span class="te-run" aria-hidden="true"></span>
        <span class="te-run" aria-hidden="true"></span>
        <span class="te-sent"></span></summary><p></p>`;
      const runs = detail.querySelectorAll(".te-run");
      const marks = trials.map((trial, i) => {
        const mark = document.createElement("i");
        runs[Math.floor(i / 15)].append(mark);
        return mark;
      });
      get("rows").append(detail);
      return {marks, sent: detail.querySelector(".te-sent"), summary: detail.querySelector("summary"), note: detail.querySelector("p")};
    });

    function update() {
      const value = input.valueAsNumber;
      const result = evaluate(people, value / 100);
      const {correct, wrong, withheld, accepted, silent, accuracy, coverage} = result;
      get("value").textContent = value + "%";
      input.setAttribute("aria-valuetext", value + "% minimum confidence");
      presets.forEach(b => b.setAttribute("aria-pressed", String(Number(b.value) === value)));
      get("correct").textContent = correct;
      get("wrong").textContent = wrong;
      get("withheld").textContent = withheld;
      get("impact").textContent = accepted
        ? `${correct} of ${accepted} ${accepted === 1 ? "command" : "commands"} matched the cue (${percent(accuracy)} accuracy). The cursor responded on ${percent(coverage)} of trials, with at least one command for ${people.size - silent} of ${people.size} people.`
        : "The model withheld every command, so there’s no accepted prediction to score.";
      get("note").textContent = value === fallback
        ? "S042 accounts for 20 of the 27 commands, including all three mistakes, while 17 people got through all 45 trials without a single response."
        : value === 50
          ? "Here I’m counting every trial equally, which is why the percentage differs from the 61.1% above. That score gives both hands equal weight within each person before averaging across people."
          : accepted
            ? `Compared with 75%, that’s ${difference(baseline.silent - silent, "person", "people")} getting a response, ${difference(correct - baseline.correct, "correct command", "correct commands")} and ${difference(wrong - baseline.wrong, "error", "errors")}.`
            : "At this threshold even the most confident prediction in the test set falls short.";
      result.rows.forEach(({person, marks, hits, errors, sent}, i) => {
        const view = views[i];
        marks.forEach((mark, j) => { view.marks[j].className = mark; });
        view.sent.textContent = sent;
        view.summary.setAttribute("aria-label", `${person}, ${sent} commands in ${marks.length} trials`);
        view.note.textContent = `${person} · ${hits} correct, ${errors} wrong and ${marks.length - sent} withheld`;
      });
    }
    input.addEventListener("input", update);
    presets.forEach(b => b.addEventListener("click", () => { input.value = b.value; update(); }));
    update();
  }

  root.setAttribute("role", "region");
  root.setAttribute("aria-label", "Experiment with the confidence threshold on all PhysioNet test trials");
  root.textContent = "Loading the 945 test predictions…";
  fetch(source)
    .then(response => {
      if (!response.ok) throw new Error("Trial data unavailable");
      return response.json();
    })
    .then(participants)
    .then(render)
    .catch(() => {
      root.innerHTML = '<p>The map couldn’t load, but the <a href="/api/evaluation">published evaluation</a> includes the counts for each threshold.</p>';
    });
})();
