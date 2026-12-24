/* Interface copy lives here and in index.html. See docs/EDITING.md. */
"use strict";

const $ = (id) => document.getElementById(id);
const pct = (value, digits = 1) =>
  value == null ? "No commands" : `${(100 * value).toFixed(digits)}%`;
const escapeHTML = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        ch
      ],
  );
const state = {
  overview: null,
  report: null,
  trials: [],
  prediction: null,
  cursor: 50,
  request: 0,
  replay: 0,
  playing: false,
};
const svgText = (x, y, value, anchor = "start", extra = "") =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" class="svg-label" ${extra}>${escapeHTML(value)}</text>`;

async function api(path, options = {}, onTiming = null) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 25000);
  try {
    const started = performance.now();
    const response = await fetch(path, {
      ...options,
      signal: controller.signal,
    });
    if (!response.ok)
      throw new Error(
        `Server error ${response.status}`,
      );
    const result = await response.json();
    if (onTiming) onTiming(performance.now() - started);
    return result;
  } catch (error) {
    if (error.name === "AbortError")
      throw new Error("The server took too long to respond");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

function showError(message) {
  const banner = $("error-banner");
  banner.textContent = message;
  banner.hidden = false;
}

function stopReplay() {
  if (state.playing) {
    state.request += 1;
    $("decode-button").disabled = false;
    $("decode-button").textContent = "Run decoder";
  }
  state.replay += 1;
  state.playing = false;
  $("replay-button").textContent = "Replay 6 trials";
}

function selectedTrial() {
  return state.trials.find((trial) => trial.id === $("trial-select").value);
}

function fillTrials() {
  const subject = Number($("subject-select").value);
  const trials = state.trials.filter((trial) => trial.subject === subject);
  $("trial-select").replaceChildren(
    ...trials.map(
      (trial, i) =>
        new Option(
          `Trial ${i + 1} · ${trial.cue_seconds.toFixed(1)} s`,
          trial.id,
        ),
    ),
  );
}

function renderTrialMeta() {
  const trial = selectedTrial();
  $("cue-label").textContent =
    `Cue: ${trial.label === 0 ? "left" : "right"} fist`;
  $("recording-id").textContent = trial.id;
  $("trial-badge").textContent =
    `S${String(trial.subject).padStart(3, "0")} · Unseen participant`;
  $("csv-link").href = `/api/trials/${encodeURIComponent(trial.id)}/csv`;
  $("csv-link").removeAttribute("aria-disabled");
}

async function decode(moveCursor = false) {
  const sequence = ++state.request;
  const trial = selectedTrial();
  if (!trial) return false;
  renderTrialMeta();
  $("decode-button").disabled = true;
  $("decode-button").textContent = "Decoding";
  $("error-banner").hidden = true;
  $("latency").textContent = "Server processing pending";
  $("request-latency").textContent = "Browser round trip pending";
  try {
    let roundTripMs;
    const prediction = await api(
      "/api/predict",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          trial_id: trial.id,
          model: $("model-select").value,
          threshold: Number($("threshold").value) / 100,
          noise: Number($("noise-select").value),
          drop_channel: $("drop-select").value || null,
        }),
      },
      (elapsed) => {
        roundTripMs = elapsed;
      },
    );
    if (sequence !== state.request) return false;
    state.prediction = prediction;
    renderPrediction(prediction, moveCursor, roundTripMs);
    return true;
  } catch (error) {
    if (sequence === state.request) {
      showError(`Unable to decode the recording (${error.message})`);
      state.prediction = null;
      drawPair(null);
      drawWaveform();
      $("left-prob").textContent = "N/A";
      $("right-prob").textContent = "N/A";
      $("occlusion-bars").replaceChildren();
      $("scalp").replaceChildren();
      $("spectrum").replaceChildren();
      $("decision-title").textContent = "Prediction unavailable";
      $("command-state").textContent = "Unavailable";
      delete $("command-state").dataset.outcome;
      $("decision-explanation").textContent =
        "You can retry this recording with Run decoder";
      stopReplay();
    }
    return false;
  } finally {
    if (sequence === state.request) {
      $("decode-button").disabled = false;
      $("decode-button").textContent = "Run decoder";
    }
  }
}

function renderPrediction(prediction, moveCursor, roundTripMs) {
  // On S010’s sixth trial the CNN gives 74.94%, which rounded to 75%
  // and made the correctly withheld command look like a bug.
  const threshold = pct(prediction.threshold, 0);
  let digits = 1;
  while (!prediction.accepted && digits < 3 &&
    parseFloat(pct(prediction.confidence, digits)) >= parseFloat(threshold)) digits++;
  const score = pct(prediction.confidence, digits);
  const roundedUp = !prediction.accepted && parseFloat(score) >= parseFloat(threshold);
  for (const hand of ["left", "right"]) {
    const probability = prediction[hand + "_probability"];
    const limit = roundedUp && probability === prediction.confidence;
    $(hand + "-prob").textContent = limit ? "<" + threshold : pct(probability, digits);
  }
  $("left-fill").style.width = pct(prediction.left_probability, 3);
  $("latency").textContent = `Server processing ${prediction.latency_ms.toFixed(1)} ms`;
  $("request-latency").textContent = `Browser round trip ${roundTripMs.toFixed(1)} ms`;
  const label = prediction.predicted_label === 0 ? "left" : "right";
  const agrees = prediction.predicted_label === prediction.recorded_label;
  $("decision-title").textContent = prediction.accepted
    ? `${label === "left" ? "Left" : "Right"} command`
    : "No command";
  const cue = prediction.recorded_label === 0 ? "left" : "right";
  const choice = agrees ? `The ${label} prediction matches the cue` : `The model picked ${label} for a ${cue} cue`;
  const reason = roundedUp ? "confidence falls just short of" : `${score} confidence falls short of`;
  $("decision-explanation").textContent = prediction.accepted
    ? `${choice} and its confidence of ${score} meets the ${threshold} threshold.`
    : `${choice}, but ${reason} the ${threshold} threshold.`;
  $("command-state").dataset.outcome = prediction.accepted
    ? (agrees ? "correct" : "incorrect")
    : "abstained";
  $("command-state").textContent = prediction.accepted
    ? `${label} ${label === "left" ? "←" : "→"}`
    : "Abstained";
  $("cursor").classList.toggle("waiting", !prediction.accepted);
  if (moveCursor && prediction.accepted) {
    state.cursor = Math.max(
      15,
      Math.min(85, state.cursor + (label === "right" ? 10 : -10)),
    );
    $("cursor").style.left = `${state.cursor}%`;
  }
  drawPair(prediction);
  drawWaveform();
  drawOcclusion(prediction.occlusion);
  drawSpectrum(prediction.spectrum);
}

// The overview uses the same trial and applied disturbances as the decoder.
function drawPair(prediction) {
  const channels = ["C3", "C4"];
  const traces = channels.map(name =>
    prediction?.signal[state.overview.channels.indexOf(name)] ?? []);
  const peak = Math.max(0.001, ...traces.flat().map(Math.abs));
  traces.forEach((values, row) => {
    const path = values.map((v, i) =>
      `${i ? "L" : "M"}${(220 * i / values.length).toFixed(2)} ${(44 + 76 * row - v * 25 / peak).toFixed(2)}`);
    $("trace-" + channels[row].toLowerCase()).setAttribute("d", path.join(" "));
  });
  $("trace-id").textContent = prediction
    ? selectedTrial().id + " · 3 s" + (prediction.drop_channel || Number($("noise-select").value) ? " · modified" : "")
    : "Signal unavailable";
}

function drawWaveform() {
  const canvas = $("waveform");
  const bounds = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * ratio);
  canvas.height = Math.round(bounds.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const w = bounds.width,
    h = bounds.height,
    left = 36,
    right = w - 14,
    top = 7,
    bottom = h - 25;
  const colours = getComputedStyle(canvas);
  const green = colours.getPropertyValue("--green");
  const orange = colours.getPropertyValue("--orange");
  const muted = colours.getPropertyValue("--muted");
  ctx.fillStyle = colours.getPropertyValue("--paper");
  ctx.fillRect(0, 0, w, h);
  ctx.font = `13px ${colours.fontFamily}`;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 6; i++) {
    const x = left + ((right - left) * i) / 6;
    ctx.strokeStyle = colours.getPropertyValue("--line");
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom + 4);
    ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText((1 + i / 2).toFixed(1), x, h - 9);
  }
  if (!state.prediction || !state.overview) {
    ctx.fillStyle = muted;
    ctx.fillText("No signal to display yet", w / 2, h / 2);
    return;
  }
  const signal = state.prediction.signal;
  const spacing = (bottom - top) / 9;
  signal.forEach((values, index) => {
    const y = top + spacing * (index + 0.5);
    const name = state.overview.channels[index];
    const dropped = state.prediction.drop_channel === name;
    const highlighted = name === "C3" || name === "C4";
    ctx.fillStyle = dropped ? muted : highlighted ? orange : green;
    ctx.font = `${highlighted ? 'bold ' : ''}13px ${colours.fontFamily}`;
    ctx.textAlign = "left";
    ctx.fillText(name, 2, y + 3);
    ctx.strokeStyle = colours.getPropertyValue("--wash");
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    ctx.strokeStyle = dropped ? muted : highlighted ? orange : green;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    values.forEach((value, i) => {
      const px = left + ((right - left) * i) / values.length;
      const py = y - value * spacing * 0.26;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  });
}

function drawOcclusion(rows) {
  const maximum = Math.max(
    ...rows.map((row) => Math.abs(row.right_probability_change)),
    0.01,
  );
  $("occlusion-bars").innerHTML = rows
    .map((row) => {
      const delta = row.right_probability_change;
      const width = (Math.abs(delta) / maximum) * 48;
      return `<div class="occlusion-row"><span>${escapeHTML(row.channel)}</span><div class="occlusion-track"><div class="occlusion-fill${delta < 0 ? " negative" : ""}" data-width="${width}" data-left="${delta < 0 ? 50 - width : 50}"></div></div><span>${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)} pp</span></div>`;
    })
    .join("");
  document.querySelectorAll(".occlusion-fill").forEach((bar) => {
    bar.style.width = `${bar.dataset.width}%`;
    bar.style.left = `${bar.dataset.left}%`;
  });
  let svg =
    '<path d="M111 31l14-17 14 17" fill="none" stroke="var(--rule)"/><ellipse cx="125" cy="125" rx="85" ry="94" fill="var(--paper)" stroke="var(--rule)"/><path d="M39 102q-20 23 0 43M211 102q20 23 0 43" fill="none" stroke="var(--rule)"/>';
  const positions = [
    [77, 72],
    [125, 66],
    [173, 72],
    [65, 124],
    [125, 124],
    [185, 124],
    [77, 176],
    [125, 185],
    [173, 176],
  ];
  rows.forEach((row, i) => {
    const [x, y] = positions[i];
    const strength = Math.abs(row.right_probability_change) / maximum;
    const radius = 8 + strength * 6;
    svg += `<circle cx="${x}" cy="${y}" r="${radius}" fill="${row.right_probability_change >= 0 ? "var(--green)" : "var(--orange)"}" fill-opacity="${0.3 + strength * 0.6}"/><circle cx="${x}" cy="${y}" r="3" fill="var(--paper)"/>${svgText(x, y + 25, row.channel, "middle")}`;
  });
  $("scalp").innerHTML = svg;
}

function drawSpectrum(data) {
  const x = (hz) => 38 + ((hz - 4) / 36) * 380;
  const max = Math.max(...data.power, 1e-8);
  const y = (power) => 166 - (power / max) * 130;
  let svg = `<rect x="${x(8)}" y="23" width="${x(13) - x(8)}" height="143" fill="var(--green)" fill-opacity=".08"/><rect x="${x(13)}" y="23" width="${x(30) - x(13)}" height="143" fill="var(--orange)" fill-opacity=".08"/>`;
  [0, 0.5, 1].forEach((value) => {
    svg += `<path d="M38 ${y(value * max)}H418" class="svg-grid"/>${svgText(30, y(value * max) + 3, value === 1 ? "peak" : value, "end")}`;
  });
  [4, 8, 13, 20, 30, 40].forEach((hz) => {
    svg += svgText(x(hz), 186, hz, "middle");
  });
  svg += svgText(418, 203, "Hz · power scaled to this trial’s peak", "end");
  const points = data.hz
    .map((hz, i) => `${x(hz)},${y(data.power[i])}`)
    .join(" ");
  svg += `<polyline points="${points}" class="svg-line"/>`;
  $("spectrum").innerHTML = svg;
}

function lineChart(element, points, mode) {
  const calibration = mode === "calibration";
  const width = calibration ? 380 : 470,
    height = calibration ? 230 : 245;
  const left = 45,
    top = 16,
    right = width - 20,
    bottom = height - 43;
  const x = (value) => left + value * (right - left);
  const y = (value) => bottom - value * (bottom - top);
  let svg = "";
  [0, 0.25, 0.5, 0.75, 1].forEach((value) => {
    svg += `<path d="M${left} ${y(value)}H${right}" class="svg-grid"/>${svgText(left - 9, y(value) + 3, pct(value, 0), "end")}${svgText(x(value), bottom + 19, pct(value, 0), "middle")}`;
  });
  svg += `<path d="M${left} ${y(calibration ? 0 : 0.5)}L${right} ${y(calibration ? 1 : 0.5)}" class="svg-chance"/>`;
  const sorted = [...points].sort((a, b) => a.x - b.x);
  svg += `<polyline points="${sorted.map((p) => `${x(p.x)},${y(p.y)}`).join(" ")}" class="svg-line"/>`;
  sorted.forEach((point) => {
    svg += `<circle cx="${x(point.x)}" cy="${y(point.y)}" r="3" class="svg-point"><title>${escapeHTML(point.label)}</title></circle>`;
  });
  svg += svgText(
    (left + right) / 2,
    height - 5,
    calibration ? "Model confidence" : "Trials retained as commands",
    "middle",
  );
  svg += svgText(
    left,
    10,
    calibration ? "Observed accuracy" : "Accuracy on retained trials",
  );
  $(element).innerHTML = svg;
}

function renderEvidence() {
  const overview = state.overview,
    report = state.report,
    result = overview.headline;
  const counts = Object.values(overview.counts);
  $("people-count").textContent = counts.reduce(
    (sum, count) => sum + count.subjects,
    0,
  );
  $("trial-count").textContent = counts
    .reduce((sum, count) => sum + count.trials, 0)
    .toLocaleString("en-GB");
  $("test-count").textContent = overview.counts.test.subjects;
  $("metric-score").innerHTML =
    `${(result.participant_balanced_accuracy * 100).toFixed(1)}<span>%</span>`;
  $("metric-ci").textContent =
    `50% by chance · 95% bootstrap interval across participants ${pct(result.bootstrap_95_ci[0])} to ${pct(result.bootstrap_95_ci[1])}`;
  $("metric-accuracy").innerHTML =
    overview.operating_point.accuracy == null
      ? "N/A"
      : `${(overview.operating_point.accuracy * 100).toFixed(1)}<span>%</span>`;
  const { retained, accuracy, coverage } = overview.operating_point;
  $("metric-coverage").textContent = retained
    ? `${Math.round(retained * accuracy)} correct out of ${retained} commands at ${pct(overview.threshold, 0)} confidence or higher`
    : "No commands to score";
  $("metric-retained").textContent = pct(coverage);
  $("metric-count").textContent = `${retained} of ${result.n} trials reached the threshold, leaving the cursor still on the other ${result.n - retained}`;
  $("operating-caveat").textContent = overview.threshold_target_met
    ? "I fixed the threshold on the validation group before scoring these recordings, so the figures describe how the model did in replay."
    : "I wanted the model to get at least 75% of commands right while answering 20% or more of the validation trials, with a minimum of 100 commands. No threshold managed all three, so I used the fallback I’d picked in advance, 75% confidence.";
  $("models-table").innerHTML = Object.entries(report.models)
    .map(
      ([key, model]) =>
        `<tr><td>${escapeHTML(model.name)}${key === report.selected ? '<span class="selected-tag">Selected on validation</span>' : ""}</td><td>${pct(model.validation_participant_balanced_accuracy)}</td><td>${pct(model.test.participant_balanced_accuracy)}</td></tr>`,
    )
    .join("");
  const stages = [
    ["train", "Training", "Where each model learnt to tell left from right"],
    ["validation", "Validation", "Where I chose a model and checked the confidence rule"],
    ["test", "Test", "Where I scored the chosen model on new people"],
  ];
  $("split-strip").innerHTML = stages.map(([key, title, purpose]) => {
    const count = overview.counts[key];
    return `<li><strong>${title}</strong><span>${count.subjects} people · ${count.trials.toLocaleString("en-GB")} trials</span><span class="purpose">${purpose}</span></li>`;
  }).join("");
  lineChart(
    "coverage-chart",
    result.selective_curve
      .filter((point) => point.retained >= 1)
      .map((point) => ({
        x: point.coverage,
        y: point.accuracy,
        label: `Threshold ${pct(point.threshold, 0)}: ${pct(point.accuracy)} accuracy, ${point.retained} trials`,
      })),
    "coverage",
  );
  $("participant-chart").innerHTML = result.participants
    .map(
      (person) =>
        `<div class="person-bar" tabindex="0" data-height="${100 * person.balanced_accuracy}" aria-label="Participant ${person.subject}: ${pct(person.balanced_accuracy)} balanced accuracy" title="S${person.subject}: ${pct(person.balanced_accuracy)}, ${person.trials} trials"><span>${person.subject}</span></div>`,
    )
    .join("");
  document.querySelectorAll(".person-bar").forEach((bar) => {
    bar.style.height = `${bar.dataset.height}%`;
  });
  $("robustness-chart").innerHTML = report.robustness
    .map(
      (row) =>
        `<div class="robustness-row"><span>${escapeHTML(row.condition)}</span><div class="robustness-track"><div data-width="${row.participant_balanced_accuracy * 100}"></div></div><strong>${pct(row.participant_balanced_accuracy)}</strong></div>`,
    )
    .join("");
  document.querySelectorAll(".robustness-track>div").forEach((bar) => {
    bar.style.width = `${bar.dataset.width}%`;
  });
  $("calibration-summary").textContent =
    `For a point to sit on the diagonal, predictions at 70% confidence would need to be right about seven times in ten. After I adjusted confidence on the validation group using temperature scaling, the test Brier score was ${result.brier.toFixed(3)} (lower is better) and the expected calibration error was ${pct(result.ece)}.`;
  lineChart(
    "calibration-chart",
    result.reliability.map((bin) => ({
      x: bin.confidence,
      y: bin.accuracy,
      label: `${bin.count} trials: ${pct(bin.confidence)} confidence, ${pct(bin.accuracy)} accuracy`,
    })),
    "calibration",
  );
  const matrix = result.confusion_matrix;
  $("confusion-matrix").innerHTML =
    `<div class="matrix"><div></div><div>Left</div><div>Right</div><div>Left</div><div class="cell correct">${matrix[0][0]}</div><div class="cell">${matrix[0][1]}</div><div>Right</div><div class="cell">${matrix[1][0]}</div><div class="cell correct">${matrix[1][1]}</div></div>`;
  const recordingExclusions = overview.quality_exclusions.filter(
    (row) => !row.trial,
  ).length;
  $("quality-summary").textContent =
    `I checked the 327 files against PhysioNet’s published checksums, then excluded ${recordingExclusions} recordings with a different sampling rate and ${overview.quality_exclusions.length - recordingExclusions} individual trials under the rules in the protocol.`;
}

async function replay() {
  if (state.playing) {
    stopReplay();
    $("replay-status").textContent = "Replay stopped";
    return;
  }
  const token = ++state.replay;
  state.playing = true;
  $("replay-button").textContent = "Stop replay";
  const trials = state.trials.filter(
    (trial) => trial.subject === Number($("subject-select").value),
  );
  for (let i = 0; i < trials.length; i++) {
    if (token !== state.replay) return;
    $("trial-select").value = trials[i].id;
    $("replay-status").textContent =
      `Trial ${i + 1} of ${trials.length} · recorded EEG from participant ${trials[i].subject}`;
    const success = await decode(true);
    if (!success || token !== state.replay) return;
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
  if (token === state.replay) {
    stopReplay();
    $("replay-status").textContent =
      "Replay complete · only predictions that reached the threshold could move the cursor";
  }
}

async function initialise() {
  try {
    const [overview, report, trials] = await Promise.all([
      api("/api/overview"),
      api("/api/evaluation"),
      api("/api/trials"),
    ]);
    state.overview = overview;
    state.report = report;
    state.trials = trials.trials;
    $("subject-select").replaceChildren(
      ...[...new Set(state.trials.map((trial) => trial.subject))].map(
        (subject) =>
          new Option(
            `Participant ${String(subject).padStart(3, "0")}`,
            subject,
          ),
      ),
    );
    $("model-select").replaceChildren(
      ...overview.models.map(
        (model) =>
          new Option(
            `${model.name}${model.id === overview.selected ? " · selected" : ""}`,
            model.id,
          ),
      ),
    );
    $("model-select").value = overview.selected;
    overview.channels.forEach((channel) =>
      $("drop-select").add(new Option(channel, channel)),
    );
    $("threshold").value = Math.round(overview.threshold * 100);
    $("threshold-value").textContent = pct(overview.threshold, 0);
    [
      "subject-select",
      "trial-select",
      "model-select",
      "noise-select",
      "drop-select",
      "threshold",
      "replay-button",
      "decode-button",
    ].forEach((id) => {
      $(id).disabled = false;
    });
    fillTrials();
    renderEvidence();
    await decode(false);
  } catch (error) {
    showError(
      `Unable to load the experiment (${error.message})`,
    );
  }
}

$("subject-select").addEventListener("change", () => {
  stopReplay();
  fillTrials();
  decode(false);
});
["trial-select", "model-select", "noise-select", "drop-select"].forEach((id) =>
  $(id).addEventListener("change", () => {
    stopReplay();
    decode(false);
  }),
);
$("threshold").addEventListener("input", () => {
  $("threshold-value").textContent = `${$("threshold").value}%`;
});
$("threshold").addEventListener("change", () => {
  stopReplay();
  decode(false);
});
$("decode-button").addEventListener("click", () => {
  stopReplay();
  decode(true);
});
$("replay-button").addEventListener("click", replay);
$("reset-button").addEventListener("click", () => {
  stopReplay();
  state.request++;
  state.cursor = 50;
  $("cursor").style.left = "50%";
  $("replay-status").textContent =
    "Simulated cursor reset to its starting position";
  $("decode-button").disabled = false;
  $("decode-button").textContent = "Run decoder";
});
new ResizeObserver(drawWaveform).observe($("waveform"));
document.fonts.ready.then(drawWaveform);
// The waveform and trial map can change the page height after a direct link
// has landed. Keep its heading in view unless the reader has already moved on.
const initialSection = $(location.hash.slice(1));
const pageReady = initialise();
if (initialSection && performance.getEntriesByType("navigation")[0]?.type === "navigate") {
  const listeners = new AbortController();
  const cancel = () => listeners.abort();
  for (const type of ["wheel", "touchstart", "keydown", "pointerdown", "hashchange"]) {
    window.addEventListener(type, cancel, { passive: true, signal: listeners.signal });
  }
  Promise.all([pageReady, document.fonts.ready]).then(() => {
    if (listeners.signal.aborted) return;
    cancel();
    initialSection.scrollIntoView({ behavior: "instant" });
  });
}

// Follow the section readers are looking at, including after a deep link.
const sectionLinks = [...document.querySelectorAll('.site-header nav a[href^="#"]')];
function markSection() {
  const current = sectionLinks.filter(link =>
    document.querySelector(link.hash).getBoundingClientRect().top <= innerHeight * 0.32
  ).pop();
  sectionLinks.forEach(link => {
    if (link === current && document.querySelector(link.hash).getBoundingClientRect().bottom > 0) {
      link.setAttribute("aria-current", "location");
    } else {
      link.removeAttribute("aria-current");
    }
  });
}
window.addEventListener("scroll", markSection, { passive: true });
window.addEventListener("resize", markSection);
markSection();
