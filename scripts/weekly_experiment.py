"""Bounded research checks. Paper text never supplies code, a path, or parameters."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from intentlab.commands import build_command_audit


def window_check():
    """Probe the public feature helper independently of the already strict epoch loader."""
    import numpy as np
    from scipy.signal import welch

    from intentlab.signal import BANDS, CHANNELS, SAMPLES, SFREQ, bandpower, preprocess

    x = np.random.default_rng(20261224).normal(size=(64, len(CHANNELS), SAMPLES + 1))
    valid = x[:, :, :SAMPLES]
    f, p = welch(valid, fs=SFREQ, nperseg=160, axis=-1)
    features = [np.log(np.maximum(p[..., (f >= a) & (f < b)].sum(-1), 1e-10)) for a, b in BANDS]
    same = np.array_equal(bandpower(valid), np.stack(features, axis=-1).reshape(len(valid), -1))
    rejected = {}
    for fn in (preprocess, bandpower):
        rejected[fn.__name__] = []
        for length in (SAMPLES - 1, SAMPLES + 1):
            try:
                fn(x[:, :, :length])
            except ValueError:
                rejected[fn.__name__].append(length)
    fixed = len(rejected["bandpower"]) == 2
    return {
        "check": "One sample either side of a three second window",
        "design": "Synthetic nine channel EEG at 160 Hz. Call the reader and the spectral helper separately. "
        "Require both to reject 479 and 481 samples and keep every valid 480 sample feature identical.",
        "outcome": f"The preprocessing step rejected {len(rejected['preprocess'])} of 2 malformed batches. "
        f"The spectral helper rejected {len(rejected['bandpower'])} of 2 when called directly. "
        f"Exact agreement with the original Welch calculation on 64 valid windows: {same}.",
        "decision": "Both steps guard the input length. No change warranted."
        if fixed and same and len(rejected["preprocess"]) == 2
        else "Investigate the window checks. This is a software check and gives no estimate of EEG accuracy.",
        "rejected_lengths": rejected,
        "features_preserved": same,
        "eligible": False,
    }


def validation_rows(path):
    if "validation" not in path.name or "test" in path.name:
        raise ValueError("Use validation data only")
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def rest_check():
    base = ROOT / "artifacts/command-replay-v1"
    rows = validation_rows(base / "predictions-rest_gate-validation.csv")
    events = validation_rows(base / "events-validation.csv")
    policy = json.loads((ROOT / "experiments/command-replay-v1/protocol.json").read_text())["policy"]
    settings = {k: policy[k] for k in ["max_gap_seconds", "release_threshold", "cooldown_seconds"]}
    settings.update(policy["fallback"])
    before = build_command_audit(rows, events, settings)
    candidate = {**settings, "cooldown_seconds": settings["cooldown_seconds"] + 0.5}
    after = build_command_audit(rows, events, candidate)
    hits, wrong, idle = "cues_first_command_correct", "wrong_hand_commands", "idle_commands"
    pairs = list(zip(before["participants"], after["participants"], strict=True))
    a, b = before["summary"], after["summary"]
    if len(pairs) != 4 or any(x["participant"] != y["participant"] for x, y in pairs):
        raise ValueError("The same four people must appear in both replays")
    passed = (
        a[idle] > 0
        and b[idle] <= 0.9 * a[idle]
        and sum(x[idle] > y[idle] for x, y in pairs) >= 3
        and all(y[hits] >= x[hits] and y[idle] <= x[idle] and y[wrong] <= x[wrong] for x, y in pairs)
    )
    return {
        "check": "Waiting another half second after a command",
        "design": "Zhou validation only. Extend the gated controller cooldown by 0.5 s. Require 10% fewer "
        "rest commands with reductions for at least three people. Nobody may lose a correct first command "
        "or gain a rest or wrong hand command.",
        "outcome": f"Rest commands {a[idle]} to {b[idle]}, correct first responses {a[hits]} to {b[hits]} "
        f"of {a['cues']} cues, wrong hand commands {a[wrong]} to {b[wrong]}.",
        "pairs": [{k: [x[k], y[k]] for k in ("participant", hits, idle, wrong)} for x, y in pairs],
        "policy": candidate,
        "eligible": passed,
    }


def score(pairs):
    accepted = [(prob, y) for prob, y in pairs if max(prob, 1 - prob) >= 0.75]
    correct = sum((prob >= 0.5) == y for prob, y in accepted)
    return {
        "accepted": len(accepted),
        "coverage": len(accepted) / len(pairs),
        "accuracy": correct / len(accepted) if accepted else None,
        "correct": correct,
        "wrong": len(accepted) - correct,
    }


def paired_scores(rows):
    lookup = defaultdict(dict)
    for r in rows:
        key = r["participant"], r["trial_id"]
        prob, label = float(r["right_probability"]), int(r["label"])
        if r["model"] in lookup[key] or not 0 <= prob <= 1 or label not in (0, 1):
            raise ValueError("Duplicate score or invalid trial")
        lookup[key][r["model"]] = prob, label
    people = defaultdict(list)
    for (name, _), models in lookup.items():
        if set(models) != {"bandpower", "covariance_tangent"}:
            raise ValueError("Unpaired trial")
        p, y = models["covariance_tangent"]
        q, label = models["bandpower"]
        if y != label:
            raise ValueError("Cue labels differ")
        people[name].append((p, q, y))
    return {
        name: (score([(p, y) for p, q, y in trials]), score([((p + q) / 2, y) for p, q, y in trials]))
        for name, trials in sorted(people.items())
    }


def coverage_check():
    rows = validation_rows(ROOT / "artifacts/unseen-v1/validation_predictions.csv")
    people = paired_scores(rows)
    if len(people) != 15 or len(rows) != 2400:
        raise ValueError("Expected 15 Dreyer validation participants and paired scores on 1200 trials")
    before, after = zip(*people.values(), strict=True)
    coverage = [mean(x["coverage"] for x in group) for group in (before, after)]
    accuracy = [
        mean(x["accuracy"] for x in group) if all(x["accepted"] for x in group) else None
        for group in (before, after)
    ]
    passed = (
        None not in accuracy
        and accuracy[1] >= max(0.75, accuracy[0])
        and coverage[1] >= coverage[0] + 0.05
        and coverage[1] >= 0.20
        and all(
            y["accepted"] >= 5 and y["wrong"] <= x["wrong"] and y["correct"] >= x["correct"]
            for x, y in people.values()
        )
    )

    def percent(value):
        return f"{value:.2%}" if value is not None and math.isfinite(value) else "undefined"

    return {
        "check": "Averaging two model scores on the same cues",
        "design": "Dreyer validation only. Compare the covariance model with the mean of the covariance and "
        "bandpower scores at 75% confidence. Require five percentage points more participant mean coverage, "
        "at least 20% coverage and five commands per person, mean accuracy of at least 75% with no reduction, "
        "and no participant with more errors or fewer correct commands.",
        "outcome": f"Mean coverage {percent(coverage[0])} to {percent(coverage[1])}. "
        f"Mean accuracy among accepted trials {percent(accuracy[0])} to {percent(accuracy[1])}.",
        "pairs": people,
        "eligible": passed,
    }


def experiment(topic):
    if topic == "robustness":
        return window_check()
    if topic == "rest":
        return rest_check()
    if topic in {"abstention", "transfer"}:
        return coverage_check()
    reason = {
        "feedback": "Replay cannot measure how a person reacts to feedback. New sessions are needed.",
        "adaptation": "A fresh group with early calibration and later labelled sessions is needed.",
        None: "No relevant new source was identified.",
    }[topic]
    return {"check": "No suitable comparison", "design": reason, "outcome": "No change.", "eligible": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    report = json.loads((folder / "evidence.json").read_text())
    result = experiment(report["topic"])
    result.setdefault(
        "decision",
        "Eligible for independent replication only. Leave the public decoder unchanged."
        if result["eligible"]
        else "The comparison did not clear every safeguard. Leave the decoder unchanged.",
    )
    (folder / "experiment.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (folder / "summary.md").open("a") as output:
        output.write(
            f"\n## {result['check']}\n\n{result['design']}\n\n{result['outcome']}\n\n{result['decision']}\n"
        )
    print(result["outcome"], result["decision"])


if __name__ == "__main__":
    main()
