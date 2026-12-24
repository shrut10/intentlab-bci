"""Export the original PhysioNet test predictions for the threshold explorer.

Run with the development dependencies after scripts/prepare_data.py. No fitting,
threshold selection or access to the raw recordings is required at serving time.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intentlab.inference import Predictor


def export_predictions():
    artifacts = ROOT / "artifacts"
    derived = ROOT / "data/derived"
    checksums = json.loads((artifacts / "checksums.json").read_text())
    for filename, expected in checksums.items():
        if hashlib.sha256((artifacts / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected model or evaluation file: {filename}")
    report = json.loads((artifacts / "evaluation.json").read_text())
    if hashlib.sha256((derived / "manifest.json").read_bytes()).hexdigest() != report["data_manifest_sha256"]:
        raise ValueError("The recorded dataset has changed")
    model = report["selected"]
    reference = report["models"][model]["test"]
    trials = pq.read_table(
        derived / "trials.parquet", columns=["id", "subject", "label", "split"]
    ).to_pylist()
    with np.load(derived / "epochs.npz", allow_pickle=False) as epochs:
        for field, key in [("subject", "subjects"), ("label", "y"), ("split", "split")]:
            if not np.array_equal([trial[field] for trial in trials], epochs[key]):
                raise ValueError(f"Trial metadata and epochs differ in {field}")
        mask = epochs["split"] == "test"
        right = Predictor().predict(epochs["x"][mask], model)
        labels = epochs["y"][mask]
    if len(right) != reference["n"] or not np.isfinite(right).all():
        raise ValueError("Missing test scores")
    confidence = np.maximum(right, 1 - right)
    correct = (right >= 0.5) == labels
    for point in reference["selective_curve"]:
        retained = confidence >= point["threshold"]
        if retained.sum() != point["retained"] or correct[retained].sum() != round(
            (point["accuracy"] or 0) * point["retained"]
        ):
            raise ValueError(f"Counts differ from the archived curve at {point['threshold']}")
    rows = [t for t in trials if t["split"] == "test"]
    return {
        "model": model,
        "trials": [
            {"id": row["id"], "label": row["label"], "right_probability": float(p)}
            for row, p in zip(rows, right, strict=True)
        ],
    }


if __name__ == "__main__":
    result = export_predictions()
    destination = ROOT / "web/trial-explorer.json"
    destination.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Exported {len(result['trials'])} test scores for {result['model']}")
