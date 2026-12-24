"""Check the public map against the test manifest and the shipped demo epochs."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from intentlab.inference import Predictor

ROOT = Path(__file__).resolve().parents[1]


def test_original_trial_map_includes_only_test_cues_and_matches_served_predictions():
    snapshot = json.loads((ROOT / "web/trial-explorer.json").read_text())
    rows = snapshot["trials"]
    expected = pq.read_table(
        ROOT / "data/derived/trials.parquet", columns=["id", "label"], filters=[("split", "=", "test")]
    ).to_pylist()
    assert [(r["id"], r["label"]) for r in rows] == [(r["id"], r["label"]) for r in expected]

    demo = ROOT / "data/demo"
    scores = {r["id"]: r["right_probability"] for r in rows}
    replay = json.loads((demo / "trials.json").read_text())
    predictor = Predictor()
    assert snapshot["model"] == predictor.config["selected"]
    with np.load(demo / "epochs.npz", allow_pickle=False) as epochs:
        np.testing.assert_allclose(
            [scores[r["id"]] for r in replay], predictor.predict(epochs["x"]), rtol=0, atol=1e-5
        )
