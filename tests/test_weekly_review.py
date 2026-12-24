import json
from datetime import date

import pytest

from scripts import weekly_review as review

TODAY = date(2026, 12, 24)
QUOTE = "A one sample difference in window length gave away the cue in 95% of trials."
PAPER = {
    "url": "https://doi.org/10.1234/ab.012",
    "source": "Example · Journal",
    "title": "Window length and decoding left and right hand motor imagery from EEG",
    "abstract": "We compared imagined hand classification on a public dataset of 10 participants. " + QUOTE,
    "date": "2026-12-21",
}
SELECTED = {**PAPER, "topic": "robustness", "quote": QUOTE}


def test_double_check_and_serialise(monkeypatch):
    monkeypatch.setattr(review, "corroborate", lambda url: (PAPER, PAPER))
    entry = review.verified_entry(SELECTED, "", TODAY)
    assert QUOTE in entry["reflection"]
    encoded = review.insert_entry("  const entries = [\n  ];", entry)
    assert json.loads(encoded.split("[\n")[1].rsplit(",\n", 1)[0]) == entry
    assert review.verified_entry(SELECTED, encoded, TODAY) is None
    assert review.verified_entry(SELECTED, 'date: "2026-12-23"', TODAY) is None


@pytest.mark.parametrize(
    "change",
    [
        {"url": "https://example.com/invalid"},
        {"url": "https://doi.org/../forged"},
        {"quote": "Invented figure."},
        {"topic": "feedback"},
        {"source": "Example · Preprint"},
        {"title": "Different publication"},
        {"date": "2026-12-22"},
    ],
)
def test_fail_closed(monkeypatch, change):
    monkeypatch.setattr(review, "corroborate", lambda url: (PAPER, PAPER))
    assert review.verified_entry(dict(SELECTED, **change), "", TODAY) is None


def test_claim_missing_from_second_index(monkeypatch):
    monkeypatch.setattr(review, "corroborate", lambda url: (PAPER, dict(PAPER, abstract="something else")))
    assert review.verified_entry(SELECTED, "", TODAY) is None
