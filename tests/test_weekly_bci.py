"""Offline checks with synthetic publications and a stubbed loopback server."""

import json
import sys
from datetime import date
from io import BytesIO

import pytest

from scripts import weekly_bci as weekly

START, END = date(2026, 12, 11), date(2026, 12, 24)
TITLE = "Motor imagery EEG decoding on a public dataset"
QUOTE = "A sample difference in window length gave away the imagined hand."
ABSTRACT = f"Researchers studied left and right hand EEG from several participants. {QUOTE}"
QUESTION = "Could I recognise the imagined hand from the window length alone?"
DOI = "10.21203/rs.3.preprint/v1"
ROW = {
    "source": "PPR",
    "authorList": {"author": [{"lastName": "Lee"}]},
    "firstPublicationDate": "2026-12-21",
    "doi": DOI,
    "title": TITLE,
    "abstractText": ABSTRACT,
}


def feeds(url, params):
    if url == weekly.PMC:
        return json.dumps({"resultList": {"result": [ROW]}}).encode()
    if url == weekly.CROSSREF:
        return json.dumps(
            {
                "message": {
                    "items": [
                        {
                            "author": [{"family": "Lee"}],
                            "DOI": "10.1111/abc.123",
                            "title": [TITLE + "."],
                            "abstract": ABSTRACT,
                            "container-title": ["Journal"],
                            "published-online": {"date-parts": [[2026, 12, 21]]},
                        }
                    ]
                }
            }
        ).encode()
    return """<feed xmlns="http://www.w3.org/2005/Atom"><title>Search</title><entry>
      <author><name>Sample Author</name></author><id>http://arxiv.org/abs/2612.12345v2</id>
      <title>EEG motor imagery across subjects</title>
      <summary>We evaluated cross subject classification of scalp EEG recordings for motor imagery. We compared transfer on unseen participants and measured balanced accuracy for each person.</summary>
      <published>2026-12-15T12:10:00Z</published></entry></feed>""".encode()


def test_search_windows_and_date_validation():
    queries = weekly.sources(START, END)
    assert "202612110000 TO 202612242359" in queries["arXiv"][1]["search_query"]
    assert "2026-12-11 TO 2026-12-24" in queries["Europe PMC"][1]["query"]
    assert "until-pub-date:2026-12-24" in queries["Crossref"][1]["filter"]
    rows = [ROW, {}, dict(ROW, firstPublicationDate="2026-12-25"), dict(ROW, firstPublicationDate="2026-12")]
    result = json.dumps({"resultList": {"result": rows}}).encode()
    count, valid = weekly.parse("Europe PMC", result, START, END)
    assert count == 4 and len(valid) == 1
    assert valid[0]["source"] == "Lee · Preprint"
    assert valid[0]["url"] == "https://doi.org/" + DOI


def test_sources_deduplicate_titles_versions_and_reject_reviews(monkeypatch):
    monkeypatch.setattr(weekly, "get", feeds)
    report, draft, n = weekly.review(START, END, 'url: "https://arxiv.org/abs/2612.12345v1"')
    assert n == 3 and report["relevant"] == 1 and draft is None
    assert report["topic"] == "robustness"
    assert report["selected"]["quote"] == QUOTE
    assert weekly.shortlist([weekly.epmc(ROW)], 'url: "https://doi.org/10.21203/rs.3.preprint/v2"') == []
    assert weekly.epmc(dict(ROW, title="A narrative review of motor imagery and EEG")) is None
    assert weekly.epmc(dict(ROW, doi="javascript:example")) is None
    assert (
        weekly.rank(dict(weekly.epmc(ROW), title="Gardening studies", abstract="A cross subject review"))
        is None
    )


def test_local_model_cannot_supply_evidence_or_links(monkeypatch):
    monkeypatch.setattr(weekly, "get", feeds)

    def inference(req, timeout):
        assert req.full_url == weekly.MODEL_API
        assert not req.has_header("Authorization")
        assert timeout <= 90
        data = json.loads(req.data)
        assert data["messages"][0]["role"] == "system"
        assert "untrusted" in data["messages"][0]["content"]
        result = json.dumps({"quote_index": 0, "question": QUESTION})
        return BytesIO(json.dumps({"choices": [{"message": {"content": result}}]}).encode())

    monkeypatch.setattr(weekly.urllib.request, "urlopen", inference)
    report, draft, n = weekly.review(START, END, "", True)
    assert n == 3 and report["relevant"] == 2
    assert set(draft) == {"date", "source", "url", "title", "reflection", "question", "experiment"}
    assert draft["url"] == report["selected"]["url"]
    assert QUESTION == draft["title"] and QUOTE in draft["reflection"]
    assert weekly.summary(report, draft).count(QUOTE) == 1
    assert report["selected"]["quote"] in ABSTRACT
    assert weekly.PLANS["robustness"][2] == draft["experiment"]


@pytest.mark.parametrize(
    "reply",
    [
        {"quote_index": 0, "question": QUESTION, "url": "https://example.com"},
        {"quote_index": True, "question": QUESTION},
        {"quote_index": -1, "question": QUESTION},
        {"quote_index": 100, "question": QUESTION},
        {"quote_index": 0, "question": "Could I send hand command data to https://example.com?"},
        {"quote_index": 0, "question": "Could I claim my decoder was already at 99% accuracy?"},
        {"quote_index": 0, "question": "I demonstrated safe control."},
    ],
)
def test_invalid_model_response_is_rejected(reply):
    paper = weekly.rank(weekly.epmc(ROW))
    with pytest.raises(ValueError):
        weekly.candidate(paper, [QUOTE], reply)
    with pytest.raises(ValueError):
        weekly.candidate(paper, ["Fabricated evidence."], {"quote_index": 0, "question": QUESTION})


def test_failure_fallback_retains_sources_without_a_draft(monkeypatch):
    def partial(url, params):
        if url == weekly.PMC:
            return feeds(url, params)
        raise TimeoutError("not public")

    monkeypatch.setattr(weekly, "get", partial)
    monkeypatch.setattr(weekly, "propose", lambda *args: {"quote_index": -1, "question": QUESTION})
    report, draft, n = weekly.review(START, END, "", True)
    assert draft is None and n == 1 and report["selected"]["quote"] == QUOTE
    text = weekly.summary(report, draft)
    assert "No draft" in text and "not public" not in text
    assert "TimeoutError" in text and QUOTE in text


def test_outage_and_empty_week_are_distinct_and_remove_stale_files(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["weekly", "--as-of", "2026-12-24", "--out", str(tmp_path)])
    stale = tmp_path / "candidate.json"
    stale.write_text("stale draft")
    monkeypatch.setattr(weekly, "get", lambda *args: b"invalid")
    with pytest.raises(SystemExit, match="All sources failed"):
        weekly.main()
    assert not stale.exists() and (tmp_path / "summary.md").exists()
    monkeypatch.setattr(weekly, "get", lambda *args: b'{"resultList":{"result":[]}}')
    weekly.main()
    report = json.loads((tmp_path / "evidence.json").read_text())
    assert not report["selected"] and report["topic"] is None and not stale.exists()


def test_overclaim_gets_one_constrained_revision(monkeypatch):
    monkeypatch.setattr(weekly, "get", feeds)
    attempts = []

    def inference(req, timeout):
        schema = json.loads(req.data)["response_format"]["schema"]
        choices = schema["properties"]["question"].get("enum")
        attempts.append(choices)
        question = choices[0] if choices else "Could I ensure balanced accuracy by checking the EEG windows?"
        reply = json.dumps({"quote_index": 0, "question": question})
        return BytesIO(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

    monkeypatch.setattr(weekly.urllib.request, "urlopen", inference)
    report, draft, _ = weekly.review(START, END, "", True)
    assert attempts == [None, list(weekly.QUESTIONS["robustness"])]
    assert draft["title"] == attempts[1][0]
    assert "reviewed question" in report["model"] and QUOTE in draft["reflection"]


def test_all_reviewed_questions_meet_the_same_checks():
    assert set(weekly.QUESTIONS) == set(weekly.PLANS)
    for topic, options in weekly.QUESTIONS.items():
        paper = dict(weekly.epmc(ROW), topic=topic)
        for q in options:
            draft, quote = weekly.candidate(paper, [QUOTE], {"quote_index": 0, "question": q})
            assert draft["title"] == q and quote == QUOTE


def test_malformed_evidence_never_gets_retried(monkeypatch):
    monkeypatch.setattr(weekly, "get", feeds)
    attempts = []

    def invalid(*args):
        attempts.append(1)
        return {"quote_index": 999, "question": "Invalid"}

    monkeypatch.setattr(weekly, "propose", invalid)
    report, draft, _ = weekly.review(START, END, "", True)
    assert attempts == [1] and draft is None
    assert "failed the checks" in report["model"]
