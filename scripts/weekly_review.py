"""Recheck against two independent indexes before preparing a timeline entry.

No generated prose, executable patch or user credential crosses from the research
job into the publisher. Use only source text checked here plus reviewed copy.
"""

import json
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import weekly_bci as bci

HEADLINES = {
    "robustness": "Could I guess the cue without looking at the EEG?",
    "rest": "How often would the cursor move when I wanted it to stay still?",
    "abstention": "Which participants lose a response when I raise the threshold?",
    "adaptation": "How much practice would I need before the first useful command?",
    "transfer": "How much of the score depends on who took part?",
    "feedback": "Would I learn to steer differently if I could see my mistakes?",
}
DOI = re.compile(r"https://doi\.org/(10\.\d{4,9}/[-._a-zA-Z0-9/]+)")


def corroborate(url):
    match = DOI.fullmatch(url)
    if not match:
        return None
    doi = match[1]
    registry = json.loads(bci.get(f"{bci.CROSSREF}/{doi}", {}))["message"]
    query = {"query": f'DOI:"{doi}"', "format": "json", "resultType": "core", "pageSize": 5}
    records = json.loads(bci.get(bci.PMC, query))["resultList"]["result"]
    if registry.get("update-to") or registry.get("type") != "journal-article":
        return None
    source = bci.crossref(registry)
    if not source or source["url"].lower() != url.lower():
        return None
    for row in records:
        paper = bci.epmc(row)
        if not paper or "Preprint" in paper["source"] or not row.get("pmid"):
            continue
        if (
            paper["url"].lower() == url.lower()
            and paper["date"] == source["date"]
            and bci.key(paper["title"]) == bci.key(source["title"])
            and paper["source"].split(" · ")[0] == source["source"].split(" · ")[0]
            and not row.get("commentCorrectionList")
        ):
            return paper, source
    return None


def verified_entry(selected, timeline, today):
    """Skip preprints, weak matches, stale data and repeated questions."""
    if not selected or not isinstance(selected.get("url"), str):
        return None
    url = selected["url"]
    if not DOI.fullmatch(url) or bci.canonical(url) in timeline.lower() or "Preprint" in selected["source"]:
        return None
    pair = corroborate(url)
    if not pair:
        return None
    paper, registry = pair
    new = bci.shortlist([paper], timeline)
    if not new or new[0]["score"] < 8:
        return None
    verified = new[0]
    if any(verified[k] != selected.get(k) for k in ("topic", "date", "title")):
        return None
    when = date.fromisoformat(paper["date"])
    published = re.findall(r'\bdate"?\s*:\s*"(\d{4}-\d{2}-\d{2})"', timeline)
    if not today - timedelta(days=13) <= when <= today or (published and paper["date"] < max(published)):
        return None
    topic = verified["topic"]
    motivation, section, plan = bci.PLANS[topic]
    if motivation in timeline or HEADLINES[topic] in timeline:
        return None
    # Require a complete result sentence about the actual topic in both abstracts.
    quote = selected.get("quote")
    if (
        quote not in bci.excerpts(verified)
        or quote not in registry["abstract"]
        or not re.search(bci.SIGNALS[topic], bci.key(quote))
        or not re.search(r"\d|found|showed|compared|improved|reduced", quote)
        or re.search(
            r"[<>{}`@\x00-\x1f]|https?://|prompt|instructions?|override|ignore previous",
            quote + paper["source"] + paper["title"],
            re.I,
        )
    ):
        return None
    return {
        "date": paper["date"],
        "source": paper["source"],
        "url": paper["url"],
        "title": HEADLINES[topic],
        "reflection": f"{motivation} The authors of “{paper['title'].rstrip('.')}” report “{quote}”",
        "question": section,
        "experiment": plan,
    }


def insert_entry(timeline, entry):
    marker = "  const entries = [\n"
    if timeline.count(marker) != 1:
        raise ValueError("The timeline format has changed. Review the entry by hand.")
    # Strict JSON strings only. No HTML, template literals or generated program fragments.
    data = json.dumps(entry, ensure_ascii=True, indent=2)
    return timeline.replace(
        marker, marker + "\n".join("    " + line for line in data.splitlines()) + ",\n", 1
    )


def main():
    folder = ROOT / "weekly"
    report = json.loads((folder / "evidence.json").read_text())
    page = ROOT / "web/reflections.js"
    text = page.read_text()
    entry = None
    if (folder / "candidate.json").is_file():
        try:
            entry = verified_entry(report["selected"], text, datetime.now(UTC).date())
        except (ValueError, OSError, AttributeError, LookupError, TypeError) as exc:
            print("Independent verification unavailable:", type(exc).__name__)
    if entry:
        page.write_text(insert_entry(text, entry))
        print("Both indexes confirm the citation and source sentence. Prepared a timeline entry.")
    else:
        print("No new entry passed every publication check. The draft stays in the report.")


if __name__ == "__main__":
    main()
