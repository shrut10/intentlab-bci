# IntentLab weekly research

[Open the GitHub Actions reports](https://github.com/shrut10/intentlab-bci/actions/workflows/weekly-bci.yml) and choose a run to see the sources, proposed question and comparison. **Run workflow** on main starts a preview. It exercises the checks and leaves the public site untouched.

GitHub hosts the review at 11 am on Sundays in London, including during British Summer Time. Scheduled jobs may start late. The Mac and its local newspaper archive are outside this workflow. A public repository with prolonged inactivity may need its schedule reenabled in Actions.

## From a paper to an experiment

The search covers fourteen days to allow for indexing delays. Europe PMC, Crossref and arXiv are sampled with bounded queries. The resulting shortlist is selective and cannot establish that no other relevant work exists. The search filters reports by identifier, title, date, study type and relevance, and skips sources already cited on the timeline. An outage of all three sources fails the job. Each summary records partial outages.

The read only job verifies the version and checksum of llama.cpp and Qwen2.5 1.5B Instruct, then runs the editor on the temporary Linux runner. It can pick a short sentence from the abstract and draft a research question. If only the wording fails review, the editor can try once more by choosing between two checked questions. A failed evidence check ends the draft. The editor has no account credentials or ability to run proposed code. If the editor is unavailable, the literature search and comparisons still work. The report states when a draft was unavailable. The job keeps a summary, evidence, any candidate and the comparison for 90 days.

The comparison is an existing IntentLab check suggested by a topic. It does not reproduce a paper. Source text cannot change a threshold, supply code, name a file or select test records.

| Topic | Data and comparison | Decision rule |
| --- | --- | --- |
| Recording artefacts | Synthetic inputs one sample short or long and 64 valid windows | Reject both wrong lengths while preserving every valid feature |
| Rest | Zhou validation sessions, extend the original task detector cooldown by half a second | At least 10% fewer idle commands, improvement for three of four participants, no individual loses a correct first response or gains a wrong hand or idle command |
| Abstention or transfer | Compare the covariance model and an equal blend with bandpower at 75% confidence on the same 1,200 Dreyer validation trials | Gain five percentage points in mean coverage, reach 20% coverage and 75% accuracy without lower accuracy, retain five commands per person and protect each participant’s error and correct counts |
| Personal calibration or feedback | No suitable new sessions supplied | State what data are missing and make no change |

Repeated comparisons on the same validation participants are exploratory. Only genuinely independent evidence can assess whether a candidate generalises.

## What may change

An isolated second job verifies a journal result separately against both Europe PMC and Crossref. It requires matching publication details and a short, relevant source sentence present in both abstracts, a high relevance score, an unused question and a recent publication date. Preprints and unconstrained model wording stay in the report for human review. For a qualifying scheduled note, the job serialises the checked quotation and citation with reviewed research prompts into the timeline and runs the site tests before pushing. Manual previews never push. A week without a qualifying source leaves the timeline as it was.

A passing performance comparison must also repeat exactly in the second job before it can produce a separate review branch with its paired results. The job attempts to open a draft pull request. If the repository forbids automated pull requests, the summary links to the comparison instead. No branch is automatically merged. The workflow cannot select a new production model or tune on published test trials. The only automatic update to main is the verified timeline note.

## Reproduce locally

Use Python 3.12 with the repository development dependencies.

```sh
python scripts/weekly_bci.py --out weekly
python scripts/weekly_experiment.py --out weekly
python -m pytest -q tests/test_weekly*.py
node --test tests/test_*.cjs
```

These commands work without the optional editor. For the original 24 December review, use the [archived run](https://github.com/shrut10/intentlab-bci/actions/runs/51611826957). An identical search at a later date can yield different records as indexes change.
