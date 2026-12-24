# Make the website sound like you

Most of the wording is in **`web/index.html`**. You do not need to touch the model or retrain anything to change it.

Local project folder: `/Users/shruthi/Documents/ChatGPT/Career/intentlab-bci`

## Where to change each piece of text

| What you want to change | File | Search for |
|---|---|---|
| Main title at the very top | `web/index.html` | `Can EEG tell which hand` |
| Short explanation below it | `web/index.html` | `I built IntentLab` |
| Browser-tab title and search description | `web/index.html` | `<title>` and `name="description"` |
| Section headings | `web/index.html` | `EEG replay`, `Results on unseen participants`, `Methods and limitations` |
| Your motivation | `web/index.html` | `I built IntentLab` |
| Research timeline and ideas | `web/reflections.js` | `entries` |
| Trial map instructions and live counts | `web/trial-explorer.js` | `Who gets a response?` |
| Chart explanations and labels | `web/index.html` | The exact sentence visible on the page |
| Text that changes after a prediction | `web/app.js` | `renderPrediction`, `decision-explanation` |
| Confidence warning and result explanations | `web/app.js` | `operating-caveat`, `threshold-note` |
| Loading, error and replay messages | `web/app.js` | `showError`, `replay-status`, `Decoding` |
| On-site research report, numbered citations and results discussion | `web/research.html` | Section titles and `ref-1` to `ref-8` |
| Calibration/alignment follow-up prose | `experiments/adaptation-v1/report.template.html` | The heading or paragraph to rewrite |
| Follow-up conclusion | `experiments/adaptation-v1/interpretation.txt` | The interpretation paragraph |
| Downloadable academic references | `web/references.bib` | The matching author or title |
| Report typography and print layout | `web/research.css` | The relevant CSS rule |
| Command audit introduction and methods | `web/commands.html` | `Audit commands over time` and `About the published study` |
| Command audit labels and messages | `web/commands.js` | `renderMetrics`, `renderPolicy`, `renderTimeline` |
| Command audit layout | `web/commands.css` | The relevant CSS rule |
| New participant study prose | `experiments/unseen-v1/report.template.html` | Introductions, methods and limitations |
| GitHub project description and technical overview | `README.md` | The paragraph you want to change |
| Colours, spacing and fonts | `web/base.css`, `web/styles.css` | Colour variables at the start of `base.css` |

In HTML, edit the words between tags. For example:

```html
<h3>Research question</h3>
<p>Write your own reason for caring about brain–computer interfaces here.</p>
```

Keep the surrounding `<h3>` and `<p>` tags. Keep `id="..."`, script links and form-control values intact: the app uses those to connect the controls. In `app.js`, edit the quoted wording; leave variable expressions such as `${pct(prediction.confidence)}` in place.

## The quickest way to publish a wording change

1. Open [web/index.html on GitHub](https://github.com/shrut10/intentlab-bci/blob/main/web/index.html).
2. Click the pencil icon to edit it.
3. Find the text, rewrite it, and commit the change to `main` (or merge a pull request into `main`).
4. The connected Vercel project deploys the new version automatically. Check the deployment status and then refresh [the website](https://intentlab-bci.vercel.app).

GitHub Actions checks run on each push. The Vercel integration starts independently of those checks; for larger changes, use a branch and check the preview before merging. A wording change still needs valid HTML/JavaScript.

## Edit and preview on your Mac

Open the project folder in your editor. From a terminal inside that folder:

```sh
source .venv/bin/activate
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`. Save your changes and refresh the page. When you are happy:

```sh
git add web/index.html web/app.js web/styles.css web/base.css
git commit -m "Rewrite the website copy in my own voice"
git push
```

Only stage the files you actually changed. For a JavaScript change, run `node --check web/app.js` before pushing. A manual production deployment is also possible with `vercel deploy --prod` from the project folder.

## Keep evidence and wording separate

Model scores, participant counts and probabilities come from `artifacts/evaluation.json`, `artifacts/models.json` and the actual prediction API. They are not decorative text. Change them only by running and documenting a new experiment. In particular, 88.9% is accuracy on just 27 retained test trials, not overall model accuracy.

The introduction deliberately says **recorded** brain signals. There is no live headset connection. The methods and interpretation section is the best place to add your own motivation, questions, and future direction while keeping that distinction clear.

## Research writing

The report at `/research` is a standalone HTML page in `web/research.html`, which can be edited without changing the model. Use professional British English with flowing explanatory paragraphs, without sentence full stops, prose hyphens, exclamations or slogan style headings. Preserve decimal points, signed results, versions, DOIs, source titles and author names exactly; numeric ranges can use “to”. Preserve citations beside the claims they support, the reference anchors, and the distinction between this independent report and peer-reviewed papers. The report table is checked against `artifacts/evaluation.json` by the test suite. Changes to the experiment require a new versioned evaluation and corresponding updates throughout the report; a prose edit alone must not alter a result.

## Calibration and alignment page

The follow-up is published at `/research/adaptation`. Its editable prose is in `experiments/adaptation-v1/report.template.html`, with the conclusion in `interpretation.txt` beside it. After editing those files, run `python scripts/render_adaptation_report.py` to regenerate `web/adaptation.html`; commit both the source and generated page. Do not edit the generated numerical tables by hand, since CI compares them with the saved study results. The original report in `web/research.html` remains a separately editable account of experiment v1.0.0.
# Reliability audit additions

Edit `web/reliability.html` for the audit page's explanatory text, `web/reliability.js` for dynamic labels and `web/reliability.css` for its appearance. Reuse instructions are in `docs/RELIABILITY.md`, with proposed research work in `docs/ROADMAP.md`. The report `web/reliability.json` is generated from archived predictions; change the analysis code and regenerate with a reviewed explanation rather than editing numerical results by hand. CI checks it against the source artefacts.

## Field notes and experiments

The [timeline](https://intentlab-bci.vercel.app/#reflections) reads the entries in `web/reflections.js` in publication order, newest first. Keep the original publication date, author, source link and publication status with each entry. Explain what the authors actually observed, why it matters to this experiment, what data would still be needed and what you would measure. A research idea is separate from a result. The [weekly review on GitHub](WEEKLY.md) can skip a week when there is no useful development.

Run `node --test tests/test_*.cjs` to check the structure, dates, duplicate links and the hand and foot comparison against the saved command logs. Read the original papers to check the claims. The tests cannot verify scientific interpretation.

The [interactive map](https://intentlab-bci.vercel.app/#trial-explorer) uses the frozen compact model and the original 945 PhysioNet test trials. Changing its slider only replays saved scores. The trial controls above it are independent. After preparing the source epochs, `python scripts/export_trial_explorer.py` regenerates `web/trial-explorer.json`. Never select a new operating point on these published test results.

## Shared typography and layout

IntentLab uses the portfolio’s Comic Sans stack, with regular and bold Comic Neue served from `web/fonts` when Comic Sans is unavailable. The desktop navigation sits beside the experiment and the reports. Below 1100 pixels it folds into the Menu button, or stays visible when JavaScript is disabled. The print stylesheet uses a light background. Change the background, rules and chart colours in `web/base.css`. Blue and orange distinguish the left and right hand in the cursor and session timeline. Green circles and red diamonds distinguish correct and incorrect commands.

The header uses four clay brain frames in `web/brain.webp`. The top row shows the dim and partly lit brain, with the brighter frames below. The animation pauses on hover and keyboard focus. The browser tab, footer and reduced motion view use the static `web/brain-icon.png`. The original `/favicon.svg` address serves the same PNG embedded in an SVG for older links. If you change the PNG, replace its Base64 value in `web/favicon.svg` as well. The static asset test checks that they match.

`web/base.css` supplies the shared palette and fonts, `web/styles.css` controls the demo layout, and `web/research.css` controls all report layouts, with audit details in `web/reliability.css` and API documentation in `web/api-docs.css`

The demo uses conventional line plots, probability bars, a circular cursor and labelled electrode diagrams, with the EEG signals and prediction outputs taken from the existing saved recordings and API

The introductory electrode diagram is inline SVG in `web/index.html`, while dynamic waveform, scalp and result charts are drawn in `web/app.js`.

Quick links: [edit demo wording](https://github.com/shrut10/intentlab-bci/edit/main/web/index.html), [edit dynamic messages](https://github.com/shrut10/intentlab-bci/edit/main/web/app.js), [edit the palette](https://github.com/shrut10/intentlab-bci/edit/main/web/base.css), [edit demo styling](https://github.com/shrut10/intentlab-bci/edit/main/web/styles.css)


## Creator identity and search metadata

The head of `web/index.html` contains the demo's title, description, author, canonical URL, Open Graph/Twitter previews and JSON-LD. It identifies Jayashruthi Rajesh Babu (Shruthi / Jaya) as the creator and links back to the same Person identity at `https://jayashruthi.com/#person`. Keep the canonical URL on the demo itself, since the demo and portfolio case study have different content. The portfolio's editable metadata is in `content/search.js` in `shrut10/portfolio`.

## Unlabelled EEG study and timing explanations

The new report at `/research/pretraining` takes its wording from `experiments/pretraining-v1/report.template.html`. Edit that template, then run `python scripts/render_pretraining_report.py` to regenerate `web/pretraining.html`. Numerical tables come from `artifacts/pretraining-v1/evaluation.json`; do not hand-edit them. The script also generates the result-summary paragraph from those values. The methodology, dataset access and source-discussion paragraphs in the template are directly editable.

Timing explanations beside the demo's prediction are in `web/index.html`; the dynamic `Server processing` and `Browser round-trip` labels are in `web/app.js`. Keep their meanings distinct from the three-second recorded input and avoid describing any of these as live intention-to-action latency.

## Commands over time

The new page at `/research/commands` has editable explanatory prose in `web/commands.html`, with dynamic labels in `web/commands.js` and its layout in `web/commands.css`

The numerical report `web/commands-study.json` is generated by `python scripts/render_command_report.py` from archived results under `artifacts/command-replay-v1`; change the prose freely, but do not edit those results by hand

### New participant study

The report at `/research/unseen` takes its wording from `experiments/unseen-v1/report.template.html`; after editing the template, run `python scripts/render_unseen_report.py` to update `web/unseen.html` and commit both files

Its numerical findings are generated from `artifacts/unseen-v1/evaluation.json`, with validation and test predictions retained beside it for independent checking; do not edit those numerical records to change the prose

Find the links to the separate Dreyer study by searching for `/research/unseen` in `web/index.html`.

The reuse guide is in `docs/COMMANDS.md`, the research review is in `docs/RESEARCH_REVIEW_2026_11.md`, and the frozen protocol and source reader amendment are in `experiments/command-replay-v1`; the protocol records decisions made before training and should be preserved when writing a later interpretation

## Linking from the portfolio

The portfolio can link to `/?trialThreshold=60#trial-explorer` to preserve the position of its confidence slider. Valid values run from 50 to 95 in steps of 2.5. Other values open at 75. This parameter affects only the display of saved predictions across 945 trials. The separate replay uses its own slider and still opens at 75%.
