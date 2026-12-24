(() => {
  "use strict";

  // Newest publication first. Use the source's date, not the date of the news scan.
  // Each experiment is a proposal. Keep completed results tied to their own data.
  const entries = [
    {
      date: "2026-12-21",
      source: "Mostafa · Preprint",
      url: "https://doi.org/10.21203/rs.3.rs-11989564/v1",
      title: "What could one extra sample give away?",
      reflection:
        "I had to read the 97% figure twice. In Mostafa’s reanalysis of EEG recorded inside the ear, the task was to tell fixation from imagined movement. A single sample’s difference in the length of the recordings gave the classifier a clue. The question I’m interested in, which hand someone imagined moving, was much harder to answer.",
      windowExample: true,
      report: "https://github.com/shrut10/intentlab-bci/actions/runs/51611826957",
      reportLabel: "See the original window check",
      question: "What I changed in IntentLab",
      experiment:
        "The demo already required exactly 480 samples. I found I could bypass that check by calling the function that measures power in each frequency band directly. That function now rejects 479 and 481 samples. I ran all 3,821 training and validation trials through both versions and got exactly the same 103,167 values. This protects future experiments without changing the decoder’s accuracy.",
    },
    {
      date: "2026-11-20",
      source: "Qiu et al. · Preprint",
      url: "https://arxiv.org/abs/2611.27029v1",
      title: "If I look left, have I chosen to turn left?",
      reflection:
        "I keep coming back to a fork in a virtual forest. I’d like to look down one path without committing to it. Qiu and colleagues paired EEG with video from 40 people going about everyday tasks. Their model learnt to predict features of the view 0.2 seconds ahead. I’m curious how much of that information would still be there if I imagined a turn while sitting still.",
      question: "How I’d separate a glance from a choice",
      experiment:
        "I’d record gaze and EEG together, asking people to look one way while imagining a hand movement to steer the other way. On new participants, I’d compare the decoder with a model using gaze alone and count how often each follows the intended turn when the two disagree.",
    },
    {
      date: "2026-11-07",
      source: "Weger et al. · Nature Communications",
      url: "https://doi.org/10.1038/s41467-026-78804-2",
      title: "Would I trust the decoder to undo a move?",
      reflection:
        "Weger and colleagues used electrodes inside the skull to pick up a response when a game made the wrong move. They tested automatic correction during play with two people. What worries me is the reverse case. If I’ve finally managed to turn the right way, how often would the system undo it?",
      question: "What I’d need to test a correction",
      experiment:
        "IntentLab’s recordings don’t tell me when someone noticed a mistake. I’d need scalp EEG timed to the moment each move appeared, with a record of what the player wanted. I’d count mistakes corrected and good moves reversed separately, then compare the final number of correct moves with correction switched off.",
    },
    {
      date: "2026-05-01",
      source: "Liu et al. · Preprint",
      url: "https://arxiv.org/abs/2605.01014v1",
      title: "What if I’m imagining moving my feet?",
      reflection:
        "Liu and colleagues make a distinction that matters for IntentLab. Is someone imagining a movement, and is it one the interface understands? The Zhou recordings let me check this. I counted each cue once, even if the decoder sent several hand commands while the person was asked to imagine moving their feet.",
      comparison: [
        { label: "Foot cues with a hand command", total: 200, counts: [97, 23] },
        { label: "Hand cues with a correct first command", total: 400, counts: [189, 71] },
      ],
      report: "/research/commands",
      reportLabel: "Inspect the recorded sessions",
      question: "How I’d check whether the detector recognises the difference",
      experiment:
        "The detector also missed useful hand movements, so it may simply be quieter. I’d use separate validation recordings to match the two methods on correct hand responses, then compare unwanted commands during foot imagery in fresh sessions.",
    },
    {
      date: "2026-01-25",
      source: "Mannan et al. · Scientific Reports",
      url: "https://doi.org/10.1038/s41598-026-36431-3",
      title: "Who gets better with practice?",
      reflection:
        "In Mannan and colleagues’ virtual forest, five participants practised imagining walking and saw their avatar respond. Classification accuracy improved over several sessions. When I replay a recording in IntentLab, the person who made it can’t see my decoder’s mistakes or adjust what they do next.",
      question: "How I’d distinguish practice from retraining",
      experiment:
        "I’d keep the decoder fixed while people practised with feedback, saving the EEG, cues and movements from each visit. I’d score the same recordings again with a retrained decoder and compare correct first turns and unintended turns per minute of rest for each person.",
    },
  ];

  if (typeof module !== "undefined" && module.exports) {
    module.exports = entries;
    return;
  }

  const container = document.getElementById("reflections-list");
  if (!container) return;

  function element(tag, text) {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    return el;
  }

  function link(label, href) {
    const anchor = element("a", label);
    anchor.href = href;
    return anchor;
  }

  function windows() {
    const figure = element("figure");
    figure.className = "window-study";
    const diagram = element("div");
    diagram.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 5; i++) {
      const part = element("span", String(i + 1));
      diagram.append(part);
    }
    figure.append(
      element("strong", "Three seconds in IntentLab’s frequency analysis"),
      diagram,
      element("figcaption", "Each strip covers 160 samples and starts halfway through the previous one. With 480 samples, five strips fit. Take away the last sample and only four fit."),
    );
    return figure;
  }

  function comparison(rows) {
    const chart = element("figure");
    chart.append(element("figcaption", "Final session replay across four participants"));
    for (const { label, counts, total } of rows) {
      const group = element("div");
      group.append(element("strong", label));
      counts.forEach((count, index) => {
        const row = element("div");
        row.className = "reflection-bar";
        const bar = element("meter");
        bar.max = total;
        bar.value = count;
        bar.setAttribute("aria-hidden", "true");
        row.append(
          element("span", index ? "With task detector" : "Confidence alone"),
          bar,
          element("span", `${count} of ${total}`),
        );
        group.append(row);
      });
      chart.append(group);
    }
    return chart;
  }

  const format = new Intl.DateTimeFormat("en-GB", {
    day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
  });
  const timeline = element("ol");
  timeline.setAttribute("role", "list");
  entries.forEach((entry, index) => {
    const item = element("li");
    const meta = element("div");
    const date = element("time", format.format(new Date(entry.date)));
    date.dateTime = entry.date;
    meta.append(date, link(entry.source, entry.url));
    const article = element("article");
    article.append(element("h3", entry.title), element("p", entry.reflection));
    if (entry.windowExample) article.append(windows());
    if (entry.comparison) article.append(comparison(entry.comparison));
    if (entry.report) article.append(link(entry.reportLabel, entry.report));
    const details = element("details");
    details.open = index === 0;
    details.append(element("summary", entry.question), element("p", entry.experiment));
    article.append(details);
    item.append(meta, article);
    timeline.append(item);
  });
  container.replaceChildren(timeline);
})();
