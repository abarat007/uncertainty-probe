// The research page. Every number comes from research_summary.json, which extension/site_summary.py builds from results/.
import { MODELS, REPO, pretty, count, el, card, colour, key, table, link, info } from "./ui.js";

const AUROC_ORDER = ["weighted", "max_prob", "output_only", "probe", "combined"];
const MATHS = "high_school_mathematics";
const three = (x) => x.toFixed(3);

// One labelled value on a shared scale: a marker, its 95% interval if there is one, and a dashed reference line.
function plotRow({ label, value, lower, upper, method, text }, { min, max, ref }, on = false) {
  const at = (v) => 100 * (v - min) / (max - min);
  return el("div", { class: `plotrow ${on ? "on" : ""}` }, el("span", {}, label),
    el("span", { class: `mark ${method ?? ""}`, "aria-hidden": "true", style: colour(method) },
      el("u", { style: `left:${at(ref)}%` }), lower != null && el("i", { style: `left:${at(lower)}%;width:${at(upper) - at(lower)}%` }), el("b", { style: `left:${at(value)}%` })),
    el("span", { class: "value" }, text));
}
const axis = ({ min, max, ticks }) => el("div", { class: "plotrow axis", "aria-hidden": "true" }, el("span"),
  el("div", {}, ticks.map(([v, t]) => el("span", { style: `left:${100 * (v - min) / (max - min)}%` }, t))), el("span"));
const withInterval = (v) => [three(v.value), " ", el("small", {}, `[${three(v.lower)}, ${three(v.upper)}]`)];

function performance(s) {
  const range = { min: 0.45, max: 0.75, ref: 0.5, ticks: [[0.5, "0.5 chance"], [0.6, "0.6"], [0.7, "0.7"]] };
  return card("", el("h2", {}, "How well does each method rank errors?"),
    el("p", {}, "AUROC measures how often a method ranks an incorrect answer as riskier than a correct answer. 0.5 is chance and 1 is perfect."),
    ...Object.keys(MODELS).map((m) => el("section", { class: "panel" }, el("h3", {}, s.models[m]),
      ...AUROC_ORDER.map((k) => plotRow({ label: key(k), method: k, ...s.auroc[m][k], text: withInterval(s.auroc[m][k]) }, range)), axis(range))),
    el("p", { class: "soft small", style: "margin:12px 0 0" }, "Lines and brackets show 95% intervals. The dashed line is chance. The scale is cut to 0.45 to 0.75, so small gaps look larger than they are."),
    info("How is the score averaged?", el("p", {}, `Scores are macro AUROCs: computed inside each of the ${s.sizes.heldout_subjects} subjects, then averaged. A method gets no credit for knowing that one subject is harder than another.`)));
}

function ablation(s) {
  const all = s.ablation.find((r) => r.left_out === "none"), maths = s.ablation.find((r) => r.left_out === MATHS);
  const range = { min: -5, max: 50, ref: 100 * all.gap, ticks: [[0, "0"], [25, "25"], [50, "50"]] };
  const mix = s.matched_error_rate, rate = (k) => Math.round(100 * mix[k].mathematics_error_rate);
  const points = (x) => (100 * x).toFixed(1), rest = s.ablation.filter((r) => r !== all && r !== maths);
  return card("", el("h2", { id: "ablation", class: "anchor", tabindex: -1 }, "Same average score, different behaviour", el("span", { class: "tag" }, "Exploratory")),
    el("p", {}, "Qwen's probe rated questions with numeric answer choices as much riskier than other questions in the same subject. To find out why, the probe was retrained without each training subject in turn."),
    el("div", { class: "pair" },
      el("div", {}, el("p", { class: "big" }, `${points(all.gap)} → ${points(maths.gap)}`), el("p", { class: "soft small" }, "Extra risk given to numeric questions, in percentile points, after leaving out mathematics")),
      el("div", {}, el("p", { class: "big" }, `${three(all.auroc)} → ${three(maths.auroc)}`), el("p", { class: "soft small" }, "Macro AUROC of the same two probes on all test questions"))),
    el("h3", {}, "Extra risk given to numeric questions"),
    ...[all, maths, ...rest].map((r) => plotRow({ label: r === all ? "All six subjects" : `Without ${pretty(r.left_out).replace("High school ", "").replace("us history", "US history")}`,
      value: 100 * r.gap, lower: 100 * r.lower, upper: 100 * r.upper, text: [points(r.gap), " ", el("small", {}, `AUROC ${three(r.auroc)}`)] }, range, r === maths)), axis(range),
    el("p", { style: "margin:16px 0 8px" }, `Leaving out mathematics cut the gap by about ${Math.round(100 * (1 - maths.gap / all.gap))}%, while the average score barely moved. No other subject had this effect. `, el("strong", {}, "A good average can hide how a probe treats a particular group of questions.")),
    el("p", { class: "soft small", style: "margin:0" }, "Lines show 95% intervals for the gap. The dashed line marks the original probe. Nearly equal scores are not proof that the probes are equivalent."),
    el("h3", { style: "margin-top:28px" }, "Was it the numbers, or how often the answers were wrong?"),
    el("p", {}, `The probe was trained again with ${mix.usual.mathematics_questions} mathematics questions, in two versions. Both had the same size and about as many numeric questions, but different shares of wrong answers. The gap nearly disappeared when mathematics was wrong no more often than the other subjects.`),
    ...[["usual", "Usual"], ["matched", "Matched"]].map(([k, name]) => plotRow({ label: `${name}: ${rate(k)}% wrong`, value: 100 * mix[k].value, lower: 100 * mix[k].lower, upper: 100 * mix[k].upper,
      text: [points(mix[k].value), " ", el("small", {}, `AUROC ${three(mix[k].auroc)}`)] }, range, k === "matched")), axis(range),
    el("p", { style: "margin:16px 0 8px" }, "So the probe had learned that questions like these are usually answered wrongly. The numbers alone did not cause the gap."),
    el("p", { class: "soft small", style: "margin:0" }, "Both analyses reuse test questions that had already been studied, and cover Qwen only. Matching keeps the mathematics questions that Qwen answered correctly, which may differ in other ways."));
}

function crossModel(s) {
  const g = s.cross_model.groups, dis = s.cross_model.disagreement_auroc, diff = s.cross_model.probe_difference;
  const range = { min: 0.4, max: 0.75, ref: 0.5, ticks: [[0.5, "0.5 chance"], [0.7, "0.7"]] };
  const cell = (n, text, differ) => el("td", { class: differ ? "differ" : "" }, count(n), el("small", {}, text));
  const bracket = (v) => `${v.value > 0 ? "+" : ""}${three(v.value)} [${three(v.lower).replace("-", "−")}, ${three(v.upper)}]`;
  return card("", el("h2", {}, "The model's own errors, or just hard questions?"),
    el("p", {}, `On ${count(g.only_smol_wrong + g.only_qwen_wrong)} questions exactly one model was wrong. A score that only tracks how hard a question is for both models should do no better than chance there. These questions reduce the role of shared difficulty, but do not remove it.`),
    el("div", { class: "halves" },
      el("div", { class: "matrix" }, el("table", {}, el("caption", { class: "soft small" }, "Number of questions. Outlined: the models differ."),
        el("thead", {}, el("tr", {}, el("td", { style: "background:none" }), el("th", { scope: "col" }, "SmolLM2 correct"), el("th", { scope: "col" }, "SmolLM2 incorrect"))),
        el("tbody", {}, el("tr", {}, el("th", { scope: "row" }, "Qwen correct"), cell(g.both_correct, "both correct"), cell(g.only_smol_wrong, "only SmolLM2 wrong", true)),
          el("tr", {}, el("th", { scope: "row" }, "Qwen incorrect"), cell(g.only_qwen_wrong, "only Qwen wrong", true), cell(g.both_wrong, "both wrong"))))),
      el("div", { class: "narrowplot" }, el("h3", {}, "AUROC for each model's own errors, where they differ"),
        ...Object.keys(MODELS).flatMap((m) => ["probe", "max_prob"].map((k) => plotRow({ label: el("span", { class: `key ${k}`, style: colour(k) }, `${MODELS[m]} ${k === "probe" ? "probe" : "probability"}`), method: k, ...dis[m][k], text: three(dis[m][k].value) }, range))), axis(range))),
    el("p", { style: "margin:16px 0 8px" }, `Qwen's probe kept useful information about Qwen's errors (${three(dis.qwen.probe.value)}). SmolLM2's was near chance (${three(dis.smol.probe.value)}). Answer probability did at least as well as the probe in both models.`),
    el("p", { class: "soft small", style: "margin:0" }, `The difference between the two probes is ${bracket(diff.all)}, but ${bracket(diff.without_small_subjects)} without three subjects that have few questions, so treat it as tentative.`));
}

export function research(s) {
  const z = s.sizes, r = s.review_20.qwen, all = s.ablation[0], maths = s.ablation.find((x) => x.left_out === MATHS);
  const facts = [[Object.keys(s.models).length, "language models"], [z.heldout_questions, "held-out questions"], [z.heldout_subjects, "held-out subjects"], [z.fresh_questions, "fresh questions, asked in three formats"]];
  const finding = (title, text) => el("li", {}, el("div", {}, el("strong", {}, title), " ", text));
  return el("div", { class: "stack" },
    card("", el("h2", {}, "The study in brief"),
      el("p", {}, "A probe is a small classifier that reads a language model's internal activations and predicts whether its next answer will be wrong. Probes like this could help people monitor AI systems. This study asks what they pick up on: the model's own errors, or signs that a question is hard for any model."),
      el("p", {}, "Probes were trained on multiple-choice questions from six school subjects, then tested on ten subjects they had never seen."),
      el("dl", { class: "facts" }, facts.map(([n, t]) => el("div", {}, el("dt", {}, t), el("dd", {}, count(n)))))),
    card("", el("h2", {}, "Main findings"), el("ol", { class: "findings" },
      finding("Activations predict errors, but simple answer probabilities remain competitive.", `For Qwen, the probe scores ${three(s.auroc.qwen.probe.value)} and the probability of the chosen answer scores ${three(s.auroc.qwen.max_prob.value)}.`),
      finding("The two probes behave differently where the models disagree.", "Qwen's still finds Qwen's errors. SmolLM2's is near chance."),
      finding(`Excluding mathematics from training cut numeric risk sensitivity by about ${Math.round(100 * (1 - maths.gap / all.gap))}%.`, "Overall AUROC was nearly unchanged. The main reason was how often those training answers were wrong."),
      finding("With limited review, the probe shows no clear advantage.", `Checking Qwen's riskiest 20% of answers finds ${r.probe.errors_found} errors with the probe and ${r.max_prob.errors_found} with answer probability.`))),
    ablation(s), performance(s), crossModel(s),
    card("", el("h2", {}, "Limitations"),
      el("ul", { class: "plain" }, ["Two small models, which may not represent larger ones.", "Multiple-choice questions from one benchmark.", "Linear probes at one position in the prompt.",
        "Most follow-up analyses are exploratory and reuse the same test questions.", "Nothing here shows that a model is aware of its own uncertainty, or uses the information a probe can read."].map((t) => el("li", {}, t))),
      el("p", { style: "margin:0" }, "Read the ", link(`${REPO}RESULTS.md`, "full results"), ", the ", link(`${REPO}PROTOCOL.md`, "pilot protocol"), " and the ", link(`${REPO}EXTENSION_PROTOCOL.md`, "protocol for later analyses"), ".")));
}
