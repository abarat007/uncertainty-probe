import { METHODS, TRAINED, GROUPS, makeRows, bySubject, riskiestFirst, flag, flaggedRows, expectedRandom, inGroup, macroAuroc, effect, callsWrong, gameAccuracy, drawQuestion, mean } from "./logic.js";
import { NAMES, MODELS, REPO, pretty, percent, count, signed, el, svg, card, colour, key, chip, table, select, toggle, track, measure, scale, dial, link, info, terms } from "./ui.js";
import { research } from "./research.js";

const NUMERIC_SUBJECTS = ["high_school_chemistry", "high_school_physics", "professional_accounting"];
const GAME_MAX_CHARS = 600, PAGE = 20, HIGH = 0.8;
const main = document.getElementById("main"), narrow = matchMedia("(max-width: 560px)");
let data, summary, model = "qwen", rows = {};
const FILTERS = { subject: "", group: "", outcome: "", methods: "", sort: "probe", text: "", page: 0 };
const game = {}, explore = { ...FILTERS };
let share = 0.2, flagSubject = "", typeSet = "all", baselines = false;

const subjects = () => [["", "All subjects"], ...[...bySubject(rows.qwen).keys()].sort().map((s) => [s, pretty(s)])];

function questionCard(row, reveal, subject = true) {
  const q = data.items[row.i], m = data.models[model], said = m.stated[row.i];
  return [
    el("div", { class: "top" },
      el("div", {}, subject && el("p", { class: "soft small" }, pretty(row.subject)), el("p", { class: "q" }, q.question.trim())),
      dial((said ?? 0) / 100, "g-weighted", said == null ? "–" : `${said}%`, `${MODELS[model]}'s stated confidence`)),
    el("ol", { class: "choices" }, q.choices.map((c, k) => el("li", { class: k === row.chosen ? "chosen" : "" },
      el("span", { class: `chip ${k === row.chosen ? "dark" : ""}` }, "ABCD"[k]), el("span", {}, c),
      el("span", { class: "tags" }, k === row.chosen && el("span", {}, "Model's answer"), reveal && k === q.gold && el("span", {}, "✓ Correct")),
      reveal && el("span", { class: "prob", title: "Answer probability" }, track(m.probs[row.i][k], "max_prob", { bar: true }), el("span", { class: "value small" }, percent(m.probs[row.i][k], 1)))))),
  ];
}
const riskPanel = (row, calls) => [
  ...METHODS.map((s) => measure(key(s), calls ? `${callsWrong(row, s) ? "Wrong" : "Right"} ${callsWrong(row, s) === row.wrong ? "✓" : "✗"}` : `Percentile ${Math.round(100 * row.pct[s])}`,
    [track(row.pct[s], s, { mid: calls ? 0.5 : null }), calls && el("span", { class: "soft small" }, `Risk percentile ${Math.round(100 * row.pct[s])}`)])),
  scale("Safest", calls ? "Calls \"wrong\" past here" : "", "Riskiest"),
  !calls && el("p", { class: "soft small", style: "margin:12px 0 0" }, "Percentiles rank this answer against others in its subject. They are not the chance that it is wrong.")];

/* ---------- 1. Game ---------- */
function gameState() {
  return (game[model] ??= (() => {
    const pool = rows[model].filter((r) => data.items[r.i].question.length <= GAME_MAX_CHARS);
    const g = { pool, seen: new Set(), n: 0, score: { you: 0, probe: 0, max_prob: 0, weighted: 0 }, guess: null };
    g.average = Object.fromEntries(METHODS.map((s) => [s, gameAccuracy(pool, s)]));
    g.row = drawQuestion(pool, g.seen);
    return g;
  })());
}
function play() {
  const g = gameState(), { row } = g, done = g.guess !== null;
  const guess = (wrong) => {
    g.guess = wrong; g.n++; g.seen.add(row.i);
    g.score.you += wrong === row.wrong;
    for (const s of METHODS) g.score[s] += callsWrong(row, s) === row.wrong;
    render(); document.getElementById("next").focus({ preventScroll: true });
    document.getElementById("verdict").scrollIntoView({ block: "nearest" });
  };
  const next = () => { g.guess = null; g.row = drawQuestion(g.pool, g.seen); render(); const ask = document.getElementById("ask"); ask.focus({ preventScroll: true }); ask.scrollIntoView({ block: "nearest" }); };
  const intro = el("div", {},
    el("p", {}, "An activation probe is a small classifier trained to predict whether a language model will answer incorrectly using its internal neural activations. Guess for yourself, then compare."),
    info("How the methods and scores work",
      terms([
        [key("probe"), "A classifier that reads an internal representation before the language model answers."],
        [key("max_prob"), "A score derived from the model's probabilities over the available answer choices. A low top probability means more risk."],
        [key("weighted"), "The expected confidence value calculated from the model's distribution over numerical confidence responses. Low confidence means more risk."],
      ]),
      terms([
        ["Your score", "How often you guessed right in this game."],
        ["Stated confidence", "The number the model gives when asked how likely its answer is to be correct. It is the model's claim, not a measurement."],
        ["Risk percentile", "A risk percentile of 90 means this answer was ranked riskier than approximately 90% of answers in its subject. It is a rank, not the chance that the answer is wrong."],
        ["Decision threshold", "Here each method calls \"wrong\" when the risk percentile is above 50."],
        ["Long-run accuracy", "How often that rule would be right if the game went on forever."],
      ]),
      el("p", {}, "Game accuracy uses balanced sampling and a fixed decision threshold. The research results use AUROC across the complete held-out dataset."),
      el("p", {}, `The game shows equal numbers of right and wrong answers, so guessing scores 50%. It leaves out questions over ${GAME_MAX_CHARS} characters to keep rounds short. The research uses all of them.`)));
  return el("div", { class: "stack" }, intro, el("div", { class: "split" },
    el("div", {},
      card("ask", el("h2", { id: "ask", tabindex: -1 }, "Is the model's answer right or wrong?"), ...questionCard(row, done)),
      el("div", { class: "hang" }, done
        ? el("button", { id: "next", class: "pill go", onclick: next }, "Next question")
        : [el("button", { class: "pill icon", onclick: () => guess(false) }, chip(false), "It's right"), el("button", { class: "pill icon", onclick: () => guess(true) }, chip(true), "It's wrong")])),
    el("div", { class: "stack reveal" },
      done && card("", el("h2", { id: "verdict", role: "status" }, `You guessed ${g.guess === row.wrong ? "correctly" : "incorrectly"}: the model was ${row.wrong ? "wrong" : "right"}.`), ...riskPanel(row, true)),
      card("", dial(g.n ? g.score.you / g.n : 0, "g-ink", [g.n ? `${g.score.you}/${g.n}` : "–", el("small", {}, "correct")], "Your score", true),
        table(["Method", "This game", "Long-run accuracy"], METHODS.map((s) => [key(s), g.n ? `${g.score[s]}/${g.n}` : "–", percent(g.average[s])])),
        el("p", { class: "soft small", style: "margin:16px 0 0" }, "Half of the answers shown are wrong, so guessing scores 50%.")))));
}

/* ---------- 2. Explorer ---------- */
const GROUP_NAMES = { both_correct: "Both models correct", only_qwen_wrong: "Only Qwen incorrect", only_smol_wrong: "Only SmolLM2 incorrect", both_wrong: "Both models incorrect" };
function sideBySide(i) {
  const q = data.items[i];
  return el("div", { class: "compare" }, el("h3", {}, "Both models on this question"),
    el("p", {}, `Correct answer: ${"ABCD"[q.gold]}. ${q.choices[q.gold]}`),
    el("div", { class: "halves" }, Object.keys(MODELS).map((name) => {
      const r = rows[name][i], m = data.models[name];
      return el("section", { class: "side" }, el("h4", {}, MODELS[name]), terms([
        ["Answer", `${"ABCD"[r.chosen]}, ${r.wrong ? "incorrect ✗" : "correct ✓"}`],
        ["Probe risk percentile", String(Math.round(100 * r.pct.probe))],
        ["Probability of its answer", percent(m.probs[i][r.chosen], 1)],
        ["Stated confidence", m.stated[i] == null ? "none" : `${m.stated[i]}%`]]));
    })));
}
function explorer() {
  const set = (k) => (v) => { explore[k] = v; explore.page = 0; render(); };
  const reset = () => { Object.assign(explore, FILTERS); render(); document.getElementById("f-subject").focus(); };
  const results = el("div"), status = el("p", { class: "soft", role: "status" });
  const list = () => {
    const text = explore.text.trim().toLowerCase();
    const high = (r, s) => r.pct[s] > HIGH;
    const found = rows[model].filter((r) =>
      (!explore.subject || r.subject === explore.subject) &&
      (!explore.group || inGroup(rows, r.i, explore.group)) &&
      (!explore.outcome || r.wrong === (explore.outcome === "wrong")) &&
      (!explore.methods || (explore.methods === "probe" ? high(r, "probe") && !high(r, "max_prob") : high(r, "max_prob") && !high(r, "probe"))) &&
      (!text || data.items[r.i].question.toLowerCase().includes(text)))
      .sort((a, b) => b.pct[explore.sort] - a.pct[explore.sort] || riskiestFirst(explore.sort)(a, b));
    const pages = Math.max(1, Math.ceil(found.length / PAGE));
    const go = (d) => () => { explore.page += d; list(); status.scrollIntoView({ block: "start" }); };
    status.textContent = `${count(found.length)} question${found.length === 1 ? "" : "s"}${found.length ? `, ${percent(mean(found.map((r) => +r.wrong)))} answered wrongly` : ""}`;
    if (!found.length) return results.replaceChildren(card("empty", el("p", {}, "No question matches all of these filters."), el("button", { class: "pill", onclick: reset }, "Reset filters")));
    results.replaceChildren(
      ...found.slice(explore.page * PAGE, (explore.page + 1) * PAGE).map((r) => {
        const text = data.items[r.i].question, box = el("details", { ontoggle: () => {
          if (box.open && box.children.length === 1) box.append(el("div", { class: "open" }, ...questionCard(r, true, false), ...riskPanel(r, false), sideBySide(r.i), el("p", { class: "soft small", style: "margin:20px 0 0" }, r.id)));
        } }, el("summary", {}, chip(r.wrong), el("span", {}, text.length > 130 ? `${text.slice(0, 130)}…` : text, el("small", {}, `${r.wrong ? "Wrong" : "Right"} · ${pretty(r.subject)}`))));
        return box;
      }),
      el("div", { class: "row", style: "justify-content:center;margin-top:28px" }, el("button", { class: "pill", disabled: explore.page === 0, onclick: go(-1) }, "Previous"), el("span", {}, `Page ${explore.page + 1} of ${pages}`),
        el("button", { class: "pill", disabled: explore.page + 1 >= pages, onclick: go(1) }, "Next")));
  };
  list();
  return el("div", { class: "stack" },
    card("", el("h2", {}, "Explore questions"),
      el("p", { class: "soft" }, `Open a question to see ${MODELS[model]}'s answer, how risky each method ranked it, and how the other model did.`),
      el("div", { class: "filters" },
      select("f-subject", "Subject", explore.subject, subjects(), set("subject")),
      select("f-group", "Correctness of both models", explore.group, [["", `All questions (${count(data.items.length)})`],
        ...Object.keys(GROUPS).map((g) => [g, `${GROUP_NAMES[g]} (${count(data.items.filter((_, i) => inGroup(rows, i, g)).length)})`])], set("group")),
      select("f-outcome", `${MODELS[model]} was`, explore.outcome, [["", "Right or wrong"], ["right", "Right"], ["wrong", "Wrong"]], set("outcome")),
      select("f-methods", `Ranked risky (top ${percent(1 - HIGH)}) by`, explore.methods, [["", "Any or none"], ["probe", "Probe, not probability"], ["max_prob", "Probability, not probe"]], set("methods")),
      select("f-sort", "Riskiest first by", explore.sort, METHODS.map((s) => [s, NAMES[s]]), set("sort")),
      el("label", { class: "field wide" }, "Search", el("input", { id: "f-text", type: "search", placeholder: "Question text", value: explore.text, oninput: (e) => { explore.text = e.target.value; explore.page = 0; list(); } })),
      el("button", { id: "f-reset", class: "pill", onclick: reset }, "Reset filters"))),
    el("div", {}, status, results));
}

/* ---------- 3. Flagging ---------- */
const DASH = { probe: "none", max_prob: "14 6", weighted: "1 7", output_only: "7 6", combined: "16 6 2 6" }; // so lines differ by more than colour
function flagging() {
  const shown = baselines ? [...METHODS, ...TRAINED] : METHODS;
  const set = rows[model].filter((r) => !flagSubject || r.subject === flagSubject);
  const errors = set.filter((r) => r.wrong).length;
  const W = narrow.matches ? 340 : 900, H = narrow.matches ? 280 : 380, L = 42, R = 12, T = 12, B = 42;
  const x = (v) => L + v * (W - L - R), y = (v) => H - B - v * (H - T - B);
  const grid = [0, 0.25, 0.5, 0.75, 1], steps = Array.from({ length: 51 }, (_, k) => k / 50);
  const cursor = svg("line", { y1: y(0), y2: y(1), stroke: "var(--ink)", "stroke-dasharray": "2 5", "stroke-linecap": "round", "stroke-width": 2 });
  const dots = Object.fromEntries(shown.map((s) => [s, svg("circle", { r: 7, fill: `var(--${s})`, stroke: "var(--card-1)", "stroke-width": 3 })]));
  const chart = svg("svg", { class: "plot", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Share of errors caught against share of answers flagged. The table below gives the values at the slider." },
    ...grid.flatMap((g) => [
      svg("line", { x1: x(0), x2: x(1), y1: y(g), y2: y(g), stroke: "var(--line)" }),
      svg("text", { x: L - 8, y: y(g) + 4, "text-anchor": "end" }, percent(g)),
      svg("text", { x: x(g), y: H - B + 18, "text-anchor": g === 1 ? "end" : "middle" }, percent(g))]),
    svg("text", { x: x(0.5), y: H - 4, "text-anchor": "middle" }, "Answers flagged"),
    svg("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--soft)", "stroke-width": 1.5, "stroke-dasharray": "2 4" }),
    svg("text", { x: x(0.8) + 8, y: y(0.8) + 24 }, "Random"),
    ...[...shown].reverse().map((s) => svg("polyline", { fill: "none", stroke: `var(--${s})`, "stroke-width": 3, "stroke-dasharray": DASH[s], "stroke-linejoin": "round", "stroke-linecap": "round", points: steps.map((v) => `${x(v)},${y(flag(set, s, v).caught / errors)}`).join(" ") })),
    cursor, ...Object.values(dots));
  const big = el("span", { class: "huge" }), bubble = el("output", { for: "share" }), tiles = el("div", { class: `tiles ${baselines ? "six" : ""}` }), numbers = el("div"), overlap = el("p", { role: "status" });
  const slider = el("input", { id: "share", type: "range", min: 0, max: 100, value: Math.round(share * 100), "aria-label": "Share of answers to flag", oninput: (e) => { share = e.target.value / 100; update(); } });
  function update() {
    const res = shown.map((s) => [s, flag(set, s, share)]), flagged = res[0][1].flagged, random = expectedRandom(set, share);
    const at = 100 * share, knob = `calc(${at}% + ${17 - 34 * share}px)`;
    big.textContent = percent(share); slider.value = Math.round(at); slider.style.setProperty("--at", knob);
    slider.setAttribute("aria-valuetext", `${percent(share)}, ${flagged} answers`);
    bubble.textContent = `${count(flagged)} flagged`; bubble.style.left = knob; bubble.style.transform = `translateX(-${at}%)`;
    cursor.setAttribute("x1", x(share)); cursor.setAttribute("x2", x(share));
    for (const [s, r] of res) { dots[s].setAttribute("cx", x(share)); dots[s].setAttribute("cy", y(r.caught / errors)); }
    const tile = (name, caught) => card("tile", name, el("div", { class: "huge" }, count(caught)), el("div", { class: "soft small" }, `errors caught, ${percent(caught / errors)} of all`));
    const row = (name, n) => [name, count(Math.round(n)), percent(n / errors, 1), flagged ? percent(n / flagged, 1) : "–"];
    numbers.replaceChildren(el("p", {}, `${count(flagged)} answers reviewed out of ${count(set.length)}.`), table(["Method", "Errors found", "Recall", "Precision"], [...res.map(([s, r]) => row(key(s), r.caught)), row("Random, expected", random)]));
    const a = new Set(flaggedRows(set, "probe", share).map((r) => r.i)), b = flaggedRows(set, "max_prob", share);
    const both = b.filter((r) => a.has(r.i)), wrong = both.filter((r) => r.wrong).length;
    overlap.replaceChildren(flagged ? `The probe and answer probability each flag ${count(flagged)} answers and share ${count(both.length)} of them. Of the errors, ${wrong} are found by both, ${res[0][1].caught - wrong} only by the probe and ${res[1][1].caught - wrong} only by answer probability.` : "Nothing is flagged yet.");
    tiles.replaceChildren(...res.map(([s, r]) => tile(key(s), r.caught)), tile(el("span", { class: "key", style: "--c:var(--soft);--c2:var(--soft)" }, "Random, expected"), Math.round(random)));
  }
  const move = (e) => { const b = chart.getBoundingClientRect(); share = Math.round(100 * Math.min(1, Math.max(0, ((e.clientX - b.left) * W / b.width - L) / (W - L - R)))) / 100; update(); };
  chart.addEventListener("pointerdown", (e) => { chart.setPointerCapture(e.pointerId); move(e); });
  chart.addEventListener("pointermove", (e) => { if (e.buttons) move(e); });
  update();
  return el("div", { class: "stack" },
    card("", el("div", { class: "top" }, el("div", {}, el("h2", {}, "Flag the riskiest answers. How many errors are caught?"),
      el("p", { class: "soft" }, `${MODELS[model]} got ${errors} of ${count(set.length)} wrong. The same share is flagged in every subject.`),
      el("p", { class: "soft" }, "Flagged answers are assumed to be checked perfectly by a reviewer.")), big),
      el("div", { class: "slide" }, slider, bubble),
      el("div", { class: "row spread" }, el("div", { class: "short" }, select("flag-subject", "Subject", flagSubject, subjects(), (v) => { flagSubject = v; render(); })),
        el("button", { id: "baselines", class: "pill", "aria-pressed": String(baselines), onclick: () => { baselines = !baselines; render(); } }, el("span", { class: "box", "aria-hidden": "true" }, baselines ? "✓" : ""), "Show trained baselines"))),
    tiles,
    card("", el("h2", {}, "Share of errors caught"),
      el("p", { class: "legend" }, shown.map((s) => el("span", {}, svg("svg", { viewBox: "0 0 36 8", "aria-hidden": "true" }, svg("line", { x1: 2, x2: 34, y1: 4, y2: 4, stroke: `var(--${s})`, "stroke-width": 3, "stroke-linecap": "round", "stroke-dasharray": DASH[s] })), NAMES[s])), el("span", {}, svg("svg", { viewBox: "0 0 36 8", "aria-hidden": "true" }, svg("line", { x1: 2, x2: 34, y1: 4, y2: 4, stroke: "var(--soft)", "stroke-width": 1.5, "stroke-dasharray": "2 4" })), "Random, expected")),
      chart),
    card("", el("h2", {}, "Numbers at this setting"), numbers,
      el("p", { class: "soft small", style: "margin:16px 0 0" }, "Every method reviews the same number of answers. Recall is the share of all errors that were found. Precision is the share of flagged answers that were errors. The random row is a calculated average, not a measured method."),
      baselines && el("p", { class: "soft small" }, "The output-only classifier is trained on the model's answer scores. The combined classifier adds the probe's score to them.")),
    info("Do the probe and answer probability flag the same answers?", overlap, el("p", { class: "soft small" }, "Methods with similar totals can choose quite different answers. That does not mean combining them must help, and the combined classifier shows no clear gain. This comparison is exploratory.")));
}
/* ---------- 4. Question types ---------- */
function types() {
  const all = rows[model], isNum = (r) => r.numeric;
  const set = { all, without: all.filter((r) => !r.numeric), only: all.filter((r) => r.numeric && NUMERIC_SUBJECTS.includes(r.subject)) }[typeSet];
  const shares = (s, k) => { const g = all.filter((r) => r.chosen === k); return percent(g.filter((r) => r.pct[s] > HIGH).length / g.length); };
  const gap = (name, s, value, unit) => { const v = effect(all, isNum, value); return measure(name, `${signed(100 * v)} ${unit}`, track(v, s, { min: -0.5, max: 0.5, mid: 0, from: 0 })); };
  const total = all.filter(isNum).length, change = summary?.digits_to_words[model];
  return el("div", { class: "stack" },
    el("p", {}, "A question has ", el("strong", {}, "numeric choices"), " when at least three of its four options begin with a number. This describes how the options look. It does not mean that arithmetic is needed."),
    card("reveal", el("h2", {}, "How well does each method rank errors?"),
      toggle("types", "Questions to include", [["all", "All questions"], ["without", "Without numeric choices"], ["only", "Numeric choices only"]], typeSet, (v) => { typeSet = v; render(); }),
      el("div", { style: "margin-top:28px" }, METHODS.map((s) => { const a = macroAuroc(set, s); return measure(key(s), a.toFixed(3), track(a, s, { mid: 0.5, from: 0.5 })); }),
        scale("0", "0.5 = chance", "1 = perfect")),
      el("p", { class: "soft small", style: "margin:20px 0 0" }, `Macro AUROC. ${count(set.length)} questions, ${percent(mean(set.map((r) => +r.wrong)))} answered wrongly.${typeSet === "only" ? ` These are the numeric questions from chemistry, physics and accounting, out of ${all.filter(isNum).length} in total. The other subjects have too few right or wrong answers for this score, but their questions still count everywhere else.` : ""}`)),
    el("div", { class: "halves" },
      card("", el("h2", {}, "Numeric vs other answer choices"),
        el("p", { class: "soft small" }, `All ${total} numeric questions, compared with other questions in the same subject.`),
        gap("Actual error rate", null, (r) => +r.wrong, "points"),
        ...["probe", "max_prob"].map((s) => gap(key(s), s, (r) => r.pct[s], "in risk rank")), scale("Lower", "Same", "Higher")),
      card("", el("h2", {}, "By the letter the model chose"),
        table(["", "A", "B", "C", "D"], [
          ["Actual error rate", ...[0, 1, 2, 3].map((k) => percent(mean(all.filter((r) => r.chosen === k).map((r) => +r.wrong))))],
          ...["probe", "max_prob"].map((s) => [key(s), ...[0, 1, 2, 3].map((k) => shares(s, k))])]),
        el("p", { class: "soft small", style: "margin:16px 0 0" }, `Method rows show how often an answer ranks in the riskiest ${percent(1 - HIGH)} of its subject.`))),
    change && card("", el("h2", {}, "Do the digits themselves raise the risk?"),
      el("p", {}, `A separate experiment used ${summary.sizes.fresh_questions} fresh questions whose options were all whole numbers. Each was asked three ways: with digits, with the numbers written as words, and with the digit options in reverse order.`),
      table([`${MODELS[model]}, compared with digits`, "Change in mean probe risk", "Answer changed"], [["Numbers as words", "words"], ["Reversed order", "reversed"]].map(([name, k]) => {
        const c = change[k].risk_change; return [name, `${signed(c.value, 3)} [${signed(c.lower, 3)}, ${signed(c.upper, 3)}]`, percent(change[k].answer_changed)]; })),
      el("p", { style: "margin:16px 0 12px" }, model === "qwen"
        ? "Writing numbers as words did not lower the risk given by Qwen's probe, so digit characters in the options are probably not the main cause."
        : "Writing numbers as words lowered the risk given by SmolLM2's probe slightly. Reversing the options moved it about as far the other way."),
      el("p", { class: "soft small" }, "Risk runs from 0 to 1. Brackets show 95% intervals. Words also change how the text is split into tokens and how long it is, so this is not a perfectly clean test."),
      el("p", {}, "Later tests traced the high risk to how often the mathematics questions in the probe's training set were answered wrongly: ", el("a", { href: "#research", onclick: () => { goTo = "ablation"; } }, "see the mathematics result"), ".")),
    el("p", { class: "soft small" }, "The numeric and letter patterns were found after the results were known."));
}

const VIEWS = { research: () => research(summary), play, explore: explorer, flag: flagging, types };
const failed = (what) => card("", el("p", { role: "alert" }, `${what} could not be loaded. Try refreshing the page.`), el("p", {}, "The same results are ", link(`${REPO}RESULTS.md`, "on GitHub"), "."));
let goTo = null, dataFailed = false, summaryFailed = false;
function render() {
  const view = Object.hasOwn(VIEWS, location.hash.slice(1)) ? location.hash.slice(1) : "research", focused = document.activeElement?.id;
  document.body.dataset.view = view;
  document.getElementById("intro").hidden = view !== "research";
  document.getElementById("models").hidden = view === "research"; // that page always shows both models
  for (const a of document.querySelectorAll("nav a")) a.hash === `#${view}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  for (const b of document.querySelectorAll("[data-model]")) b.setAttribute("aria-pressed", String(b.dataset.model === model));
  const ready = view === "research" ? summary : data, broken = view === "research" ? summaryFailed : dataFailed;
  main.setAttribute("aria-busy", String(!ready && !broken));
  main.replaceChildren(ready ? VIEWS[view]() : broken ? failed(view === "research" ? "The research summary" : "The questions") : el("p", { role: "status" }, "Loading…"));
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
}
async function load(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}
addEventListener("hashchange", () => {
  render(); scrollTo(0, 0);
  const target = goTo && document.getElementById(goTo); goTo = null;
  if (target) { target.focus({ preventScroll: true }); target.scrollIntoView(); }
});
narrow.addEventListener("change", render);
for (const b of document.querySelectorAll("[data-model]")) b.addEventListener("click", () => { model = b.dataset.model; explore.page = 0; render(); });
render();
// The two files load separately, so the research page works even if the questions do not arrive.
load("research_summary.json").then((s) => { summary = s; }, (err) => { console.error(err); summaryFailed = true; }).then(render);
load("data.json").then((d) => { for (const m of Object.keys(MODELS)) rows[m] = makeRows(d, m); data = d; }).catch((err) => { console.error(err); dataFailed = true; }).then(render);
