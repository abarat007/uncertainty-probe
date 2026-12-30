import { METHODS, makeRows, bySubject, riskiestFirst, flag, macroAuroc, effect, callsWrong, gameAccuracy, drawQuestion, mean } from "./logic.js";

const NAMES = { probe: "Activation probe", max_prob: "Answer probability", weighted: "Weighted confidence" };
const MODELS = { qwen: "Qwen", smol: "SmolLM2" };
const NUMERIC_SUBJECTS = ["high_school_chemistry", "high_school_physics", "professional_accounting"];
const GAME_MAX_CHARS = 600, PAGE = 20, HIGH = 0.8;
const main = document.getElementById("main"), picker = document.getElementById("model");
const pretty = (s) => (s[0].toUpperCase() + s.slice(1)).replaceAll("_", " ");
const percent = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
let data, rows = {};
const game = {}, explore = { subject: "", outcome: "", methods: "", sort: "probe", text: "", page: 0 };
let share = 0.2, flagSubject = "", typeSet = "all";

// el("p", {class: "x"}, "text", child): all page text goes through here, so question text is never parsed as HTML.
function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat().filter((k) => k != null && k !== false));
  return node;
}
function svg(tag, props = {}, ...kids) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) node.setAttribute(k, v);
  node.append(...kids);
  return node;
}
const key = (m) => el("span", { class: "key", style: `--c:var(--${m})` }, NAMES[m]);
const meter = (x, color) => el("span", { class: "meter", "aria-hidden": "true" }, el("i", { style: `width:${100 * x}%;${color ? `--c:var(--${color})` : ""}` }));
const table = (head, body) => el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col" }, h)))),
  el("tbody", {}, body.map((r) => el("tr", {}, r.map((c) => el("td", {}, c)))))));
const select = (label, value, options, onchange) => el("label", {}, `${label} `, el("select", { onchange: (e) => onchange(e.target.value) },
  options.map(([v, t]) => el("option", { value: v, selected: v === value }, t))));
const toggle = (options, value, pick) => el("div", { class: "row" }, options.map(([v, t]) => el("button", { "aria-pressed": String(v === value), onclick: () => pick(v) }, t)));
const subjects = () => [["", "All subjects"], ...[...bySubject(rows.qwen).keys()].sort().map((s) => [s, pretty(s)])];

function questionCard(row, reveal) {
  const q = data.items[row.i], m = data.models[picker.value];
  return [
    el("p", { class: "q" }, q.question),
    el("ol", { class: "choices" }, q.choices.map((c, k) => el("li", { class: k === row.chosen ? "chosen" : "" },
      `${"ABCD"[k]}. ${c}`,
      k === row.chosen && el("span", { class: "tag" }, "Model's answer"),
      reveal && k === q.gold && el("span", { class: "tag" }, "✓ Correct answer"),
      reveal && el("div", { class: "soft" }, meter(m.probs[row.i][k]), percent(m.probs[row.i][k], 1))))),
    el("p", {}, `Asked how confident it was, ${MODELS[picker.value]} said `, el("strong", {}, m.stated[row.i] == null ? "nothing usable" : `${m.stated[row.i]}%`), "."),
  ];
}
const riskTable = (row, calls) => table(["Method", "Risk rank within subject", ...(calls ? ["Its call"] : [])], METHODS.map((s) => [
  key(s), [meter(row.pct[s], s), percent(row.pct[s])],
  ...(calls ? [`${callsWrong(row, s) ? "Wrong" : "Right"} ${callsWrong(row, s) === row.wrong ? "✓" : "✗"}`] : [])]));

/* ---------- 1. Game ---------- */
function gameState() {
  return (game[picker.value] ??= (() => {
    const pool = rows[picker.value].filter((r) => data.items[r.i].question.length <= GAME_MAX_CHARS);
    const g = { pool, seen: new Set(), n: 0, score: { you: 0, probe: 0, max_prob: 0, weighted: 0 }, guess: null };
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
    render(); document.getElementById("next").focus();
  };
  return [
    el("h2", {}, "Is the model's answer right or wrong?"),
    el("p", { class: "soft" }, pretty(row.subject)),
    ...questionCard(row, done),
    done
      ? el("div", {}, el("p", { class: "verdict" }, `The model was ${row.wrong ? "wrong" : "right"}. You were ${g.guess === row.wrong ? "correct" : "not"}.`),
          riskTable(row, true),
          el("button", { id: "next", onclick: () => { g.guess = null; g.row = drawQuestion(g.pool, g.seen); render(); scrollTo(0, 0); } }, "Next question"))
      : el("div", { class: "row" }, el("button", { onclick: () => guess(false) }, "It's right"), el("button", { onclick: () => guess(true) }, "It's wrong")),
    el("h2", {}, "Score"),
    table(["", `After ${g.n} question${g.n === 1 ? "" : "s"}`, "Long-run average"], [
      ["You", g.n ? `${g.score.you} / ${g.n}` : "–", "–"],
      ...METHODS.map((s) => [key(s), g.n ? `${g.score[s]} / ${g.n}` : "–", percent(gameAccuracy(g.pool, s))])]),
    el("p", { class: "soft" }, `Half the questions shown are ones the model got wrong, so guessing scores 50%. Each method calls "wrong" when an answer is in the riskier half of its subject. Questions over ${GAME_MAX_CHARS} characters are left out.`),
  ];
}

/* ---------- 2. Explorer ---------- */
function explorer() {
  const set = (k) => (v) => { explore[k] = v; explore.page = 0; render(); };
  const results = el("div");
  const list = () => {
    const text = explore.text.trim().toLowerCase();
    const high = (r, s) => r.pct[s] > HIGH;
    const found = rows[picker.value].filter((r) =>
      (!explore.subject || r.subject === explore.subject) &&
      (!explore.outcome || r.wrong === (explore.outcome === "wrong")) &&
      (!explore.methods || (explore.methods === "probe" ? high(r, "probe") && !high(r, "max_prob") : high(r, "max_prob") && !high(r, "probe"))) &&
      (!text || data.items[r.i].question.toLowerCase().includes(text)))
      .sort((a, b) => b.pct[explore.sort] - a.pct[explore.sort] || riskiestFirst(explore.sort)(a, b));
    const pages = Math.max(1, Math.ceil(found.length / PAGE));
    const go = (d) => () => { explore.page += d; list(); };
    results.replaceChildren(
      el("p", { class: "soft" }, `${found.length.toLocaleString("en")} questions${found.length ? `, ${percent(mean(found.map((r) => +r.wrong)))} answered wrongly` : ""}`),
      ...found.slice(explore.page * PAGE, (explore.page + 1) * PAGE).map((r) => {
        const text = data.items[r.i].question, box = el("details", { ontoggle: () => {
          if (box.open && box.children.length === 1) box.append(...questionCard(r, true), riskTable(r, false), el("p", { class: "soft" }, r.id));
        } }, el("summary", {}, el("strong", {}, r.wrong ? "✗ Wrong " : "✓ Right "), text.length > 130 ? `${text.slice(0, 130)}…` : text, el("span", { class: "soft" }, ` · ${pretty(r.subject)}`)));
        return box;
      }),
      el("p", { class: "row" }, el("button", { disabled: explore.page === 0, onclick: go(-1) }, "Previous"), `Page ${explore.page + 1} of ${pages}`,
        el("button", { disabled: explore.page + 1 >= pages, onclick: go(1) }, "Next")));
  };
  list();
  return [
    el("h2", {}, "Explore questions"),
    el("div", { class: "row" },
      select("Subject", explore.subject, subjects(), set("subject")),
      select("Model was", explore.outcome, [["", "Right or wrong"], ["right", "Right"], ["wrong", "Wrong"]], set("outcome")),
      select("Show", explore.methods, [["", "All"], ["probe", "Only the probe ranks it risky"], ["max_prob", "Only answer probability ranks it risky"]], set("methods")),
      select("Riskiest first by", explore.sort, METHODS.map((s) => [s, NAMES[s]]), set("sort")),
      el("input", { type: "search", placeholder: "Search question text", "aria-label": "Search question text", value: explore.text, oninput: (e) => { explore.text = e.target.value; explore.page = 0; list(); } })),
    el("p", { class: "soft" }, `"Risky" means the top ${percent(1 - HIGH)} of a subject.`),
    results,
  ];
}

/* ---------- 3. Flagging ---------- */
function flagging() {
  const set = rows[picker.value].filter((r) => !flagSubject || r.subject === flagSubject);
  const errors = set.filter((r) => r.wrong).length;
  const W = 640, H = 340, L = 44, R = 12, T = 12, B = 40;
  const x = (v) => L + v * (W - L - R), y = (v) => H - B - v * (H - T - B);
  const grid = [0, 0.25, 0.5, 0.75, 1];
  const steps = Array.from({ length: 51 }, (_, k) => k / 50);
  const cursor = svg("line", { y1: y(0), y2: y(1), stroke: "var(--soft)", "stroke-dasharray": "3 3" });
  const dots = Object.fromEntries(METHODS.map((s) => [s, svg("circle", { r: 5, fill: `var(--${s})`, stroke: "var(--bg)", "stroke-width": 2 })]));
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Share of errors caught against share of answers flagged. Values are in the table below." },
    ...grid.flatMap((g) => [
      svg("line", { x1: x(0), x2: x(1), y1: y(g), y2: y(g), stroke: "var(--line)" }),
      svg("text", { x: L - 6, y: y(g) + 4, "text-anchor": "end" }, percent(g)),
      svg("text", { x: x(g), y: H - B + 16, "text-anchor": g === 1 ? "end" : "middle" }, percent(g))]),
    svg("text", { x: x(0.5), y: H - 4, "text-anchor": "middle" }, "Answers flagged (lines show errors caught)"),
    svg("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--soft)", "stroke-width": 1 }),
    svg("text", { x: x(0.8), y: y(0.8) + 22 }, "Random"),
    ...METHODS.map((s) => svg("polyline", { fill: "none", stroke: `var(--${s})`, "stroke-width": 2, points: steps.map((v) => `${x(v)},${y(flag(set, s, v).caught / errors)}`).join(" ") })),
    cursor, ...Object.values(dots));
  const label = el("strong"), out = el("div");
  const slider = el("input", { type: "range", min: 0, max: 100, value: Math.round(share * 100), "aria-label": "Share of answers to flag", oninput: (e) => { share = e.target.value / 100; update(); } });
  function update() {
    label.textContent = percent(share); slider.value = Math.round(share * 100);
    cursor.setAttribute("x1", x(share)); cursor.setAttribute("x2", x(share));
    const res = METHODS.map((s) => [s, flag(set, s, share)]);
    for (const [s, r] of res) { dots[s].setAttribute("cx", x(share)); dots[s].setAttribute("cy", y(r.caught / errors)); }
    out.replaceChildren(table(["Method", "Answers flagged", "Errors caught", "Share of all errors"], [
      ...res.map(([s, r]) => [key(s), r.flagged, r.caught, percent(r.caught / errors)]),
      ["Random (expected)", res[0][1].flagged, Math.round(meanRandom(set, share)), percent(meanRandom(set, share) / errors)]]));
  }
  const move = (e) => { const b = chart.getBoundingClientRect(); share = Math.round(100 * Math.min(1, Math.max(0, ((e.clientX - b.left) * W / b.width - L) / (W - L - R)))) / 100; update(); };
  chart.addEventListener("pointermove", move); chart.addEventListener("pointerdown", move);
  update();
  return [
    el("h2", {}, "Flag the riskiest answers. How many errors are caught?"),
    el("div", { class: "row" }, select("Subject", flagSubject, subjects(), (v) => { flagSubject = v; render(); })),
    el("p", {}, "Flag ", label, ` of answers in each subject. ${MODELS[picker.value]} got ${errors} of ${set.length.toLocaleString("en")} wrong.`),
    slider, chart, out,
  ];
}
function meanRandom(set, s) {
  let total = 0;
  for (const g of bySubject(set).values()) total += Math.round(s * g.length) * mean(g.map((r) => +r.wrong));
  return total;
}

/* ---------- 4. Question types ---------- */
function types() {
  const all = rows[picker.value], isNum = (r) => r.numeric;
  const set = { all, without: all.filter((r) => !r.numeric), only: all.filter((r) => r.numeric && NUMERIC_SUBJECTS.includes(r.subject)) }[typeSet];
  const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(0)}`;
  const shares = (s, k) => { const g = all.filter((r) => r.chosen === k); return percent(g.filter((r) => r.pct[s] > HIGH).length / g.length); };
  return [
    el("h2", {}, "How well does each method rank errors?"),
    toggle([["all", "All questions"], ["without", "Without calculations"], ["only", "Calculations only"]], typeSet, (v) => { typeSet = v; render(); }),
    table(["Method", "Macro AUROC (0.5 = chance)"], METHODS.map((s) => { const a = macroAuroc(set, s); return [key(s), [meter(a, s), a.toFixed(3)]]; })),
    el("p", { class: "soft" }, `${set.length.toLocaleString("en")} questions, ${percent(mean(set.map((r) => +r.wrong)))} answered wrongly.${typeSet === "only" ? " Chemistry, physics and accounting only; a small sample, so expect noise." : ""}`),
    el("h2", {}, "Calculation questions compared with others in the same subject"),
    table(["", "Difference"], [
      ["Actual error rate", `${signed(effect(all, isNum, (r) => +r.wrong))} percentage points`],
      ...["probe", "max_prob"].map((s) => [key(s), `${signed(effect(all, isNum, (r) => r.pct[s]))} points in risk rank`])]),
    el("h2", {}, "By the letter the model chose"),
    table(["", "A", "B", "C", "D"], [
      ["Error rate", ...[0, 1, 2, 3].map((k) => percent(mean(all.filter((r) => r.chosen === k).map((r) => +r.wrong))))],
      ...["probe", "max_prob"].map((s) => [key(s), ...[0, 1, 2, 3].map((k) => shares(s, k))])]),
    el("p", { class: "soft" }, `Method rows show how often an answer ranks in the riskiest ${percent(1 - HIGH)} of its subject. These patterns were found after the results were known.`),
  ];
}

const VIEWS = { play, explore: explorer, flag: flagging, types };
function render() {
  const view = VIEWS[location.hash.slice(1)] ? location.hash.slice(1) : "play";
  for (const a of document.querySelectorAll("nav a")) a.hash === `#${view}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  main.replaceChildren(...VIEWS[view]());
}
try {
  const res = await fetch("data.json");
  if (!res.ok) throw new Error(`data.json: HTTP ${res.status}`);
  data = await res.json();
  for (const m of Object.keys(MODELS)) rows[m] = makeRows(data, m);
  addEventListener("hashchange", render); picker.addEventListener("change", () => { explore.page = 0; render(); });
  render();
} catch (err) {
  console.error(err);
  main.replaceChildren(el("p", {}, "The results could not be loaded. Try refreshing the page."));
}
