import { METHODS, makeRows, bySubject, riskiestFirst, flag, macroAuroc, effect, callsWrong, gameAccuracy, drawQuestion, mean } from "./logic.js";

const NAMES = { probe: "Activation probe", max_prob: "Answer probability", weighted: "Weighted confidence" };
const MODELS = { qwen: "Qwen", smol: "SmolLM2" };
const NUMERIC_SUBJECTS = ["high_school_chemistry", "high_school_physics", "professional_accounting"];
const GAME_MAX_CHARS = 600, PAGE = 20, HIGH = 0.8;
const main = document.getElementById("main"), narrow = matchMedia("(max-width: 560px)");
const pretty = (s) => (s[0].toUpperCase() + s.slice(1)).replaceAll("_", " ");
const percent = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const count = (n) => n.toLocaleString("en");
let data, model = "qwen", rows = {};
const game = {}, explore = { subject: "", outcome: "", methods: "", sort: "probe", text: "", page: 0 };
let share = 0.2, flagSubject = "", typeSet = "all";

// All page text goes through here, so question text is never parsed as HTML.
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
const card = (cls, ...kids) => el("section", { class: `card ${cls}` }, ...kids);
const colour = (m) => (m ? `--c:var(--${m});--c2:var(--${m}-2);` : "--c:var(--ink);--c2:var(--soft);");
const key = (m) => el("span", { class: "key", style: colour(m) }, NAMES[m]);
const chip = (wrong) => el("span", { class: `chip ${wrong ? "dark" : ""}`, "aria-hidden": "true" }, wrong ? "✗" : "✓");
const table = (head, body) => el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col" }, h)))),
  el("tbody", {}, body.map((r) => el("tr", {}, r.map((c, k) => (k ? el("td", {}, c) : el("th", { scope: "row" }, c))))))));
const select = (id, label, value, options, onchange) => el("label", { class: "field" }, label, el("select", { id, onchange: (e) => onchange(e.target.value) },
  options.map(([v, t]) => el("option", { value: v, selected: v === value }, t))));
const toggle = (id, label, options, value, pick) => el("div", { class: "switch", role: "group", "aria-label": label },
  options.map(([v, t]) => el("button", { id: `${id}-${v}`, "aria-pressed": String(v === value), onclick: () => pick(v) }, t)));
const subjects = () => [["", "All subjects"], ...[...bySubject(rows.qwen).keys()].sort().map((s) => [s, pretty(s)])];

// A dot on a scale from min to max. `mid` draws a reference tick; the fill runs from `from` to the dot.
function track(value, method, { min = 0, max = 1, mid = null, from = min, bar = false } = {}) {
  const at = (v) => 100 * Math.min(1, Math.max(0, (v - min) / (max - min))), a = at(from), b = at(value);
  return el("span", { class: `track ${bar ? "bar" : ""}`, "aria-hidden": "true", style: `${colour(method)}--from:${a}%` },
    el("i", { style: `left:${Math.min(a, b)}%;width:${Math.abs(b - a)}%` }), mid !== null && el("u", { style: `left:${at(mid)}%` }), !bar && el("b", { style: `left:${b}%` }));
}
const measure = (name, value, line) => el("div", { class: "measure" }, el("div", { class: "head" }, name, el("span", { class: "value" }, value)), line);
const scale = (...labels) => el("div", { class: "scale", "aria-hidden": "true" }, labels.map((t) => el("span", {}, t)));
function dial(value, gradient, face, caption, big) {
  const ring = (cls, extra) => svg("circle", { class: cls, cx: 50, cy: 50, r: 45, pathLength: 100, ...extra });
  return el("figure", { class: `dial ${big ? "big" : ""}` },
    svg("svg", { viewBox: "0 0 100 100", "aria-hidden": "true" }, ring("bed", {}), ...(value > 0 ? [ring("arc", { stroke: `url(#${gradient})`, "stroke-dasharray": `${100 * value} 100` })] : [])),
    el("div", { class: "face" }, face), el("figcaption", {}, caption));
}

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
  ...METHODS.map((s) => measure(key(s), calls ? `${callsWrong(row, s) ? "Wrong" : "Right"} ${callsWrong(row, s) === row.wrong ? "✓" : "✗"}` : percent(row.pct[s]),
    [track(row.pct[s], s, { mid: calls ? 0.5 : null }), calls && el("span", { class: "soft small" }, `Risk percentile ${Math.round(100 * row.pct[s])}`)])),
  scale("Safest", calls ? "Calls \"wrong\" past here" : "", "Riskiest")];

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
  return el("div", { class: "split" },
    el("div", {},
      card("ask", el("h2", { id: "ask", tabindex: -1 }, "Is the model's answer right or wrong?"), ...questionCard(row, done)),
      el("div", { class: "hang" }, done
        ? el("button", { id: "next", class: "pill go", onclick: next }, "Next question")
        : [el("button", { class: "pill icon", onclick: () => guess(false) }, chip(false), "It's right"), el("button", { class: "pill icon", onclick: () => guess(true) }, chip(true), "It's wrong")])),
    el("div", { class: "stack reveal" },
      done && card("", el("h2", { id: "verdict", role: "status" }, `You guessed ${g.guess === row.wrong ? "correctly" : "incorrectly"}: the model was ${row.wrong ? "wrong" : "right"}.`), ...riskPanel(row, true)),
      card("", dial(g.n ? g.score.you / g.n : 0, "g-ink", [g.n ? `${g.score.you}/${g.n}` : "–", el("small", {}, "correct")], "Your score", true),
        table(["", "This game", "Long run"], METHODS.map((s) => [key(s), g.n ? `${g.score[s]}/${g.n}` : "–", percent(g.average[s])])),
        el("p", { class: "soft small", style: "margin:16px 0 0" }, `Half the questions shown are ones the model got wrong, so guessing scores 50%. Each method calls "wrong" in the riskier half of a subject. Questions over ${GAME_MAX_CHARS} characters are left out.`))));
}

/* ---------- 2. Explorer ---------- */
function explorer() {
  const set = (k) => (v) => { explore[k] = v; explore.page = 0; render(); };
  const results = el("div"), status = el("p", { class: "soft", role: "status" });
  const list = () => {
    const text = explore.text.trim().toLowerCase();
    const high = (r, s) => r.pct[s] > HIGH;
    const found = rows[model].filter((r) =>
      (!explore.subject || r.subject === explore.subject) &&
      (!explore.outcome || r.wrong === (explore.outcome === "wrong")) &&
      (!explore.methods || (explore.methods === "probe" ? high(r, "probe") && !high(r, "max_prob") : high(r, "max_prob") && !high(r, "probe"))) &&
      (!text || data.items[r.i].question.toLowerCase().includes(text)))
      .sort((a, b) => b.pct[explore.sort] - a.pct[explore.sort] || riskiestFirst(explore.sort)(a, b));
    const pages = Math.max(1, Math.ceil(found.length / PAGE));
    const go = (d) => () => { explore.page += d; list(); status.scrollIntoView({ block: "start" }); };
    status.textContent = `${count(found.length)} question${found.length === 1 ? "" : "s"}${found.length ? `, ${percent(mean(found.map((r) => +r.wrong)))} answered wrongly` : ""}`;
    results.replaceChildren(
      ...found.slice(explore.page * PAGE, (explore.page + 1) * PAGE).map((r) => {
        const text = data.items[r.i].question, box = el("details", { ontoggle: () => {
          if (box.open && box.children.length === 1) box.append(el("div", { class: "open" }, ...questionCard(r, true, false), ...riskPanel(r, false), el("p", { class: "soft small", style: "margin:20px 0 0" }, r.id)));
        } }, el("summary", {}, chip(r.wrong), el("span", {}, text.length > 130 ? `${text.slice(0, 130)}…` : text, el("small", {}, `${r.wrong ? "Wrong" : "Right"} · ${pretty(r.subject)}`))));
        return box;
      }),
      el("div", { class: "row", style: "justify-content:center;margin-top:28px" }, el("button", { class: "pill", disabled: explore.page === 0, onclick: go(-1) }, "Previous"), el("span", {}, `Page ${explore.page + 1} of ${pages}`),
        el("button", { class: "pill", disabled: explore.page + 1 >= pages, onclick: go(1) }, "Next")));
  };
  list();
  return el("div", { class: "stack" },
    card("", el("h2", {}, "Explore questions"), el("div", { class: "filters" },
      select("f-subject", "Subject", explore.subject, subjects(), set("subject")),
      select("f-outcome", "Model was", explore.outcome, [["", "Right or wrong"], ["right", "Right"], ["wrong", "Wrong"]], set("outcome")),
      select("f-methods", `Ranked risky (top ${percent(1 - HIGH)}) by`, explore.methods, [["", "Any or none"], ["probe", "Probe, not probability"], ["max_prob", "Probability, not probe"]], set("methods")),
      select("f-sort", "Riskiest first by", explore.sort, METHODS.map((s) => [s, NAMES[s]]), set("sort")),
      el("label", { class: "field wide" }, "Search", el("input", { id: "f-text", type: "search", placeholder: "Question text", value: explore.text, oninput: (e) => { explore.text = e.target.value; explore.page = 0; list(); } })))),
    el("div", {}, status, results));
}

/* ---------- 3. Flagging ---------- */
function flagging() {
  const set = rows[model].filter((r) => !flagSubject || r.subject === flagSubject);
  const errors = set.filter((r) => r.wrong).length;
  const W = narrow.matches ? 340 : 900, H = narrow.matches ? 280 : 380, L = 42, R = 12, T = 12, B = 42;
  const x = (v) => L + v * (W - L - R), y = (v) => H - B - v * (H - T - B);
  const grid = [0, 0.25, 0.5, 0.75, 1], steps = Array.from({ length: 51 }, (_, k) => k / 50);
  const cursor = svg("line", { y1: y(0), y2: y(1), stroke: "var(--ink)", "stroke-dasharray": "2 5", "stroke-linecap": "round", "stroke-width": 2 });
  const dots = Object.fromEntries(METHODS.map((s) => [s, svg("circle", { r: 7, fill: `var(--${s})`, stroke: "var(--card-1)", "stroke-width": 3 })]));
  const chart = svg("svg", { class: "plot", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Share of errors caught against share of answers flagged. Values at the slider are listed above." },
    ...grid.flatMap((g) => [
      svg("line", { x1: x(0), x2: x(1), y1: y(g), y2: y(g), stroke: "var(--line)" }),
      svg("text", { x: L - 8, y: y(g) + 4, "text-anchor": "end" }, percent(g)),
      svg("text", { x: x(g), y: H - B + 18, "text-anchor": g === 1 ? "end" : "middle" }, percent(g))]),
    svg("text", { x: x(0.5), y: H - 4, "text-anchor": "middle" }, "Answers flagged"),
    svg("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--soft)", "stroke-width": 1.5 }),
    svg("text", { x: x(0.8) + 8, y: y(0.8) + 24 }, "Random"),
    ...["weighted", "max_prob", "probe"].map((s) => svg("polyline", { fill: "none", stroke: `var(--${s})`, "stroke-width": 3, "stroke-linejoin": "round", "stroke-linecap": "round", points: steps.map((v) => `${x(v)},${y(flag(set, s, v).caught / errors)}`).join(" ") })),
    cursor, ...Object.values(dots));
  const big = el("span", { class: "huge" }), bubble = el("output", { for: "share" }), tiles = el("div", { class: "tiles" });
  const slider = el("input", { id: "share", type: "range", min: 0, max: 100, value: Math.round(share * 100), "aria-label": "Share of answers to flag", oninput: (e) => { share = e.target.value / 100; update(); } });
  function update() {
    const res = METHODS.map((s) => [s, flag(set, s, share)]), flagged = res[0][1].flagged, random = expectedRandom(set, share);
    const at = 100 * share, knob = `calc(${at}% + ${17 - 34 * share}px)`;
    big.textContent = percent(share); slider.value = Math.round(at); slider.style.setProperty("--at", knob);
    slider.setAttribute("aria-valuetext", `${percent(share)}, ${flagged} answers`);
    bubble.textContent = `${count(flagged)} flagged`; bubble.style.left = knob; bubble.style.transform = `translateX(-${at}%)`;
    cursor.setAttribute("x1", x(share)); cursor.setAttribute("x2", x(share));
    for (const [s, r] of res) { dots[s].setAttribute("cx", x(share)); dots[s].setAttribute("cy", y(r.caught / errors)); }
    const tile = (name, caught) => card("tile", name, el("div", { class: "huge" }, count(caught)), el("div", { class: "soft small" }, `errors caught, ${percent(caught / errors)} of all`));
    tiles.replaceChildren(...res.map(([s, r]) => tile(key(s), r.caught)), tile(el("span", { class: "key", style: "--c:var(--soft);--c2:var(--soft)" }, "Random, expected"), Math.round(random)));
  }
  const move = (e) => { const b = chart.getBoundingClientRect(); share = Math.round(100 * Math.min(1, Math.max(0, ((e.clientX - b.left) * W / b.width - L) / (W - L - R)))) / 100; update(); };
  chart.addEventListener("pointerdown", (e) => { chart.setPointerCapture(e.pointerId); move(e); });
  chart.addEventListener("pointermove", (e) => { if (e.buttons) move(e); });
  update();
  return el("div", { class: "stack" },
    card("", el("div", { class: "top" }, el("div", {}, el("h2", {}, "Flag the riskiest answers. How many errors are caught?"),
      el("p", { class: "soft" }, `${MODELS[model]} got ${errors} of ${count(set.length)} wrong. The same share is flagged in every subject.`)), big),
      el("div", { class: "slide" }, slider, bubble),
      el("div", { class: "short" }, select("flag-subject", "Subject", flagSubject, subjects(), (v) => { flagSubject = v; render(); }))),
    tiles,
    card("", el("h2", {}, "Share of errors caught"), chart));
}
function expectedRandom(set, s) {
  let total = 0;
  for (const g of bySubject(set).values()) total += Math.round(s * g.length) * mean(g.map((r) => +r.wrong));
  return total;
}

/* ---------- 4. Question types ---------- */
function types() {
  const all = rows[model], isNum = (r) => r.numeric;
  const set = { all, without: all.filter((r) => !r.numeric), only: all.filter((r) => r.numeric && NUMERIC_SUBJECTS.includes(r.subject)) }[typeSet];
  const signed = (v) => { const n = Math.round(100 * v); return n === 0 ? "0" : `${n > 0 ? "+" : "−"}${Math.abs(n)}`; };
  const shares = (s, k) => { const g = all.filter((r) => r.chosen === k); return percent(g.filter((r) => r.pct[s] > HIGH).length / g.length); };
  const gap = (name, s, value, unit) => { const v = effect(all, isNum, value); return measure(name, `${signed(v)} ${unit}`, track(v, s, { min: -0.5, max: 0.5, mid: 0, from: 0 })); };
  return el("div", { class: "stack" },
    card("reveal", el("h2", {}, "How well does each method rank errors?"),
      toggle("types", "Questions to include", [["all", "All questions"], ["without", "Without calculations"], ["only", "Calculations only"]], typeSet, (v) => { typeSet = v; render(); }),
      el("div", { style: "margin-top:28px" }, METHODS.map((s) => { const a = macroAuroc(set, s); return measure(key(s), a.toFixed(3), track(a, s, { mid: 0.5, from: 0.5 })); }),
        scale("0", "0.5 = chance", "1 = perfect")),
      el("p", { class: "soft small", style: "margin:20px 0 0" }, `Macro AUROC. ${count(set.length)} questions, ${percent(mean(set.map((r) => +r.wrong)))} answered wrongly.${typeSet === "only" ? " Chemistry, physics and accounting only; a small sample, so expect noise." : ""}`)),
    el("div", { class: "halves" },
      card("", el("h2", {}, "Calculations vs other questions in the same subject"),
        gap("Actual error rate", null, (r) => +r.wrong, "points"),
        ...["probe", "max_prob"].map((s) => gap(key(s), s, (r) => r.pct[s], "in risk rank")), scale("Lower", "Same", "Higher")),
      card("", el("h2", {}, "By the letter the model chose"),
        table(["", "A", "B", "C", "D"], [
          ["Actual error rate", ...[0, 1, 2, 3].map((k) => percent(mean(all.filter((r) => r.chosen === k).map((r) => +r.wrong))))],
          ...["probe", "max_prob"].map((s) => [key(s), ...[0, 1, 2, 3].map((k) => shares(s, k))])]),
        el("p", { class: "soft small", style: "margin:16px 0 0" }, `Method rows show how often an answer ranks in the riskiest ${percent(1 - HIGH)} of its subject.`))),
    el("p", { class: "soft small" }, "The calculation and letter patterns were found after the results were known."));
}

const VIEWS = { play, explore: explorer, flag: flagging, types };
function render() {
  const view = VIEWS[location.hash.slice(1)] ? location.hash.slice(1) : "play", focused = document.activeElement?.id;
  for (const a of document.querySelectorAll("nav a")) a.hash === `#${view}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  for (const b of document.querySelectorAll("[data-model]")) b.setAttribute("aria-pressed", String(b.dataset.model === model));
  main.replaceChildren(VIEWS[view]());
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
}
try {
  const res = await fetch("data.json");
  if (!res.ok) throw new Error(`data.json: HTTP ${res.status}`);
  data = await res.json();
  for (const m of Object.keys(MODELS)) rows[m] = makeRows(data, m);
  addEventListener("hashchange", () => { render(); scrollTo(0, 0); }); narrow.addEventListener("change", render);
  for (const b of document.querySelectorAll("[data-model]")) b.addEventListener("click", () => { model = b.dataset.model; explore.page = 0; render(); });
  render();
} catch (err) {
  console.error(err);
  main.replaceChildren(el("p", {}, "The results could not be loaded. Try refreshing the page."));
}
