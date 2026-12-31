// Small helpers shared by the interactive views and the research page.
export const NAMES = { probe: "Activation probe", max_prob: "Answer probability", weighted: "Weighted confidence", output_only: "Output-only classifier", combined: "Combined classifier" };
export const MODELS = { qwen: "Qwen", smol: "SmolLM2" };
export const REPO = "https://github.com/abarat007/uncertainty-probe/blob/main/";
export const pretty = (s) => (s[0].toUpperCase() + s.slice(1)).replaceAll("_", " ");
export const percent = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
export const count = (n) => n.toLocaleString("en");
export const signed = (x, d = 0) => { const t = Math.abs(x).toFixed(d); return +t === 0 ? t : `${x > 0 ? "+" : "−"}${t}`; };

// All page text goes through here, so question text is never parsed as HTML.
export function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat().filter((k) => k != null && k !== false));
  return node;
}
export function svg(tag, props = {}, ...kids) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) node.setAttribute(k, v);
  node.append(...kids);
  return node;
}
export const card = (cls, ...kids) => el("section", { class: `card ${cls}` }, ...kids);
export const colour = (m) => (m ? `--c:var(--${m});--c2:var(--${m}-2);` : "--c:var(--ink);--c2:var(--soft);");
export const key = (m) => el("span", { class: `key ${m}`, style: colour(m) }, NAMES[m]);
export const chip = (wrong) => el("span", { class: `chip ${wrong ? "dark" : ""}`, "aria-hidden": "true" }, wrong ? "✗" : "✓");
export const table = (head, body) => el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col" }, h)))),
  el("tbody", {}, body.map((r) => el("tr", {}, r.map((c, k) => (k ? el("td", {}, c) : el("th", { scope: "row" }, c))))))));
export const select = (id, label, value, options, onchange) => el("label", { class: "field" }, label, el("select", { id, onchange: (e) => onchange(e.target.value) },
  options.map(([v, t]) => el("option", { value: v, selected: v === value }, t))));
export const toggle = (id, label, options, value, pick) => el("div", { class: "switch", role: "group", "aria-label": label },
  options.map(([v, t]) => el("button", { id: `${id}-${v}`, "aria-pressed": String(v === value), onclick: () => pick(v) }, t)));

// A dot on a scale from min to max. `mid` draws a reference tick; the fill runs from `from` to the dot.
export function track(value, method, { min = 0, max = 1, mid = null, from = min, bar = false } = {}) {
  const at = (v) => 100 * Math.min(1, Math.max(0, (v - min) / (max - min))), a = at(from), b = at(value);
  return el("span", { class: `track ${bar ? "bar" : ""}`, "aria-hidden": "true", style: `${colour(method)}--from:${a}%` },
    el("i", { style: `left:${Math.min(a, b)}%;width:${Math.abs(b - a)}%` }), mid !== null && el("u", { style: `left:${at(mid)}%` }), !bar && el("b", { style: `left:${b}%` }));
}
export const measure = (name, value, line) => el("div", { class: "measure" }, el("div", { class: "head" }, name, el("span", { class: "value" }, value)), line);
export const scale = (...labels) => el("div", { class: "scale", "aria-hidden": "true" }, labels.map((t) => el("span", {}, t)));
export function dial(value, gradient, face, caption, big) {
  const ring = (cls, extra) => svg("circle", { class: cls, cx: 50, cy: 50, r: 45, pathLength: 100, ...extra });
  return el("figure", { class: `dial ${big ? "big" : ""}` },
    svg("svg", { viewBox: "0 0 100 100", "aria-hidden": "true" }, ring("bed", {}), ...(value > 0 ? [ring("arc", { stroke: `url(#${gradient})`, "stroke-dasharray": `${100 * value} 100` })] : [])),
    el("div", { class: "face" }, face), el("figcaption", {}, caption));
}
export const link = (href, text) => el("a", { href }, text);
export const info = (title, ...kids) => el("details", { class: "info" }, el("summary", {}, title), el("div", { class: "open" }, ...kids));
export const terms = (pairs) => el("dl", { class: "terms" }, pairs.flatMap(([t, d]) => [el("dt", {}, t), el("dd", {}, d)]));
