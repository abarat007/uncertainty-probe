// node site/test.mjs: the page's numbers must equal the published Python results (needs site/data.json and results/).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { METHODS, TRAINED, GROUPS, roundHalfEven, expectedRandom, flaggedRows, inGroup, makeRows, flag, macroAuroc, effect, gameAccuracy, drawQuestion, callsWrong, bySubject } from "./logic.js";

const data = JSON.parse(readFileSync(new URL("./data.json", import.meta.url)));
const csv = (name) => {
  const [head, ...lines] = readFileSync(new URL(`../results/${name}.csv`, import.meta.url), "utf8").trim().split(/\r?\n/).map((l) => l.split(","));
  return lines.map((l) => Object.fromEntries(head.map((h, i) => [h, l[i]])));
};
const both = { qwen: makeRows(data, "qwen"), smol: makeRows(data, "smol") };

// Rounding: Python sends a tie to the even number, Math.round sends it up.
assert.deepEqual([0.5, 1.5, 2.5, 3.5, 7.5, 2.4, 2.6, 0, 29].map(roundHalfEven), [0, 2, 2, 4, 8, 2, 3, 0, 29]);

// Review budgets: every published within-subject row, all five methods and random review.
for (const r of csv("exp3_review_budget").filter((r) => r.allocation === "within_subject")) {
  if (r.method === "random") assert.ok(Math.abs(expectedRandom(both[r.model], +r.budget) - r.errors_found) < 0.001);
  else assert.deepEqual(flag(both[r.model], r.method, +r.budget), { flagged: +r.reviewed, caught: +r.errors_found }, JSON.stringify(r));
}
for (const r of csv("exp5_review_overlap")) {
  const [a, b] = ["probe", "max_prob"].map((s) => new Set(flaggedRows(both[r.model], s, 0.2).map((q) => q.i)));
  assert.equal([...a].filter((i) => b.has(i)).length, +r.n_both);
}
for (const r of csv("exp1_groups")) assert.equal(data.items.filter((_, i) => inGroup(both, i, r.group)).length, +r.n);
assert.equal(csv("exp1_groups").length, Object.keys(GROUPS).length);
for (const r of csv("pilot_performance").filter((r) => [...METHODS, ...TRAINED].includes(r.method)))
  assert.ok(Math.abs(macroAuroc(both[r.model], r.method) - r.macro_auroc) < 0.0001, JSON.stringify(r));

const expected = {
  qwen: { errors: 623, auroc: [0.687, 0.698, 0.528], noNumeric: [0.695, 0.695, 0.522], caught: [168, 182, 137], effect: [0.126, 0.407, 0.14] },
  smol: { errors: 820, auroc: [0.625, 0.643, 0.499], noNumeric: [0.638, 0.646, 0.493], caught: [194, 210, 166], effect: [-0.013, 0.053, -0.003] },
};
const methods = ["probe", "max_prob", "weighted"];
for (const [model, want] of Object.entries(expected)) {
  const rows = makeRows(data, model), rest = rows.filter((r) => !r.numeric), num = (r) => r.numeric;
  const near = (a, b) => assert.ok(Math.abs(a - b) <= 0.00051, `${model}: ${a} vs ${b}`);
  assert.equal(rows.length, 1446);
  assert.equal(rows.filter((r) => r.wrong).length, want.errors);
  methods.forEach((s, k) => {
    near(macroAuroc(rows, s), want.auroc[k]);
    near(macroAuroc(rest, s), want.noNumeric[k]);
    assert.deepEqual(flag(rows, s, 0.2), { flagged: 289, caught: want.caught[k] });
    assert.equal(flag(rows, s, 1).caught, want.errors);
  });
  near(effect(rows, num, (r) => +r.wrong), want.effect[0]);
  near(effect(rows, num, (r) => r.pct.probe), want.effect[1]);
  near(effect(rows, num, (r) => r.pct.max_prob), want.effect[2]);
  // The advertised long-run game score matches simulated play, on the pool the page uses.
  const pool = rows.filter((r) => data.items[r.i].question.length <= 600);
  for (const g of bySubject(pool).values()) assert.ok(g.some((r) => r.wrong) && g.some((r) => !r.wrong));
  let hit = 0;
  for (let k = 0; k < 40000; k++) { const r = drawQuestion(pool, new Set()); hit += callsWrong(r, "probe") === r.wrong; }
  assert.ok(Math.abs(hit / 40000 - gameAccuracy(pool, "probe")) < 0.015);
  console.log(model, "ok; game averages", methods.map((s) => `${s} ${gameAccuracy(pool, s).toFixed(3)}`).join(", "), "pool", pool.length);
}
