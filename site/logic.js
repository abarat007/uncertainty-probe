// Pure calculations, kept apart from the page so they can be tested against the Python results.
// A row is one held-out question for one model: {i, id, subject, wrong, chosen, numeric, risk: {method: number}, pct: {...}}
export const METHODS = ["probe", "max_prob", "weighted"];
export const TRAINED = ["output_only", "combined"]; // extra baselines, shown only when flagging answers

export function makeRows(data, model) {
  const m = data.models[model];
  const rows = data.items.map((q, i) => ({
    i, id: q.id, subject: q.subject, numeric: q.numeric, chosen: m.chosen[i],
    wrong: m.chosen[i] !== q.gold,
    risk: Object.fromEntries([...METHODS, ...TRAINED].map((s) => [s, m.risk[s][i]])),
    pct: {},
  }));
  for (const group of bySubject(rows).values()) for (const s of METHODS) addPercentiles(group, s);
  return rows;
}

export function bySubject(rows) {
  const out = new Map();
  for (const r of rows) out.has(r.subject) ? out.get(r.subject).push(r) : out.set(r.subject, [r]);
  return out;
}

// Rank within the group from 0 to 1 (1 = riskiest); ties share their average rank.
function addPercentiles(group, method) {
  const sorted = [...group].sort((a, b) => a.risk[method] - b.risk[method]);
  for (let a = 0; a < sorted.length; ) {
    let b = a;
    while (b < sorted.length && sorted[b].risk[method] === sorted[a].risk[method]) b++;
    for (let k = a; k < b; k++) sorted[k].pct[method] = (a + 1 + b) / 2 / sorted.length;
    a = b;
  }
}

export const riskiestFirst = (method) => (a, b) => b.risk[method] - a.risk[method] || (a.id < b.id ? -1 : 1);

// Python's rule: a tie goes to the even number, so 2.5 gives 2 where Math.round gives 3.
export function roundHalfEven(x) {
  const low = Math.floor(x), rest = x - low;
  return rest > 0.5 || (rest === 0.5 && low % 2 === 1) ? low + 1 : low;
}
export const quota = (n, share) => roundHalfEven(share * n);

export const flaggedRows = (rows, method, share) => [...bySubject(rows).values()]
  .flatMap((g) => [...g].sort(riskiestFirst(method)).slice(0, quota(g.length, share)));

// Flag the riskiest share of each subject. Returns how many were flagged and how many of those were wrong.
export function flag(rows, method, share) {
  const picked = flaggedRows(rows, method, share);
  return { flagged: picked.length, caught: picked.filter((r) => r.wrong).length };
}

// Average number of errors found by flagging the same number of answers at random.
export function expectedRandom(rows, share) {
  let total = 0;
  for (const g of bySubject(rows).values()) total += quota(g.length, share) * mean(g.map((r) => +r.wrong));
  return total;
}

// Which of the two models was wrong on question i. `rows` holds both models' rows in the same question order.
export const GROUPS = { both_correct: [false, false], only_qwen_wrong: [true, false], only_smol_wrong: [false, true], both_wrong: [true, true] };
export const inGroup = (rows, i, group) => rows.qwen[i].wrong === GROUPS[group][0] && rows.smol[i].wrong === GROUPS[group][1];

export function auroc(rows, method) {
  const bad = rows.filter((r) => r.wrong), good = rows.filter((r) => !r.wrong);
  if (!bad.length || !good.length) return NaN;
  let wins = 0;
  for (const b of bad) for (const g of good) {
    const d = b.risk[method] - g.risk[method];
    wins += d > 0 ? 1 : d === 0 ? 0.5 : 0;
  }
  return wins / (bad.length * good.length);
}

export function macroAuroc(rows, method) {
  const v = [...bySubject(rows).values()].map((g) => auroc(g, method)).filter((x) => !Number.isNaN(x));
  return mean(v);
}

// Within-subject difference (group minus rest), weighted by group size.
export function effect(rows, inGroup, value) {
  let total = 0, weight = 0;
  for (const g of bySubject(rows).values()) {
    const a = g.filter(inGroup), b = g.filter((r) => !inGroup(r));
    if (!a.length || !b.length) continue;
    total += (mean(a.map(value)) - mean(b.map(value))) * a.length;
    weight += a.length;
  }
  return total / weight;
}

// Game rule: a method calls "wrong" when the answer is in the riskier half of its subject. Uses no answer key.
export const callsWrong = (row, method) => row.pct[method] > 0.5;

// Long-run share of correct calls when the game picks a subject, then right or wrong with equal chance.
export function gameAccuracy(rows, method) {
  return mean([...bySubject(rows).values()].map((g) => {
    const bad = g.filter((r) => r.wrong), good = g.filter((r) => !r.wrong);
    return (mean(bad.map((r) => +callsWrong(r, method))) + mean(good.map((r) => +!callsWrong(r, method)))) / 2;
  }));
}

export function drawQuestion(rows, seen, random = Math.random) {
  const pick = (a) => a[Math.floor(random() * a.length)];
  const wrong = random() < 0.5;
  const pool = pick([...bySubject(rows).values()]).filter((r) => r.wrong === wrong);
  const fresh = pool.filter((r) => !seen.has(r.i));
  return pick(fresh.length ? fresh : pool);
}

export function mean(v) { return v.reduce((a, b) => a + b, 0) / v.length; }
