"""Each value in the documents must sit with the right model, method and condition, not merely exist somewhere."""

import re

import pandas as pd
import pytest

from extension.common import RESULTS, ROOT

METHODS = {"Literal stated confidence": "verbal", "Literal confidence": "verbal", "Weighted stated confidence": "weighted", "Weighted confidence": "weighted",
           "Max answer probability": "max_prob", "Output-only classifier": "output_only", "Activation probe": "probe", "Combined classifier": "combined",
           "Surface features": "surface", "P(False) self-check": "p_false", "Random (expected)": "random"}  # fmt: skip
LEFT_OUT = {"Nothing (original)": "none", "Mathematics": "high_school_mathematics", "Biology": "high_school_biology", "Macroeconomics": "high_school_macroeconomics",
            "Psychology": "high_school_psychology", "US history": "high_school_us_history", "World history": "high_school_world_history"}  # fmt: skip
MODELS = ("qwen", "smol")

PAPER = "RESEARCH_REPORT.md"  # kept on the author's machine, so absent from a fresh checkout
needs_paper = pytest.mark.skipif(not (ROOT / PAPER).exists(), reason="the paper is not published")


def present(*rows):
    """Leave out rows about the paper when it is absent."""
    return [r for r in rows if (r if isinstance(r, str) else r[0]) != PAPER or (ROOT / PAPER).exists()]


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def pick(name, **where):
    t = read(name)
    for k, v in where.items():
        t = t[t[k] == v]
    assert len(t) == 1, (name, where)
    return t.iloc[0]


def tables(doc):
    """Every Markdown table as (header cells, rows of cells), with bold marks removed."""
    out, block = [], []
    for line in [*(ROOT / doc).read_text().splitlines(), ""]:
        if line.startswith("|"):
            block.append([c.strip().replace("**", "") for c in line.strip().strip("|").split("|")])
        elif block:
            out.append((block[0], block[2:]))
            block = []
    return out


def find(doc, first_header, *others):
    hits = [
        t
        for t in tables(doc)
        if t[0][0].startswith(first_header) and all(any(o in h for h in t[0]) for o in others)
    ]
    assert len(hits) == 1, (doc, first_header, len(hits))
    return hits[0][1]


def signed(x, places=3):
    text = f"{abs(x):.{places}f}"
    return text if float(text) == 0 else ("+" if x > 0 else "−") + text


def number(x, places=3):
    return signed(x, places).replace("+", "")


def cell(value, low, high, plus=False, places=3):
    return f"{(signed if plus else number)(value, places)} [{number(low, places)}, {number(high, places)}]"


@pytest.mark.parametrize(
    "doc,header,n",
    [
        ("README.md", "Macro AUROC [95%", 6),
        ("RESULTS.md", "Macro AUROC [95%", 8),
        pytest.param("RESEARCH_REPORT.md", "Method", 6, marks=needs_paper),
    ],
)
def test_auroc_tables(doc, header, n):
    rows = [t for t in tables(doc) if t[0][0].startswith(header) and len(t[0]) == 3][0][1]
    assert len(rows) == n
    for name, *cells in rows:
        for model, text in zip(MODELS, cells, strict=True):
            r = pick("pilot_performance", model=model, method=METHODS[name])
            assert text == cell(r.macro_auroc, r.lower, r.upper), (doc, name, model)


@pytest.mark.parametrize(
    "doc,order", [("RESULTS.md", 4), pytest.param("RESEARCH_REPORT.md", 4, marks=needs_paper)]
)
def test_review_tables(doc, order):
    rows = find(doc, "Method", "recall" if doc == "RESULTS.md" else "Recall")
    assert len(rows) == 6
    for name, *cells in rows:
        for k, model in enumerate(MODELS):
            r = pick(
                "exp3_review_budget",
                model=model,
                method=METHODS[name],
                allocation="within_subject",
                budget=0.2,
            )
            assert r.reviewed == 289
            want = [
                f"{r.errors_found:.0f}",
                *(f"{100 * v:.1f}%" for v in (r.recall, r.precision, r.error_rate_unreviewed)),
            ]
            assert cells[k * order : (k + 1) * order] == want, (doc, name, model)


def test_ablation_tables():
    for doc, scale, places in present(("RESULTS.md", 1, 3), ("RESEARCH_REPORT.md", 100, 1)):
        rows = find(doc, "Left out", "Macro AUROC")
        assert {r[0] for r in rows} == set(LEFT_OUT)
        for row in rows:
            r = pick("exp4_leave_subject_out", left_out=LEFT_OUT[row[0]]).copy()
            shown = [c for c in r.index if c.startswith("percentile_")]
            r[shown] = r[shown].astype(float).round(3)  # the paper turns the three-decimal values into points
            gap = cell(
                scale * r.percentile_gap,
                scale * r.percentile_gap_lower,
                scale * r.percentile_gap_upper,
                doc == "RESULTS.md",
                places,
            )
            change = cell(
                scale * r.percentile_change,
                scale * r.percentile_change_lower,
                scale * r.percentile_change_upper,
                True,
                places,
            )
            assert row[1:4] == [
                f"{r.train_error_rate:.3f}",
                gap,
                "" if row[0].startswith("Nothing") else change,
            ], (doc, row[0])
            assert row[-1] == f"{r.macro_auroc:.3f}"


def test_matched_error_rate_tables():
    names = {
        "All (original)": "all",
        "None": "no_mathematics",
        "Usual error rate": "usual",
        "Matched error rate": "matched",
    }
    for doc, scale, places in present(("RESULTS.md", 1, 3), ("RESEARCH_REPORT.md", 100, 1)):
        rows = find(doc, "Mathematics in training", "Questions")
        assert {r[0] for r in rows} == set(names)
        for name, n, rate, gap, auc in rows:
            r = pick("exp6_matched_error_rate", training_set=names[name])
            values = [scale * round(v, 3) for v in (r.percentile_gap, r.lower, r.upper)]
            assert gap == cell(*values, doc == "RESULTS.md", places), (doc, name)
            assert (n, auc) == (str(r.n_mathematics), f"{r.macro_auroc:.3f}")
            assert rate == ("" if name == "None" else f"{r.mathematics_error_rate:.3f}")
    r = {k: pick("exp6_matched_error_rate", training_set=k) for k in ("usual", "matched")}
    text = flat("README.md")
    assert f"shrank the gap to {100 * r['matched'].percentile_gap:.1f} points" in text
    assert f"usual error rate left it at {100 * r['usual'].percentile_gap:.1f}" in text


def test_overlap_tables():
    names = {
        "both": "n_both",
        "only by the probe": "n_probe_only",
        "only by maximum probability": "n_max_prob_only",
    }
    for doc, header in present(("RESULTS.md", "Selected"), ("RESEARCH_REPORT.md", "")):
        rows = {
            r[0].lower().removeprefix("selected ").removeprefix("by "): r[1:]
            for t in tables(doc)
            for r in t[1]
            if t[0][0] == header and len(r) == 3
        }
        for k, model in enumerate(MODELS):
            r = pick("exp5_review_overlap", model=model)
            assert rows["each method"][k] == str(r.n_probe) == str(r.n_max_prob)
            for label, column in names.items():
                assert rows[label][k] == f"{r[column]} ({r[column.replace('n_', 'errors_', 1)]})", (
                    doc,
                    label,
                    model,
                )
            assert (rows["overlap coefficient"][k], rows["jaccard similarity"][k]) == (
                f"{r.overlap_coefficient:.3f}",
                f"{r.jaccard:.3f}",
            )


def test_direct_model_comparison_tables():
    for doc in present("RESULTS.md", "RESEARCH_REPORT.md"):
        for row, questions in zip(
            find(doc, "Questions", "Subjects"), ("all", "without_small_subjects"), strict=True
        ):
            for method, text in zip(("probe", "max_prob"), row[2:], strict=True):
                r = pick("exp5_model_comparison", questions=questions, method=method)
                assert text == cell(r.estimate, r.lower, r.upper, True) and row[1] == str(r.subjects)


@needs_paper
def test_disagreement_tables():
    rows = {r[0]: r for r in find("RESEARCH_REPORT.md", "Score", "Disagreement")}
    for model, label in (("qwen", "Qwen"), ("smol", "SmolLM2")):
        for method, name in (("probe", "activation probe"), ("max_prob", "max answer probability")):
            own, dis = (
                pick("exp1_own_vs_other", model=model, method=method),
                pick("exp1_disagreement", model=model, method=method),
            )
            want = [
                f"{own.auroc_own_errors:.3f}",
                f"{own.auroc_other_model_errors:.3f}",
                cell(own.difference, own.lower, own.upper, True),
            ]
            assert rows[f"{label}: {name}"][1:] == [*want, cell(dis.macro_auroc, dis.lower, dis.upper)]


def flat(doc):
    return re.sub(r"\s+", " ", (ROOT / doc).read_text().replace("**", ""))


def test_headline_sentences():
    dis = {m: pick("exp1_disagreement", model=m, method="probe") for m in MODELS}
    text = {m: cell(r.macro_auroc, r.lower, r.upper) for m, r in dis.items()}
    t = read("exp4_leave_subject_out").set_index("left_out")
    before, after = t.loc["none"], t.loc["high_school_mathematics"]
    cut = 100 * (1 - after.percentile_gap / before.percentile_gap)
    assert f"{cut:.0f}" == "44" and before.percentile_gap > after.percentile_gap
    assert (
        f"finds Qwen's errors with AUROC {text['qwen']}. SmolLM2's is near chance at {text['smol']}"
        in flat("README.md")
    )
    assert not present("RESEARCH_REPORT.md") or (
        f"Qwen's probe retained predictive information about Qwen's errors: {text['qwen']}. SmolLM2's probe was near chance: {text['smol']}"
        in flat("RESEARCH_REPORT.md")
    )
    for doc in present("README.md", "RESULTS.md", "RESEARCH_REPORT.md"):
        assert f"about {cut:.0f}%" in flat(doc), doc
    aurocs = f"({before.macro_auroc:.3f} to {after.macro_auroc:.3f})"
    assert all(aurocs in flat(doc) for doc in present("RESEARCH_REPORT.md", "RESULTS.md"))
    r = {
        m: pick("exp3_review_budget", model="qwen", method=m, allocation="within_subject", budget=0.2)
        for m in ("probe", "max_prob")
    }
    errors = pick("pilot_performance", model="qwen", method="probe").errors
    shared = pick("exp5_review_overlap", model="qwen")
    assert (
        f"the probe finds {r['probe'].errors_found:.0f} of Qwen's {errors} errors and answer probability finds {r['max_prob'].errors_found:.0f}"
        in flat("README.md")
    )
    assert f"only {shared.n_both} of {shared.n_probe} are shared" in flat("README.md")


@needs_paper
def test_counts_in_the_report():
    n = read("exp1_groups").set_index("group").n
    assert (
        f"Both models were right on {n.both_correct} questions and both wrong on {n.both_wrong}. Only SmolLM2 was wrong on {n.only_smol_wrong} and only Qwen on {n.only_qwen_wrong}, which leaves {n.only_smol_wrong + n.only_qwen_wrong} disagreement questions"
        in flat("RESEARCH_REPORT.md")
    )
    numeric = pick("exp2a_groups", model="qwen", questions="numeric")
    assert (numeric.n, numeric.macro_n, numeric.macro_subjects) == (169, 141, 3)
    assert f"the {numeric.n} numeric questions" in flat("RESEARCH_REPORT.md")


@pytest.mark.parametrize(
    "doc",
    [
        *present("README.md", "RESULTS.md", "RESEARCH_REPORT.md"),
        "site/app.js",
        "site/research.js",
        "site/index.html",
    ],
)
def test_no_overclaiming(doc):
    text = flat(doc).lower()
    for phrase in (
        "proves",
        "the model knows when",
        "knows it is unsure",
        "difficulty is removed",
        "is self-aware",
        "statistically equivalent",
        "ruled out",
    ):
        assert phrase not in text, phrase
