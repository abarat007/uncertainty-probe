"""Six figures for the README and report, drawn only from the tables in results/.

python -m extension.figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import MODELS, RESULTS, ROOT  # noqa: E402

# One colour and marker per method in every figure, matching the demo site.
STYLE = {
    "probe": ("#2f6bff", "o", "Activation probe"),
    "max_prob": ("#f2557a", "^", "Max answer probability"),
    "weighted": ("#a86a00", "v", "Weighted confidence"),
    "output_only": ("#0e9f6e", "s", "Output-only classifier"),
    "combined": ("#6b2fa0", "D", "Combined classifier"),
    "random": ("#8a8a8a", None, "Random review"),
    "verbal": ("#8a8a8a", "x", "Literal confidence"),
    "p_false": ("#8a8a8a", "P", "P(False) self-check"),
    "surface": ("#8a8a8a", "*", "Surface features"),
}
INK, MUTED = "#222222", "#5a5a5a"
BOX = {"facecolor": "white", "edgecolor": "none", "pad": 0.6}  # keeps values readable over lines
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlelocation": "left",
                     "axes.titlesize": 10, "axes.grid": True, "grid.color": "#e9e9e9", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "extension"})  # fmt: skip


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


def save(fig, name: str) -> None:
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, metadata={"Software": None})
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def dot(ax, y, row, method, value="estimate", low="lower", high="upper", label=None, filled=True):
    """A point with its 95% interval and its value written beside it."""
    colour, marker, _ = STYLE[method]
    ax.plot([row[low], row[high]], [y, y], color=colour, lw=2, solid_capstyle="round")
    ax.plot(
        row[value], y, marker, color=colour, ms=7, mfc=colour if filled else "white", mew=1.6, label=label
    )
    ax.annotate(
        f"{row[value]:.3f}",
        (row[value], y),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        bbox=BOX,
    )


def performance() -> None:
    t = read("pilot_performance")
    order = ["verbal", "weighted", "p_false", "surface", "max_prob", "output_only", "probe", "combined"][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, sharex=True, layout="constrained")
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        for i, method in enumerate(order):
            dot(ax, i, t[(t.model == model) & (t.method == method)].iloc[0], method, "macro_auroc")
        ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set(
            title=title,
            xlabel="Macro AUROC (dashed: chance)",
            xlim=(0.44, 0.76),
            ylim=(-0.6, 7.7),
        )
        ax.set_yticks(range(len(order)), [STYLE[m][2] for m in order])
    save(fig, "fig1_main_performance")


def cross_model() -> None:
    own, dis = read("exp1_own_vs_other"), read("exp1_disagreement")
    rows = [(m, k) for m in MODELS for k in ("probe", "max_prob")][::-1]
    names = [f"{MODELS[m].split('-')[0].split('2.5')[0]}: {STYLE[k][2].lower()}" for m, k in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, layout="constrained")
    for i, (model, method) in enumerate(rows):
        r = own[(own.model == model) & (own.method == method)].iloc[0]
        colour, marker, _ = STYLE[method]
        x = (r.auroc_other_model_errors, r.auroc_own_errors)
        a.plot(x, [i, i], color=colour, lw=2, alpha=0.5)
        a.plot(x[0], i, marker, color=colour, mfc="white", mew=1.6, ms=7)
        a.plot(x[1], i, marker, color=colour, ms=7)
        a.annotate(
            f"+{r.difference:.3f}",
            (np.mean(x), i),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            bbox=BOX,
        )
        dot(b, i, dis[(dis.model == model) & (dis.method == method)].iloc[0], method, "macro_auroc")
    a.plot([], [], "o", color=INK, label="own errors")
    a.plot([], [], "o", color=INK, mfc="white", mew=1.6, label="other model's errors")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower left", ncols=2)
    a.set_yticks(range(4), names)
    a.set(title="All 1,446 questions", xlabel="Macro AUROC", xlim=(0.48, 0.74), ylim=(-0.6, 3.6))
    b.set(
        title="533 questions: only one model wrong",
        xlabel="Macro AUROC for own errors (95% interval)",
        xlim=(0.42, 0.76),
    )
    for ax in (a, b):
        ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
    save(fig, "fig2_cross_model")


def numeric_formatting() -> None:
    gaps, ch = read("exp2a_within_subject_gaps"), read("exp2b_changes")
    names = {"probe_risk": "Pilot gap: numeric minus other\nquestions, same subject", "words": "New test: options spelled out\n(24 to twenty-four)", "reversed": "New test: options in\nreverse order"}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True, sharex=True, layout="constrained")
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        g = gaps[(gaps.model == model) & (gaps.quantity == "probe_risk")].iloc[0]
        dot(ax, 2, g, "probe", "numeric_minus_other", filled=False)
        for y, version in ((1, "words"), (0, "reversed")):
            dot(
                ax,
                y,
                ch[(ch.model == model) & (ch.version == version) & (ch.measure == "change_probe")].iloc[0],
                "probe",
            )
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set(
            title=title,
            xlabel="Difference in probe risk (95% interval)",
            xlim=(-0.07, 0.18),
            ylim=(-0.5, 2.6),
        )
        ax.set_yticks([2, 1, 0], names.values())
    save(fig, "fig3_numeric_formatting")


def review_budget() -> None:
    t = read("exp3_review_budget")
    t = t[t.allocation == "within_subject"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, layout="constrained")
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        for method in ("random", "weighted", "output_only", "combined", "max_prob", "probe"):
            colour, marker, name = STYLE[method]
            d = t[(t.model == model) & (t.method == method)].sort_values("budget")
            ax.plot(
                100 * d.budget,
                100 * d.recall,
                color=colour,
                marker=marker,
                ms=5,
                lw=1.8 if marker else 1.4,
                ls="-" if marker else (0, (4, 3)),
                label=name,
            )
        ax.set(
            title=title,
            xlabel="Answers reviewed in each subject (%)",
            xticks=[5, 10, 20, 30, 50],
            ylim=(0, 70),
        )
    axes[0].set_ylabel("Share of all errors found (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncols=3)
    save(fig, "fig4_review_budget")


def by_subject() -> None:
    t = read("pilot_by_subject")
    order = t[t.method == "probe"].groupby("subject").auroc.mean().sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, sharex=True, layout="constrained")
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        for method, shift in (("probe", 0.13), ("max_prob", -0.13)):
            d = t[(t.model == model) & (t.method == method)].set_index("subject").loc[order]
            colour, marker, name = STYLE[method]
            ax.plot(d.auroc, np.arange(len(order)) + shift, marker, color=colour, ms=6, label=name)
        ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set(title=title, xlabel="AUROC (dashed: chance)")
        ax.set_yticks(range(len(order)), [s.replace("_", " ").capitalize() for s in order])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "fig5_by_subject")


def training_ablation() -> None:
    """Left: how much riskier numeric questions look to Qwen's probe. Right: overall performance of the same probes."""
    t = read("exp4_leave_subject_out").set_index("left_out")
    names = {"none": "All six subjects (original)", "high_school_mathematics": "Without mathematics", "high_school_biology": "Without biology",
             "high_school_macroeconomics": "Without macroeconomics", "high_school_psychology": "Without psychology",
             "high_school_us_history": "Without US history", "high_school_world_history": "Without world history"}  # fmt: skip
    assert set(names) == set(t.index)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True, layout="constrained")
    for y, key in zip(range(len(names))[::-1], names, strict=True):
        r, main = t.loc[key], key == "high_school_mathematics"
        colour, ink = ("#d6336c", INK) if main else ("#2f6bff" if key == "none" else "#7d86a0", MUTED)
        weight, marker = ("bold", "D") if main else ("normal", "o")
        for ax in (a, b):
            if main:
                ax.axhspan(y - 0.46, y + 0.46, color="#fdeef3", zorder=0)
        a.plot(
            [100 * r.percentile_gap_lower, 100 * r.percentile_gap_upper],
            [y, y],
            color=colour,
            lw=2.2,
            solid_capstyle="round",
        )
        a.plot(100 * r.percentile_gap, y, marker, color=colour, ms=7)
        b.plot(r.macro_auroc, y, marker, color=colour, ms=7)
        for ax, _, end, text in (
            (a, 100 * r.percentile_gap, 100 * r.percentile_gap_upper, f"+{100 * r.percentile_gap:.1f}"),
            (b, r.macro_auroc, r.macro_auroc, f"{r.macro_auroc:.3f}"),
        ):
            offset = 6 if ax is a else 11  # beside the interval, clear of the reference line
            ax.annotate(
                text,
                (end, y),
                xytext=(offset, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                fontweight=weight,
                color=ink,
            )
    a.axvline(100 * t.percentile_gap["none"], color="#2f6bff", lw=1, ls=(0, (3, 3)), zorder=1)
    b.axvline(t.macro_auroc["none"], color="#2f6bff", lw=1, ls=(0, (3, 3)), zorder=1)
    b.axvline(0.5, color=MUTED, lw=1, ls=(0, (1, 2)))
    b.annotate("chance", (0.5, -0.45), xytext=(4, 0), textcoords="offset points", fontsize=8, color=MUTED)
    a.set_yticks(range(len(names))[::-1], names.values())
    a.get_yticklabels()[1].set_fontweight("bold")
    a.set(title="A. Extra risk given to numeric questions", xlabel="Numeric minus other questions,\nrisk percentile points (95% interval)",
          xlim=(0, 56), ylim=(-0.6, 6.75))  # fmt: skip
    b.set(
        title="B. Overall error ranking, same probes",
        xlabel="Macro AUROC, all 1,446 questions\n(point estimates, no interval)",
        xlim=(0.48, 0.78),
    )
    save(fig, "fig6_training_ablation")


def main() -> None:
    for draw in (performance, cross_model, numeric_formatting, review_budget, by_subject, training_ablation):
        draw()


if __name__ == "__main__":
    main()
