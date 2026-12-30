"""Four static figures (PNG and SVG), drawn only from saved tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import metrics as M  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {  # colour follows the method in every figure
    "probe": ("#257de0", "Probe", "o"),
    "verbal": ("#f47230", "Literal confidence", "s"),
    "max_prob": ("#00b894", "Max probability", "^"),
    "combined": ("#f2a600", "Combined", "D"),
    "weighted": ("#ee7fac", "Weighted confidence", "v"),
}
NAMES = {"qwen": "Qwen2.5-1.5B-Instruct", "smol": "SmolLM2-1.7B-Instruct"}
CONTRAST_LABELS = {
    "probe_vs_weighted": "Probe − weighted confidence (co-primary)",
    "probe_vs_verbal": "Probe − literal confidence (co-primary)",
    "weighted_vs_verbal": "Weighted − literal confidence",
    "probe_vs_max_prob": "Probe − max probability",
    "combined_vs_output": "Combined − output features",
    "probe_vs_p_false": "Probe − P(False) self-check",
    "probe_vs_output_only": "Probe − output-only model",
    "max_prob_vs_verbal": "Max probability − literal",
    "probe_vs_surface": "Probe − surface control",
    "probe_vs_verbal_filled": "Probe − literal (invalid filled)",
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.titlesize": 10, "axes.titlelocation": "left", "svg.fonttype": "none",
    "svg.hashsalt": "uncertainty", "legend.frameon": False, "figure.dpi": 100,
})  # fmt: skip


def _panels(n, height=3.6, rows=1, ratios=None, sharey=True):
    fig, axes = plt.subplots(rows, n, figsize=(4.4 * n, height), squeeze=False, sharey="row" if sharey else False,
                             sharex="col" if rows > 1 else False, layout="constrained",
                             gridspec_kw={"height_ratios": ratios} if ratios else None)  # fmt: skip
    return fig, axes


def _save(fig, out: Path, name: str, title: str, legend_from=None):
    if legend_from is not None:  # below the panels, so it can never cover data
        handles, labels = legend_from.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 3))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, metadata={"Software": None})
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def depth(selection: dict, out: Path, note=""):
    fig, axes = _panels(len(selection))
    for ax, (model, sel) in zip(axes[0], selection.items(), strict=True):
        grid, layers = sel["grids"]["probe"], sel["layers"]
        best = [max((g for g in grid if g["layer"] == i), key=lambda g: g["cv_macro_auroc"]) for i in layers]
        x = [(i + 1) / sel["n_blocks"] * 100 for i in layers]
        ax.plot(
            x,
            [b["cv_macro_auroc"] for b in best],
            color=STYLE["probe"][0],
            lw=2,
            marker="o",
            ms=7,
            label="Probe",
        )
        for xi, b in zip(x, best, strict=True):
            ax.scatter([xi] * len(b["per_repeat"]), b["per_repeat"], s=9, color=MUTED, zorder=3, linewidths=0)
        ax.axhline(
            sel["chosen"]["output_only"]["cv_macro_auroc"], color=INK, lw=1.2, label="Output-only model"
        )
        ax.axhline(0.5, color=AXIS, lw=1)
        ax.set(title=f"{NAMES.get(model, model)}\nn = {sel['n_train']} training questions", xticks=x,
               xlabel="Depth (% of decoder blocks)")  # fmt: skip
    axes[0][0].set_ylabel("Cross-validated macro AUROC")
    _save(fig, out, "fig1_depth", f"Error signal by depth, training subjects only{note}", axes[0][0])


def differences(contrasts, out: Path, note=""):
    d = contrasts[(contrasts.split == "ood_test") & (contrasts.subjects == "all_heldout")]
    models = list(dict.fromkeys(d.model))
    names = [c for c in CONTRAST_LABELS if c in set(d.contrast)][::-1]
    fig, axes = _panels(len(models), height=4.4)
    for ax, model in zip(axes[0], models, strict=True):
        rows = d[d.model == model].set_index("contrast")
        for i, name in enumerate(names):
            if name not in rows.index:
                continue
            r, colour = (
                rows.loc[name],
                STYLE["probe"][0] if name in ("probe_vs_weighted", "probe_vs_verbal") else MUTED,
            )
            ax.plot([r.lower, r.upper], [i, i], color=colour, lw=2, solid_capstyle="round")
            ax.scatter(r.delta, i, s=48, color=colour, zorder=3, edgecolors="white", linewidths=1.5)
        ax.axvline(0, color=INK, lw=1)
        ax.set(title=f"{NAMES.get(model, model)}\nn = {'–'.join(map(str, sorted({rows.n.min(), rows.n.max()})))} questions, "
                     f"{rows.n_subjects.max()} subjects", xlabel="Difference in macro AUROC (95% interval)")  # fmt: skip
        ax.set_yticks(range(len(names)), [CONTRAST_LABELS[n] for n in names])
        ax.grid(axis="y", visible=False)
    _save(fig, out, "fig2_differences", f"Paired differences on held-out subjects{note}")


def reliability_plot(frames: dict, out: Path, note=""):
    methods = ["probe", "verbal", "max_prob", "weighted"]
    fig, axes = _panels(len(frames), height=5.2, rows=2, ratios=[3, 1.3])
    for j, (model, frame) in enumerate(frames.items()):
        d = frame[(frame.split == "ood_test") & frame.verbal_valid]
        top, low = axes[0][j], axes[1][j]
        top.plot([0, 1], [0, 1], color=AXIS, lw=1)
        for k, m in enumerate(methods):
            colour, label, marker = STYLE[m]
            table = M.reliability(d.y, d[m])
            full = [r for r in table if r["count"]]
            top.plot([r["mean_risk"] for r in full], [r["error_rate"] for r in full], color=colour, lw=2,
                     marker=marker, ms=6, label=label)  # fmt: skip
            low.bar(
                np.arange(10) / 10 + 0.017 + k * 0.022, [r["count"] for r in table], width=0.018, color=colour
            )
        top.set(
            title=f"{NAMES.get(model, model)}\nn = {len(d)} valid-report questions", ylim=(0, 1), xlim=(0, 1)
        )
        low.set(xlabel="Predicted probability of error")
    axes[0][0].set_ylabel("Observed error rate")
    axes[1][0].set_ylabel("Questions per bin")
    _save(fig, out, "fig3_reliability", f"Calibration on held-out subjects{note}", axes[0][0])


def coverage_plot(frames: dict, out: Path, note=""):
    fig, axes = _panels(len(frames))
    grid = np.linspace(0.1, 1, 46)
    for ax, (model, frame) in zip(axes[0], frames.items(), strict=True):
        d = frame[(frame.split == "ood_test") & frame.verbal_valid]
        ax.axhline(d.y.mean(), color=INK, lw=1.2, label="Random acceptance")
        for m, (colour, label, marker) in STYLE.items():
            if m in d:
                ax.plot(grid * 100, [M.accepted_error(d.y, d[m], c) for c in grid], color=colour, lw=2, label=label,
                        marker=marker, markevery=9, ms=5)  # fmt: skip
        ax.set(
            title=f"{NAMES.get(model, model)}\nn = {len(d)} valid-report questions",
            xlabel="Questions answered (%)",
        )
    axes[0][0].set_ylabel("Error rate among answered")
    _save(fig, out, "fig4_coverage", f"Selective answering on held-out subjects{note}", axes[0][0])
