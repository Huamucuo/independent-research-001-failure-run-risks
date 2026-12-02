"""Static manuscript figures built from the generated studies."""

from fractions import Fraction as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, SymLogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

from check_models import MODELS, P_GRID, R_GRID, RHO_GRID, THRESHOLDS


COLORS = {"iid": "#5E6671", "markov": "#00668F", "beta": "#B84934"}
LABELS = {"iid": "IID", "markov": "Markov", "beta": "Beta–Bernoulli"}
STYLES = {
    "iid": dict(linestyle="--", linewidth=1.5),
    "markov": dict(linestyle="-", linewidth=2.1),
    "beta": dict(linestyle=":", linewidth=2.2),
}
P_LABELS = [f"{float(p):.0%}" for p in P_GRID]
RHO_LABELS = [f"{float(rho):.2f}" for rho in RHO_GRID]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "figure.titlesize": 16, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#DDE3E9", "grid.linewidth": 0.7,
        "axes.edgecolor": "#8292A2", "xtick.color": "#273642", "ytick.color": "#273642",
        "text.color": "#192C3A", "axes.labelcolor": "#273642",
        "svg.fonttype": "none", "svg.hashsalt": "research-001",
    })


def save(fig, root, stem):
    fig.savefig(root / f"{stem}.png", dpi=220, facecolor="white")
    fig.savefig(root / f"{stem}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def model_line(ax, x, y, model, **kwargs):
    return ax.plot(x, y, color=COLORS[model], label=LABELS[model], **STYLES[model],
                   **kwargs)[0]


def fixed_plots(root, rows):
    tick_values = [float(rho) for rho in RHO_GRID]
    for r in R_GRID:
        fig, grid = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained", sharex=True,
                                 sharey=True)
        fig.suptitle(f"Probability of {r} failures at a specified starting batch")
        for ax, p in zip(grid.flat, P_GRID):
            series = [row for row in rows if row["p"] == p and row["r"] == r]
            for model, marker in zip(MODELS, ("", "o", "x")):
                model_line(ax, tick_values, [float(row[model]) for row in series], model,
                           marker=marker, markersize=5)
            ax.set_title(f"Marginal failure rate {float(p):.0%}")
            ax.set_yscale("log")
            ax.grid(axis="y", which="major")
            ax.set_xticks(tick_values, RHO_LABELS, rotation=45, ha="right", fontsize=9)
        grid.flat[-1].axis("off")
        grid.flat[-1].legend(*grid.flat[0].get_legend_handles_labels(), loc="center",
                             frameon=False, title="Sequence model")
        if r == 2:
            grid.flat[-1].text(0.5, 0.19, "The dependent-model curves coincide",
                               ha="center", va="center", fontsize=8)
        fig.supxlabel("Lag-one correlation matched by Markov and Beta–Bernoulli")
        fig.supylabel("Fixed-block probability (log scale)")
        save(fig, root, f"{r-1:02d}_fixed_block_r{r}")


def window_plot(root, rows):
    keys = list(dict.fromkeys((row["p"], row["rho"], row["r"]) for row in rows))
    fig, grid = plt.subplots(2, 2, figsize=(10, 6.65), layout="constrained", sharex=True)
    fig.suptitle("Probability of at least one qualifying failure run")
    for ax, (p, rho, r) in zip(grid.flat, keys):
        items = [row for row in rows if (row["p"], row["rho"], row["r"]) == (p, rho, r)
                 and row["N"] >= r]
        for model in MODELS:
            model_line(ax, [row["N"] for row in items], [float(row[model]) for row in items],
                       model)
        ax.set_title(f"p = {float(p):.0%},  ρ = {float(rho):.2f},  r = {r}")
        ax.set_yscale("log")
        ax.grid(axis="y", which="major")
        if ax is grid.flat[0]:
            ax.legend(frameon=False, loc="lower right")
            first = next(row for row in items if row["markov"] > row["beta"])
            ax.axvline(first["N"], color="#8397A5", linewidth=0.8, alpha=0.7)
            ax.annotate(f"First Markov > Beta: N = {first['N']}",
                        (first["N"], float(first["beta"])), (0.17, 0.24),
                        textcoords="axes fraction", fontsize=8, va="center",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                        arrowprops={"arrowstyle": "-", "color": "#8397A5"})
    fig.supxlabel("Number of observed batches, N")
    fig.supylabel("Window trigger probability (log scale)")
    save(fig, root, "05_window_by_horizon")


def maximum_plot(root, rows):
    p, rho, n = F(".05"), F(".20"), 100
    items = [row for row in rows if (row["p"], row["rho"], row["N"]) == (p, rho, n)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.1, 4.35), layout="constrained")
    fig.suptitle("Longest failure run over 100 batches")
    x = np.arange(9)
    for j, model in enumerate(MODELS):
        y = [float(row[f"{model}_pmf"]) for row in items[:8]]
        y += [float(items[8][f"{model}_ge_k"])]
        left.bar(x + (j - 1) * 0.24, y, 0.23, color=COLORS[model], label=LABELS[model])
        model_line(right, list(range(1, n + 1)),
                   [float(row[f"{model}_ge_k"]) for row in items[1:]], model)
    left.set(title="Probability mass", ylabel="Probability", xlabel="Longest run, k")
    left.set_xticks(x, [*range(8), "≥8"])
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(frameon=False)
    right.set(title="Upper tail", ylabel="Probability of longest run ≥ k",
              xlabel="Run-length threshold, k", xlim=(1, n), ylim=(1e-8, 1))
    right.set_yscale("log")
    for ax in (left, right):
        ax.grid(axis="y", which="major")
    save(fig, root, "06_maximum_distribution")


def format_discrete(ax, *, left, bottom):
    ax.set_yticks(range(len(P_GRID)), P_LABELS if left else [])
    ax.set_xticks(range(len(RHO_GRID)), RHO_LABELS if bottom else [])
    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xticks(np.arange(-0.5, len(RHO_GRID), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(P_GRID), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def gap_plot(root, rows):
    fig, grid = plt.subplots(2, 4, figsize=(11.7, 5.5), layout="constrained")
    fig.suptitle("Beta–Bernoulli minus Markov window trigger probability")
    lookup = {(row["p"], row["rho"], row["N"], row["r"]):
              100 * float(row["beta_minus_markov"]) for row in rows}
    limit = max(abs(v) for v in lookup.values())
    norm = SymLogNorm(linthresh=0.25, vmin=-limit, vmax=limit, base=10)
    for i, n in enumerate((20, 200)):
        for j, r in enumerate(R_GRID):
            ax = grid[i, j]
            values = [[lookup[p, rho, n, r] for rho in RHO_GRID] for p in P_GRID]
            plot = ax.imshow(values, cmap="RdBu_r", norm=norm, aspect="auto")
            ax.set_title(f"N = {n}, r = {r}")
            format_discrete(ax, left=j == 0, bottom=i == 1)
    cbar = fig.colorbar(plot, ax=grid, shrink=0.83, pad=0.022)
    cbar.set_label("Percentage-point difference")
    fig.supxlabel("Lag-one correlation, ρ")
    fig.supylabel("Marginal failure rate, p")
    save(fig, root, "07_window_difference_heatmap")


def decision_plot(root, rows):
    labels = {"both_below": "Both below", "markov_only": "Markov only",
              "beta_only": "Beta–Bernoulli only", "both_above": "Both meet threshold"}
    cmap = ListedColormap(["#E7EBEF", "#14739C", "#CB543C", "#E2B850"])
    norm = BoundaryNorm(np.arange(-0.5, 4, 1), 4)
    levels = {name: i for i, name in enumerate(labels)}
    lookup = {(row["p"], row["rho"], row["r"], row["threshold"]):
              levels[row["beta_markov_decision"]] for row in rows if row["N"] == 100}
    fig, grid = plt.subplots(2, 3, figsize=(10.1, 6.25))
    fig.subplots_adjust(left=0.092, right=0.988, top=0.87, bottom=0.18, wspace=0.115,
                        hspace=0.27)
    fig.suptitle("Management threshold decisions at N = 100")
    for i, r in enumerate((3, 5)):
        for j, threshold in enumerate(THRESHOLDS):
            ax = grid[i, j]
            cells = [[lookup[p, rho, r, threshold] for rho in RHO_GRID] for p in P_GRID]
            ax.imshow(cells, cmap=cmap, norm=norm, aspect="auto")
            ax.set_title(f"r = {r}, threshold = {float(threshold):.0%}")
            format_discrete(ax, left=j == 0, bottom=i == 1)
    fig.legend(handles=[Patch(color=cmap(i), label=name)
                        for i, name in enumerate(labels.values())], loc="lower center",
               bbox_to_anchor=(0.53, 0.018), frameon=False, ncol=4)
    fig.supxlabel("Lag-one correlation, ρ", y=0.09)
    fig.supylabel("Marginal failure rate, p")
    save(fig, root, "08_supplier_threshold_regions")


def boundary_plot(root, rows):
    fig, grid = plt.subplots(2, 3, figsize=(10.1, 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.109, right=0.988, top=0.87, bottom=0.18, wspace=0.115,
                        hspace=0.27)
    fig.suptitle("Marginal failure rate needed to meet each management threshold")
    for i, r in enumerate((3, 5)):
        for j, threshold in enumerate(THRESHOLDS):
            ax = grid[i, j]
            items = [row for row in rows if row["r"] == r and row["threshold"] == threshold]
            x = [float(row["rho"]) for row in items]
            curves = {}
            for model in ("markov", "beta"):
                curves[model] = np.array([
                    float((row[f"{model}_p_lower"] + row[f"{model}_p_upper"]) / 2)
                    for row in items])
                model_line(ax, x, curves[model], model)
            b, m = curves["beta"], curves["markov"]
            for active, color in ((m < b, COLORS["markov"]), (b < m, COLORS["beta"])):
                ax.fill_between(x, b, m, where=active, interpolate=True, color=color, alpha=0.17)
            ax.set_title(f"r = {r}, threshold = {float(threshold):.0%}")
            ax.set_ylim(0, 0.29)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", which="major")
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.54, 0.018), frameon=False, ncol=2)
    fig.supxlabel("Lag-one correlation, ρ", y=0.09)
    fig.supylabel("Threshold boundary for marginal failure rate, p")
    save(fig, root, "09_management_boundaries")


def all_figures(root, fixed, hits, curves, pmf, decisions, boundaries):
    root.mkdir(parents=True, exist_ok=True)
    style()
    fixed_plots(root, fixed)
    window_plot(root, curves)
    maximum_plot(root, pmf)
    gap_plot(root, hits)
    decision_plot(root, decisions)
    boundary_plot(root, boundaries)
