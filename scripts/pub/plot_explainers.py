"""Lay/clinical explanatory schematic figures for the publication primer.

Produces small, self-contained conceptual diagrams (illustrative synthetic
data, not benchmark results):

  explainer_dp_eo_eodds.png     -- what DP vs EO vs EOdds each equalise
  explainer_thresholding.png    -- clinical per-group decision thresholds
  explainer_gap_change.png      -- levelling up vs levelling down
  explainer_score_transform.png -- optimal score transformation (logit tilt)
  explainer_optimal_transport.png -- OT quantile matching for score repair

Usage:
  python scripts/pub/plot_explainers.py --outdir outputs/plots/explainers
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Group colours (colour-blind friendly-ish) and semantic colours.
C_A = "#1f77b4"   # group A / advantaged
C_B = "#d62728"   # group B / disadvantaged
C_UP = "#2ca02c"
C_DOWN = "#d62728"
C_NEUTRAL = "#7f7f7f"


def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def _save(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", outdir / name)


# ---------------------------------------------------------------------------
def fig_dp_eo_eodds(outdir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    groups = ["Group A", "Group B"]
    x = np.arange(2)

    # Demographic parity: selection rate P(yhat=1)
    ax = axes[0]
    ax.bar(x, [0.55, 0.30], color=[C_A, C_B], width=0.6)
    ax.set_title("Demographic parity")
    ax.set_ylabel("P(predicted positive)")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(0, 1)
    ax.annotate("equalise\nselection rate", (0.5, 0.85), ha="center",
                fontsize=9, color=C_NEUTRAL)

    # Equal opportunity: TPR among truly positive
    ax = axes[1]
    ax.bar(x, [0.80, 0.55], color=[C_A, C_B], width=0.6)
    ax.set_title("Equal opportunity")
    ax.set_ylabel("TPR (recall | truly positive)")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(0, 1)
    ax.annotate("equalise TPR\n(among the sick)", (0.5, 0.9), ha="center",
                fontsize=9, color=C_NEUTRAL)

    # Equalized odds: TPR and FPR
    ax = axes[2]
    w = 0.35
    ax.bar(x - w / 2, [0.80, 0.55], width=w, color=[C_A, C_B], label="TPR")
    ax.bar(x + w / 2, [0.30, 0.15], width=w, color=[C_A, C_B], alpha=0.45,
           hatch="//")
    ax.set_title("Equalized odds")
    ax.set_ylabel("rate")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(0, 1)
    ax.annotate("equalise TPR\nand FPR", (0.5, 0.9), ha="center",
                fontsize=9, color=C_NEUTRAL)
    ax.text(0.02, 0.30, "solid = TPR", fontsize=7, color=C_NEUTRAL)
    ax.text(0.02, 0.22, "hatched = FPR", fontsize=7, color=C_NEUTRAL)

    fig.suptitle("Three group-fairness criteria: what each one equalises",
                 y=1.03, fontsize=12)
    _save(fig, outdir, "explainer_dp_eo_eodds.png")


# ---------------------------------------------------------------------------
def fig_thresholding(outdir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    x = np.linspace(0, 1, 400)
    # predicted-risk densities among truly-positive patients, by group
    a = _gauss(x, 0.62, 0.13)
    b = _gauss(x, 0.42, 0.13)

    def draw(ax, tA, tB, title):
        ax.fill_between(x, a, color=C_A, alpha=0.30)
        ax.fill_between(x, b, color=C_B, alpha=0.30)
        ax.plot(x, a, color=C_A, lw=1.5, label="Group A (sick)")
        ax.plot(x, b, color=C_B, lw=1.5, label="Group B (sick)")
        ax.axvline(tA, color=C_A, ls="--", lw=1.8)
        ax.axvline(tB, color=C_B, ls="--", lw=1.8)
        # sensitivity = area to the right of threshold
        tprA = np.trapz(a[x >= tA], x[x >= tA]) / np.trapz(a, x)
        tprB = np.trapz(b[x >= tB], x[x >= tB]) / np.trapz(b, x)
        ax.set_title(title)
        ax.set_xlabel("predicted risk score")
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.annotate(f"TPR$_A$={tprA:.2f}", (tA, max(a) * 0.95),
                    color=C_A, fontsize=9, ha="left")
        ax.annotate(f"TPR$_B$={tprB:.2f}", (tB, max(b) * 0.70),
                    color=C_B, fontsize=9, ha="right")

    draw(axes[0], 0.5, 0.5, "Single global threshold\n(unequal sensitivity)")
    draw(axes[1], 0.55, 0.36, "Group-specific thresholds\n(equalised sensitivity)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Clinical thresholding: moving the bar per group to equalise recall",
                 y=1.02, fontsize=12)
    _save(fig, outdir, "explainer_thresholding.png")


# ---------------------------------------------------------------------------
def fig_gap_change(outdir: Path):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    labels = ["Baseline", "Levelled\nUP (good)", "Levelled\nDOWN (bad)"]
    adv = [0.85, 0.85, 0.60]
    dis = [0.60, 0.85, 0.60]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, adv, width=w, color=C_A, label="Advantaged group")
    ax.bar(x + w / 2, dis, width=w, color=C_B, label="Disadvantaged group")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("TPR (recall)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    # arrows showing the movement
    ax.annotate("", xy=(1 + w / 2, 0.85), xytext=(1 + w / 2, 0.60),
                arrowprops=dict(arrowstyle="->", color=C_UP, lw=2))
    ax.annotate("raise\ndisadvantaged", (1 + w / 2 + 0.05, 0.72), color=C_UP,
                fontsize=8)
    ax.annotate("", xy=(2 - w / 2, 0.60), xytext=(2 - w / 2, 0.85),
                arrowprops=dict(arrowstyle="->", color=C_DOWN, lw=2))
    ax.annotate("lower\nadvantaged", (2 - w / 2 - 0.72, 0.72), color=C_DOWN,
                fontsize=8)
    ax.legend(loc="lower center", frameon=False, ncol=2)
    ax.set_title("Closing a gap two ways: both reach parity, only one helps patients")
    _save(fig, outdir, "explainer_gap_change.png")


# ---------------------------------------------------------------------------
def fig_score_transform(outdir: Path):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.linspace(0, 1, 400)
    a0 = _gauss(x, 0.60, 0.12)
    b0 = _gauss(x, 0.38, 0.12)
    target = 0.49
    a1 = _gauss(x, target, 0.12)
    b1 = _gauss(x, target, 0.12)
    ax.plot(x, a0, color=C_A, ls="--", lw=1.4, alpha=0.7, label="Group A (original)")
    ax.plot(x, b0, color=C_B, ls="--", lw=1.4, alpha=0.7, label="Group B (original)")
    ax.plot(x, a1, color=C_A, lw=2.0, label="Group A (transformed)")
    ax.plot(x, b1, color=C_B, lw=2.0, label="Group B (transformed)")
    ax.axvline(target, color=C_NEUTRAL, ls=":", lw=1.2)
    ax.annotate("common\ntarget mean", (target + 0.01, max(a1) * 0.9),
                color=C_NEUTRAL, fontsize=8)
    ax.annotate("", xy=(target, max(a0) * 0.4), xytext=(0.60, max(a0) * 0.4),
                arrowprops=dict(arrowstyle="->", color=C_A, lw=1.5))
    ax.annotate("", xy=(target, max(b0) * 0.4), xytext=(0.38, max(b0) * 0.4),
                arrowprops=dict(arrowstyle="->", color=C_B, lw=1.5))
    ax.set_yticks([]); ax.set_xlim(0, 1)
    ax.set_xlabel("risk score")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title("Optimal score transformation: a minimal per-group tilt to a shared mean")
    _save(fig, outdir, "explainer_score_transform.png")


# ---------------------------------------------------------------------------
def fig_optimal_transport(outdir: Path):
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.linspace(0, 1, 400)
    # CDFs of two group score distributions
    from math import erf
    def cdf(x, mu, sd):
        return 0.5 * (1 + np.array([erf((xi - mu) / (sd * np.sqrt(2))) for xi in x]))
    Fa = cdf(x, 0.58, 0.13)   # source group
    Fb = cdf(x, 0.40, 0.13)   # target group
    ax.plot(x, Fa, color=C_A, lw=2, label="Source group CDF")
    ax.plot(x, Fb, color=C_B, lw=2, label="Target group CDF")
    # quantile-matching arrows at several probability levels
    for q in [0.25, 0.5, 0.75]:
        xa = x[np.argmin(np.abs(Fa - q))]
        xb = x[np.argmin(np.abs(Fb - q))]
        ax.annotate("", xy=(xb, q), xytext=(xa, q),
                    arrowprops=dict(arrowstyle="->", color=C_NEUTRAL, lw=1.6))
        ax.scatter([xa, xb], [q, q], s=18, color=[C_A, C_B], zorder=3)
    ax.set_xlabel("risk score"); ax.set_ylabel("cumulative probability")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Optimal transport: map each score to the matching quantile of the target")
    _save(fig, outdir, "explainer_optimal_transport.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="outputs/plots/explainers")
    args = ap.parse_args()
    _style()
    outdir = Path(args.outdir)
    fig_dp_eo_eodds(outdir)
    fig_thresholding(outdir)
    fig_gap_change(outdir)
    fig_score_transform(outdir)
    fig_optimal_transport(outdir)


if __name__ == "__main__":
    main()
