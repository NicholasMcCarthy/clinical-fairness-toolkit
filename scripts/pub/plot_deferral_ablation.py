"""Deferral-signal ablation figures.

Compares abstention signals at matched coverage from results.csv:
deferral_delta (signal: flip / transport), deferral_uncertainty
(signal: margin / entropy), deferral_error_risk, and the deferral_random
null control. Any fairness gain also achieved by random deferral at the
same coverage is a coverage artifact, not a property of the signal.

Produces, per dataset:
  1. coverage vs fairness-gap curves, one line per signal, with the
     baseline (coverage=1.0) as an anchor point;
  2. coverage vs AUROC (retained subset) curves;
  3. per-group deferral-rate bars (from defer_rate_group__ columns) --
     the Jones et al. (2021) disparity-magnification check.

Usage:
    python scripts/plot_deferral_ablation.py --results outputs/results.csv \
        --outdir outputs/plots/deferral_ablation [--fairness-metric eopp_gap]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFERRAL_METHODS = {"deferral_delta", "deferral_uncertainty", "deferral_error_risk", "deferral_random"}


def _extract_param(row: pd.Series, key: str, default: str = "") -> str:
    """Extract a method parameter from the test_method_* columns or from
    the method_params JSON blob."""
    col = f"test_method_{key}"
    if col in row.index:
        val = row.get(col)
        if pd.notna(val) and str(val) != "nan":
            return str(val)
    # Fallback: parse method_params JSON
    mp = row.get("method_params")
    if isinstance(mp, str):
        try:
            import json
            d = json.loads(mp)
            if key in d:
                return str(d[key])
        except (json.JSONDecodeError, TypeError):
            pass
    return default


def _signal_label(row: pd.Series) -> str:
    m = row["method"]
    if m == "deferral_delta":
        sig = _extract_param(row, "signal", "flip")
        return f"delta ({sig})"
    if m == "deferral_uncertainty":
        sig = _extract_param(row, "signal", "margin")
        return f"uncertainty ({sig})"
    if m == "deferral_error_risk":
        rm = _extract_param(row, "risk_mode", "balanced")
        return f"error risk ({rm})"
    return "random (control)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results.csv")
    ap.add_argument("--outdir", default="outputs/plots/deferral_ablation")
    ap.add_argument("--fairness-metric", default="eopp_gap")
    args = ap.parse_args()

    df = pd.read_csv(args.results)
    fm_col = f"test_{args.fairness_metric}"
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    d = df[df["method"].isin(DEFERRAL_METHODS)].copy()
    if d.empty:
        print("[plot_deferral_ablation] no deferral runs in results.csv; skipping")
        return
    d["signal"] = d.apply(_signal_label, axis=1)
    base = df[df["method"] == "baseline"]

    for dataset, sub in d.groupby("dataset"):
        b = base[base["dataset"] == dataset]
        b_gap = float(b[fm_col].mean()) if len(b) else np.nan
        b_auc = float(b["test_auroc"].mean()) if len(b) else np.nan

        # (1) coverage vs fairness gap, (2) coverage vs AUROC
        for ycol, yname, anchor, fname in [
            (fm_col, args.fairness_metric, b_gap, f"{dataset}_coverage_vs_{args.fairness_metric}.png"),
            ("test_auroc", "AUROC (retained)", b_auc, f"{dataset}_coverage_vs_auroc.png"),
        ]:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for sig, grp in sub.groupby("signal"):
                g = grp.groupby("test_coverage")[ycol].agg(["mean", "std"]).reset_index()
                g = g.sort_values("test_coverage")
                style = dict(marker="o")
                if "random" in sig:
                    style = dict(marker="s", linestyle="--", color="grey")
                ax.errorbar(g["test_coverage"], g["mean"], yerr=g["std"], label=sig, capsize=2, **style)
            if np.isfinite(anchor):
                ax.scatter([1.0], [anchor], marker="*", s=140, color="black", zorder=5, label="baseline (cov=1)")
            ax.set_xlabel("coverage (fraction automated)")
            ax.set_ylabel(yname)
            ax.set_title(f"{dataset}: deferral-signal ablation")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(outdir / fname, dpi=300, bbox_inches="tight")
            plt.close(fig)

        # (3) per-group deferral rates
        rate_cols = [c for c in sub.columns if c.startswith("test_defer_rate_group__")]
        if rate_cols:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            labels = [c.replace("test_defer_rate_group__", "") for c in rate_cols]
            signals = sorted(sub["signal"].unique())
            width = 0.8 / max(len(signals), 1)
            x = np.arange(len(rate_cols))
            for i, sig in enumerate(signals):
                grp = sub[sub["signal"] == sig]
                means = [grp[c].mean() for c in rate_cols]
                ax.bar(x + i * width, means, width=width, label=sig)
            ax.set_xticks(x + 0.4 - width / 2)
            ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_ylabel("deferral rate")
            ax.set_title(f"{dataset}: per-group deferral rates (disparity check)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(outdir / f"{dataset}_defer_rate_by_group.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    print(f"figures -> {outdir}")


if __name__ == "__main__":
    main()
