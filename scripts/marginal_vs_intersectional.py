"""Marginal-vs-intersectional interference experiment (fairness gerrymandering).

Mitigating a disparity on one *marginal* sensitive attribute (e.g. sex) can
leave -- or even worsen -- the disparity on an *intersection* (e.g. sex x
race), because the adjustment optimizes for the marginal groups without
regard to the cells inside them (Kearns et al. 2018). This script measures
that effect directly: for each dataset with two sensitive attributes, it
runs each mitigation *targeted at the primary marginal attribute* and
records the resulting change in both the marginal gap (which should shrink)
and the intersectional gap (which may not).

It is a self-contained experiment: it constructs and runs its own configs
via the existing CLI, then summarizes the marginal vs intersectional gaps
from the produced metrics.json files.

Datasets used (those with a natural secondary attribute); override with
--datasets. Each entry is (name, primary_attr, secondary_attr, label,
extra_config). Datasets that require downloads unavailable in your
environment are skipped with a warning.

Usage:
    python scripts/marginal_vs_intersectional.py \
        --out outputs/marginal_intersectional.csv \
        --plot outputs/plots/marginal_intersectional.png \
        [--datasets adult support2] [--methods postproc_eopp_slack fairlearn_eopp] \
        [--seeds 42 1337] [--runs-dir outputs/mvi_runs]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

# name -> (primary, secondary, label, extra dataset cfg)
DATASET_SPECS: Dict[str, Tuple[str, str, str, dict]] = {
    "adult": ("sex", "race", "income", {}),
    "support2": ("sex", "race", "hospdead", {}),
    "diabetes_uci": ("gender", "race", "readmitted", {}),
    "folktables_acs_income": ("SEX", "RAC1P", "label", {}),
    "heart_failure_clinical": ("sex", "smoking", "DEATH_EVENT", {}),
}

# Mitigations that target a single (primary) attribute; the point is to show
# that fixing the marginal attribute does not fix the intersection.
DEFAULT_METHODS = [
    "postproc_eopp_slack",
    "postproc_dp_randomized",
    "cf_avg",
    "postproc_ot_repair",
    "fairlearn_eopp",
]


def _make_cfg(dataset: str, primary: str, secondary: str, label: str,
              extra: dict, method: str, seed: int, runs_dir: str) -> dict:
    ds_cfg = {"name": dataset, "sensitive_attr": primary, "label": label,
              "extra_attributes": [secondary], **extra}
    return {
        "seed": seed,
        "dataset": ds_cfg,
        "features": {"include_sensitive": True},
        "model": {"name": "logreg", "params": {}, "calibration": "none"},
        "threshold": {"strategy": "youden", "value": 0.5},
        "metrics": {"min_group_n": 30,
                    "secondary_sensitive": [secondary],
                    "intersectional": [[primary, secondary]]},
        "method": {"name": method, "params": {}},
        "outputs": {"runs_dir": runs_dir, "results_csv": f"{runs_dir}/results.csv"},
    }


def _run(cfg: dict, method: str) -> Optional[dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(cfg, fh)
        cfg_path = fh.name
    proc = subprocess.run(
        [sys.executable, "-m", "cft.cli", "run", "--config", cfg_path, "--method", method],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr[-300:]}
    # Find the freshest run dir under runs_dir matching this method.
    runs_dir = Path(cfg["outputs"]["runs_dir"])
    latest = None
    for md in runs_dir.glob("*/metrics.json"):
        m = json.loads(md.read_text())
        if m.get("method") == method:
            if latest is None or md.stat().st_mtime > latest[0]:
                latest = (md.stat().st_mtime, m)
    return latest[1] if latest else {"error": "no metrics produced"}


def _gaps(metrics: dict, primary: str, secondary: str, gapkey: str) -> Tuple[float, float]:
    """Return (marginal_gap on primary, intersectional_gap on primary x secondary)."""
    t = metrics.get("test", {})
    marginal = float(t.get(gapkey, float("nan")))
    inter_name = f"{primary}|{secondary}"
    extra = t.get("extra_sensitive", {})
    inter = float(extra.get(inter_name, {}).get(gapkey, float("nan"))) if isinstance(extra, dict) else float("nan")
    return marginal, inter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/marginal_intersectional.csv")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DATASET_SPECS.keys()))
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    ap.add_argument("--gapkey", default="eopp_gap")
    ap.add_argument("--runs-dir", default="outputs/mvi_runs")
    ap.add_argument("--custom-csv", default=None,
                    help="Path to a CSV to run as a 'custom' dataset (requires "
                         "--primary/--secondary/--label/--label-positive).")
    ap.add_argument("--custom-test-csv", default=None)
    ap.add_argument("--primary", default=None, help="Primary sensitive column (custom)")
    ap.add_argument("--secondary", default=None, help="Secondary sensitive column (custom)")
    ap.add_argument("--label", default=None, help="Label column (custom)")
    ap.add_argument("--label-positive", default=None, help="Positive label value (custom)")
    args = ap.parse_args()

    # Register an ad-hoc custom dataset spec if a CSV was provided.
    if args.custom_csv:
        if not (args.primary and args.secondary and args.label):
            ap.error("--custom-csv requires --primary, --secondary, and --label")
        extra = {"name": "custom", "train_csv": args.custom_csv}
        if args.custom_test_csv:
            extra["test_csv"] = args.custom_test_csv
        if args.label_positive is not None:
            extra["label_positive"] = args.label_positive
        DATASET_SPECS["custom"] = (args.primary, args.secondary, args.label, extra)
        if args.datasets == list(DATASET_SPECS.keys())[:-1] or "custom" not in args.datasets:
            args.datasets = ["custom"]

    rows: List[dict] = []
    for dataset in args.datasets:
        if dataset not in DATASET_SPECS:
            print(f"[skip] unknown dataset {dataset}")
            continue
        primary, secondary, label, extra = DATASET_SPECS[dataset]
        for seed in args.seeds:
            # Baseline first, for the reference gaps.
            base_cfg = _make_cfg(dataset, primary, secondary, label, extra, "baseline", seed, args.runs_dir)
            base = _run(base_cfg, "baseline")
            if not base or "error" in base:
                print(f"[skip] {dataset} seed={seed}: baseline failed "
                      f"({base.get('error','?') if base else 'none'})")
                break  # dataset unavailable; skip remaining seeds
            bm, bi = _gaps(base, primary, secondary, args.gapkey)

            for method in args.methods:
                cfg = _make_cfg(dataset, primary, secondary, label, extra, method, seed, args.runs_dir)
                m = _run(cfg, method)
                if not m or "error" in m:
                    print(f"[warn] {dataset}/{method} seed={seed} failed")
                    continue
                mm, mi = _gaps(m, primary, secondary, args.gapkey)
                rows.append({
                    "dataset": dataset, "method": method, "seed": seed,
                    "primary": primary, "secondary": secondary, "gapkey": args.gapkey,
                    "marginal_gap_base": bm, "marginal_gap": mm,
                    "intersectional_gap_base": bi, "intersectional_gap": mi,
                    "marginal_delta": mm - bm,             # <0 = improved
                    "intersectional_delta": mi - bi,       # >0 = worsened
                    "interference": (mi - bi) - (mm - bm), # >0 = intersection worse than marginal
                })
                print(f"{dataset:22s} {method:22s} seed={seed}  "
                      f"marg {bm:.3f}->{mm:.3f}  inter {bi:.3f}->{mi:.3f}")

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {len(out)} rows -> {args.out}")

    if len(out):
        agg = (out.groupby(["dataset", "method"])
               [["marginal_delta", "intersectional_delta", "interference"]]
               .mean().reset_index())
        # Cases where marginal improved but intersection worsened (the headline).
        gerry = agg[(agg["marginal_delta"] < -0.01) & (agg["intersectional_delta"] > 0.01)]
        if len(gerry):
            print("\nFairness gerrymandering (marginal improved, intersection worsened):")
            print(gerry.round(3).to_string(index=False))
        else:
            print("\nNo clear marginal-improve / intersection-worsen cases at this tolerance.")

        if args.plot:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7, 6))
            ax.axhline(0, color="grey", lw=0.5)
            ax.axvline(0, color="grey", lw=0.5)
            for method, sub in agg.groupby("method"):
                ax.scatter(sub["marginal_delta"], sub["intersectional_delta"], label=method, s=60, alpha=0.8)
            lim = float(np.nanmax(np.abs(agg[["marginal_delta", "intersectional_delta"]].to_numpy()))) * 1.15
            lim = 0.1 if not np.isfinite(lim) or lim == 0 else lim
            ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="equal change")
            ax.fill_between([-lim, 0], [0, 0], [lim, lim], color="tab:red", alpha=0.08)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.set_xlabel(f"marginal {args.gapkey} change (← improves)")
            ax.set_ylabel(f"intersectional {args.gapkey} change (↑ worsens)")
            ax.set_title("Marginal mitigation vs intersectional harm\n(upper-left shaded = gerrymandering)")
            ax.legend(fontsize=8)
            Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(args.plot, dpi=150)
            print(f"wrote plot -> {args.plot}")


if __name__ == "__main__":
    main()
