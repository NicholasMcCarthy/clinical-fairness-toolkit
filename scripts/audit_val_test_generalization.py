"""Validation -> test generalization audit for tuned inference-time methods.

Tuned methods (cf_dro_kl_constrained, cf_avg with learned/conditional
weights, and any others selected on a validation fairness metric under a
utility tolerance) are exposed to a winner's-curse: the selected knob looks
good on validation partly because sampling noise favored it. This script
quantifies how much of the validation improvement survives on test, and
whether the utility (epsilon) constraint still holds there.

For every run of an audited method it locates the matching baseline run
(same dataset, model, seed) and reports:

- val/test fairness gap for method and baseline, and the improvement on
  each split (baseline_gap - method_gap);
- shrinkage = test_improvement / val_improvement (1.0 = fully generalizes,
  0 = none, negative = got worse on test);
- utility drop on val and test vs baseline, and whether the configured
  epsilon still holds on test (`eps_holds_test`).

Usage:
    python scripts/audit_val_test_generalization.py --runs outputs/runs \
        --out outputs/val_test_audit.csv [--plot outputs/plots/val_test_audit.png] \
        [--methods cf_dro_kl_constrained cf_avg] [--fairness-metric eopp_gap]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# All data-adaptive methods whose validation performance may be optimistically
# biased by fitting/selection on the same validation fold.  The audit script
# measures val->test shrinkage, sign-reversal, and constraint transfer.
DEFAULT_METHODS = [
    # CF methods with validation-fitted parameters
    "cf_avg",                   # learned/conditional weights fit on val
    # Threshold postproc with validation-optimised operating points
    "postproc_dp_slack_opt",
    "postproc_eopp_slack_opt",
    "postproc_eodds_slack_opt",
    "postproc_dp_reject_error_opt",
    "postproc_eopp_reject_error_opt",
    "postproc_eodds_reject_error_opt",
    "postproc_dp_slack_reject_error_opt",
    "postproc_eopp_slack_reject_error_opt",
    "postproc_eodds_slack_reject_error_opt",
    # Score repair / multi-group with val-fitted maps
    "postproc_ot_repair",
    "postproc_score_projection",
    "postproc_fst",
    "postproc_fairprojection",
    "postproc_multicalib",
    "postproc_multiaccuracy",
    "postproc_recalibrate_group",
    # External baselines with val-fitted thresholds
    "fairlearn_dp",
    "fairlearn_eopp",
    "fairlearn_eodds",
    # Delta-aware threshold (val-fitted)
    "thresh_delta_aware",
]


def _load_runs(runs_dir: str) -> pd.DataFrame:
    rows = []
    for mp in sorted(Path(runs_dir).glob("*/metrics.json")):
        try:
            m = json.loads(mp.read_text())
        except Exception:
            continue
        rows.append(
            {
                "run_id": m.get("run_id", mp.parent.name),
                "dataset": m.get("dataset"),
                "model": m.get("model"),
                "method": m.get("method"),
                "seed": m.get("seed"),
                "method_params": m.get("method_params", {}),
                "val": m.get("val", {}),
                "test": m.get("test", {}),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/val_test_audit.csv")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--fairness-metric", default="eopp_gap")
    ap.add_argument("--utility-metric", default="auroc")
    args = ap.parse_args()

    df = _load_runs(args.runs)
    if df.empty:
        raise SystemExit(f"no runs found under {args.runs}")

    base = df[df["method"] == "baseline"].set_index(["dataset", "model", "seed"])
    fm, um = args.fairness_metric, args.utility_metric
    rows = []
    for _, r in df[df["method"].isin(args.methods)].iterrows():
        key = (r["dataset"], r["model"], r["seed"])
        if key not in base.index:
            continue
        b = base.loc[key]
        if isinstance(b, pd.DataFrame):
            b = b.iloc[0]
        params = r["method_params"] or {}
        # only audit tuned variants of cf_avg
        if r["method"] == "cf_avg" and str(params.get("weights", "")) not in {"learned", "conditional"}:
            continue

        def g(block, key_, src):
            v = (src or {}).get(key_, np.nan)
            try:
                return float(v)
            except (TypeError, ValueError):
                return np.nan

        row = {
            "run_id": r["run_id"],
            "dataset": r["dataset"],
            "model": r["model"],
            "method": r["method"],
            "seed": r["seed"],
            "epsilon": params.get("epsilon", np.nan),
            "tau_selected": params.get("tau_selected", np.nan),
            # cf_dro_kl_constrained falls back to baseline when no tau is
            # utility-feasible (tau_selected None). Such runs have zero
            # improvement by construction and should be reported as
            # fallbacks, not as generalization evidence.
            "fallback": params.get("tau_selected", "n/a") is None,
        }
        for split in ("val", "test"):
            mg = g(split, fm, r[split])
            bg = g(split, fm, b[split])
            mu = g(split, um, r[split])
            bu = g(split, um, b[split])
            row[f"{split}_{fm}"] = mg
            row[f"{split}_baseline_{fm}"] = bg
            row[f"{split}_improvement"] = bg - mg
            row[f"{split}_{um}_drop"] = bu - mu
        vi, ti = row["val_improvement"], row["test_improvement"]
        row["shrinkage"] = (ti / vi) if (np.isfinite(vi) and abs(vi) > 1e-9) else np.nan
        eps = row["epsilon"]
        row["eps_holds_test"] = (
            bool(row[f"test_{um}_drop"] <= float(eps) + 1e-9)
            if (eps is not None and np.isfinite(float(eps) if eps is not None else np.nan))
            else None
        )
        rows.append(row)

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} audited runs -> {args.out}")
    if len(out):
        ok = out["eps_holds_test"].dropna()
        if len(ok):
            print(f"epsilon holds on test: {int(ok.sum())}/{len(ok)} runs")
        nfb = int(out["fallback"].fillna(False).sum())
        if nfb:
            print(f"fallback-to-baseline runs (no feasible tau): {nfb}/{len(out)}")
        sh = out.loc[~out["fallback"].fillna(False), "shrinkage"].dropna()
        if len(sh):
            print(f"median shrinkage (test/val improvement, non-fallback): {np.median(sh):.2f}")

    if args.plot and len(out):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        for method, sub in out.groupby("method"):
            ax.scatter(sub["val_improvement"], sub["test_improvement"], label=method, alpha=0.7)
        lim = np.nanmax(np.abs(out[["val_improvement", "test_improvement"]].to_numpy())) * 1.1
        lim = 0.05 if not np.isfinite(lim) else lim
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=1, label="no shrinkage")
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlabel(f"validation improvement ({args.fairness_metric})")
        ax.set_ylabel(f"test improvement ({args.fairness_metric})")
        ax.set_title("Validation -> test generalization of tuned methods")
        ax.legend()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"wrote plot -> {args.plot}")


if __name__ == "__main__":
    main()
