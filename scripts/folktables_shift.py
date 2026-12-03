"""Folktables distribution-shift protocol.

The framework's motivation rests on *shift-prone, multi-site* deployment,
but a standard run tunes and tests on the same distribution. Folktables is
natively partitioned by US state and survey year, giving real covariate /
label shift for free. This experiment tunes each inference-time method on a
*fit* distribution (one state+year) and evaluates the frozen method on one
or more *deploy* distributions (other states / years), answering:

  1. Utility guarantee transfer: does a method whose knob was selected under
     an AUROC tolerance on the fit split still respect it on deploy?
  2. Fairness transfer: does the fit-split fairness improvement survive?
  3. Coverage drift (deferral methods): does the achieved coverage move?

Mechanism (no engine changes): the base model is trained on the fit-state
train split, and for each deploy target we assemble a DatasetSplit whose
train/val come from the *fit* state (so all tuning happens on fit data) and
whose test comes from the *deploy* state. Running the normal pipeline on
that assembled split therefore tunes on fit and evaluates on deploy.

Requires the Folktables extra:  pip install -e '.[folktables]'

Usage:
    python scripts/folktables_shift.py \
        --task folktables_acs_income \
        --fit-state CA --fit-year 2018 \
        --deploy-states NY TX FL MI --deploy-year 2018 \
        --methods baseline cf_dro_kl_constrained deferral_delta postproc_ot_repair \
        --seeds 42 1337 \
        --out outputs/folktables_shift.csv \
        --plot outputs/plots/folktables_shift.png
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cft.datasets.base import DatasetSplit
from cft.datasets.registry import load_dataset


def _load_state(task: str, state: str, year: int, seed: int, raw_dir: str) -> DatasetSplit:
    return load_dataset(
        task, raw_dir=raw_dir, seed=seed,
        dataset_cfg={
            "name": task, "state": state, "year": year,
            "processed_dir": f"data/processed_shift/{task}_{state}_{year}",
            "extra_attributes": [],
        },
    )


def _assemble_fit_deploy(fit: DatasetSplit, deploy: DatasetSplit) -> DatasetSplit:
    """Train/val from the fit distribution; test from the deploy distribution.

    Column alignment: deploy test is reindexed to the fit feature columns so
    the trained preprocessor/model applies unchanged (this is exactly the
    real-deployment condition -- the model sees deploy data through the
    schema it was fit on).
    """
    cols = list(fit.X_train.columns)
    X_test = deploy.X_test.reindex(columns=cols)
    return dataclasses.replace(
        fit,
        X_test=X_test,
        y_test=deploy.y_test.reset_index(drop=True),
        A_test=deploy.A_test.reset_index(drop=True),
    )


def _run_pipeline_on_split(ds: DatasetSplit, method: str, seed: int,
                           min_group_n: int = 30) -> Dict[str, Any]:
    """Run one method on a pre-assembled split via the runtime, returning
    flat test metrics. Uses a temporary in-memory dataset registration."""
    import cft.runtime.base_cache as bc
    import cft.runtime.run as R
    from cft.methods.catalog import method_family, normalize_method_config

    cfg = {
        "seed": seed,
        "dataset": {"name": "__shift_inmem__"},
        "features": {"include_sensitive": True},
        "model": {"name": "hgb", "params": {}, "calibration": "none"},
        "threshold": {"strategy": "youden", "value": 0.5},
        "metrics": {"min_group_n": min_group_n, "compute_delta_baseline": True},
        "outputs": {"runs_dir": "outputs/_shift_tmp"},
    }
    # Monkeypatch load_dataset within run.py to return our assembled split.
    # Disable the base cache: the config is identical across deploy states but
    # the injected dataset differs, so cache hits would return stale artifacts.
    orig = R.load_dataset
    R.load_dataset = lambda *a, **k: ds  # type: ignore
    bc.clear_cache()
    try:
        metrics, _ = R._run_one(
            cfg, method,
            normalize_method_config_fn=normalize_method_config,
            method_family_fn=method_family,
        )
    finally:
        R.load_dataset = orig  # type: ignore
    return metrics


def _extract(metrics: Dict[str, Any]) -> Dict[str, float]:
    t = metrics.get("test", {})
    return {
        "auroc": float(t.get("auroc", np.nan)),
        "dp_gap": float(t.get("dp_gap", np.nan)),
        "eopp_gap": float(t.get("eopp_gap", np.nan)),
        "coverage": float(t.get("coverage", np.nan)) if t.get("coverage") is not None else np.nan,
        "worst_group_ece": float(t.get("worst_group_ece", np.nan)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="folktables_acs_income")
    ap.add_argument("--fit-state", default="CA")
    ap.add_argument("--fit-year", type=int, default=2018)
    ap.add_argument("--deploy-states", nargs="+", default=["NY", "TX", "FL"])
    ap.add_argument("--deploy-year", type=int, default=2018)
    ap.add_argument("--methods", nargs="+", default=[
        "baseline", "cf_dro_kl_constrained", "deferral_delta",
        "postproc_ot_repair", "postproc_eopp_slack",
    ])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--min-group-n", type=int, default=30)
    ap.add_argument("--out", default="outputs/folktables_shift.csv")
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    rows: List[dict] = []
    for seed in args.seeds:
        try:
            fit = _load_state(args.task, args.fit_state, args.fit_year, seed, args.raw_dir)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"Could not load fit state {args.fit_state}/{args.fit_year}: {exc}\n"
                "Folktables requires `pip install -e '.[folktables]'` and network "
                "access to the Census ACS files."
            )
        # Deploy targets, plus the fit state itself (in-distribution reference).
        targets: List[Tuple[str, int, DatasetSplit]] = [(args.fit_state, args.fit_year, fit)]
        for st in args.deploy_states:
            try:
                dep = _load_state(args.task, st, args.deploy_year, seed, args.raw_dir)
                targets.append((st, args.deploy_year, dep))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] deploy state {st}/{args.deploy_year} failed: {exc}")

        for method in args.methods:
            for (st, yr, dep) in targets:
                in_dist = (st == args.fit_state and yr == args.fit_year)
                ds = fit if in_dist else _assemble_fit_deploy(fit, dep)
                try:
                    metrics = _run_pipeline_on_split(ds, method, seed, args.min_group_n)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] {method} on {st}/{yr} failed: {exc}")
                    continue
                vals = _extract(metrics)
                rows.append({
                    "task": args.task, "method": method, "seed": seed,
                    "fit_state": args.fit_state, "fit_year": args.fit_year,
                    "deploy_state": st, "deploy_year": yr,
                    "in_distribution": in_dist, **vals,
                })
                print(f"{method:24s} {args.fit_state}->{st:3s}  "
                      f"AUROC={vals['auroc']:.3f}  EOgap={vals['eopp_gap']:.3f}  "
                      f"cov={vals['coverage'] if vals['coverage']==vals['coverage'] else float('nan'):.3f}"
                      f"{'  [in-dist]' if in_dist else ''}")

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {len(out)} rows -> {args.out}")

    if len(out):
        # Transfer summary: for each method, in-distribution vs mean deploy.
        summ = []
        for method, sub in out.groupby("method"):
            ind = sub[sub["in_distribution"]]
            dep = sub[~sub["in_distribution"]]
            if len(ind) and len(dep):
                summ.append({
                    "method": method,
                    "auroc_in": ind["auroc"].mean(),
                    "auroc_deploy": dep["auroc"].mean(),
                    "auroc_drop": ind["auroc"].mean() - dep["auroc"].mean(),
                    "eopp_in": ind["eopp_gap"].mean(),
                    "eopp_deploy": dep["eopp_gap"].mean(),
                    "eopp_transfer": dep["eopp_gap"].mean() - ind["eopp_gap"].mean(),
                })
        summ_df = pd.DataFrame(summ)
        print("\nIn-distribution vs deployed (mean over deploy states/seeds):")
        print(summ_df.round(4).to_string(index=False))

        if args.plot and len(summ_df):
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            ax1.bar(summ_df["method"], summ_df["auroc_drop"], color="tab:orange")
            ax1.axhline(0, color="grey", lw=0.5)
            ax1.set_ylabel("AUROC drop (in-dist − deploy)")
            ax1.set_title("Utility degradation under shift")
            ax1.tick_params(axis="x", rotation=30)
            ax2.bar(summ_df["method"], summ_df["eopp_transfer"], color="tab:blue")
            ax2.axhline(0, color="grey", lw=0.5)
            ax2.set_ylabel("EO gap change (deploy − in-dist; ↑ worse)")
            ax2.set_title("Fairness transfer under shift")
            ax2.tick_params(axis="x", rotation=30)
            Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(args.plot, dpi=150)
            print(f"wrote plot -> {args.plot}")


if __name__ == "__main__":
    main()
