"""Direction-of-gap-closure analysis (leveling up vs leveling down).

A fairness gap can close two ways: by *raising* the disadvantaged group
toward the advantaged one (leveling up) or by *lowering* the advantaged
group toward the disadvantaged one (leveling down; Mittelstadt, Wachter &
Russell 2023). Standard benchmarks report only the gap magnitude, so the
two are indistinguishable -- yet in clinical risk prediction, closing an
access gap by *lowering* the advantaged group's true-positive rate means
denying care, not extending it.

For each method run this script recovers, per sensitive group, the change
in true-positive rate and positive (flag) rate relative to the matched
baseline (same dataset, model, seed), then classifies how any gap change
was achieved:

  - leveling_up:    disadvantaged group's TPR rises more than advantaged
  - leveling_down:  advantaged group's TPR falls (toward the disadvantaged)
  - mixed:          both move materially in the fairness-improving direction
  - widened:        the gap grew

"Advantaged" / "disadvantaged" are defined by baseline TPR (highest vs
lowest group). Works on the retained (non-deferred) subset for deferral
methods.

Usage:
    python scripts/gap_closure_direction.py --runs outputs/runs \
        --out outputs/gap_closure.csv [--plot outputs/plots/gap_closure.png] \
        [--metric tpr]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _group_rates(df: pd.DataFrame, min_group_n: int) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    a = df["A"].astype(str).to_numpy()
    y = df["y"].to_numpy(dtype=int)
    yhat = df["yhat"].to_numpy(dtype=int)
    for g in np.unique(a):
        m = a == g
        n = int(m.sum())
        if n < max(min_group_n, 1):
            continue
        pos = y[m] == 1
        tpr = float(yhat[m][pos].mean()) if pos.any() else float("nan")
        out[str(g)] = {
            "n": n,
            "tpr": tpr,
            "pos_rate": float(yhat[m].mean()),
            "base_rate": float(pos.mean()),
        }
    return out


def _load_preds(run_dir: Path, split: str) -> Optional[pd.DataFrame]:
    pp = run_dir / "preds.parquet"
    if not pp.exists():
        return None
    df = pd.read_parquet(pp)
    if "split" in df.columns:
        df = df[df["split"] == split]
    if "deferred" in df.columns:
        df = df[~df["deferred"].fillna(False).astype(bool)]
    if len(df) == 0 or not {"y", "yhat", "A"}.issubset(df.columns):
        return None
    return df


def _classify(base: Dict[str, Dict[str, float]], meth: Dict[str, Dict[str, float]], metric: str) -> dict:
    groups = [g for g in base if g in meth and np.isfinite(base[g][metric]) and np.isfinite(meth[g][metric])]
    if len(groups) < 2:
        return {"direction": "undetermined", "gap_base": np.nan, "gap_method": np.nan}

    # Advantaged = highest baseline metric; disadvantaged = lowest.
    adv = max(groups, key=lambda g: base[g][metric])
    dis = min(groups, key=lambda g: base[g][metric])
    gap_base = base[adv][metric] - base[dis][metric]
    gap_method = meth[adv][metric] - meth[dis][metric]

    d_adv = meth[adv][metric] - base[adv][metric]
    d_dis = meth[dis][metric] - base[dis][metric]

    tol = 0.01
    if gap_method >= gap_base - tol:
        direction = "widened" if gap_method > gap_base + tol else "unchanged"
    else:
        up = d_dis > tol      # disadvantaged rose
        down = d_adv < -tol   # advantaged fell
        if up and not down:
            direction = "leveling_up"
        elif down and not up:
            direction = "leveling_down"
        elif up and down:
            direction = "mixed"
        else:
            direction = "reordered"

    return {
        "direction": direction,
        "advantaged_group": adv,
        "disadvantaged_group": dis,
        "gap_base": float(gap_base),
        "gap_method": float(gap_method),
        "delta_advantaged": float(d_adv),
        "delta_disadvantaged": float(d_dis),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/gap_closure.csv")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--metric", default="tpr", choices=["tpr", "pos_rate"])
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()

    # Index runs; recover baselines per (dataset, model, seed).
    runs = []
    for md in sorted(Path(args.runs).glob("*/metrics.json")):
        try:
            m = json.loads(md.read_text())
        except Exception:
            continue
        min_group_n = 0
        cfgp = md.parent / "config.json"
        if cfgp.exists():
            try:
                min_group_n = int(json.loads(cfgp.read_text()).get("metrics", {}).get("min_group_n", 0))
            except Exception:
                pass
        runs.append((md.parent, m, min_group_n))

    baselines: Dict[tuple, Dict[str, Dict[str, float]]] = {}
    for run_dir, m, mgn in runs:
        if m.get("method") != "baseline":
            continue
        df = _load_preds(run_dir, args.split)
        if df is not None:
            baselines[(m.get("dataset"), m.get("model"), m.get("seed"))] = _group_rates(df, mgn)

    rows = []
    for run_dir, m, mgn in runs:
        if m.get("method") == "baseline":
            continue
        key = (m.get("dataset"), m.get("model"), m.get("seed"))
        if key not in baselines:
            continue
        df = _load_preds(run_dir, args.split)
        if df is None:
            continue
        cls = _classify(baselines[key], _group_rates(df, mgn), args.metric)
        rows.append({
            "run_id": m.get("run_id", run_dir.name),
            "dataset": m.get("dataset"), "model": m.get("model"),
            "method": m.get("method"), "seed": m.get("seed"),
            "metric": args.metric, **cls,
        })

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} rows -> {args.out}")
    if len(out):
        print("\nDirection counts (gap-reducing runs):")
        red = out[out["direction"].isin(["leveling_up", "leveling_down", "mixed", "reordered"])]
        print(red["direction"].value_counts().to_string())
        ld = red[red["direction"] == "leveling_down"]
        if len(ld):
            print(f"\nLeveling-down methods (clinically concerning): "
                  f"{sorted(ld['method'].unique())}")

    if args.plot and len(out):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        piv = (out.groupby(["method", "direction"]).size()
               .unstack(fill_value=0))
        order = [c for c in ["leveling_up", "mixed", "reordered", "leveling_down", "widened", "unchanged", "undetermined"] if c in piv.columns]
        piv = piv[order]
        colors = {"leveling_up": "tab:green", "mixed": "tab:olive", "reordered": "tab:gray",
                  "leveling_down": "tab:red", "widened": "black", "unchanged": "lightgray",
                  "undetermined": "whitesmoke"}
        ax = piv.plot(kind="barh", stacked=True, figsize=(8, max(3, 0.4 * len(piv))),
                      color=[colors.get(c, None) for c in order])
        ax.set_xlabel("run count (across seeds/datasets)")
        ax.set_title(f"How each method closes the {args.metric} gap")
        ax.legend(fontsize=8, loc="lower right")
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        ax.figure.tight_layout()
        ax.figure.savefig(args.plot, dpi=150)
        print(f"wrote plot -> {args.plot}")


if __name__ == "__main__":
    main()
