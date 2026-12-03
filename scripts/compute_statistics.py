"""Post-hoc statistical inference for benchmark runs.

Reads per-sample predictions from outputs/runs/*/preds.parquet and produces:
  1. Beta-Binomial (Jeffreys) per-group rate intervals (TPR, FPR, selection rate)
  2. Paired stratified bootstrap of (method - baseline) for gap and NB differences
  3. Wilcoxon signed-rank across datasets per method with BH-FDR correction
  4. Minimum detectable effect (MDE) per dataset/group (power statement)
  5. Decision Curve Analysis (NB across standard threshold range)

Output: outputs/statistics.csv  (per-cell paired inference)
        outputs/statistics_family.csv  (Wilcoxon family-level)
        outputs/statistics_mde.csv  (per-dataset/group MDE)
        outputs/dca_curves.csv  (per-run NB across thresholds)

All computation is post-hoc from saved predictions; no benchmark re-run needed.

Usage:
    python scripts/compute_statistics.py --runs outputs/runs \\
        --out outputs/statistics.csv \\
        [--n-boot 2000] [--seed 0] [--min-group-n 30]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ====================================================================
# Beta-Binomial (Jeffreys prior) per-group rate intervals
# ====================================================================

def jeffreys_interval(
    k: int, n: int, alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Posterior mean and (1-alpha) credible interval for a binomial
    proportion using the Jeffreys Beta(0.5, 0.5) prior.

    Returns (posterior_mean, ci_lo, ci_hi).
    """
    a, b = 0.5 + k, 0.5 + (n - k)
    mean = float(a / (a + b))
    lo = float(sp_stats.beta.ppf(alpha / 2, a, b))
    hi = float(sp_stats.beta.ppf(1 - alpha / 2, a, b))
    return mean, lo, hi


def group_rate_intervals(
    y: np.ndarray, yhat: np.ndarray, A: np.ndarray,
    min_group_n: int = 30,
) -> Dict[str, Dict[str, Any]]:
    """Per-group TPR, FPR, selection-rate with Jeffreys credible intervals."""
    out: Dict[str, Dict[str, Any]] = {}
    for g in np.unique(A):
        mask = A == g
        n_g = int(mask.sum())
        if n_g < min_group_n:
            continue
        y_g = y[mask]
        yhat_g = yhat[mask]
        n_pos = int((y_g == 1).sum())
        n_neg = int((y_g == 0).sum())
        tp = int(((yhat_g == 1) & (y_g == 1)).sum())
        fp = int(((yhat_g == 1) & (y_g == 0)).sum())
        selected = int((yhat_g == 1).sum())
        entry: Dict[str, Any] = {"n": n_g, "n_pos": n_pos, "n_neg": n_neg}
        if n_pos > 0:
            m, lo, hi = jeffreys_interval(tp, n_pos)
            entry.update({"tpr": m, "tpr_lo": lo, "tpr_hi": hi})
        else:
            entry.update({"tpr": float("nan"), "tpr_lo": float("nan"), "tpr_hi": float("nan")})
        if n_neg > 0:
            m, lo, hi = jeffreys_interval(fp, n_neg)
            entry.update({"fpr": m, "fpr_lo": lo, "fpr_hi": hi})
        else:
            entry.update({"fpr": float("nan"), "fpr_lo": float("nan"), "fpr_hi": float("nan")})
        m, lo, hi = jeffreys_interval(selected, n_g)
        entry.update({"sel_rate": m, "sel_rate_lo": lo, "sel_rate_hi": hi})
        out[str(g)] = entry
    return out


# ====================================================================
# Paired stratified bootstrap (method vs baseline)
# ====================================================================

class _GroupIndex:
    """Precomputed per-group boolean masks and positive/negative indices
    for fast resampled gap computation. Avoids re-computing A == g and
    y == 1 on every bootstrap iteration."""

    __slots__ = ("groups", "masks", "pos_masks", "neg_masks", "eligible")

    def __init__(self, y: np.ndarray, A: np.ndarray, min_group_n: int) -> None:
        self.groups = np.unique(A)
        self.masks: Dict[str, np.ndarray] = {}
        self.pos_masks: Dict[str, np.ndarray] = {}
        self.neg_masks: Dict[str, np.ndarray] = {}
        self.eligible: List[str] = []
        for g in self.groups:
            m = A == g
            if int(m.sum()) < min_group_n:
                continue
            self.eligible.append(str(g))
            self.masks[str(g)] = m
            self.pos_masks[str(g)] = m & (y == 1)
            self.neg_masks[str(g)] = m & (y == 0)


def _compute_gaps_fast(
    yhat: np.ndarray,
    gidx: _GroupIndex,
) -> Tuple[float, float, float]:
    """Vectorized DP, EOpp, EOdds gaps using precomputed group masks.
    Returns (dp_gap, eopp_gap, eodds_gap)."""
    pos_rates: List[float] = []
    tprs: List[float] = []
    fprs: List[float] = []
    for g in gidx.eligible:
        yhat_g = yhat[gidx.masks[g]]
        pos_rates.append(float(yhat_g.mean()))
        pm = gidx.pos_masks[g]
        npos = int(pm.sum())
        if npos > 0:
            tprs.append(float(yhat[pm].mean()))
        nm = gidx.neg_masks[g]
        nneg = int(nm.sum())
        if nneg > 0:
            fprs.append(float(yhat[nm].mean()))
    dp = (max(pos_rates) - min(pos_rates)) if len(pos_rates) >= 2 else np.nan
    eopp = (max(tprs) - min(tprs)) if len(tprs) >= 2 else np.nan
    if len(tprs) >= 2 and len(fprs) >= 2:
        eodds = max(eopp, max(fprs) - min(fprs))
    else:
        eodds = np.nan
    return dp, eopp, eodds


def _compute_gaps_resampled(
    yhat: np.ndarray,
    y_b: np.ndarray,
    A_int: np.ndarray,
    group_labels: List[int],
    min_group_n: int,
) -> Tuple[float, float, float]:
    """Gap computation on resampled arrays using integer group labels
    (avoids string comparison entirely in the hot loop)."""
    pos_rates: List[float] = []
    tprs: List[float] = []
    fprs: List[float] = []
    for g in group_labels:
        m = A_int == g
        n = int(m.sum())
        if n < min_group_n:
            continue
        yhat_g = yhat[m]
        pos_rates.append(float(yhat_g.mean()))
        y_g = y_b[m]
        pos = y_g == 1
        npos = int(pos.sum())
        if npos > 0:
            tprs.append(float(yhat_g[pos].mean()))
        neg = ~pos
        nneg = int(neg.sum())
        if nneg > 0:
            fprs.append(float(yhat_g[neg].mean()))
    dp = (max(pos_rates) - min(pos_rates)) if len(pos_rates) >= 2 else np.nan
    eopp = (max(tprs) - min(tprs)) if len(tprs) >= 2 else np.nan
    if len(tprs) >= 2 and len(fprs) >= 2:
        eodds = max(eopp, max(fprs) - min(fprs))
    else:
        eodds = np.nan
    return dp, eopp, eodds


def _compute_nb_fast(yhat: np.ndarray, y: np.ndarray, n: int,
                     harm: float) -> float:
    """Net benefit with pre-computed harm ratio and n."""
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    return float(tp / n - (fp / n) * harm)


def _adaptive_n_boot(n_test: int, requested: int) -> int:
    """Reduce bootstrap iterations for large test sets where estimates
    are already stable. Small datasets keep full iterations."""
    if n_test > 10000:
        return min(requested, 500)
    if n_test > 2000:
        return min(requested, 1000)
    return requested


def paired_bootstrap(
    test_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    min_group_n: int = 30,
    nb_threshold: float = 0.10,
) -> Dict[str, Any]:
    """Bootstrap CI on (method - baseline) differences, stratified by group.

    Both DataFrames must have columns: y, p, yhat, A, in the same row order
    (same test set, paired by instance).

    Optimizations vs naive:
    - Precomputed group masks (_GroupIndex) for point estimates
    - Integer-encoded group labels for bootstrap loop (no string comparison)
    - Pre-computed harm ratio for NB
    - Adaptive n_boot (fewer iterations for large test sets)
    """
    y = test_df["y"].to_numpy(dtype=int)
    p_method = test_df["p"].to_numpy(dtype=float)
    yhat_method = test_df["yhat"].to_numpy(dtype=int)
    p_base = baseline_df["p"].to_numpy(dtype=float)
    yhat_base = baseline_df["yhat"].to_numpy(dtype=int)
    A_str = test_df["A"].astype(str).to_numpy()
    n_test = len(y)

    # Pre-compute group index for point estimates
    gidx = _GroupIndex(y, A_str, min_group_n)

    # Point estimates (fast path with precomputed masks)
    dp_m, eopp_m, eodds_m = _compute_gaps_fast(yhat_method, gidx)
    dp_b, eopp_b, eodds_b = _compute_gaps_fast(yhat_base, gidx)

    harm = nb_threshold / (1.0 - nb_threshold) if 0.0 < nb_threshold < 1.0 else 0.0
    nb_method = _compute_nb_fast(yhat_method, y, n_test, harm) if n_test > 0 else np.nan
    nb_base = _compute_nb_fast(yhat_base, y, n_test, harm) if n_test > 0 else np.nan

    point: Dict[str, Any] = {
        "dp_gap_method": dp_m, "dp_gap_baseline": dp_b, "dp_gap_delta": dp_m - dp_b,
        "eopp_gap_method": eopp_m, "eopp_gap_baseline": eopp_b, "eopp_gap_delta": eopp_m - eopp_b,
        "eodds_gap_method": eodds_m, "eodds_gap_baseline": eodds_b, "eodds_gap_delta": eodds_m - eodds_b,
        "nb_method": nb_method, "nb_baseline": nb_base, "nb_delta": nb_method - nb_base,
    }

    # Integer-encode groups for the bootstrap loop (avoids string comparison)
    unique_groups = np.unique(A_str)
    group_to_int = {g: i for i, g in enumerate(unique_groups)}
    A_int = np.array([group_to_int[g] for g in A_str], dtype=np.int32)
    int_labels = sorted(group_to_int.values())
    group_int_idx = {i: np.flatnonzero(A_int == i) for i in int_labels}

    # Adaptive bootstrap count
    actual_n_boot = _adaptive_n_boot(n_test, n_boot)
    point["n_boot_actual"] = actual_n_boot

    # Pre-allocate delta arrays
    dp_deltas = np.empty(actual_n_boot)
    eopp_deltas = np.empty(actual_n_boot)
    eodds_deltas = np.empty(actual_n_boot)
    nb_deltas = np.empty(actual_n_boot)

    rng = np.random.default_rng(seed)

    for b in range(actual_n_boot):
        # Stratified resample
        idx = np.concatenate([
            rng.choice(gidx_arr, size=len(gidx_arr), replace=True)
            for gidx_arr in group_int_idx.values()
        ])
        y_b = y[idx]
        A_int_b = A_int[idx]
        yhat_m_b = yhat_method[idx]
        yhat_bsl_b = yhat_base[idx]

        dp_m_b, eopp_m_b, eodds_m_b = _compute_gaps_resampled(
            yhat_m_b, y_b, A_int_b, int_labels, min_group_n)
        dp_b_b, eopp_b_b, eodds_b_b = _compute_gaps_resampled(
            yhat_bsl_b, y_b, A_int_b, int_labels, min_group_n)

        dp_deltas[b] = dp_m_b - dp_b_b
        eopp_deltas[b] = eopp_m_b - eopp_b_b
        eodds_deltas[b] = eodds_m_b - eodds_b_b
        nb_deltas[b] = (
            _compute_nb_fast(yhat_m_b, y_b, len(y_b), harm)
            - _compute_nb_fast(yhat_bsl_b, y_b, len(y_b), harm)
        )

    for name, arr in [("dp_gap_delta", dp_deltas), ("eopp_gap_delta", eopp_deltas),
                      ("eodds_gap_delta", eodds_deltas), ("nb_delta", nb_deltas)]:
        valid = arr[np.isfinite(arr)]
        if len(valid) >= 20:
            point[f"{name}_boot_lo"] = float(np.percentile(valid, 2.5))
            point[f"{name}_boot_hi"] = float(np.percentile(valid, 97.5))
            point[f"{name}_boot_pvalue"] = float(
                2 * min(np.mean(valid >= 0), np.mean(valid <= 0))
            )
        else:
            point[f"{name}_boot_lo"] = float("nan")
            point[f"{name}_boot_hi"] = float("nan")
            point[f"{name}_boot_pvalue"] = float("nan")

    return point


# ====================================================================
# Minimum Detectable Effect (MDE)
# ====================================================================

def minimum_detectable_effect(
    n_per_group: List[int],
    n_pos_per_group: List[int],
    alpha: float = 0.05,
    power: float = 0.80,
) -> Dict[str, float]:
    """Approximate MDE for detecting a TPR gap between 2 groups (the
    smallest groups by n_pos).

    Uses the normal approximation for the difference of two proportions:
        MDE = (z_alpha + z_beta) * sqrt(p*(1-p)/n1 + p*(1-p)/n2)
    with p = pooled baseline TPR estimate from the two smallest groups.
    """
    if len(n_pos_per_group) < 2:
        return {"mde_tpr_gap": float("nan"), "n1": 0, "n2": 0}

    # Identify the two groups with smallest n_pos (bottleneck for power)
    sorted_n = sorted(zip(n_pos_per_group, n_per_group))
    n1_pos, n1 = sorted_n[0]
    n2_pos, n2 = sorted_n[1]

    if n1_pos < 2 or n2_pos < 2:
        return {"mde_tpr_gap": float("nan"), "n1": n1_pos, "n2": n2_pos}

    p_hat = (n1_pos + n2_pos) / (n1 + n2) if (n1 + n2) > 0 else 0.5
    z_alpha = float(sp_stats.norm.ppf(1 - alpha / 2))
    z_beta = float(sp_stats.norm.ppf(power))
    se = float(np.sqrt(p_hat * (1 - p_hat) * (1.0 / n1_pos + 1.0 / n2_pos)))
    mde = (z_alpha + z_beta) * se
    return {"mde_tpr_gap": min(mde, 1.0), "n1": n1_pos, "n2": n2_pos}


# ====================================================================
# Wilcoxon signed-rank + BH-FDR (family-level)
# ====================================================================

def wilcoxon_family_test(
    per_dataset_deltas: Dict[str, float],
) -> Dict[str, float]:
    """Wilcoxon signed-rank test on the per-dataset gap deltas.

    Returns p-value (or NaN if too few datasets).
    """
    vals = [v for v in per_dataset_deltas.values() if np.isfinite(v)]
    if len(vals) < 5:
        return {"wilcoxon_pvalue": float("nan"), "n_datasets": len(vals)}
    try:
        stat, p = sp_stats.wilcoxon(vals, alternative="two-sided")
        return {"wilcoxon_pvalue": float(p), "n_datasets": len(vals), "wilcoxon_stat": float(stat)}
    except Exception:
        return {"wilcoxon_pvalue": float("nan"), "n_datasets": len(vals)}


def bh_fdr(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values."""
    n = len(pvalues)
    if n == 0:
        return np.array([])
    order = np.argsort(pvalues)
    ranked = np.empty(n)
    ranked[order] = np.arange(1, n + 1)
    adjusted = pvalues * n / ranked
    # Enforce monotonicity (step-down)
    adjusted = np.minimum.accumulate(adjusted[np.argsort(ranked)[::-1]])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    return adjusted[np.argsort(np.argsort(ranked))]


# ====================================================================
# DCA curve computation
# ====================================================================

def compute_dca_for_run(
    test_df: pd.DataFrame,
    thresholds: Optional[List[float]] = None,
) -> Dict[str, list]:
    """Net benefit across standard threshold range from per-sample predictions."""
    from cft.metrics.utility import DCA_DEFAULT_THRESHOLDS, net_benefit_curve
    y = test_df["y"].to_numpy(dtype=int)
    p = test_df["p"].to_numpy(dtype=float)
    return net_benefit_curve(y, p, thresholds=thresholds or DCA_DEFAULT_THRESHOLDS)


# ====================================================================
# Main: iterate over runs
# ====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Post-hoc statistical inference for benchmark runs")
    parser.add_argument("--runs", default="outputs/runs")
    parser.add_argument("--out", default="outputs/statistics.csv")
    parser.add_argument("--family-out", default="outputs/statistics_family.csv")
    parser.add_argument("--mde-out", default="outputs/statistics_mde.csv")
    parser.add_argument("--dca-out", default="outputs/dca_curves.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-group-n", type=int, default=30)
    parser.add_argument("--nb-threshold", type=float, default=0.10,
                        help="Threshold probability for net benefit in paired bootstrap")
    args = parser.parse_args()

    runs_dir = Path(args.runs)
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    # ---- Phase 1: Index all runs and find baselines ----
    print("[1/5] Indexing runs...")
    run_index: Dict[str, Dict[str, Any]] = {}  # run_id -> metadata
    for mp in sorted(runs_dir.glob("*/metrics.json")):
        try:
            md = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        pp = mp.parent / "preds.parquet"
        if not pp.exists():
            continue
        run_id = md.get("run_id", mp.parent.name)
        run_index[run_id] = {
            "run_id": run_id,
            "dataset": md.get("dataset"),
            "model": md.get("model"),
            "method": md.get("method"),
            "method_family": md.get("method_family"),
            "seed": md.get("seed"),
            "sensitive_name": md.get("sensitive_name"),
            "preds_path": str(pp),
            "threshold": md.get("threshold"),
        }

    print(f"  {len(run_index)} runs indexed")

    # Build baseline lookup: (dataset, model, seed, sensitive_name) -> run_id
    baseline_key = {}
    for rid, info in run_index.items():
        if info["method"] == "baseline":
            key = (info["dataset"], info["model"], info["seed"], info["sensitive_name"])
            baseline_key[key] = rid

    # ---- Phase 2: Per-cell paired bootstrap ----
    print("[2/5] Paired bootstrap...")

    # Resume support: load already-processed run_ids
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set = set()
    cell_rows: List[Dict[str, Any]] = []
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            prev = pd.read_csv(out_path)
            done_ids = set(prev["run_id"].astype(str).tolist())
            cell_rows = prev.to_dict("records")
            print(f"  Resuming: {len(done_ids)} runs already processed")
        except Exception:
            pass

    # Cache baseline test DataFrames: (dataset, model, seed, sensitive_name) -> DataFrame
    baseline_test_cache: Dict[tuple, pd.DataFrame] = {}

    # Sort runs so smaller datasets are processed first (faster progress)
    non_baseline = [(rid, info) for rid, info in run_index.items()
                    if info["method"] != "baseline" and rid not in done_ids]
    n_todo = len(non_baseline)
    n_done = 0
    flush_interval = 100

    import time
    t_start = time.time()

    for rid, info in non_baseline:
        bkey = (info["dataset"], info["model"], info["seed"], info["sensitive_name"])
        base_rid = baseline_key.get(bkey)
        if not base_rid:
            continue

        # Read method predictions
        try:
            method_df = pd.read_parquet(info["preds_path"])
        except Exception:
            continue

        # Cached baseline read
        if bkey not in baseline_test_cache:
            try:
                bdf = pd.read_parquet(run_index[base_rid]["preds_path"])
                baseline_test_cache[bkey] = bdf[bdf["split"] == "test"].reset_index(drop=True)
            except Exception:
                continue

        test_method = method_df[method_df["split"] == "test"].reset_index(drop=True)
        test_base = baseline_test_cache[bkey]

        if len(test_method) != len(test_base) or len(test_method) == 0:
            continue

        result = paired_bootstrap(
            test_method, test_base,
            n_boot=args.n_boot, seed=args.seed,
            min_group_n=args.min_group_n,
            nb_threshold=args.nb_threshold,
        )
        result.update({
            "run_id": rid, "dataset": info["dataset"], "model": info["model"],
            "method": info["method"], "method_family": info["method_family"],
            "seed": info["seed"],
        })

        # Add Beta-Binomial intervals
        y = test_method["y"].to_numpy(dtype=int)
        yhat = test_method["yhat"].to_numpy(dtype=int)
        A = test_method["A"].astype(str).to_numpy()
        gri = group_rate_intervals(y, yhat, A, min_group_n=args.min_group_n)
        for g, vals in gri.items():
            for k, v in vals.items():
                result[f"group_{g}_{k}"] = v

        cell_rows.append(result)
        n_done += 1

        if n_done % flush_interval == 0:
            elapsed = time.time() - t_start
            rate = n_done / elapsed if elapsed > 0 else 0
            eta = (n_todo - n_done) / rate if rate > 0 else 0
            print(f"  {n_done}/{n_todo} runs ({rate:.1f}/s, ETA {eta/60:.0f}m) "
                  f"[{info['dataset']}/{info['method']}]")
            # Incremental flush
            pd.DataFrame(cell_rows).to_csv(out_path, index=False)

    cell_df = pd.DataFrame(cell_rows)
    cell_df.to_csv(out_path, index=False)
    elapsed = time.time() - t_start
    print(f"  {len(cell_df)} paired cells -> {args.out} ({elapsed/60:.1f}m)")

    # ---- Phase 3: Wilcoxon signed-rank per method family + BH-FDR ----
    print("[3/5] Wilcoxon family-level tests...")
    family_rows: List[Dict[str, Any]] = []
    if not cell_df.empty:
        for gap_metric in ("eopp_gap_delta", "dp_gap_delta", "eodds_gap_delta"):
            for (method, mf), sub in cell_df.groupby(["method", "method_family"]):
                # Average across seeds per dataset first, then test across datasets
                per_ds = sub.groupby("dataset")[gap_metric].mean()
                ds_deltas = {str(k): float(v) for k, v in per_ds.items()}
                wresult = wilcoxon_family_test(ds_deltas)
                wresult.update({"method": method, "method_family": mf, "metric": gap_metric})
                family_rows.append(wresult)

    family_df = pd.DataFrame(family_rows)
    # Apply BH-FDR within each metric
    if not family_df.empty:
        adjusted = []
        for metric, sub in family_df.groupby("metric"):
            pvals = sub["wilcoxon_pvalue"].to_numpy()
            sub = sub.copy()
            sub["pvalue_bh_fdr"] = bh_fdr(pvals)
            adjusted.append(sub)
        family_df = pd.concat(adjusted, ignore_index=True)

    Path(args.family_out).parent.mkdir(parents=True, exist_ok=True)
    family_df.to_csv(args.family_out, index=False)
    print(f"  {len(family_df)} family tests -> {args.family_out}")

    # ---- Phase 4: MDE per dataset ----
    print("[4/5] Minimum detectable effect per dataset...")
    mde_rows: List[Dict[str, Any]] = []
    # Use baseline runs for MDE (group structure)
    for brid, info in run_index.items():
        if info["method"] != "baseline":
            continue
        try:
            df = pd.read_parquet(info["preds_path"])
        except Exception:
            continue
        test = df[df["split"] == "test"]
        if test.empty:
            continue
        y = test["y"].to_numpy(dtype=int)
        A = test["A"].astype(str).to_numpy()
        n_per_group = []
        n_pos_per_group = []
        for g in np.unique(A):
            m = A == g
            n_g = int(m.sum())
            n_pos = int((y[m] == 1).sum())
            n_per_group.append(n_g)
            n_pos_per_group.append(n_pos)
        mde = minimum_detectable_effect(n_per_group, n_pos_per_group)
        mde.update({
            "dataset": info["dataset"], "model": info["model"],
            "seed": info["seed"], "n_test": len(test),
            "n_groups": len(n_per_group),
        })
        mde_rows.append(mde)

    mde_df = pd.DataFrame(mde_rows)
    Path(args.mde_out).parent.mkdir(parents=True, exist_ok=True)
    mde_df.to_csv(args.mde_out, index=False)
    print(f"  {len(mde_df)} MDE rows -> {args.mde_out}")

    # ---- Phase 5: DCA curves ----
    print("[5/5] DCA curves...")
    dca_rows: List[Dict[str, Any]] = []
    for rid, info in run_index.items():
        try:
            df = pd.read_parquet(info["preds_path"])
        except Exception:
            continue
        test = df[df["split"] == "test"]
        if test.empty:
            continue
        dca = compute_dca_for_run(test)
        for i, pt in enumerate(dca["threshold"]):
            dca_rows.append({
                "run_id": rid, "dataset": info["dataset"], "model": info["model"],
                "method": info["method"], "seed": info["seed"],
                "threshold": pt,
                "net_benefit": dca["net_benefit"][i],
                "treat_all": dca["treat_all"][i],
                "treat_none": dca["treat_none"][i],
            })

    dca_df = pd.DataFrame(dca_rows)
    Path(args.dca_out).parent.mkdir(parents=True, exist_ok=True)
    dca_df.to_csv(args.dca_out, index=False)
    print(f"  {len(dca_df)} DCA rows -> {args.dca_out}")
    print("Done.")


if __name__ == "__main__":
    main()
