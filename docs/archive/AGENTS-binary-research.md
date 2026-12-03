# Historical contributor instructions before task-aware release

# AGENTS.md — cft

Inference-time fairness mitigation benchmarks for tabular ML. scikit-learn models only (LogisticRegression, HistGradientBoosting). No deep learning.

## Setup

```bash
pip install -e .                    # core
pip install -e '.[folktables]'      # folktables datasets
pip install -e '.[fairlearn]'       # fairlearn baselines (guarded; optional)
pip install -e '.[aif360]'          # AIF360 postprocessing methods (guarded; optional)
pip install -e '.[plots]'           # matplotlib/seaborn for figure scripts
pip install -e '.[demo]'            # streamlit demo UI
pip install -e '.[all]'             # everything above
```

No conda environment file exists. No `requirements.txt`. The `pyproject.toml` is the sole dependency source. Use the `cft` conda environment which has all dependencies including `fairlearn` and `aif360`. Python >=3.8, numpy <2.0, scikit-learn >=1.3 <1.5, pyarrow >=14 <15. `fairlearn` and `aif360` are optional; methods that need them fall back to baseline with a warning when missing.

## Commands

All commands use `python -m cft.cli <subcommand>`.

```bash
# Download one dataset (creates data/processed/<name>/*.parquet)
python -m cft.cli download --dataset adult
python -m cft.cli download --dataset synthetic
# --force rebuilds from raw even if processed exists

# Run a single experiment
python -m cft.cli run --config configs/synthetic.yaml --method baseline

# Run full benchmark matrix from YAML
python -m cft.cli benchmark --config configs/benchmarks/publication.yaml

# Or specify matrix on CLI (use canonical method names only)
python -m cft.cli benchmark --datasets adult synthetic --models logreg hgb --methods baseline cf_avg cf_swap deferral_delta

# Summarize all runs to CSV (with optional aggregation)
python -m cft.cli summarize --outputs outputs/runs --out outputs/results.csv --aggregate-out outputs/results_agg.csv
```

Shell helpers in repo root:
- `./run_benchmark.sh [config]` — runs benchmark (defaults to `configs/benchmarks/default.yaml`)
- `./run_results.sh` — summarizes + generates all reports and figures

Post-benchmark reporting scripts (in `scripts/`):
- `build_report.py` — one-touch summaries + plots
- `select_guardrail_defaults.py` — select optimal params from sweep CSVs
- `guardrail_param_sweep.py` — exhaustive parameter sweep

Publication figures/tables (in `scripts/pub/`):
- `plot_results.py`, `plot_tradeoffs.py` — diagnostic and trade-off curves
- `plot_calibration.py` — per-group reliability diagrams
- `plot_deferral_ablation.py` — deferral signal ablation figures
- `plot_guardrail_tradeoffs.py` — guardrail parameter sweep visualization
- `pub_figures.py`, `pub_figures_plus.py` — publication-ready figures
- `pub_tables.py` — publication-ready LaTeX/Markdown tables
- `plot_dca.py` — decision curve analysis plots (net benefit vs threshold)
- `plot_style.py` — shared plotting utilities (colors, markers, method families)

Experiment scripts (in `scripts/`):
- `folktables_shift.py` — distribution-shift transfer across US states/years
- `gap_closure_direction.py` — leveling-up vs leveling-down classification
- `marginal_vs_intersectional.py` — fairness gerrymandering experiment
- `proxy_strength_visibility.py` — proxy-mediated sensitivity demonstration
- `audit_val_test_generalization.py` — val→test shrinkage audit
- `compute_statistics.py` — post-hoc inference (Beta-Binomial, paired bootstrap, Wilcoxon+FDR, MDE, DCA)
- `small_sample_regime.py` — CI width vs sample size (HF case study)

## Tests

```bash
pytest tests/
```

Tests live in `tests/`. `pytest.ini` sets `testpaths = tests`. All tests use the synthetic dataset (no download needed) and call `_run_one()` from `cli.py` directly. All 54 tests pass with fairlearn + aif360 installed (0 skips when using the `cft` conda env). No external services required.

## Architecture

The pipeline uses a `runtime/` package plus a decomposed method engine. The single source of truth for all methods is `methods/catalog.py::METHODS`. Adding a method there makes it immediately available in both the CLI benchmark and the Streamlit demo.

```
catalog.py (52 METHODS, no aliases)
    ↓
cli.py  →  runtime/run.py  →  strategy.py  →  strategy_*.py
    ↓                              ↓
benchmark.py              strategy_postproc.py   (28 postproc methods)
    ↓                     strategy_counterfactual.py (6 cf methods)
summarize.py              strategy_deferral.py   (3 deferral + 16 hybrids)
                          strategy_external.py   (fairlearn + aif360)

demo/engine.py
    ALL_METHODS = sorted(METHODS)   # auto-derived, always in sync
```

### Source layout (`src/cft/`)

- `cli.py` — thin CLI (argparse). Delegates to `runtime/`. Exports `METHODS`, `method_family`, `normalize_method_config`.
- `runtime/` — `run.py` (`_run_one`/`cmd_run`), `benchmark.py` (matrix iteration), `summarize.py` (runs→CSV + aggregation). `_run_one` takes injected `normalize_method_config_fn` and `method_family_fn` (from `catalog.py`).
- `methods/`
  - `catalog.py` — **single source of truth**: `METHODS` set (52 canonical names, no aliases), `normalize_method_config()` (validates name, returns unchanged), `method_family()`.
  - `strategy.py` — top-level dispatcher. Resolves generic dispatchers (`postproc_dp`/`postproc_eopp`/`postproc_eodds` via `solver` param; `cf_avg` via `weights`+`use_logits`; `cf_swap`; `deferral_delta` via `mode`; `deferral_error_risk` via `risk_mode`) then calls sub-dispatchers in order.
  - `strategy_types.py` — `MethodContext`, `MethodResult` dataclasses.
  - `strategy_postproc.py` — threshold post-processing: `thresh_*`, `postproc_*_slack[_opt]`, clinical floors (`min_sensitivity/specificity/ppv/npv`), cost-sensitive, `thresh_delta_aware`.
  - `strategy_counterfactual.py` — CF methods: `cf_swap`, `cf_avg` (all weight types + logit space), `cf_dro_kl`, `cf_dro_kl_constrained`, `cf_worstcase_min`, `cf_sensitivity`.
  - `strategy_deferral.py` — `deferral_delta`, `deferral_error_risk`, `deferral_uncertainty`, all `*_reject_error[_opt]` hybrids, cascade.
  - `strategy_external.py` — fairlearn + AIF360 wrappers (guarded; fall back to baseline if dep missing).
  - `aif360_postproc.py` — AIF360 integration (lazy import; suppresses TensorFlow noise).
  - `threshold_postproc.py` — all `fit_*_thresholds()` + `apply_*` primitives.
  - `inference_cf.py`, `reweighting.py`, `hparam_search.py` — CF primitives, weight computation, candidate selection.
- `datasets/` — one file per dataset + `base.py` (`DatasetSplit`) + `registry.py` (alias resolution + cache) + `fairlearn.py` (bank_marketing, credit_card, diabetes_hospital) + `processed.py` (parquet cache).
- `metrics/` — `utility.py` (`utility_metrics(y, p, yhat, decision_threshold=...)`), `fairness.py`, `probe.py` (predict-A-from-X leakage).
- `models/tabular.py` — `train_model()`, `predict_proba()`, `select_threshold()`, `maybe_calibrate()`. Only `logreg` and `hgb`.
- `utils/` — `config.py`, `features.py` (`ColumnTransformer` preprocessing), `io.py`, `seed.py`, `logging.py`.
- `demo/` — Streamlit UI (`app.py` entry, `engine.py` evaluation, `catalog.py` metadata). `demo/engine.py::ALL_METHODS` is auto-derived from `METHODS` — no hardcoded method list. The demo uses `apply_method_strategy()` directly for all methods including AIF360 (which is guarded).

### Method catalog (52 canonical methods, no aliases)

All names are exact. No aliases. Passing an unknown name raises `ValueError`.

**Training-time baselines (3):** `baseline`, `reweight_group`, `reweight_group_label`, `reweight_aif360`

**Generic postproc dispatchers (3):** `postproc_dp`, `postproc_eopp`, `postproc_eodds` — each routed by `solver` ∈ {`threshold`, `randomized`, `slack`, `slack_opt`, `reject_error`, `reject_error_opt`, `slack_reject_error`, `slack_reject_error_opt`}.

**Concrete postproc — DP (7):** `postproc_dp_randomized`, `postproc_dp_slack`, `postproc_dp_slack_opt`, `postproc_dp_reject_error`, `postproc_dp_reject_error_opt`, `postproc_dp_slack_reject_error`, `postproc_dp_slack_reject_error_opt`

**Concrete postproc — Equal Opportunity (7):** `postproc_eopp_randomized`, `postproc_eopp_slack`, `postproc_eopp_slack_opt`, `postproc_eopp_reject_error`, `postproc_eopp_reject_error_opt`, `postproc_eopp_slack_reject_error`, `postproc_eopp_slack_reject_error_opt`

**Concrete postproc — Equalized Odds (7):** `postproc_eodds_randomized`, `postproc_eodds_slack`, `postproc_eodds_slack_opt`, `postproc_eodds_reject_error`, `postproc_eodds_reject_error_opt`, `postproc_eodds_slack_reject_error`, `postproc_eodds_slack_reject_error_opt`

**Clinical floor constraints (5):** `postproc_min_sensitivity`, `postproc_min_sensitivity_reject_error`, `postproc_min_specificity`, `postproc_min_ppv`, `postproc_min_npv`

**Other postproc (4):** `postproc_cost_sensitive`, `thresh_delta_aware`, `thresh_eopp`, `thresh_dp`

**Counterfactual (6):** `cf_avg` (`weights` ∈ {uniform, empirical, conditional, learned}; `use_logits` bool), `cf_swap`, `cf_dro_kl`, `cf_dro_kl_constrained`, `cf_worstcase_min`, `cf_sensitivity`

**Deferral (3):** `deferral_delta` (`mode` ∈ {default, cascade}), `deferral_error_risk` (`risk_mode` ∈ {balanced, fp}), `deferral_uncertainty` (`signal` ∈ {margin, entropy})

**Fairlearn (3, optional dep):** `fairlearn_dp`, `fairlearn_eopp`, `fairlearn_eodds`

**AIF360 (5, optional dep):** `aif360_dp`, `aif360_eopp`, `aif360_eodds`, `aif360_eodds_lp`, `aif360_calibrated_eodds`

### Extending the catalog

1. Add the canonical name to `METHODS` in `catalog.py`.
2. Add a dispatch branch in the appropriate `strategy_*.py`.
3. It is immediately available in the benchmark CLI and demo UI.
4. Add a description to `demo/catalog.py::METHOD_DESCRIPTIONS`.

### Key interfaces (do not break)

**`DatasetSplit`** (`datasets/base.py`) — frozen dataclass:
- `X_train/val/test: pd.DataFrame`, `y_train/val/test: pd.Series`, `A_train/val/test: pd.Series`
- `feature_names: list[str]`, `sensitive_name: str`, `label_name: str`, `A_values: list`

**`preds.parquet`** — every run saves: `split`, `y`, `p`, `yhat`, `A`. CF runs add `p_a=<value>` columns and `delta`. Deferral methods add `deferred` (bool).

**Results CSV** — flat test metrics plus `method_family` and `method_params` (JSON-serialized params dict).

### Config structure

Run configs (YAML or JSON) key sections: `seed`, `dataset` (name, raw_dir, processed_dir, extra_attributes), `features` (include_sensitive, sensitive_combo), `model` (name, params, calibration), `threshold` (strategy: youden/f1/fixed, value), `method` (name, params), `metrics` (compute_delta_baseline, secondary_sensitive, intersectional), `outputs`.

Benchmark configs (`configs/benchmarks/*.yaml`) have `base` + `matrix` (datasets, models, methods, seeds). Method entries can be plain strings or `{name, config}` dicts.

**Available benchmark configs:**

| Config | Purpose | Approx. runs |
|---|---|---|
| `publication.yaml` | All 49 concrete methods × 9 datasets × 3 seeds | 3,186 |
| `default.yaml` | Full sweep with param variants × 9 datasets × 5 seeds | ~5,000+ |
| `adult_only.yaml` | Same as default but Adult dataset only | ~570 |
| `synthetic_scenarios.yaml` | All methods × 8 synthetic scenarios × 5 seeds | ~5,760 |
| `synthetic_scenarios_drop_sensitive.yaml` | Drop-A ablation | ~3,760 |
| `postproc_guardrails.yaml` | Guardrail methods × 9 datasets | ~1,800 |
| `postproc_reject_error.yaml` | Reject-error hybrid sweep | ~2,520 |
| `aif360.yaml` | AIF360 methods × all datasets | ~360 |
| `baselines_fairlearn_sweep.yaml` | Fairlearn tol/objective sweep | ~80 |
| `baselines_aif360_sweep.yaml` | AIF360 tol sweep | ~70 |
| `new_methods_only.yaml` | Newer methods × fairlearn datasets | ~960 |
| `recommended.yaml` | Sweep-selected optimal params (adult) | ~1,128 |

`configs/dataset_objectives_v0.yaml` sets per-dataset optimization objective (clinical datasets → `sensitivity` with 0.9 floor; others → `balanced_accuracy`).

### Critical design constraints

- **CF / delta-aware / learned methods require `include_sensitive: true`**. They raise `RuntimeError` otherwise.
- **Preprocessing fits on train only**; **thresholds fit on val only**. Hybrid `*_reject_error` methods fit fairness thresholds on the *retained* (non-deferred) val subset.
- **`normalize_method_config()` is a validator, not a translator**. It raises `ValueError` on unknown names. There are no aliases.
- **fairlearn/aif360 are guarded**. Missing → baseline predictions with a warning (no crash). Both require binary sensitive groups.
- **Processed data cache** in `data/processed/<name>/`; `--force` rebuilds.
- **All random state must be wired** through numpy + sklearn.

### Dataset aliases

Registry resolves: `folktables`→`folktables_acs_income`, `diabetes`→`diabetes_uci`, `heart_failure`→`heart_failure_clinical`, `fairlearn_bank_marketing`, `fairlearn_credit_card`, `fairlearn_diabetes_hospital`. Default sensitive attributes per dataset in `registry.py`. Synthetic scenarios: `spurious`, `causal`, `proxy`, `interaction`, `balanced`, `imbalanced`, `structural_bias`, `multiclass`.

## Output structure

```
outputs/
  runs/<run_id>/
    config.json
    metrics.json
    preds.parquet
  results.csv          # flat CSV with test metrics per run
  results_agg.csv      # aggregated across seeds (mean/std/CI95)
```

`data/` and `outputs/` are gitignored. Archived historical results live in `outputs/` (local, not committed) and `archive/` (key CSVs + tables committed).

## Debug checklist

- If Δ(x) is zero everywhere: sensitive attribute was excluded from features or has no predictive influence.
- If Δ(x) is huge: model heavily uses A; inspect proxy leakage via `predict_A_from_X_probe()`.
- One-hot encoding must be consistent across splits (handled by fitting `ColumnTransformer` on train).
- Class imbalance: check AUROC is computed with correct positive class.
- Degenerate groups (all 0s or all 1s in a group on val) will cause fairlearn/aif360 methods to skip with a warning.
- Deferral/hybrid runs: metrics are computed on the *retained* subset; `coverage` is logged. If coverage is unexpectedly 1.0, the deferral threshold likely didn't bind.
- Unknown method name → `ValueError` from `normalize_method_config()`. Check spelling against `METHODS` in `catalog.py`.
