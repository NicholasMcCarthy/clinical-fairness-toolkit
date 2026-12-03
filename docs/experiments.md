# Experiment Scripts

> Historical assessment/example. CFT 0.3.0 task defaults and implemented behavior are documented in [task-flows.md](task-flows.md) and [product_status.md](product_status.md). Statements about planned features or default matrices below describe the original assessment date.

Beyond the core benchmark (`cft benchmark`) and the analysis utilities, the
`scripts/` directory contains four self-contained *experiment* scripts that
each answer a specific research question. All read from / write to the
standard `outputs/` layout and produce a CSV plus a figure.

## Proxy-strength visibility — `proxy_strength_visibility.py`

**Question:** does flip-based counterfactual sensitivity (flip-Δ) go blind to
attribute dependence that flows through proxies, while transport sensitivity
(Δ_OT) does not?

Uses the `proxy_sweep` synthetic generator, which holds A's *total* effect on
the label constant while shifting its routing from a direct channel (A in the
logit) to a proxy channel (A carried by an observable feature), controlled by
`proxy_strength` ∈ [0,1]. For each strength it reports the A-probe AUC, mean
flip-Δ, and mean Δ_OT.

```bash
python scripts/proxy_strength_visibility.py \
    --strengths 0 0.2 0.4 0.6 0.8 1.0 --seeds 0 1 2 --n 6000 \
    --out outputs/proxy_visibility.csv --plot outputs/plots/proxy_visibility.png
```

**Expected result (and the figure's point):** as `proxy_strength → 1`, probe
AUC rises toward 1, flip-Δ collapses toward 0, and Δ_OT stays elevated —
i.e. flip-Δ under-detects unfairness exactly when proxies carry the
dependence, which is the regime clinical data lives in.

## Direction of gap closure (leveling up vs down) — `gap_closure_direction.py`

**Question:** when a method closes a fairness gap, does it *raise* the
disadvantaged group (leveling up, generally good) or *lower* the advantaged
group (leveling down; Mittelstadt et al. 2023 — in clinical risk prediction
this means denying care)?

Post-hoc over saved `preds.parquet`: for each method it recovers per-group
TPR (or positive rate) change vs the matched baseline and classifies the
closure as `leveling_up`, `leveling_down`, `mixed`, `reordered`, `widened`,
or `unchanged`.

```bash
python scripts/gap_closure_direction.py \
    --runs outputs/runs --metric tpr \
    --out outputs/gap_closure.csv --plot outputs/plots/gap_closure.png
```

**Interpretation:** methods flagged `leveling_down` (e.g. `cf_worstcase_min`,
aggressive DRO) reduce gaps by making the advantaged group worse — report
these as clinically contraindicated even when their gap reduction looks
competitive.

## Marginal-vs-intersectional interference — `marginal_vs_intersectional.py`

**Question:** does mitigating a disparity on one *marginal* attribute (e.g.
sex) leave — or worsen — the disparity on an *intersection* (sex × race)?
(Fairness gerrymandering; Kearns et al. 2018.)

A self-contained experiment: for each dataset with two sensitive attributes,
it runs each single-attribute-targeted mitigation and records the change in
both the marginal gap and the intersectional gap, computing an `interference`
score (intersectional change minus marginal change).

```bash
# built-in two-attribute datasets (skips those it can't download)
python scripts/marginal_vs_intersectional.py \
    --datasets adult support2 --methods postproc_eopp_slack cf_avg fairlearn_eopp \
    --seeds 42 1337 --out outputs/marginal_intersectional.csv \
    --plot outputs/plots/marginal_intersectional.png

# or your own two-attribute CSV
python scripts/marginal_vs_intersectional.py \
    --custom-csv mydata.csv --primary sex --secondary race \
    --label outcome --label-positive yes
```

**Interpretation:** points in the upper-left of the figure (marginal gap
improved, intersectional gap worsened) are the gerrymandering cases — the
headline this experiment hunts for.

## Folktables distribution-shift protocol — `folktables_shift.py`

**Question:** do tuned inference-time methods *transfer* under distribution
shift — does a utility guarantee (e.g. constrained-DRO's ε) or a fairness
improvement selected on one population still hold on another?

Folktables is natively partitioned by US state and survey year. The script
trains the base model and tunes each method on a *fit* state/year, then
evaluates the frozen method on *deploy* states/years (train/val come from
fit, test from deploy — the real deployment condition). It reports
in-distribution vs deployed AUROC and EO gap per method.

```bash
python scripts/folktables_shift.py \
    --task folktables_acs_income \
    --fit-state CA --fit-year 2018 \
    --deploy-states NY TX FL MI --deploy-year 2018 \
    --methods baseline cf_dro_kl_constrained deferral_delta postproc_ot_repair postproc_eopp_slack \
    --seeds 42 1337 \
    --out outputs/folktables_shift.csv --plot outputs/plots/folktables_shift.png
```

Requires the Folktables extra (`pip install -e '.[folktables]'`) and network
access to the Census ACS files. **Expected result:** a likely-publishable
negative finding — tuned knobs (constrained-DRO ε, learned weights, deferral
thresholds) are fragile under shift, with utility guarantees and fairness
gains partially eroding off the fit distribution. Cross-year shift
(`--fit-year 2018 --deploy-year 2019`, same state) is a milder complementary
setting.
