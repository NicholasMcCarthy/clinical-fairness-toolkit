"""Censoring-aware survival post-processing primitives.

References: Ye & Li arXiv:2405.15948v4; Qi et al. ICML 2024 CSD;
Zhao & Ng ECML-PKDD 2023 Eq. (post-processing sensitive-input averaging).
See references.json for inspected author code and exact scope limitations.
No censored record is converted into an observed negative or observed failure.
KM sampling is an explicitly modelled calibration approximation, not new data.
"""
import numpy as np
from sklearn.isotonic import isotonic_regression
from .common import IncompatiblePostprocessor, groups, vector, weights


def validate_curves(curves, times):
    s, grid = np.asarray(curves, float), vector(times, "time grid")
    if s.ndim != 2 or s.shape[1] != len(grid) or not len(s) or not np.isfinite(s).all():
        raise ValueError("Finite survival curves must match the time grid")
    if np.any(np.diff(grid) <= 0) or grid[0] < 0 or np.any((s < 0) | (s > 1)) or np.any(np.diff(s, axis=1) > 1e-8):
        raise ValueError("Survival curves must be probabilities, nonincreasing on an increasing nonnegative time grid")
    return s, grid


def km_curve(time, event):
    t = vector(time, "duration"); e = np.asarray(event)
    if e.shape != t.shape or not np.isin(e, [0, 1]).all() or np.any(t < 0):
        raise ValueError("Invalid observed duration/event data")
    grid, index, count = np.unique(t, return_inverse=True, return_counts=True)
    deaths = np.bincount(index, weights=e.astype(float), minlength=len(grid))
    at_risk = len(t)-np.r_[0, np.cumsum(count[:-1])]
    return grid, np.cumprod(1-deaths/at_risk)


def km_pseudo_risk(time, event, horizons, strata=None):
    """Jackknife KM pseudo-observations for event probability, by declared stratum.

    Independent censoring within each stratum and horizon support are required.
    Pseudo-observations may lie outside [0,1]; clipping them would alter their
    mean and is deliberately avoided. Only adjusted predictions are bounded.
    """
    t, h = vector(time, "duration"), vector(horizons, "horizons")
    e = np.asarray(event)
    if e.shape != t.shape or not np.isin(e, [0, 1]).all() or np.any(t < 0):
        raise ValueError("Invalid observed duration/event data")
    a = np.repeat("pooled", len(t)) if strata is None else groups(strata, len(t))
    result = np.empty((len(t), len(h)))
    for g in np.unique(a):
        mask = a == g; u, d = t[mask], e[mask].astype(bool); n = len(u)
        if n < 3:
            raise IncompatiblePostprocessor("KM jackknife needs at least three calibration observations per censoring stratum")
        grid, index, count = np.unique(u, return_inverse=True, return_counts=True)
        deaths = np.bincount(index, weights=d, minlength=len(grid))
        at_risk = n-np.r_[0, np.cumsum(count[:-1])]
        full = np.cumprod(1-deaths/at_risk)
        if grid[-1] <= max(h) and full[-1] > 0:
            raise IncompatiblePostprocessor("Calibration follow-up does not support the requested horizon")
        leave_risk = at_risk[None, :]-(u[:, None] >= grid[None, :])
        leave_deaths = deaths[None, :]-(d[:, None] & (u[:, None] == grid[None, :]))
        fraction = np.divide(leave_deaths, leave_risk, out=np.zeros_like(leave_deaths), where=leave_risk > 0)
        leave = np.cumprod(1-fraction, axis=1)
        for j, horizon in enumerate(h):
            idx = np.searchsorted(grid, horizon, side="right")-1
            full_s = full[idx] if idx >= 0 else 1.
            leave_s = leave[:, idx] if idx >= 0 else np.ones(n)
            result[mask, j] = n*(1-full_s)-(n-1)*(1-leave_s)
    return result


class SurvivalMulticalibration:
    """Bounded residual boosting on a prespecified finite group/bin auditor class.

    Ye--Li pseudo-observation multicalibration specialized to primary groups
    and original-score bins; this is not their full universal-adaptability
    estimator. Cross-horizon isotonic repair can change calibration, so a
    population multicalibration guarantee after repair is not asserted.
    """
    def __init__(self, tolerance=.02, max_iter=200, n_bins=5, min_cell=10):
        if tolerance <= 0 or max_iter < 1 or n_bins < 1 or min_cell < 1:
            raise ValueError("Invalid multicalibration parameters")
        self.tolerance, self.max_iter, self.n_bins, self.min_cell = tolerance, max_iter, n_bins, min_cell

    def fit(self, risk, time, event, group, horizons, censoring_strata=None):
        r = np.asarray(risk, float)
        validate_curves(1-r, horizons)
        a = groups(group, len(r))
        self.horizons = np.asarray(horizons, float)
        target = km_pseudo_risk(time, event, horizons, censoring_strata)
        if target.shape != r.shape:
            raise ValueError("Calibration curves and outcomes differ in shape")
        self.names, self.edges, self.steps = sorted(set(a)), [], []
        for j in range(r.shape[1]):
            edge = np.unique(np.quantile(r[:, j], np.linspace(0, 1, self.n_bins+1)[1:-1]))
            bins = np.searchsorted(edge, r[:, j], side="right")
            cells = [(g, b, (np.ones(len(a), bool) if g is None else a == g) &
                      (np.ones(len(a), bool) if b is None else bins == b))
                     for g in [None]+self.names for b in [None]+list(range(len(edge)+1))]
            cells = [(g, b, mask) for g, b, mask in cells if mask.sum() >= self.min_cell]
            if not cells:
                raise IncompatiblePostprocessor("No calibration cells meet min_cell")
            pred, steps = r[:, j].copy(), []
            for _ in range(self.max_iter):
                errors = [float(np.mean(target[mask, j]-pred[mask])) for _, _, mask in cells]
                idx = int(np.argmax(np.abs(errors)))
                if abs(errors[idx]) <= self.tolerance:
                    break
                g, b, mask = cells[idx]
                pred[mask] = np.clip(pred[mask]+errors[idx], 0, 1)
                steps.append((g, b, errors[idx]))
            self.edges.append(edge); self.steps.append(steps)
        calibrated = self.transform(r, a)
        self.calibration_mean_error = np.mean(target-calibrated, axis=0).tolist()
        errors = []
        for j, edge in enumerate(self.edges):
            bins = np.searchsorted(edge, r[:,j], side="right")
            current = []
            for g in [None]+self.names:
                for b in [None]+list(range(len(edge)+1)):
                    mask = (np.ones(len(a),bool) if g is None else a==g) & (np.ones(len(a),bool) if b is None else bins==b)
                    if mask.sum() >= self.min_cell:
                        current.append(abs(float(np.mean(target[mask,j]-calibrated[mask,j]))))
            errors.append(max(current,default=float('nan')))
        self.max_calibration_error_after_repair = errors
        self.repair_note = "Per-patient isotonic repair across horizons; calibration may change after repair."
        return self

    def transform(self, risk, group):
        r = np.asarray(risk, float); a = groups(group, len(r))
        validate_curves(1-r, self.horizons)
        from .common import check_groups
        check_groups(a, self.names)
        result = r.copy()
        for j, edge in enumerate(self.edges):
            bins = np.searchsorted(edge, r[:, j], side="right")
            for g, b, correction in self.steps[j]:
                mask = (np.ones(len(a), bool) if g is None else a == g) & (np.ones(len(a), bool) if b is None else bins == b)
                result[mask, j] = np.clip(result[mask, j]+correction, 0, 1)
        return np.array([isotonic_regression(row, increasing=True, y_min=0., y_max=1.) for row in result])


def average_sensitive_curves(curves, reference_weights=None):
    """EquiSurv Eq. averaging: (patients, sensitive reference values, times).

    Requires a source model that actually uses the sensitive input. Native CFT
    audit-excluded baselines cannot meaningfully supply such interventions;
    their report gate marks this method incompatible, rather than a fake win.
    """
    s = np.asarray(curves, float)
    if s.ndim != 3 or s.shape[1] < 2:
        raise ValueError("Supply at least two sensitive-reference curves per patient")
    for g in range(s.shape[1]):
        validate_curves(s[:, g], np.arange(s.shape[2], dtype=float))
    w = weights(reference_weights, s.shape[1])
    return np.einsum('ngt,g->nt', s, w)


class ConformalSurvivalDistribution:
    """CSD KM-sampling + quantile-residual correction, with explicit tail policy.

    References inspected: shi-ang/MakeSurvivalCalibratedAgain/icp/{__init__,
    error_functions,scorer}.py, pinned in references.json. NumPy implementation
    consumes curves from either CoxPH or RSF, never a deep-learning model.
    Linear extrapolation follows the reference approach only with explicit
    opt-in. It is a modelling assumption beyond observed support, not a
    censoring correction or a group-fairness guarantee. Monotonic quantile
    repair does not inherit an unconditional concordance-preservation claim.
    """
    def __init__(self, quantile_levels=None, n_samples=128, seed=42, allow_linear_tail=False):
        self.levels = np.asarray(quantile_levels if quantile_levels is not None else np.linspace(.1, .9, 9), float)
        if self.levels.ndim != 1 or len(self.levels) < 2 or np.any(np.diff(self.levels) <= 0) or np.any((self.levels <= 0) | (self.levels >= 1)):
            raise ValueError("Quantile levels must be increasing and inside (0,1)")
        if not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        self.n_samples, self.seed, self.allow_linear_tail = n_samples, seed, allow_linear_tail
        self.tail_uses = 0

    def _inverse(self, cdf, grid, levels):
        cdf, grid = np.r_[0., cdf], np.r_[0., grid]
        if levels.max() > cdf[-1]:
            if not self.allow_linear_tail or cdf[-1] <= 0:
                raise IncompatiblePostprocessor("CSD quantiles require unidentified tail mass; supply broader curves or explicitly opt into linear-tail modelling")
            grid = np.r_[grid, grid[-1]/cdf[-1]]; cdf = np.r_[cdf, 1.]
            self.tail_uses += 1
        unique, indices = np.unique(cdf, return_index=True)
        return np.interp(levels, unique, grid[indices])

    def _quantiles(self, curves, times):
        s, t = validate_curves(curves, times)
        return np.array([self._inverse(1-row, t, self.levels) for row in s])

    def fit(self, curves, times, duration, event, reference_duration, reference_event):
        s, t = validate_curves(curves, times)
        observed = vector(duration, "calibration duration"); event = np.asarray(event)
        if len(s) != len(observed) or event.shape != observed.shape or not np.isin(event, [0, 1]).all():
            raise ValueError("Calibration curves and duration/event records must match")
        q = self._quantiles(s, t)
        km_t, km_s = km_curve(reference_duration, reference_event)
        rng = np.random.default_rng(self.seed)
        simulated = np.repeat(observed[:, None], self.n_samples, axis=1)
        for i in np.flatnonzero(~event.astype(bool)):
            idx = np.searchsorted(km_t, observed[i], side="right")-1
            f_c = 1-km_s[idx] if idx >= 0 else 0.
            if f_c >= 1:
                raise IncompatiblePostprocessor("KM sampling has no positive survival support beyond a censored observation")
            levels = f_c+(1-f_c)*rng.random(self.n_samples)
            simulated[i] = self._inverse(1-km_s, km_t, levels)
            simulated[i] = np.maximum(simulated[i], observed[i])
        residual = (q[:, None, :]-simulated[:, :, None]).reshape(-1, len(self.levels))
        # Simulation draws are not additional independent clinical observations.
        # Retain patient-count finite-sample correction rather than n*n_samples.
        levels = np.minimum(np.ceil((1-self.levels)*(len(s)+1))/len(s), 1.)
        self.correction = np.array([np.quantile(residual[:, j], level, method="higher") for j, level in enumerate(levels)])
        self.calibration_n = len(s)
        return self

    def transform(self, curves, times, evaluation_times):
        q = self._quantiles(curves, times)-self.correction
        self.crossing_fraction = float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1)))
        q = np.sort(np.maximum(q, np.finfo(float).eps), axis=1)
        horizons = vector(evaluation_times, "evaluation horizons")
        result = []
        for row in q:
            grid = np.r_[0., row, max(row[-1]/self.levels[-1], row[-1]+np.finfo(float).eps)]
            cdf = np.r_[0., self.levels, 1.]
            unique = np.unique(grid)
            # Right-continuous CDF for quantile ties; exact time zero stays event-free.
            values = np.array([cdf[grid == value].max() for value in unique])
            result.append(1-np.interp(horizons, unique, values, left=0., right=1.))
        return np.array(result)
