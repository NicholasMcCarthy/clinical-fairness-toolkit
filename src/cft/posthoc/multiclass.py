"""Joint multiclass post-processing, without independent binary thresholds.

Independent NumPy/SciPy implementations of the mathematical programs in:
Putzel & Lee arXiv:2201.04461; Alghamdi et al. NeurIPS 2022;
Xian et al. ICML 2023; Xian & Zhao arXiv:2405.04025.
Pinned author reference paths and implementation differences: references.json.
The native LinearPost adapter is attribute-aware; its EO constraints use base
class probabilities as conditional-outcome estimates, requiring the explicitly
acknowledged conditional calibration assumption. DP needs no outcome proxy.
"""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog, minimize
from scipy import sparse
from scipy.special import logsumexp
from .common import IncompatiblePostprocessor, check_groups, groups, probabilities, weights


def sample_policy(policy, seed=42):
    p = probabilities(policy)
    u = np.random.default_rng(seed).random(len(p))
    return np.minimum((u[:, None] > np.cumsum(p, axis=1)).sum(axis=1), p.shape[1]-1)


class MulticlassTransitionLP:
    """Putzel--Lee group-specific stochastic class-transition matrices.

    Constraints are empirical conditional confusion matrices for EO, their
    diagonal for EOpp, or selection frequencies for DP. Accuracy is optimized
    on calibration data. A randomized joint class decision is essential.
    """
    def __init__(self, constraint="eodds", tolerance=.02):
        if constraint not in ("dp", "eopp", "eodds") or not 0 <= tolerance < 1:
            raise ValueError("Invalid multiclass fairness constraint/tolerance")
        self.constraint, self.tolerance = constraint, float(tolerance)

    def fit(self, probability, outcome, group, sample_weight=None):
        p = probabilities(probability)
        y, a = np.asarray(outcome, dtype=int), groups(group, len(p))
        if y.shape != (len(p),) or np.any((y < 0) | (y >= p.shape[1])):
            raise ValueError("Outcomes must be class indices matching the probability order")
        w = weights(sample_weight, len(p))
        self.group_names, self.k = sorted(set(a)), p.shape[1]
        if len(self.group_names) < 2:
            raise IncompatiblePostprocessor("At least two calibration groups are required")
        nvar = len(self.group_names)*self.k*self.k
        cost, statistic = np.zeros(nvar), {}
        original = p.argmax(axis=1)
        equalities = []
        for g, name in enumerate(self.group_names):
            mask = a == name
            for j in range(self.k):
                start = (g*self.k+j)*self.k
                row = np.zeros(nvar); row[start:start+self.k] = 1
                equalities.append(row)
                for k in range(self.k):
                    cost[start+k] = -w[mask & (original == j) & (y == k)].sum()
            conditions = [None] if self.constraint == "dp" else list(range(self.k))
            for truth in conditions:
                cell = mask if truth is None else mask & (y == truth)
                if not cell.any():
                    raise IncompatiblePostprocessor(f"No calibration observations for group {name}, true class {truth}")
                base_rate = np.array([w[cell & (original == j)].sum() for j in range(self.k)])/w[cell].sum()
                for output in range(self.k):
                    if self.constraint == "eopp" and output != truth:
                        continue
                    row = np.zeros(nvar)
                    for j in range(self.k):
                        row[(g*self.k+j)*self.k+output] = base_rate[j]
                    statistic[g, truth, output] = row
        contrasts = []
        for g, h in combinations(range(len(self.group_names)), 2):
            for (idx, truth, output), row in statistic.items():
                if idx == g:
                    contrasts.append(row-statistic[h, truth, output])
        matrix = np.asarray(contrasts)
        result = linprog(cost, A_ub=np.vstack([matrix, -matrix]),
                         b_ub=np.full(2*len(matrix), self.tolerance),
                         A_eq=np.asarray(equalities), b_eq=np.ones(len(equalities)),
                         bounds=(0, 1), method="highs")
        if not result.success:
            raise RuntimeError("Multiclass transition LP failed: " + result.message)
        self.transition = result.x.reshape(len(self.group_names), self.k, self.k)
        self.transition = np.maximum(self.transition, 0)
        self.transition /= self.transition.sum(axis=2, keepdims=True)
        self.calibration_violation = float(np.max(np.abs(matrix @ result.x)))
        return self

    def transform(self, probability, group):
        p = probabilities(probability)
        a = groups(group, len(p)); check_groups(a, self.group_names)
        lookup = {name: i for i, name in enumerate(self.group_names)}
        return np.array([self.transition[lookup[g], label] for g, label in zip(a, p.argmax(axis=1))])


class ScoreConstraints:
    """Pairwise conditional-moment contrasts, computable on unseen scores.

    For EO/EOpp, p(y|x,a) is proxied by supplied class probabilities; resulting
    calibration-moment constraints do not unconditionally imply true-label EO.
    """
    def fit(self, p, a, w, constraint):
        self.names = sorted(set(a)); self.k = p.shape[1]
        self.constraint = constraint
        if len(self.names) < 2:
            raise IncompatiblePostprocessor("At least two calibration groups are required")
        self.masses = {g: float(w[a == g].sum()) for g in self.names}
        self.joint = {g: np.sum(w[a == g, None]*p[a == g], axis=0) for g in self.names}
        if constraint != "dp" and min(float(np.min(v)) for v in self.joint.values()) < 1e-8:
            raise IncompatiblePostprocessor("Insufficient conditional probability mass for EO constraints")
        return self

    def transform(self, p, a):
        check_groups(a, self.names)
        result = []
        for g, h in combinations(self.names, 2):
            for output in range(self.k):
                conditions = [None] if self.constraint == "dp" else ([output] if self.constraint == "eopp" else range(self.k))
                for truth in conditions:
                    if truth is None:
                        d = (a == g)/self.masses[g]-(a == h)/self.masses[h]
                    else:
                        d = p[:, truth]*((a == g)/self.joint[g][truth]-(a == h)/self.joint[h][truth])
                    feature = np.zeros_like(p); feature[:, output] = d
                    result.append(feature)
        return np.stack(result, axis=-1)


class LinearPost:
    """Attribute-aware LinearPost with SciPy HiGHS instead of CVXPY/Gurobi.

    Pairwise range bounds are equivalent to the author's common-value +/-
    alpha/2 constraints. Tiny seeded cost perturbations follow the reference
    approach to resolve collinearity. Finite-data primal LP values and the
    out-of-sample dual decision rule are reported separately.
    """
    def __init__(self, constraint="dp", tolerance=.02, seed=42, noise=1e-4,
                 assume_conditional_calibration=False):
        if constraint not in ("dp", "eopp", "eodds") or not 0 <= tolerance < 1:
            raise ValueError("Invalid multiclass fairness constraint/tolerance")
        if constraint != "dp" and not assume_conditional_calibration:
            raise IncompatiblePostprocessor("Score-based EO requires explicit assume_conditional_calibration=true")
        if noise < 0 or not np.isfinite(noise):
            raise ValueError("noise must be nonnegative and finite")
        self.constraint, self.tolerance, self.seed, self.noise = constraint, tolerance, seed, noise

    def _risk(self, p):
        return 1-p+self.risk_scale*np.random.default_rng(self.seed).uniform(-self.noise, self.noise, size=p.shape)

    def fit(self, probability, group, sample_weight=None):
        p = probabilities(probability); a = groups(group, len(p)); w = weights(sample_weight, len(p))
        self.features = ScoreConstraints().fit(p, a, w, self.constraint)
        f = self.features.transform(p, a)
        self.risk_scale = float(np.mean(np.max(1-p, axis=1)))
        matrix = (w[:, None, None]*f).reshape(-1, f.shape[-1]).T
        n, k = p.shape
        equalities = sparse.csr_matrix((np.ones(n*k), (np.repeat(np.arange(n), k), np.arange(n*k))), shape=(n, n*k))
        result = linprog((w[:, None]*self._risk(p)).ravel(),
                         A_ub=sparse.csr_matrix(np.vstack([matrix, -matrix])),
                         b_ub=np.full(2*len(matrix), self.tolerance),
                         A_eq=equalities, b_eq=np.ones(n), bounds=(0, None), method="highs")
        if not result.success:
            raise RuntimeError("LinearPost LP failed: " + result.message)
        r = len(matrix)
        self.dual = -result.ineqlin.marginals[:r]+result.ineqlin.marginals[r:]
        self.calibration_violation = float(np.max(np.abs(matrix @ result.x)))
        return self

    def transform(self, probability, group):
        p = probabilities(probability); a = groups(group, len(p))
        risk = self._risk(p)+self.features.transform(p, a) @ self.dual
        return np.eye(p.shape[1])[risk.argmin(axis=1)]


class FairProjection:
    """KL(q||p) information projection with a smooth dual SciPy optimizer.

    Same KL information-projection objective as the author reference; L-BFGS
    replaces its TensorFlow/ADMM implementation. Attribute-aware DP is direct;
    EO uses the declared conditional-score proxy. Returned vectors describe
    randomized decisions; argmax does not inherit their moment constraints.
    """
    def __init__(self, constraint="dp", tolerance=.02, max_iter=1000,
                 assume_conditional_calibration=False):
        if constraint not in ("dp", "eopp", "eodds") or not 0 <= tolerance < 1:
            raise ValueError("Invalid multiclass fairness constraint/tolerance")
        if constraint != "dp" and not assume_conditional_calibration:
            raise IncompatiblePostprocessor("Score-based EO requires explicit assume_conditional_calibration=true")
        self.constraint, self.tolerance, self.max_iter = constraint, tolerance, max_iter

    def fit(self, probability, group, sample_weight=None):
        p = probabilities(probability); a = groups(group, len(p)); w = weights(sample_weight, len(p))
        self.features = ScoreConstraints().fit(p, a, w, self.constraint)
        f = self.features.transform(p, a); r = f.shape[-1]
        self.smoothing = 1e-8
        logp = np.log((p+self.smoothing)/(1+p.shape[1]*self.smoothing))
        def objective(z):
            dual = z[:r]-z[r:]
            logits = logp-f @ dual
            norm = logsumexp(logits, axis=1)
            q = np.exp(logits-norm[:, None])
            moment = np.einsum('i,ik,ikr->r', w, q, f)
            return float(w @ norm+self.tolerance*z.sum()), np.r_[-moment+self.tolerance, moment+self.tolerance]
        result = minimize(objective, np.zeros(2*r), jac=True, method="L-BFGS-B",
                          bounds=[(0, None)]*(2*r), options={"maxiter":self.max_iter, "ftol":1e-12, "gtol":1e-8})
        self.dual = result.x[:r]-result.x[r:]
        q = self.transform(p, a)
        self.calibration_violation = float(np.max(np.abs(np.einsum('i,ik,ikr->r', w, q, f))))
        if not result.success or self.calibration_violation > self.tolerance+2e-5:
            raise RuntimeError(f"FairProjection did not converge to its fitting constraints: {result.message}; gap={self.calibration_violation:g}")
        return self

    def transform(self, probability, group):
        p = probabilities(probability); a = groups(group, len(p))
        logits = np.log((p+self.smoothing)/(1+p.shape[1]*self.smoothing))-self.features.transform(p, a) @ self.dual
        return np.exp(logits-logsumexp(logits, axis=1)[:, None])
