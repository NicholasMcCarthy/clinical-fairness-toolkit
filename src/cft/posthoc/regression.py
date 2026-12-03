"""Continuous-target postprocessors, independently implemented from the papers.

References: Chzhen et al. (NeurIPS 2020), arXiv:2006.07286;
Chzhen & Schreuder (Annals of Statistics 2022), doi:10.1214/22-AOS2198;
Romano et al. (HDSR 2020), doi:10.1162/99608f92.03f00592.
Code references inspected: rxian/fair-regression/postprocess.py and
yromano/cqr/nonconformist/{icp,nc}.py; pinned provenance in references.json.
No upstream code or deep-learning dependency is imported here.
"""
import numpy as np
from .common import (IncompatiblePostprocessor, check_groups, groups, vector,
                     weighted_quantile, weights)


class WassersteinRepair:
    """Group-aware 1D empirical Wasserstein barycenter and partial repair.

    alpha=0 is full repair; alpha=1 leaves predictions unchanged. The optimal
    squared-Wasserstein interpolation retains sqrt(alpha) of the original
    score (Chzhen & Schreuder), not alpha. Finite/tied empirical scores do not
    imply exact population DP. Mid-ranks handle ties deterministically; the
    paper's jitter-based distribution-free theorem is not claimed for ties.
    """
    def __init__(self, alpha=0.):
        if not 0 <= float(alpha) <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        self.alpha = float(alpha)

    def fit(self, prediction, group, sample_weight=None):
        p = vector(prediction)
        a, w = groups(group, len(p)), weights(sample_weight, len(p))
        self.samples, self.mass, self.cdf = {}, {}, {}
        for g in sorted(set(a)):
            mask = a == g
            self.samples[g] = (p[mask], w[mask])
            self.mass[g] = float(w[mask].sum())
            unique, inverse = np.unique(p[mask], return_inverse=True)
            counts = np.bincount(inverse, weights=w[mask], minlength=len(unique))
            mid = (np.cumsum(counts) - .5 * counts) / counts.sum()
            self.cdf[g] = (unique, mid)
        if len(self.samples) < 2:
            raise IncompatiblePostprocessor("Distributional parity needs at least two calibration groups")
        return self

    def transform(self, prediction, group):
        p = vector(prediction)
        a = groups(group, len(p))
        check_groups(a, self.samples)
        if self.alpha == 1:
            return p.copy()
        result = np.empty_like(p)
        for g in self.samples:
            mask = a == g
            x, rank = self.cdf[g]
            u = np.interp(p[mask], x, rank, left=0., right=1.)
            repaired = sum(self.mass[h] * weighted_quantile(v, u, w) for h, (v, w) in self.samples.items())
            result[mask] = np.sqrt(self.alpha)*p[mask] + (1-np.sqrt(self.alpha))*repaired
        return result


class GroupConformal:
    """Mondrian split-conformal symmetric intervals around a frozen predictor.

    Calibration units must be exchangeable within group. When cluster IDs are
    supplied, the calibration score is the maximum residual per cluster/group:
    the target becomes simultaneous within-cluster coverage for a new cluster
    containing that group. Arbitrary survey/person weights are not likelihood
    ratios and cannot silently be used as weighted conformal calibration.
    """
    def __init__(self, miscoverage=.1):
        if not 0 < float(miscoverage) < 1:
            raise ValueError("miscoverage must lie strictly between zero and one")
        self.miscoverage = float(miscoverage)

    def fit(self, prediction, outcome, group, sample_weight=None, cluster=None):
        p, y = vector(prediction), vector(outcome)
        if len(p) != len(y):
            raise ValueError("Outcomes and predictions differ in length")
        a = groups(group, len(p))
        normalized = weights(sample_weight, len(p))
        if sample_weight is not None and not np.all(normalized == normalized[0]):
            raise IncompatiblePostprocessor("Survey weights require a separately validated weighted-conformal sampling contract")
        self.radii, self.counts = {}, {}
        units = np.arange(len(p)).astype(str) if cluster is None else groups(cluster, len(p))
        for g in sorted(set(a)):
            mask = a == g
            scores = np.array([np.max(np.abs(y[mask & (units == u)]-p[mask & (units == u)])) for u in np.unique(units[mask])])
            n = len(scores)
            k = int(np.ceil((n+1)*(1-self.miscoverage)))
            self.radii[g] = float(np.sort(scores)[k-1]) if k <= n else float("inf")
            self.counts[g] = n
        self.clustered = cluster is not None
        return self

    def transform(self, prediction, group):
        p, a = vector(prediction), groups(group, len(prediction))
        check_groups(a, self.radii)
        radius = np.array([self.radii[g] for g in a])
        return np.column_stack([p-radius, p+radius])
