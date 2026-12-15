"""Allocate global-routing calls using geometry and the measured history of one design."""

import warnings

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc, t
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from ..evaluation.selection import front


def maximin(proxy, count, previous=()):
    """Spread proposals over nondominated features before using dominated points."""
    n = len(proxy)
    joined = np.vstack([proxy, previous]) if len(previous) else np.asarray(proxy)
    z = (joined - joined.min(0)) / np.maximum(np.ptp(joined, axis=0), 1e-12)
    selected, anchors = [], list(range(n, len(z)))
    pool = set(range(n))
    preferred = set(front(z[:n]))
    while pool and len(selected) < count:

        def priority(i):
            distance = np.linalg.norm(z[anchors] - z[i], axis=1).min() if anchors else 0
            return -distance, np.linalg.norm(z[i]), i

        if not preferred:
            pending = sorted(pool)
            preferred = {pending[i] for i in front(z[pending])}
        best = min(preferred, key=priority)
        selected.append(best)
        pool.remove(best)
        preferred.discard(best)
        anchors.append(best)
    return selected


def predict(x, y, proposals, seed):
    """Refit standardization and independent Matérn models on each training fold."""
    active = np.ptp(x, axis=0) > 1e-12
    if not active.any():
        return np.tile(y.mean(0), (len(proposals), 1)), np.zeros((len(proposals), y.shape[1]))
    scaler = StandardScaler().fit(x[:, active])
    obs, query = scaler.transform(x[:, active]), scaler.transform(proposals[:, active])
    means, deviations = [], []
    for k, target in enumerate(y.T):
        if np.ptp(target) <= 1e-12:
            means.append(np.full(len(query), target[0]))
            deviations.append(np.zeros(len(query)))
            continue
        kernel = ConstantKernel() * Matern(np.ones(obs.shape[1]), nu=2.5) + WhiteKernel(0.001)
        gp = GaussianProcessRegressor(
            kernel, normalize_y=True, random_state=seed + k, n_restarts_optimizer=1
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(obs, target)
        mean, std = gp.predict(query, return_std=True)
        means.append(mean)
        deviations.append(std)
    return np.stack(means, axis=1), np.stack(deviations, axis=1)


def calibrated(x, y, seed):
    """One-sided leave-one-out improvement over the training-fold mean."""
    gains = []
    for j in range(len(y)):
        train = np.arange(len(y)) != j
        baseline = y[train].mean(0)
        scale = y[train].std(0)
        scale = np.where(scale > 1e-9, scale, np.maximum(abs(baseline), 1.0))
        mean, _ = predict(x[train], y[train], x[j : j + 1], seed)
        gains.append(np.mean(((baseline - y[j]) / scale) ** 2 - ((mean[0] - y[j]) / scale) ** 2))
    error = np.std(gains, ddof=1) / np.sqrt(len(gains))
    return np.mean(gains) > t.ppf(0.95, len(gains) - 1) * error


def expected_improvement(means, stds, observed, seed):
    """Integrate the probability of dominating unclaimed volume on a Sobol grid."""
    low = observed.min(0)
    span = np.ptp(observed, axis=0)
    span[span == 0] = 1.0
    known = (observed[front(observed)] - low) / span
    unit = qmc.Sobol(observed.shape[1], scramble=True, seed=seed).random_base2(12)
    result = []
    for mean, std in zip((means - low) / span, stds / span):
        lower = np.minimum(mean - 7 * std, 0.0)
        grid = lower + (1.1 - lower) * unit
        free = np.ones(len(grid), dtype=bool)
        for point in known:
            free &= ~np.all(point <= grid, axis=1)
        cdf = ndtr((grid[free] - mean) / np.maximum(std, 1e-12))
        result.append(np.prod(1.1 - lower) * cdf.prod(1).sum() / len(grid))
    return np.asarray(result)


def acquire_pair(features, starts, history, seed):
    """Choose a first point across the bank, then restrict the next choice to its start."""
    previous = np.array([r.features for r in history])
    if len(history) >= 3:
        dim = np.count_nonzero(np.ptp(previous, axis=0) > 1e-12)
        values = np.stack([r.measurement.objectives for r in history])
        if dim and len(history) > dim and calibrated(previous, values, seed):
            means, std = predict(previous, values, features, seed)

            def choose(ids, observed, key):
                return ids[expected_improvement(means[ids], std[ids], observed, key).argmax()]

            first = choose(np.arange(len(features)), values, seed)
            options = partners(starts, first)
            second = choose(options, np.vstack([values, means[first]]), seed + 1)
            return int(first), int(second), "gp_ehvi"
    anchors = previous[:, :3] if len(previous) else np.empty((0, 3))
    proxy = features[:, :3]
    first = maximin(proxy, 1, anchors)[0]
    options = partners(starts, first)
    second = maximin(proxy[options], 1, np.vstack([anchors, proxy[first]]))[0]
    return first, int(options[second]), "pareto_maximin"


def partners(starts, first):
    return np.flatnonzero((starts == starts[first]) & (np.arange(len(starts)) != first))
