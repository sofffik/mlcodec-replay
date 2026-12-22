"""Sequential expected improvement on a discrete optimizer grid, using NumPy only.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import math

import numpy as np


MAX_GRID = 4096
MAX_EVALUATIONS = 128


def _coordinates(grid):
    # Ranks give equal prior spacing to adjacent choices in e.g. an exponential
    # learning-rate grid. The two betas have their own coordinates.
    def flatten(params):
        for key, value in params.items():
            if key == "betas":
                yield from value
            else:
                yield value

    rows = np.array([list(flatten(p)) for p in grid], dtype=np.float64)
    for column in rows.T:
        values, ranks = np.unique(column, return_inverse=True)
        column[:] = ranks / max(1, len(values) - 1)
    return rows


def _distance(a, b):
    delta = a[:, None, :] - b[None, :, :]
    return np.einsum("ijk,ijk->ij", delta, delta)


def _improvement(x, y, pool):
    """Posterior expected positive gain over the best observed utility."""
    # Bound the scores before centering so even opposite float64 extremes
    # cannot overflow the mean or the variance.
    y = y / max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    y = (y - y.mean()) / max(float(y.std()), 1e-12)
    length = 0.35
    kernel = np.exp(-_distance(x, x) / (2 * length ** 2))
    kernel.flat[::len(y) + 1] += 1e-6  # diagonal noise for nearly coincident points
    cross = np.exp(-_distance(x, pool) / (2 * length ** 2))
    chol = np.linalg.cholesky(kernel)
    projection = np.linalg.solve(chol, cross)
    mean = np.linalg.solve(chol, y) @ projection
    sd = np.sqrt(np.maximum(1 - np.sum(projection ** 2, axis=0), 1e-12))
    delta = mean - y.max()
    z = delta / sd
    cdf = np.fromiter((0.5 * math.erfc(-v / math.sqrt(2)) for v in z), float, count=len(pool))
    density = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    return delta * cdf + sd * density


class BayesianOrder:
    """Pick each new point after previous trial scores become available."""

    def __init__(self, grid, mode, seed):
        self.grid = grid
        self.points = _coordinates(grid)
        self.sign = 1 if mode == "max" else -1
        self.remaining = np.random.default_rng(seed).permutation(len(grid))
        self.used = []

    def pick(self, trials):
        pool = self.points[self.remaining]
        valid = [i for i, t in enumerate(trials) if math.isfinite(t.score)]
        if len(valid) >= 2:
            x = self.points[[self.used[i] for i in valid]]
            y = self.sign * np.array([trials[i].score for i in valid])
            index = int(np.argmax(_improvement(x, y, pool)))
        elif self.used:
            # A diverse second observation, or a fresh region after failures.
            index = int(np.argmax(_distance(pool, self.points[self.used]).min(axis=1)))
        else:
            index = 0
        chosen = self.remaining[index]
        self.remaining = np.delete(self.remaining, index)
        self.used.append(chosen)
        return self.grid[chosen]
