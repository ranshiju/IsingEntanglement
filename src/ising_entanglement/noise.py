"""Two binary Ising layers with X polarization and independent Z dephasing."""

import numpy as np

from .replenishment import _bits


def _scores(g, pulses, eta, x):
    if not (0 <= eta <= 1 and 0 <= x and np.isfinite(x)):
        raise ValueError("Require 0 <= eta <= 1 and finite x >= 0")
    if g.n > 20:
        raise ValueError("Use at most 20 sites for this exact transform")
    d = 1 << g.n
    s = np.arange(d)
    lap = np.array([g.laplacian(i) for i in range(d)])
    w = np.array([i.bit_count() for i in range(d)])
    left = _bits(g.left, g.n)
    for p in pulses:
        b = s ^ (lap & p)
        c = lap ^ lap[b]
        v = (1 - 2 * (w[b & c & left] % 2)) * eta**w * np.exp(-x * (w + w[b]))
        # In-place Walsh transform. Transposing A or B gives the same trace norm.
        h = 1
        while h < d:
            rows = v.reshape(-1, 2 * h)
            a, b = rows[:, :h].copy(), rows[:, h:].copy()
            rows[:, :h], rows[:, h:] = a + b, a - b
            h *= 2
        yield float(np.log2(max(1.0, np.sum(abs(v)) / d)))


def logarithmic_negativity(g, sites, eta=1.0, x=0.0):
    """Two-layer log2 negativity for a specified binary midpoint kick, x = gamma*t0."""
    return next(_scores(g, [_bits(sites, g.n)], float(eta), float(x)))


def best_binary(g, eta=1.0, x=0.0):
    """Return (maximum log2 negativity, sites) by exhaustive search on <=10 spins."""
    if g.n > 10:
        raise ValueError("Use at most 10 spins for the full binary scan")
    scores = list(_scores(g, range(1 << g.n), float(eta), float(x)))
    p = int(np.argmax(scores))
    return scores[p], tuple(i + 1 for i in range(g.n) if (p >> i) & 1)
