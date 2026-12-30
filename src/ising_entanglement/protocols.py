"""Chronological spin protocols. Intervals are expressed in units of t0."""

import numpy as np

from .replenishment import Network, _bits


def chain(n, ring=False):
    """Return (network, durations, kicks) for the central cut and ideal pulses."""
    if n < 2 or (ring and (n < 4 or n % 2)):
        raise ValueError("Use n >= 2 for a line, or even n >= 4 for a ring")
    edges = [(i, i + 1) for i in range(1, n)]
    m = n // 2
    if ring:
        edges.append((1, n))
        times = (1.0,) * (m // 2) + (0.5,) * (m % 2)
        kicks = (tuple(range(1, n + 1)),) * (len(times) - 1)
    else:
        times = (1.0,) * m
        kicks = tuple(tuple(range(r + 1, n - r + 1)) for r in range(1, m))
    return Network(n, edges, range(1, m + 1)), times, kicks


def spin_entropy(g, times, kicks, sign=1):
    """Small-system state-vector check. Returns pure-state entropy in ebits."""
    if g.n > 20:
        raise ValueError("State-vector check is restricted to at most 20 sites")
    if sign not in (-1, 1) or len(times) != len(kicks) + 1:
        raise ValueError("Specify sign ±1 and one more interval than kicks")
    idx = np.arange(1 << g.n)
    energy = sum(
        1 - 2 * (((idx >> (u - 1)) ^ (idx >> (v - 1))) & 1) for u, v in g.edges
    )
    psi = np.ones(idx.size, complex) / np.sqrt(idx.size)
    for r, t in enumerate(times):
        if not np.isfinite(t) or t < 0:
            raise ValueError("Durations must be finite and nonnegative")
        psi *= np.exp(-1j * sign * t * np.pi / 4 * energy)
        if r < len(kicks):
            sites = tuple(kicks[r])
            _bits(sites, g.n)
            for j in sites:
                psi = (psi - 1j * psi[idx ^ (1 << (j - 1))]) / np.sqrt(2)
    order = [g.n - j for j in g.left] + [
        g.n - j for j in range(1, g.n + 1) if j not in g.left
    ]
    mat = psi.reshape((2,) * g.n).transpose(order).reshape(1 << len(g.left), -1)
    p = np.linalg.svd(mat, compute_uv=False) ** 2
    return float(-p[p > 0] @ np.log2(p[p > 0]))
