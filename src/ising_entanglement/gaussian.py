"""Quadratic Majorana capacity and coherent open-chain dynamics."""

import numpy as np
from scipy.linalg import expm


def capacity(k_ab):
    """Half the nuclear norm of the real cross-boundary Majorana block."""
    a = np.asarray(k_ab)
    if a.ndim != 2 or np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError("Expected a finite real matrix")
    return float(np.linalg.svd(a, compute_uv=False).sum() / 2)


def finite_entropy(n, width, mode="global", sign=1):
    """Open-chain ebits at floor(n/2) t0. Width in units of t0, including zero."""
    if not isinstance(n, int) or n < 2 or sign not in (-1, 1):
        raise ValueError("Use integer n >= 2 and sign ±1")
    if not 0 <= width <= 1 or mode not in ("global", "nested"):
        raise ValueError("Choose width in [0,1] and mode global or nested")
    return float(n // 2 - _covariance(n, width, mode, sign)[0])


T0 = np.pi / 4  # |J| = 1
WIDTHS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2)
Y = np.array([[0.0, 1.0], [-1.0, 0.0]])


def _steps(n, fraction, mode):
    """(duration, sites receiving a pi/2 turn). Zero duration allows ideal kicks."""
    m = n // 2
    tau = T0 * fraction
    assert 0 <= fraction <= 1 and mode in ("global", "nested")
    last = 0.0
    for r in range(1, m):
        yield (r * T0 - tau / 2) - last, ()
        margin = r if mode == "nested" else 0
        yield tau, tuple(range(margin, n - margin))
        last = r * T0 + tau / 2
    yield m * T0 - last, ()


def _covariance(n, fraction, mode, j):
    drift = np.diag([0.0, 2.0 * j] * (n - 1) + [0.0], 1)
    drift = drift - drift.T
    g = np.kron(np.eye(n), Y)
    t = 0.0
    for duration, sites in _steps(n, fraction, mode):
        assert duration >= -1e-12
        t += duration
        generator = duration * drift
        for i in sites:
            generator[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] += (np.pi / 2) * Y
        u = expm(generator)
        g = u @ g @ u.T
    m = n // 2
    assert abs(t - m * T0) < 1e-12
    assert np.max(abs(g @ g + np.eye(2 * n))) < 1e-10
    v = np.linalg.svd(g[: 2 * m, : 2 * m], compute_uv=False)[::2]
    if v[0] >= 1:
        from scipy.special import xlogy

        p = (1 + np.clip(v, 0, 1)) / 2
        return m + np.sum(xlogy(p, p) + xlogy(1 - p, 1 - p)) / np.log(2), v[0]
    # Stable form of 1 - h_2((1+v)/2) for small v.
    loss = np.sum(np.log1p(-v * v) + 2 * v * np.arctanh(v)) / (2 * np.log(2))
    return loss, v[0]
