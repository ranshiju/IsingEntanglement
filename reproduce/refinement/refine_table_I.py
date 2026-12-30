"""Shared adjoint library interface and independent Schmidt replay."""

import ctypes as ct
from pathlib import Path

import numpy as np

lib = ct.CDLL(str(Path("fast_x_adjoint.so").resolve()))
for f, k in ((lib.forward, 4), (lib.backward, 6)):
    f.argtypes = [ct.c_int] + [ct.c_void_p] * k
    f.restype = None
idx = np.arange(256)
edges = [(i, i + 1) for i in range(7)] + [(2, 5)]
h = np.array(
    sum(1 - 2 * (((idx >> i) ^ (idx >> j)) & 1) for i, j in edges), dtype=float
)
t0 = np.pi / 4
target = 3.99


def replay(x, t, m):
    # Independent big-endian NumPy propagation and Schmidt decomposition.
    w = np.exp(x[-m:] - x[-m:].max())
    psi = np.ones(256, complex) / 16
    for k, d in enumerate(t * t0 * w / w.sum()):
        if k:
            for j, phi in enumerate(x[8 * (k - 1) : 8 * k]):
                psi = (
                    np.cos(phi / 2) * psi - 1j * np.sin(phi / 2) * psi[idx ^ (128 >> j)]
                )
        psi *= np.exp(
            -1j * d * h[idx.reshape(256)].reshape([2] * 8).transpose().ravel()
        )
    p = np.linalg.svd(psi.reshape(16, 16), compute_uv=False) ** 2
    return -p @ np.log2(np.maximum(p, 1e-30))
