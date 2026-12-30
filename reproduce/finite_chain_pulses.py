"""Always-on open Ising chain, centered rectangular X pulses. No Trotter steps.

Usage: python3 -B finite_chain_pulses.py OUTPUT_DIRECTORY
Site 1 is the low bit in the spin calculation. The cut follows floor(N/2).
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply

T0 = np.pi / 4  # |J| = 1
WIDTHS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2)
Y = np.array([[0.0, 1.0], [-1.0, 0.0]])


def steps(n, fraction, mode):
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


def covariance(n, fraction, mode, j):
    drift = np.diag([0.0, 2.0 * j] * (n - 1) + [0.0], 1)
    drift = drift - drift.T
    g = np.kron(np.eye(n), Y)
    t = 0.0
    for duration, sites in steps(n, fraction, mode):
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
    # Stable form of 1 - h_2((1+v)/2) for small v.
    loss = np.sum(np.log1p(-v * v) + 2 * v * np.arctanh(v)) / (2 * np.log(2))
    return loss, v[0]


def spins(n, fraction, mode, j):
    """Propagate the actual ZZ+X Hamiltonian on the full spin vector."""
    d = 2**n
    idx = np.arange(d)
    zz = sum(1 - 2 * (((idx >> i) ^ (idx >> (i + 1))) & 1) for i in range(n - 1))
    psi = np.ones(d, complex) / np.sqrt(d)
    for duration, sites in steps(n, fraction, mode):
        if not sites:
            psi *= np.exp(-1j * j * duration * zz)
            continue
        h = diags(j * duration * zz, format="csr")
        for i in sites:
            h += csr_matrix((np.full(d, T0), (idx, idx ^ (1 << i))), shape=(d, d))
        psi = expm_multiply(-1j * h, psi)
    p = np.linalg.svd(psi.reshape(-1, 2 ** (n // 2)), compute_uv=False) ** 2
    assert abs(p.sum() - 1.0) < 1e-11
    return -p @ np.log2(p)


def linear_test(n, j):
    """Exact pattern test in the frame with a final local quarter turn."""
    m = n // 2
    p = np.kron(np.eye(n, dtype=int), Y.astype(int))
    u = np.diag([0, j] * (n - 1) + [0], 1)
    u = u - u.T
    u[0, 0] = u[-1, -1] = 1
    w = p @ u
    rem = np.diag([-j, j] * (n - 1), 2)
    rem = rem - rem.T
    q = np.linalg.matrix_power(w, m)
    g = q @ p @ q.T
    assert not g[: 2 * m, : 2 * m].any()
    for s in range(1, m):
        rem = w @ rem @ w.T
        assert not (rem @ g - g @ rem)[: 2 * m, : 2 * m].any()


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    with (folder / "open_chain.csv").open("w", newline="") as f:
        write = csv.writer(f).writerow
        write(
            [
                "N",
                "J",
                "mode",
                "tau_over_t0",
                "E",
                "deficit",
                "max_nu",
                "E_spin",
                "abs_error",
            ]
        )
        for n in range(2, 33):
            for j in (1, -1):
                linear_test(n, j)
                for mode in ("global", "nested"):
                    rows = {}
                    for a in WIDTHS:
                        loss, v = covariance(n, a, mode, j)
                        ent = n // 2 - loss
                        spin = err = ""
                        if n <= 10:
                            spin = spins(n, a, mode, j)
                            err = abs(ent - spin)
                            errors.append(err)
                            assert err < 1e-10, (n, mode, a, err)
                        if a == 0:
                            assert v < 1e-11
                        if mode == "global":
                            assert v <= 32 * ((n // 2 - 1) * a * T0) ** 2 + 1e-12
                        write([n, j, mode, a, ent, loss, v, spin, err])
                        rows[a] = loss
                    if n >= 4:
                        power = np.log2(rows[0.002] / rows[0.001])
                        assert abs(power - (4 if mode == "global" else 2)) < 0.02, (
                            n,
                            power,
                        )
            if n % 8 == 0:
                print("verified through N =", n, flush=True)
    print("spin comparisons", len(errors), "max error", max(errors))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
