"""Replay Table I and the independent five-point field scan."""

import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply

DATA = Path(__file__).resolve().parents[1] / "data/controls"
idx = np.arange(256)
edges = [(i, i + 1) for i in range(7)] + [(2, 5)]
energy = sum(1 - 2 * (((idx >> i) ^ (idx >> j)) & 1) for i, j in edges)
cols = np.column_stack([idx ^ (1 << i) for i in range(8)]).ravel()


def replay(control, t, field=False):
    psi = np.ones(256, complex) / 16
    total = t * np.pi / 4
    if field:
        for row in control:
            mat = csr_matrix(
                (np.tile(row, 256), cols, np.arange(0, 2049, 8)), shape=(256, 256)
            ) + diags(energy)
            psi = expm_multiply((-1j * total / len(control)) * mat, psi, traceA=0.0)
    else:
        assert abs(control[:, 0].sum() - 1.0) < 1e-12 and control[:, 0].min() >= 0
        for fraction, *angles in control:
            psi *= np.exp(-1j * total * fraction * energy)
            for j, a in enumerate(angles):
                psi = np.cos(a / 2) * psi - 1j * np.sin(a / 2) * psi[idx ^ (1 << j)]
    p = np.linalg.svd(psi.reshape(16, 16), compute_uv=False) ** 2
    assert abs(p.sum() - 1) < 1.0e-10
    return -p @ np.log2(np.maximum(p, 1e-30))


def check_gpu_fields():
    """Reconstruct both the split evolution and the exact interval evolution."""
    samples = np.loadtxt(DATA / "gpu_fields.csv", delimiter=",", skiprows=1)
    with (DATA / "gpu_checks.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert len(samples) == sum(int(r["K"]) for r in rows)
    lo, hi = 2.86, 2.88
    endpoints = {}
    for row in rows:
        t, k = float(row["T_over_t0"]), int(row["K"])
        assert t == round((lo + hi) / 2, 9)
        group = samples[samples[:, 0] == t]
        np.testing.assert_array_equal(group[:, 1], np.arange(1, k + 1))
        h = group[:, 2:]
        assert h.shape == (k, 8)
        # Merge neighboring X half steps. The first gives a global phase
        # on the all-plus input and the last preserves the cut entropy.
        kicks = np.zeros((k, 9))
        kicks[:, 0] = 1 / k
        kicks[:-1, 1:] = (h[:-1] + h[1:]) * (t * np.pi / (4 * k))
        split = replay(kicks, t)
        full = replay(h, t, field=True)
        for key in ("E_Strang", "E_replay"):
            assert abs(split - float(row[key])) < 1e-10
        assert abs(full - float(row["E_expm"])) < 1e-10
        assert abs(full - split - float(row["expm_minus_strang"])) < 1e-10
        assert (split >= 3.99) == (full >= 3.99)
        endpoints[t] = np.array([split, full])
        if split >= 3.99:
            hi = t
        else:
            lo = t
    times = lo + (hi - lo) * (3.99 - endpoints[lo]) / (endpoints[hi] - endpoints[lo])
    print(f"Five reoptimized fields: bracket [{lo}, {hi}] in units of t0.")
    print(f"Interpolations: Strang {times[0]:.8f}, full propagation {times[1]:.8f}.")


def main():
    controls = {}
    kicks = np.loadtxt(DATA / "kicks.csv", delimiter=",", skiprows=1)
    for m in (5, 10, 20, 40, 80, 160):
        g = kicks[kicks[:, 0] == m]
        np.testing.assert_array_equal(g[:, 1], np.arange(1, m + 1))
        controls[str(m)] = g[:, 2:]
    controls["VEEF"] = np.loadtxt(DATA / "field.csv", delimiter=",", skiprows=1)
    assert controls["VEEF"].shape == (226, 8)
    verified = {}
    with (DATA / "brackets.csv").open() as f:
        for r in csv.DictReader(f):
            m = r["M"]
            for k in ("lo", "hi"):
                t = float(r[k])
                if (m, t) not in verified:
                    verified[m, t] = replay(controls[m], t, m == "VEEF")
                assert abs(verified[m, t] - float(r["E_" + k])) < 1e-10
    assert len(verified) == 77
    print("All 77 sampled entropies reproduced within 1e-10 ebit.")
    check_gpu_fields()


if __name__ == "__main__":
    main()
