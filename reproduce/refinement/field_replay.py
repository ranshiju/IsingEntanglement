"""Check optimized piecewise-constant fields with full Hamiltonian exponentials."""

from pathlib import Path

import numpy as np
from refine_table_I import t0
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply

idx = np.arange(256)
edges = [(i, i + 1) for i in range(7)] + [(2, 5)]
energy = sum(1 - 2 * (((idx >> i) ^ (idx >> j)) & 1) for i, j in edges)
cols = np.column_stack([idx ^ (1 << i) for i in range(8)]).ravel()


def exact(field, t):
    psi = np.ones(256, complex) / 16
    dt = t * t0 / len(field)
    for row in field:
        mat = csr_matrix(
            (np.tile(row, 256), cols, np.arange(0, 2049, 8)), shape=(256, 256)
        ) + diags(energy)
        psi = expm_multiply((-1j * dt) * mat, psi, traceA=0.0)
    p = np.linalg.svd(psi.reshape(16, 16), compute_uv=False) ** 2
    assert abs(p.sum() - 1) < 1.0e-10
    return -p @ np.log2(np.maximum(p, 1e-30))


if __name__ == "__main__":
    import csv
    import sys

    path = Path(sys.argv[1])
    with (path / "exact.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["T_over_t0", "K", "E_Strang", "E_expm", "difference"])
        for file in sorted(path.glob("field_*.npz")):
            a = np.load(file)
            field = a["field"]
            t = float(a["t"])
            e = exact(field, t)
            wr.writerow([t, len(field), float(a["E"]), e, e - a["E"]])
            print(t, float(a["E"]), e, e - a["E"], flush=True)
