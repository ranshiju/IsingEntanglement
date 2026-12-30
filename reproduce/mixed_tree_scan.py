"""Two Clifford-time layers with a binary midpoint kick. No stochastic sampling.

Run python3 reproduce/mixed_tree_scan.py data/trees/tree_tree_topology.csv out/mixed.
"""

import csv
import sys
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np

INTERNAL = list(combinations(range(4), 2)) + list(combinations(range(4, 8), 2))
CROSS = [(2, 5), (3, 4)]
IDX = np.arange(256)
WT = np.array([i.bit_count() for i in range(256)])
WALSH = (1 - 2 * (WT[IDX[:, None] & IDX] % 2)).astype(float) / 256
INTERFACE = IDX[(IDX & 0b11000011) == 0]
POINTS = [("m", i / 100, 0.0) for i in range(101)] + [
    ("x", 1.0, i / 100) for i in range(101)
]


def edges(mask):
    return CROSS + [edge for i, edge in enumerate(INTERNAL) if mask >> i & 1]


def laplacian(mask):
    z = np.zeros(256, dtype=int)
    for i, j in edges(mask):
        z ^= (((IDX >> i) ^ (IDX >> j)) & 1) * ((1 << i) | (1 << j))
    return z


def scan(mask):
    # Each row of x2,z2 is one kick mask and each column one initial stabilizer.
    lap = laplacian(mask)
    x2 = IDX ^ (IDX[:, None] & lap)
    z2 = lap ^ lap[x2]
    sign = 1.0 - 2.0 * (WT[x2 & z2 & 240] % 2)
    w = WT + WT[x2]
    result = np.empty((len(POINTS), 256))
    for i, (_, m, x) in enumerate(POINTS):
        attenuation = (m**WT) * np.exp(-x * np.arange(17))[w]
        eig = (sign * attenuation) @ WALSH
        assert np.max(np.abs(eig.sum(axis=1) - 1)) < 1.0e-11
        result[i] = np.log2(np.maximum(1.0, np.abs(eig).sum(axis=1)))
    return result


def direct(mask, pulse, m, x):
    # Independent density propagation: full 8-spin ZZ phases, local Rx, partial transpose.
    z = 1 - 2 * ((IDX[:, None] >> np.arange(8)) & 1)
    phase = np.exp(-1j * np.pi / 4 * sum(z[:, i] * z[:, j] for i, j in edges(mask)))
    dist = WT[IDX[:, None] ^ IDX]
    channel = phase[:, None] * phase.conj()[None, :] * np.exp(-x * dist)
    rho = (m**dist / 256) * channel
    for j in range(8):
        if pulse >> j & 1:
            perm = IDX ^ (1 << j)
            rho = (rho - 1j * rho[perm, :]) / np.sqrt(2)
            rho = (rho + 1j * rho[:, perm]) / np.sqrt(2)
    pt = (rho * channel).reshape(16, 16, 16, 16).transpose(2, 1, 0, 3).reshape(256, 256)
    return np.log2(abs(np.linalg.eigvalsh(pt)).sum())


def main(source, folder):
    t = monotonic()
    folder.mkdir(exist_ok=True, parents=True)
    with open(source) as f:
        graphs = {
            int(r["internal_mask"]): int(r["E2_bin_max"]) for r in csv.DictReader(f)
        }
    assert len(graphs) == 256
    rng = np.random.default_rng(11103)
    with (
        (folder / "mixed.csv").open("w", newline="") as f,
        (folder / "validation.csv").open("w", newline="") as v,
    ):
        write = csv.writer(f).writerow
        check = csv.writer(v).writerow
        write(
            [
                "mask",
                "k",
                "axis",
                "m",
                "x",
                "first",
                "best",
                "pulse",
                "interface_only",
                "pulse345",
            ]
        )
        check(["mask", "m", "x", "pulse", "walsh", "density", "error"])
        maxerr = 0.0
        for n, (mask, k) in enumerate(sorted(graphs.items()), 1):
            scores = scan(mask)
            best = scores.max(axis=1)
            assert abs(best[100] - k) < 1.0e-10 and np.max(best) < k + 1.0e-10
            assert np.max(abs(scores[100] - scores[101])) < 1.0e-10
            for i, (axis, m, x) in enumerate(POINTS):
                first = 2 * max(0.0, 2 * np.log2(1 + m * np.exp(-x)) - 1.0)
                pulse = np.argmax(scores[i])
                restricted = max(scores[i, INTERFACE])
                if x == 0:
                    assert abs(restricted - best[i]) < 1.0e-10
                floor = (
                    k + 8 * np.log2((1 + m) / 2) + 16 * np.log2((1 + np.exp(-x)) / 2)
                )
                assert best[i] + 1.0e-10 >= floor
                write(
                    [
                        mask,
                        k,
                        axis,
                        m,
                        x,
                        first,
                        best[i],
                        pulse,
                        restricted,
                        scores[i, 28],
                    ]
                )
            if n % 16 == 0 or mask in (2665, 2281):
                for i in [50, 90, 106, 111, 121, 151]:
                    _, m, x = POINTS[i]
                    for pulse in [np.argmax(scores[i]), int(rng.integers(256))]:
                        val = direct(mask, pulse, m, x)
                        err = abs(val - scores[i, pulse])
                        check([mask, m, x, pulse, scores[i, pulse], val, err])
                        maxerr = max(maxerr, err)
                        assert err < 1.0e-10
            if n % 32 == 0:
                f.flush()
                print(
                    f"{n}/256, elapsed {monotonic() - t:.1f}s, max error {maxerr:.3g}",
                    flush=True,
                )
    print("DONE", np.__version__, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
