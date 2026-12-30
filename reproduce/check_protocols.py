"""Generate chronological pulse lists and check Appendix H by full spin evolution.

Run python3 -B check_protocols.py OUTPUT_DIR. Requires NumPy only.
All sites are numbered from one. The least significant basis bit is site 1.
"""

import csv
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

CROSS = ((3, 6), (4, 5))
S = (3, 4, 5, 6)
INTERNAL = tuple(combinations(range(1, 5), 2)) + tuple(combinations(range(5, 9), 2))


def trees(start):
    sites = range(start, start + 4)
    for edges in combinations(combinations(sites, 2), 3):
        seen = {start}
        for _ in range(3):
            for i, j in edges:
                if i in seen or j in seen:
                    seen.update((i, j))
        if len(seen) == 4:
            yield edges


def rank(vectors):
    pivots = {}
    for v in vectors:
        while v:
            i = v.bit_length()
            if i not in pivots:
                pivots[i] = v
                break
            v ^= pivots[i]
    return len(pivots)


def laplacian(edges, x):
    z = 0
    for a, b in edges:
        if (x >> (a - 1) ^ x >> (b - 1)) & 1:
            z ^= (1 << (a - 1)) | (1 << (b - 1))
    return z


def two_layer_kick(edges):
    columns = {i: laplacian(edges, 1 << (i - 1)) for i in S}
    for size in (4, 3, 2):
        for c in combinations(S, size):
            if all(rank(columns[i] & side for i in c) == size for side in (15, 240)):
                return c
    raise AssertionError(edges)


def exact(edges, kicks):
    # Propagate each X_j generator, then restrict its binary coordinates to B.
    projected = []
    for j in range(8):
        x = 1 << j
        z = laplacian(edges, x)
        for sites in kicks:
            x ^= z & sum(1 << (i - 1) for i in sites)
            z ^= laplacian(edges, x)
        projected.append((x >> 4) | ((z >> 4) << 4))
    return rank(projected) - 4


def spin_simulator(n, edges, sign):
    idx = np.arange(1 << n)
    z = [1 - 2 * ((idx >> j) & 1) for j in range(n)]
    energy = sign * sum(z[i - 1] * z[j - 1] for i, j in edges)
    phase = np.exp(-1j * np.pi / 4 * energy)
    half = np.exp(-1j * np.pi / 8 * energy)

    def evaluate(kicks, final_half=False):
        psi = np.ones(len(idx), dtype=complex) / np.sqrt(len(idx))
        for sites in kicks:
            psi *= phase
            for j in sites:
                psi = (psi - 1j * psi[idx ^ (1 << (j - 1))]) / np.sqrt(2)
        psi *= half if final_half else phase
        p = np.linalg.svd(psi.reshape(-1, 1 << (n // 2)), compute_uv=False) ** 2
        assert abs(p.sum() - 1) < 1e-11
        p = p[p > 0]
        return float(-p @ np.log2(p))

    return evaluate


def chains():
    diffs = []
    for n in range(2, 13):
        for ring, sign in product((False, True), (-1, 1)):
            if ring and (n % 2 or n < 4):
                continue
            m = n // 2
            edges = [(j, j + 1) for j in range(1, n)]
            if ring:
                edges.append((1, n))
                kicks = [range(1, n + 1)] * ((m - 1) // 2)
            else:
                kicks = [range(r + 1, n - r + 1) for r in range(1, m)]
            value = spin_simulator(n, edges, sign)(kicks, ring and m % 2 == 1)
            diffs.append(abs(value - m))
    assert max(diffs) < 1e-11
    print("Chain checks", len(diffs), "max error", max(diffs))


def candidates():
    for triple, i, j in product(combinations(S, 3), (1, 2), (7, 8)):
        yield (i, *triple, j), triple


def fmt(sites):
    return " ".join(map(str, sites))


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    chains()
    pairs = list(candidates())
    assert len(set(pairs)) == 16
    counts, unique = Counter(), Counter()
    errors = []
    with (out / "tree_schedules.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mask",
                "edges_A",
                "edges_B",
                "E2_max",
                "two_layer_P1",
                "depth_for_4",
                "for_4_P1",
                "for_4_P2",
                "successful_triples_and_interiors",
            ]
        )
        for a, b in product(trees(1), trees(5)):
            edges = a + b + CROSS
            mask = sum(1 << INTERNAL.index(e) for e in a + b)
            spin = [spin_simulator(8, edges, j) for j in (-1, 1)]
            kick = two_layer_kick(edges)
            best = len(kick)
            assert exact(edges, [kick]) == best
            ok = []
            for kicks in [(kick,), *pairs]:
                value = exact(edges, kicks)
                for run in spin:
                    errors.append(abs(run(kicks) - value))
                if len(kicks) == 2 and value == 4:
                    ok.append(kicks)
            counts[best, len(ok)] += 1
            if best < 4:
                assert ok
                if len(ok) == 1:
                    unique[ok[0]] += 1
                first, second = ok[0]
            else:
                first, second = kick, ()
            if mask == 2665:
                assert exact(edges, [(2, 3, 4, 5, 6, 7)] * 2) == 4

            def links(tree):
                return " ".join(f"{i}-{j}" for i, j in tree)

            w.writerow(
                [
                    mask,
                    links(a),
                    links(b),
                    best,
                    fmt(kick),
                    2 if best == 4 else 3,
                    fmt(first),
                    fmt(second),
                    len(ok),
                ]
            )
    assert sum(counts.values()) == 256 and max(errors) < 1e-11
    assert [sum(v for (e, k), v in counts.items() if e == s) for s in [2, 3, 4]] == [
        22,
        170,
        64,
    ]
    print(
        "Counts by (two-layer optimum, successful candidate count)",
        sorted(counts.items()),
    )
    print("Schedules uniquely required within the 16 choices", len(unique))
    print("Tree checks", len(errors), "max error", max(errors))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
