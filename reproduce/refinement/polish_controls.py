"""Repeat the constrained optimization of each final shape and double to 160."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from transfer_controls import refine, root, save, split


def main():
    out = Path("polish")
    out.mkdir(exist_ok=False)

    def read(m):
        return np.load(f"transfer/best_{m}.npz")["y"]

    with ProcessPoolExecutor(6) as pool:
        jobs = [(read(m), m, 1800) for m in [5, 10, 20, 40, 80]]
        z = split(read(80), 160)
        rng = np.random.default_rng(7160)
        jobs.extend(
            [
                (x, 160, 1800)
                for x in [
                    z,
                    z + rng.normal(0, 0.01, len(z)),
                    z + rng.normal(0, 0.05, len(z)),
                ]
            ]
        )
        result = list(pool.map(refine, jobs))
    for m in (5, 10, 20, 40, 80, 160):
        group = [a for a, j in zip(result, jobs) if j[1] == m]
        i = int(np.argmin([r[0] for r in group]))
        t, y, stats = group[i]
        print(
            m,
            root(read(m), m) if m < 160 else "split",
            [r[0] for r in group],
            stats[-1],
            flush=True,
        )
        np.savez(
            out / f"polish_{m}.npz",
            stats=[r[2] for r in group],
            times=[r[0] for r in group],
        )
        save(out, m, y, t, steps=9)


if __name__ == "__main__":
    main()
