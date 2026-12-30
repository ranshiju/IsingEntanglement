"""Transfer learned fast-X controls across segment counts and keep verified roots."""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from crossing_controls import replay, root, shape, solve, split, target


def compress(y, n, m):
    # Retain the longest m segments. Intervening X rotations add at zero duration.
    keep = np.sort(np.argsort(-(y[-n:] ** 2), kind="stable")[:m])
    cumul = np.vstack((np.zeros(8), y[:-n].reshape(-1, 8))).cumsum(axis=0)
    angles = np.diff(cumul[keep], axis=0)
    z = y[-n:][keep]
    return np.r_[angles.ravel(), z * (np.linalg.norm(y[-n:]) / np.linalg.norm(z))]


def refine(job):
    y, m, budget = job
    t, x, stats = solve((y, m, budget))
    tbase = root(y, m)
    if tbase < t:
        t, x = tbase, y.copy()
    if np.isfinite(t):
        x[-m:] *= 3 * np.sqrt(t) / np.linalg.norm(x[-m:])
    return t, x, stats


def save(out, m, y, t, steps=6):
    x = shape(y, m)
    assert abs(replay(x, t, m) - target) < 2.0e-10
    np.savez(out / f"best_{m}.npz", y=y, t=t)
    with (out / f"bracket_{m}.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["M", "step", "lo", "hi", "E_lo", "E_hi", "interp", "root"])
        lo = np.floor(20 * t) / 20
        hi = lo + 0.05

        def val(q):
            e = replay(x, q, m)
            np.savez(
                out / f"control_{m}_{q:.10f}.npz",
                angles=y[:-m].reshape(-1, 8),
                dt=q * y[-m:] ** 2 / (9 * t),
                t=q,
                E=e,
            )
            return e

        el, eh = val(lo), val(hi)
        for k in range(steps + 1):
            assert el < target <= eh, (m, t, lo, hi, el, eh)
            wr.writerow(
                [m, k, lo, hi, el, eh, lo + (hi - lo) * (target - el) / (eh - el), t]
            )
            if k == steps:
                break
            mid = round((lo + hi) / 2, 10)
            e = val(mid)
            if e >= target:
                hi, eh = mid, e
            else:
                lo, el = mid, e


def run(folder, budget, workers):
    out = Path(folder)
    out.mkdir(exist_ok=False)
    start = time.monotonic()

    def read(s, m):
        return np.load(f"s{s}/starts_{m}.npz")["y"]

    best = {}
    with ProcessPoolExecutor(workers) as pool:
        for m in (40, 20, 10, 5, 10, 20, 40, 80):
            if m not in best:
                source = [read(s, m) for s in (42, 314)]
                source.extend(compress(read(s, 80), 80, m) for s in (42, 314))
                if 2 * m in best:
                    source.append(compress(best[2 * m], 2 * m, m))
                if m == 80:
                    source.append(split(best[40], 80))
            else:
                z = split(best[m // 2], m)
                rng = np.random.default_rng(7000 + m)
                source = [best[m], z] + [
                    z + rng.normal(0, s, len(z)) for s in (0.01, 0.05, 0.2)
                ]
            result = list(pool.map(refine, [(y, m, budget) for y in source]))
            times = [r[0] for r in result]
            i = np.argmin(times)
            t, y, _ = result[i]
            assert np.isfinite(t)
            np.savez(
                out / f"history_{len(list(out.glob('history*')))}.npz",
                times=times,
                stats=[r[2] for r in result],
                m=m,
                y=y,
            )
            best[m] = y
            print(m, round(time.monotonic() - start, 1), times, flush=True)
        for m, y in best.items():
            save(out, m, y, root(y, m))
    print("DONE", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
