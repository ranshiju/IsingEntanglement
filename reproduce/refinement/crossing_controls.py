"""Find feasible 3.99-ebit times, then bracket crossings of fixed pulse shapes.
Compile fast_x_adjoint.cpp in the working directory. Time is in units of t0.
"""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from refine_table_I import h, lib, replay, t0, target
from scipy.optimize import brentq, minimize


def value(y, m):
    # Optimize signed square roots of durations, with a fixed scale for conditioning.
    y = np.ascontiguousarray(y, dtype=float)
    z = y[-m:]
    dt = t0 * z**2 / 9
    a = np.empty(256, dtype=complex)
    args = [m, y.ctypes.data, dt.ctypes.data, h.ctypes.data, a.ctypes.data]
    lib.forward(*args)
    A = a.reshape(16, 16)
    p, u = np.linalg.eigh(A @ A.conj().T)
    log = np.log2(np.maximum(p, 1.0e-30))
    E = -p @ log
    b = np.ascontiguousarray(((u * (-log)) @ u.conj().T) @ A)
    grad = np.empty_like(y)
    lib.backward(*args, b.ctypes.data, grad.ctypes.data)
    grad[-m:] *= 2 * t0 * z / 9
    return E, grad


def obj(y, m, lam, rho):
    E, g = value(y, m)
    delta = target - E
    z = y[-m:]
    d = -(lam + rho * delta) * g
    d[-m:] += 2 * z / 9
    return z @ z / 9 + delta * (lam + 0.5 * rho * delta), d


def split(y, m):
    th = np.zeros((m - 1, 8))
    th[1::2] = y[: -m // 2].reshape(-1, 8)
    return np.r_[th.ravel(), np.repeat(y[-m // 2 :] / np.sqrt(2), 2)]


def shape(y, m):
    w = y[-m:] ** 2
    return np.r_[y[:-m], np.log(np.maximum(w, 1.0e-300))]


def fixed(y, m, t):
    q = y.copy()
    q[-m:] *= 3 * np.sqrt(t) / np.linalg.norm(y[-m:])
    return value(q, m)[0]


def root(y, m):
    t = float(y[-m:] @ y[-m:] / 9)
    for radius in (0.002, 0.01, 0.04, 0.1):
        if fixed(y, m, t - radius) < target <= fixed(y, m, t + radius):
            return brentq(
                lambda t: fixed(y, m, t) - target, t - radius, t + radius, xtol=1.0e-12
            )
    return np.inf


def solve(args):
    y, m, budget = args
    lam = 5.0
    stats = []
    for rho in (30.0, 100.0, 300.0):
        r = minimize(
            obj,
            y,
            args=(m, lam, rho),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": budget, "ftol": 1.0e-14, "gtol": 1.0e-9, "maxcor": 24},
        )
        y = r.x
        e = value(y, m)[0]
        lam += rho * (target - e)
        stats.append((float(e), r.nit, r.status, float(np.max(np.abs(r.jac)))))
    return root(y, m), y, np.asarray(stats)


def check():
    rng = np.random.default_rng(777)
    for m in [5, 10, 20, 40, 80]:
        y = rng.normal(0, 0.4, 9 * m - 8)
        y[-m:] *= 3 * np.sqrt(2.79) / np.linalg.norm(y[-m:])
        assert abs(value(y, m)[0] - replay(shape(y, m), 2.79, m)) < 1.0e-10
        assert abs(value(split(y, 2 * m), 2 * m)[0] - value(y, m)[0]) < 1.0e-10
        for _ in range(4):
            v = rng.normal(size=y.size)
            v /= np.linalg.norm(v)
            d = 1.0e-5 * v
            fd = (value(y + d, m)[0] - value(y - d, m)[0]) / 2.0e-5
            assert abs(fd - v @ value(y, m)[1]) < 2.0e-8
    print("shape, split and 20 gradient checks passed", flush=True)


def run(seed, budget, top, folder, workers=5):
    out = Path(folder)
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    prev = None
    with ProcessPoolExecutor(workers) as pool, (out / "summary.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "M",
                "seed",
                "budget",
                "winning_start",
                "root",
                "lo",
                "hi",
                "E_lo",
                "E_hi",
                "interp",
            ]
        )
        for m in (5, 10, 20, 40, 80, 160):
            if m > top:
                break
            xs = []
            if prev is not None:
                z = split(prev, m)
                xs = [z] + [
                    z + rng.normal(0, s, len(z)) for s in (0.005, 0.03, 0.1, 0.25, 0.4)
                ]
            for _ in range(20 if m == 5 else 4):
                theta = rng.normal(0, 0.3, 8 * m - 8)
                w = np.exp(rng.normal(size=m))
                xs.append(np.r_[theta, 3 * np.sqrt(2.875 * w / w.sum())])
            results = list(pool.map(solve, [(x, m, budget) for x in xs]))
            times = np.array([r[0] for r in results])
            i = np.argmin(times)
            t, y, stats = results[i]
            assert np.isfinite(t)
            y[-m:] *= 3 * np.sqrt(t) / np.linalg.norm(y[-m:])
            prev = y
            np.savez(
                out / f"starts_{m}.npz", times=times, stats=[r[2] for r in results], y=y
            )
            lo = np.floor(t * 20) / 20
            hi = lo + 0.05

            # Save every entropy as well as the corresponding control for replay.
            def sample(q, y=y, m=m, t=t):
                q = round(q, 10)
                e = fixed(y, m, q)
                rep = replay(shape(y, m), q, m)
                assert abs(rep - e) < 1.0e-10
                np.savez(
                    out / f"control_{m}_{q:.10f}.npz",
                    angles=y[:-m].reshape(-1, 8),
                    dt=q * y[-m:] ** 2 / (9 * t),
                    t=q,
                    E=rep,
                )
                return rep

            el, eh = sample(lo), sample(hi)
            if eh < target:
                hi = round(lo + 0.025, 10)
                if hi < t:
                    hi = round(hi + 0.025, 10)
                if hi <= t or fixed(y, m, hi) < target:
                    hi = t + 0.0005
                eh = sample(hi)
            assert el < target <= eh, (lo, hi, t, el, eh)
            for k in range(7):
                ti = lo + (hi - lo) * (target - el) / (eh - el)
                wr.writerow([m, seed, budget, i, t, lo, hi, el, eh, ti])
                f.flush()
                if k == 6:
                    break
                mid = (lo + hi) / 2
                em = sample(mid)
                if em >= target:
                    hi, eh = mid, em
                else:
                    lo, el = mid, em
            print(
                m,
                round(time.monotonic() - start, 1),
                t,
                ti,
                "times",
                times.round(6),
                "nit",
                stats[:, 1],
                flush=True,
            )


if __name__ == "__main__":
    check()
    if len(sys.argv) > 1:
        run(*map(int, sys.argv[1:4]), sys.argv[4])
