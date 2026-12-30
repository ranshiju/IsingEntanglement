"""Regenerate numerical controls. A full run can take many GPU hours."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ising_entanglement import from_mask
from ising_entanglement.optimization import fast_x, veef

DATA = Path(__file__).resolve().parents[1] / "data" / "controls"


def field_jobs():
    for file, t, starts in [
        ("stage2_T2.0t0_summary", 2.0, 8),
        ("stage2_T2.0t0_summary", 2.4, 8),
        ("stage2_refined_T2.0t0", 2.0, 16),
        ("lambda_robustness_summary", 2.0, 8),
    ]:
        with (DATA / (file + ".csv")).open() as f:
            for row in csv.DictReader(f):
                yield int(row["mask"]), t, starts, float(row.get("lambda", 0.05))


def kicks(args, write):
    g = from_mask(2665)
    warm = (
        np.array([[(p >> i & 1) * np.pi / 2 for i in range(8)] for p in (102, 36)]),
        np.ones(3),
    )
    t = 3.0
    while t >= 2.85 - 1e-10:
        trials = []
        for m in (3, 4, 5):
            for fixed in (True, False):
                result = fast_x(
                    g,
                    t,
                    m,
                    fixed=fixed,
                    device=args.device,
                    warm=warm if len(warm[1]) == m else None,
                    quiet=False,
                )
                trials.append(result)
        angles, durations, e = max(trials, key=lambda r: r[2])
        warm = (angles, durations)
        write("kick", 2665, round(t, 2), len(durations), e, angles, durations)
        t -= 0.05
    for m in (7, 9):
        for t in (2.85, 2.90):
            a, d, e = fast_x(g, t, m, device=args.device, quiet=False)
            write("kick", 2665, t, m, e, a, d)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "job", choices=["smoke", "kicks", "fields", "field-checks", "representatives"]
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--out", type=Path, default=Path("out/controls"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def write(tag, mask, t, m, e, a, d):
        path = args.out / f"{tag}_{mask}_{t}_{m}.npz"
        np.savez_compressed(path, controls=a, durations=d, scores=e)
        print(path, "best:", float(np.max(e)), flush=True)

    if args.job == "smoke":
        g = from_mask(2665)
        a, d, e = fast_x(g, 2.0, 3, starts=2, iterations=3, device=args.device)
        assert a.shape == (2, 8) and np.isclose(d.sum(), 2.0) and np.isfinite(e)
        write("kick", 2665, 2.0, 3, e, a, d)
        for starts in (1, 2):
            h, e = veef(
                g, 2.0, steps=12, starts=starts, iterations=2, device=args.device
            )
            assert h.shape == (starts, 12, 8) and np.isfinite(e).all()
            write(f"veef_{starts}", 2665, 2.0, 12, e, h, [])
    elif args.job == "kicks":
        kicks(args, write)
    else:
        if args.job == "representatives":
            jobs = field_jobs()
        elif args.job == "field-checks":
            with (DATA / "gpu_checks.csv").open() as f:
                jobs = [
                    (2665, float(r["T_over_t0"]), 1, 0.05) for r in csv.DictReader(f)
                ]
        else:
            jobs = [
                (2665, t, 1, 0.05)
                for t in (2.0, 2.8, 2.82, 2.84, 2.86, 2.88, 2.9, 2.92, 2.94, 2.96)
            ]
        for mask, t, starts, lam in jobs:
            h, e = veef(
                from_mask(mask),
                t,
                starts=starts,
                lam=lam,
                device=args.device,
                quiet=False,
            )
            write(f"veef_{args.job}_{starts}_{lam}", mask, t, h.shape[1], e, h, [])


if __name__ == "__main__":
    main()
