"""Check an extra optimization budget for all six resolutions and replay VEEF."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from field_replay import exact
from transfer_controls import refine, save, target


def field(out):
    ref = np.load("fields/field_2.8784375.npz")["field"]
    lo, hi = 2.85, 2.9
    el, eh = exact(ref, lo), exact(ref, hi)
    with (out / "bracket_field.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["M", "step", "lo", "hi", "E_lo", "E_hi", "interp"])
        for step in range(10):
            assert el < target <= eh
            wr.writerow(
                [
                    "VEEF",
                    step,
                    lo,
                    hi,
                    el,
                    eh,
                    lo + (hi - lo) * (target - el) / (eh - el),
                ]
            )
            if step == 9:
                break
            mid = (lo + hi) / 2
            e = exact(ref, mid)
            if e >= target:
                hi, eh = mid, e
            else:
                lo, el = mid, e


def main():
    out = Path("final")
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(6) as pool:
        ms = [5, 10, 20, 40, 80, 160]
        jobs = [(np.load(f"polish/best_{m}.npz")["y"], m, 2400) for m in ms]
        other = pool.submit(field, out)
        for m, (t, y, stats) in zip(ms, pool.map(refine, jobs)):
            print(
                m, float(np.load(f"polish/best_{m}.npz")["t"]), t, stats[-1], flush=True
            )
            np.savez(out / f"final_{m}.npz", stats=stats)
            save(out, m, y, t, steps=9)
        other.result()


if __name__ == "__main__":
    main()
