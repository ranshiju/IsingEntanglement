"""Additional matched-midpoint checks selected after the initial two scans."""

import csv
import sys
from pathlib import Path

import mixed_tree_scan as scan
import numpy as np


def main(source, target):
    folder = Path(target)
    with open(source) as f:
        graphs = {
            int(r["internal_mask"]): int(r["E2_bin_max"]) for r in csv.DictReader(f)
        }
    assert len(graphs) == 256
    # Both preparation choices give the same state at the midpoint for each graph.
    scan.POINTS = [
        (a, np.exp(-g) if a == "prep" else 1.0, 0.0 if a == "prep" else g)
        for g in (0.10, 0.45, 0.55)
        for a in ("prep", "noise")
    ]
    scan.POINTS += [("grid", 0.30, 0.0), ("grid", 0.35, 0.0)]
    with (folder / "matched.csv").open("w", newline="") as f:
        wr = csv.writer(f).writerow
        wr(["mask", "k", "test", "m", "x", "first", "best", "pulse", "direct"])
        for mask, k in sorted(graphs.items()):
            scores = scan.scan(mask)
            for j, (a, m, x) in enumerate(scan.POINTS):
                best = scores[j].max()
                pulse = int(np.argmax(scores[j]))
                if a == "noise":
                    assert np.max(scores[j] - scores[j - 1]) < 1.0e-10
                direct = scan.direct(mask, pulse, m, x)
                assert abs(best - direct) < 1.0e-10
                wr(
                    [
                        mask,
                        k,
                        a,
                        m,
                        x,
                        2 * max(0.0, 2 * np.log2(1 + m * np.exp(-x)) - 1),
                        best,
                        pulse,
                        direct,
                    ]
                )
    print("Verified", len(graphs) * len(scan.POINTS), "direct density outputs.")


if __name__ == "__main__":
    main(*sys.argv[1:])
