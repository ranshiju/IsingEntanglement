import csv
import unittest
from collections import Counter
from pathlib import Path

from ising_entanglement import (
    Network,
    best_binary,
    capacity,
    chain,
    entropy,
    finite_entropy,
    from_mask,
    interface,
    logarithmic_negativity,
    optimal_two_layer,
    spin_entropy,
    tree_schedule,
)

DATA = Path(__file__).resolve().parents[1] / "data"


class TestProtocols(unittest.TestCase):
    def test_cut(self):
        g = Network(4, [(2, 1), (1, 4), (4, 3)], [1, 2])
        info = interface(g)
        self.assertTrue(info.full_reuse)
        self.assertEqual(entropy(g, [info.left_sites + info.right_sites]), 2)
        self.assertEqual(capacity([[2.0, 0], [0, -4.0]]), 3.0)
        self.assertEqual(entropy(Network(4, [(1, 2), (3, 4)], [1, 3])), 2)
        with self.assertRaises(ValueError):
            optimal_two_layer(g)
        with self.assertRaises(ValueError):
            _ = interface(Network(3, [(1, 2), (1, 3)], [1])).full_reuse
        with self.assertRaises(ValueError):
            Network(3, [(1, 2), (2, 1)], [1])
        with self.assertRaises(ValueError):
            tree_schedule(from_mask(0))

    def test_chains(self):
        for n in range(2, 7):
            for ring in (False, True):
                if ring and (n < 4 or n % 2):
                    continue
                for j in (-1, 1):
                    self.assertAlmostEqual(
                        spin_entropy(*chain(n, ring), sign=j), n // 2, places=11
                    )
        self.assertAlmostEqual(finite_entropy(6, 0), 3)
        with (DATA / "open_chain.csv").open() as f:
            for r in csv.DictReader(f):
                if int(r["N"]) == 6:
                    self.assertAlmostEqual(
                        finite_entropy(
                            6, float(r["tau_over_t0"]), r["mode"], int(r["J"])
                        ),
                        float(r["E_spin"]),
                        places=11,
                    )

    def test_noise(self):
        g = Network(4, [(1, 2), (2, 3), (3, 4)], [1, 2])
        self.assertAlmostEqual(logarithmic_negativity(g, [2, 3]), entropy(g, [(2, 3)]))
        self.assertAlmostEqual(best_binary(g, eta=0)[0], 0)
        self.assertAlmostEqual(best_binary(g)[0], 2)
        with self.assertRaises(ValueError):
            best_binary(g, x=-0.1)

    def test_ensemble(self):
        counts = Counter()
        with (DATA / "trees/ensemble_bin_L2.csv").open() as f:
            for r in csv.DictReader(f):
                g = from_mask(int(r["internal_mask"]))
                k, sites = optimal_two_layer(g)
                counts[k] += 1
                self.assertAlmostEqual(k, float(r["E2_bin_max"]))
                self.assertEqual(interface(g).full_reuse, k == 4)
                self.assertEqual(entropy(g, [sites]), k)
        self.assertEqual(counts, {2: 704, 3: 2816, 4: 576})

    def test_archive_conventions(self):
        for filename, column, stride in (
            ("ensemble_bin_L2", "optimal_pulse_pattern", 1),
            ("tree_tree_X4", "optimal_X4_pattern", 2),
        ):
            with (DATA / "trees" / (filename + ".csv")).open() as f:
                for row in csv.DictReader(f):
                    graph = from_mask(int(row["internal_mask"]))
                    code = int(row[column])
                    if stride == 1:
                        self.assertEqual(
                            int(format(code, "08b")[::-1], 2),
                            int(row["legacy_msb_pattern"]),
                        )
                    # For quarter turns only odd multiples toggle the binary label.
                    sites = [j + 1 for j in range(8) if (code >> (stride * j)) & 1]
                    self.assertAlmostEqual(
                        entropy(graph, [sites]), float(row["E2_bin_max"])
                    )

    def test_shortest_schedules(self):
        counts = Counter()
        with (DATA / "trees/tree_schedules.csv").open() as f:
            for r in csv.DictReader(f):
                g = from_mask(int(r["mask"]))
                schedule = tree_schedule(g)
                self.assertEqual(
                    schedule,
                    tuple(
                        tuple(map(int, r[key].split()))
                        for key in ("for_4_P1", "for_4_P2")
                        if r[key]
                    ),
                )
                self.assertEqual(entropy(g, schedule), 4)
                self.assertEqual(len(schedule) + 1, int(r["depth_for_4"]))
                counts[len(schedule) + 1] += 1
        self.assertEqual(counts, {2: 64, 3: 192})
