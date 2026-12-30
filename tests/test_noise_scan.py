import csv
import unittest
from pathlib import Path

from ising_entanglement import best_binary, from_mask, logarithmic_negativity


class TestNoiseScan(unittest.TestCase):
    def test_density_matrix_references(self):
        path = Path(__file__).resolve().parents[1] / "data/noise/validation.csv"
        with path.open() as f:
            for row in csv.DictReader(f):
                pulse = [j + 1 for j in range(8) if int(row["pulse"]) >> j & 1]
                value = logarithmic_negativity(
                    from_mask(int(row["mask"])), pulse, float(row["m"]), float(row["x"])
                )
                self.assertAlmostEqual(value, float(row["density"]), places=11)

    def test_interior_pulses(self):
        self.assertAlmostEqual(
            best_binary(from_mask(2665), x=0.1)[0], 1.53256007946, places=10
        )
        self.assertAlmostEqual(
            best_binary(from_mask(2281), x=0.1)[0], 2.16691960386, places=10
        )
