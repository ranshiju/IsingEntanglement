import importlib.util
import unittest

import numpy as np

from ising_entanglement import from_mask


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch extra required")
class TestOptimization(unittest.TestCase):
    def test_controls_replay(self):
        from ising_entanglement import _veef
        from ising_entanglement.optimization import fast_x, veef

        self.assertEqual(_veef.k_path(188), [10, 20, 40, 80, 160, 188])
        g = from_mask(2665)
        idx = np.arange(256)
        energy = sum(
            1 - 2 * (((idx >> (u - 1)) ^ (idx >> (v - 1))) & 1) for u, v in g.edges
        )

        def rotate(psi, angles):
            for i, theta in enumerate(angles):
                psi = (
                    np.cos(theta / 2) * psi
                    - 1j * np.sin(theta / 2) * psi[idx ^ (1 << i)]
                )
            return psi

        def entropy(psi):
            p = np.linalg.svd(psi.reshape(16, 16), compute_uv=False) ** 2
            return -p @ np.log2(np.maximum(p, 1e-100))

        angles, durations, score = fast_x(g, 2.0, 3, starts=2, iterations=3)
        state = np.ones(256, complex) / 16
        self.assertAlmostEqual(sum(durations), 2.0)
        for k, t in enumerate(durations):
            state *= np.exp(-1j * energy * t * np.pi / 4)
            if k < len(angles):
                state = rotate(state, angles[k])
        self.assertAlmostEqual(entropy(state), score, places=8)
        for starts in (1, 2):
            fields, values = veef(g, 2.0, steps=12, starts=starts, iterations=2)
            for h, value in zip(fields, values):
                state = np.ones(256, complex) / 16
                dt = 2 * np.pi / 4 / len(h)
                for step in h:
                    state = rotate(state, step * dt)
                    state *= np.exp(-1j * energy * dt)
                    state = rotate(state, step * dt)
                self.assertAlmostEqual(entropy(state), value, places=8)
