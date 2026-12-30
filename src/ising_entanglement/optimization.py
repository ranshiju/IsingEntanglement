"""Optional PyTorch controls. Eight sites with the 4|4 cut in natural order."""

import math
from numbers import Integral

import numpy as np
import torch

from . import _batch, _kick, _veef


def _inputs(g, time, resolution, starts, iterations):
    if g.n != 8 or g.left != (1, 2, 3, 4):
        raise ValueError(
            "The reference optimization kernels require sites 1–4 versus 5–8"
        )
    if not math.isfinite(time) or time <= 0:
        raise ValueError("Time in units of t0 must be positive")
    if any(
        not isinstance(k, Integral) or k < 1 for k in (resolution, starts, iterations)
    ):
        raise ValueError("Use positive integers for resolution, starts and iterations")
    return [(u - 1, v - 1) for u, v in g.edges], time * math.pi / 4


def veef(
    g,
    time,
    *,
    steps=None,
    starts=8,
    iterations=5000,
    lam=0.05,
    seed=42,
    device="cpu",
    quiet=True,
):
    """Return final field arrays (starts, steps, sites) and replayed ebits."""
    if steps is None:
        steps = max(1, round(time * math.pi / 4 / 0.01))
    edges, t = _inputs(g, time, steps, starts, iterations)
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("Regularization must be nonnegative")
    if starts == 1:
        h, e, _ = _veef.fine_grain_optimize(
            edges, t, steps, lam, iterations, seed, quiet, False, device
        )
        return h.detach().cpu().numpy()[None], np.array([e])
    h, scores, _ = _batch.fine_grain_optimize_batch(
        edges, t, steps, lam, iterations, seed, starts, quiet, device
    )
    return h.detach().cpu().numpy(), scores


def fast_x(
    g,
    time,
    segments,
    *,
    starts=32,
    iterations=3000,
    fixed=False,
    seed=42,
    device="cpu",
    warm=None,
    quiet=True,
):
    """Return (angles in radians, durations in units of t0, best entropy in ebits)."""
    edges, t = _inputs(g, time, segments, starts, iterations)
    if segments < 2:
        raise ValueError("Use at least two segments to optimize a kick")
    phase = _kick.build_phase(edges, device)
    imag, state = _kick.make_global_tensors(device)
    theta = dt = None
    if warm is not None:
        theta = torch.as_tensor(warm[0], dtype=torch.float64, device=device)
        dt = torch.as_tensor(warm[1], dtype=torch.float64, device=device) * math.pi / 4
        if (
            theta.shape != (segments - 1, 8)
            or dt.shape != (segments,)
            or (dt < 0).any()
        ):
            raise ValueError(
                "Warm start must match segments and have nonnegative durations"
            )
    angles, times, entropy = _kick.optimize_kick_batched(
        edges,
        t,
        segments,
        phase,
        imag,
        state,
        n_starts=starts,
        max_iter=iterations,
        fixed_dt=fixed,
        seed=seed,
        warm_theta=theta,
        warm_dt=dt,
        quiet=quiet,
    )
    return angles.cpu().numpy(), times.cpu().numpy() / (math.pi / 4), entropy
