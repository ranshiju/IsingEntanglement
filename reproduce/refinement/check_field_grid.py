"""Independent Strang-field optimization using commuting half-step rotations.
The first half step acts by a scalar on |+>^n and the last is local to the cut.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from refine_table_I import h, lib, t0

from ising_entanglement import _veef as vf


def objective(field, total):
    m = len(field)
    dt = np.full(m, total / m)
    x = np.ascontiguousarray((field[1:] + field[:-1]) * dt[0])
    a = np.empty(256, dtype=complex)
    args = [m, x.ctypes.data, dt.ctypes.data, h.ctypes.data, a.ctypes.data]
    lib.forward(*args)
    A = a.reshape(16, 16)
    p, u = np.linalg.eigh(A @ A.conj().T)
    p += 1.0e-12
    norm = p.sum()
    p /= norm
    log = np.log2(p)
    E = -p @ log
    b = np.ascontiguousarray(((u * (-log / norm)) @ u.conj().T) @ A)
    grad = np.empty(9 * m - 8)
    lib.backward(*args, b.ctypes.data, grad.ctypes.data)
    g = dt[0] * grad[:-m].reshape(m - 1, 8)
    d = np.zeros_like(field)
    d[1:] += g
    d[:-1] += g
    return E, d


def run(t):
    started = time.monotonic()
    total = t * t0
    kfinal = round(total / 0.01)
    hx = (
        torch.randn(
            10, 8, generator=torch.Generator().manual_seed(42), dtype=torch.float64
        )
        * 0.1
    )
    best = hx
    for m in vf.k_path(kfinal):
        if m != 10:
            hx = vf.upsample_fields(best, m)
        opt = torch.optim.Adam([hx], lr=0.05)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", patience=50, factor=0.5, min_lr=1.0e-4
        )
        peak = -1
        for step in range(5000):
            E, d = objective(hx.numpy(), total)
            hx.grad = -torch.from_numpy(d) + (0.05 / hx.numel()) * hx.sign()
            opt.step()
            sched.step(E)
            if E > peak + 1e-5:
                peak = E
                best = hx.clone()
                last = step
            if step - last >= 200:
                break
        e = objective(best.numpy(), total)[0]
        print(t, m, step + 1, e, round(time.monotonic() - started, 1), flush=True)
    # Check the complete Strang product including first and last rotations.
    ij = [(i, i + 1) for i in range(7)] + [(2, 5)]
    H = vf.build_hzz(ij, "cpu")
    psi = vf.evolve_full(best, total, m, H, *vf.make_global_tensors("cpu"))
    v = float(vf.entropy_ebits(psi))
    assert abs(e - v) < 1e-9, (e, v)
    return t, m, e, v, best.numpy()


def check():
    x = torch.randn(
        10, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    ).requires_grad_()
    H = vf.build_hzz([(i, i + 1) for i in range(7)] + [(2, 5)], "cpu")
    v = vf.entropy_ebits(
        vf.evolve_full(x, 2.87 * t0, 10, H, *vf.make_global_tensors("cpu"))
    )
    v.backward()
    e, d = objective(x.detach().numpy(), 2.87 * t0)
    assert abs(e - v.item()) < 1e-10 and np.max(abs(d - x.grad.numpy())) < 1e-9
    print("gradient error", np.max(abs(d - x.grad.numpy())), flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    torch.set_num_threads(1)
    check()
    out = Path("fields")
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for t, m, e, v, field in pool.map(run, map(float, sys.argv[1:])):
            np.savez(out / f"field_{t}.npz", t=t, K=m, field=field, E=e, replay=v)
            print("done", t, e, v, flush=True)
