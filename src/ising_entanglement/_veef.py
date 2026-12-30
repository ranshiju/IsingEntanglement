"""Single-start VEEF reference kernels with explicit device selection."""

import math
import time

import numpy as np
import torch

N = 8
J = 1.0
m = 4
LN2 = np.log(2.0)
DTYPE = torch.complex128


def build_hzz(edges, device):
    """Build the full 256x256 Ising Hamiltonian as a dense matrix."""
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    dim = 2**N
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i, j in edges:
        ops = [I2] * N
        ops[i] = Z
        ops[j] = Z
        term = ops[0]
        for op in ops[1:]:
            term = np.kron(term, op)
        H += J * term
    return torch.tensor(H, dtype=DTYPE, device=device)


def make_global_tensors(device):
    I2 = torch.eye(2, dtype=DTYPE, device=device)
    X2 = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=DTYPE, device=device)
    IMAG = torch.tensor(1j, dtype=DTYPE, device=device)
    PSI0 = torch.ones(2**N, dtype=DTYPE, device=device) / math.sqrt(2**N)
    return I2, X2, IMAG, PSI0


def build_R(hx, th, I2, X2, IMAG):
    """Build the full N-site x-rotation matrix.

    ``hx`` has shape ``(N,)`` and ``th = tau/2``.
    """
    theta = hx * th
    c = torch.cos(theta)
    s = torch.sin(theta)
    gates = [c[j] * I2 - IMAG * s[j] * X2 for j in range(N)]
    R = gates[0]
    for gate in gates[1:]:
        R = torch.kron(R, gate)
    return R


def make_interaction_propagator(H, T, K, IMAG):
    """Return ``U_G(tau) = exp(-i H_G tau)`` with ``tau = T/K``."""
    tau = T / K
    return torch.linalg.matrix_exp(-IMAG * H * tau), tau


def evolve_full(hx, T, K, H, I2, X2, IMAG, PSI0, U_G=None):
    """Strang splitting with a full-matrix Ising propagator.

    ``hx`` has shape ``(K, N)``. If ``U_G`` is provided it is reused;
    otherwise it is computed from ``H``, ``T``, and ``K``.
    """
    if U_G is None:
        U_G, _ = make_interaction_propagator(H, T, K, IMAG)
    th = T / (2.0 * K)
    psi = PSI0.clone()
    for k in range(K):
        R = build_R(hx[k], th, I2, X2, IMAG)
        psi = R @ psi
        psi = U_G @ psi
        psi = R @ psi
    return psi


def entropy_ebits(psi):
    """Return bipartite entanglement entropy in ebits (log base 2)."""
    M = psi.reshape(2**m, 2 ** (N - m))
    dim_A = M.shape[0]
    rho = M @ M.conj().T
    # Small identity breaks degeneracy so eigvalsh remains differentiable.
    rho = rho + 1e-12 * torch.eye(dim_A, dtype=rho.dtype, device=rho.device)
    evals = torch.linalg.eigvalsh(rho)
    svals = torch.sqrt(torch.clamp(evals, min=0.0))
    probs = svals**2
    mask = svals > 1e-8
    probs = torch.where(mask, probs, torch.zeros_like(probs))
    probs = probs / probs.sum()
    log_probs = torch.where(mask, torch.log(probs), torch.zeros_like(probs))
    S = -torch.sum(probs * log_probs)
    return S / LN2


def k_path(K_target, K_start=10):
    if K_target <= K_start:
        return [K_target]
    path = [K_start]
    while path[-1] < K_target:
        nxt = min(path[-1] * 2, K_target)
        if nxt == path[-1]:
            break
        path.append(nxt)
    return path


def upsample_fields(hx_old, K_new):
    """Linear interpolation of control fields from K_old to K_new."""
    K_old = hx_old.shape[0]
    t_old = np.linspace(0.0, 1.0, K_old)
    t_new = np.linspace(0.0, 1.0, K_new)
    old = hx_old.detach().cpu().numpy()
    new = np.zeros((K_new, N), dtype=np.float64)
    for site in range(N):
        new[:, site] = np.interp(t_new, t_old, old[:, site])
    return torch.tensor(new, dtype=torch.float64, device=hx_old.device)


def optimize_stage(hx_init, T, K, H, I2, X2, IMAG, PSI0, lam, max_iter, quiet):
    """Optimize fields for one fixed Trotter resolution K.

    Returns ``(best_hx, best_E, history)``.
    """
    hx = torch.nn.Parameter(hx_init.clone())
    optimizer = torch.optim.Adam([hx], lr=0.05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=50, factor=0.5, min_lr=1e-4
    )

    best_E = -float("inf")
    best_hx = hx.detach().clone()
    patience_counter = 0
    t_start = time.time()
    U_G, _tau = make_interaction_propagator(H, T, K, IMAG)

    for it in range(max_iter):
        optimizer.zero_grad()
        psi_T = evolve_full(hx, T, K, H, I2, X2, IMAG, PSI0, U_G=U_G)
        E = entropy_ebits(psi_T)
        penalty = lam * torch.mean(torch.abs(hx))
        loss = -E + penalty
        loss.backward()

        if hx.grad is not None:
            bad = torch.isnan(hx.grad) | torch.isinf(hx.grad)
            if bad.any():
                hx.grad[bad] = 0.0

        optimizer.step()
        E_value = E.item()
        scheduler.step(E_value)

        if E_value > best_E + 1e-5:
            best_E = E_value
            best_hx = hx.detach().clone()
            patience_counter = 0
        else:
            patience_counter += 1

        if not quiet and (it % 100 == 0 or it == max_iter - 1):
            elapsed = time.time() - t_start
            cur_lr = optimizer.param_groups[0]["lr"]
            h_abs = hx.abs().mean().item()
            print(
                f"      K={K:4d} it={it:5d} E={E_value:.6f} best={best_E:.6f} "
                f"lr={cur_lr:.5f} <|h|>={h_abs:.6f} ({elapsed:.0f}s)",
                flush=True,
            )

        if patience_counter >= 200:
            if not quiet:
                print(
                    f"      K={K}: early stop at it={it} (best E={best_E:.6f})",
                    flush=True,
                )
            break

    with torch.no_grad():
        E_best = entropy_ebits(
            evolve_full(best_hx, T, K, H, I2, X2, IMAG, PSI0, U_G=U_G)
        ).item()

    return (
        best_hx,
        E_best,
        {
            "K": int(K),
            "iterations": it + 1,
            "E_best_ebits": float(E_best),
            "elapsed_s": float(time.time() - t_start),
        },
    )


def fine_grain_optimize(
    edges, T, K_target, lam, max_iter, seed, quiet, no_finegrain, device
):
    """Run one restart of the fine-graining VEEF optimization."""
    H = build_hzz(edges, device)
    I2, X2, IMAG, PSI0 = make_global_tensors(device)
    path = [K_target] if no_finegrain else k_path(K_target)
    hx = None
    history = []
    t_start = time.time()

    for stage_idx, K in enumerate(path):
        if hx is None:
            # Use a CPU generator so the seed defines the same initial fields
            # regardless of the compute device. CUDA and CPU generators are
            # not guaranteed to produce identical streams for the same seed.
            g = torch.Generator().manual_seed(seed + stage_idx * 1000003)
            # The K=10 stage is otherwise initialized too close to the
            # no-control state; a floor of 0.1 lets the L1-penalized landscape
            # escape the E_A=2 plateau for the 2ch baseline.
            init_scale = max(0.1, 0.1 * math.sqrt(K / 60.0))
            hx_init = (
                torch.randn(K, N, dtype=torch.float64, generator=g) * init_scale
            ).to(device)
        else:
            hx_init = upsample_fields(hx, K)

        hx, E_best, stage_history = optimize_stage(
            hx_init, T, K, H, I2, X2, IMAG, PSI0, lam, max_iter, quiet
        )
        stage_history["stage"] = stage_idx
        stage_history["seed"] = seed + stage_idx * 1000003
        history.append(stage_history)

        if not quiet:
            print(
                f"    [seed={seed}] stage {stage_idx}/{len(path) - 1} K={K}: "
                f"E_best={E_best:.6f} ebits ({time.time() - t_start:.0f}s)",
                flush=True,
            )

    return hx, history[-1]["E_best_ebits"], history
