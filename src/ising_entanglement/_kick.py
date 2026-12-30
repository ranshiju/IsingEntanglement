"""Fast-X reference optimizer, with site 1 the most significant basis bit."""

import math

import numpy as np
import torch

N = 8
J = 1.0
m = 4
LN2 = np.log(2.0)
DTYPE = torch.complex128


def build_phase(edges, device):
    """Precompute diagonal eigenvalues of H_G (big-endian)."""
    basis = torch.arange(2**N, dtype=torch.long, device=device)
    z_vals = torch.zeros(2**N, N, dtype=torch.float64, device=device)
    for k in range(N):
        z_vals[:, k] = 1.0 - 2.0 * ((basis >> (N - 1 - k)) & 1).double()
    phase = torch.zeros(2**N, dtype=torch.float64, device=device)
    for i, j in edges:
        phase += J * z_vals[:, i] * z_vals[:, j]
    return phase


def make_global_tensors(device):
    IMAG = torch.tensor(1j, dtype=DTYPE, device=device)
    PSI0 = torch.ones(2**N, dtype=DTYPE, device=device) / math.sqrt(2**N)
    return IMAG, PSI0


def apply_rotation_sites(psi, theta, IMAG):
    """Apply prod_j R_x(theta_j) to statevector psi, site-by-site.

    Big-endian: qubit j is at bit position N-1-j.
    R_x(theta) = cos(theta/2) I - i sin(theta/2) X.
    """
    for j in range(N):
        half = theta[j] * 0.5
        c = torch.cos(half)
        s = torch.sin(half)
        shape = (2**j, 2, 2 ** (N - 1 - j))
        psi = psi.reshape(shape)
        flipped = torch.flip(psi, dims=[1])
        psi = (c * psi - IMAG * s * flipped).reshape(2**N)
    return psi


def evolve_kick(theta, dt, phase, PSI0, IMAG):
    """Evolve |+>^N through M Ising layers with M-1 rotation kicks.

    theta: shape (M-1, N) rotation angles.
    dt:    shape (M,) Ising durations (or (B, M) for batched).
    """
    psi = PSI0.clone()
    if dt.dim() == 1:
        M = dt.shape[0]
        for k in range(M):
            psi = psi * torch.exp(-IMAG * phase * dt[k])
            if k < M - 1:
                psi = apply_rotation_sites(psi, theta[k], IMAG)
        return psi
    else:
        # Batched: dt shape (B, M), theta shape (B, M-1, N), psi shape (B, 2^N)
        B, M = dt.shape
        psi = psi.unsqueeze(0).expand(B, -1).clone()
        for k in range(M):
            psi = psi * torch.exp(-IMAG * phase.unsqueeze(0) * dt[:, k].unsqueeze(1))
            if k < M - 1:
                angles = theta[:, k, :]  # (B, N)
                for j in range(N):
                    half = angles[:, j] * 0.5  # (B,)
                    c = torch.cos(half).view(B, 1, 1, 1)
                    s = torch.sin(half).view(B, 1, 1, 1)
                    shape = (B, 2**j, 2, 2 ** (N - 1 - j))
                    psi = psi.reshape(shape)
                    flipped = torch.flip(psi, dims=[2])
                    psi = (c * psi - IMAG * s * flipped).reshape(B, 2**N)
        return psi


def entropy_ebits(psi):
    """Bipartite entanglement entropy in ebits.  Supports batched (B, 2^N)."""
    if psi.dim() == 1:
        M = psi.reshape(2**m, 2 ** (N - m))
        rho = M @ M.conj().T
        rho = rho + 1e-12 * torch.eye(rho.shape[0], dtype=rho.dtype, device=rho.device)
        evals = torch.linalg.eigvalsh(rho)
        svals = torch.sqrt(torch.clamp(evals, min=0.0))
        probs = svals**2
        mask = svals > 1e-8
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
        log_probs = torch.where(mask, torch.log(probs), torch.zeros_like(probs))
        S = -torch.sum(probs * log_probs)
        return S / LN2
    else:
        B = psi.shape[0]
        M = psi.reshape(B, 2**m, 2 ** (N - m))
        # rho_A = M @ M^dagger, shape (B, 16, 16)
        rho = torch.bmm(M, M.conj().transpose(1, 2))
        rho = rho + 1e-12 * torch.eye(rho.shape[1], dtype=rho.dtype, device=rho.device)
        evals = torch.linalg.eigvalsh(rho)  # (B, 16)
        svals = torch.sqrt(torch.clamp(evals, min=0.0))
        probs = svals**2
        mask = svals > 1e-8
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=1, keepdim=True)
        log_probs = torch.where(mask, torch.log(probs), torch.zeros_like(probs))
        S = -torch.sum(probs * log_probs, dim=1)
        return S / LN2


def optimize_kick_batched(
    edges,
    T,
    M,
    phase,
    IMAG,
    PSI0,
    n_starts=32,
    max_iter=3000,
    lr=0.05,
    fixed_dt=True,
    seed=42,
    warm_theta=None,
    warm_dt=None,
    quiet=True,
):
    """Optimize kicked control with batched random starts.

    Returns (best_theta, best_dt, best_E).
    """
    device = phase.device

    # Initialize all starts
    all_theta = []
    all_raw_dt = []

    for start in range(n_starts):
        g = torch.Generator().manual_seed(seed + start * 9973)
        if warm_theta is not None and start == 0:
            th = warm_theta.clone()
        else:
            th = torch.randn(M - 1, N, dtype=torch.float64, generator=g) * 0.3
        th = th.to(device)
        all_theta.append(th)

        if not fixed_dt:
            if warm_dt is not None and start == 0:
                # warm_dt is actual dt, convert to raw via log
                raw = torch.log(warm_dt + 1e-10)
            else:
                raw = torch.randn(M, dtype=torch.float64, generator=g)
            raw = raw.to(device)
            all_raw_dt.append(raw)

    theta = torch.stack(all_theta).requires_grad_(True)  # (S, M-1, N)
    if not fixed_dt:
        raw_dt = torch.stack(all_raw_dt).requires_grad_(True)  # (S, M)
    else:
        raw_dt = None

    params = [theta]
    if not fixed_dt:
        params.append(raw_dt)

    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=100, factor=0.5, min_lr=1e-4
    )

    best_E_per_start = torch.full(
        (n_starts,), -float("inf"), dtype=torch.float64, device=device
    )
    best_theta_per_start = theta.detach().clone()
    best_dt_per_start = (
        torch.full((n_starts, M), T / M, dtype=torch.float64, device=device)
        if fixed_dt
        else T * torch.softmax(raw_dt.detach(), dim=1)
    )

    patience_counters = torch.zeros(n_starts, dtype=torch.long, device=device)
    active = torch.ones(n_starts, dtype=torch.bool, device=device)

    for it in range(max_iter):
        optimizer.zero_grad()

        if fixed_dt:
            dt = torch.full((n_starts, M), T / M, dtype=torch.float64, device=device)
        else:
            dt = T * torch.softmax(raw_dt, dim=1)

        # Only evolve active starts to save computation
        n_active = active.sum().item()
        if n_active == 0:
            break

        theta_act = theta[active]
        dt_act = dt[active]

        psi = evolve_kick(theta_act, dt_act, phase, PSI0, IMAG)
        E = entropy_ebits(psi)  # (n_active,)

        loss = -E.mean()
        loss.backward()

        if theta.grad is not None:
            bad = torch.isnan(theta.grad) | torch.isinf(theta.grad)
            if bad.any():
                theta.grad[bad] = 0.0
        if not fixed_dt and raw_dt.grad is not None:
            bad = torch.isnan(raw_dt.grad) | torch.isinf(raw_dt.grad)
            if bad.any():
                raw_dt.grad[bad] = 0.0

        optimizer.step()
        E_vals = E.detach()
        scheduler.step(E_vals.max().item())

        # Update best
        improved = E_vals > best_E_per_start[active] + 1e-5
        idx_active = torch.where(active)[0]
        idx_improved = idx_active[improved]
        if len(idx_improved) > 0:
            best_E_per_start[idx_improved] = E_vals[improved]
            best_theta_per_start[idx_improved] = theta_act[improved].detach()
            best_dt_per_start[idx_improved] = dt_act[improved].detach()
            patience_counters[idx_improved] = 0
        else:
            patience_counters[active] += 1

        # Deactivate starts that haven't improved for a while
        stalled = patience_counters >= 300
        if stalled.any():
            active[stalled] = False
            if not quiet:
                print(
                    f"    it={it} deactivated {stalled.sum().item()} starts, "
                    f"{active.sum().item()} active",
                    flush=True,
                )

    # Find global best
    best_idx = best_E_per_start.argmax().item()
    best_E = best_E_per_start[best_idx].item()
    best_theta = best_theta_per_start[best_idx]
    best_dt = best_dt_per_start[best_idx]

    return best_theta, best_dt, best_E


def pulse_mask_to_theta(masks, M):
    """Convert discrete pulse masks to angle tensor for warm-starting."""
    theta = torch.zeros(M - 1, N, dtype=torch.float64)
    for k in range(M - 1):
        for j in range(N):
            if (masks[k] >> j) & 1:
                theta[k, j] = math.pi / 2
    return theta
