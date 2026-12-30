"""Batched VEEF reference implementation for the eight-spin tables."""

import math
import time

import numpy as np
import torch

from . import _veef as vf


def _build_R_single_step(hx_k, th, I2, X2, IMAG):
    """Build R for one step across S starts: (S,N) -> (S,256,256)."""
    theta = hx_k * th  # (S,N)
    c = torch.cos(theta)
    s = torch.sin(theta)
    gates = (
        c.unsqueeze(-1).unsqueeze(-1) * I2 - IMAG * s.unsqueeze(-1).unsqueeze(-1) * X2
    )  # (S,N,2,2)
    R = gates[:, 0]  # (S,2,2)
    D = 2
    for j in range(1, gates.shape[1]):
        R = torch.einsum("sab,scd->sacbd", R, gates[:, j]).reshape(
            R.shape[0], 2 * D, 2 * D
        )
        D *= 2
    return R


def evolve_batch(hx_all, T, K, I2, X2, IMAG, PSI0, U_G):
    """(S,K,N) -> (S,256). Step-by-step R build to avoid huge intermediates."""
    th = T / (2.0 * K)
    psi = PSI0.unsqueeze(0).expand(hx_all.shape[0], -1)  # (S,256)
    for k in range(K):
        R_k = _build_R_single_step(hx_all[:, k], th, I2, X2, IMAG)  # (S,256,256)
        psi = torch.bmm(R_k, psi.unsqueeze(-1)).squeeze(-1)
        psi = (U_G @ psi.unsqueeze(-1)).squeeze(-1)
        psi = torch.bmm(R_k, psi.unsqueeze(-1)).squeeze(-1)
    return psi


def entropy_batch(psi):
    """(S,256) -> (S,) ebits."""
    M = psi.reshape(psi.shape[0], 16, 16)
    rho = torch.bmm(M, M.conj().transpose(1, 2))
    rho = rho + 1e-12 * torch.eye(16, dtype=rho.dtype, device=rho.device)
    evals = torch.linalg.eigvalsh(rho)
    svals = torch.sqrt(torch.clamp(evals, min=0.0))
    probs = svals**2
    mask = svals > 1e-8
    probs = torch.where(mask, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(-1, keepdim=True)
    log_probs = torch.where(mask, torch.log(probs), torch.zeros_like(probs))
    return -(probs * log_probs).sum(-1) / np.log(2)


def upsample_fields_batch(hx_old, K_new):
    """(S,K_old,N) -> (S,K_new,N) linear interp."""
    K_old = hx_old.shape[1]
    t_old = np.linspace(0, 1, K_old)
    t_new = np.linspace(0, 1, K_new)
    old = hx_old.detach().cpu().numpy()
    S = old.shape[0]
    new = np.zeros((S, K_new, vf.N), dtype=np.float64)
    for s in range(S):
        for j in range(vf.N):
            new[s, :, j] = np.interp(t_new, t_old, old[s, :, j])
    return torch.tensor(new, dtype=torch.float64, device=hx_old.device)


def optimize_stage_batch(
    hx_init, T, K, H, I2, X2, IMAG, PSI0, U_G, lam, max_iter, quiet
):
    """Optimize S starts simultaneously. hx_init: (S,K,N)."""
    S = hx_init.shape[0]
    device = hx_init.device
    hx = torch.nn.Parameter(hx_init.clone())
    optimizer = torch.optim.Adam([hx], lr=0.05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=50, factor=0.5, min_lr=1e-4
    )
    best_E = torch.full((S,), -float("inf"), dtype=torch.float64, device=device)
    best_hx = hx.detach().clone()
    patience = torch.zeros(S, dtype=torch.long, device=device)
    done = torch.zeros(S, dtype=torch.bool, device=device)
    t0 = time.time()
    for it in range(max_iter):
        optimizer.zero_grad()
        psi = evolve_batch(hx, T, K, I2, X2, IMAG, PSI0, U_G)
        E = entropy_batch(psi)  # (S,)
        penalty = lam * torch.mean(torch.abs(hx).reshape(S, -1), dim=1)
        loss = -(E - penalty).sum()  # sum over starts; each start's grad independent
        loss.backward()
        if hx.grad is not None:
            bad = torch.isnan(hx.grad) | torch.isinf(hx.grad)
            hx.grad[bad] = 0.0
        optimizer.step()
        improved = E > best_E + 1e-5
        best_E = torch.where(improved, E, best_E)
        best_hx = torch.where(
            improved.unsqueeze(-1).unsqueeze(-1), hx.detach(), best_hx
        )
        patience = torch.where(improved, torch.zeros_like(patience), patience + 1)
        done = done | (patience >= 200)
        scheduler.step(E.max().item())
        if not quiet and (it % 100 == 0 or it == max_iter - 1):
            print(
                f"      K={K:4d} it={it:5d} E=[{E.min():.4f},{E.max():.4f}] "
                f"best=[{best_E.min():.4f},{best_E.max():.4f}] done={done.sum().item()}/{S} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
        if done.all():
            if not quiet:
                print(f"      K={K}: all starts early stop at it={it}", flush=True)
            break
    with torch.no_grad():
        E_final = entropy_batch(evolve_batch(best_hx, T, K, I2, X2, IMAG, PSI0, U_G))
    return (
        best_hx,
        E_final.cpu().numpy(),
        {
            "K": int(K),
            "iterations": it + 1,
            "E_best": E_final.cpu().numpy().tolist(),
            "elapsed_s": float(time.time() - t0),
        },
    )


def fine_grain_optimize_batch(
    edges, T, K_target, lam, max_iter, seed, S, quiet, device
):
    """Run S starts simultaneously through the K-path (10->20->...->K_target).

    Returns (best_hx_all, E_best_all, history).
    best_hx_all: (S, K_target, N)
    E_best_all: (S,) numpy array
    """
    H = vf.build_hzz(edges, device)
    I2, X2, IMAG, PSI0 = vf.make_global_tensors(device)
    path = vf.k_path(K_target)
    hx_all = None  # (S, K_current, N)
    history = []
    t_start = time.time()

    for stage_idx, K in enumerate(path):
        if hx_all is None:
            g = torch.Generator().manual_seed(seed)
            init_scale = max(0.1, 0.1 * math.sqrt(K / 60.0))
            hx_all = (
                torch.randn(S, K, vf.N, dtype=torch.float64, generator=g) * init_scale
            ).to(device)
        else:
            # upsample each start
            new_list = []
            for s in range(S):
                new_list.append(upsample_fields_batch(hx_all[s : s + 1], K))
            hx_all = torch.cat(new_list, dim=0)

        U_G, _tau = vf.make_interaction_propagator(H, T, K, IMAG)
        hx_all, E_arr, stage_hist = optimize_stage_batch(
            hx_all, T, K, H, I2, X2, IMAG, PSI0, U_G, lam, max_iter, quiet
        )

        stage_hist["stage"] = stage_idx
        stage_hist["K"] = int(K)
        history.append(stage_hist)
        if not quiet:
            print(
                f"    K={K}: E=[{min(E_arr):.4f},{max(E_arr):.4f}] "
                f"({time.time() - t_start:.0f}s)",
                flush=True,
            )

    E_best = (
        entropy_batch(evolve_batch(hx_all, T, K_target, I2, X2, IMAG, PSI0, U_G))
        .cpu()
        .numpy()
    )
    return hx_all, E_best, history
