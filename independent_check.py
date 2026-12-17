"""Independent numerical verification for MAIS-O75:
L(x, y) = sin^2(x) * sin^4(y) on T^2 = (R / 2pi Z)^2.

Checks:
1. Part (a): Isotropic Langevin Monte Carlo from X_0 = (0, pi/2) confirming
   eps * E[tau_H] -> cos^2(rho) / 2 as eps -> 0.
2. Part (b):
   - High-precision numerical quadrature of Z_eps across eps in [1e-3, 1e-8]
     confirming exact Mellin-Barnes subleading ratio -4*sqrt(2)*pi^3 / Gamma(1/4)^6
     (~ -0.0772215; -0.077123 at eps = 1e-5).
   - 2D finite-volume symmetric sparse generator for L_eps on [0, pi]^2
     (plus a full periodic T^2=[0,2pi)^2 cross-check) confirming Z_eps * eps^(-1/4)
     and lambda_1(-L_eps) * eps^(-5/4) -> 16*sqrt(2) / Gamma(1/4)^3.
3. Part (c): Decoupled time-changed SDE Monte Carlo confirming:
   - From (pi/4, pi/2): hitting {x=0} with (Y_inf - pi/2)/sqrt(eps) -> N(0, 3/4).
   - Off-separatrix compact points at eps = 0.002.
   - 40,000+ path cosine-SDE Monte Carlo at eps = 1e-5 across:
     (i) Interior vertical (u0=0.5, v0=0.2) checking repaired sigma_V^2 = 5.37193
         and interior horizontal (u0=0.2, v0=0.5) checking sigma_H^2 = 0.48034;
     (ii) Macroscopic separatrix transition layer cos^2 x0 - |cos y0| = c*sqrt(eps)
          for c in {-2, -1, 0, 1, 2} and O(eps^{1/4}) crossing-distance law;
     (iii) Parabolic corner u0 = alpha*eps^{1/4}, v0 = beta*eps^{1/2} including beta = alpha^2
           confirming Phi(2(alpha^2 - beta)) - Phi(2(-alpha^2 - beta));
     (iv) Unstable equilibrium (pi/2, pi/2) across eps in {1e-3, 1e-4, 1e-5}
          confirming P(H_0), P(H_pi) -> 1/2, P(V_0 u V_pi) = O(sqrt(eps)),
          E[sigma_Y]/log(1/eps) -> 1/8, and KS fit of cos(X_inf^{(1)})/eps^{1/4}
          to Z_1 / sqrt(|Z_2|).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import beta as beta_fn, gamma as gamma_fn, i0e
from scipy.stats import kstest, norm


def _worker_count() -> int:
    env_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if env_cpus and env_cpus.isdigit():
        return max(1, min(20, int(env_cpus)))
    return max(1, min(20, os.cpu_count() or 1))


def _part_a_chunk(args: tuple[float, int, float, float, int]) -> tuple[np.ndarray, int]:
    eps, n_paths, dt, rho, seed = args
    rng = np.random.default_rng(seed)
    x = np.zeros(n_paths, dtype=np.float64)
    y = np.full(n_paths, math.pi / 2.0, dtype=np.float64)
    active = np.ones(n_paths, dtype=bool)
    tau = np.zeros(n_paths, dtype=np.float64)
    t = 0.0
    sqrt_2eps_dt = math.sqrt(2.0 * eps * dt)
    max_steps = int(15.0 / (eps * dt))
    for _ in range(max_steps):
        if not np.any(active):
            break
        xa = x[active]
        ya = y[active]
        sx = np.sin(xa)
        sy = np.sin(ya)
        cx = np.cos(xa)
        cy = np.cos(ya)
        dx_drift = -2.0 * sx * cx * (sy**4)
        dy_drift = -4.0 * (sx**2) * (sy**3) * cy
        noise = rng.normal(0.0, sqrt_2eps_dt, size=(2, xa.size))
        xa_new = xa + dx_drift * dt + noise[0]
        ya_new = ya + dy_drift * dt + noise[1]
        t += dt
        exited = (ya_new <= rho) | (ya_new >= math.pi - rho)
        idx_active = np.flatnonzero(active)
        x[idx_active] = xa_new
        y[idx_active] = ya_new
        if np.any(exited):
            tau[idx_active[exited]] = t
            active[idx_active[exited]] = False
    unfinished = int(np.sum(active))
    if unfinished > 0:
        tau[active] = t
    return tau, unfinished


def check_part_a_exit_times() -> dict:
    rho = 0.4
    pred_coef = (math.cos(rho) ** 2) / 2.0
    n_workers = _worker_count()
    results = []
    base_ss = np.random.SeedSequence(20261213)
    for eps, n_paths, dt in [(0.08, 4000, 5e-4), (0.04, 4000, 4e-4), (0.02, 4000, 3e-4), (0.01, 4000, 2e-4)]:
        chunks = [n_paths // n_workers + (1 if i < n_paths % n_workers else 0) for i in range(n_workers)]
        chunks = [c for c in chunks if c > 0]
        seeds = [int(s.generate_state(1)[0]) for s in base_ss.spawn(len(chunks))]
        tasks = [(eps, c, dt, rho, sd) for c, sd in zip(chunks, seeds)]
        if len(tasks) > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
                outs = list(ex.map(_part_a_chunk, tasks))
        else:
            outs = [_part_a_chunk(tasks[0])]
        tau = np.concatenate([o[0] for o in outs])
        unfinished = sum(o[1] for o in outs)
        mean_tau = float(np.mean(tau))
        se_tau = float(np.std(tau, ddof=1) / math.sqrt(n_paths))
        scaled = eps * mean_tau
        results.append({
            "eps": eps,
            "n_paths": n_paths,
            "unfinished": unfinished,
            "mean_tau": mean_tau,
            "se_tau": se_tau,
            "eps_mean_tau": scaled,
            "eps_se": eps * se_tau,
            "predicted_limit": pred_coef,
            "rel_diff": abs(scaled - pred_coef) / pred_coef,
        })
    return {"rho": rho, "predicted_eps_tau": pred_coef, "runs": results}


def _solve_2d_fvm_gap(eps: float, nx: int, ny: int, periodic: bool = False) -> tuple[float, float]:
    """Symmetric finite-volume discretization of -L_eps on [0, pi]^2 (Neumann) or
    full T^2 = [0, 2pi)^2 (periodic), restricted to active region L / eps <= 60
    to prevent float64 underflow (e^-60 ~ 8.7e-27)."""
    Lx_dom = 2.0 * math.pi if periodic else math.pi
    Ly_dom = 2.0 * math.pi if periodic else math.pi
    hx = Lx_dom / nx
    hy = Ly_dom / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    X, Y = np.meshgrid(x, y, indexing="ij")
    ratio = (np.sin(X) ** 2) * (np.sin(Y) ** 4) / eps
    active = ratio <= 60.0
    w_all = np.where(active, np.exp(-np.minimum(ratio, 80.0)), 0.0)
    Z_dom = float(np.sum(w_all) * hx * hy)
    Z_full = Z_dom if periodic else 4.0 * Z_dom

    node_id = np.full((nx, ny), -1, dtype=np.int64)
    active_coords = np.argwhere(active)
    N_act = len(active_coords)
    node_id[active] = np.arange(N_act, dtype=np.int64)

    rows = []
    cols = []
    vals = []

    def add_edges(i1, j1, i2, j2, h_step):
        mask = (node_id[i1, j1] >= 0) & (node_id[i2, j2] >= 0)
        u = node_id[i1[mask], j1[mask]]
        v = node_id[i2[mask], j2[mask]]
        xm = 0.5 * (x[i1[mask]] + x[i2[mask]])
        ym = 0.5 * (y[j1[mask]] + y[j2[mask]])
        dxm = np.abs(x[i1[mask]] - x[i2[mask]])
        xm = np.where(dxm > math.pi, 0.0, xm)
        dym = np.abs(y[j1[mask]] - y[j2[mask]])
        ym = np.where(dym > math.pi, 0.0, ym)
        rm = (np.sin(xm) ** 2) * (np.sin(ym) ** 4) / eps
        c = (eps / (h_step * h_step)) * np.exp(-np.minimum(rm, 80.0))
        rows.extend([u, v, u, v])
        cols.extend([v, u, u, v])
        vals.extend([-c, -c, c, c])

    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny), indexing="ij")
    add_edges(ii.ravel(), jj.ravel(), (ii + 1).ravel(), jj.ravel(), hx)
    if periodic:
        j_all = np.arange(ny)
        add_edges(np.full(ny, nx - 1), j_all, np.zeros(ny, dtype=int), j_all, hx)

    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny - 1), indexing="ij")
    add_edges(ii.ravel(), jj.ravel(), ii.ravel(), (jj + 1).ravel(), hy)
    if periodic:
        i_all = np.arange(nx)
        add_edges(i_all, np.full(nx, ny - 1), i_all, np.zeros(nx, dtype=int), hy)

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N_act, N_act),
    ).tocsr()

    w_act = w_all[active]
    inv_sqrt_w = 1.0 / np.sqrt(w_act)
    D_inv = sp.diags(inv_sqrt_w)
    H_sym = (D_inv @ A @ D_inv).tocsr()

    evals, _ = spla.eigsh(H_sym, k=4, sigma=-1e-7, which="LM")
    evals = np.sort(np.real(evals))
    lam1 = float(evals[1])
    return Z_full, lam1


def check_part_b_spectral_gap() -> dict:
    B_14_12 = float(beta_fn(0.25, 0.5))
    Z_coef_pred = 2.0 * float(gamma_fn(0.25)) * B_14_12
    lam1_coef_pred = 16.0 * math.sqrt(2.0) / (float(gamma_fn(0.25)) ** 3)
    subleading_rel_pred = -4.0 * math.sqrt(2.0) * (math.pi**3) / (float(gamma_fn(0.25)) ** 6)

    # High-precision quadrature of Z_eps = 8*pi * int_0^{pi/2} i0e(sin^4(y)/(2*eps)) dy
    # verifying exact Mellin-Barnes subleading term -4*sqrt(2)*pi^3 / Gamma(1/4)^6
    quad_rows = []
    for eps_q in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        z_val, err_est = quad(
            lambda y: 8.0 * math.pi * float(i0e(0.5 * (math.sin(y) ** 4) / eps_q)),
            0.0,
            math.pi / 2.0,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=400,
            points=[eps_q**0.25],
        )
        rel_scaled = (z_val / (Z_coef_pred * (eps_q**0.25)) - 1.0) / math.sqrt(eps_q)
        quad_rows.append({
            "eps": eps_q,
            "Z_quad": float(z_val),
            "quad_err_est": float(err_est),
            "rel_err_over_sqrt_eps": float(rel_scaled),
            "pred_subleading_rel": subleading_rel_pred,
        })

    ladder = []
    for eps, nx, ny in [
        (0.02, 160, 160),
        (0.01, 200, 200),
        (0.005, 240, 240),
        (0.0025, 280, 280),
        (0.00125, 320, 320),
    ]:
        Z_full, lam1 = _solve_2d_fvm_gap(eps, nx, ny, periodic=False)
        ladder.append({
            "eps": eps,
            "grid": [nx, ny],
            "Z_full": Z_full,
            "Z_over_eps_1_4": Z_full / (eps**0.25),
            "Z_pred_coef": Z_coef_pred,
            "lam1": lam1,
            "lam1_over_eps_5_4": lam1 / (eps**1.25),
            "lam1_pred_coef": lam1_coef_pred,
        })

    Z_per, lam1_per = _solve_2d_fvm_gap(0.01, 240, 240, periodic=True)
    eps_arr = np.array([r["eps"] for r in ladder])
    lam_arr = np.array([r["lam1"] for r in ladder])
    slope, _ = np.polyfit(np.log(eps_arr[-3:]), np.log(lam_arr[-3:]), 1)
    return {
        "Z_coef_pred": Z_coef_pred,
        "subleading_rel_pred": subleading_rel_pred,
        "lam1_coef_pred": lam1_coef_pred,
        "fitted_log_slope_last3": float(slope),
        "mellin_quadrature": quad_rows,
        "periodic_check_eps_0.01": {
            "Z_full": Z_per,
            "lam1": lam1_per,
            "lam1_over_eps_5_4": lam1_per / (0.01**1.25),
        },
        "ladder": ladder,
    }


def _cosine_sde_chunk(args: tuple[float, float, float, int, float, float, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Simulate decoupled time-changed cosine SDEs:
    du_s = (2 - eps) u_s ds - sqrt(2 eps (1 - u_s^2)) dW_1,
    dv_s = (4 - eps) v_s ds - sqrt(2 eps (1 - v_s^2)) dW_2,
    using exact linear drift propagation + Milstein diffusion + linear crossing interpolation.
    """
    u0, v0, eps, n_paths, ds, s_max, seed = args
    rng = np.random.default_rng(seed)
    u = np.full(n_paths, u0, dtype=np.float64)
    v = np.full(n_paths, v0, dtype=np.float64)
    active = np.ones(n_paths, dtype=bool)
    hit_x = np.zeros(n_paths, dtype=bool)
    u_end = np.empty(n_paths, dtype=np.float64)
    v_end = np.empty(n_paths, dtype=np.float64)
    sigma = np.empty(n_paths, dtype=np.float64)

    ex = math.exp((2.0 - eps) * ds)
    ey = math.exp((4.0 - eps) * ds)
    sx_coef = math.sqrt(2.0 * eps * (math.exp(2.0 * (2.0 - eps) * ds) - 1.0) / (2.0 * (2.0 - eps)))
    sy_coef = math.sqrt(2.0 * eps * (math.exp(2.0 * (4.0 - eps) * ds) - 1.0) / (2.0 * (4.0 - eps)))
    s = 0.0
    n_steps = int(s_max / ds)
    for _ in range(n_steps):
        if not np.any(active):
            break
        ua = u[active]
        va = v[active]
        du_sig = np.sqrt(np.maximum(1.0 - ua * ua, 0.0))
        dv_sig = np.sqrt(np.maximum(1.0 - va * va, 0.0))
        z = rng.normal(0.0, 1.0, size=(2, ua.size))
        un = ex * ua - sx_coef * du_sig * z[0] - eps * ua * ds * (z[0] * z[0] - 1.0)
        vn = ey * va - sy_coef * dv_sig * z[1] - eps * va * ds * (z[1] * z[1] - 1.0)
        hx = np.abs(un) >= 1.0
        hy = np.abs(vn) >= 1.0
        hit = hx | hy
        idx = np.flatnonzero(active)
        if np.any(hit):
            h_loc = np.flatnonzero(hit)
            for li in h_loc:
                gi = idx[li]
                tx = (1.0 - abs(ua[li])) / max(abs(un[li]) - abs(ua[li]), 1e-15) if hx[li] else 2.0
                ty = (1.0 - abs(va[li])) / max(abs(vn[li]) - abs(va[li]), 1e-15) if hy[li] else 2.0
                tx = min(max(tx, 0.0), 1.0) if hx[li] else 2.0
                ty = min(max(ty, 0.0), 1.0) if hy[li] else 2.0
                if tx <= ty:
                    hit_x[gi] = True
                    sigma[gi] = s + tx * ds
                    u_end[gi] = 1.0 if un[li] >= 0.0 else -1.0
                    v_end[gi] = float(np.clip(va[li] + tx * (vn[li] - va[li]), -1.0, 1.0))
                else:
                    hit_x[gi] = False
                    sigma[gi] = s + ty * ds
                    v_end[gi] = 1.0 if vn[li] >= 0.0 else -1.0
                    u_end[gi] = float(np.clip(ua[li] + ty * (un[li] - ua[li]), -1.0, 1.0))
            active[idx[hit]] = False
        keep = ~hit
        if np.any(keep):
            u[idx[keep]] = un[keep]
            v[idx[keep]] = vn[keep]
        s += ds
    unfinished = int(np.sum(active))
    if unfinished > 0:
        idx = np.flatnonzero(active)
        hit_x[idx] = False
        sigma[idx] = s
        u_end[idx] = u[idx]
        v_end[idx] = v[idx]
    return hit_x, u_end, v_end, sigma, unfinished


def _run_cosine_sde(u0: float, v0: float, eps: float, n_paths: int, ds: float, s_max: float, base_seed: int) -> dict:
    n_workers = _worker_count()
    chunks = [n_paths // n_workers + (1 if i < n_paths % n_workers else 0) for i in range(n_workers)]
    chunks = [c for c in chunks if c > 0]
    ss = np.random.SeedSequence(base_seed)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(chunks))]
    tasks = [(u0, v0, eps, c, ds, s_max, sd) for c, sd in zip(chunks, seeds)]
    if len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            outs = list(ex.map(_cosine_sde_chunk, tasks))
    else:
        outs = [_cosine_sde_chunk(tasks[0])]
    hit_x = np.concatenate([o[0] for o in outs])
    u_end = np.concatenate([o[1] for o in outs])
    v_end = np.concatenate([o[2] for o in outs])
    sigma = np.concatenate([o[3] for o in outs])
    unfinished = sum(o[4] for o in outs)
    return {
        "hit_x": hit_x,
        "u_end": u_end,
        "v_end": v_end,
        "sigma": sigma,
        "unfinished": unfinished,
    }


def _tau_x_sq(u0: float) -> float:
    return (1.0 - u0 * u0 + (u0 * u0) * math.log(u0 * u0)) / (8.0 * u0 * u0)


def _tau_y_sq(v0: float) -> float:
    return (1.0 - v0 * v0 + (v0 * v0) * math.log(v0 * v0)) / (64.0 * v0 * v0)


def _exact_ratio_cdf_scalar(w: float) -> float:
    """Exact CDF F(w) = P(G_1 / sqrt(|G_2|) <= w) via non-stiff quadrature in both regimes."""
    if abs(w) <= 1.0:
        val, _ = quad(
            lambda z: float(norm.cdf(w * math.sqrt(z))) * math.exp(-0.5 * z * z) * math.sqrt(2.0 / math.pi),
            0.0,
            12.0,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=200,
        )
        return float(val)
    tail, _ = quad(
        lambda u: float(norm.cdf(-u)) * u * math.exp(-(u**4) / (2.0 * (w**4))),
        0.0,
        12.0,
        epsabs=1e-14,
        epsrel=1e-13,
        limit=200,
    )
    tail *= 4.0 / (math.sqrt(2.0 * math.pi) * (w**2))
    return float(1.0 - tail if w > 0.0 else tail)


def _exact_ratio_cdf_interp() -> CubicSpline:
    """High-accuracy spline on [-10, 10] of exact CDF for G_1 / sqrt(|G_2|)."""
    grid = np.linspace(-10.0, 10.0, 801)
    vals = np.array([_exact_ratio_cdf_scalar(float(w)) for w in grid], dtype=np.float64)
    return CubicSpline(grid, vals, extrapolate=False)


def check_part_c_degenerate_sde() -> dict:
    rng = np.random.default_rng(2026121303)
    pi4_runs = []
    for eps in [0.02, 0.005, 0.001]:
        n_paths = 5000
        ds = 2e-4
        s_max = 2.0
        x = np.full(n_paths, math.pi / 4.0)
        y = np.full(n_paths, math.pi / 2.0)
        active = np.ones(n_paths, dtype=bool)
        hit_side = np.empty(n_paths, dtype=object)
        x_end = np.empty(n_paths)
        y_end = np.empty(n_paths)
        sigma = np.zeros(n_paths)
        sqrt_2eps_ds = math.sqrt(2.0 * eps * ds)
        s = 0.0
        steps = int(s_max / ds)
        for _ in range(steps):
            if not np.any(active):
                break
            xa = x[active]
            ya = y[active]
            dx = -2.0 / np.tan(xa) * ds + rng.normal(0.0, sqrt_2eps_ds, size=xa.size)
            dy = -4.0 / np.tan(ya) * ds + rng.normal(0.0, sqrt_2eps_ds, size=ya.size)
            xn = xa + dx
            yn = ya + dy
            s += ds
            hit_x = (xn <= 0.0) | (xn >= math.pi)
            hit_y = (yn <= 0.0) | (yn >= math.pi)
            hit = hit_x | hit_y
            idx = np.flatnonzero(active)
            x[idx] = xn
            y[idx] = yn
            if np.any(hit):
                for loc_i in np.flatnonzero(hit):
                    g_i = idx[loc_i]
                    if hit_x[loc_i] and not hit_y[loc_i]:
                        hit_side[g_i] = "x0" if xn[loc_i] <= 0.0 else "xpi"
                        x_end[g_i] = 0.0 if xn[loc_i] <= 0.0 else math.pi
                        y_end[g_i] = yn[loc_i]
                    else:
                        hit_side[g_i] = "y_hit"
                        x_end[g_i] = xn[loc_i]
                        y_end[g_i] = 0.0 if yn[loc_i] <= 0.0 else math.pi
                    sigma[g_i] = s
                active[idx[hit]] = False
        frac_x0 = float(np.mean(hit_side == "x0"))
        z_vals = (y_end[hit_side == "x0"] - math.pi / 2.0) / math.sqrt(eps)
        pi4_runs.append({
            "eps": eps,
            "n_paths": n_paths,
            "frac_hit_x0": frac_x0,
            "mean_sigma": float(np.mean(sigma)),
            "predicted_sigma": 0.25 * math.log(2.0),
            "sample_mean_Z": float(np.mean(z_vals)),
            "sample_var_Z": float(np.var(z_vals, ddof=1)),
            "predicted_var_Z": 0.75,
        })

    test_points = [
        ("vertical_regime", 0.4, 1.1),
        ("horizontal_regime", 1.1, 0.4),
        ("vertical_right_cell", 2.6, 1.8),
    ]
    compact_runs = []
    eps_cmp = 0.002
    for label, x0, y0 in test_points:
        n_paths = 2000
        ds = 1e-4
        x = np.full(n_paths, x0)
        y = np.full(n_paths, y0)
        active = np.ones(n_paths, dtype=bool)
        hit_x_count = 0
        hit_y_count = 0
        landing_coords = []
        sqrt_2eps_ds = math.sqrt(2.0 * eps_cmp * ds)
        for _ in range(30000):
            if not np.any(active):
                break
            xa = x[active]
            ya = y[active]
            xn = xa - 2.0 / np.tan(xa) * ds + rng.normal(0.0, sqrt_2eps_ds, size=xa.size)
            yn = ya - 4.0 / np.tan(ya) * ds + rng.normal(0.0, sqrt_2eps_ds, size=ya.size)
            hx = (xn <= 0.0) | (xn >= math.pi)
            hy = (yn <= 0.0) | (yn >= math.pi)
            hit = hx | hy
            idx = np.flatnonzero(active)
            x[idx] = xn
            y[idx] = yn
            if np.any(hit):
                for li in np.flatnonzero(hit):
                    if hx[li]:
                        hit_x_count += 1
                        landing_coords.append(float(yn[li]))
                    else:
                        hit_y_count += 1
                        landing_coords.append(float(xn[li]))
                active[idx[hit]] = False
        if (math.cos(x0) ** 2) > abs(math.cos(y0)):
            pred_coord = math.acos(math.cos(y0) / (math.cos(x0) ** 2))
            expected_stratum = "vertical"
        else:
            val = math.sqrt((math.cos(x0) ** 2) / abs(math.cos(y0)))
            pred_coord = math.acos(val if math.cos(x0) >= 0 else -val)
            expected_stratum = "horizontal"
        compact_runs.append({
            "label": label,
            "x0": x0,
            "y0": y0,
            "expected_stratum": expected_stratum,
            "frac_vertical_hit": hit_x_count / n_paths,
            "frac_horizontal_hit": hit_y_count / n_paths,
            "mean_landing_coord": float(np.mean(landing_coords)),
            "pred_landing_coord": pred_coord,
        })

    # === 40,000+ path cosine-SDE Monte Carlo across all uniform Part (c) regimes at eps = 1e-5 ===
    eps_mc = 1e-5
    n_mc = 50000
    ds_mc = 2.5e-4

    # (i) Interior vertical (u0=0.5, v0=0.2) & interior horizontal (u0=0.2, v0=0.5)
    res_vert = _run_cosine_sde(0.5, 0.2, eps_mc, n_mc, ds_mc, 2.0, base_seed=2026121701)
    v_star = 0.2 / (0.5**2)
    sX = 0.5 * math.log(1.0 / 0.5)
    pred_sigV2 = (0.5 ** (-4) - 1.0) / 4.0 - 2.0 * (v_star**2) * sX + 16.0 * (v_star**2) * _tau_x_sq(0.5)
    z_vert = (res_vert["v_end"] - v_star) / math.sqrt(eps_mc)
    interior_vertical = {
        "u0": 0.5,
        "v0": 0.2,
        "eps": eps_mc,
        "n_paths": n_mc,
        "ds": ds_mc,
        "unfinished": res_vert["unfinished"],
        "frac_vertical": float(np.mean(res_vert["hit_x"])),
        "mean_v_end": float(np.mean(res_vert["v_end"])),
        "pred_v_star": v_star,
        "sample_var_normalized": float(np.var(z_vert, ddof=1)),
        "pred_sigma_V_sq": pred_sigV2,
    }

    res_horz = _run_cosine_sde(0.2, 0.5, eps_mc, n_mc, ds_mc, 2.0, base_seed=2026121702)
    u_star = 0.2 / math.sqrt(0.5)
    sY = 0.25 * math.log(1.0 / 0.5)
    pred_sigH2 = (1.0 / 0.5 - 1.0) / 2.0 - 2.0 * (u_star**2) * sY + 4.0 * (u_star**2) * _tau_y_sq(0.5)
    z_horz = (res_horz["u_end"] - u_star) / math.sqrt(eps_mc)
    interior_horizontal = {
        "u0": 0.2,
        "v0": 0.5,
        "eps": eps_mc,
        "n_paths": n_mc,
        "ds": ds_mc,
        "unfinished": res_horz["unfinished"],
        "frac_horizontal": float(np.mean(~res_horz["hit_x"])),
        "mean_u_end": float(np.mean(res_horz["u_end"])),
        "pred_u_star": u_star,
        "sample_var_normalized": float(np.var(z_horz, ddof=1)),
        "pred_sigma_H_sq": pred_sigH2,
    }

    # (ii) Macroscopic separatrix crossover curve cos^2 x0 - |cos y0| = c * sqrt(eps)
    v0_sep = 0.25
    q_sep = v0_sep
    denom_sep = 4.0 * q_sep * math.sqrt(_tau_x_sq(math.sqrt(q_sep)) + _tau_y_sq(q_sep))
    std_dt_sep = math.sqrt(_tau_x_sq(math.sqrt(q_sep)) + _tau_y_sq(q_sep))
    separatrix_crossover = []
    for idx_c, c_val in enumerate([-2.0, -1.0, 0.0, 1.0, 2.0]):
        u0_sep = math.sqrt(v0_sep + c_val * math.sqrt(eps_mc))
        res_sep = _run_cosine_sde(u0_sep, v0_sep, eps_mc, 40000, ds_mc, 2.5, base_seed=2026121710 + idx_c)
        hx_mask = res_sep["hit_x"]
        p_vert = float(np.mean(hx_mask))
        p_pred = float(norm.cdf(c_val / denom_sep))
        row = {
            "c": c_val,
            "u0": u0_sep,
            "v0": v0_sep,
            "eps": eps_mc,
            "n_paths": 40000,
            "unfinished": res_sep["unfinished"],
            "emp_prob_vertical": p_vert,
            "pred_prob_vertical": p_pred,
            "abs_diff": abs(p_vert - p_pred),
        }
        if c_val == 0.0:
            # Verify O(eps^{1/4}) crossing-distance law:
            # On vertical hits: dist_to_crossing^2 / sqrt(eps) -> 8*(Delta T)_+, mean = 8*std/sqrt(2*pi)
            # On horizontal hits: dist_to_crossing^2 / sqrt(eps) -> 4*(-Delta T)_+, mean = 4*std/sqrt(2*pi)
            dy_cross = np.arccos(np.clip(np.abs(res_sep["v_end"][hx_mask]), 0.0, 1.0))
            dx_cross = np.arccos(np.clip(np.abs(res_sep["u_end"][~hx_mask]), 0.0, 1.0))
            dist_all = np.where(hx_mask, np.arccos(np.clip(np.abs(res_sep["v_end"]), 0.0, 1.0)), np.arccos(np.clip(np.abs(res_sep["u_end"]), 0.0, 1.0)))
            e_dy2_scaled = float(np.sum(dy_cross**2) / (40000.0 * math.sqrt(eps_mc)))
            e_dx2_scaled = float(np.sum(dx_cross**2) / (40000.0 * math.sqrt(eps_mc)))
            pred_dy2_scaled = 8.0 * std_dt_sep / math.sqrt(2.0 * math.pi)
            pred_dx2_scaled = 4.0 * std_dt_sep / math.sqrt(2.0 * math.pi)
            row["crossing_distance_check"] = {
                "mean_dist_over_eps_1_4": float(np.mean(dist_all) / (eps_mc**0.25)),
                "emp_E_dy2_over_sqrt_eps_on_vert": e_dy2_scaled,
                "pred_E_dy2_over_sqrt_eps": pred_dy2_scaled,
                "emp_E_dx2_over_sqrt_eps_on_horz": e_dx2_scaled,
                "pred_E_dx2_over_sqrt_eps": pred_dx2_scaled,
            }
        separatrix_crossover.append(row)

    # (iii) Parabolic corner u0 = alpha * eps^{1/4}, v0 = beta * eps^{1/2}
    parabolic_corner = []
    corner_cases = [
        (0.5, 0.25),   # beta = alpha^2
        (0.7, 0.49),   # beta = alpha^2
        (1.0, 1.0),    # beta = alpha^2
        (0.8, 0.0),    # beta = 0
        (0.6, 0.6),    # beta > alpha^2
    ]
    for idx_k, (alpha_c, beta_c) in enumerate(corner_cases):
        u0_c = alpha_c * (eps_mc**0.25)
        v0_c = beta_c * (eps_mc**0.5)
        res_c = _run_cosine_sde(u0_c, v0_c, eps_mc, 40000, ds_mc, 5.0, base_seed=2026121720 + idx_k)
        p_vert = float(np.mean(res_c["hit_x"]))
        p_pred = float(norm.cdf(2.0 * (alpha_c**2 - beta_c)) - norm.cdf(2.0 * (-(alpha_c**2) - beta_c)))
        parabolic_corner.append({
            "alpha": alpha_c,
            "beta": beta_c,
            "on_det_separatrix": abs(beta_c - alpha_c**2) < 1e-12,
            "u0": u0_c,
            "v0": v0_c,
            "eps": eps_mc,
            "n_paths": 40000,
            "unfinished": res_c["unfinished"],
            "emp_prob_vertical": p_vert,
            "pred_prob_vertical": p_pred,
            "abs_diff": abs(p_vert - p_pred),
        })

    # (iv) Unstable equilibrium (pi/2, pi/2) across eps in {1e-3, 1e-4, 1e-5}
    ratio_cdf_spline = _exact_ratio_cdf_interp()
    unstable_eq = []
    for idx_u, eps_u in enumerate([1e-3, 1e-4, 1e-5]):
        n_u = 40000
        res_u = _run_cosine_sde(0.0, 0.0, eps_u, n_u, 5e-4 if eps_u >= 1e-4 else ds_mc, 6.0, base_seed=2026121730 + idx_u)
        hx = res_u["hit_x"]
        horz = ~hx
        p_vert = float(np.mean(hx))
        p_h0 = float(np.mean(horz & (res_u["v_end"] > 0.0)))
        p_hpi = float(np.mean(horz & (res_u["v_end"] < 0.0)))
        mean_sigY = float(np.mean(res_u["sigma"][horz]))
        scaled_u = res_u["u_end"][horz] / (eps_u**0.25)
        # Evaluate spline on [-10, 10] and non-stiff tail quadrature for |w| > 10.
        def cdf_fn(w_arr: np.ndarray) -> np.ndarray:
            w_arr = np.asarray(w_arr, dtype=np.float64)
            out = np.empty_like(w_arr)
            in_dom = np.abs(w_arr) <= 10.0
            out[in_dom] = ratio_cdf_spline(w_arr[in_dom])
            for j in np.flatnonzero(~in_dom):
                out[j] = _exact_ratio_cdf_scalar(float(w_arr[j]))
            return out

        ks_res = kstest(scaled_u, cdf_fn)
        unstable_eq.append({
            "eps": eps_u,
            "n_paths": n_u,
            "unfinished": res_u["unfinished"],
            "emp_prob_vertical": p_vert,
            "pred_asymp_prob_vertical_leading": math.sqrt(2.0 / math.pi) * math.sqrt(eps_u),
            "emp_prob_H0": p_h0,
            "emp_prob_Hpi": p_hpi,
            "mean_sigma_Y": mean_sigY,
            "mean_sigma_Y_over_log_inv_eps": mean_sigY / math.log(1.0 / eps_u),
            "pred_sigma_Y_log_ratio": 0.125,
            "ks_stat_Z1_over_sqrt_abs_Z2": float(ks_res.statistic),
            "ks_pvalue": float(ks_res.pvalue),
        })

    return {
        "pi4_pi2": pi4_runs,
        "compact_points": compact_runs,
        "interior_eps_1e-5": {
            "vertical": interior_vertical,
            "horizontal": interior_horizontal,
        },
        "separatrix_crossover_eps_1e-5": separatrix_crossover,
        "parabolic_corner_eps_1e-5": parabolic_corner,
        "unstable_equilibrium_pi2_pi2": unstable_eq,
    }


def main() -> None:
    t0 = time.perf_counter()
    a_res = check_part_a_exit_times()
    b_res = check_part_b_spectral_gap()
    c_res = check_part_c_degenerate_sde()
    elapsed = time.perf_counter() - t0
    out = {
        "elapsed_sec": elapsed,
        "n_workers": _worker_count(),
        "part_a": a_res,
        "part_b": b_res,
        "part_c": c_res,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

