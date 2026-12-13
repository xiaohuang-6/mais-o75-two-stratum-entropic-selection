"""Independent numerical verification for MAIS-O75:
L(x, y) = sin^2(x) * sin^4(y) on T^2 = (R / 2pi Z)^2.

Checks:
1. Part (a): Isotropic Langevin Monte Carlo from X_0 = (0, pi/2) confirming
   eps * E[tau_H] -> cos^2(rho) / 2 as eps -> 0.
2. Part (b): 2D finite-volume symmetric sparse generator for L_eps on [0, pi]^2
   (plus a full periodic T^2=[0,2pi)^2 cross-check) confirming Z_eps * eps^(-1/4)
   and lambda_1(-L_eps) * eps^(-5/4) -> 16*sqrt(2) / Gamma(1/4)^3.
3. Part (c): Decoupled time-changed SDE Monte Carlo confirming:
   - From (pi/4, pi/2): hitting {x=0} with (Y_inf - pi/2)/sqrt(eps) -> N(0, 3/4).
   - Compact interior points: vertical vs horizontal selection dichotomy matching
     cos^2(x0) vs |cos(y0)| and deterministic landing formulas.
"""

from __future__ import annotations

import json
import math
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import gamma as gamma_fn, beta as beta_fn


def check_part_a_exit_times() -> dict:
    rng = np.random.default_rng(20261213)
    rho = 0.4
    pred_coef = (math.cos(rho) ** 2) / 2.0
    results = []
    for eps, n_paths, dt in [(0.08, 4000, 5e-4), (0.04, 4000, 4e-4), (0.02, 4000, 3e-4), (0.01, 4000, 2e-4)]:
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
            dx_drift = -2.0 * sx * cx * (sy ** 4)
            dy_drift = -4.0 * (sx ** 2) * (sy ** 3) * cy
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
        # Handle periodic wrap midpoint cleanly:
        dxm = np.abs(x[i1[mask]] - x[i2[mask]])
        xm = np.where(dxm > math.pi, 0.0, xm)
        dym = np.abs(y[j1[mask]] - y[j2[mask]])
        ym = np.where(dym > math.pi, 0.0, ym)
        rm = (np.sin(xm) ** 2) * (np.sin(ym) ** 4) / eps
        c = (eps / (h_step * h_step)) * np.exp(-np.minimum(rm, 80.0))
        rows.extend([u, v, u, v])
        cols.extend([v, u, u, v])
        vals.extend([-c, -c, c, c])

    # x-edges
    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny), indexing="ij")
    add_edges(ii.ravel(), jj.ravel(), (ii + 1).ravel(), jj.ravel(), hx)
    if periodic:
        j_all = np.arange(ny)
        add_edges(np.full(ny, nx - 1), j_all, np.zeros(ny, dtype=int), j_all, hx)

    # y-edges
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
            "Z_over_eps_1_4": Z_full / (eps ** 0.25),
            "Z_pred_coef": Z_coef_pred,
            "lam1": lam1,
            "lam1_over_eps_5_4": lam1 / (eps ** 1.25),
            "lam1_pred_coef": lam1_coef_pred,
        })

    # Periodic full-torus cross-check at eps = 0.01
    Z_per, lam1_per = _solve_2d_fvm_gap(0.01, 240, 240, periodic=True)
    eps_arr = np.array([r["eps"] for r in ladder])
    lam_arr = np.array([r["lam1"] for r in ladder])
    slope, _ = np.polyfit(np.log(eps_arr[-3:]), np.log(lam_arr[-3:]), 1)
    return {
        "Z_coef_pred": Z_coef_pred,
        "lam1_coef_pred": lam1_coef_pred,
        "fitted_log_slope_last3": float(slope),
        "periodic_check_eps_0.01": {
            "Z_full": Z_per,
            "lam1": lam1_per,
            "lam1_over_eps_5_4": lam1_per / (0.01 ** 1.25),
        },
        "ladder": ladder,
    }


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
    return {"pi4_pi2": pi4_runs, "compact_points": compact_runs}


def main() -> None:
    t0 = time.perf_counter()
    a_res = check_part_a_exit_times()
    b_res = check_part_b_spectral_gap()
    c_res = check_part_c_degenerate_sde()
    elapsed = time.perf_counter() - t0
    out = {
        "elapsed_sec": elapsed,
        "part_a": a_res,
        "part_b": b_res,
        "part_c": c_res,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
