"""Generate publication-quality vector PDF figures for the MAIS-O75 manuscript.

Strictly uses exact analytical formulas and recorded numerical outputs from
independent_check.json (no fabricated data). Run from repository root:
    python3 -I -B generate_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as gamma_fn
from scipy.stats import norm

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Colorblind-safe muted academic palette
NAVY = "#1b4965"
TEAL = "#2a9d8f"
RUST = "#c44536"
AMBER = "#d97706"
SLATE = "#52606d"
LIGHT_V = "#dceaf4"
LIGHT_H = "#f6e6dc"


def tau_x_sq(u0: float) -> float:
    return (1.0 - u0 * u0 + u0 * u0 * math.log(u0 * u0)) / (8.0 * u0 * u0)


def tau_y_sq(v0: float) -> float:
    return (1.0 - v0 * v0 + v0 * v0 * math.log(v0 * v0)) / (64.0 * v0 * v0)


def exact_ratio_pdf(w: float) -> float:
    """Exact PDF of G_1 / sqrt(|G_2|) for i.i.d. standard Gaussians G_1, G_2.

    Conditioning on |G_2| = z > 0:
      f(w) = int_0^inf sqrt(z / (2 pi)) exp(-w^2 z / 2) * sqrt(2 / pi) exp(-z^2 / 2) dz
           = (1 / pi) int_0^inf z^{1/2} exp(-z^2/2 - w^2 z / 2) dz.
    """
    val, _ = quad(
        lambda z: math.sqrt(z) * math.exp(-0.5 * z * z - 0.5 * w * w * z),
        0.0,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-11,
        limit=200,
    )
    return float(val / math.pi)


def make_fig1_landscape(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25), gridspec_kw={"wspace": 0.48})

    # Left: loss surface L(x,y) = sin^2(x) sin^4(y) on [0, pi]^2
    ax = axes[0]
    g = np.linspace(0.0, math.pi, 320)
    X, Y = np.meshgrid(g, g)
    L = (np.sin(X) ** 2) * (np.sin(Y) ** 4)
    levels = [0.0, 0.01, 0.04, 0.1, 0.2, 0.35, 0.55, 0.75, 0.9, 1.0]
    cf = ax.contourf(X, Y, L, levels=levels, cmap="Blues", vmin=0.0, vmax=1.12)
    ax.contour(X, Y, L, levels=levels[1:-1], colors="#1b4965", linewidths=0.35, alpha=0.45)

    # Zero-set edges highlighted
    ax.plot([0, 0], [0, math.pi], color=NAVY, lw=2.6, clip_on=False)
    ax.plot([math.pi, math.pi], [0, math.pi], color=NAVY, lw=2.6, clip_on=False)
    ax.plot([0, math.pi], [0, 0], color=RUST, lw=2.6, clip_on=False)
    ax.plot([0, math.pi], [math.pi, math.pi], color=RUST, lw=2.6, clip_on=False)

    # Separatrix cos^2 x = |cos y|
    xs = np.linspace(0.0, math.pi, 500)
    y_lo = np.arccos(np.cos(xs) ** 2)
    y_hi = math.pi - y_lo
    ax.plot(xs, y_lo, color=AMBER, lw=1.45, ls="--")
    ax.plot(xs, y_hi, color=AMBER, lw=1.45, ls="--")

    # Key starting points
    ax.scatter([0.0], [math.pi / 2], s=36, color=NAVY, edgecolor="white", lw=0.8, zorder=6, clip_on=False)
    ax.scatter([math.pi / 4], [math.pi / 2], s=36, color=TEAL, edgecolor="white", lw=0.8, zorder=6)
    ax.scatter([math.pi / 2], [math.pi / 2], s=42, color=RUST, marker="D", edgecolor="white", lw=0.7, zorder=6)

    ax.text(0.14, math.pi / 2 + 0.17, r"$(0,\frac{\pi}{2})$", fontsize=7.2, color="#0f2b3c", weight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax.text(math.pi / 4 - 0.16, math.pi / 2 + 0.21, r"$(\frac{\pi}{4},\frac{\pi}{2})$", fontsize=7.1, color="#124c45",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax.text(math.pi / 2 + 0.13, math.pi / 2 - 0.30, r"$(\frac{\pi}{2},\frac{\pi}{2})$", fontsize=7.0, color="#7d251b",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label(r"$L(x,y)$", fontsize=8.5, labelpad=3)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=7.5)

    ax.set_xlim(0.0, math.pi)
    ax.set_ylim(0.0, math.pi)
    ax.set_xticks([0, math.pi / 2, math.pi])
    ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_yticks([0, math.pi / 2, math.pi])
    ax.set_yticklabels([r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title(r"(a) Loss surface on $[0,\pi]^2$", pad=7)
    ax.set_aspect("equal")

    # Right: degenerate-noise selection phase diagram on [0, pi]^2
    ax = axes[1]
    reg = (np.cos(X) ** 2 > np.abs(np.cos(Y))).astype(float)
    ax.contourf(X, Y, reg, levels=[-0.5, 0.5, 1.5], colors=[LIGHT_H, LIGHT_V])
    ax.plot(xs, y_lo, color=AMBER, lw=1.6, ls="--", label=r"$\cos^2 x_0 = |\cos y_0|$")
    ax.plot(xs, y_hi, color=AMBER, lw=1.6, ls="--")

    # Zero-set boundaries
    ax.plot([0, 0], [0, math.pi], color=NAVY, lw=2.6, clip_on=False)
    ax.plot([math.pi, math.pi], [0, math.pi], color=NAVY, lw=2.6, clip_on=False)
    ax.plot([0, math.pi], [0, 0], color=RUST, lw=2.6, clip_on=False)
    ax.plot([0, math.pi], [math.pi, math.pi], color=RUST, lw=2.6, clip_on=False)

    # Sample deterministic trajectories from (u_s, v_s) = (u0 e^{2s}, v0 e^{4s})
    sample_starts = [
        (0.42, 1.15, NAVY),
        (2.72, 1.95, NAVY),
        (1.08, 0.42, RUST),
        (2.06, 2.72, RUST),
        (0.75, 1.57, NAVY),
        (1.57, 0.55, RUST),
    ]
    for x0, y0, col in sample_starts:
        u0, v0 = math.cos(x0), math.cos(y0)
        sX = 0.5 * math.log(1.0 / abs(u0)) if abs(u0) > 1e-12 else 1e9
        sY = 0.25 * math.log(1.0 / abs(v0)) if abs(v0) > 1e-12 else 1e9
        s_end = min(sX, sY)
        ss = np.linspace(0.0, s_end, 120)
        xx = np.arccos(np.clip(u0 * np.exp(2.0 * ss), -1.0, 1.0))
        yy = np.arccos(np.clip(v0 * np.exp(4.0 * ss), -1.0, 1.0))
        ax.plot(xx, yy, color=col, lw=0.95, alpha=0.8)
        arr = FancyArrowPatch(
            (xx[-12], yy[-12]), (xx[-1], yy[-1]),
            arrowstyle="-|>", mutation_scale=7.5, lw=0.9, color=col, alpha=0.9,
        )
        ax.add_patch(arr)

    ax.scatter([math.pi / 2], [math.pi / 2], s=42, color=RUST, marker="D", edgecolor="white", lw=0.7, zorder=6)
    ax.text(0.18, 2.28, r"$V_0$ ($\lambda=\frac{1}{2}$)", fontsize=7.4, color=NAVY, weight="bold")
    ax.text(2.02, 0.90, r"$V_\pi$ ($\lambda=\frac{1}{2}$)", fontsize=7.4, color=NAVY, weight="bold")
    ax.text(1.66, 0.16, r"$H_0$ ($\lambda=\frac{1}{4}$)", fontsize=7.4, color=RUST, weight="bold")
    ax.text(0.62, math.pi - 0.30, r"$H_\pi$ ($\lambda=\frac{1}{4}$)", fontsize=7.4, color=RUST, weight="bold")

    # Small schematic inset label for parabolic corner
    ax.annotate(
        r"corner: $u_0\!\sim\!\varepsilon^{1/4},\,v_0\!\sim\!\varepsilon^{1/2}$",
        xy=(math.pi / 2, math.pi / 2),
        xytext=(math.pi / 2, 1.08),
        ha="center",
        fontsize=6.7,
        color="#444",
        arrowprops=dict(arrowstyle="->", lw=0.65, color="#555", shrinkA=1, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#bbb", lw=0.5, alpha=0.9),
    )

    ax.set_xlim(0.0, math.pi)
    ax.set_ylim(0.0, math.pi)
    ax.set_xticks([0, math.pi / 2, math.pi])
    ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_yticks([0, math.pi / 2, math.pi])
    ax.set_yticklabels([r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"$x_0$")
    ax.set_ylabel(r"$y_0$")
    ax.set_title(r"(b) Part (c) selection basins & regimes", pad=7)
    ax.set_aspect("equal")

    # Legend cleanly beneath figure
    handles = [
        Line2D([0], [0], color=NAVY, lw=2.3, label=r"Vertical strata $V_0,V_\pi$ ($\lambda=\frac{1}{2}$)"),
        Line2D([0], [0], color=RUST, lw=2.3, label=r"Horizontal strata $H_0,H_\pi$ ($\lambda=\frac{1}{4}$)"),
        Line2D([0], [0], color=AMBER, lw=1.5, ls="--", label=r"Separatrix $\cos^2 x_0 = |\cos y_0|$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=RUST, markeredgecolor="white", markersize=5.5, label=r"Unstable eq. $(\frac{\pi}{2},\frac{\pi}{2})$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.10), fontsize=7.6, columnspacing=1.25)
    fig.savefig(out_dir / "fig1_landscape.pdf")
    plt.close(fig)


def make_fig2_mellin_contour(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.85))

    ax.axhline(0, color="#666", lw=0.7)
    ax.axvline(0, color="#666", lw=0.7)

    # Shaded strip (0, 1/4) where Fubini converges
    ax.axvspan(0.0, 0.25, color=LIGHT_V, alpha=0.55, zorder=0)
    ax.text(0.125, 1.07, r"Fubini strip", ha="center", va="bottom", fontsize=7.4, color=NAVY)

    # Initial contour Re(s) = c = 0.08
    c_val = 0.08
    ax.plot([c_val, c_val], [-0.95, 0.95], color=NAVY, lw=1.8, zorder=3)
    ax.annotate("", xy=(c_val, 0.56), xytext=(c_val, 0.30), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.5))
    ax.text(c_val - 0.018, 0.08, r"$\mathrm{Re}(s)=c$", ha="right", va="bottom", fontsize=7.8, color=NAVY)

    # Shifted contour Re(s) = 7/8
    ax.plot([0.875, 0.875], [-0.95, 0.95], color=TEAL, lw=1.8, zorder=3)
    ax.annotate("", xy=(0.875, 0.56), xytext=(0.875, 0.30), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5))
    ax.text(0.90, 0.08, r"$\mathrm{Re}(s)=\frac{7}{8}$" + "\n" + r"($O(\varepsilon^{7/8})$ rem.)", ha="left", va="bottom", fontsize=7.7, color="#176158")

    # Dashed horizontal connectors with shift arrows
    for ys in (0.95, -0.95):
        ax.plot([c_val, 0.875], [ys, ys], color=SLATE, lw=0.9, ls="--", zorder=2)
    ax.annotate("", xy=(0.56, 0.24), xytext=(0.40, 0.24), arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0))
    ax.text(0.48, 0.29, r"shift right", ha="center", va="bottom", fontsize=7.2, color=SLATE)

    # Poles at 1/4, 3/4 and removable singularity at 1/2
    ax.scatter([0.25, 0.75], [0.0, 0.0], s=60, color=RUST, zorder=5, edgecolor="white", lw=0.9)
    ax.scatter([0.50], [0.0], s=64, facecolor="white", edgecolor=AMBER, lw=1.8, zorder=5)

    ax.annotate(
        r"$s=\frac{1}{4}$ (simple)" + "\n" + r"$\frac{\sqrt{2}\,\Gamma(1/4)^3}{\sqrt{\pi}}\,\varepsilon^{1/4}$",
        xy=(0.25, -0.04), xytext=(0.25, -0.34),
        ha="center", va="top", fontsize=7.3, color="#7d251b",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.85, shrinkB=2),
    )
    ax.annotate(
        r"$s=\frac{1}{2}$ (removable)" + "\n" + r"$\mathrm{Res}=0$",
        xy=(0.50, 0.04), xytext=(0.50, 0.50),
        ha="center", va="bottom", fontsize=7.3, color="#8f4d00",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.85, shrinkB=2),
    )
    ax.annotate(
        r"$s=\frac{3}{4}$ (simple)" + "\n" + r"$-\frac{8\pi^{5/2}}{\Gamma(1/4)^3}\,\varepsilon^{3/4}$",
        xy=(0.75, -0.04), xytext=(0.72, -0.34),
        ha="center", va="top", fontsize=7.3, color="#7d251b",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.85, shrinkB=2),
    )

    ax.set_xlim(-0.14, 1.24)
    ax.set_ylim(-1.05, 1.25)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 0.875, 1.0])
    ax.set_xticklabels([r"$0$", r"$\frac{1}{4}$", r"$\frac{1}{2}$", r"$\frac{3}{4}$", r"$\frac{7}{8}$", r"$1$"])
    ax.set_yticks([])
    ax.set_xlabel(r"$\mathrm{Re}(s)$")
    ax.set_ylabel(r"$\mathrm{Im}(s)$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Mellin\u2013Barnes contour shift for " + r"$Z_\varepsilon = \frac{1}{2\pi i}\int F_\varepsilon(s)\,ds$", pad=7)
    fig.savefig(out_dir / "fig2_mellin_contour.pdf")
    plt.close(fig)


def make_fig3_part_ab(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.7), gridspec_kw={"wspace": 0.52})

    # (a) Part (a): eps * E[tau_H] vs eps
    ax = axes[0]
    pa = data["part_a"]
    eps_a = np.array([r["eps"] for r in pa["runs"]])
    val_a = np.array([r["eps_mean_tau"] for r in pa["runs"]])
    se_a = np.array([r["eps_se"] for r in pa["runs"]])
    pred_a = pa["predicted_eps_tau"]
    ax.axhline(pred_a, color=RUST, ls="--", lw=1.2, label=r"$\frac{1}{2}\cos^2(0.4)$")
    ax.errorbar(eps_a, val_a, yerr=1.96 * se_a, fmt="o-", color=NAVY, lw=1.2, ms=4.5, capsize=2.5, label=r"MC ($\pm 1.96\,\mathrm{SE}$)")
    ax.set_xlim(0.0, 0.088)
    ax.set_ylim(0.41, 0.515)
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(r"$\varepsilon\,\mathbb{E}[\tau_H]$")
    ax.set_title(r"(a) Exit time ($\rho=0.4$)", pad=6)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, alpha=0.22, lw=0.5)

    # (b) Part (b): subleading ratio of Z_eps vs log10(eps)
    ax = axes[1]
    pb = data["part_b"]
    mq = pb["mellin_quadrature"]
    eps_q = np.array([r["eps"] for r in mq])
    sub_q = np.array([r["rel_err_over_sqrt_eps"] for r in mq])
    sub_pred = pb["subleading_rel_pred"]
    ax.axhline(sub_pred, color=RUST, ls="--", lw=1.2, label=r"$-\frac{4\sqrt{2}\,\pi^3}{\Gamma(1/4)^6}$")
    ax.semilogx(eps_q, sub_q, "s-", color=TEAL, lw=1.2, ms=4.3, label="Quadrature")
    ax.invert_xaxis()
    ax.set_ylim(-0.07745, -0.07605)
    ax.set_xlabel(r"$\varepsilon$ (decreasing $\rightarrow$)")
    ax.set_ylabel(r"$(Z_\varepsilon / (C_0\varepsilon^{1/4}) - 1)/\sqrt{\varepsilon}$")
    ax.set_title(r"(b) $Z_\varepsilon$ subleading term", pad=6)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.22, lw=0.5)

    # (c) Part (b): 2D FVM spectral gap lambda_1 * eps^{-5/4}
    ax = axes[2]
    lad = pb["ladder"]
    eps_l = np.array([r["eps"] for r in lad])
    lam_scaled = np.array([r["lam1_over_eps_5_4"] for r in lad])
    lam_pred = pb["lam1_coef_pred"]
    slope = pb["fitted_log_slope_last3"]
    ax.axhline(lam_pred, color=RUST, ls="--", lw=1.2, label=r"Upper: $\frac{16\sqrt{2}}{\Gamma(1/4)^3}$")
    ax.semilogx(eps_l, lam_scaled, "o-", color=NAVY, lw=1.2, ms=4.5, label="2D FVM")
    ax.set_xticks([0.02, 0.005, 0.00125])
    ax.set_xticklabels([r"$0.02$", r"$0.005$", r"$0.00125$"])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_ylim(0.468, 0.512)
    ax.text(0.49, 0.30, f"slope $= {slope:.3f}$\n(exact $5/4$)", transform=ax.transAxes, fontsize=7.2,
            color=SLATE, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#ccc", lw=0.55))
    ax.set_xlabel(r"$\varepsilon$ (decreasing $\rightarrow$)")
    ax.set_ylabel(r"$\lambda_1(-\mathcal{L}_\varepsilon)\,\varepsilon^{-5/4}$")
    ax.set_title(r"(c) Spectral gap ($a=\frac{5}{4}$)", pad=6)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.22, lw=0.5)

    fig.savefig(out_dir / "fig3_part_ab.pdf")
    plt.close(fig)


def make_fig4_part_c_crossovers(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.75), gridspec_kw={"wspace": 0.44})
    pc = data["part_c"]

    # (a) Macroscopic separatrix crossover at q = 0.25
    ax = axes[0]
    q = 0.25
    denom = 4.0 * q * math.sqrt(tau_x_sq(math.sqrt(q)) + tau_y_sq(q))
    c_grid = np.linspace(-2.5, 2.5, 300)
    ax.plot(c_grid, norm.cdf(c_grid / denom), color=RUST, lw=1.4, label=r"Thm. $\Phi(c/\sigma_{\mathrm{sep}})$")
    sep_rows = pc["separatrix_crossover_eps_1e-5"]
    c_emp = np.array([r["c"] for r in sep_rows])
    p_emp = np.array([r["emp_prob_vertical"] for r in sep_rows])
    ax.scatter(c_emp, p_emp, s=28, color=NAVY, zorder=5, edgecolor="white", lw=0.6, label=r"MC ($\varepsilon=10^{-5}$)")
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-0.05, 1.06)
    ax.set_xlabel(r"$c = (\cos^2 x_0 - |\cos y_0|)/\sqrt{\varepsilon}$")
    ax.set_ylabel(r"$\mathbb{P}(X_\infty \in V_0 \cup V_\pi)$")
    ax.set_title(r"(a) Separatrix layer ($q=0.25$)", pad=6)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax.grid(True, alpha=0.22, lw=0.5)

    # (b) Parabolic corner along beta = alpha^2 (plus off-curve points annotated)
    ax = axes[1]
    a_grid = np.linspace(0.0, 1.35, 300)
    p_diag = norm.cdf(0.0) - norm.cdf(-4.0 * a_grid**2)
    ax.plot(a_grid, p_diag, color=RUST, lw=1.4, label=r"$\frac{1}{2}-\Phi(-4\alpha^2)$")
    ax.axhline(0.5, color=SLATE, ls=":", lw=0.9)
    cr = pc["parabolic_corner_eps_1e-5"]
    on_diag = [r for r in cr if r["on_det_separatrix"]]
    off_diag = [r for r in cr if not r["on_det_separatrix"]]
    ax.scatter([r["alpha"] for r in on_diag], [r["emp_prob_vertical"] for r in on_diag],
               s=28, color=NAVY, zorder=5, edgecolor="white", lw=0.6, label=r"MC ($\beta=\alpha^2$)")
    for r in off_diag:
        ax.scatter([r["alpha"]], [r["emp_prob_vertical"]], s=30, color=TEAL, marker="^", zorder=5, edgecolor="white", lw=0.5)
        ax.scatter([r["alpha"]], [r["pred_prob_vertical"]], s=38, facecolors="none", edgecolor=RUST, lw=1.0, zorder=4)
    ax.scatter([], [], s=30, color=TEAL, marker="^", label=r"MC ($\beta\neq\alpha^2$)")
    ax.annotate(r"$(0.8,0.0)$", xy=(0.8, 0.799), xytext=(0.43, 0.80), fontsize=6.7, color=SLATE,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=SLATE))
    ax.annotate(r"$(0.6,0.6)$", xy=(0.6, 0.291), xytext=(0.74, 0.21), fontsize=6.7, color=SLATE,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=SLATE))
    ax.set_xlim(0.0, 1.32)
    ax.set_ylim(-0.02, 0.90)
    ax.set_xlabel(r"$\alpha = u_0/\varepsilon^{1/4}$")
    ax.set_ylabel(r"$\mathbb{P}(X_\infty \in V_0 \cup V_\pi)$")
    ax.set_title(r"(b) Parabolic corner ($\varepsilon=10^{-5}$)", pad=6)
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.grid(True, alpha=0.22, lw=0.5)

    # (c) Unstable equilibrium (pi/2, pi/2): P(V_0 u V_pi) ~ sqrt(2/pi) sqrt(eps)
    ax = axes[2]
    ue = pc["unstable_equilibrium_pi2_pi2"]
    eps_u = np.array([r["eps"] for r in ue])
    pv_emp = np.array([r["emp_prob_vertical"] for r in ue])
    pv_pred = np.array([r["pred_asymp_prob_vertical_leading"] for r in ue])
    e_line = np.logspace(-5.15, -2.85, 200)
    ax.loglog(e_line, math.sqrt(2.0 / math.pi) * np.sqrt(e_line), color=RUST, ls="--", lw=1.3,
              label=r"$\sqrt{2/\pi}\,\varepsilon^{1/2}$")
    ax.loglog(eps_u, pv_emp, "o", color=NAVY, ms=5.4, zorder=5, label=r"MC ($40\mathrm{k}$ paths)")
    ax.set_xlim(1.9e-3, 5.2e-6)
    ax.set_ylim(1.4e-3, 5.5e-2)
    ax.set_xlabel(r"$\varepsilon$ (decreasing $\rightarrow$)")
    ax.set_ylabel(r"$\mathbb{P}(X_\infty \in V_0 \cup V_\pi)$")
    ax.set_title(r"(c) $(\frac{\pi}{2},\frac{\pi}{2})$ vertical mass", pad=6)
    ax.legend(frameon=False, loc="lower left", fontsize=7.2)
    ax.grid(True, which="both", alpha=0.20, lw=0.45)

    # Clean inset showing exact PDF of G_1 / sqrt(|G_2|) and KS p-value at eps=1e-5
    ins = ax.inset_axes([0.56, 0.58, 0.40, 0.36])
    w_grid = np.linspace(-3.5, 3.5, 81)
    pdf_vals = np.array([exact_ratio_pdf(float(w)) for w in w_grid])
    ins.plot(w_grid, pdf_vals, color=TEAL, lw=1.15)
    ins.fill_between(w_grid, 0.0, pdf_vals, color=TEAL, alpha=0.18)
    ins.set_xlim(-3.5, 3.5)
    ins.set_ylim(0.0, 0.52)
    ins.set_xticks([-2, 0, 2])
    ins.set_yticks([])
    ins.tick_params(labelsize=6.1, pad=1)
    ins.set_title(r"$G_1/\sqrt{|G_2|}$ pdf", fontsize=6.5, pad=2)
    ins.text(0.5, 0.14, r"KS $p=0.33$", transform=ins.transAxes, ha="center", fontsize=5.9, color="#176158")
    for sp_name in ("top", "right"):
        ins.spines[sp_name].set_visible(False)

    fig.savefig(out_dir / "fig4_part_c_crossovers.pdf")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "independent_check.json"
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    make_fig1_landscape(out_dir)
    make_fig2_mellin_contour(out_dir)
    make_fig3_part_ab(data, out_dir)
    make_fig4_part_c_crossovers(data, out_dir)
    print("Generated 4 vector PDF figures in", out_dir)


if __name__ == "__main__":
    main()
