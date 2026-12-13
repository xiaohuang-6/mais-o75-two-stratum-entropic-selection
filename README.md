# Entropic Selection Between Two Flat Strata on the Torus (MAIS-O75)

**Author:** Xiao Huang (Department of Chemistry, Duke University) · ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029) · Contact: `xiao.huang@duke.edu`, `sean.huangxiao@gmail.com`

Complete analytical proof and reproducible symbolic/numerical verification for **Open Problem [MAIS-O75](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O75.md)** ([MAIS-A7](https://github.com/Math-for-AI-Safety/MAIS/tree/main/agendas/A7), Problem 3.6):

```math
L(x, y) = \sin^2 x \, \sin^4 y \quad \text{on } \mathbb{T}^2 = (\mathbb{R}/2\pi\mathbb{Z})^2.
```

## Summary of Main Results

| Part | Problem Statement | Proved Result | Verification |
|---|---|---|---|
| **(a)** Isotropic exit time from `(0, pi/2)` | $\mathbb{E}[\tau_H] = \varepsilon^{-b + o(1)}$, determine $b$ | **$b = 1$**, with sharp asymptotic $\mathbb{E}[\tau_H] = \frac{\cos^2 \rho}{2\varepsilon}\bigl(1 + O(\varepsilon \log^2(1/\varepsilon))\bigr)$ via explicit 2D Poisson corrector | `verify.py` (exact cancellation) + `independent_check.py` (4,000-path Langevin MC) |
| **(b)** Relaxation time / spectral gap | $t_{\mathrm{rel}} = \tilde{\Theta}(\varepsilon^{-a})$, determine $a$ | **$a = 5/4$** (no log factors): $Z_\varepsilon \sim \frac{\sqrt{2}\Gamma(1/4)^3}{\sqrt{\pi}}\varepsilon^{1/4}$ and $c_- \varepsilon^{5/4} \le \lambda_1(-\mathcal{L}_\varepsilon) \le \bigl(\frac{16\sqrt{2}}{\Gamma(1/4)^3} + o(1)\bigr)\varepsilon^{5/4}$ | `verify.py` + `independent_check.py` (2D FVM eigensolver up to $320\times 320$, slope `1.2584`) |
| **(c)** Degenerate noise $\sqrt{2\varepsilon L}$ off $W_0$ | Prove $X_t \to W_0$ a.s., hitting law at $(\pi/4,\pi/2)$ and uniformly on compacts | Almost sure convergence via log-boundedness and decoupled $s$-time change; at $(\pi/4,\pi/2)$ hits $\lbrace x=0\rbrace$ with $(Y_\infty - \pi/2)/\sqrt{\varepsilon} \xrightarrow{d} \mathcal{N}(0, 3/4)$; separatrix $\cos^2 x_0 = \vert\cos y_0\vert$ splits $\lambda = 1/2$ vs $\lambda = 1/4$ | `verify.py` + `independent_check.py` (5,000-path SDE + compact grid points) |

See [proof.md](./proof.md) and [proof.pdf](./proof.pdf) for the complete self-contained proofs.

## Reproduction

```bash
python3 -I -B verify.py
python3 -I -B independent_check.py
```

- `verify.py` runs SymPy symbolic checks (`< 3 s`).
- `independent_check.py` runs Monte Carlo and 2D sparse eigenvalue checks (recorded on Slurm `et3` job `3392897` in `independent_check.json`).

## License

- Code (`verify.py`, `independent_check.py`): Apache-2.0
- Proofs & text (`proof.tex`, `proof.pdf`, `proof.md`, `README.md`): CC BY 4.0
