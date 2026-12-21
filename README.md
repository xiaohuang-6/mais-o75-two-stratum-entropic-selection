# Entropic Selection Between Two Flat Strata on the Torus (MAIS-O75)

**Author:** Xiao Huang (`@xiaohuang-6`, Department of Chemistry, Duke University) · ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029) · Contact: `xiao.huang@duke.edu`, `sean.huangxiao@gmail.com`

**Status:** Draft standalone manuscript prepared in `MAIS-P3` format for review as a candidate `MAIS-Pn` paper resolving Open Problem [MAIS-O75](https://github.com/Math-for-AI-Safety/MAIS/blob/main/open-problems/MAIS-O75.md) ([MAIS-A7](https://github.com/Math-for-AI-Safety/MAIS/tree/main/agendas/A7), Problem 3.6). *Awaiting maintainer verification and assignment of a `MAIS-Pn` identifier.*

## Standalone Draft Manuscript

- **[paper.pdf](./paper.pdf)** — compiled standalone manuscript (formatted after [MAIS-P3](https://github.com/Math-for-AI-Safety/MAIS/tree/main/papers/P3), `amsart` 11pt, with `amsalpha` BibTeX bibliography, 4 vector PDF figures, and quantitative tables)
- **[paper.tex](./paper.tex)** · **[references.bib](./references.bib)** · **[figures/](./figures/)** · **[generate_figures.py](./generate_figures.py)**
- **[PROVENANCE.md](./PROVENANCE.md)** — authorship, AI-assistance disclosure (Google Antigravity 2.0), and review acknowledgments

Earlier revision files from pinned commit [`59d9dcb06c3f97b1831a8f24427ca0e2aad62bc4`](https://github.com/xiaohuang-6/mais-o75-two-stratum-entropic-selection/tree/59d9dcb06c3f97b1831a8f24427ca0e2aad62bc4) (`proof.tex`, `proof.pdf`, `proof.md`) are preserved unchanged for traceability.

## Problem & Summary of Main Results

For $L(x, y) = \sin^2 x \, \sin^4 y$ on $\mathbb{T}^2 = (\mathbb{R}/2\pi\mathbb{Z})^2$:

| Part | Problem Statement | Proved Result | Verification |
|---|---|---|---|
| **(a)** Isotropic exit time from $(0, \pi/2)$ | $\mathbb{E}[\tau_H] = \varepsilon^{-b + o(1)}$, determine $b$ | **$b = 1$**, sharp asymptotic $\mathbb{E}[\tau_H] = \frac{\cos^2 \rho}{2\varepsilon}\bigl(1 + O(\varepsilon \log^2(1/\varepsilon))\bigr)$ via 2D Poisson corrector + Bhagyesh Kumar's barrier $g(y)$ | `verify.py` (exact cancellation & $g(y)$) + `independent_check.py` (4,000-path Langevin MC) |
| **(b)** Relaxation time / spectral gap | $t_{\mathrm{rel}} = \tilde{\Theta}(\varepsilon^{-a})$, determine $a$ | **$a = 5/4$** (no log factors): Mellin–Barnes $Z_\varepsilon = \frac{\sqrt{2}\Gamma(1/4)^3}{\sqrt{\pi}}\varepsilon^{1/4}\bigl(1 - \frac{4\sqrt{2}\pi^3}{\Gamma(1/4)^6}\varepsilon^{1/2} + O(\varepsilon^{5/8})\bigr)$ + Muckenhoupt–Hardy & midpoint decomposition | `verify.py` + `independent_check.py` (quadrature to $\varepsilon=10^{-8}$; 2D FVM eigensolver to $320\times 320$, slope `1.2584`) |
| **(c)** Degenerate noise $\sqrt{2\varepsilon L}$ off $W_0$ | Prove $X_t \to W_0$ a.s., hitting law at $(\pi/4,\pi/2)$ and uniformly on all compacts $K \subset \mathbb{T}^2\setminus W_0$ | Almost-sure convergence via log-boundedness and decoupled $s$-time change; uniform 1D coupling + global $d_{\mathrm{BL}} \to 0$ and stratum-selection convergence across all 4 regimes (repaired interior variances $\sigma_V^2, \sigma_H^2$, separatrix crossover & $O(\varepsilon^{1/4})$ law, parabolic corner $\Phi(2(\alpha^2-\beta)) - \Phi(2(-\alpha^2-\beta))$, and $(\pi/2,\pi/2)$ law $G_1/\sqrt{\vert G_2\vert}$) | `verify.py` + `independent_check.py` (40,000–50,000-path parallel cosine-SDE MC at $\varepsilon=10^{-5}$ + KS fit at $(\pi/2,\pi/2)$) |

Incorporates all three review repairs and the Mellin $s=1/2$ removable-pole remark credited to **Bhagyesh Kumar** (`@invi-bhagyesh`, [MAIS#73](https://github.com/Math-for-AI-Safety/MAIS/issues/73), `#85`), and cites **Martin Larsson** (`[L26]`, [arXiv:2608.09840](https://arxiv.org/abs/2608.09840)).

## Reproduction

```bash
python3 -I -B verify.py
python3 -I -B independent_check.py
python3 -I -B generate_figures.py
tectonic paper.tex
```

- `verify.py` runs SymPy symbolic checks (`< 3 s`; output in `verify_output.txt`).
- `independent_check.py` runs Monte Carlo, high-precision quadrature, and 2D sparse eigenvalue checks (recorded on Slurm `et3_medmem` node `et019` job `3401013`, 20 CPUs, `141.03 s`, in `independent_check.json` and summarized in `check_output.txt`).
- `generate_figures.py` regenerates the four vector PDFs in `figures/` directly from `independent_check.json` and exact analytical formulas.
- `tectonic paper.tex` (or `pdflatex` + `bibtex` + `pdflatex` ×2) builds `paper.pdf`.

## License

- Code (`verify.py`, `independent_check.py`, `generate_figures.py`): Apache-2.0
- Proofs, manuscript, figures, and text (`paper.tex`, `paper.pdf`, `references.bib`, `figures/*`, `PROVENANCE.md`, `proof.tex`, `proof.pdf`, `proof.md`, `README.md`): CC BY 4.0
