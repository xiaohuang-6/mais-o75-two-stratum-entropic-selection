# Complete Proof — MAIS-O75 (Two-Stratum Entropic Selection)

**Author:** Xiao Huang (Department of Chemistry, Duke University) · ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029) · Contact: `xiao.huang@duke.edu`, `sean.huangxiao@gmail.com`

**Review & revision credits:** Incorporates all three review repairs supplied by Bhagyesh Kumar ([MAIS#73](https://github.com/Math-for-AI-Safety/MAIS/issues/73) and `#85`), cites Martin Larsson (`[L26]`, [arXiv:2608.09840](https://arxiv.org/abs/2608.09840)), and closes the complete uniform Part (c) hitting law across arbitrary compact subsets $K \subset \mathbb{T}^2 \setminus W_0$.

For the full formatted mathematical manuscript, see [proof.pdf](./proof.pdf) ([proof.tex](./proof.tex)).

## 1. Setting

Let $\mathbb{T}^2 = (\mathbb{R}/2\pi\mathbb{Z})^2$ and $L(x,y) = \sin^2 x \sin^4 y$. Its optimal set $W_0 = L^{-1}(0)$ consists of two vertical circles $V_0 = \lbrace x=0\rbrace, V_\pi = \lbrace x=\pi\rbrace$ ($\lambda = 1/2$ off crossings) and two horizontal circles $H_0 = \lbrace y=0\rbrace, H_\pi = \lbrace y=\pi\rbrace$ ($\lambda = 1/4$ off crossings, $\lambda = 1/4, m=1$ at crossings).

## 2. Part (a) — Sharp Exit Time (`b = 1`)

From $X_0 = (0, \pi/2)$, $\tau_H = \inf\lbrace t \ge 0 : Y_t \notin (\rho, \pi-\rho)\rbrace$. On $\lbrace \vert x\vert \le \pi/4, y \in [\rho,\pi-\rho]\rbrace$, define the explicit corrector

```math
\Phi_\varepsilon(x,y) = \frac{\sin^2 y - \sin^2\rho}{2\varepsilon} + \frac{2\cos^2 y \log(\cos x)}{\varepsilon}\chi(x).
```

The $O(\varepsilon^{-1})$ gradient terms cancel identically ($-\partial_y L\,\partial_y u_0 - \partial_x L\,\partial_x \psi \equiv 0$) and $\varepsilon(\partial_{yy}u_0 + \partial_{xx}\psi) = -1 - 2\cos^2 y\tan^2 x$, yielding

```math
\mathcal{L}_\varepsilon \Phi_\varepsilon(x,y) = -1 - 2\cos^2 y\tan^2 x - 4\cos(2y)\log(\cos x) + \frac{16}{\varepsilon}\sin^2 x\sin^4 y\cos^2 y\log(\cos x).
```

Combining the transverse exponential Lyapunov barrier $W(x) = \exp(\tfrac{1}{2}\sin^4\rho \sin^2 x / \varepsilon)$ on $\vert x\vert \le M_\rho\sqrt{\varepsilon\log(1/\varepsilon)}$ with **Bhagyesh Kumar's explicit quadratic strip barrier** $g(y) = \frac{(y-\rho)(\pi-\rho-y)}{2\varepsilon}$ on $\mathbb{T}^1 \times [\rho, \pi-\rho]$ (which satisfies $\mathcal{L}_\varepsilon g \le -1$, giving uniform $\sup \mathbb{E}[\tau_H] \le \frac{(\pi-2\rho)^2}{8\varepsilon}$ and hence $\sup \mathbb{E}[\tau_H^2] \le \frac{(\pi-2\rho)^4}{32\varepsilon^2}$ directly via the Markov property) yields

```math
\mathbb{E}_{(0,\pi/2)}[\tau_H] = \frac{\cos^2\rho}{2\varepsilon}\Bigl(1 + O\bigl(\varepsilon\log^2(1/\varepsilon)\bigr)\Bigr), \qquad b = 1,
```

rigorously confirming the $b = 1$ scaling predicted heuristically by Larsson's two-axis Bessel limit (`[L26]`, [arXiv:2608.09840](https://arxiv.org/abs/2608.09840)).

## 3. Part (b) — Sharp Partition Function & Spectral Gap (`a = 5/4`)

- **Mellin–Barnes expansion of $Z_\varepsilon$**: Representing $e^{-L/\varepsilon} = \frac{1}{2\pi i}\int_{c-i\infty}^{c+i\infty}\varepsilon^s \Gamma(s) L(x,y)^{-s}\,ds$ for $c \in (0, 1/4)$, Fubini's theorem ($L^{-c} \in L^1(\mathbb{T}^2)$) gives

```math
Z_\varepsilon = \frac{4\pi}{2\pi i}\int_{c-i\infty}^{c+i\infty} \varepsilon^s \Gamma(s)\frac{\Gamma(\frac12 - s)\Gamma(\frac12 - 2s)}{\Gamma(1 - s)\Gamma(1 - 2s)}\,ds.
```

By Stirling vertical decay ($\propto |t|^{\sigma - 3/2}e^{-\frac{\pi}{2}|t|}$), shifting the contour to $\mathrm{Re}(s) = 7/8$ crosses the simple pole at $s = 1/4$, a **removable pole at $s = 1/2$** where $\Gamma(\frac12 - s)$ cancels the zero of $1/\Gamma(1 - 2s)$ (noted by Bhagyesh Kumar, `MAIS#73`), and the simple pole at $s = 3/4$:

```math
Z_\varepsilon = \frac{\sqrt{2}\,\Gamma(1/4)^3}{\sqrt{\pi}}\,\varepsilon^{1/4}\left(1 - \frac{4\sqrt{2}\,\pi^3}{\Gamma(1/4)^6}\,\varepsilon^{1/2} + O\bigl(\varepsilon^{5/8}\bigr)\right), \qquad -\frac{4\sqrt{2}\,\pi^3}{\Gamma(1/4)^6} \approx -0.0772215.
```

- **Upper bound on $\lambda_1(-\mathcal{L}_\varepsilon)$**: Testing an odd function $f_\varepsilon(y)$ equal to $\pm 1$ on $\lbrace \vert y\vert \le \eta_\varepsilon\rbrace$ and $\lbrace \vert y-\pi\vert \le \eta_\varepsilon\rbrace$ ($\eta_\varepsilon = \varepsilon^{1/6}$) with optimal vertical-bridge flux $f_\varepsilon'(y) \propto -\sin^2 y$ gives collar mass $1 - O(\varepsilon^{1/4}/\eta_\varepsilon) = 1 - O(\varepsilon^{1/12})$ (Bhagyesh Kumar repair) and $\lambda_1(-\mathcal{L}_\varepsilon) \le \bigl(\frac{16\sqrt{2}}{\Gamma(1/4)^3} + o(1)\bigr)\varepsilon^{5/4}$.
- **Matching lower bound**: On each half-torus $H_0 = \mathbb{T}^1 \times (-\pi/2,\pi/2)$ and $H_\pi$, Muckenhoupt's inequality gives a uniform constant $\pi^2/4$ along $y$. Anchoring onto $T_0 = \mathbb{T}^1 \times [-\varepsilon^{1/4},\varepsilon^{1/4}]$ gives $\int_{H_j}(f - \bar{f}_{R_j})^2\,d\pi_\varepsilon \le C\varepsilon^{-1}\mathcal{E}_\varepsilon(f,f)$, and bridging $R_0 \leftrightarrow R_\pi$ along $[-\varepsilon^{1/2},\varepsilon^{1/2}]\times\mathbb{T}^1$ gives $\vert \bar{f}_{R_\pi} - \bar{f}_{R_0}\vert^2 \le C'\varepsilon^{-5/4}\mathcal{E}_\varepsilon(f,f)$. Applying **Bhagyesh Kumar's midpoint comparison constant** $c = \frac{1}{2}(\bar{f}_{R_0}+\bar{f}_{R_\pi})$ yields $\mathrm{Var}_{\pi_\varepsilon}(f) \le 2\int_{H_0}(f-\bar{f}_{R_0})^2 d\pi_\varepsilon + 2\int_{H_\pi}(f-\bar{f}_{R_\pi})^2 d\pi_\varepsilon + \frac{1}{2}\vert \bar{f}_{R_\pi}-\bar{f}_{R_0}\vert^2$, proving $t_{\mathrm{rel}}(\varepsilon) = \Theta(\varepsilon^{-5/4})$ with $a = 5/4$ and zero logarithmic ambiguity.

## 4. Part (c) — Degenerate Noise: Uniform Hitting Law Across All Compacts

Under $dX_t = -\nabla L(X_t)\,dt + \sqrt{2\varepsilon L(X_t)}\,dB_t$ started off $W_0$:

1. **Global non-hitting & decoupled random time change**: $\log L(X_t)$ has globally bounded drift and diffusion on $(0,\pi)^2$, so $\tau_{W_0} = +\infty$ a.s. Under $s(t) = \int_0^t L(X_u)\,du$, $(\tilde{X}_s, \tilde{Y}_s)$ decouples into independent 1D diffusions reaching $W_0$ at $\sigma = \sigma_X \wedge \sigma_Y < \infty$ a.s. for $\varepsilon \in (0,2)$, forcing $X_t \to X_\infty \in W_0$ a.s. In cosine coordinates $u_s = \cos\tilde{X}_s, v_s = \cos\tilde{Y}_s$, $du_s = (2-\varepsilon)u_s\,ds - \sqrt{2\varepsilon(1-u_s^2)}\,dW_s^{(1)}$ and $dv_s = (4-\varepsilon)v_s\,ds - \sqrt{2\varepsilon(1-v_s^2)}\,dW_s^{(2)}$.
2. **At $X_0 = (\pi/4, \pi/2)$**: $\sigma_X \to \frac{1}{4}\log 2$ while $v_s/\sqrt{\varepsilon}$ converges to the OU repeller $dZ_s = 4 Z_s\,ds - \sqrt{2}\,dW_s^{(2)}$, hitting $\lbrace x = 0\rbrace$ with $(X_\infty^{(2)} - \pi/2)/\sqrt{\varepsilon} \xrightarrow{d} \mathcal{N}(0, 3/4)$.
3. **Uniform 1D Exit-Time & Process Coupling Lemma and Global 2D Convergence**: For any compact $K \subset \mathbb{T}^2 \setminus W_0$ (crossing the separatrix $\cos^2 x_0 = \vert\cos y_0\vert$ or containing $(\pi/2, \pi/2)$), combining the no-blowup bound $\vert\sqrt{1-a^2}-\sqrt{1-b^2}\vert^2 \le 2\vert a-b\vert$, the final-cap scale/Dynkin estimate from $1-\varepsilon^{3/4}$ to $1$ ($S'(u) = (1-u^2)^{\alpha/(2\varepsilon)-1/2}$, remaining time $O_p(\varepsilon^{3/4})$), $L^2$ martingale coupling for $\vert u_0\vert \ge \varepsilon^{1/8}$, linear OU repeller coupling up to $\eta = \varepsilon^{1/12}$ for $\vert u_0\vert \le \varepsilon^{1/8}$, and uniform Gaussian anti-concentration yields an explicit Gaussian-linearized hitting point $\widehat{X}_\infty^{\varepsilon,(x_0,y_0)} \in W_0$ and clocks $\widehat{\sigma}_X, \widehat{\sigma}_Y$ satisfying uniformly over $(x_0,y_0) \in K$:

```math
\sup_{K} d_{\mathrm{BL}}\bigl(\mathcal{L}(X_\infty), \mathcal{L}(\widehat{X}_\infty^\varepsilon)\bigr) \to 0, \qquad
\sup_{K} \bigl\vert \mathbb{P}(X_\infty \in V_0 \cup V_\pi) - \mathbb{P}(\widehat{\sigma}_X < \widehat{\sigma}_Y)\bigr\vert \to 0.
```

4. **Four Explicit Regimes**:
   - **Interior regimes (with Bhagyesh Kumar's $e^{4s_X} = u_0^{-2}$ variance repair)**: On compacts of $\lbrace\cos^2 x_0 > \vert\cos y_0\vert\rbrace$, $(\cos X_\infty^{(2)} - v_\ast)/\sqrt{\varepsilon} \xrightarrow{d} \mathcal{N}(0, \sigma_V^2)$ with $\sigma_V^2 = \frac{u_0^{-4}-1}{4} - 2v_\ast^2 s_X + 16v_\ast^2 \tau_X^2(u_0)$ where $\tau_X^2(u_0) = \frac{1-u_0^2+u_0^2\log(u_0^2)}{8 u_0^2}$ (`5.37193` at $u_0=0.5, v_0=0.2$). Symmetrically, on compacts of $\lbrace\vert\cos y_0\vert > \cos^2 x_0\rbrace$, $(\cos X_\infty^{(1)} - u_\ast)/\sqrt{\varepsilon} \xrightarrow{d} \mathcal{N}(0, \sigma_H^2)$ with $\sigma_H^2 = \frac{\vert v_0\vert^{-1}-1}{2} - 2u_\ast^2 s_Y + 4u_\ast^2 \tau_Y^2(v_0)$ where $\tau_Y^2(v_0) = \frac{1-v_0^2+v_0^2\log(v_0^2)}{64 v_0^2}$.
   - **Macroscopic separatrix transition layer**: Along $\cos^2 x_0 - \vert\cos y_0\vert = c\sqrt{\varepsilon} + o(\sqrt{\varepsilon})$ with $\vert\cos y_0\vert \to q \in (0,1)$, $\mathbb{P}(V_0 \cup V_\pi) \to \Phi\bigl(\frac{c}{4q\sqrt{\tau_X^2(\sqrt{q}) + \tau_Y^2(q)}}\bigr)$ and $\mathrm{dist}(X_\infty, \text{crossing})/\varepsilon^{1/4} \xrightarrow{d} 2\sqrt{2}(\Delta T)_+^{1/2}\mathbf{1}_{\{\Delta T > 0\}} + 2(-\Delta T)_+^{1/2}\mathbf{1}_{\{\Delta T < 0\}}$.
   - **Parabolic corner**: At $u_0 = \alpha\varepsilon^{1/4}, v_0 = \beta\varepsilon^{1/2}$, $\mathbb{P}(V_0 \cup V_\pi) \to \Phi(2(\alpha^2 - \beta)) - \Phi(2(-\alpha^2 - \beta))$ (strictly below $1/2$ along $\beta = \alpha^2 > 0$).
   - **Unstable equilibrium $(\pi/2, \pi/2)$**: $\sigma_Y \sim \frac{1}{8}\log(1/\varepsilon) \ll \frac{1}{4}\log(1/\varepsilon) \sim \sigma_X$, $\mathbb{P}(H_0), \mathbb{P}(H_\pi) \to 1/2$, $\mathbb{P}(V_0 \cup V_\pi) = O(\sqrt{\varepsilon})$, and $\cos X_\infty^{(1)}/\varepsilon^{1/4} \xrightarrow{d} Z_1/\sqrt{\vert Z_2\vert} \stackrel{d}{=} G_1/\sqrt{\vert G_2\vert}$.

## 5. Verification Summary

- `python3 -I -B verify.py` (`verify_output.txt`): all symbolic assertions pass (`Z_coef = 38.0262313951`, subleading ratio `-0.0772214864`, `lam1_upper_coef = 0.4747792777`, `sigma_V^2(0.5,0.2) = 5.371929`, `sigma_H^2(0.2,0.5) = 0.480343`).
- `python3 -I -B independent_check.py` (Slurm job `3401013` on `et3_medmem` / `et019`, 20 CPUs, `141.03 s`; `check_output.txt`, `independent_check.json`): confirms Mellin quadrature down to $\varepsilon = 10^{-8}$ (`-0.077218`), `50,000`-path interior variances (`5.3955` vs `5.3719`, `0.4783` vs `0.4803`), `40,000`-path separatrix crossover ($c \in \{-2,-1,0,1,2\}$) and $O(\varepsilon^{1/4})$ crossing-distance moments (`2.0063` vs `2.0002`, `0.9983` vs `1.0001`), `40,000`-path parabolic corner crossovers (including $\beta=\alpha^2$: `0.3397` vs `0.3413` at $(0.5, 0.25)$), and `40,000`-path $(\pi/2,\pi/2)$ runs at $\varepsilon \in \{10^{-3}, 10^{-4}, 10^{-5}\}$ (KS fit $D = 0.00476$, $p = 0.3262$ at $\varepsilon=10^{-5}$).
