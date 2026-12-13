# Complete Proof — MAIS-O75 (Two-Stratum Entropic Selection)

**Author:** Xiao Huang (Department of Chemistry, Duke University) · ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029) · Contact: `xiao.huang@duke.edu`, `sean.huangxiao@gmail.com`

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

Combining the transverse exponential Lyapunov barrier $W(x) = \exp(\tfrac{1}{2}\sin^4\rho \sin^2 x / \varepsilon)$ on $\vert x\vert \le M_\rho\sqrt{\varepsilon\log(1/\varepsilon)}$ with a uniform Doeblin/Markov $L^2$ moment bound $\sup_{x,y}\mathbb{E}_{x,y}[\tau_H^2] \le C_\rho\varepsilon^{-2}$ yields

```math
\mathbb{E}_{(0,\pi/2)}[\tau_H] = \frac{\cos^2\rho}{2\varepsilon}\Bigl(1 + O\bigl(\varepsilon\log^2(1/\varepsilon)\bigr)\Bigr), \qquad b = 1.
```

## 3. Part (b) — Sharp Spectral Gap (`a = 5/4`)

Laplace asymptotics around the two horizontal circles give

```math
Z_\varepsilon = 2\Gamma\!\left(\frac{1}{4}\right) B\!\left(\frac{1}{4}, \frac{1}{2}\right)\varepsilon^{1/4}\bigl(1 + O(\varepsilon^{1/2})\bigr) = \frac{\sqrt{2}\,\Gamma(1/4)^3}{\sqrt{\pi}}\,\varepsilon^{1/4}\bigl(1 + O(\varepsilon^{1/2})\bigr).
```

- **Upper bound on $\lambda_1(-\mathcal{L}_\varepsilon)$**: Testing an odd function $f_\varepsilon(y)$ equal to $\pm 1$ on $\lbrace \vert y\vert \le \varepsilon^{1/6}\rbrace$ and $\lbrace \vert y-\pi\vert \le \varepsilon^{1/6}\rbrace$ with optimal vertical-bridge flux $f_\varepsilon'(y) \propto -\sin^2 y$ yields $\lambda_1(-\mathcal{L}_\varepsilon) \le \bigl(\frac{16\sqrt{2}}{\Gamma(1/4)^3} + o(1)\bigr)\varepsilon^{5/4}$.
- **Matching lower bound**: On each half-torus $H_0 = \mathbb{T}^1 \times (-\pi/2,\pi/2)$ and $H_\pi$, the conditional density $y \mapsto e^{-L(x,y)/\varepsilon}$ is even and non-increasing on $[0,\pi/2]$, so Muckenhoupt's inequality gives a uniform constant $\pi^2/4$ along $y$. Anchoring onto the uniform tube $T_0 = \mathbb{T}^1 \times [-\varepsilon^{1/4},\varepsilon^{1/4}]$ gives $\mathrm{Var}_{H_j}(f) \le C\varepsilon^{-1}\mathcal{E}_\varepsilon(f,f)$, and bridging $R_0 \leftrightarrow R_\pi$ along the vertical core $[-\varepsilon^{1/2},\varepsilon^{1/2}]\times\mathbb{T}^1$ (where $e^{-L/\varepsilon} \ge e^{-1}$ everywhere) gives $\vert \bar{f}_{R_\pi} - \bar{f}_{R_0}\vert^2 \le C'\varepsilon^{-5/4}\mathcal{E}_\varepsilon(f,f)$. Thus $t_{\mathrm{rel}}(\varepsilon) = \Theta(\varepsilon^{-5/4})$ with $a = 5/4$ and zero logarithmic ambiguity.

## 4. Part (c) — Degenerate Noise Hitting Distribution

Under $dX_t = -\nabla L(X_t)\,dt + \sqrt{2\varepsilon L(X_t)}\,dB_t$ started in $(0,\pi)^2$:

1. **Global non-hitting in finite $t$-time & a.s. convergence**: Both the drift and diffusion coefficients of $\log L(X_t)$ are globally bounded on $(0,\pi)^2$, so $\tau_{W_0} = +\infty$ a.s. Under the clock $s(t) = \int_0^t L(X_u)\,du$, $(\tilde{X}_s, \tilde{Y}_s)$ decouples into independent 1D diffusions $d\tilde{X}_s = -2\cot \tilde{X}_s\,ds + \sqrt{2\varepsilon}\,dW_s^{(1)}$ and $d\tilde{Y}_s = -4\cot \tilde{Y}_s\,ds + \sqrt{2\varepsilon}\,dW_s^{(2)}$ up to $\sigma = \sigma_X \wedge \sigma_Y < \infty$ a.s. (Feller exit boundaries for $\varepsilon \in (0,2)$), forcing $\lim_{t\to\infty} X_t = (\tilde{X}_\sigma,\tilde{Y}_\sigma) \in W_0$ a.s.
2. **At $X_0 = (\pi/4, \pi/2)$**: In cosine coordinates $u_s = \cos\tilde{X}_s$, $v_s = \cos\tilde{Y}_s$, $\sigma_X \to s_\ast = \frac{1}{4}\log 2$ while $v_s/\sqrt{\varepsilon}$ converges to the OU repeller $dZ_s = 4 Z_s\,ds - \sqrt{2}\,dW_s^{(2)}$, hitting $\lbrace x = 0\rbrace$ with $(X_\infty^{(2)} - \pi/2)/\sqrt{\varepsilon} \xrightarrow{d} \mathcal{N}(0, 3/4)$.
3. **Uniform compact asymptotics**: Away from the separatrix $\cos^2 x_0 = \vert\cos y_0\vert$, $\cos^2 x_0 > \vert\cos y_0\vert$ selects the vertical ($\lambda=1/2$) stratum at $\cos y_\ast = \cos y_0 / \cos^2 x_0$ with $O(\sqrt{\varepsilon})$ Gaussian fluctuations; $\vert\cos y_0\vert > \cos^2 x_0$ selects the horizontal ($\lambda=1/4$) stratum at $\cos^2 x_\ast = \cos^2 x_0 / \vert\cos y_0\vert$ (with Gaussian $\mathcal{N}(0, (\vert\cos y_0\vert^{-1}-1)/2)$ along $x_0 = \pi/2$); and on the separatrix off $\pi/2$, arrival splits $1/2$--$1/2$ within $O(\varepsilon^{1/4})$ of the crossing.
