"""Symbolic & exact analytical verifier for MAIS-O75:
L(x, y) = sin^2(x) * sin^4(y) on T^2 = (R / 2pi Z)^2.

Verifies without Monte Carlo randomness:
1. Part (a): Exact PDE identity L_eps(Phi_eps) = -1 - 2 cos^2(y) tan^2(x)
   - 4 cos(2y) log(cos x) + (16/eps) sin^2(x) sin^4(y) cos^2(y) log(cos x),
   confirming exact O(1/eps) cancellation of -nabla L . nabla Phi_eps to O(x^4/eps)
   and boundary vanishing on y in {rho, pi - rho}.
2. Part (b): Exact Beta/Gamma identity for int_0^pi sin(x)^(-1/2) dx = B(1/4, 1/2),
   Z_eps asymptotic constant 2 Gamma(1/4) B(1/4, 1/2), optimal 1D resistance
   int_0^pi sin^2(y) dy = pi / 2, and exact upper-bound constant 16 sqrt(2) / Gamma(1/4)^3.
3. Part (c): Exact log-separability nabla(log L) = (2 cot x, 4 cot y), global boundedness
   of t-time drift and diffusion of log L(X_t) on (0, pi)^2, cos-coordinate transformation
   du(X_s) = (2 - eps) u ds - sqrt(2 eps (1 - u^2)) dW_1 and
   dv(Y_s) = (4 - eps) v ds - sqrt(2 eps (1 - v^2)) dW_2, and exact OU variance 3/4
   at X_0 = (pi/4, pi/2).
"""

from __future__ import annotations

import sympy as sp


def verify_part_a() -> None:
    x, y, eps, rho = sp.symbols("x y eps rho", real=True, positive=True)
    L = sp.sin(x) ** 2 * sp.sin(y) ** 4
    Lx = sp.diff(L, x)
    Ly = sp.diff(L, y)

    u0 = (sp.sin(y) ** 2 - sp.sin(rho) ** 2) / (2 * eps)
    psi = 2 * sp.cos(y) ** 2 * sp.log(sp.cos(x)) / eps
    Phi = u0 + psi

    assert sp.simplify(u0.subs(y, rho)) == 0
    assert sp.simplify(u0.subs(y, sp.pi - rho)) == 0
    assert sp.simplify(u0.subs(y, sp.pi / 2) - sp.cos(rho) ** 2 / (2 * eps)) == 0

    drift_cancel = sp.simplify(-Ly * sp.diff(u0, y) - Lx * sp.diff(psi, x))
    assert drift_cancel == 0, f"Expected 0, got {drift_cancel}"

    lap_main = sp.simplify(eps * sp.diff(u0, y, 2) + eps * sp.diff(psi, x, 2))
    expected_lap_main = -1 - 2 * sp.cos(y) ** 2 * sp.tan(x) ** 2
    assert sp.simplify(lap_main - expected_lap_main) == 0

    L_Phi = sp.simplify(
        eps * (sp.diff(Phi, x, 2) + sp.diff(Phi, y, 2))
        - Lx * sp.diff(Phi, x)
        - Ly * sp.diff(Phi, y)
    )
    expected_full = (
        -1
        - 2 * sp.cos(y) ** 2 * sp.tan(x) ** 2
        - 4 * sp.cos(2 * y) * sp.log(sp.cos(x))
        + 16 * sp.sin(x) ** 2 * sp.sin(y) ** 4 * sp.cos(y) ** 2 * sp.log(sp.cos(x)) / eps
    )
    assert sp.simplify(L_Phi - expected_full) == 0

    s = sp.series(L_Phi, x, 0, 5)
    assert sp.simplify(s.coeff(x, 0) + 1) == 0
    assert s.coeff(x, 1) == 0
    assert s.coeff(x, 3) == 0

    alpha = sp.symbols("alpha", positive=True)
    W = sp.exp(alpha * sp.sin(x) ** 2 / eps)
    L_W = sp.simplify((eps * sp.diff(W, x, 2) - Lx * sp.diff(W, x)) / W)
    expected_LW = 2 * alpha * sp.cos(2 * x) + alpha * sp.sin(2 * x) ** 2 * (alpha - sp.sin(y) ** 4) / eps
    assert sp.simplify(L_W - expected_LW) == 0
    print("[PASS] Part (a): Exact PDE cancellation, boundary identities, and Lyapunov formula verified.")


def verify_part_b() -> None:
    x, y, u, c = sp.symbols("x y u c", positive=True)
    iy = sp.integrate(sp.exp(-c * u**4), (u, -sp.oo, sp.oo))
    assert sp.simplify(iy - sp.gamma(sp.Rational(1, 4)) / (2 * c ** sp.Rational(1, 4))) == 0

    # 2. Exact x-integral: int_0^{2pi} |sin x|^(-1/2) dx = 2 B(1/4, 1/2) = 2 Gamma(1/4)^2 / sqrt(2 pi)
    b_val = sp.beta(sp.Rational(1, 4), sp.Rational(1, 2))
    euler_sub = {sp.gamma(sp.Rational(3, 4)): sp.pi / (sp.sin(sp.pi / 4) * sp.gamma(sp.Rational(1, 4)))}
    assert sp.simplify(b_val.rewrite(sp.gamma).subs(euler_sub) - sp.gamma(sp.Rational(1, 4)) ** 2 / sp.sqrt(2 * sp.pi)) == 0
    # Verify numerical agreement of 4 * int_0^{pi/2} sin(x)^(-1/2) dx with 2 * B(1/4, 1/2) to 50 digits
    x_num = sp.N(4 * sp.Integral(sp.sin(x) ** (-sp.Rational(1, 2)), (x, 0, sp.pi / 2)), 50)
    b_num = sp.N(2 * b_val, 50)
    assert abs(x_num - b_num) < sp.Float("1e-45")

    res_int = sp.integrate(sp.sin(y) ** 2, (y, 0, sp.pi))
    assert sp.simplify(res_int - sp.pi / 2) == 0

    Z_coef = 2 * sp.gamma(sp.Rational(1, 4)) * b_val
    lam1_coef = sp.simplify((32 / (sp.sqrt(sp.pi) * Z_coef)).rewrite(sp.gamma).subs(euler_sub))
    expected_coef = 16 * sp.sqrt(2) / sp.gamma(sp.Rational(1, 4)) ** 3
    assert sp.simplify(lam1_coef - expected_coef) == 0
    print(f"[PASS] Part (b): Z_coef = {float(sp.N(Z_coef)):.10f}, lam1_upper_coef = {float(sp.N(lam1_coef)):.10f}.")


def verify_part_c() -> None:
    x, y, eps = sp.symbols("x y eps", positive=True)
    L = sp.sin(x) ** 2 * sp.sin(y) ** 4
    Lx = sp.diff(L, x)
    Ly = sp.diff(L, y)

    assert sp.simplify(Lx / L - 2 * sp.cot(x)) == 0
    assert sp.simplify(Ly / L - 4 * sp.cot(y)) == 0

    f = sp.log(L)
    drift_logL = sp.simplify(
        -Lx * sp.diff(f, x) - Ly * sp.diff(f, y) + eps * L * (sp.diff(f, x, 2) + sp.diff(f, y, 2))
    )
    expected_drift = (
        -4 * eps * sp.sin(x) ** 2 * sp.sin(y) ** 2
        - 2 * eps * sp.sin(y) ** 4
        - 16 * sp.sin(x) ** 2 * sp.sin(y) ** 2 * sp.cos(y) ** 2
        - 4 * sp.cos(x) ** 2 * sp.sin(y) ** 4
    )
    assert sp.simplify(drift_logL - expected_drift) == 0

    qv_logL = sp.simplify(2 * eps * L * (sp.diff(f, x) ** 2 + sp.diff(f, y) ** 2))
    expected_qv = 8 * eps * (sp.cos(x) ** 2 * sp.sin(y) ** 4 + 4 * sp.sin(x) ** 2 * sp.sin(y) ** 2 * sp.cos(y) ** 2)
    assert sp.simplify(qv_logL - expected_qv) == 0

    Lu = sp.simplify(-2 * sp.cot(x) * sp.diff(sp.cos(x), x) + eps * sp.diff(sp.cos(x), x, 2))
    Lv = sp.simplify(-4 * sp.cot(y) * sp.diff(sp.cos(y), y) + eps * sp.diff(sp.cos(y), y, 2))
    assert sp.simplify(Lu - (2 - eps) * sp.cos(x)) == 0
    assert sp.simplify(Lv - (4 - eps) * sp.cos(y)) == 0

    s_star = sp.Rational(1, 2) * sp.log(1 / sp.cos(sp.pi / 4))
    assert sp.simplify(s_star - sp.Rational(1, 4) * sp.log(2)) == 0
    tau = sp.symbols("tau", real=True)
    ou_var = sp.integrate(2 * sp.exp(8 * (s_star - tau)), (tau, 0, s_star))
    assert sp.simplify(ou_var - sp.Rational(3, 4)) == 0
    print("[PASS] Part (c): Log-separability, cos-coordinate generators, and OU variance 3/4 verified.")


def main() -> None:
    verify_part_a()
    verify_part_b()
    verify_part_c()
    print("ALL MAIS-O75 SYMBOLIC CHECKS PASSED.")


if __name__ == "__main__":
    main()
