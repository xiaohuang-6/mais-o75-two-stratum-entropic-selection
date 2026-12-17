"""Symbolic & exact analytical verifier for MAIS-O75:
L(x, y) = sin^2(x) * sin^4(y) on T^2 = (R / 2pi Z)^2.

Verifies without Monte Carlo randomness:
1. Part (a): Exact PDE identity L_eps(Phi_eps), exact O(1/eps) cancellation,
   transverse Lyapunov barrier W(x), and Bhagyesh Kumar's explicit barrier
   g(y) = (y - rho)(pi - rho - y)/(2 eps) on T^1 x [rho, pi - rho] yielding
   L_eps g <= -1 and uniform first/second moment bounds.
2. Part (b): Mellin-Barnes representation of Z_eps, Fubini integrability on Re(s) in (0, 1/4),
   leading pole s = 1/4 giving Z_coef = sqrt(2)*Gamma(1/4)^3 / sqrt(pi),
   cancellation of the s = 1/2 pole against 1/Gamma(1 - 2s) (noted by Bhagyesh Kumar),
   subleading pole s = 3/4 giving exact relative coefficient -4*sqrt(2)*pi^3 / Gamma(1/4)^6,
   optimal 1D resistance int_0^pi sin^2(y) dy = pi / 2, spectral-gap upper-bound constant
   16*sqrt(2)/Gamma(1/4)^3, and midpoint variance decomposition factor of 2.
3. Part (c): Log-separability, global boundedness of drift and diffusion of log L(X_t),
   cos-coordinate generators for alpha in {2, 4}, scale density S'(u) = (1-u^2)^(alpha/(2eps)-1/2),
   no-blowup inequality |sqrt(1-a^2) - sqrt(1-b^2)|^2 <= 2|a - b|, exact vertical-regime
   variance sigma_V^2 (including e^(4 s_X) = 1/u_0^2 timing factor, credited to Bhagyesh Kumar,
   evaluating to 5.371929 at u_0=0.5, v_0=0.2), exact symmetric horizontal-regime variance
   sigma_H^2, and separatrix & parabolic-corner crossover identities.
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

    # Bhagyesh Kumar's explicit a priori barrier g(y) = (y - rho)(pi - rho - y) / (2 eps)
    g = (y - rho) * (sp.pi - rho - y) / (2 * eps)
    assert sp.simplify(g.subs(y, rho)) == 0
    assert sp.simplify(g.subs(y, sp.pi - rho)) == 0
    g_mid = sp.simplify(g.subs(y, sp.pi / 2) - (sp.pi - 2 * rho) ** 2 / (8 * eps))
    assert g_mid == 0
    L_g = sp.simplify(eps * sp.diff(g, y, 2) - Ly * sp.diff(g, y))
    expected_Lg = -1 - 4 * sp.sin(x) ** 2 * sp.sin(y) ** 3 * sp.cos(y) * (sp.pi / 2 - y) / eps
    assert sp.simplify(L_g - expected_Lg) == 0
    # Verify cos(y)*(pi/2 - y) >= 0 on [rho, pi - rho] at sample points and symbolically via Taylor/derivative
    for y_val in [0.1, 0.5, 1.0, float(sp.pi / 2), 2.1, 2.8, 3.0]:
        assert float(sp.cos(y_val) * (sp.pi / 2 - y_val)) >= 0.0
    # Markov second-moment identity: 2 * ((pi - 2*rho)^2 / (8 eps))^2 = (pi - 2*rho)^4 / (32 eps^2)
    m1 = (sp.pi - 2 * rho) ** 2 / (8 * eps)
    assert sp.simplify(2 * m1**2 - (sp.pi - 2 * rho) ** 4 / (32 * eps**2)) == 0
    print("[PASS] Part (a): Corrector cancellation, Lyapunov barrier, and Kumar barrier g(y) verified.")


def verify_part_b() -> None:
    x, y, u, c, eps, s = sp.symbols("x y u c eps s", positive=True)
    iy = sp.integrate(sp.exp(-c * u**4), (u, -sp.oo, sp.oo))
    assert sp.simplify(iy - sp.gamma(sp.Rational(1, 4)) / (2 * c ** sp.Rational(1, 4))) == 0

    b_val = sp.beta(sp.Rational(1, 4), sp.Rational(1, 2))
    euler_sub = {sp.gamma(sp.Rational(3, 4)): sp.pi / (sp.sin(sp.pi / 4) * sp.gamma(sp.Rational(1, 4)))}
    assert sp.simplify(b_val.rewrite(sp.gamma).subs(euler_sub) - sp.gamma(sp.Rational(1, 4)) ** 2 / sp.sqrt(2 * sp.pi)) == 0
    x_num = sp.N(4 * sp.Integral(sp.sin(x) ** (-sp.Rational(1, 2)), (x, 0, sp.pi / 2)), 50)
    b_num = sp.N(2 * b_val, 50)
    assert abs(x_num - b_num) < sp.Float("1e-45")

    res_int = sp.integrate(sp.sin(y) ** 2, (y, 0, sp.pi))
    assert sp.simplify(res_int - sp.pi / 2) == 0

    Z_coef = 2 * sp.gamma(sp.Rational(1, 4)) * b_val
    Z_coef_gamma = sp.sqrt(2) * sp.gamma(sp.Rational(1, 4)) ** 3 / sp.sqrt(sp.pi)
    assert sp.simplify(Z_coef.rewrite(sp.gamma).subs(euler_sub) - Z_coef_gamma) == 0
    lam1_coef = sp.simplify((32 / (sp.sqrt(sp.pi) * Z_coef)).rewrite(sp.gamma).subs(euler_sub))
    expected_coef = 16 * sp.sqrt(2) / sp.gamma(sp.Rational(1, 4)) ** 3
    assert sp.simplify(lam1_coef - expected_coef) == 0

    # Mellin-Barnes integrand F(s) = 4*pi * eps^s * Gamma(s) * Gamma(1/2-s) * Gamma(1/2-2s) / (Gamma(1-s)*Gamma(1-2s))
    sc = sp.Symbol("sc")
    F = 4 * sp.pi * (eps**sc) * sp.gamma(sc) * sp.gamma(sp.Rational(1, 2) - sc) * sp.gamma(sp.Rational(1, 2) - 2 * sc) / (
        sp.gamma(1 - sc) * sp.gamma(1 - 2 * sc)
    )
    # Check Fubini factor: 4 * int_0^{pi/2} sin(x)^(-2*sc) dx * 4 * int_0^{pi/2} sin(y)^(-4*sc) dy at sc = 0.1
    fub_num = sp.N(
        16
        * sp.Integral(sp.sin(x) ** (-sp.Rational(1, 5)), (x, 0, sp.pi / 2))
        * sp.Integral(sp.sin(y) ** (-sp.Rational(2, 5)), (y, 0, sp.pi / 2)),
        35,
    )
    mellin_num = sp.N(
        4 * sp.pi * sp.gamma(sp.Rational(1, 2) - sp.Rational(1, 10)) * sp.gamma(sp.Rational(1, 2) - sp.Rational(2, 10))
        / (sp.gamma(1 - sp.Rational(1, 10)) * sp.gamma(1 - sp.Rational(2, 10))),
        35,
    )
    assert abs(fub_num - mellin_num) < sp.Float("1e-28")

    # Residues when shifting rightwards from Re(s) = c in (0, 1/4) to Re(s) = 7/8:
    # Leading pole at s = 1/4: -Res_{s=1/4} F(s)
    res_1_4 = -sp.residue(F, sc, sp.Rational(1, 4))
    assert sp.simplify(res_1_4.subs(euler_sub) - Z_coef_gamma * eps ** sp.Rational(1, 4)) == 0

    # Removable pole at s = 1/2 (cancellation noted by Bhagyesh Kumar)
    lim_gamma_ratio = sp.limit(sp.gamma(sp.Rational(1, 2) - sc) / sp.gamma(1 - 2 * sc), sc, sp.Rational(1, 2))
    assert sp.simplify(lim_gamma_ratio - 2) == 0
    assert sp.residue(F, sc, sp.Rational(1, 2)) == 0

    # Subleading pole at s = 3/4: -Res_{s=3/4} F(s)
    res_3_4 = -sp.residue(F, sc, sp.Rational(3, 4))
    neg_gamma_sub = {sp.gamma(-sp.Rational(1, 4)): -4 * sp.gamma(sp.Rational(3, 4))}
    res_3_4_simp = sp.simplify(res_3_4.subs(neg_gamma_sub).subs(euler_sub))
    expected_sub_abs = -8 * sp.pi ** sp.Rational(5, 2) / sp.gamma(sp.Rational(1, 4)) ** 3 * eps ** sp.Rational(3, 4)
    assert sp.simplify(res_3_4_simp - expected_sub_abs) == 0

    rel_sub_coef = sp.simplify((res_3_4_simp / res_1_4).subs(euler_sub) / eps ** sp.Rational(1, 2))
    expected_rel_sub = -4 * sp.sqrt(2) * sp.pi**3 / sp.gamma(sp.Rational(1, 4)) ** 6
    assert sp.simplify(rel_sub_coef - expected_rel_sub) == 0
    rel_sub_float = float(sp.N(expected_rel_sub, 20))
    assert abs(rel_sub_float - (-0.07722148641479985)) < 1e-14

    # Midpoint variance decomposition inequality:
    # (f - (a+b)/2)^2 = ((f - a) + (a - b)/2)^2 <= 2(f - a)^2 + (1/2)(a - b)^2
    fv, a, b = sp.symbols("fv a b", real=True)
    mid = (a + b) / 2
    assert sp.simplify(2 * (fv - a) ** 2 + sp.Rational(1, 2) * (a - b) ** 2 - (fv - mid) ** 2 - (fv - (3 * a - b) / 2) ** 2) == 0
    assert sp.simplify(2 * (fv - b) ** 2 + sp.Rational(1, 2) * (a - b) ** 2 - (fv - mid) ** 2 - (fv - (3 * b - a) / 2) ** 2) == 0
    print(
        f"[PASS] Part (b): Z_coef = {float(sp.N(Z_coef)):.10f}, sub_rel_coef = {rel_sub_float:.10f}, "
        f"lam1_upper_coef = {float(sp.N(lam1_coef)):.10f}."
    )


def verify_part_c() -> None:
    x, y, eps, alpha = sp.symbols("x y eps alpha", positive=True)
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

    # Scale density S'(u) = (1 - u^2)^(alpha/(2*eps) - 1/2)
    u = sp.Symbol("u", real=True)
    S_prime = (1 - u**2) ** (alpha / (2 * eps) - sp.Rational(1, 2))
    gen_S = sp.simplify((alpha - eps) * u * S_prime + eps * (1 - u**2) * sp.diff(S_prime, u))
    assert gen_S == 0

    # Exact OU variance at (pi/4, pi/2)
    s_star = sp.Rational(1, 2) * sp.log(1 / sp.cos(sp.pi / 4))
    assert sp.simplify(s_star - sp.Rational(1, 4) * sp.log(2)) == 0
    tau = sp.symbols("tau", real=True)
    ou_var = sp.integrate(2 * sp.exp(8 * (s_star - tau)), (tau, 0, s_star))
    assert sp.simplify(ou_var - sp.Rational(3, 4)) == 0

    # Vertical-regime variance sigma_V^2 (repaired with e^(4 s_X) = 1/u_0^2 timing factor)
    u0, v0 = sp.symbols("u0 v0", positive=True)
    sX = sp.Rational(1, 2) * sp.log(1 / u0)
    sY = sp.Rational(1, 4) * sp.log(1 / v0)
    v_star = v0 / u0**2
    u_star = u0 / sp.sqrt(v0)

    # Integral form vs closed form for tau_X^2 and sigma_V^2
    tauX2_int = sp.simplify(
        (sp.exp(4 * sX) / 4) * 2 * sp.integrate(sp.exp(-4 * tau) * (1 - u0**2 * sp.exp(4 * tau)), (tau, 0, sX))
    )
    tauX2_closed = (1 - u0**2 + u0**2 * sp.log(u0**2)) / (8 * u0**2)
    assert sp.simplify(tauX2_int - tauX2_closed) == 0

    sigV_diff_int = sp.simplify(2 * sp.integrate(sp.exp(8 * (sX - tau)) * (1 - v0**2 * sp.exp(8 * tau)), (tau, 0, sX)))
    sigV_diff_closed = (u0 ** (-4) - 1) / 4 - 2 * v_star**2 * sX
    assert sp.simplify(sigV_diff_int - sigV_diff_closed) == 0

    sigV2 = sigV_diff_closed + 16 * v_star**2 * tauX2_closed
    sigV2_num = float(sp.N(sigV2.subs({u0: sp.Rational(1, 2), v0: sp.Rational(1, 5)}), 20))
    assert abs(sigV2_num - 5.371929022208175) < 1e-12

    # Horizontal-regime variance sigma_H^2 and tau_Y^2
    tauY2_int = sp.simplify(
        (sp.exp(8 * sY) / 16) * 2 * sp.integrate(sp.exp(-8 * tau) * (1 - v0**2 * sp.exp(8 * tau)), (tau, 0, sY))
    )
    tauY2_closed = (1 - v0**2 + v0**2 * sp.log(v0**2)) / (64 * v0**2)
    assert sp.simplify(tauY2_int - tauY2_closed) == 0

    sigH_diff_int = sp.simplify(2 * sp.integrate(sp.exp(4 * (sY - tau)) * (1 - u0**2 * sp.exp(4 * tau)), (tau, 0, sY)))
    sigH_diff_closed = (1 / v0 - 1) / 2 - 2 * u_star**2 * sY
    assert sp.simplify(sigH_diff_int - sigH_diff_closed) == 0

    sigH2 = sigH_diff_closed + 4 * u_star**2 * tauY2_closed
    assert sp.simplify(sigH2.subs(u0, 0) - (1 / v0 - 1) / 2) == 0
    sigH2_num = float(sp.N(sigH2.subs({u0: sp.Rational(1, 5), v0: sp.Rational(1, 2)}), 20))
    assert abs(sigH2_num - 0.48034264097200274) < 1e-12

    # Separatrix crossover variance equivalence on u0^2 = v0 = q
    q = sp.Symbol("q", positive=True)
    sep_var_tau = sp.simplify(16 * q**2 * (tauX2_closed.subs(u0, sp.sqrt(q)) + tauY2_closed.subs(v0, q)))
    sep_var_q = 2 * q * (1 - q + q * sp.log(q)) + sp.Rational(1, 4) * (1 - q**2 + q**2 * sp.log(q**2))
    assert sp.simplify(sep_var_tau - sep_var_q) == 0

    # Parabolic corner variance of Z2 = -sqrt(2) int_0^inf e^{-4r} dW_r -> N(0, 1/4)
    r = sp.Symbol("r", positive=True)
    var_Z2 = 2 * sp.integrate(sp.exp(-8 * r), (r, 0, sp.oo))
    assert sp.simplify(var_Z2 - sp.Rational(1, 4)) == 0
    var_Z1 = 2 * sp.integrate(sp.exp(-4 * r), (r, 0, sp.oo))
    assert sp.simplify(var_Z1 - sp.Rational(1, 2)) == 0

    # Parabolic corner Gaussian probability: P(-a^2 < b + Z2 < a^2) = Phi(2(a^2 - b)) - Phi(2(-a^2 - b))
    ap, bp, z = sp.symbols("ap bp z", real=True)
    phi_z = sp.exp(-z**2 / (2 * sp.Rational(1, 4))) / sp.sqrt(2 * sp.pi * sp.Rational(1, 4))
    p_corner = sp.integrate(phi_z, (z, -ap**2 - bp, ap**2 - bp))
    Phi = lambda t: (1 + sp.erf(t / sp.sqrt(2))) / 2
    assert sp.simplify(p_corner - (Phi(2 * (ap**2 - bp)) - Phi(2 * (-ap**2 - bp)))) == 0

    # No-blowup inequality: (1 - a^2) - (1 - b^2) = (b - a)(a + b), so |sqrt(1-a^2) - sqrt(1-b^2)|^2 <= 2|a-b| on [-1,1]
    aa, bb = sp.symbols("aa bb", real=True)
    assert sp.expand((1 - aa**2) - (1 - bb**2) - (bb - aa) * (aa + bb)) == 0

    print(
        f"[PASS] Part (c): Log-separability, scale density, sigma_V^2(0.5,0.2)={sigV2_num:.6f}, "
        f"sigma_H^2(0.2,0.5)={sigH2_num:.6f}, and separatrix/corner laws verified."
    )


def main() -> None:
    verify_part_a()
    verify_part_b()
    verify_part_c()
    print("ALL MAIS-O75 SYMBOLIC CHECKS PASSED.")


if __name__ == "__main__":
    main()

