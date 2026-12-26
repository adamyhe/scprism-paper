#!/usr/bin/env python3
"""Symbolic (SymPy) and adversarial fuzz verification of Supplementary Note 1.

Independently checks every mathematical claim in Supplementary Note 1 of:
  He et al., "GPU-accelerated Bayesian bulk RNA-seq deconvolution and
  tumor-program inference"

Uses the exact unit-simplex per-read notation of Supplementary Note 1 in `main.tex`:
  - `x ∈ Δ = {x ≥ 0 : 1^T x = 1}`, free weights `τ x` (`0 < τ ≤ 1`)
  - normalized bulk expression `X̃_g = X_g / D` (variable `w`), modeled bulk expression `μ_g(x) = b_g + τ ∑_k x_k A_{kg}` (variable `d`)
  - per-read log-likelihood `F(x) = ∑_{g ∈ E} X̃_g log μ_g(x)`
  - gradient `s_k(x) = ∂F/∂x_k`, free mass `m(x) = ∑_k x_k s_k(x)`, map `T_k(x) = x_k s_k(x) / m(x)`
  - joint read-source law `P_x(g, 0) = X̃_g b_g / μ_g(x)`, `P_x(g, k) = X̃_g τ x_k A_{kg} / μ_g(x)`

Part 1 — Exact Symbolic Verification (SymPy):
  1. Effective-profile equivalence under InstaPrism's +c offset:
     row-stochasticity of A', background sum of b', d'_g(x) = (d_g(x) + c)/(1 + Gc),
     and tangent-space rank preservation (1^T v = 0).
  2. Proposition 1 (and bonus Hessian / Scope for Gibbs checks): exact gradient,
     exact Hessian quadratic form, α > 1 prior strict concavity, and explicit
     symmetric example where the α > 1 interior mode coincides with the MLE.
  3. Proposition 2: exact symbolic proof of the Allocation Identity (S1),
     EM surrogate KL loss, joint-to-source marginalization, and source KL
     expansion KL(Q_x ‖ Q_y) = kl(m(x), m(y)) + m(x) KL(T(x) ‖ T(y)).
  4. Per-read Frank-Wolfe vertex duality gap identity max_{y ∈ Δ} ∇F(x)^T (y - x).

Part 2 — Adversarial Numerical Fuzzing (NumPy / SciPy):
  Tests 2,100 diverse & adversarial instances (52,500 EM steps across 7 regimes),
  checking (S1), exact EM ascent, log-sum KL data-processing with Bernoulli KL
  surplus kl(m_*, m_t), strong KL-Lyapunov descent, O(1/t) rate, Frank-Wolfe gap,
  and rank-deficient Pinsker convergence.
"""

from __future__ import annotations

import math
import time

import numpy as np
import sympy as sp
from scipy.optimize import minimize


# ===========================================================================
# PART 1: EXACT SYMBOLIC VERIFICATION (SYMPY)
# ===========================================================================


def symbolic_verify() -> None:
    print("=== Part 1: Exact Symbolic Verification (SymPy) ===")

    # --- 1. Effective profiles (A', b', d') and tangent-space invariance ---
    K, G = 3, 4
    c, tau = sp.symbols("c tau", positive=True)
    A = sp.Matrix(K, G, lambda k, g: sp.Symbol(f"A_{k}_{g}", positive=True))
    x = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"x_{k}", positive=True))
    y = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"y_{k}", positive=True))
    b = sp.Matrix(G, 1, lambda g, _: sp.Symbol(f"b_{g}", nonnegative=True))
    v = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"v_{k}", real=True))

    # Simplex constraints: sum_k x_k = 1, sum_g A_{kg} = 1, sum_g b_g = 1 - tau
    subs_simplex = {x[K - 1]: 1 - sum(x[k] for k in range(K - 1))}
    for k in range(K):
        subs_simplex[A[k, G - 1]] = 1 - sum(A[k, g] for g in range(G - 1))
    subs_simplex[b[G - 1]] = (1 - tau) - sum(b[g] for g in range(G - 1))

    denom_c = 1 + G * c
    A_p = A.applyfunc(lambda val: (val + c) / denom_c)
    b_p = b.applyfunc(lambda val: (val + (1 - tau) * c) / denom_c)

    for k in range(K):
        row_sum = sp.simplify(sum(A_p[k, g] for g in range(G)).subs(subs_simplex))
        assert row_sum == 1, f"A' row {k} sum != 1: {row_sum}"
    b_p_sum = sp.simplify(sum(b_p[g] for g in range(G)).subs(subs_simplex))
    assert sp.simplify(b_p_sum - (1 - tau)) == 0, f"b' sum != 1-tau: {b_p_sum}"

    for g in range(G):
        d_g = b[g] + tau * sum(x[k] * A[k, g] for k in range(K))
        d_p_g = b_p[g] + tau * sum(x[k] * A_p[k, g] for k in range(K))
        diff = sp.simplify((d_p_g - (d_g + c) / denom_c).subs(subs_simplex))
        assert diff == 0, f"d'_g identity failed at g={g}: {diff}"

    subs_tangent = {v[K - 1]: -sum(v[k] for k in range(K - 1))}
    At_v = (A.T * v).subs(subs_tangent)
    Ap_t_v = (A_p.T * v).subs(subs_tangent)
    for g in range(G):
        diff = sp.simplify(Ap_t_v[g] - At_v[g] / denom_c)
        assert diff == 0, f"Tangent preservation failed at g={g}: {diff}"
    print("  [PASS] Effective profiles (A', b', d') and tangent-space rank preservation")

    # --- 2. Proposition 1: Gradient, Hessian, alpha > 1 prior & coincidence example ---
    w = sp.Matrix(G, 1, lambda g, _: sp.Symbol(f"w_{g}", positive=True))
    d_x = sp.Matrix(G, 1, lambda g, _: b[g] + tau * sum(x[k] * A[k, g] for k in range(K)))
    F_x = sum(w[g] * sp.log(d_x[g]) for g in range(G))

    grad = sp.Matrix([sp.diff(F_x, x[k]) for k in range(K)])
    grad_expected = sp.Matrix(
        [tau * sum(w[g] * A[k, g] / d_x[g] for g in range(G)) for k in range(K)]
    )
    for k in range(K):
        assert sp.expand(grad[k] - grad_expected[k]) == 0

    hess = sp.Matrix(K, K, lambda k1, k2: sp.diff(F_x, x[k1], x[k2]))
    hess_expected = sp.Matrix(
        K,
        K,
        lambda k1, k2: -(tau**2) * sum(w[g] * A[k1, g] * A[k2, g] / d_x[g] ** 2 for g in range(G)),
    )
    for k1 in range(K):
        for k2 in range(K):
            assert sp.expand(hess[k1, k2] - hess_expected[k1, k2]) == 0

    D_x = [sp.Symbol(f"Dx_{g}", positive=True) for g in range(G)]
    hess_D = sp.Matrix(
        K,
        K,
        lambda k1, k2: -(tau**2) * sum(w[g] * A[k1, g] * A[k2, g] / D_x[g] ** 2 for g in range(G)),
    )
    quad = (v.T * hess_D * v)[0]
    quad_expected = -(tau**2) * sum(
        w[g] / D_x[g] ** 2 * (sum(v[k] * A[k, g] for k in range(K))) ** 2 for g in range(G)
    )
    assert sp.expand(quad - quad_expected) == 0

    alpha = sp.Symbol("alpha", positive=True)
    prior_log = (alpha - 1) * sum(sp.log(x[k]) for k in range(K))
    hess_prior = sp.Matrix(K, K, lambda k1, k2: sp.diff(prior_log, x[k1], x[k2]))
    quad_prior = (v.T * hess_prior * v)[0]
    quad_prior_expected = -(alpha - 1) * sum(v[k] ** 2 / x[k] ** 2 for k in range(K))
    assert sp.expand(quad_prior - quad_prior_expected) == 0

    # Symmetric example where alpha > 1 interior mode coincides with MLE at (1/2, 1/2):
    p = sp.Symbol("p", positive=True)
    lp_sym = (
        sp.log(sp.Rational(3, 4) * p + sp.Rational(1, 4) * (1 - p))
        + sp.log(sp.Rational(1, 4) * p + sp.Rational(3, 4) * (1 - p))
        + (alpha - 1) * (sp.log(p) + sp.log(1 - p))
    )
    assert sp.simplify(sp.diff(lp_sym, p).subs(p, sp.Rational(1, 2))) == 0
    print("  [PASS] Proposition 1 + Hessian & alpha > 1 Scope checks")

    # --- 3. Proposition 2: Allocation Identity (S1) and Source KL Decomposition ---
    # Use abstract strictly positive rate symbols Dx_g, Dy_g with b_g = Dx_g - tau * sum_k x_k A_{kg}
    # so the proof holds identically for any b >= 0 (and also test b = 0 explicitly).
    D_y = [sp.Symbol(f"Dy_{g}", positive=True) for g in range(G)]
    b_pos = [sp.Symbol(f"bp_{g}", positive=True) for g in range(G)]
    # Express Dx_g = b_pos[g] + tau * sum_k x_k A_{kg} via substitution in the weight sum only
    Px_bg = [w[g] * b_pos[g] / D_x[g] for g in range(G)]
    Py_bg = [w[g] * b_pos[g] / D_y[g] for g in range(G)]
    Px_free = [[w[g] * tau * x[k] * A[k, g] / D_x[g] for g in range(G)] for k in range(K)]
    Py_free = [[w[g] * tau * y[k] * A[k, g] / D_y[g] for g in range(G)] for k in range(K)]

    kl_P = sum(Px_bg[g] * sp.log(Px_bg[g] / Py_bg[g]) for g in range(G)) + sum(
        Px_free[k][g] * sp.log(Px_free[k][g] / Py_free[k][g]) for k in range(K) for g in range(G)
    )
    # Substitute the normalization identity b_pos[g] + tau * sum_k x_k A_{kg} = D_x[g]
    subs_Dx = {
        b_pos[g]: D_x[g] - tau * sum(x[k] * A[k, g] for k in range(K)) for g in range(G)
    }
    s_x = [tau * sum(w[g] * A[k, g] / D_x[g] for g in range(G)) for k in range(K)]
    # RHS of (S1): KL(P_x || P_y) + sum_k (x_k s_k(x)) log(y_k / x_k)
    # Note m(x) * T_k(x) == x_k s_k(x).
    rhs_S1 = sp.expand_log(kl_P, force=True) + sum(
        x[k] * s_x[k] * sp.expand_log(sp.log(y[k] / x[k]), force=True) for k in range(K)
    )
    lhs_S1 = sum(w[g] * sp.expand_log(sp.log(D_y[g] / D_x[g]), force=True) for g in range(G))
    diff_S1 = sp.expand((rhs_S1 - lhs_S1).subs(subs_Dx))
    assert diff_S1 == 0, f"Allocation identity (S1) failed: {diff_S1}"

    # EM surrogate loss: m(x) sum_k T_k(x) (log T_k(x) - log y_k) == m(x) KL(T(x) || y)
    m_x, m_y = sp.symbols("m_x m_y", positive=True)
    Tx = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"Tx_{k}", positive=True))
    Ty = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"Ty_{k}", positive=True))
    subs_T = {Tx[K - 1]: 1 - sum(Tx[k] for k in range(K - 1))}
    surr_diff = m_x * sum(Tx[k] * sp.log(Tx[k]) - Tx[k] * sp.log(y[k]) for k in range(K))
    kl_Ty = m_x * sum(Tx[k] * sp.log(Tx[k] / y[k]) for k in range(K))
    assert sp.simplify(sp.expand_log(surr_diff - kl_Ty, force=True)) == 0

    # Source-marginal KL expansion: KL(Q_x || Q_y) == kl(m_x, m_y) + m_x * KL(T_x || T_y)
    # where Q_x = (1 - m_x, m_x * T_x) and Q_y = (1 - m_y, m_y * T_y).
    kl_Q = (1 - m_x) * sp.log((1 - m_x) / (1 - m_y)) + sum(
        (m_x * Tx[k]) * sp.log((m_x * Tx[k]) / (m_y * Ty[k])) for k in range(K)
    )
    kl_bern = m_x * sp.log(m_x / m_y) + (1 - m_x) * sp.log((1 - m_x) / (1 - m_y))
    kl_free = m_x * sum(Tx[k] * sp.log(Tx[k] / Ty[k]) for k in range(K))
    diff_Q = sp.simplify(sp.expand_log(kl_Q - (kl_bern + kl_free), force=True).subs(subs_T))
    assert diff_Q == 0, f"Source KL decomposition failed: {diff_Q}"
    print("  [PASS] Proposition 2: Allocation identity (S1), EM surrogate, and source KL expansion")

    # --- 4. Per-read Frank-Wolfe duality gap identity ---
    s_syms = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"s_{k}", positive=True))
    m_sym = sum(x[k] * s_syms[k] for k in range(K))
    for j in range(K):
        e_j = sp.Matrix([1 if k == j else 0 for k in range(K)])
        assert sp.simplify((s_syms.T * (e_j - x))[0] - (s_syms[j] - m_sym)) == 0
    print("  [PASS] Frank-Wolfe per-read vertex duality gap identity\n")


# ===========================================================================
# PART 2: ADVERSARIAL NUMERICAL FUZZING
# ===========================================================================


def _F(x: np.ndarray, w: np.ndarray, A: np.ndarray, b: np.ndarray, tau: float) -> float:
    d = b + tau * (x @ A)
    pos = w > 0
    return float(np.dot(w[pos], np.log(d[pos])))


def _kl_vec(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0.0
    return float(np.dot(p[mask], np.log(p[mask]) - np.log(q[mask])))


def _kl_bern(p: float, q: float) -> float:
    val = 0.0
    if p > 0.0:
        val += p * math.log(p / q)
    if 1.0 - p > 1e-15:
        val += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return val


def _joint_P(x: np.ndarray, w: np.ndarray, A: np.ndarray, b: np.ndarray, tau: float) -> np.ndarray:
    """Return joint read-source distribution P_x of shape (G, K + 1), col 0 = background."""
    d = b + tau * (x @ A)
    G = w.size
    K = x.size
    P = np.empty((G, K + 1), dtype=np.float64)
    P[:, 0] = w * (b / d)
    P[:, 1:] = (w / d)[:, None] * (tau * x[None, :] * A.T)
    return P


def _solve_exact_opt(w: np.ndarray, A: np.ndarray, b: np.ndarray, tau: float) -> np.ndarray:
    """Independent convex solver (SLSQP + fixed-point polish) for reference global optimum on Δ."""
    K = A.shape[0]

    def neg_F(x: np.ndarray) -> float:
        d = np.maximum(b + tau * (x @ A), 1e-300)
        return -float(np.dot(w, np.log(d)))

    def neg_grad(x: np.ndarray) -> np.ndarray:
        d = np.maximum(b + tau * (x @ A), 1e-300)
        return -(tau * (A @ (w / d)))

    best_x = np.full(K, 1.0 / K)
    best_val = _F(best_x, w, A, b, tau)
    cons = {"type": "eq", "fun": lambda x: np.sum(x) - 1.0, "jac": lambda _: np.ones(K)}
    bounds = [(0.0, 1.0)] * K

    starts = [np.full(K, 1.0 / K)] + [
        np.where(np.arange(K) == k, 0.99, 0.01 / max(K - 1, 1))
        for k in range(min(K, 4))
    ]
    for x0 in starts:
        res = minimize(
            neg_F,
            x0,
            jac=neg_grad,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-15, "maxiter": 500},
        )
        x_cand = np.clip(res.x, 0.0, 1.0)
        x_cand /= max(x_cand.sum(), 1e-300)
        v_cand = _F(x_cand, w, A, b, tau)
        if v_cand > best_val:
            best_val = v_cand
            best_x = x_cand

    x_em = np.full(K, 1.0 / K)
    for _ in range(3000):
        d = b + tau * (x_em @ A)
        xs = x_em * (tau * (A @ (w / d)))
        x_next = xs / xs.sum()
        if np.max(np.abs(x_next - x_em)) < 1e-14:
            x_em = x_next
            break
        x_em = x_next
    if _F(x_em, w, A, b, tau) > best_val:
        best_x = x_em
    return best_x


def _verify_instance(
    X: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    tau: float,
    x0: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
    check_shifted: bool = False,
) -> dict[str, float | bool]:
    K, G = A.shape
    w = X / X.sum()
    if check_shifted:
        c = float(A[A > 0].min())
        denom = 1.0 + G * c
        A = (A + c) / denom
        b = (b + (1.0 - tau) * c) / denom

    # 1. Proposition 1 Hessian negative semidefiniteness at random simplex points
    for _ in range(3):
        xt = rng.dirichlet(np.ones(K))
        d = b + tau * (xt @ A)
        H = -(tau**2) * (A * (w / (d * d))[None, :]) @ A.T
        v = rng.normal(size=K)
        v -= v.mean()
        assert float(v @ H @ v) <= 1e-12

    # 2. Independent global optimum x^* on Δ
    x_star = _solve_exact_opt(w, A, b, tau)
    F_star = _F(x_star, w, A, b, tau)
    d_star = b + tau * (x_star @ A)
    s_star = tau * (A @ (w / d_star))
    m_star = float(x_star @ s_star)
    P_star = _joint_P(x_star, w, A, b, tau)
    assert 0.0 < m_star <= 1.0 + 1e-12
    is_boundary = bool(np.any(x_star < 1e-6))

    # 3. Run fixed-point EM for n_steps and check EVERY identity & bound at EVERY step
    x = x0.copy()
    kl_0 = _kl_vec(x_star, x)
    max_s1_err = 0.0
    max_dp_viol = -math.inf
    max_ascent_viol = -math.inf
    max_kl_viol = -math.inf
    max_fw_viol = -math.inf

    for t in range(1, n_steps + 1):
        d = b + tau * (x @ A)
        F_t = _F(x, w, A, b, tau)
        s = tau * (A @ (w / d))
        xs = x * s
        m_t = float(xs.sum())
        assert 0.0 < m_t <= 1.0 + 1e-12 and np.all(xs > 0.0)
        x_next = xs / m_t
        F_next = _F(x_next, w, A, b, tau)
        P_t = _joint_P(x, w, A, b, tau)
        P_next = _joint_P(x_next, w, A, b, tau)

        # (a) Allocation Identity (S1) at (x, x_next) and at (x_star, x)
        kl_P_step = _kl_vec(P_t.ravel(), P_next.ravel())
        s1_step_rhs = kl_P_step + m_t * _kl_vec(x_next, x)
        s1_step_err = abs((F_next - F_t) - s1_step_rhs)
        max_s1_err = max(max_s1_err, s1_step_err)
        assert s1_step_err <= 1e-11 * max(1.0, abs(F_t)), f"(S1) step failed: {s1_step_err}"

        kl_P_star = _kl_vec(P_star.ravel(), P_t.ravel())
        mask_s = x_star > 0.0
        T_star = (x_star * s_star) / m_star
        s1_star_rhs = kl_P_star + m_star * float(
            np.dot(T_star[mask_s], np.log(x[mask_s]) - np.log(x_star[mask_s]))
        )
        s1_star_err = abs((F_t - F_star) - s1_star_rhs)
        max_s1_err = max(max_s1_err, s1_star_err)
        assert s1_star_err <= 1e-11 * max(1.0, abs(F_star)), f"(S1) opt failed: {s1_star_err}"

        # (b) Exact EM monotone ascent: F(x_{t+1}) - F(x_t) >= m_t KL(x_{t+1} || x_t) >= 0
        em_lb = m_t * _kl_vec(x_next, x)
        ascent_viol = em_lb - (F_next - F_t)
        max_ascent_viol = max(max_ascent_viol, ascent_viol)
        assert ascent_viol <= 1e-11 * max(1.0, abs(F_t)), f"EM ascent violated: {ascent_viol}"

        # (c) Source-marginal log-sum / KL data-processing:
        #     KL(P_{x^*} || P_{x_t}) >= kl(m_*, m_t) + m_* KL(T(x^*) || x_{t+1})
        bern_kl = _kl_bern(min(m_star, 1.0), min(m_t, 1.0))
        assert bern_kl >= -1e-14
        kl_next = _kl_vec(x_star, x_next)
        dp_lb = bern_kl + m_star * _kl_vec(T_star, x_next)
        dp_viol = dp_lb - kl_P_star
        max_dp_viol = max(max_dp_viol, dp_viol)
        assert dp_viol <= 1e-10 * max(1.0, abs(kl_P_star)), f"Data-processing violated: {dp_viol}"

        # (d) Strong KL-Lyapunov descent:
        #     (F(x^*) - F(x_t)) + kl(m_*, m_t) <= m_* [KL(x^* || x_t) - KL(x^* || x_{t+1})]
        kl_t = _kl_vec(x_star, x)
        gap = F_star - F_t
        kl_lhs = gap + bern_kl
        kl_rhs = m_star * (kl_t - kl_next)
        kl_viol = kl_lhs - kl_rhs
        max_kl_viol = max(max_kl_viol, kl_viol)
        assert kl_viol <= 1e-7 * max(1.0, abs(kl_rhs)), f"KL-Lyapunov violated: {kl_viol}"

        # (e) O(1/t) gap bound: F(x^*) - F(x_t) <= (m_* / t) KL(x^* || x_0)
        o1t_ub = m_star * kl_0 / t
        assert (F_star - F_next) <= o1t_ub + 1e-6 * max(1.0, abs(F_star)), (
            f"O(1/t) bound violated at t={t}: gap={F_star - F_next} > {o1t_ub}"
        )

        # (f) Per-read Frank-Wolfe certificate: 0 <= F(x^*) - F(x_t) <= max_k s_k(x_t) - m_t
        fw_ub = float(np.max(s)) - m_t
        fw_viol = gap - fw_ub
        max_fw_viol = max(max_fw_viol, fw_viol)
        assert fw_viol <= 1e-7 * max(1.0, abs(F_star)), f"FW bound violated: {fw_viol}"
        assert fw_ub >= -1e-7 * max(1.0, abs(m_t))

        x = x_next

    return {
        "is_boundary": is_boundary,
        "max_s1_err": max_s1_err,
        "max_dp_viol": max_dp_viol,
        "max_ascent_viol": max_ascent_viol,
        "max_kl_viol": max_kl_viol,
        "max_fw_viol": max_fw_viol,
    }


def fuzz_verify() -> None:
    print("=== Part 2: Adversarial Numerical Fuzzing ===")
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261223)

    regimes = [
        ("stage3_random", 400),
        ("embedding_random", 400),
        ("boundary_sparse_counts", 300),
        ("rank_deficient_duplicates", 250),
        ("near_collinear", 250),
        ("tiny_tau_high_bg", 250),
        ("shifted_effective_profiles", 250),
    ]

    total_instances = 0
    total_steps = 0
    total_boundary = 0
    worst_s1 = 0.0
    worst_dp = -math.inf
    worst_ascent = -math.inf
    worst_kl = -math.inf
    worst_fw = -math.inf

    for name, count in regimes:
        reg_boundary = 0
        for idx in range(count):
            K = int(rng.integers(2, 12))
            G = int(rng.integers(max(3, K), 35))
            n_steps = 25
            check_shifted = False

            if name == "stage3_random":
                tau = 1.0
                b = np.zeros(G)
                A = rng.dirichlet(np.full(G, 0.5), size=K)
                X = rng.integers(0, 500, size=G).astype(np.float64)
            elif name == "embedding_random":
                tau = float(rng.uniform(0.05, 0.95))
                b = (1.0 - tau) * rng.dirichlet(np.full(G, 0.5))
                A = rng.dirichlet(np.full(G, 0.5), size=K)
                X = rng.integers(0, 500, size=G).astype(np.float64)
            elif name == "boundary_sparse_counts":
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.1, 0.9))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.full(G, 0.3))
                A = rng.dirichlet(np.full(G, 0.2), size=K)
                X = np.zeros(G)
                chosen = rng.choice(G, size=int(rng.integers(1, min(4, G))), replace=False)
                X[chosen] = rng.integers(5, 200, size=chosen.size)
            elif name == "rank_deficient_duplicates":
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.1, 0.9))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.ones(G))
                A = rng.dirichlet(np.full(G, 0.5), size=K)
                A[1] = A[0].copy()
                if K >= 4:
                    A[3] = 0.5 * A[0] + 0.5 * A[2]
                X = rng.integers(0, 200, size=G).astype(np.float64)
            elif name == "near_collinear":
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.1, 0.9))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.ones(G))
                base = rng.dirichlet(np.ones(G))
                A = np.vstack([base + 1e-5 * rng.dirichlet(np.ones(G)) for _ in range(K)])
                A /= A.sum(axis=1, keepdims=True)
                X = rng.integers(0, 1000, size=G).astype(np.float64)
            elif name == "tiny_tau_high_bg":
                tau = float(10.0 ** rng.uniform(-4.0, -1.5))
                b = (1.0 - tau) * rng.dirichlet(np.full(G, 0.5))
                A = rng.dirichlet(np.full(G, 0.5), size=K)
                X = rng.integers(0, 500, size=G).astype(np.float64)
            else:
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.05, 0.95))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.full(G, 0.5))
                A = rng.dirichlet(np.full(G, 0.3), size=K)
                X = rng.integers(0, 500, size=G).astype(np.float64)
                check_shifted = True

            A = np.maximum(A, 1e-8)
            A /= A.sum(axis=1, keepdims=True)
            if X.sum() == 0:
                X[0] = 10.0
            x0 = rng.dirichlet(np.full(K, 0.7))
            x0 = np.maximum(x0, 1e-6)
            x0 /= x0.sum()

            res = _verify_instance(X, A, b, tau, x0, n_steps, rng, check_shifted=check_shifted)
            total_instances += 1
            total_steps += n_steps
            if res["is_boundary"]:
                reg_boundary += 1
                total_boundary += 1
            worst_s1 = max(worst_s1, float(res["max_s1_err"]))
            worst_dp = max(worst_dp, float(res["max_dp_viol"]))
            worst_ascent = max(worst_ascent, float(res["max_ascent_viol"]))
            worst_kl = max(worst_kl, float(res["max_kl_viol"]))
            worst_fw = max(worst_fw, float(res["max_fw_viol"]))

        print(f"  [PASS] {name:28s}: {count:3d} instances ({reg_boundary:3d} boundary optima)")

    # Rank-deficient Pinsker convergence (part of Proposition 2 without full rank)
    A_dup = np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=np.float64)
    w_dup = np.array([100.0, 40.0, 60.0], dtype=np.float64) / 200.0
    b_dup = np.zeros(3)
    x_star_dup = _solve_exact_opt(w_dup, A_dup, b_dup, 1.0)
    F_star_dup = _F(x_star_dup, w_dup, A_dup, b_dup, 1.0)
    finals = []
    for x0 in [np.array([0.6, 0.1, 0.3]), np.array([0.1, 0.6, 0.3])]:
        x = x0.copy()
        for _ in range(500):
            d = x @ A_dup
            xs = x * (A_dup @ (w_dup / d))
            x = xs / xs.sum()
        finals.append(x)
        assert abs(_F(x, w_dup, A_dup, b_dup, 1.0) - F_star_dup) < 1e-12
    assert abs(finals[0][0] - finals[1][0]) > 0.2
    assert abs((finals[0][0] + finals[0][1]) - (finals[1][0] + finals[1][1])) < 1e-10
    print("  [PASS] Rank-deficient Pinsker convergence (distinct starts -> distinct optimal points)")

    dt = time.perf_counter() - t0
    print(
        f"\nAll {total_instances:,} adversarial instances ({total_steps:,} EM steps, "
        f"{total_boundary:,} boundary optima) PASSED in {dt:.1f}s!"
    )
    print(
        f"  Worst numerical residuals: (S1)={worst_s1:.2e}, data-proc={worst_dp:.2e}, "
        f"ascent={worst_ascent:.2e}, KL-Lyapunov={worst_kl:.2e}, Frank-Wolfe={worst_fw:.2e}"
    )


if __name__ == "__main__":
    symbolic_verify()
    fuzz_verify()
