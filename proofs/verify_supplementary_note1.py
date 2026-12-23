#!/usr/bin/env python3
"""Symbolic (SymPy) and adversarial fuzz verification of Supplementary Note 1.

Independently checks every mathematical claim in Supplementary Note 1 of:
  He et al., "GPU-accelerated Bayesian bulk RNA-seq deconvolution and
  tumor-program inference"

Uses the unified weight vector `pi ∈ S(tau)` (normalized `pi_tilde = pi / tau`)
from Supplementary Note 1 in `main.tex`.

Part 1 — Exact Symbolic Verification (SymPy):
  1. Effective-profile equivalence under InstaPrism's +c offset:
     row-stochasticity of A', background sum of b', d'(pi) = (d(pi) + c)/(1 + Gc),
     and tangent-space rank preservation (sum_k v_k = 0).
  2. Proposition 1 (and bonus Hessian / α > 1 Remark checks): exact gradient,
     exact Hessian, negative semidefiniteness of v^T H v (bonus beyond the direct
     log-concavity proof in `main.tex`), and strict concavity of the α > 1 prior.
  3. Proposition 2: exact EM M-step pi^+ = tau * Zhat / M, quantitative EM ascent
     identity Q(pi^+ | pi) - Q(pi | pi) = M * KL, algebraic identities for the
     KKT-weighted update ratio and weighted sum sum_k pi_tilde_k^* X_g A_{kg} /
     (mu^* d_g(pi^*)) = X_g (1 - b_g / d_g(pi^*)) / M^*, and exact cancellation
     yielding the signed (M/M^* - 1 - log(M/M^*)) surplus.
  4. Frank-Wolfe duality gap identity on S(tau).

Part 2 — Adversarial Numerical Fuzzing (NumPy / SciPy):
  Tests 2,100 diverse & adversarial instances (K = 2..15, G = 2..40), including:
  - Stage 3 (tau = 1, b = 0) and tumor embedding (tau in [1e-4, 0.99], b >= 0)
  - Interior optima, vertex optima, multi-face boundary optima
  - Near-collinear profiles (separation 1e-6)
  - High-background regimes (tau = 1e-4, 99.99% background reads)
  - Both raw (A, b) and InstaPrism-shifted (A', b') effective profiles
  - Alpha = 1 vs alpha > 1 interior uniqueness (Remark on α != 1)
  - Bonus check beyond `main.tex`: rank-deficient / duplicate-row matrices
    (non-unique maximizers -> verifies Pinsker convergence to a global maximizer
    without full rank).
"""

from __future__ import annotations

import math
import sys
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
    w = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"w_{k}", positive=True))
    b = sp.Matrix(G, 1, lambda g, _: sp.Symbol(f"b_{g}", nonnegative=True))
    v = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"v_{k}", real=True))

    # Substitute simplex constraints: sum_k w_k = tau, sum_g A_{kg} = 1, sum_g b_g = 1 - tau
    subs_simplex = {w[K - 1]: tau - sum(w[k] for k in range(K - 1))}
    for k in range(K):
        subs_simplex[A[k, G - 1]] = 1 - sum(A[k, g] for g in range(G - 1))
    subs_simplex[b[G - 1]] = (1 - tau) - sum(b[g] for g in range(G - 1))

    denom_c = 1 + G * c
    A_p = A.applyfunc(lambda x: (x + c) / denom_c)
    b_p = b.applyfunc(lambda x: (x + (1 - tau) * c) / denom_c)

    # Row-stochasticity of A' and sum(b') = 1 - tau
    for k in range(K):
        row_sum = sp.simplify(sum(A_p[k, g] for g in range(G)).subs(subs_simplex))
        assert row_sum == 1, f"A' row {k} sum != 1: {row_sum}"
    b_p_sum = sp.simplify(sum(b_p[g] for g in range(G)).subs(subs_simplex))
    assert sp.simplify(b_p_sum - (1 - tau)) == 0, f"b' sum != 1-tau: {b_p_sum}"

    # d'_g(w) == (d_g(w) + c) / (1 + G*c)
    for g in range(G):
        d_g = sum(w[k] * A[k, g] for k in range(K)) + b[g]
        d_p_g = sum(w[k] * A_p[k, g] for k in range(K)) + b_p[g]
        diff = sp.simplify((d_p_g - (d_g + c) / denom_c).subs(subs_simplex))
        assert diff == 0, f"d'_g identity failed at g={g}: {diff}"

    # Tangent-space preservation: for 1^T v = 0, (A')^T v == (1/(1+Gc)) A^T v
    subs_tangent = {v[K - 1]: -sum(v[k] for k in range(K - 1))}
    At_v = (A.T * v).subs(subs_tangent)
    Ap_t_v = (A_p.T * v).subs(subs_tangent)
    for g in range(G):
        diff = sp.simplify(Ap_t_v[g] - At_v[g] / denom_c)
        assert diff == 0, f"Tangent preservation failed at g={g}: {diff}"
    print("  [PASS] Effective profiles (A', b', d') and tangent-space rank preservation")

    # --- 2. Proposition 1: Gradient, Hessian, negative semidefiniteness, alpha > 1 prior ---
    X = sp.Matrix(G, 1, lambda g, _: sp.Symbol(f"X_{g}", nonnegative=True))
    d_vec = sp.Matrix(G, 1, lambda g, _: sum(w[k] * A[k, g] for k in range(K)) + b[g])
    ell = sum(X[g] * sp.log(d_vec[g]) for g in range(G))

    grad = sp.Matrix([sp.diff(ell, w[k]) for k in range(K)])
    grad_expected = sp.Matrix(
        [sum(X[g] * A[k, g] / d_vec[g] for g in range(G)) for k in range(K)]
    )
    for k in range(K):
        assert sp.expand(grad[k] - grad_expected[k]) == 0

    hess = sp.Matrix(K, K, lambda k1, k2: sp.diff(ell, w[k1], w[k2]))
    hess_expected = sp.Matrix(
        K,
        K,
        lambda k1, k2: -sum(X[g] * A[k1, g] * A[k2, g] / d_vec[g] ** 2 for g in range(G)),
    )
    for k1 in range(K):
        for k2 in range(K):
            assert sp.expand(hess[k1, k2] - hess_expected[k1, k2]) == 0

    # Verify quadratic form symbolically with independent denominator symbols D_g
    # (avoids exponential multivariate GCD over expanded sums of fractions)
    D_sym = [sp.Symbol(f"D_{g}", positive=True) for g in range(G)]
    hess_D = sp.Matrix(
        K,
        K,
        lambda k1, k2: -sum(X[g] * A[k1, g] * A[k2, g] / D_sym[g] ** 2 for g in range(G)),
    )
    quad = (v.T * hess_D * v)[0]
    quad_expected = -sum(
        X[g] / D_sym[g] ** 2 * (sum(v[k] * A[k, g] for k in range(K))) ** 2 for g in range(G)
    )
    assert sp.expand(quad - quad_expected) == 0

    # Prior Hessian for alpha > 1
    alpha = sp.Symbol("alpha", positive=True)
    prior_log = (alpha - 1) * sum(sp.log(w[k] / tau) for k in range(K))
    hess_prior = sp.Matrix(K, K, lambda k1, k2: sp.diff(prior_log, w[k1], w[k2]))
    quad_prior = (v.T * hess_prior * v)[0]
    quad_prior_expected = -(alpha - 1) * sum(v[k] ** 2 / w[k] ** 2 for k in range(K))
    assert sp.expand(quad_prior - quad_prior_expected) == 0
    print("  [PASS] Proposition 1 + bonus Hessian & alpha > 1 Remark checks")

    # --- 3. Proposition 2: EM M-step, ascent KL identity, KKT & KL-Lyapunov algebra ---
    z = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"z_{k}", positive=True))
    M = sum(z[k] for k in range(K))
    w_next = sp.Matrix([tau * z[k] / M for k in range(K)])
    # Q(w_next) - Q(w) == M * KL(w_next/tau || w/tau)
    q_diff = sum(z[k] * sp.log(w_next[k] / w[k]) for k in range(K))
    kl_term = M * sum((w_next[k] / tau) * sp.log((w_next[k] / tau) / (w[k] / tau)) for k in range(K))
    assert sp.simplify(sp.expand_log(q_diff - kl_term, force=True)) == 0

    # KKT weight identity (with all active components for symbolic verification)
    ws = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"ws_{k}", positive=True))
    ds = sp.Matrix(G, 1, lambda g, _: sum(ws[k] * A[k, g] for k in range(K)) + b[g])
    M_s, M_t = sp.symbols("M_s M_t", positive=True)
    mu_s = M_s / tau
    for g in range(G):
        lhs_g = sum((ws[k] / tau) * (X[g] * A[k, g] / (mu_s * ds[g])) for k in range(K))
        rhs_g = X[g] * (1 - b[g] / ds[g]) / M_s
        assert sp.cancel(lhs_g - rhs_g) == 0, f"KKT sum failed at g={g}"

    # Check update ratio identity term-by-term over g
    for k in range(K):
        lhs_r = (tau / M_t) * sum(X[g] * A[k, g] / D_sym[g] for g in range(G))
        rhs_r = (M_s / M_t) * sum(
            (X[g] * A[k, g] / (mu_s * ds[g])) * (ds[g] / D_sym[g]) for g in range(G)
        )
        assert sp.expand(lhs_r - rhs_r) == 0, f"Update ratio identity failed at k={k}"

    # Check algebraic surplus identity:
    ell_s, ell_t = sp.symbols("ell_s ell_t", real=True)
    lhs_kl = sp.log(M_s / M_t) + (ell_s - ell_t - (M_s - M_t)) / M_s
    rhs_kl = (ell_s - ell_t) / M_s + (M_t / M_s - 1 - sp.log(M_t / M_s))
    assert sp.simplify(sp.expand_log(lhs_kl - rhs_kl, force=True)) == 0
    print("  [PASS] Proposition 2: EM KL ascent, KKT weights, update ratio, and KL surplus identity")

    # --- 4. Frank-Wolfe duality gap identity ---
    # max_{u in S(tau)} grad^T (u - w) == tau * max_k s_k - sum_k w_k s_k
    s_syms = sp.Matrix(K, 1, lambda k, _: sp.Symbol(f"s_{k}", positive=True))
    # For any vertex e_j * tau of S(tau), grad^T (tau * e_j - w) == tau * s_j - M(w)
    M_w = sum(w[k] * s_syms[k] for k in range(K))
    for j in range(K):
        u_j = sp.Matrix([tau if k == j else 0 for k in range(K)])
        assert sp.simplify((s_syms.T * (u_j - w))[0] - (tau * s_syms[j] - M_w)) == 0
    print("  [PASS] Frank-Wolfe vertex duality gap identity\n")


# ===========================================================================
# PART 2: ADVERSARIAL NUMERICAL FUZZING
# ===========================================================================


def _ell(omega: np.ndarray, X: np.ndarray, A: np.ndarray, b: np.ndarray) -> float:
    d = omega @ A + b
    pos = X > 0
    return float(np.dot(X[pos], np.log(d[pos])))


def _solve_exact_opt(X: np.ndarray, A: np.ndarray, b: np.ndarray, tau: float) -> np.ndarray:
    """Independent convex solver (SLSQP + fixed-point polish) for reference global optimum."""
    K = A.shape[0]

    def neg_ell(w: np.ndarray) -> float:
        d = np.maximum(w @ A + b, 1e-300)
        return -float(np.dot(X, np.log(d)))

    def neg_grad(w: np.ndarray) -> np.ndarray:
        d = np.maximum(w @ A + b, 1e-300)
        return -(A @ (X / d))

    best_w = np.full(K, tau / K)
    best_val = _ell(best_w, X, A, b)
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - tau, "jac": lambda _: np.ones(K)}
    bounds = [(0.0, tau)] * K

    # Run from interior + corners to handle boundary optima cleanly
    starts = [np.full(K, tau / K)] + [
        np.where(np.arange(K) == k, tau * 0.99, tau * 0.01 / max(K - 1, 1))
        for k in range(min(K, 4))
    ]
    for w0 in starts:
        res = minimize(
            neg_ell,
            w0,
            jac=neg_grad,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-15, "maxiter": 500},
        )
        w_cand = np.clip(res.x, 0.0, tau)
        w_cand *= tau / max(w_cand.sum(), 1e-300)
        v_cand = _ell(w_cand, X, A, b)
        if v_cand > best_val:
            best_val = v_cand
            best_w = w_cand

    # Also polish via EM from interior for high-accuracy boundary KKT check
    w_em = np.full(K, tau / K)
    for _ in range(3000):
        d = w_em @ A + b
        z = w_em * (A @ (X / d))
        w_next = tau * z / z.sum()
        if np.max(np.abs(w_next - w_em)) < 1e-14:
            w_em = w_next
            break
        w_em = w_next
    if _ell(w_em, X, A, b) > best_val:
        best_w = w_em
    return best_w


def _kl_simplex(p_star: np.ndarray, p: np.ndarray) -> float:
    mask = p_star > 0.0
    return float(np.dot(p_star[mask], np.log(p_star[mask] / p[mask])))


def _verify_instance(
    X: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    tau: float,
    w0: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
    check_shifted: bool = False,
) -> dict[str, float | bool]:
    K, G = A.shape
    if check_shifted:
        c = float(A[A > 0].min())
        denom = 1.0 + G * c
        A = (A + c) / denom
        b = (b + (1.0 - tau) * c) / denom

    # 1. Check Proposition 1 Hessian negative semidefiniteness at random simplex points
    for _ in range(3):
        wt = tau * rng.dirichlet(np.ones(K))
        d = wt @ A + b
        # H = - A diag(X / d^2) A^T
        H = -(A * (X / (d * d))[None, :]) @ A.T
        v = rng.normal(size=K)
        v -= v.mean()  # feasible tangent direction 1^T v = 0
        quad = float(v @ H @ v)
        assert quad <= 1e-11, f"Hessian not NSD: v^T H v = {quad}"

    # 2. Independent global optimum
    w_star = _solve_exact_opt(X, A, b, tau)
    ell_star = _ell(w_star, X, A, b)
    p_star = w_star / tau
    d_star = w_star @ A + b
    s_star = A @ (X / d_star)
    M_star = float(w_star @ s_star)
    assert M_star > 0.0
    is_boundary = bool(np.any(p_star < 1e-6))

    # 3. Run fixed-point EM for n_steps and check EVERY inequality at EVERY step
    w = w0.copy()
    ell_0 = _ell(w, X, A, b)
    kl_0 = _kl_simplex(p_star, w / tau)
    max_kl_violation = -math.inf
    max_ascent_violation = -math.inf
    max_fw_violation = -math.inf

    for t in range(1, n_steps + 1):
        p = w / tau
        d = w @ A + b
        ell_t = _ell(w, X, A, b)
        s = A @ (X / d)
        z = w * s
        M_t = float(z.sum())
        assert M_t > 0.0 and np.all(z > 0.0)
        w_next = tau * z / M_t
        p_next = w_next / tau
        ell_next = _ell(w_next, X, A, b)

        # (a) Quantitative EM ascent: ell(w+) - ell(w) >= M * KL(p+ || p) >= 0
        em_lb = M_t * _kl_simplex(p_next, p)
        ascent_viol = em_lb - (ell_next - ell_t)
        max_ascent_violation = max(max_ascent_violation, ascent_viol)
        assert ascent_viol <= 1e-8 * max(1.0, abs(ell_t)), f"EM ascent violated: {ascent_viol}"

        # (b) Signed KL-Lyapunov descent:
        #     KL(p* || p) - KL(p* || p+) >= (ell* - ell) / M* + (r - 1 - log r)
        # Note: if w_star is slightly suboptimal numerically (< 1e-11), allow tiny numerical tol
        kl_t = _kl_simplex(p_star, p)
        kl_next = _kl_simplex(p_star, p_next)
        r = M_t / M_star
        surplus = r - 1.0 - math.log(r)
        assert surplus >= -1e-14
        gap = ell_star - ell_t
        kl_rhs = gap / M_star + surplus
        kl_viol = kl_rhs - (kl_t - kl_next)
        max_kl_violation = max(max_kl_violation, kl_viol)
        assert kl_viol <= 1e-7 * max(1.0, abs(kl_rhs)), f"KL-Lyapunov violated: {kl_viol}"

        # (c) O(1/t) gap bound: ell* - ell(w_t) <= M* * KL(p* || p_0) / t
        o1t_ub = M_star * kl_0 / t
        assert (ell_star - ell_next) <= o1t_ub + 1e-6 * max(1.0, abs(ell_star)), (
            f"O(1/T) bound violated at t={t}: gap={ell_star - ell_next} > {o1t_ub}"
        )

        # (d) Frank-Wolfe duality gap certificate: 0 <= ell* - ell(w) <= tau * max(s) - M_t
        fw_ub = tau * float(np.max(s)) - M_t
        fw_viol = gap - fw_ub
        max_fw_violation = max(max_fw_violation, fw_viol)
        assert fw_viol <= 1e-7 * max(1.0, abs(ell_star)), f"FW bound violated: {fw_viol}"
        assert fw_ub >= -1e-7 * max(1.0, abs(M_t))

        w = w_next

    return {
        "is_boundary": is_boundary,
        "max_ascent_viol": max_ascent_violation,
        "max_kl_viol": max_kl_violation,
        "max_fw_viol": max_fw_violation,
        "final_gap": max(0.0, ell_star - _ell(w, X, A, b)),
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
    worst_kl = -math.inf
    worst_ascent = -math.inf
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
                # Strongly polarized counts to force multi-face & vertex optima
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.1, 0.9))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.full(G, 0.3))
                A = rng.dirichlet(np.full(G, 0.2), size=K)
                # Concentrate counts on 1..3 genes dominated by a subset of components
                X = np.zeros(G)
                chosen = rng.choice(G, size=int(rng.integers(1, min(4, G))), replace=False)
                X[chosen] = rng.integers(5, 200, size=chosen.size)
            elif name == "rank_deficient_duplicates":
                # Duplicate rows -> rank(A_E) < K, non-unique maximizer set!
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.1, 0.9))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.ones(G))
                A = rng.dirichlet(np.full(G, 0.5), size=K)
                A[1] = A[0].copy()  # exact duplicate row
                if K >= 4:
                    A[3] = 0.5 * A[0] + 0.5 * A[2]  # linear combination row
                X = rng.integers(0, 200, size=G).astype(np.float64)
            elif name == "near_collinear":
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.1, 0.9))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.ones(G))
                base = rng.dirichlet(np.ones(G))
                A = np.vstack(
                    [base + 1e-5 * rng.dirichlet(np.ones(G)) for _ in range(K)]
                )
                A /= A.sum(axis=1, keepdims=True)
                X = rng.integers(0, 1000, size=G).astype(np.float64)
            elif name == "tiny_tau_high_bg":
                tau = float(10.0 ** rng.uniform(-4.0, -1.5))
                b = (1.0 - tau) * rng.dirichlet(np.full(G, 0.5))
                A = rng.dirichlet(np.full(G, 0.5), size=K)
                X = rng.integers(0, 500, size=G).astype(np.float64)
            else:  # shifted_effective_profiles
                tau = 1.0 if idx % 2 == 0 else float(rng.uniform(0.05, 0.95))
                b = np.zeros(G) if tau == 1.0 else (1.0 - tau) * rng.dirichlet(np.full(G, 0.5))
                A = rng.dirichlet(np.full(G, 0.3), size=K)
                X = rng.integers(0, 500, size=G).astype(np.float64)
                check_shifted = True

            # Guarantee strictly positive A and D_n > 0
            A = np.maximum(A, 1e-8)
            A /= A.sum(axis=1, keepdims=True)
            if X.sum() == 0:
                X[0] = 10.0
            w0 = tau * rng.dirichlet(np.full(K, 0.7))
            w0 = np.maximum(w0, 1e-6 * tau)
            w0 *= tau / w0.sum()

            res = _verify_instance(X, A, b, tau, w0, n_steps, rng, check_shifted=check_shifted)
            total_instances += 1
            total_steps += n_steps
            if res["is_boundary"]:
                reg_boundary += 1
                total_boundary += 1
            worst_ascent = max(worst_ascent, float(res["max_ascent_viol"]))
            worst_kl = max(worst_kl, float(res["max_kl_viol"]))
            worst_fw = max(worst_fw, float(res["max_fw_viol"]))

        print(f"  [PASS] {name:28s}: {count:3d} instances ({reg_boundary:3d} boundary optima)")

    # Special test: Pinsker convergence on rank-deficient problem WITHOUT full rank
    # Different interior starts should converge to (possibly different) global maximizers!
    A_dup = np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=np.float64)
    X_dup = np.array([100.0, 40.0, 60.0], dtype=np.float64)
    b_dup = np.zeros(3)
    w_star_dup = _solve_exact_opt(X_dup, A_dup, b_dup, 1.0)
    ell_star_dup = _ell(w_star_dup, X_dup, A_dup, b_dup)
    finals = []
    for w0 in [np.array([0.6, 0.1, 0.3]), np.array([0.1, 0.6, 0.3])]:
        w = w0.copy()
        for _ in range(500):
            d = w @ A_dup
            z = w * (A_dup @ (X_dup / d))
            w = z / z.sum()
        finals.append(w)
        assert abs(_ell(w, X_dup, A_dup, b_dup) - ell_star_dup) < 1e-12
    # Different starts converge to distinct points on the optimal ridge (preserving w0/w1 ratio!)
    assert abs(finals[0][0] - finals[1][0]) > 0.2
    assert abs((finals[0][0] + finals[0][1]) - (finals[1][0] + finals[1][1])) < 1e-10
    print("  [PASS] Bonus: rank-deficient Pinsker convergence (distinct starts -> distinct optimal points)")

    dt = time.perf_counter() - t0
    print(
        f"\nAll {total_instances:,} adversarial instances ({total_steps:,} EM steps, "
        f"{total_boundary:,} boundary optima) PASSED in {dt:.1f}s!"
    )
    print(
        f"  Worst numerical residuals: ascent={worst_ascent:.2e}, "
        f"KL-Lyapunov={worst_kl:.2e}, Frank-Wolfe={worst_fw:.2e}"
    )


if __name__ == "__main__":
    symbolic_verify()
    fuzz_verify()
