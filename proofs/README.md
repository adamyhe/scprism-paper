# Verification of Supplementary Note 1

This directory contains two independent machine-checkable verifications of **Supplementary Note 1** (*Log-concavity, unimodality, and EM convergence of the conditional posterior*, unit-simplex per-read notation $x \in \Delta$, free weights $\tau x$, allocation identity `(S1)`) in [`../main.tex`](../main.tex):

1. **Formal Proof in Lean 4 + Mathlib (`lean/SupplementaryNote1.lean`)** — Complete, zero-`sorry`, zero-warning formalization of every proposition, identity, certificate, and $\alpha > 1$ remark in Supplementary Note 1, depending only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
2. **Symbolic + Adversarial Numerical Fuzz Suite (`verify_supplementary_note1.py`)** — Exact SymPy symbolic verification of `(S1)`, source-marginal KL decomposition, effective profiles, and Frank–Wolfe identities, plus 2,100 adversarial numerical instances (52,500 EM iterations across 7 edge-case regimes).

## Formalized components matching Supplementary Note 1

- **Effective profiles (`effectiveModel_d_eq`, `effectiveModel_identifiable_iff`):** Adding the smallest positive entry $c > 0$ rescales $\mu_g(x) - \mu_g(y)$ by $(1 + Gc)^{-1}$ and preserves the Proposition 1 rank criterion.
- **Proposition 1 (`F_concave`, `F_upper_level_set_convex`, `strictConcaveOn_F_iff`, `identifiable_iff_augmented_injective`, `exists_unique_global_maximizer`):** Concavity on $\Delta$, convexity of upper level sets, exact $\operatorname{rank}([A_{\cdot, E}\ \mathbf{1}]) = K$ strict-concavity criterion, and unique global mode.
- **Proposition 2 via `(S1)` (`allocation_identity`, `em_surrogate_loss`, `emStep_ascent_exact`, `maximizer_fixed_point`, `log_sum_inequality`, `kl_P_ge_source`, `kl_lyapunov_step_strong`, `emIter_suboptimality_bound`, `pinsker_l1`, `emIter_tendsto_maximizer`, `emIter_tendsto_unique_maximizer`):** Single allocation identity `(S1)`, exact EM ascent, KKT fixed point $T(x^*) = x^*$, log-sum source marginalization with Bernoulli KL surplus $\operatorname{kl}(m_*, m_t)$, $O(1/t)$ objective rate, and full-sequence iterate convergence $x_t \to u$ via compactness and Pinsker's inequality (without requiring full rank, and unique $u = x^*$ under the rank criterion).
- **Frank–Wolfe certificate & Scope for Gibbs (`frank_wolfe_duality_gap`, `strictConcaveOn_logPost`, `exists_unique_interior_mode_alpha_gt_one`, plus bonus `hasDerivAt_grad_line`):** Per-read gap $\max_k s_k(x) - m(x)$ and unique interior mode for $\alpha > 1$.

## Reproducing the Lean 4 proof

Requires Lean 4 (`v4.20.0`, managed via `elan`). From `proofs/lean/`:

```bash
lake exe cache get   # optional: fetch prebuilt Mathlib4 v4.20.0 oleans
lake build           # compiles SupplementaryNote1.lean with zero errors/warnings
```

To audit axiom dependencies across all exported theorems:

```bash
lake env lean --stdin <<'EOF'
import SupplementaryNote1
#print axioms Scprism.Model.effectiveModel_d_eq
#print axioms Scprism.Model.effectiveModel_identifiable_iff
#print axioms Scprism.log_sum_inequality
#print axioms Scprism.kl_marginal_le
#print axioms Scprism.pinsker_l1
#print axioms Scprism.Model.F_concave
#print axioms Scprism.Model.F_upper_level_set_convex
#print axioms Scprism.Model.strictConcaveOn_F_iff
#print axioms Scprism.Model.exists_unique_global_maximizer
#print axioms Scprism.Model.strictConcaveOn_logPost
#print axioms Scprism.Model.exists_unique_interior_mode_alpha_gt_one
#print axioms Scprism.Model.allocation_identity
#print axioms Scprism.Model.emStep_ascent_exact
#print axioms Scprism.Model.maximizer_fixed_point
#print axioms Scprism.Model.kl_P_ge_source
#print axioms Scprism.Model.kl_lyapunov_step_strong
#print axioms Scprism.Model.emIter_suboptimality_bound
#print axioms Scprism.Model.emIter_tendsto_maximizer
#print axioms Scprism.Model.emIter_tendsto_unique_maximizer
#print axioms Scprism.Model.frank_wolfe_duality_gap
EOF
```

## Reproducing the SymPy + fuzz verification

Requires `sympy`, `numpy`, and `scipy`:

```bash
python proofs/verify_supplementary_note1.py
```
