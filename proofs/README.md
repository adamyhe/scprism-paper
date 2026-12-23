# Verification of Supplementary Note 1

This directory contains two independent machine-checkable verifications of **Supplementary Note 1** (*Log-concavity, unimodality, and fixed-point convergence of the conditional posterior*, unified weight notation $\pi \in \mathcal{S}(\tau)$) in [`../main.tex`](../main.tex):

1. **Formal Proof in Lean 4 + Mathlib (`lean/SupplementaryNote1.lean`)** — Complete, zero-`sorry`, zero-warning formalization of every proposition, certificate, and $\alpha > 1$ remark in Supplementary Note 1, depending only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
2. **Symbolic + Adversarial Numerical Fuzz Suite (`verify_supplementary_note1.py`)** — Exact SymPy symbolic verification of the algebraic identities plus 2,100 adversarial numerical instances (52,500 EM iterations across 7 edge-case regimes, including 1,630 boundary optima).

## Bonus checks beyond the simplified paper proofs

Both verification artifacts also verify three strictly stronger results that were trimmed from `main.tex` for readability:
- **Exact Hessian quadratic form** (`hasDerivAt_grad_line` in Lean 4; symbolic Hessian check in SymPy) in addition to the direct $\log$-concavity proof of Proposition 1.
- **Exact Pinsker's inequality** (`pinsker_l1`: $\|\tilde{\pi}^{(t)} - \tilde{\nu}\|_1^2 \le 2 D_{\mathrm{KL}}(\tilde{\nu} \| \tilde{\pi}^{(t)})$) proved from first principles in Lean 4.
- **Rank-deficient iterate convergence** (`emIter_tendsto_maximizer` in Lean 4; duplicate-row fuzz regime in Python): full-sequence convergence $\pi^{(t)} \to \nu$ to a global maximizer even when $A$ fails Proposition 1's identifiability condition.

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
#print axioms Scprism.pinsker_l1
#print axioms Scprism.Model.hasDerivAt_grad_line
#print axioms Scprism.Model.ell_concave
#print axioms Scprism.Model.strictConcaveOn_ell_iff
#print axioms Scprism.Model.exists_unique_global_maximizer
#print axioms Scprism.Model.strictConcaveOn_logPost
#print axioms Scprism.Model.exists_unique_interior_mode_alpha_gt_one
#print axioms Scprism.Model.emStep_ascent
#print axioms Scprism.Model.maximizer_kkt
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
