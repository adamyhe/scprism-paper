/-
Formal verification of Supplementary Note 1 of scprism:
"Log-concavity, unimodality, and fixed-point convergence of the conditional posterior"

All theorems are proved directly from Lean 4 + Mathlib with zero `sorry`s and
zero custom axioms. Uses the unified weight notation `π ∈ S(τ)` (with normalized
weights `π̃ = π / τ`) from Supplementary Note 1 of `main.tex`:

  1. Unified affine-mixture model & effective offset profiles (A', b', d')
  2. Elementary log, Jensen, KL divergence, and exact Pinsker inequalities
  3. Proposition 1 (α = 1): Concavity, exact iff strict-concavity identifiability
     criterion, existence/convexity/uniqueness of global mode `π^*`, plus the
     Remark on α > 1 interior unimodality
  4. Proposition 2: Positive-start invariance, exact EM equivalence & quantitative
     ascent, KKT optimality conditions, exact KL-Lyapunov descent with background b,
     O(1/T) objective convergence, global iterate convergence `π^{(t)} → π^*`
     under identifiability, and the Frank-Wolfe duality gap certificate.

Bonus verifications beyond the simplified proofs in `main.tex`:
  - `hasDerivAt_grad_line`: exact second directional derivative (Hessian quadratic form)
  - `pinsker_l1`: exact Pinsker inequality `(∑ k, |p_k - q_k|)^2 ≤ 2 D_KL(p ‖ q)`
  - `emIter_tendsto_maximizer`: full-sequence iterate convergence `π^{(t)} → ν` to
    some global maximizer even when `A` is rank-deficient (without Proposition 1).
-/

import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.SpecificFunctions.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic

open scoped BigOperators
open Filter Topology

noncomputable section

namespace Scprism

/-! ## Section 1: Unified fixed-reference affine-mixture model and effective profiles -/

/-- Unified fixed-reference affine-mixture model for a single bulk sample.
Covers Stage-3 deconvolution (`τ = 1`, `b = 0`) and tumor-program embedding
(`τ ∈ (0, 1]`, `b ≥ 0`, `∑ g, b g = 1 - τ`). -/
structure Model (K G : ℕ) where
  X : Fin G → ℝ
  A : Fin K → Fin G → ℝ
  b : Fin G → ℝ
  τ : ℝ
  hK : 0 < K
  hG : 0 < G
  hτ_pos : 0 < τ
  hτ_le : τ ≤ 1
  hX_nonneg : ∀ g, 0 ≤ X g
  hD_pos : 0 < ∑ g, X g
  hA_pos : ∀ k g, 0 < A k g
  hA_sum : ∀ k, ∑ g, A k g = 1
  hb_nonneg : ∀ g, 0 ≤ b g
  hb_sum : ∑ g, b g = 1 - τ

namespace Model

variable {K G : ℕ} (m : Model K G)

/-- Closed scaled simplex `S(τ) = { π ∈ ℝ^K_{≥ 0} : ∑ k, π k = τ }`. -/
def Simplex : Set (Fin K → ℝ) :=
  { π | (∀ k, 0 ≤ π k) ∧ ∑ k, π k = m.τ }

/-- Relative interior `ri(S(τ)) = { π ∈ ℝ^K_{> 0} : ∑ k, π k = τ }`. -/
def RelIntSimplex : Set (Fin K → ℝ) :=
  { π | (∀ k, 0 < π k) ∧ ∑ k, π k = m.τ }

/-- Normalized simplex weights `π̃ = π / τ ∈ Δ_{K-1}`. -/
def normW (π : Fin K → ℝ) : Fin K → ℝ :=
  fun k => π k / m.τ

/-- Affine gene rate `d_g(π) = ∑ k, π_k A_{kg} + b_g`. -/
def d (π : Fin K → ℝ) (g : Fin G) : ℝ :=
  (∑ k, π k * m.A k g) + m.b g

/-- Weighted log-likelihood `ℓ(π) = ∑ g, X_g log d_g(π)`. -/
def ell (π : Fin K → ℝ) : ℝ :=
  ∑ g, m.X g * Real.log (m.d π g)

/-- Partial derivative `s_k(π) = ∂ℓ/∂π_k = ∑ g, X_g A_{kg} / d_g(π)`. -/
def grad (π : Fin K → ℝ) (k : Fin K) : ℝ :=
  ∑ g, m.X g * m.A k g / m.d π g

/-- Expected component read allocation `Ẑ_k(π) = π_k s_k(π)`. -/
def Zhat (π : Fin K → ℝ) (k : Fin K) : ℝ :=
  π k * m.grad π k

/-- Total expected read allocation to modeled components `M(π) = ∑ k, Ẑ_k(π)`. -/
def M (π : Fin K → ℝ) : ℝ :=
  ∑ k, m.Zhat π k

/-- Multiplicative fixed-point / EM update step. -/
def emStep (π : Fin K → ℝ) : Fin K → ℝ :=
  fun k => m.τ * m.Zhat π k / m.M π

/-- Fixed-point iterate sequence `π^{(t)}`. -/
def emIter (π₀ : Fin K → ℝ) (t : ℕ) : Fin K → ℝ :=
  m.emStep^[t] π₀

/-- KL divergence `D_KL(p ‖ q) = ∑ k, p_k log (p_k / q_k)` on `Fin K → ℝ`.
Note that in Lean/Mathlib `0 * Real.log (0 / q) = 0`, so zero entries of `p`
automatically contribute `0`. -/
def kl {n : ℕ} (p q : Fin n → ℝ) : ℝ :=
  ∑ k, p k * Real.log (p k / q k)

/-- Conditional log-posterior with symmetric Dirichlet(α) prior on `π̃ = π / τ`. -/
def logPost (α : ℝ) (π : Fin K → ℝ) : ℝ :=
  m.ell π + (α - 1) * ∑ k, Real.log (π k / m.τ)

/-- Continuous conditional posterior density (up to multiplicative constant) on `S(τ)`
for `α > 1`, vanishing on the relative boundary. -/
def postDensity (α : ℝ) (π : Fin K → ℝ) : ℝ :=
  (∏ g, (m.d π g) ^ (m.X g)) * (∏ k, (π k / m.τ) ^ (α - 1))

/-- Simplex identifiability condition of Proposition 1:
`ker(A_{·, G_n}^T) ∩ 1^⊥ = {0}`. -/
def Identifiable : Prop :=
  ∀ v : Fin K → ℝ, ∑ k, v k = 0 → (∀ g, 0 < m.X g → ∑ k, v k * m.A k g = 0) → v = 0

/-! ### Basic properties of the simplex and affine gene rates -/

lemma relInt_subset_simplex : m.RelIntSimplex ⊆ m.Simplex :=
  fun _ h => ⟨fun k => le_of_lt (h.1 k), h.2⟩

/-- Uniform interior point `(τ / K, ..., τ / K) ∈ ri(S(τ))`. -/
def uniformPoint : Fin K → ℝ :=
  fun _ => m.τ / (K : ℝ)

lemma uniformPoint_mem_relInt : m.uniformPoint ∈ m.RelIntSimplex := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr m.hK
  refine ⟨fun _ => div_pos m.hτ_pos hKpos, ?_⟩
  simp only [uniformPoint, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel₀ m.τ (ne_of_gt hKpos)

lemma uniformPoint_mem_simplex : m.uniformPoint ∈ m.Simplex :=
  m.relInt_subset_simplex m.uniformPoint_mem_relInt

lemma exists_pos_coord {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) :
    ∃ k : Fin K, 0 < π k := by
  by_contra h
  push_neg at h
  have hzero : ∀ k, π k = 0 := fun k => le_antisymm (h k) (hπ.1 k)
  have hsum : ∑ k, π k = 0 := Finset.sum_eq_zero (fun k _ => hzero k)
  linarith [hπ.2, m.hτ_pos]

lemma exists_expressed_gene : ∃ g : Fin G, 0 < m.X g := by
  by_contra h
  push_neg at h
  have hzero : ∀ g, m.X g = 0 := fun g => le_antisymm (h g) (m.hX_nonneg g)
  have hsum : ∑ g, m.X g = 0 := Finset.sum_eq_zero (fun g _ => hzero g)
  linarith [m.hD_pos]

lemma d_pos {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (g : Fin G) : 0 < m.d π g := by
  obtain ⟨k₀, hk₀⟩ := m.exists_pos_coord hπ
  have hterm : 0 < π k₀ * m.A k₀ g := mul_pos hk₀ (m.hA_pos k₀ g)
  have hle : π k₀ * m.A k₀ g ≤ ∑ k, π k * m.A k g :=
    Finset.single_le_sum (fun k _ => mul_nonneg (hπ.1 k) (le_of_lt (m.hA_pos k g)))
      (Finset.mem_univ k₀)
  have hb := m.hb_nonneg g
  unfold d
  linarith

lemma d_convex_comb (π₁ π₂ : Fin K → ℝ) (a b : ℝ) (hab : a + b = 1) (g : Fin G) :
    m.d (a • π₁ + b • π₂) g = a * m.d π₁ g + b * m.d π₂ g := by
  simp only [d, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  have hsum : ∑ k, (a * π₁ k + b * π₂ k) * m.A k g =
      a * (∑ k, π₁ k * m.A k g) + b * (∑ k, π₂ k * m.A k g) := by
    simp_rw [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  rw [hsum]
  calc
    a * ∑ k, π₁ k * m.A k g + b * ∑ k, π₂ k * m.A k g + m.b g
        = a * ∑ k, π₁ k * m.A k g + b * ∑ k, π₂ k * m.A k g + (a + b) * m.b g := by
          rw [hab, one_mul]
    _ = a * ((∑ k, π₁ k * m.A k g) + m.b g) + b * ((∑ k, π₂ k * m.A k g) + m.b g) := by
          ring

lemma d_sub (π₁ π₂ : Fin K → ℝ) (g : Fin G) :
    m.d π₁ g - m.d π₂ g = ∑ k, (π₁ k - π₂ k) * m.A k g := by
  simp only [d]
  rw [add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun k _ => by ring)

lemma d_sum {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) : ∑ g, m.d π g = 1 := by
  simp only [d, Finset.sum_add_distrib]
  rw [Finset.sum_comm]
  have h1 : ∑ k, ∑ g, π k * m.A k g = m.τ := by
    simp_rw [← Finset.mul_sum, m.hA_sum, mul_one]
    exact hπ.2
  rw [h1, m.hb_sum]
  ring

lemma grad_pos {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (k : Fin K) : 0 < m.grad π k := by
  obtain ⟨g₀, hg₀⟩ := m.exists_expressed_gene
  have hterm : 0 < m.X g₀ * m.A k g₀ / m.d π g₀ :=
    div_pos (mul_pos hg₀ (m.hA_pos k g₀)) (m.d_pos hπ g₀)
  have hle : m.X g₀ * m.A k g₀ / m.d π g₀ ≤ ∑ g, m.X g * m.A k g / m.d π g :=
    Finset.single_le_sum
      (fun g _ => div_nonneg (mul_nonneg (m.hX_nonneg g) (le_of_lt (m.hA_pos k g)))
        (le_of_lt (m.d_pos hπ g)))
      (Finset.mem_univ g₀)
  exact lt_of_lt_of_le hterm hle

lemma Zhat_pos {π : Fin K → ℝ} (hπ : π ∈ m.RelIntSimplex) (k : Fin K) : 0 < m.Zhat π k :=
  mul_pos (hπ.1 k) (m.grad_pos (m.relInt_subset_simplex hπ) k)

lemma Zhat_nonneg {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (k : Fin K) : 0 ≤ m.Zhat π k :=
  mul_nonneg (hπ.1 k) (le_of_lt (m.grad_pos hπ k))

lemma M_pos {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) : 0 < m.M π := by
  obtain ⟨k₀, hk₀⟩ := m.exists_pos_coord hπ
  have hterm : 0 < m.Zhat π k₀ := mul_pos hk₀ (m.grad_pos hπ k₀)
  have hle : m.Zhat π k₀ ≤ ∑ k, m.Zhat π k :=
    Finset.single_le_sum (fun k _ => m.Zhat_nonneg hπ k) (Finset.mem_univ k₀)
  exact lt_of_lt_of_le hterm hle

lemma M_eq_sum_env {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) :
    m.M π = ∑ g, m.X g * (1 - m.b g / m.d π g) := by
  unfold M Zhat grad
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun g _ => ?_)
  have hd : m.d π g ≠ 0 := ne_of_gt (m.d_pos hπ g)
  have h1 : ∑ k, π k * (m.X g * m.A k g / m.d π g) =
      (m.X g / m.d π g) * (∑ k, π k * m.A k g) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [h1]
  have h2 : ∑ k, π k * m.A k g = m.d π g - m.b g := by
    unfold d; ring
  rw [h2]
  field_simp [hd]

lemma normW_nonneg {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (k : Fin K) : 0 ≤ m.normW π k :=
  div_nonneg (hπ.1 k) (le_of_lt m.hτ_pos)

lemma normW_pos {π : Fin K → ℝ} (hπ : π ∈ m.RelIntSimplex) (k : Fin K) : 0 < m.normW π k :=
  div_pos (hπ.1 k) m.hτ_pos

lemma normW_sum {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) : ∑ k, m.normW π k = 1 := by
  unfold normW
  rw [← Finset.sum_div, hπ.2, div_self (ne_of_gt m.hτ_pos)]

/-! ### Effective offset profiles `(A', b', d')` of the deterministic solver -/

/-- Effective affine-mixture model obtained by adding a uniform positive offset `c > 0`
to every entry of the active stacked reference and renormalizing by `1 + G c`. -/
def effectiveModel (c : ℝ) (hc : 0 < c) : Model K G where
  X := m.X
  A := fun k g => (m.A k g + c) / (1 + (G : ℝ) * c)
  b := fun g => (m.b g + (1 - m.τ) * c) / (1 + (G : ℝ) * c)
  τ := m.τ
  hK := m.hK
  hG := m.hG
  hτ_pos := m.hτ_pos
  hτ_le := m.hτ_le
  hX_nonneg := m.hX_nonneg
  hD_pos := m.hD_pos
  hA_pos := fun k g => by
    have hden : 0 < 1 + (G : ℝ) * c := by positivity
    exact div_pos (add_pos (m.hA_pos k g) hc) hden
  hA_sum := fun k => by
    have hden : 1 + (G : ℝ) * c ≠ 0 := by positivity
    rw [← Finset.sum_div, Finset.sum_add_distrib, m.hA_sum k]
    simp [hden]
  hb_nonneg := fun g => by
    have hden : 0 < 1 + (G : ℝ) * c := by positivity
    have h1 : 0 ≤ 1 - m.τ := sub_nonneg.mpr m.hτ_le
    exact div_nonneg (add_nonneg (m.hb_nonneg g) (mul_nonneg h1 (le_of_lt hc))) (le_of_lt hden)
  hb_sum := by
    have hden : 1 + (G : ℝ) * c ≠ 0 := by positivity
    rw [← Finset.sum_div, Finset.sum_add_distrib, m.hb_sum]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hden]
    ring

/-- The effective offset gene rate satisfies `d'_g(π) = (d_g(π) + c) / (1 + G c)` on `S(τ)`. -/
theorem effectiveModel_d_eq (c : ℝ) (hc : 0 < c) {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (g : Fin G) :
    (m.effectiveModel c hc).d π g = (m.d π g + c) / (1 + (G : ℝ) * c) := by
  simp only [effectiveModel, d]
  have hsum : ∑ k, π k * ((m.A k g + c) / (1 + (G : ℝ) * c)) =
      ((∑ k, π k * m.A k g) + m.τ * c) / (1 + (G : ℝ) * c) := by
    simp_rw [← mul_div_assoc, ← Finset.sum_div, mul_add, Finset.sum_add_distrib,
      ← Finset.sum_mul, hπ.2]
  rw [hsum, ← add_div]
  congr 1
  ring

/-- Uniform offset `c > 0` rescales tangent-space actions `(A')^T v` by `(1 + G c)^{-1}`
and therefore preserves the Proposition 1 identifiability condition exactly. -/
theorem effectiveModel_tangent_eq (c : ℝ) (hc : 0 < c) {v : Fin K → ℝ} (hv : ∑ k, v k = 0)
    (g : Fin G) :
    ∑ k, v k * (m.effectiveModel c hc).A k g = (∑ k, v k * m.A k g) / (1 + (G : ℝ) * c) := by
  simp only [effectiveModel]
  simp_rw [← mul_div_assoc, ← Finset.sum_div, mul_add, Finset.sum_add_distrib,
    ← Finset.sum_mul, hv, zero_mul, add_zero]

theorem effectiveModel_identifiable_iff (c : ℝ) (hc : 0 < c) :
    (m.effectiveModel c hc).Identifiable ↔ m.Identifiable := by
  have hden : (1 + (G : ℝ) * c) ≠ 0 := by positivity
  constructor <;> intro h v hv hzero
  · apply h v hv
    intro g hg
    rw [m.effectiveModel_tangent_eq c hc hv g, hzero g hg, zero_div]
  · apply h v hv
    intro g hg
    have h0 := hzero g hg
    rw [m.effectiveModel_tangent_eq c hc hv g, div_eq_zero_iff] at h0
    exact h0.resolve_right hden

end Model

/-! ## Section 2: Elementary log, Jensen, KL divergence, and exact Pinsker inequalities -/

lemma sub_one_sub_log_nonneg {x : ℝ} (hx : 0 < x) : 0 ≤ x - 1 - Real.log x := by
  linarith [Real.log_le_sub_one_of_pos hx]

/-- Finite Jensen inequality for `Real.log` on any discrete probability distribution
`w` (with `x_i > 0` wherever `w_i > 0`). -/
lemma sum_mul_log_le_log_sum {ι : Type*} (s : Finset ι) (w x : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hw_sum : ∑ i ∈ s, w i = 1)
    (hx : ∀ i ∈ s, 0 < w i → 0 < x i) :
    ∑ i ∈ s, w i * Real.log (x i) ≤ Real.log (∑ i ∈ s, w i * x i) := by
  have hS_pos : 0 < ∑ i ∈ s, w i * x i := by
    have hex : ∃ i ∈ s, 0 < w i := by
      by_contra h
      push_neg at h
      have h0 : ∑ i ∈ s, w i = 0 :=
        Finset.sum_eq_zero (fun i hi => le_antisymm (h i hi) (hw i hi))
      linarith
    obtain ⟨i₀, hi₀s, hi₀pos⟩ := hex
    have hterm : 0 < w i₀ * x i₀ := mul_pos hi₀pos (hx i₀ hi₀s hi₀pos)
    have hle : w i₀ * x i₀ ≤ ∑ i ∈ s, w i * x i := by
      refine Finset.single_le_sum (f := fun i => w i * x i) (fun i hi => ?_) hi₀s
      rcases eq_or_lt_of_le (hw i hi) with h0 | hpos
      · dsimp only; rw [← h0, zero_mul]
      · exact le_of_lt (mul_pos hpos (hx i hi hpos))
    exact lt_of_lt_of_le hterm hle
  set S := ∑ i ∈ s, w i * x i
  have hterm : ∀ i ∈ s, w i * Real.log (x i) - w i * Real.log S ≤ w i * x i / S - w i := by
    intro i hi
    rcases eq_or_lt_of_le (hw i hi) with h0 | hpos
    · rw [← h0]; simp
    · have hxi : 0 < x i := hx i hi hpos
      have hlog := Real.log_le_sub_one_of_pos (div_pos hxi hS_pos)
      rw [Real.log_div (ne_of_gt hxi) (ne_of_gt hS_pos)] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hpos)
      calc
        w i * Real.log (x i) - w i * Real.log S
            = w i * (Real.log (x i) - Real.log S) := by ring
        _ ≤ w i * (x i / S - 1) := hmul
        _ = w i * x i / S - w i := by ring
  have hsum := Finset.sum_le_sum hterm
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hw_sum, one_mul,
    Finset.sum_sub_distrib, ← Finset.sum_div, hw_sum, div_self (ne_of_gt hS_pos)] at hsum
  linarith

/-- Non-negativity of KL divergence `D_KL(p ‖ q) ≥ 0`. -/
lemma kl_nonneg {n : ℕ} {p q : Fin n → ℝ}
    (hp : ∀ k, 0 ≤ p k) (hp_sum : ∑ k, p k = 1)
    (hq : ∀ k, 0 < q k) (hq_sum : ∑ k, q k = 1) :
    0 ≤ Model.kl p q := by
  have hterm : ∀ k : Fin n, p k - q k ≤ p k * Real.log (p k / q k) := by
    intro k
    rcases eq_or_lt_of_le (hp k) with h0 | hpos
    · rw [← h0]; simp; linarith [hq k]
    · have hlog := Real.log_le_sub_one_of_pos (div_pos (hq k) hpos)
      have hneg : Real.log (q k / p k) = -Real.log (p k / q k) := by
        rw [Real.log_div (ne_of_gt (hq k)) (ne_of_gt hpos),
            Real.log_div (ne_of_gt hpos) (ne_of_gt (hq k))]
        ring
      rw [hneg] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hpos)
      have hqp : p k * (q k / p k - 1) = q k - p k := by
        field_simp [ne_of_gt hpos]
      rw [hqp] at hmul
      linarith
  have hsum : ∑ k : Fin n, (p k - q k) ≤ ∑ k : Fin n, p k * Real.log (p k / q k) :=
    Finset.sum_le_sum (fun k _ => hterm k)
  rw [Finset.sum_sub_distrib, hp_sum, hq_sum, sub_self] at hsum
  exact hsum

/-- Pointwise rational lower bound behind Pinsker's inequality:
for all `u > 0`, `3 (u - 1)^2 / (2 u + 4) ≤ u log u - u + 1`. -/
private lemma pinsker_pointwise {u : ℝ} (hu : 0 < u) :
    3 * (u - 1) ^ 2 / (2 * u + 4) ≤ u * Real.log u - u + 1 := by
  -- Define g(x) = x log x - x + 1 - (3/2) * (x - 1)^2 / (x + 2).
  -- Then g'(x) = log x - (3/2) * (1 - 9 / (x + 2)^2) and
  -- g''(x) = 1/x - 27 / (x + 2)^3 = (x - 1)^2 (x + 8) / (x (x + 2)^3) ≥ 0 on (0, ∞).
  let g : ℝ → ℝ := fun x => x * Real.log x - x + 1 - 3 * (x - 1) ^ 2 / (2 * x + 4)
  let g' : ℝ → ℝ := fun x => Real.log x - (3 / 2) * (1 - 9 / (x + 2) ^ 2)
  have hg_deriv : ∀ x ∈ Set.Ioi (0 : ℝ), HasDerivAt g (g' x) x := by
    intro x hx
    have hxne : x ≠ 0 := ne_of_gt hx
    have h2ne : 2 * x + 4 ≠ 0 := by linarith [Set.mem_Ioi.mp hx]
    have hx2ne : x + 2 ≠ 0 := by linarith [Set.mem_Ioi.mp hx]
    have h1 : HasDerivAt (fun x => x * Real.log x) (1 * Real.log x + x * x⁻¹) x :=
      (hasDerivAt_id x).mul (Real.hasDerivAt_log hxne)
    have h2 : HasDerivAt (fun x => x * Real.log x - x + 1) (Real.log x) x := by
      have h1' := (h1.sub (hasDerivAt_id x)).add (hasDerivAt_const x (1 : ℝ))
      convert h1' using 1
      field_simp [hxne]
    have hnum : HasDerivAt (fun x => 3 * (x - 1) ^ 2) (6 * (x - 1)) x := by
      have hsq : HasDerivAt (fun x => (x - 1) ^ 2) (2 * (x - 1)) x := by
        convert ((hasDerivAt_id x).sub (hasDerivAt_const x (1 : ℝ))).pow 2 using 1
        simp only [id_eq]; ring
      convert hsq.const_mul (3 : ℝ) using 1
      ring
    have hden : HasDerivAt (fun x => 2 * x + 4) 2 x := by
      have := ((hasDerivAt_id x).const_mul (2 : ℝ)).add (hasDerivAt_const x (4 : ℝ))
      convert this using 1
      ring
    have hfrac := hnum.div hden h2ne
    have hdiff := h2.sub hfrac
    convert hdiff using 1
    simp only [g']
    field_simp [h2ne, hx2ne]
    ring
  have hg'_deriv : ∀ x ∈ Set.Ioi (0 : ℝ),
      HasDerivAt g' ((x - 1) ^ 2 * (x + 8) / (x * (x + 2) ^ 3)) x := by
    intro x hx
    have hxne : x ≠ 0 := ne_of_gt hx
    have hx2ne : x + 2 ≠ 0 := by linarith [Set.mem_Ioi.mp hx]
    have hlog := Real.hasDerivAt_log hxne
    have hpow : HasDerivAt (fun x => (x + 2) ^ 2) (2 * (x + 2)) x := by
      convert ((hasDerivAt_id x).add (hasDerivAt_const x (2 : ℝ))).pow 2 using 1
      simp only [id_eq]; ring
    have hinv : HasDerivAt (fun x => 9 / (x + 2) ^ 2)
        (-(9 * (2 * (x + 2))) / ((x + 2) ^ 2) ^ 2) x := by
      have hdiv := (hasDerivAt_const x (9 : ℝ)).div hpow (pow_ne_zero 2 hx2ne)
      convert hdiv using 1
      ring
    have hsub := (hasDerivAt_const x (1 : ℝ)).sub hinv
    have hmul := hsub.const_mul (3 / 2 : ℝ)
    have htot := hlog.sub hmul
    convert htot using 1
    field_simp [hxne, hx2ne]
    ring
  have hg'_mono : MonotoneOn g' (Set.Ioi (0 : ℝ)) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi (0 : ℝ))
    · exact fun x hx => (hg'_deriv x hx).continuousAt.continuousWithinAt
    · exact fun x hx => (hg'_deriv x (interior_subset hx)).hasDerivWithinAt
    · intro x hx
      have hxpos : 0 < x := Set.mem_Ioi.mp (interior_subset hx)
      positivity
  have hg'1 : g' 1 = 0 := by
    simp [g']
    norm_num
  have hg1 : g 1 = 0 := by
    simp [g]
  have hg_nonneg : 0 ≤ g u := by
    rcases le_or_gt 1 u with hge | hlt
    · -- On [1, u], g' ≥ g'(1) = 0, so g(1) ≤ g(u).
      have hmono : MonotoneOn g (Set.Ici (1 : ℝ)) := by
        apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (1 : ℝ))
        · exact fun x hx => (hg_deriv x (Set.mem_Ioi.mpr (lt_of_lt_of_le zero_lt_one hx))).continuousAt.continuousWithinAt
        · exact fun x hx => (hg_deriv x (Set.mem_Ioi.mpr (lt_of_lt_of_le zero_lt_one (interior_subset hx)))).hasDerivWithinAt
        · intro x hx
          have hx1 : (1 : ℝ) ≤ x := interior_subset hx
          rw [← hg'1]
          exact hg'_mono (Set.mem_Ioi.mpr zero_lt_one)
            (Set.mem_Ioi.mpr (lt_of_lt_of_le zero_lt_one hx1)) hx1
      rw [← hg1]
      exact hmono (Set.left_mem_Ici) hge hge
    · -- On (0, 1], g' ≤ g'(1) = 0, so g is antitone and g(u) ≥ g(1) = 0.
      have hanti : AntitoneOn g (Set.Ioc (0 : ℝ) 1) := by
        apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioc (0 : ℝ) 1)
        · exact fun x hx => (hg_deriv x hx.1).continuousAt.continuousWithinAt
        · exact fun x hx => (hg_deriv x (interior_subset hx).1).hasDerivWithinAt
        · intro x hx
          have hxmem := interior_subset hx
          rw [← hg'1]
          exact hg'_mono (Set.mem_Ioi.mpr hxmem.1) (Set.mem_Ioi.mpr zero_lt_one) hxmem.2
      rw [← hg1]
      exact hanti ⟨hu, le_of_lt hlt⟩ ⟨zero_lt_one, le_refl 1⟩ (le_of_lt hlt)
  dsimp only [g] at hg_nonneg
  linarith

/-- Exact Pinsker's inequality on a finite discrete simplex:
`(∑ k, |p_k - q_k|)^2 ≤ 2 D_KL(p ‖ q)`. -/
theorem pinsker_l1 {n : ℕ} {p q : Fin n → ℝ}
    (hp : ∀ k, 0 ≤ p k) (hp_sum : ∑ k, p k = 1)
    (hq : ∀ k, 0 < q k) (hq_sum : ∑ k, q k = 1) :
    (∑ k, |p k - q k|) ^ 2 ≤ 2 * Model.kl p q := by
  -- Step 1: For each k, (p_k - q_k)^2 / ((2/3) p_k + (4/3) q_k) ≤ p_k log (p_k / q_k) - p_k + q_k.
  let w : Fin n → ℝ := fun k => (2 / 3 : ℝ) * p k + (4 / 3 : ℝ) * q k
  have hw_pos : ∀ k, 0 < w k := fun k => by
    have hpk := hp k
    have hqk := hq k
    dsimp only [w]
    linarith
  have hterm : ∀ k, (p k - q k) ^ 2 / w k ≤ p k * Real.log (p k / q k) - p k + q k := by
    intro k
    rcases eq_or_lt_of_le (hp k) with h0 | hpos
    · rw [← h0]
      dsimp only [w]
      have hqk := hq k
      simp only [zero_sub, neg_sq, zero_div, Real.log_zero, mul_zero, sub_zero, zero_add]
      rw [div_le_iff₀ (by linarith)]
      nlinarith
    · have hpt := pinsker_pointwise (div_pos hpos (hq k))
      have hmul := mul_le_mul_of_nonneg_left hpt (le_of_lt (hq k))
      have hqk := ne_of_gt (hq k)
      have hwk := ne_of_gt (hw_pos k)
      have hden : 2 * (p k / q k) + 4 ≠ 0 := by
        have := div_pos hpos (hq k); linarith
      have hlhs : q k * (3 * (p k / q k - 1) ^ 2 / (2 * (p k / q k) + 4)) =
          (p k - q k) ^ 2 / w k := by
        have h24 : 2 * p k + 4 * q k ≠ 0 := by linarith [hq k]
        dsimp only [w]
        field_simp [hqk, hden, h24]
        ring
      have hrhs : q k * (p k / q k * Real.log (p k / q k) - p k / q k + 1) =
          p k * Real.log (p k / q k) - p k + q k := by
        field_simp [hqk]
      linarith
  have hsum_bound : ∑ k, (p k - q k) ^ 2 / w k ≤ Model.kl p q := by
    have hs := Finset.sum_le_sum (s := Finset.univ) (fun k _ => hterm k)
    have hr : ∑ k, (p k * Real.log (p k / q k) - p k + q k) = Model.kl p q := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, hp_sum, hq_sum]
      unfold Model.kl
      ring
    linarith
  have hw_sum : ∑ k, w k = 2 := by
    simp only [w, Finset.sum_add_distrib, ← Finset.mul_sum, hp_sum, hq_sum]
    norm_num
  -- Step 2: Cauchy-Schwarz on |p_k - q_k| = (|p_k - q_k| / √w_k) * √w_k.
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun k => |p k - q k| / Real.sqrt (w k))
    (fun k => Real.sqrt (w k))
  have hlhs_cs : ∑ k, |p k - q k| / Real.sqrt (w k) * Real.sqrt (w k) = ∑ k, |p k - q k| := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have hsq : Real.sqrt (w k) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hw_pos k))
    exact div_mul_cancel₀ _ hsq
  have hrhs1 : ∑ k, (|p k - q k| / Real.sqrt (w k)) ^ 2 = ∑ k, (p k - q k) ^ 2 / w k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [div_pow, sq_abs, Real.sq_sqrt (le_of_lt (hw_pos k))]
  have hrhs2 : ∑ k, (Real.sqrt (w k)) ^ 2 = 2 := by
    have : ∀ k, (Real.sqrt (w k)) ^ 2 = w k := fun k => Real.sq_sqrt (le_of_lt (hw_pos k))
    simp_rw [this]
    exact hw_sum
  rw [hlhs_cs, hrhs1, hrhs2] at hcs
  linarith

/-! ## Section 3: Proposition 1 (Log-concavity, identifiability, and uniqueness of the mode) -/

namespace Model

variable {K G : ℕ} (m : Model K G)

lemma simplex_convex : Convex ℝ m.Simplex := by
  intro x hx y hy a b ha hb hab
  refine ⟨fun k => add_nonneg (mul_nonneg ha (hx.1 k)) (mul_nonneg hb (hy.1 k)), ?_⟩
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
    ← Finset.mul_sum, hx.2, hy.2]
  rw [← add_mul, hab, one_mul]

lemma relIntSimplex_convex : Convex ℝ m.RelIntSimplex := by
  intro x hx y hy a b ha hb hab
  refine ⟨fun k => ?_, ?_⟩
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rcases eq_or_lt_of_le ha with ha0 | hapos
    · have hb1 : b = 1 := by linarith
      rw [← ha0, hb1]; simpa using hy.1 k
    · exact add_pos_of_pos_of_nonneg (mul_pos hapos (hx.1 k)) (mul_nonneg hb (le_of_lt (hy.1 k)))
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
      ← Finset.mul_sum, hx.2, hy.2]
    rw [← add_mul, hab, one_mul]

lemma simplex_isCompact : IsCompact m.Simplex := by
  have hbox : IsCompact (Set.pi Set.univ fun _ : Fin K => Set.Icc (0 : ℝ) m.τ) :=
    isCompact_univ_pi (fun _ => isCompact_Icc)
  have hsub : m.Simplex ⊆ Set.pi Set.univ fun _ : Fin K => Set.Icc (0 : ℝ) m.τ := by
    intro π hπ k _
    refine ⟨hπ.1 k, ?_⟩
    rw [← hπ.2]
    exact Finset.single_le_sum (fun j _ => hπ.1 j) (Finset.mem_univ k)
  have hclosed : IsClosed m.Simplex := by
    have h1 : IsClosed { π : Fin K → ℝ | ∀ k, 0 ≤ π k } := by
      have : { π : Fin K → ℝ | ∀ k, 0 ≤ π k } = ⋂ k : Fin K, { π | 0 ≤ π k } := by
        ext π; simp
      rw [this]
      exact isClosed_iInter fun k => isClosed_le continuous_const (continuous_apply k)
    have h2 : IsClosed { π : Fin K → ℝ | ∑ k, π k = m.τ } :=
      isClosed_eq (continuous_finset_sum _ fun k _ => continuous_apply k) continuous_const
    exact h1.inter h2
  exact hbox.of_isClosed_subset hclosed hsub

lemma d_continuous (g : Fin G) : Continuous (fun π => m.d π g) := by
  unfold d
  exact (continuous_finset_sum _ fun k _ => (continuous_apply k).mul continuous_const).add
    continuous_const

lemma ell_continuousOn : ContinuousOn m.ell m.Simplex := by
  unfold ell
  refine continuousOn_finset_sum _ fun g _ => ?_
  refine continuousOn_const.mul ?_
  exact ContinuousOn.log (m.d_continuous g).continuousOn (fun π hπ => ne_of_gt (m.d_pos hπ g))

/-- First-order directional derivative of `ℓ` along `t ↦ π + t • v` at `t = 0`. -/
theorem hasDerivAt_ell_line {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (v : Fin K → ℝ) :
    HasDerivAt (fun t : ℝ => m.ell (π + t • v)) (∑ k, v k * m.grad π k) 0 := by
  have hterm : ∀ g : Fin G,
      HasDerivAt (fun t : ℝ => m.X g * Real.log (m.d (π + t • v) g))
        (m.X g * ((∑ k, v k * m.A k g) / m.d π g)) 0 := by
    intro g
    have hd : HasDerivAt (fun t : ℝ => m.d (π + t • v) g) (∑ k, v k * m.A k g) 0 := by
      have heq : (fun t : ℝ => m.d (π + t • v) g) =
          fun t => m.d π g + t * (∑ k, v k * m.A k g) := by
        ext t
        simp only [d, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul,
          Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
        ring
      rw [heq]
      have h := (hasDerivAt_const (0 : ℝ) (m.d π g)).add
        ((hasDerivAt_id (0 : ℝ)).mul_const (∑ k, v k * m.A k g))
      simpa using h
    have hd0 : m.d (π + (0 : ℝ) • v) g ≠ 0 := by
      simpa using ne_of_gt (m.d_pos hπ g)
    have hlog := hd.log hd0
    simpa [zero_smul, add_zero] using hlog.const_mul (m.X g)
  have hsum := HasDerivAt.sum (u := Finset.univ) (fun g _ => hterm g)
  convert hsum using 1
  unfold grad
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun g _ => ?_)
  rw [Finset.sum_div, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun k _ => by ring)

/-- **Bonus (not needed by the direct `log`-concavity proof in `main.tex`):**
Exact second directional derivative (Hessian quadratic form) of `ℓ`:
`v^T ∇²ℓ(π) v = - ∑ g, (X_g / d_g(π)^2) (∑ k, v_k A_{kg})^2 ≤ 0`. -/
theorem hasDerivAt_grad_line {π : Fin K → ℝ} (hπ : π ∈ m.Simplex) (v : Fin K → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ k, v k * m.grad (π + t • v) k)
      (-∑ g, m.X g / (m.d π g) ^ 2 * (∑ k, v k * m.A k g) ^ 2) 0 := by
  have heq : (fun t : ℝ => ∑ k, v k * m.grad (π + t • v) k) =
      fun t => ∑ g, m.X g * (∑ k, v k * m.A k g) / m.d (π + t • v) g := by
    ext t
    unfold grad
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [heq]
  have hterm : ∀ g : Fin G,
      HasDerivAt (fun t : ℝ => m.X g * (∑ k, v k * m.A k g) / m.d (π + t • v) g)
        (-(m.X g / (m.d π g) ^ 2 * (∑ k, v k * m.A k g) ^ 2)) 0 := by
    intro g
    have hd : HasDerivAt (fun t : ℝ => m.d (π + t • v) g) (∑ k, v k * m.A k g) 0 := by
      have heqd : (fun t : ℝ => m.d (π + t • v) g) =
          fun t => m.d π g + t * (∑ k, v k * m.A k g) := by
        ext t
        simp only [d, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul,
          Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
        ring
      rw [heqd]
      have h := (hasDerivAt_const (0 : ℝ) (m.d π g)).add
        ((hasDerivAt_id (0 : ℝ)).mul_const (∑ k, v k * m.A k g))
      simpa using h
    have hd0 : m.d (π + (0 : ℝ) • v) g ≠ 0 := by
      simpa using ne_of_gt (m.d_pos hπ g)
    have hdiv := (hasDerivAt_const (0 : ℝ) (m.X g * ∑ k, v k * m.A k g)).div hd hd0
    convert hdiv using 1
    simp only [zero_smul, add_zero, zero_mul, zero_sub]
    ring
  have hsum := HasDerivAt.sum (u := Finset.univ) (fun g _ => hterm g)
  simpa [Finset.sum_neg_distrib] using hsum

/-- First-order concavity inequality: `ℓ(u) - ℓ(π) ≤ ∇ℓ(π)^T (u - π)` for all `π, u ∈ S(τ)`. -/
theorem ell_le_tangent {π u : Fin K → ℝ} (hπ : π ∈ m.Simplex) (hu : u ∈ m.Simplex) :
    m.ell u - m.ell π ≤ ∑ k, (u k - π k) * m.grad π k := by
  have h1 : m.ell u - m.ell π = ∑ g, m.X g * Real.log (m.d u g / m.d π g) := by
    unfold ell
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    rw [Real.log_div (ne_of_gt (m.d_pos hu g)) (ne_of_gt (m.d_pos hπ g))]
    ring
  have h2 : ∑ g, m.X g * Real.log (m.d u g / m.d π g) ≤
      ∑ g, m.X g * (m.d u g / m.d π g - 1) := by
    refine Finset.sum_le_sum (fun g _ => ?_)
    exact mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (m.d_pos hu g) (m.d_pos hπ g)))
      (m.hX_nonneg g)
  have h3 : ∑ g, m.X g * (m.d u g / m.d π g - 1) = ∑ k, (u k - π k) * m.grad π k := by
    unfold grad
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    have hd := ne_of_gt (m.d_pos hπ g)
    have hdiff := m.d_sub u π g
    have hsum : ∑ k, (u k - π k) * (m.X g * m.A k g / m.d π g) =
        m.X g * (∑ k, (u k - π k) * m.A k g) / m.d π g := by
      rw [Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl (fun k _ => by ring)
    rw [hsum, ← hdiff]
    field_simp [hd]
  linarith

/-- **Proposition 1 (Part 1a):** `ℓ` is concave on the closed simplex `S(τ)`. -/
theorem ell_concave : ConcaveOn ℝ m.Simplex m.ell := by
  refine ⟨m.simplex_convex, ?_⟩
  intro x hx y hy a b ha hb hab
  unfold ell
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun g _ => ?_)
  rw [m.d_convex_comb x y a b hab g]
  have hlog := strictConcaveOn_log_Ioi.concaveOn.2
    (Set.mem_Ioi.mpr (m.d_pos hx g)) (Set.mem_Ioi.mpr (m.d_pos hy g)) ha hb hab
  simp only [smul_eq_mul] at hlog
  have hmul := mul_le_mul_of_nonneg_left hlog (m.hX_nonneg g)
  linarith

/-- **Proposition 1 (Part 1b, Exact iff strict-concavity criterion):**
`ℓ` is strictly concave on `S(τ)` if and only if `ker(A_{·, G_n}^T) ∩ 1^⊥ = {0}`. -/
theorem strictConcaveOn_ell_iff :
    StrictConcaveOn ℝ m.Simplex m.ell ↔ m.Identifiable := by
  constructor
  · -- (→) Strict concavity implies Identifiable.
    intro hsc v hv hzero
    by_contra hvne
    have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr m.hK
    let w₀ := m.uniformPoint
    have hw₀ : w₀ ∈ m.RelIntSimplex := m.uniformPoint_mem_relInt
    -- Choose ε > 0 small enough that w₀ ± ε • v ∈ S(τ).
    have hbound : ∃ ε : ℝ, 0 < ε ∧ ∀ k, ε * |v k| ≤ m.τ / (K : ℝ) := by
      let Mv : ℝ := 1 + ∑ k, |v k|
      have hMv : 0 < Mv := by
        have : 0 ≤ ∑ k, |v k| := Finset.sum_nonneg (fun k _ => abs_nonneg _)
        dsimp only [Mv]
        linarith
      refine ⟨(m.τ / (K : ℝ)) / Mv, div_pos (div_pos m.hτ_pos hKpos) hMv, fun k => ?_⟩
      have hle : |v k| ≤ Mv := by
        have h1 : |v k| ≤ ∑ j, |v j| :=
          Finset.single_le_sum (fun j _ => abs_nonneg (v j)) (Finset.mem_univ k)
        dsimp only [Mv]
        linarith
      calc
        (m.τ / (K : ℝ)) / Mv * |v k|
            ≤ (m.τ / (K : ℝ)) / Mv * Mv :=
              mul_le_mul_of_nonneg_left hle (le_of_lt (div_pos (div_pos m.hτ_pos hKpos) hMv))
        _ = m.τ / (K : ℝ) := div_mul_cancel₀ _ (ne_of_gt hMv)
    obtain ⟨ε, hε, hεb⟩ := hbound
    let u : Fin K → ℝ := w₀ + ε • v
    let w : Fin K → ℝ := w₀ - ε • v
    have hu : u ∈ m.Simplex := by
      refine ⟨fun k => ?_, ?_⟩
      · simp only [u, w₀, uniformPoint, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        have := hεb k
        have h1 : -(ε * |v k|) ≤ ε * v k := by
          rw [← mul_neg]
          exact mul_le_mul_of_nonneg_left (neg_abs_le (v k)) (le_of_lt hε)
        linarith
      · simp only [u, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
          ← Finset.mul_sum, hw₀.2, hv, mul_zero, add_zero]
    have hw : w ∈ m.Simplex := by
      refine ⟨fun k => ?_, ?_⟩
      · simp only [w, w₀, uniformPoint, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        have := hεb k
        have h1 : ε * v k ≤ ε * |v k| :=
          mul_le_mul_of_nonneg_left (le_abs_self (v k)) (le_of_lt hε)
        linarith
      · simp only [w, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_sub_distrib,
          ← Finset.mul_sum, hw₀.2, hv, mul_zero, sub_zero]
    have huw : u ≠ w := by
      intro heq
      apply hvne
      ext k
      have hk := congr_fun heq k
      simp only [u, w, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at hk
      have h2 : 2 * ε * v k = 0 := by linarith
      have : (2 * ε) ≠ 0 := by linarith
      exact (mul_eq_zero.mp h2).resolve_left this
    have hmid : (1 / 2 : ℝ) • u + (1 / 2 : ℝ) • w = w₀ := by
      ext k
      simp only [u, w, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    have hstrict := hsc.2 hu hw huw (by norm_num : (0 : ℝ) < 1 / 2)
      (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
    rw [hmid] at hstrict
    have hell_u : m.ell u = m.ell w₀ := by
      unfold ell
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rcases eq_or_lt_of_le (m.hX_nonneg g) with hX0 | hXpos
      · rw [← hX0]; simp
      · congr 2
        have hdu : m.d u g - m.d w₀ g = 0 := by
          rw [m.d_sub]
          have : ∑ k, (u k - w₀ k) * m.A k g = ε * ∑ k, v k * m.A k g := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            simp only [u, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
            ring
          rw [this, hzero g hXpos, mul_zero]
        linarith
    have hell_w : m.ell w = m.ell w₀ := by
      unfold ell
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rcases eq_or_lt_of_le (m.hX_nonneg g) with hX0 | hXpos
      · rw [← hX0]; simp
      · congr 2
        have hdw : m.d w g - m.d w₀ g = 0 := by
          rw [m.d_sub]
          have : ∑ k, (w k - w₀ k) * m.A k g = -ε * ∑ k, v k * m.A k g := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            simp only [w, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
            ring
          rw [this, hzero g hXpos, mul_zero]
        linarith
    rw [hell_u, hell_w] at hstrict
    simp only [smul_eq_mul] at hstrict
    linarith
  · -- (←) Identifiable implies StrictConcaveOn.
    intro hident
    refine ⟨m.simplex_convex, ?_⟩
    intro x hx y hy hxy a b ha hb hab
    have hvsum : ∑ k, (x k - y k) = 0 := by
      rw [Finset.sum_sub_distrib, hx.2, hy.2, sub_self]
    have hvne : (fun k => x k - y k) ≠ 0 := by
      intro h0
      apply hxy
      ext k
      have hk := congr_fun h0 k
      simp only [Pi.zero_apply] at hk
      linarith
    have hex : ∃ g : Fin G, 0 < m.X g ∧ m.d x g ≠ m.d y g := by
      by_contra h
      push_neg at h
      apply hvne
      apply hident _ hvsum
      intro g hg
      have hdg : m.d x g = m.d y g := h g hg
      rw [← m.d_sub, hdg, sub_self]
    obtain ⟨g₀, hg₀_pos, hg₀_ne⟩ := hex
    unfold ell
    simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_lt_sum (fun g _ => ?_) ⟨g₀, Finset.mem_univ g₀, ?_⟩
    · rw [m.d_convex_comb x y a b hab g]
      have hlog := strictConcaveOn_log_Ioi.concaveOn.2
        (Set.mem_Ioi.mpr (m.d_pos hx g)) (Set.mem_Ioi.mpr (m.d_pos hy g))
        (le_of_lt ha) (le_of_lt hb) hab
      simp only [smul_eq_mul] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (m.hX_nonneg g)
      linarith
    · rw [m.d_convex_comb x y a b hab g₀]
      have hlog := strictConcaveOn_log_Ioi.2
        (Set.mem_Ioi.mpr (m.d_pos hx g₀)) (Set.mem_Ioi.mpr (m.d_pos hy g₀))
        hg₀_ne ha hb hab
      simp only [smul_eq_mul] at hlog
      have hmul := mul_lt_mul_of_pos_left hlog hg₀_pos
      linarith

/-- Linear-algebra equivalence: `Identifiable` holds iff the augmented transpose map
`v ↦ (A_{·, G_n}^T v, 1^T v)` is injective (equivalently `rank([A_{·, G_n}  1]) = K`). -/
theorem identifiable_iff_augmented_injective :
    m.Identifiable ↔
      Function.Injective
        (fun v : Fin K → ℝ => (fun g : {g : Fin G // 0 < m.X g} => ∑ k, v k * m.A k g.1,
          ∑ k, v k)) := by
  constructor
  · intro hident v₁ v₂ heq
    have hpair := Prod.mk.inj heq
    have hsum : ∑ k, (v₁ k - v₂ k) = 0 := by
      rw [Finset.sum_sub_distrib, hpair.2, sub_self]
    have hA : ∀ g, 0 < m.X g → ∑ k, (v₁ k - v₂ k) * m.A k g = 0 := by
      intro g hg
      have hg' := congr_fun hpair.1 ⟨g, hg⟩
      simp_rw [sub_mul, Finset.sum_sub_distrib]
      linarith
    have h0 := hident (fun k => v₁ k - v₂ k) hsum hA
    ext k
    have hk := congr_fun h0 k
    simp only [Pi.zero_apply] at hk
    linarith
  · intro hinj v hv hzero
    apply hinj
    refine Prod.ext ?_ ?_
    · ext ⟨g, hg⟩
      simpa using hzero g hg
    · simpa using hv

/-- Full row rank of `A_{·, G_n}` (injectivity of `v ↦ A_{·, G_n}^T v`) is sufficient
for `Identifiable`. -/
theorem identifiable_of_row_injective
    (h : Function.Injective (fun v : Fin K → ℝ =>
      fun g : {g : Fin G // 0 < m.X g} => ∑ k, v k * m.A k g.1)) :
    m.Identifiable := by
  intro v _ hzero
  apply h
  ext ⟨g, hg⟩
  simpa using hzero g hg

/-- **Proposition 1 (Part 1c):** Existence of a global maximizer on `S(τ)` and convexity
of the maximizer set. -/
theorem exists_global_maximizer :
    ∃ πstar ∈ m.Simplex, ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar :=
  m.simplex_isCompact.exists_isMaxOn ⟨m.uniformPoint, m.uniformPoint_mem_simplex⟩
    m.ell_continuousOn

theorem maximizer_set_convex :
    Convex ℝ { π ∈ m.Simplex | ∀ u ∈ m.Simplex, m.ell u ≤ m.ell π } := by
  intro x hx y hy a b ha hb hab
  refine ⟨m.simplex_convex hx.1 hy.1 ha hb hab, fun u hu => ?_⟩
  have h1 := m.ell_concave.2 hx.1 hy.1 ha hb hab
  have hux := hx.2 u hu
  have huy := hy.2 u hu
  simp only [smul_eq_mul] at h1
  have hcomb : m.ell u = a * m.ell u + b * m.ell u := by
    rw [← add_mul, hab, one_mul]
  nlinarith

/-- **Proposition 1 (Part 1d):** Under `Identifiable`, `ℓ` attains a unique global mode
`π^* ∈ S(τ)` (possibly on a boundary face). -/
theorem exists_unique_global_maximizer (hident : m.Identifiable) :
    ∃! πstar, πstar ∈ m.Simplex ∧ ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar := by
  obtain ⟨πstar, hmem, hmax⟩ := m.exists_global_maximizer
  refine ⟨πstar, ⟨hmem, hmax⟩, ?_⟩
  intro u ⟨humem, humax⟩
  by_contra hne
  have hsc := (m.strictConcaveOn_ell_iff.mpr hident).2
    humem hmem hne (by norm_num : (0 : ℝ) < 1 / 2)
    (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  have hmid_mem : (1 / 2 : ℝ) • u + (1 / 2 : ℝ) • πstar ∈ m.Simplex :=
    m.simplex_convex humem hmem (by norm_num) (by norm_num) (by norm_num)
  have hle := hmax _ hmid_mem
  have heq : m.ell u = m.ell πstar := le_antisymm (hmax u humem) (humax πstar hmem)
  simp only [smul_eq_mul, heq] at hsc
  linarith

/-- **Remark on non-uniform priors (`α > 1`):** For `α > 1`, the conditional log-posterior
`ℓ(π) + (α - 1) ∑ k, log(π_k / τ)` is strictly concave on `ri(S(τ))` regardless of
the rank of `A`. -/
theorem strictConcaveOn_logPost {α : ℝ} (hα : 1 < α) :
    StrictConcaveOn ℝ m.RelIntSimplex (m.logPost α) := by
  refine ⟨m.relIntSimplex_convex, ?_⟩
  intro x hx y hy hxy a b ha hb hab
  have hell := m.ell_concave.2 (m.relInt_subset_simplex hx) (m.relInt_subset_simplex hy)
    (le_of_lt ha) (le_of_lt hb) hab
  have hne_coord : ∃ k : Fin K, x k ≠ y k := by
    by_contra h
    push_neg at h
    exact hxy (funext h)
  obtain ⟨k₀, hk₀⟩ := hne_coord
  have hprior : a * (∑ k, Real.log (x k / m.τ)) + b * (∑ k, Real.log (y k / m.τ)) <
      ∑ k, Real.log (((a • x + b • y) k) / m.τ) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_lt_sum (fun k _ => ?_) ⟨k₀, Finset.mem_univ k₀, ?_⟩
    · have hlog := strictConcaveOn_log_Ioi.concaveOn.2
        (Set.mem_Ioi.mpr (div_pos (hx.1 k) m.hτ_pos))
        (Set.mem_Ioi.mpr (div_pos (hy.1 k) m.hτ_pos))
        (le_of_lt ha) (le_of_lt hb) hab
      have harg : (a • x + b • y) k / m.τ = a * (x k / m.τ) + b * (y k / m.τ) := by
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      rw [harg]
      simpa [smul_eq_mul] using hlog
    · have hneq : x k₀ / m.τ ≠ y k₀ / m.τ := by
        intro heq
        exact hk₀ ((div_left_inj' (ne_of_gt m.hτ_pos)).mp heq)
      have hlog := strictConcaveOn_log_Ioi.2
        (Set.mem_Ioi.mpr (div_pos (hx.1 k₀) m.hτ_pos))
        (Set.mem_Ioi.mpr (div_pos (hy.1 k₀) m.hτ_pos))
        hneq ha hb hab
      have harg : (a • x + b • y) k₀ / m.τ = a * (x k₀ / m.τ) + b * (y k₀ / m.τ) := by
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      rw [harg]
      simpa [smul_eq_mul] using hlog
  have hα' : 0 < α - 1 := sub_pos.mpr hα
  unfold logPost
  simp only [smul_eq_mul] at hell ⊢
  nlinarith

/-- **Remark on non-uniform priors (`α > 1`):** For `α > 1`, the continuous posterior density
`postDensity α` is continuous on `S(τ)`, equals `exp(logPost α π) > 0` on `ri(S(τ))`,
vanishes on the boundary `S(τ) \ ri(S(τ))`, and attains a unique global mode in `ri(S(τ))`. -/
lemma postDensity_eq_exp_logPost {α : ℝ} {π : Fin K → ℝ} (hπ : π ∈ m.RelIntSimplex) :
    m.postDensity α π = Real.exp (m.logPost α π) := by
  unfold postDensity logPost ell
  rw [Real.exp_add, Real.exp_sum, Finset.mul_sum, Real.exp_sum]
  congr 1
  · refine Finset.prod_congr rfl (fun g _ => ?_)
    rw [Real.rpow_def_of_pos (m.d_pos (m.relInt_subset_simplex hπ) g), mul_comm]
  · refine Finset.prod_congr rfl (fun k _ => ?_)
    rw [Real.rpow_def_of_pos (div_pos (hπ.1 k) m.hτ_pos), mul_comm]

lemma postDensity_boundary_eq_zero {α : ℝ} (hα : 1 < α) {π : Fin K → ℝ}
    (hπ : π ∈ m.Simplex) (hnot : π ∉ m.RelIntSimplex) :
    m.postDensity α π = 0 := by
  have hex : ∃ k : Fin K, π k = 0 := by
    by_contra h
    push_neg at h
    exact hnot ⟨fun k => lt_of_le_of_ne (hπ.1 k) (Ne.symm (h k)), hπ.2⟩
  obtain ⟨k₀, hk₀⟩ := hex
  unfold postDensity
  have hzero : ∏ k, (π k / m.τ) ^ (α - 1) = 0 := by
    refine Finset.prod_eq_zero (Finset.mem_univ k₀) ?_
    rw [hk₀, zero_div, Real.zero_rpow (ne_of_gt (sub_pos.mpr hα))]
  rw [hzero, mul_zero]

lemma postDensity_continuousOn {α : ℝ} (hα : 1 < α) :
    ContinuousOn (m.postDensity α) m.Simplex := by
  unfold postDensity
  refine ContinuousOn.mul ?_ ?_
  · refine continuousOn_finset_prod _ fun g _ => ?_
    exact ContinuousOn.rpow_const (m.d_continuous g).continuousOn
      (fun π hπ => Or.inl (ne_of_gt (m.d_pos hπ g)))
  · refine continuousOn_finset_prod _ fun k _ => ?_
    have hcont : ContinuousOn (fun π : Fin K → ℝ => π k / m.τ) m.Simplex :=
      ((continuous_apply (π := fun _ : Fin K => ℝ) k).div_const m.τ).continuousOn
    exact ContinuousOn.rpow_const hcont
      (fun _ _ => Or.inr (le_of_lt (sub_pos.mpr hα)))

theorem exists_unique_interior_mode_alpha_gt_one {α : ℝ} (hα : 1 < α) :
    ∃! πstar, πstar ∈ m.RelIntSimplex ∧
      ∀ π ∈ m.RelIntSimplex, m.logPost α π ≤ m.logPost α πstar := by
  obtain ⟨πstar, hmem, hmax⟩ :=
    m.simplex_isCompact.exists_isMaxOn ⟨m.uniformPoint, m.uniformPoint_mem_simplex⟩
      (m.postDensity_continuousOn hα)
  have hrel : πstar ∈ m.RelIntSimplex := by
    by_contra hnot
    have h0 := m.postDensity_boundary_eq_zero hα hmem hnot
    have hpos : 0 < m.postDensity α m.uniformPoint := by
      rw [m.postDensity_eq_exp_logPost m.uniformPoint_mem_relInt]
      exact Real.exp_pos _
    have hle : m.postDensity α m.uniformPoint ≤ m.postDensity α πstar :=
      hmax m.uniformPoint_mem_simplex
    linarith
  have hmax_log : ∀ π ∈ m.RelIntSimplex, m.logPost α π ≤ m.logPost α πstar := by
    intro π hπ
    have hle : m.postDensity α π ≤ m.postDensity α πstar :=
      hmax (m.relInt_subset_simplex hπ)
    rw [m.postDensity_eq_exp_logPost hπ, m.postDensity_eq_exp_logPost hrel] at hle
    exact Real.exp_le_exp.mp hle
  refine ⟨πstar, ⟨hrel, hmax_log⟩, ?_⟩
  rintro u ⟨hurel, humax⟩
  by_contra hne
  have hsc := (m.strictConcaveOn_logPost hα).2
    hurel hrel hne (by norm_num : (0 : ℝ) < 1 / 2)
    (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  have hmid : (1 / 2 : ℝ) • u + (1 / 2 : ℝ) • πstar ∈ m.RelIntSimplex :=
    m.relIntSimplex_convex hurel hrel (by norm_num) (by norm_num) (by norm_num)
  have hle := hmax_log _ hmid
  have heq : m.logPost α u = m.logPost α πstar :=
    le_antisymm (hmax_log u hurel) (humax πstar hrel)
  simp only [smul_eq_mul, heq] at hsc
  linarith

/-! ## Section 4: Proposition 2 (EM equivalence, KL-Lyapunov descent, and convergence) -/

/-! ### Part 4.1: Positive-start invariance and exact EM monotone ascent -/

theorem emStep_mem_relInt {π : Fin K → ℝ} (hπ : π ∈ m.RelIntSimplex) :
    m.emStep π ∈ m.RelIntSimplex := by
  have hM : 0 < m.M π := m.M_pos (m.relInt_subset_simplex hπ)
  refine ⟨fun k => div_pos (mul_pos m.hτ_pos (m.Zhat_pos hπ k)) hM, ?_⟩
  unfold emStep
  rw [← Finset.sum_div, ← Finset.mul_sum]
  change m.τ * m.M π / m.M π = m.τ
  exact mul_div_cancel_right₀ m.τ (ne_of_gt hM)

theorem emIter_mem_relInt {π₀ : Fin K → ℝ} (hπ₀ : π₀ ∈ m.RelIntSimplex) (t : ℕ) :
    m.emIter π₀ t ∈ m.RelIntSimplex := by
  induction t with
  | zero => exact hπ₀
  | succ t ih =>
    simpa [emIter, Function.iterate_succ_apply'] using m.emStep_mem_relInt ih

lemma emIter_succ (π₀ : Fin K → ℝ) (t : ℕ) :
    m.emIter π₀ (t + 1) = m.emStep (m.emIter π₀ t) :=
  Function.iterate_succ_apply' m.emStep t π₀

/-- Expected complete-data log-likelihood surrogate `Q(π | πt) = ∑ k, Ẑ_k(πt) log π_k`. -/
def Q (π πt : Fin K → ℝ) : ℝ :=
  ∑ k, m.Zhat πt k * Real.log (π k)

/-- Exact M-step optimality: `emStep πt` maximizes `Q(· | πt)` over `ri(S(τ))`. -/
theorem emStep_maximizes_Q {πt π : Fin K → ℝ}
    (hπt : πt ∈ m.RelIntSimplex) (hπ : π ∈ m.RelIntSimplex) :
    m.Q π πt ≤ m.Q (m.emStep πt) πt := by
  have hM : 0 < m.M πt := m.M_pos (m.relInt_subset_simplex hπt)
  have hnext := m.emStep_mem_relInt hπt
  have hdiff : m.Q (m.emStep πt) πt - m.Q π πt =
      m.M πt * Model.kl (m.normW (m.emStep πt)) (m.normW π) := by
    unfold Q Model.kl normW emStep
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have hτ := ne_of_gt m.hτ_pos
    have hMne := ne_of_gt hM
    have hZ := ne_of_gt (m.Zhat_pos hπt k)
    have hπk := ne_of_gt (hπ.1 k)
    have h1 : m.τ * m.Zhat πt k / m.M πt / m.τ = m.Zhat πt k / m.M πt := by
      field_simp [hτ, hMne]; ring
    have h2 : (m.τ * m.Zhat πt k / m.M πt / m.τ) / (π k / m.τ) =
        (m.τ * m.Zhat πt k / m.M πt) / π k := by
      field_simp [hτ, hMne, hπk]; ring
    rw [h2, h1, Real.log_div (div_ne_zero (mul_ne_zero hτ hZ) hMne) hπk]
    field_simp [hMne]
    ring
  have hkl := kl_nonneg (fun k => m.normW_nonneg (m.relInt_subset_simplex hnext) k)
    (m.normW_sum (m.relInt_subset_simplex hnext))
    (fun k => m.normW_pos hπ k) (m.normW_sum (m.relInt_subset_simplex hπ))
  have hnonneg : 0 ≤ m.M πt * Model.kl (m.normW (m.emStep πt)) (m.normW π) :=
    mul_nonneg (le_of_lt hM) hkl
  linarith

/-- Exact EM minorization inequality: `ℓ(π) - ℓ(πt) ≥ Q(π | πt) - Q(πt | πt)`. -/
theorem em_minorization {πt π : Fin K → ℝ}
    (hπt : πt ∈ m.RelIntSimplex) (hπ : π ∈ m.RelIntSimplex) :
    m.Q π πt - m.Q πt πt ≤ m.ell π - m.ell πt := by
  have hπts := m.relInt_subset_simplex hπt
  have hπs := m.relInt_subset_simplex hπ
  have hgene : ∀ g : Fin G,
      ∑ k, (πt k * m.A k g / m.d πt g) * Real.log (π k / πt k) ≤
        Real.log (m.d π g / m.d πt g) := by
    intro g
    have hd := m.d_pos hπts g
    -- Index weights over Option (Fin K): `some k` for component k, `none` for background b_g.
    let w : Option (Fin K) → ℝ
      | some k => πt k * m.A k g / m.d πt g
      | none => m.b g / m.d πt g
    let x : Option (Fin K) → ℝ
      | some k => π k / πt k
      | none => 1
    have hw_nonneg : ∀ i ∈ (Finset.univ : Finset (Option (Fin K))), 0 ≤ w i := by
      intro i _
      cases i with
      | none => exact div_nonneg (m.hb_nonneg g) (le_of_lt hd)
      | some k =>
        exact div_nonneg (mul_nonneg (le_of_lt (hπt.1 k)) (le_of_lt (m.hA_pos k g))) (le_of_lt hd)
    have hw_sum : ∑ i ∈ (Finset.univ : Finset (Option (Fin K))), w i = 1 := by
      rw [Fintype.sum_option]
      simp only [w]
      rw [← Finset.sum_div, add_comm, ← add_div]
      exact div_self (ne_of_gt hd)
    have hx_pos : ∀ i ∈ (Finset.univ : Finset (Option (Fin K))), 0 < w i → 0 < x i := by
      intro i _ _
      cases i with
      | none => norm_num [x]
      | some k => exact div_pos (hπ.1 k) (hπt.1 k)
    have hj := sum_mul_log_le_log_sum Finset.univ w x hw_nonneg hw_sum hx_pos
    rw [Fintype.sum_option, Fintype.sum_option] at hj
    simp only [w, x, Real.log_one, mul_zero, zero_add, mul_one] at hj
    have harg : m.b g / m.d πt g + ∑ k, πt k * m.A k g / m.d πt g * (π k / πt k) =
        m.d π g / m.d πt g := by
      have hterm : ∀ k, πt k * m.A k g / m.d πt g * (π k / πt k) =
          π k * m.A k g / m.d πt g := fun k => by
        have hwk := ne_of_gt (hπt.1 k)
        field_simp [hwk]; ring
      simp_rw [hterm, ← Finset.sum_div]
      rw [add_comm, ← add_div]
      rfl
    rw [harg] at hj
    exact hj
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun g _ =>
    mul_le_mul_of_nonneg_left (hgene g) (m.hX_nonneg g))
  have hlhs : ∑ g, m.X g * ∑ k, (πt k * m.A k g / m.d πt g) * Real.log (π k / πt k) =
      m.Q π πt - m.Q πt πt := by
    unfold Q Zhat grad
    rw [← Finset.sum_sub_distrib]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [← mul_sub, ← Real.log_div (ne_of_gt (hπ.1 k)) (ne_of_gt (hπt.1 k)),
      Finset.sum_mul]
    refine Finset.sum_congr rfl (fun g _ => by ring)
  have hrhs : ∑ g, m.X g * Real.log (m.d π g / m.d πt g) = m.ell π - m.ell πt := by
    unfold ell
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    rw [Real.log_div (ne_of_gt (m.d_pos hπs g)) (ne_of_gt (m.d_pos hπts g))]
    ring
  linarith

/-- **Proposition 2 (Part 1):** Quantitative EM monotone ascent:
`ℓ(π^{(t+1)}) - ℓ(π^{(t)}) ≥ M^{(t)} D_KL(π̃^{(t+1)} ‖ π̃^{(t)}) ≥ 0`. -/
theorem emStep_ascent {πt : Fin K → ℝ} (hπt : πt ∈ m.RelIntSimplex) :
    m.M πt * Model.kl (m.normW (m.emStep πt)) (m.normW πt) ≤
      m.ell (m.emStep πt) - m.ell πt := by
  have hnext := m.emStep_mem_relInt hπt
  have hM := m.M_pos (m.relInt_subset_simplex hπt)
  have hmin := m.em_minorization hπt hnext
  have hqeq : m.Q (m.emStep πt) πt - m.Q πt πt =
      m.M πt * Model.kl (m.normW (m.emStep πt)) (m.normW πt) := by
    unfold Q Model.kl normW emStep
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have hτ := ne_of_gt m.hτ_pos
    have hMne := ne_of_gt hM
    have hZ := ne_of_gt (m.Zhat_pos hπt k)
    have hπk := ne_of_gt (hπt.1 k)
    have h1 : m.τ * m.Zhat πt k / m.M πt / m.τ = m.Zhat πt k / m.M πt := by
      field_simp [hτ, hMne]; ring
    have h2 : (m.τ * m.Zhat πt k / m.M πt / m.τ) / (πt k / m.τ) =
        (m.τ * m.Zhat πt k / m.M πt) / πt k := by
      field_simp [hτ, hMne, hπk]; ring
    rw [h2, h1, Real.log_div (div_ne_zero (mul_ne_zero hτ hZ) hMne) hπk]
    field_simp [hMne]
    ring
  linarith

theorem emStep_monotone {πt : Fin K → ℝ} (hπt : πt ∈ m.RelIntSimplex) :
    m.ell πt ≤ m.ell (m.emStep πt) := by
  have hnext := m.emStep_mem_relInt hπt
  have hM := m.M_pos (m.relInt_subset_simplex hπt)
  have hkl := kl_nonneg (fun k => m.normW_nonneg (m.relInt_subset_simplex hnext) k)
    (m.normW_sum (m.relInt_subset_simplex hnext))
    (fun k => m.normW_pos hπt k) (m.normW_sum (m.relInt_subset_simplex hπt))
  have hasc := m.emStep_ascent hπt
  have hnn : 0 ≤ m.M πt * Model.kl (m.normW (m.emStep πt)) (m.normW πt) :=
    mul_nonneg (le_of_lt hM) hkl
  linarith

theorem emIter_ell_monotone {π₀ : Fin K → ℝ} (hπ₀ : π₀ ∈ m.RelIntSimplex) :
    Monotone (fun t => m.ell (m.emIter π₀ t)) :=
  monotone_nat_of_le_succ (fun t => by
    rw [m.emIter_succ]
    exact m.emStep_monotone (m.emIter_mem_relInt hπ₀ t))

/-! ### Part 4.2: KKT optimality conditions and exact KL-Lyapunov descent -/

/-- KKT optimality conditions at any global maximizer `π^* ∈ S(τ)`:
with `μ^* = M^* / τ > 0`, `s_k(π^*) ≤ μ^*` for all `k` and `s_k(π^*) = μ^*`
whenever `π^*_k > 0`. -/
theorem maximizer_kkt {πstar : Fin K → ℝ} (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar) :
    (∀ k, m.grad πstar k ≤ m.M πstar / m.τ) ∧
    (∀ k, 0 < πstar k → m.grad πstar k = m.M πstar / m.τ) := by
  have hle : ∀ k, m.grad πstar k ≤ m.M πstar / m.τ := by
    intro k
    -- Consider the vertex u = τ * e_k ∈ S(τ) and the ray π(t) = πstar + t • (u - πstar).
    let u : Fin K → ℝ := fun j => if j = k then m.τ else 0
    have hu : u ∈ m.Simplex := by
      refine ⟨fun j => by by_cases h : j = k <;> simp [u, h, le_of_lt m.hτ_pos], ?_⟩
      simp [u]
    let v : Fin K → ℝ := u - πstar
    have hderiv := m.hasDerivAt_ell_line hπs v
    -- For all t ∈ (0, 1], πstar + t • v ∈ S(τ), so ℓ(πstar + t • v) ≤ ℓ(πstar).
    have hnonpos : ∑ j, v j * m.grad πstar j ≤ 0 := by
      by_contra hpos
      push_neg at hpos
      have hslope := hderiv.tendsto_slope_zero_right
      have hev : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t⁻¹ * (m.ell (πstar + t • v) - m.ell πstar) := by
        have hmem := hslope.eventually (Ioi_mem_nhds hpos)
        filter_upwards [hmem] with t ht
        simpa [slope_def_field, zero_smul, add_zero, div_eq_inv_mul] using ht
      have hsmall : ∀ᶠ t in 𝓝[>] (0 : ℝ), t ∈ Set.Ioo (0 : ℝ) 1 :=
        Ioo_mem_nhdsGT zero_lt_one
      obtain ⟨t, ht_pos_slope, ht_mem⟩ := (hev.and hsmall).exists
      have hconv : πstar + t • v ∈ m.Simplex := by
        have heq : πstar + t • v = (1 - t) • πstar + t • u := by
          ext j
          simp only [v, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
          ring
        rw [heq]
        exact m.simplex_convex hπs hu (by linarith [ht_mem.2]) (le_of_lt ht_mem.1) (by ring)
      have hdiff : m.ell (πstar + t • v) - m.ell πstar ≤ 0 :=
        sub_nonpos.mpr (hmax _ hconv)
      have hprod : t⁻¹ * (m.ell (πstar + t • v) - m.ell πstar) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr (le_of_lt ht_mem.1)) hdiff
      linarith
    have hval : ∑ j, v j * m.grad πstar j = m.τ * m.grad πstar k - m.M πstar := by
      simp only [v, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
      have h1 : ∑ j, u j * m.grad πstar j = m.τ * m.grad πstar k := by
        simp [u]
      rw [h1]
      rfl
    rw [hval] at hnonpos
    rw [le_div_iff₀ m.hτ_pos]
    linarith
  refine ⟨hle, ?_⟩
  intro k hkpos
  have hsum_zero : ∑ j, πstar j * (m.M πstar / m.τ - m.grad πstar j) = 0 := by
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hπs.2]
    have h1 : m.τ * (m.M πstar / m.τ) = m.M πstar :=
      mul_div_cancel₀ _ (ne_of_gt m.hτ_pos)
    rw [h1]
    change m.M πstar - m.M πstar = 0
    ring
  have hterm_zero : πstar k * (m.M πstar / m.τ - m.grad πstar k) = 0 := by
    have hnn : ∀ j ∈ Finset.univ, 0 ≤ πstar j * (m.M πstar / m.τ - m.grad πstar j) :=
      fun j _ => mul_nonneg (hπs.1 j) (sub_nonneg.mpr (hle j))
    exact (Finset.sum_eq_zero_iff_of_nonneg hnn).mp hsum_zero k (Finset.mem_univ k)
  have hdiff0 := (mul_eq_zero.mp hterm_zero).resolve_left (ne_of_gt hkpos)
  linarith

/-- **Proposition 2 (Part 2a, Exact KL-Lyapunov descent with background `b`):**
For any global maximizer `π^* ∈ S(τ)` and any `πt ∈ ri(S(τ))`,
```
  D_KL(π̃^* ‖ π̃^{(t)}) - D_KL(π̃^* ‖ π̃^{(t+1)})
    ≥ (ℓ(π^*) - ℓ(π^{(t)})) / M^* + (M^{(t)} / M^* - 1 - log(M^{(t)} / M^*))
    ≥ (ℓ(π^*) - ℓ(π^{(t)})) / M^* ≥ 0.
```
-/
theorem kl_lyapunov_step_strong {πstar πt : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar)
    (hπt : πt ∈ m.RelIntSimplex) :
    (m.ell πstar - m.ell πt) / m.M πstar +
        (m.M πt / m.M πstar - 1 - Real.log (m.M πt / m.M πstar)) ≤
      Model.kl (m.normW πstar) (m.normW πt) -
        Model.kl (m.normW πstar) (m.normW (m.emStep πt)) := by
  have hπts := m.relInt_subset_simplex hπt
  have hnext := m.emStep_mem_relInt hπt
  have hMs : 0 < m.M πstar := m.M_pos hπs
  have hMt : 0 < m.M πt := m.M_pos hπts
  have hμ : 0 < m.M πstar / m.τ := div_pos hMs m.hτ_pos
  have hkkt := (m.maximizer_kkt hπs hmax).2
  set μs := m.M πstar / m.τ
  -- Step 1: KL difference equals ∑_{k} π̃^*_k log(π̃^{(t+1)}_k / π̃^{(t)}_k).
  have hkl_diff :
      Model.kl (m.normW πstar) (m.normW πt) -
        Model.kl (m.normW πstar) (m.normW (m.emStep πt)) =
      ∑ k, m.normW πstar k * Real.log (m.emStep πt k / πt k) := by
    unfold Model.kl normW
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rcases eq_or_lt_of_le (hπs.1 k) with h0 | hkpos
    · rw [← h0]; simp
    · have h1 := ne_of_gt (div_pos hkpos m.hτ_pos)
      have h2 := ne_of_gt (div_pos (hπt.1 k) m.hτ_pos)
      have h3 := ne_of_gt (div_pos (hnext.1 k) m.hτ_pos)
      have h4 := ne_of_gt (hnext.1 k)
      have h5 := ne_of_gt (hπt.1 k)
      have hτ := ne_of_gt m.hτ_pos
      rw [Real.log_div h1 h2, Real.log_div h1 h3,
          Real.log_div h4 h5, Real.log_div h4 hτ, Real.log_div h5 hτ]
      ring
  -- Step 2: For every active k (π^*_k > 0), Jensen gives
  -- log(π^{(t+1)}_k / π^{(t)}_k) ≥ log(M^* / M^{(t)}) + ∑_g w^{(k)}_g log(d_g(π^*) / d_g(π^{(t)})).
  have hactive : ∀ k : Fin K, 0 < πstar k →
      Real.log (m.M πstar / m.M πt) +
        ∑ g, (m.X g * m.A k g / (μs * m.d πstar g)) *
          Real.log (m.d πstar g / m.d πt g) ≤
      Real.log (m.emStep πt k / πt k) := by
    intro k hkpos
    have hsk : m.grad πstar k = μs := hkkt k hkpos
    let w : Fin G → ℝ := fun g => m.X g * m.A k g / (μs * m.d πstar g)
    let x : Fin G → ℝ := fun g => m.d πstar g / m.d πt g
    have hw_nn : ∀ g ∈ Finset.univ, 0 ≤ w g := fun g _ =>
      div_nonneg (mul_nonneg (m.hX_nonneg g) (le_of_lt (m.hA_pos k g)))
        (mul_nonneg (le_of_lt hμ) (le_of_lt (m.d_pos hπs g)))
    have hw_sum : ∑ g ∈ Finset.univ, w g = 1 := by
      have hrewrite : ∀ g, w g = (m.X g * m.A k g / m.d πstar g) / μs := fun g => by
        dsimp only [w]; rw [div_mul_eq_div_div, div_right_comm]
      simp_rw [hrewrite, ← Finset.sum_div]
      change m.grad πstar k / μs = 1
      rw [hsk, div_self (ne_of_gt hμ)]
    have hx_pos : ∀ g ∈ Finset.univ, 0 < w g → 0 < x g := fun g _ _ =>
      div_pos (m.d_pos hπs g) (m.d_pos hπts g)
    have hj := sum_mul_log_le_log_sum Finset.univ w x hw_nn hw_sum hx_pos
    have hsum_wx : ∑ g, w g * x g = m.grad πt k / μs := by
      unfold grad
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      have hds := ne_of_gt (m.d_pos hπs g)
      have hdt := ne_of_gt (m.d_pos hπts g)
      have hμne := ne_of_gt hμ
      dsimp only [w, x]
      field_simp [hds, hdt, hμne]; ring
    rw [hsum_wx] at hj
    have hratio : m.emStep πt k / πt k = (m.M πstar / m.M πt) * (m.grad πt k / μs) := by
      unfold emStep Zhat
      have hwk := ne_of_gt (hπt.1 k)
      have hMsne := ne_of_gt hMs
      have hMtne := ne_of_gt hMt
      have hτ := ne_of_gt m.hτ_pos
      dsimp only [μs]
      field_simp [hwk, hMsne, hMtne, hτ]; ring
    rw [hratio, Real.log_mul (ne_of_gt (div_pos hMs hMt))
      (ne_of_gt (div_pos (m.grad_pos hπts k) hμ))]
    linarith
  -- Step 3: Weight by π̃^*_k and sum over k.
  have hstep3 :
      Real.log (m.M πstar / m.M πt) +
        (1 / m.M πstar) *
          ∑ g, m.X g * (1 - m.b g / m.d πstar g) *
            Real.log (m.d πstar g / m.d πt g) ≤
      ∑ k, m.normW πstar k * Real.log (m.emStep πt k / πt k) := by
    have hterm : ∀ k : Fin K,
        m.normW πstar k * (Real.log (m.M πstar / m.M πt) +
          ∑ g, (m.X g * m.A k g / (μs * m.d πstar g)) *
            Real.log (m.d πstar g / m.d πt g)) ≤
        m.normW πstar k * Real.log (m.emStep πt k / πt k) := by
      intro k
      rcases eq_or_lt_of_le (hπs.1 k) with h0 | hkpos
      · simp [normW, ← h0]
      · exact mul_le_mul_of_nonneg_left (hactive k hkpos) (le_of_lt (div_pos hkpos m.hτ_pos))
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun k _ => hterm k)
    simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, m.normW_sum hπs, one_mul] at hsum
    have hdouble :
        ∑ k, m.normW πstar k *
            ∑ g, (m.X g * m.A k g / (μs * m.d πstar g)) *
              Real.log (m.d πstar g / m.d πt g) =
        (1 / m.M πstar) *
          ∑ g, m.X g * (1 - m.b g / m.d πstar g) *
            Real.log (m.d πstar g / m.d πt g) := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      have hds := ne_of_gt (m.d_pos hπs g)
      have hMsne := ne_of_gt hMs
      have hτ := ne_of_gt m.hτ_pos
      have hinner :
          ∑ k, m.normW πstar k * ((m.X g * m.A k g / (μs * m.d πstar g)) *
            Real.log (m.d πstar g / m.d πt g)) =
          (m.X g / (m.M πstar * m.d πstar g) * Real.log (m.d πstar g / m.d πt g)) *
            (∑ k, πstar k * m.A k g) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        unfold normW
        dsimp only [μs]
        field_simp [hds, hMsne, hτ]; ring
      rw [hinner]
      have hsub : ∑ k, πstar k * m.A k g = m.d πstar g - m.b g := by
        unfold d; ring
      rw [hsub]
      field_simp [hds, hMsne]; ring
    rw [hdouble] at hsum
    exact hsum
  -- Step 4: Bound the background term ∑_g X_g (b_g / d_g(π^*)) log(d_g(π^*) / d_g(π^{(t)})) ≤ M^* - M^{(t)}.
  have hbg :
      ∑ g, m.X g * (m.b g / m.d πstar g) * Real.log (m.d πstar g / m.d πt g) ≤
        m.M πstar - m.M πt := by
    have hterm : ∀ g : Fin G,
        m.X g * (m.b g / m.d πstar g) * Real.log (m.d πstar g / m.d πt g) ≤
          m.X g * (m.b g / m.d πt g - m.b g / m.d πstar g) := by
      intro g
      have hds := m.d_pos hπs g
      have hdt := m.d_pos hπts g
      have hlog := Real.log_le_sub_one_of_pos (div_pos hds hdt)
      have hcoef : 0 ≤ m.X g * (m.b g / m.d πstar g) :=
        mul_nonneg (m.hX_nonneg g) (div_nonneg (m.hb_nonneg g) (le_of_lt hds))
      have hmul := mul_le_mul_of_nonneg_left hlog hcoef
      have heq : m.X g * (m.b g / m.d πstar g) * (m.d πstar g / m.d πt g - 1) =
          m.X g * (m.b g / m.d πt g - m.b g / m.d πstar g) := by
        field_simp [ne_of_gt hds, ne_of_gt hdt]; ring
      linarith
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun g _ => hterm g)
    have hrhs : ∑ g, m.X g * (m.b g / m.d πt g - m.b g / m.d πstar g) =
        m.M πstar - m.M πt := by
      rw [m.M_eq_sum_env hπs, m.M_eq_sum_env hπts, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun g _ => by ring)
    linarith
  -- Step 5: Combine everything into the exact surplus identity.
  have hsplit :
      ∑ g, m.X g * (1 - m.b g / m.d πstar g) * Real.log (m.d πstar g / m.d πt g) =
        (m.ell πstar - m.ell πt) -
          ∑ g, m.X g * (m.b g / m.d πstar g) * Real.log (m.d πstar g / m.d πt g) := by
    have hl : m.ell πstar - m.ell πt = ∑ g, m.X g * Real.log (m.d πstar g / m.d πt g) := by
      unfold ell
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rw [Real.log_div (ne_of_gt (m.d_pos hπs g)) (ne_of_gt (m.d_pos hπts g))]
      ring
    rw [hl, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun g _ => by ring)
  have hlog_inv : Real.log (m.M πstar / m.M πt) = -Real.log (m.M πt / m.M πstar) := by
    rw [Real.log_div (ne_of_gt hMs) (ne_of_gt hMt), Real.log_div (ne_of_gt hMt) (ne_of_gt hMs)]
    ring
  have hcomb :
      (m.ell πstar - m.ell πt) / m.M πstar +
          (m.M πt / m.M πstar - 1 - Real.log (m.M πt / m.M πstar)) ≤
        Real.log (m.M πstar / m.M πt) +
          (1 / m.M πstar) *
            ∑ g, m.X g * (1 - m.b g / m.d πstar g) *
              Real.log (m.d πstar g / m.d πt g) := by
    rw [hsplit, hlog_inv]
    have hdiv : (m.ell πstar - m.ell πt - (m.M πstar - m.M πt)) / m.M πstar ≤
        (1 / m.M πstar) *
          ((m.ell πstar - m.ell πt) -
            ∑ g, m.X g * (m.b g / m.d πstar g) * Real.log (m.d πstar g / m.d πt g)) := by
      rw [one_div, inv_mul_eq_div]
      exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hMs)
    have halg : (m.ell πstar - m.ell πt - (m.M πstar - m.M πt)) / m.M πstar =
        (m.ell πstar - m.ell πt) / m.M πstar + (m.M πt / m.M πstar - 1) := by
      field_simp [ne_of_gt hMs]
      ring
    linarith
  linarith

/-- **Proposition 2 (Part 2b):** KL-Lyapunov descent inequality:
`D_KL(π̃^* ‖ π̃^{(t)}) - D_KL(π̃^* ‖ π̃^{(t+1)}) ≥ (ℓ(π^*) - ℓ(π^{(t)})) / M^* ≥ 0`. -/
theorem kl_lyapunov_step {πstar πt : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar)
    (hπt : πt ∈ m.RelIntSimplex) :
    (m.ell πstar - m.ell πt) / m.M πstar ≤
      Model.kl (m.normW πstar) (m.normW πt) -
        Model.kl (m.normW πstar) (m.normW (m.emStep πt)) := by
  have hstrong := m.kl_lyapunov_step_strong hπs hmax hπt
  have hsurplus := sub_one_sub_log_nonneg
    (div_pos (m.M_pos (m.relInt_subset_simplex hπt)) (m.M_pos hπs))
  linarith

lemma kl_lyapunov_antitone {πstar π₀ : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar)
    (hπ₀ : π₀ ∈ m.RelIntSimplex) :
    Antitone (fun t => Model.kl (m.normW πstar) (m.normW (m.emIter π₀ t))) := by
  refine antitone_nat_of_succ_le (fun t => ?_)
  rw [m.emIter_succ]
  have hπt := m.emIter_mem_relInt hπ₀ t
  have hstep := m.kl_lyapunov_step hπs hmax hπt
  have hgap : 0 ≤ (m.ell πstar - m.ell (m.emIter π₀ t)) / m.M πstar :=
    div_nonneg (sub_nonneg.mpr (hmax _ (m.relInt_subset_simplex hπt)))
      (le_of_lt (m.M_pos hπs))
  linarith

/-! ### Part 4.3: O(1/T) suboptimality rate and global iterate convergence -/

/-- **Proposition 2 (Part 2c):** Non-asymptotic `O(1/T)` objective suboptimality bound:
`ℓ(π^*) - ℓ(π^{(T)}) ≤ M^* D_KL(π̃^* ‖ π̃^{(0)}) / T`. -/
theorem emIter_suboptimality_bound {πstar π₀ : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar)
    (hπ₀ : π₀ ∈ m.RelIntSimplex) {T : ℕ} (hT : 0 < T) :
    m.ell πstar - m.ell (m.emIter π₀ T) ≤
      m.M πstar * Model.kl (m.normW πstar) (m.normW π₀) / (T : ℝ) := by
  have hMs := m.M_pos hπs
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
  -- Step 1: Telescope the KL-Lyapunov inequality from t = 0 to T - 1.
  have htele :
      ∑ t ∈ Finset.range T, (m.ell πstar - m.ell (m.emIter π₀ t)) / m.M πstar ≤
        Model.kl (m.normW πstar) (m.normW π₀) -
          Model.kl (m.normW πstar) (m.normW (m.emIter π₀ T)) := by
    have hstep : ∀ t ∈ Finset.range T,
        (m.ell πstar - m.ell (m.emIter π₀ t)) / m.M πstar ≤
          Model.kl (m.normW πstar) (m.normW (m.emIter π₀ t)) -
            Model.kl (m.normW πstar) (m.normW (m.emIter π₀ (t + 1))) := by
      intro t _
      rw [m.emIter_succ]
      exact m.kl_lyapunov_step hπs hmax (m.emIter_mem_relInt hπ₀ t)
    have hsum := Finset.sum_le_sum hstep
    have htelescope : ∀ n : ℕ,
        ∑ t ∈ Finset.range n,
          (Model.kl (m.normW πstar) (m.normW (m.emIter π₀ t)) -
            Model.kl (m.normW πstar) (m.normW (m.emIter π₀ (t + 1)))) =
        Model.kl (m.normW πstar) (m.normW (m.emIter π₀ 0)) -
          Model.kl (m.normW πstar) (m.normW (m.emIter π₀ n)) := by
      intro n
      induction n with
      | zero => simp
      | succ n ih =>
        rw [Finset.sum_range_succ, ih]
        ring
    rw [htelescope T] at hsum
    simpa [emIter] using hsum
  -- Step 2: Drop the non-negative terminal KL and use monotonicity of ℓ(π^{(t)}).
  have hklT : 0 ≤ Model.kl (m.normW πstar) (m.normW (m.emIter π₀ T)) :=
    kl_nonneg (fun k => m.normW_nonneg hπs k) (m.normW_sum hπs)
      (fun k => m.normW_pos (m.emIter_mem_relInt hπ₀ T) k)
      (m.normW_sum (m.relInt_subset_simplex (m.emIter_mem_relInt hπ₀ T)))
  have hmono_sum :
      (T : ℝ) * ((m.ell πstar - m.ell (m.emIter π₀ T)) / m.M πstar) ≤
        ∑ t ∈ Finset.range T, (m.ell πstar - m.ell (m.emIter π₀ t)) / m.M πstar := by
    have hle : ∀ t ∈ Finset.range T,
        (m.ell πstar - m.ell (m.emIter π₀ T)) / m.M πstar ≤
          (m.ell πstar - m.ell (m.emIter π₀ t)) / m.M πstar := by
      intro t ht
      have hmt := m.emIter_ell_monotone hπ₀ (le_of_lt (Finset.mem_range.mp ht))
      exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hMs)
    calc
      (T : ℝ) * ((m.ell πstar - m.ell (m.emIter π₀ T)) / m.M πstar)
          = ∑ _t ∈ Finset.range T, (m.ell πstar - m.ell (m.emIter π₀ T)) / m.M πstar := by
            simp
      _ ≤ ∑ t ∈ Finset.range T, (m.ell πstar - m.ell (m.emIter π₀ t)) / m.M πstar :=
            Finset.sum_le_sum hle
  have h1 : (T : ℝ) * ((m.ell πstar - m.ell (m.emIter π₀ T)) / m.M πstar) ≤
      Model.kl (m.normW πstar) (m.normW π₀) := by linarith
  rw [le_div_iff₀ hTpos]
  have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hMs)
  have hl : (T : ℝ) * ((m.ell πstar - m.ell (m.emIter π₀ T)) / m.M πstar) * m.M πstar =
      (m.ell πstar - m.ell (m.emIter π₀ T)) * (T : ℝ) := by
    field_simp [ne_of_gt hMs]
    ring
  linarith

theorem emIter_ell_tendsto {πstar π₀ : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar)
    (hπ₀ : π₀ ∈ m.RelIntSimplex) :
    Tendsto (fun t => m.ell (m.emIter π₀ t)) atTop (nhds (m.ell πstar)) := by
  let C := m.M πstar * Model.kl (m.normW πstar) (m.normW π₀)
  have hlower : Tendsto (fun t : ℕ => m.ell πstar - C / (t : ℝ)) atTop (nhds (m.ell πstar)) := by
    have hdiv : Tendsto (fun t : ℕ => C / (t : ℝ)) atTop (nhds 0) :=
      tendsto_const_div_atTop_nhds_zero_nat C
    simpa using tendsto_const_nhds.sub hdiv
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlower tendsto_const_nhds ?_ ?_
  · filter_upwards [Filter.eventually_ge_atTop 1] with t ht
    have hb := m.emIter_suboptimality_bound hπs hmax hπ₀ (Nat.succ_le_iff.mp ht)
    dsimp only [C]
    linarith
  · exact Filter.Eventually.of_forall (fun t =>
      hmax _ (m.relInt_subset_simplex (m.emIter_mem_relInt hπ₀ t)))

/-- **Bonus (stronger than `main.tex`, global iterate convergence without full rank):**
From any strictly positive initialization `π^{(0)} ∈ ri(S(τ))`, the entire fixed-point
sequence converges (`π^{(t)} → ν`) to a global maximizer `ν ∈ S(τ)` even when `A` is
rank-deficient (proved via compactness + KL monotonicity + `pinsker_l1`). -/
theorem emIter_tendsto_maximizer {π₀ : Fin K → ℝ} (hπ₀ : π₀ ∈ m.RelIntSimplex) :
    ∃ u ∈ m.Simplex, (∀ π ∈ m.Simplex, m.ell π ≤ m.ell u) ∧
      Tendsto (m.emIter π₀) atTop (nhds u) := by
  obtain ⟨πstar, hπs, hmax⟩ := m.exists_global_maximizer
  -- Step 1: Extract a convergent subsequence π^{(φ j)} → u ∈ S(τ) by compactness.
  have hmem : ∀ t, m.emIter π₀ t ∈ m.Simplex := fun t =>
    m.relInt_subset_simplex (m.emIter_mem_relInt hπ₀ t)
  obtain ⟨u, hu, φ, hφ_mono, hφ_lim⟩ :=
    m.simplex_isCompact.tendsto_subseq hmem
  -- Step 2: By continuity of ℓ and ℓ(π^{(t)}) → ℓ(π^*), u is a global maximizer.
  have hell_u : m.ell u = m.ell πstar := by
    have h1 : Tendsto (fun j => m.ell (m.emIter π₀ (φ j))) atTop (nhds (m.ell u)) :=
      (m.ell_continuousOn u hu).tendsto.comp
        (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hφ_lim
          (Filter.Eventually.of_forall (fun j => hmem (φ j))))
    have h2 : Tendsto (fun j => m.ell (m.emIter π₀ (φ j))) atTop (nhds (m.ell πstar)) :=
      (m.emIter_ell_tendsto hπs hmax hπ₀).comp hφ_mono.tendsto_atTop
    exact tendsto_nhds_unique h1 h2
  have humax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell u := fun π hπ => by
    rw [hell_u]; exact hmax π hπ
  -- Step 3: Along the subsequence φ, D_KL(ũ ‖ π̃^{(φ j)}) → 0.
  let a : ℕ → ℝ := fun t => Model.kl (m.normW u) (m.normW (m.emIter π₀ t))
  have ha_sub : Tendsto (fun j => a (φ j)) atTop (nhds 0) := by
    have hterm : ∀ k : Fin K,
        Tendsto (fun j => m.normW u k * Real.log (m.normW u k / m.normW (m.emIter π₀ (φ j)) k))
          atTop (nhds 0) := by
      intro k
      rcases eq_or_lt_of_le (hu.1 k) with h0 | hkpos
      · simp [normW, ← h0]
      · have hcoord : Tendsto (fun j => m.emIter π₀ (φ j) k) atTop (nhds (u k)) :=
          (continuous_apply k).continuousAt.tendsto.comp hφ_lim
        have hnorm : Tendsto (fun j => m.normW (m.emIter π₀ (φ j)) k)
            atTop (nhds (m.normW u k)) :=
          hcoord.div_const m.τ
        have hdiv : Tendsto (fun j => m.normW u k / m.normW (m.emIter π₀ (φ j)) k)
            atTop (nhds 1) := by
          have hne : m.normW u k ≠ 0 := ne_of_gt (div_pos hkpos m.hτ_pos)
          have h : Tendsto (fun j => m.normW u k / m.normW (m.emIter π₀ (φ j)) k)
              atTop (nhds (m.normW u k / m.normW u k)) :=
            tendsto_const_nhds.div hnorm hne
          simpa [div_self hne] using h
        have hlog : Tendsto (fun j => Real.log (m.normW u k / m.normW (m.emIter π₀ (φ j)) k))
            atTop (nhds 0) := by
          simpa [Real.log_one] using (Real.continuousAt_log one_ne_zero).tendsto.comp hdiv
        simpa using tendsto_const_nhds.mul hlog
    have hsum := tendsto_finset_sum Finset.univ (fun k _ => hterm k)
    simpa [a, Model.kl] using hsum
  -- Step 4: Since a is antitone and ≥ 0, a(t) → 0 for the entire sequence.
  have ha_anti : Antitone a := m.kl_lyapunov_antitone hu humax hπ₀
  have ha_nn : ∀ t, 0 ≤ a t := fun t =>
    kl_nonneg (fun k => m.normW_nonneg hu k) (m.normW_sum hu)
      (fun k => m.normW_pos (m.emIter_mem_relInt hπ₀ t) k)
      (m.normW_sum (hmem t))
  have ha_lim : Tendsto a atTop (nhds 0) := by
    rw [Metric.tendsto_atTop] at ha_sub ⊢
    intro ε hε
    obtain ⟨J, hJ⟩ := ha_sub ε hε
    refine ⟨φ J, fun t ht => ?_⟩
    have hle1 : a t ≤ a (φ J) := ha_anti ht
    have hle2 : a (φ J) < ε := by
      have hdist := hJ J (le_refl J)
      rw [Real.dist_eq, sub_zero, abs_of_nonneg (ha_nn (φ J))] at hdist
      exact hdist
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (ha_nn t)]
    linarith
  -- Step 5: Pinsker's inequality implies π^{(t)} → u coordinatewise.
  have hlim : Tendsto (m.emIter π₀) atTop (nhds u) := by
    rw [tendsto_pi_nhds]
    intro k
    have hbound : ∀ t, |m.emIter π₀ t k - u k| ≤ m.τ * Real.sqrt (2 * a t) := by
      intro t
      have hp := pinsker_l1
        (fun j => m.normW_nonneg hu j) (m.normW_sum hu)
        (fun j => m.normW_pos (m.emIter_mem_relInt hπ₀ t) j)
        (m.normW_sum (hmem t))
      have hcoord_le : |m.normW u k - m.normW (m.emIter π₀ t) k| ≤
          ∑ j, |m.normW u j - m.normW (m.emIter π₀ t) j| :=
        Finset.single_le_sum (f := fun j => |m.normW u j - m.normW (m.emIter π₀ t) j|)
          (fun j _ => abs_nonneg _) (Finset.mem_univ k)
      have hsq : |m.normW u k - m.normW (m.emIter π₀ t) k| ≤ Real.sqrt (2 * a t) := by
        have h1 : (∑ j, |m.normW u j - m.normW (m.emIter π₀ t) j|) ≤ Real.sqrt (2 * a t) := by
          rw [← Real.sqrt_sq (Finset.sum_nonneg (fun j _ => abs_nonneg _))]
          exact Real.sqrt_le_sqrt hp
        exact le_trans hcoord_le h1
      have hscale : |m.emIter π₀ t k - u k| =
          m.τ * |m.normW u k - m.normW (m.emIter π₀ t) k| := by
        unfold normW
        rw [abs_sub_comm, ← sub_div, abs_div, abs_of_pos m.hτ_pos,
          mul_div_cancel₀ _ (ne_of_gt m.hτ_pos)]
      rw [hscale]
      exact mul_le_mul_of_nonneg_left hsq (le_of_lt m.hτ_pos)
    have hrhs : Tendsto (fun t => m.τ * Real.sqrt (2 * a t)) atTop (nhds 0) := by
      have h1 : Tendsto (fun t => 2 * a t) atTop (nhds 0) := by
        simpa using tendsto_const_nhds.mul ha_lim
      have h2 : Tendsto (fun t => Real.sqrt (2 * a t)) atTop (nhds 0) := by
        have hcomp := (Real.continuous_sqrt.continuousAt.tendsto).comp h1
        rw [Real.sqrt_zero] at hcomp
        exact hcomp
      simpa using tendsto_const_nhds.mul h2
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero (fun t => norm_nonneg _) (fun t => ?_) hrhs
    simpa [Real.norm_eq_abs] using hbound t
  exact ⟨u, hu, humax, hlim⟩

/-- **Proposition 2 (Part 2, iterate convergence under identifiability):**
Under Proposition 1's identifiability condition, the fixed-point iterates converge
to the unique global mode `π^* ∈ S(τ)`. -/
theorem emIter_tendsto_unique_maximizer (hident : m.Identifiable)
    {πstar π₀ : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ π ∈ m.Simplex, m.ell π ≤ m.ell πstar)
    (hπ₀ : π₀ ∈ m.RelIntSimplex) :
    Tendsto (m.emIter π₀) atTop (nhds πstar) := by
  obtain ⟨u, hu, humax, hlim⟩ := m.emIter_tendsto_maximizer hπ₀
  obtain ⟨w, _, huniq⟩ := m.exists_unique_global_maximizer hident
  have huw : u = w := huniq u ⟨hu, humax⟩
  have hsw : πstar = w := huniq πstar ⟨hπs, hmax⟩
  rwa [huw, ← hsw] at hlim

/-! ### Part 4.4: Finite-iteration Frank-Wolfe optimality certificate -/

/-- Maximum partial derivative `max_k s_k(π)`. -/
def maxGrad (π : Fin K → ℝ) : ℝ :=
  Finset.univ.sup' ⟨⟨0, m.hK⟩, Finset.mem_univ _⟩ (m.grad π)

/-- Exact simplex linear-maximization identity:
`∇ℓ(π)^T (u - π) ≤ τ max_k s_k(π) - M(π)` for all `u ∈ S(τ)`, with equality attained
at a maximizing vertex `τ e_{k^*} ∈ S(τ)`. -/
theorem frank_wolfe_linear_max (π : Fin K → ℝ) :
    (∀ u ∈ m.Simplex, ∑ k, (u k - π k) * m.grad π k ≤ m.τ * m.maxGrad π - m.M π) ∧
    (∃ u ∈ m.Simplex, ∑ k, (u k - π k) * m.grad π k = m.τ * m.maxGrad π - m.M π) := by
  constructor
  · intro u hu
    have h1 : ∑ k, u k * m.grad π k ≤ m.τ * m.maxGrad π := by
      have hle : ∀ k ∈ Finset.univ, u k * m.grad π k ≤ u k * m.maxGrad π :=
        fun k hk => mul_le_mul_of_nonneg_left
          (Finset.le_sup' (m.grad π) hk) (hu.1 k)
      calc
        ∑ k, u k * m.grad π k ≤ ∑ k, u k * m.maxGrad π := Finset.sum_le_sum hle
        _ = (∑ k, u k) * m.maxGrad π := (Finset.sum_mul _ _ _).symm
        _ = m.τ * m.maxGrad π := by rw [hu.2]
    have hsplit : ∑ k, (u k - π k) * m.grad π k = (∑ k, u k * m.grad π k) - m.M π := by
      simp_rw [sub_mul, Finset.sum_sub_distrib]
      rfl
    linarith
  · obtain ⟨kstar, _, hkstar⟩ :=
      Finset.exists_mem_eq_sup' ⟨⟨0, m.hK⟩, Finset.mem_univ _⟩ (m.grad π)
    let u : Fin K → ℝ := fun j => if j = kstar then m.τ else 0
    have hu : u ∈ m.Simplex := by
      refine ⟨fun j => by by_cases h : j = kstar <;> simp [u, h, le_of_lt m.hτ_pos], ?_⟩
      simp [u]
    refine ⟨u, hu, ?_⟩
    simp_rw [sub_mul, Finset.sum_sub_distrib]
    have h1 : ∑ j, u j * m.grad π j = m.τ * m.grad π kstar := by
      simp [u]
    rw [h1, ← hkstar]
    rfl

/-- **Finite-iteration Frank-Wolfe duality gap certificate:**
For any `π ∈ S(τ)` and any global maximizer `π^* ∈ S(τ)`,
`0 ≤ ℓ(π^*) - ℓ(π) ≤ τ max_k s_k(π) - M(π)`. -/
theorem frank_wolfe_duality_gap {πstar π : Fin K → ℝ}
    (hπs : πstar ∈ m.Simplex)
    (hmax : ∀ u ∈ m.Simplex, m.ell u ≤ m.ell πstar)
    (hπ : π ∈ m.Simplex) :
    0 ≤ m.ell πstar - m.ell π ∧
      m.ell πstar - m.ell π ≤ m.τ * m.maxGrad π - m.M π := by
  refine ⟨sub_nonneg.mpr (hmax π hπ), ?_⟩
  exact le_trans (m.ell_le_tangent hπ hπs) ((m.frank_wolfe_linear_max π).1 πstar hπs)

end Model

end Scprism

end
