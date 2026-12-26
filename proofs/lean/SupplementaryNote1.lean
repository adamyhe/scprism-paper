/-
Formal verification of Supplementary Note 1 of scprism:
"Log-concavity, unimodality, and EM convergence of the conditional posterior"

All theorems are proved directly from Lean 4 + Mathlib with zero `sorry`s and
zero custom axioms. Uses the exact unit-simplex per-read notation of
Supplementary Note 1 in `main.tex`:
  - `x ∈ Δ = { x ≥ 0 : 1^T x = 1 }`, free weights `τ x` (`0 < τ ≤ 1`)
  - normalized bulk expression `X̃_g = X_g / D` (identifier `w`), modeled bulk expression `μ_g(x) = b_g + τ ∑ k, x_k A_{kg}` (identifier `d`)
  - per-read log-likelihood `F(x) = ∑ g, X̃_g log μ_g(x)`
  - gradient `s_k(x) = ∂F/∂x_k`, free mass `m(x) = ∑ k, x_k s_k(x)`, update `T_k(x) = x_k s_k(x) / m(x)`
  - joint read-source law `P_x(g, 0) = X̃_g b_g / μ_g(x)`, `P_x(g, k) = X̃_g τ x_k A_{kg} / μ_g(x)`

Contents:
  1. Unified fixed-reference model & effective offset profiles `(A', b', d')`
  2. Elementary KL, log-sum (KL data-processing), Bernoulli KL, and exact Pinsker inequalities
  3. Proposition 1 (`α = 1`): concavity, exact iff rank criterion, existence/convexity/uniqueness
     of the global mode `x^*`, plus Scope for Gibbs (`α > 1` unique interior mode)
  4. Proposition 2 (unified single-KL-identity proof):
     - Allocation identity `(S1)`:
         `F(y) - F(x) = KL(P_x ‖ P_y) + m(x) ∑_{k: x_k > 0} T_k(x) log(y_k / x_k)`
     - Exact EM optimality & monotone ascent from `(S1)`
     - KKT optimality & fixed-point identity `T(x^*) = x^*`
     - Source marginalization via log-sum inequality:
         `KL(P_{x^*} ‖ P_{x_t}) ≥ kl(m_*, m_t) + m_* KL(x^* ‖ x_{t+1})`
     - KL-Lyapunov descent, `O(1/t)` objective rate, and full-sequence convergence `x_t → u`
       via compactness + KL monotonicity + Pinsker's inequality (with uniqueness under rank)
     - Computable per-read Frank-Wolfe optimality certificate `max_k s_k(x) - m(x)`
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

/-! ## Section 1: Unified fixed-reference model and effective offset profiles -/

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

/-- KL divergence `KL(p ‖ q) = ∑ i, p_i log(p_i / q_i)` on any finite type.
Because `0 * Real.log (0 / q) = 0` in Lean/Mathlib, entries with `p i = 0`
automatically contribute `0`. -/
def klFin {ι : Type*} [Fintype ι] (p q : ι → ℝ) : ℝ :=
  ∑ i, p i * Real.log (p i / q i)

/-- Bernoulli KL divergence `kl(p, q) = p log(p / q) + (1 - p) log((1 - p) / (1 - q))`
with the `0 log 0 = 0` convention. -/
def klBern (p q : ℝ) : ℝ :=
  p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q))

namespace Model

variable {K G : ℕ} (m : Model K G)

/-- Total read depth `D = ∑ g, X_g > 0`. -/
def D : ℝ := ∑ g, m.X g

/-- Observed gene frequencies `w_g = X_g / D`. -/
def w (g : Fin G) : ℝ := m.X g / m.D

/-- Unit simplex `Δ = { x ∈ ℝ^K : x ≥ 0, ∑ k, x_k = 1 }`. -/
def Simplex (_m : Model K G) : Set (Fin K → ℝ) :=
  { x | (∀ k, 0 ≤ x k) ∧ ∑ k, x k = 1 }

/-- Relative interior `ri(Δ) = { x ∈ ℝ^K : x > 0, ∑ k, x_k = 1 }`. -/
def RelIntSimplex (_m : Model K G) : Set (Fin K → ℝ) :=
  { x | (∀ k, 0 < x k) ∧ ∑ k, x k = 1 }

/-- Expected gene rate `d_g(x) = b_g + τ ∑ k, x_k A_{kg}`. -/
def d (x : Fin K → ℝ) (g : Fin G) : ℝ :=
  m.b g + m.τ * ∑ k, x k * m.A k g

/-- Per-read log-likelihood `F(x) = ∑ g, w_g log d_g(x)`. -/
def F (x : Fin K → ℝ) : ℝ :=
  ∑ g, m.w g * Real.log (m.d x g)

/-- Partial derivative `s_k(x) = ∂F/∂x_k = τ ∑ g, w_g A_{kg} / d_g(x)`. -/
def s (x : Fin K → ℝ) (k : Fin K) : ℝ :=
  m.τ * ∑ g, m.w g * m.A k g / m.d x g

/-- Total free-source read probability `m(x) = ∑ k, x_k s_k(x)`. -/
def mFree (x : Fin K → ℝ) : ℝ :=
  ∑ k, x k * m.s x k

/-- Multiplicative fixed-point / EM map `T_k(x) = x_k s_k(x) / m(x)`. -/
def T (x : Fin K → ℝ) : Fin K → ℝ :=
  fun k => x k * m.s x k / m.mFree x

/-- Fixed-point iterate sequence `x_t = T^[t](x_0)`. -/
def emIter (x₀ : Fin K → ℝ) (t : ℕ) : Fin K → ℝ :=
  m.T^[t] x₀

/-- Joint read-source probability distribution `P_x` on `Fin G × Option (Fin K)`,
where `none` denotes the fixed background (source `0`) and `some k` denotes
free source `k`. -/
def P (x : Fin K → ℝ) : Fin G × Option (Fin K) → ℝ
  | (g, none) => m.w g * (m.b g / m.d x g)
  | (g, some k) => m.w g * (m.τ * x k * m.A k g / m.d x g)

/-- Source marginal `Q_x` of `P_x` on `Option (Fin K)`:
`Q_x(0) = 1 - m(x)` and `Q_x(k) = x_k s_k(x) = m(x) T_k(x)`. -/
def Qsrc (x : Fin K → ℝ) : Option (Fin K) → ℝ
  | none => 1 - m.mFree x
  | some k => x k * m.s x k

/-- Conditional log-posterior `D F(x) + (α - 1) ∑ k, log x_k` on `ri(Δ)`. -/
def logPost (α : ℝ) (x : Fin K → ℝ) : ℝ :=
  m.D * m.F x + (α - 1) * ∑ k, Real.log (x k)

/-- Continuous conditional posterior density on `Δ` for `α > 1`, vanishing on `∂Δ`. -/
def postDensity (α : ℝ) (x : Fin K → ℝ) : ℝ :=
  (∏ g, (m.d x g) ^ (m.X g)) * (∏ k, (x k) ^ (α - 1))

/-- Proposition 1 identifiability condition:
`ker(A_{·, E}^T) ∩ 1^⊥ = {0}`, equivalently `rank([A_{·, E}  1]) = K`. -/
def Identifiable : Prop :=
  ∀ v : Fin K → ℝ, ∑ k, v k = 0 → (∀ g, 0 < m.X g → ∑ k, v k * m.A k g = 0) → v = 0

/-! ### Basic properties of `w`, `Δ`, `d`, `s`, `mFree`, and `P` -/

lemma D_pos : 0 < m.D := m.hD_pos

lemma w_nonneg (g : Fin G) : 0 ≤ m.w g :=
  div_nonneg (m.hX_nonneg g) (le_of_lt m.D_pos)

lemma w_pos_iff (g : Fin G) : 0 < m.w g ↔ 0 < m.X g := by
  unfold w
  exact div_pos_iff_of_pos_right m.D_pos

lemma w_sum : ∑ g, m.w g = 1 := by
  unfold w D
  rw [← Finset.sum_div, div_self (ne_of_gt m.hD_pos)]

lemma relInt_subset_simplex : m.RelIntSimplex ⊆ m.Simplex :=
  fun _ h => ⟨fun k => le_of_lt (h.1 k), h.2⟩

/-- Uniform interior point `1 / K ∈ ri(Δ)`. -/
def uniformPoint (_m : Model K G) : Fin K → ℝ :=
  fun _ => 1 / (K : ℝ)

lemma uniformPoint_mem_relInt : m.uniformPoint ∈ m.RelIntSimplex := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr m.hK
  refine ⟨fun _ => div_pos one_pos hKpos, ?_⟩
  simp only [uniformPoint, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_one_div_cancel (ne_of_gt hKpos)

lemma uniformPoint_mem_simplex : m.uniformPoint ∈ m.Simplex :=
  m.relInt_subset_simplex m.uniformPoint_mem_relInt

lemma exists_pos_coord {x : Fin K → ℝ} (hx : x ∈ m.Simplex) :
    ∃ k : Fin K, 0 < x k := by
  by_contra h
  push_neg at h
  have hzero : ∀ k, x k = 0 := fun k => le_antisymm (h k) (hx.1 k)
  have hsum : ∑ k, x k = 0 := Finset.sum_eq_zero (fun k _ => hzero k)
  linarith [hx.2]

lemma exists_expressed_gene : ∃ g : Fin G, 0 < m.w g := by
  by_contra h
  push_neg at h
  have hzero : ∀ g, m.w g = 0 := fun g => le_antisymm (h g) (m.w_nonneg g)
  have hsum : ∑ g, m.w g = 0 := Finset.sum_eq_zero (fun g _ => hzero g)
  linarith [m.w_sum]

lemma d_pos {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (g : Fin G) : 0 < m.d x g := by
  obtain ⟨k₀, hk₀⟩ := m.exists_pos_coord hx
  have hterm : 0 < x k₀ * m.A k₀ g := mul_pos hk₀ (m.hA_pos k₀ g)
  have hle : x k₀ * m.A k₀ g ≤ ∑ k, x k * m.A k g :=
    Finset.single_le_sum (fun k _ => mul_nonneg (hx.1 k) (le_of_lt (m.hA_pos k g)))
      (Finset.mem_univ k₀)
  have hmul : 0 < m.τ * ∑ k, x k * m.A k g := mul_pos m.hτ_pos (lt_of_lt_of_le hterm hle)
  unfold d
  linarith [m.hb_nonneg g]

lemma d_convex_comb (x y : Fin K → ℝ) (a b : ℝ) (hab : a + b = 1) (g : Fin G) :
    m.d (a • x + b • y) g = a * m.d x g + b * m.d y g := by
  simp only [d, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  have hsum : ∑ k, (a * x k + b * y k) * m.A k g =
      a * (∑ k, x k * m.A k g) + b * (∑ k, y k * m.A k g) := by
    simp_rw [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  rw [hsum]
  calc
    m.b g + m.τ * (a * ∑ k, x k * m.A k g + b * ∑ k, y k * m.A k g)
        = (a + b) * m.b g + m.τ * (a * ∑ k, x k * m.A k g + b * ∑ k, y k * m.A k g) := by
          rw [hab, one_mul]
    _ = a * (m.b g + m.τ * ∑ k, x k * m.A k g) + b * (m.b g + m.τ * ∑ k, y k * m.A k g) := by
          ring

lemma d_sub (x y : Fin K → ℝ) (g : Fin G) :
    m.d x g - m.d y g = m.τ * ∑ k, (x k - y k) * m.A k g := by
  simp only [d]
  rw [add_sub_add_left_eq_sub, ← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl (fun k _ => by ring)

lemma d_sum {x : Fin K → ℝ} (hx : x ∈ m.Simplex) : ∑ g, m.d x g = 1 := by
  simp only [d, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [Finset.sum_comm]
  have h1 : ∑ k, ∑ g, x k * m.A k g = 1 := by
    simp_rw [← Finset.mul_sum, m.hA_sum, mul_one]
    exact hx.2
  rw [h1, m.hb_sum]
  ring

lemma s_pos {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (k : Fin K) : 0 < m.s x k := by
  obtain ⟨g₀, hg₀⟩ := m.exists_expressed_gene
  have hterm : 0 < m.w g₀ * m.A k g₀ / m.d x g₀ :=
    div_pos (mul_pos hg₀ (m.hA_pos k g₀)) (m.d_pos hx g₀)
  have hle : m.w g₀ * m.A k g₀ / m.d x g₀ ≤ ∑ g, m.w g * m.A k g / m.d x g :=
    Finset.single_le_sum
      (fun g _ => div_nonneg (mul_nonneg (m.w_nonneg g) (le_of_lt (m.hA_pos k g)))
        (le_of_lt (m.d_pos hx g)))
      (Finset.mem_univ g₀)
  exact mul_pos m.hτ_pos (lt_of_lt_of_le hterm hle)

lemma mFree_pos {x : Fin K → ℝ} (hx : x ∈ m.Simplex) : 0 < m.mFree x := by
  obtain ⟨k₀, hk₀⟩ := m.exists_pos_coord hx
  have hterm : 0 < x k₀ * m.s x k₀ := mul_pos hk₀ (m.s_pos hx k₀)
  have hle : x k₀ * m.s x k₀ ≤ ∑ k, x k * m.s x k :=
    Finset.single_le_sum (fun k _ => mul_nonneg (hx.1 k) (le_of_lt (m.s_pos hx k)))
      (Finset.mem_univ k₀)
  exact lt_of_lt_of_le hterm hle

lemma mFree_eq_one_sub_bg {x : Fin K → ℝ} (hx : x ∈ m.Simplex) :
    m.mFree x = 1 - ∑ g, m.w g * (m.b g / m.d x g) := by
  unfold mFree s
  simp_rw [← mul_assoc, Finset.mul_sum]
  rw [Finset.sum_comm]
  have hinner : ∀ g : Fin G,
      ∑ k, x k * m.τ * (m.w g * m.A k g / m.d x g) =
        m.w g * (1 - m.b g / m.d x g) := by
    intro g
    have hd := ne_of_gt (m.d_pos hx g)
    have h1 : ∑ k, x k * m.τ * (m.w g * m.A k g / m.d x g) =
        (m.w g / m.d x g) * (m.τ * ∑ k, x k * m.A k g) := by
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun k _ => by ring)
    rw [h1]
    have h2 : m.τ * ∑ k, x k * m.A k g = m.d x g - m.b g := by unfold d; ring
    rw [h2]
    field_simp [hd]
  simp_rw [hinner, mul_sub, mul_one, Finset.sum_sub_distrib, m.w_sum]

lemma mFree_le_one {x : Fin K → ℝ} (hx : x ∈ m.Simplex) : m.mFree x ≤ 1 := by
  rw [m.mFree_eq_one_sub_bg hx]
  have hbg : 0 ≤ ∑ g, m.w g * (m.b g / m.d x g) :=
    Finset.sum_nonneg (fun g _ =>
      mul_nonneg (m.w_nonneg g) (div_nonneg (m.hb_nonneg g) (le_of_lt (m.d_pos hx g))))
  linarith

lemma one_sub_mFree_eq {x : Fin K → ℝ} (hx : x ∈ m.Simplex) :
    1 - m.mFree x = ∑ g, m.w g * (m.b g / m.d x g) := by
  linarith [m.mFree_eq_one_sub_bg hx]

lemma one_sub_mFree_pos_iff {x : Fin K → ℝ} (hx : x ∈ m.Simplex) :
    0 < 1 - m.mFree x ↔ ∃ g, 0 < m.w g ∧ 0 < m.b g := by
  rw [m.one_sub_mFree_eq hx]
  constructor
  · intro hpos
    by_contra h
    push_neg at h
    have hzero : ∀ g, m.w g * (m.b g / m.d x g) = 0 := fun g => by
      rcases eq_or_lt_of_le (m.w_nonneg g) with hw0 | hwpos
      · rw [← hw0, zero_mul]
      · have hb0 : m.b g = 0 := le_antisymm (h g hwpos) (m.hb_nonneg g)
        rw [hb0, zero_div, mul_zero]
    rw [Finset.sum_eq_zero (fun g _ => hzero g)] at hpos
    exact lt_irrefl 0 hpos
  · rintro ⟨g₀, hw₀, hb₀⟩
    have hterm : 0 < m.w g₀ * (m.b g₀ / m.d x g₀) :=
      mul_pos hw₀ (div_pos hb₀ (m.d_pos hx g₀))
    have hle : m.w g₀ * (m.b g₀ / m.d x g₀) ≤ ∑ g, m.w g * (m.b g / m.d x g) :=
      Finset.single_le_sum
        (fun g _ => mul_nonneg (m.w_nonneg g) (div_nonneg (m.hb_nonneg g) (le_of_lt (m.d_pos hx g))))
        (Finset.mem_univ g₀)
    exact lt_of_lt_of_le hterm hle

lemma T_mem_simplex {x : Fin K → ℝ} (hx : x ∈ m.Simplex) : m.T x ∈ m.Simplex := by
  have hm := m.mFree_pos hx
  refine ⟨fun k => div_nonneg (mul_nonneg (hx.1 k) (le_of_lt (m.s_pos hx k))) (le_of_lt hm), ?_⟩
  unfold T
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt hm)

lemma T_mem_relInt {x : Fin K → ℝ} (hx : x ∈ m.RelIntSimplex) : m.T x ∈ m.RelIntSimplex := by
  have hxs := m.relInt_subset_simplex hx
  have hm := m.mFree_pos hxs
  refine ⟨fun k => div_pos (mul_pos (hx.1 k) (m.s_pos hxs k)) hm, (m.T_mem_simplex hxs).2⟩

lemma emIter_mem_relInt {x₀ : Fin K → ℝ} (hx₀ : x₀ ∈ m.RelIntSimplex) (t : ℕ) :
    m.emIter x₀ t ∈ m.RelIntSimplex := by
  induction t with
  | zero => exact hx₀
  | succ t ih =>
    simpa [emIter, Function.iterate_succ_apply'] using m.T_mem_relInt ih

lemma emIter_succ (x₀ : Fin K → ℝ) (t : ℕ) :
    m.emIter x₀ (t + 1) = m.T (m.emIter x₀ t) :=
  Function.iterate_succ_apply' m.T t x₀

lemma P_nonneg {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (gj : Fin G × Option (Fin K)) :
    0 ≤ m.P x gj := by
  rcases gj with ⟨g, j⟩
  cases j with
  | none =>
    exact mul_nonneg (m.w_nonneg g) (div_nonneg (m.hb_nonneg g) (le_of_lt (m.d_pos hx g)))
  | some k =>
    exact mul_nonneg (m.w_nonneg g)
      (div_nonneg (mul_nonneg (mul_nonneg (le_of_lt m.hτ_pos) (hx.1 k)) (le_of_lt (m.hA_pos k g)))
        (le_of_lt (m.d_pos hx g)))

lemma P_sum_source {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (g : Fin G) :
    ∑ j : Option (Fin K), m.P x (g, j) = m.w g := by
  rw [Fintype.sum_option]
  simp only [P]
  have hd := ne_of_gt (m.d_pos hx g)
  have h1 : ∑ k, m.w g * (m.τ * x k * m.A k g / m.d x g) =
      m.w g * ((m.τ * ∑ k, x k * m.A k g) / m.d x g) := by
    rw [Finset.mul_sum, Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [h1, ← mul_add, ← add_div]
  change m.w g * (m.d x g / m.d x g) = m.w g
  rw [div_self hd, mul_one]

lemma P_sum_gene {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (j : Option (Fin K)) :
    ∑ g : Fin G, m.P x (g, j) = m.Qsrc x j := by
  cases j with
  | none =>
    simp only [P, Qsrc]
    exact (m.one_sub_mFree_eq hx).symm
  | some k =>
    simp only [P, Qsrc, s]
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun g _ => by ring)

lemma P_sum {x : Fin K → ℝ} (hx : x ∈ m.Simplex) :
    ∑ gj : Fin G × Option (Fin K), m.P x gj = 1 := by
  rw [Fintype.sum_prod_type]
  simp_rw [m.P_sum_source hx, m.w_sum]

lemma P_support_le {x y : Fin K → ℝ} (_hx : x ∈ m.Simplex) (hy : y ∈ m.RelIntSimplex)
    (gj : Fin G × Option (Fin K)) (hpos : 0 < m.P x gj) :
    0 < m.P y gj := by
  have hys := m.relInt_subset_simplex hy
  rcases gj with ⟨g, j⟩
  cases j with
  | none =>
    simp only [P] at hpos ⊢
    have hw : 0 < m.w g := by
      by_contra h
      have hw0 : m.w g = 0 := le_antisymm (not_lt.mp h) (m.w_nonneg g)
      rw [hw0, zero_mul] at hpos; exact lt_irrefl 0 hpos
    have hb : 0 < m.b g := by
      by_contra h
      have hb0 : m.b g = 0 := le_antisymm (not_lt.mp h) (m.hb_nonneg g)
      rw [hb0, zero_div, mul_zero] at hpos; exact lt_irrefl 0 hpos
    exact mul_pos hw (div_pos hb (m.d_pos hys g))
  | some k =>
    simp only [P] at hpos ⊢
    have hw : 0 < m.w g := by
      by_contra h
      have hw0 : m.w g = 0 := le_antisymm (not_lt.mp h) (m.w_nonneg g)
      rw [hw0, zero_mul] at hpos; exact lt_irrefl 0 hpos
    exact mul_pos hw (div_pos (mul_pos (mul_pos m.hτ_pos (hy.1 k)) (m.hA_pos k g)) (m.d_pos hys g))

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

/-- The effective offset gene rate satisfies `d'_g(x) = (d_g(x) + c) / (1 + G c)` on `Δ`. -/
theorem effectiveModel_d_eq (c : ℝ) (hc : 0 < c) {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (g : Fin G) :
    (m.effectiveModel c hc).d x g = (m.d x g + c) / (1 + (G : ℝ) * c) := by
  simp only [effectiveModel, d]
  have hsum : m.τ * ∑ k, x k * ((m.A k g + c) / (1 + (G : ℝ) * c)) =
      (m.τ * (∑ k, x k * m.A k g) + m.τ * c) / (1 + (G : ℝ) * c) := by
    simp_rw [← mul_div_assoc, ← Finset.sum_div, mul_add, Finset.sum_add_distrib,
      ← Finset.sum_mul, hx.2, one_mul]
    ring
  rw [hsum, ← add_div]
  congr 1
  ring

/-- Uniform offset `c > 0` rescales `d_g(x) - d_g(y)` by `(1 + G c)^{-1}`
and therefore preserves the Proposition 1 rank criterion exactly. -/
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

/-! ## Section 2: KL non-negativity, log-sum inequality, and exact Pinsker inequality -/

/-- Non-negativity of KL divergence `KL(p ‖ q) ≥ 0` on any finite type
whenever `supp(p) ⊆ supp(q)`. -/
lemma klFin_nonneg {ι : Type*} [Fintype ι] {p q : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1)
    (hq : ∀ i, 0 ≤ q i) (hq_sum : ∑ i, q i = 1)
    (hsupp : ∀ i, 0 < p i → 0 < q i) :
    0 ≤ klFin p q := by
  have hterm : ∀ i : ι, p i - q i ≤ p i * Real.log (p i / q i) := by
    intro i
    rcases eq_or_lt_of_le (hp i) with h0 | hpos
    · rw [← h0]; simp; linarith [hq i]
    · have hqi := hsupp i hpos
      have hlog := Real.log_le_sub_one_of_pos (div_pos hqi hpos)
      have hneg : Real.log (q i / p i) = -Real.log (p i / q i) := by
        rw [Real.log_div (ne_of_gt hqi) (ne_of_gt hpos),
            Real.log_div (ne_of_gt hpos) (ne_of_gt hqi)]
        ring
      rw [hneg] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hpos)
      have hqp : p i * (q i / p i - 1) = q i - p i := by
        field_simp [ne_of_gt hpos]
      rw [hqp] at hmul
      linarith
  have hsum : ∑ i : ι, (p i - q i) ≤ ∑ i : ι, p i * Real.log (p i / q i) :=
    Finset.sum_le_sum (fun i _ => hterm i)
  rw [Finset.sum_sub_distrib, hp_sum, hq_sum, sub_self] at hsum
  exact hsum

/-- Non-negativity of Bernoulli KL divergence `kl(p, q) ≥ 0` whenever
`p, q ∈ [0, 1]`, `p > 0 → q > 0`, and `p < 1 → q < 1`. -/
lemma klBern_nonneg {p q : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    (h1 : 0 < p → 0 < q) (h2 : p < 1 → q < 1) :
    0 ≤ klBern p q := by
  let pv : Fin 2 → ℝ := ![p, 1 - p]
  let qv : Fin 2 → ℝ := ![q, 1 - q]
  have hpv : ∀ i, 0 ≤ pv i := by intro i; fin_cases i <;> simp [pv] <;> linarith
  have hqv : ∀ i, 0 ≤ qv i := by intro i; fin_cases i <;> simp [qv] <;> linarith
  have hp_sum : ∑ i, pv i = 1 := by simp [pv, Fin.sum_univ_two]
  have hq_sum : ∑ i, qv i = 1 := by simp [qv, Fin.sum_univ_two]
  have hsupp : ∀ i, 0 < pv i → 0 < qv i := by
    intro i hi
    fin_cases i
    · simpa [pv, qv] using h1 (by simpa [pv] using hi)
    · have : p < 1 := by simp [pv] at hi; linarith
      have := h2 this
      simp [qv]; linarith
  have hkl := klFin_nonneg hpv hp_sum hqv hq_sum hsupp
  simpa [klFin, klBern, pv, qv, Fin.sum_univ_two] using hkl

/-- Exact log-sum inequality on any finite index set:
`(∑ i, a_i) log((∑ i, a_i) / (∑ i, b_i)) ≤ ∑ i, a_i log(a_i / b_i)`
whenever `a_i, b_i ≥ 0` and `a_i > 0 → b_i > 0`. -/
theorem log_sum_inequality {ι : Type*} [Fintype ι] {a b : ι → ℝ}
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) (hsupp : ∀ i, 0 < a i → 0 < b i) :
    (∑ i, a i) * Real.log ((∑ i, a i) / (∑ i, b i)) ≤ ∑ i, a i * Real.log (a i / b i) := by
  set A := ∑ i, a i
  set B := ∑ i, b i
  have hA_nn : 0 ≤ A := Finset.sum_nonneg (fun i _ => ha i)
  rcases eq_or_lt_of_le hA_nn with hA0 | hApos
  · have ha0 : ∀ i, a i = 0 := fun i =>
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => ha j)).mp hA0.symm i (Finset.mem_univ i)
    simp [A, ha0]
  · have hex : ∃ i₀, 0 < a i₀ := by
      by_contra h
      push_neg at h
      have h0 : A = 0 := Finset.sum_eq_zero (fun i _ => le_antisymm (h i) (ha i))
      linarith
    obtain ⟨i₀, hi₀⟩ := hex
    have hBpos : 0 < B := lt_of_lt_of_le (hsupp i₀ hi₀)
      (Finset.single_le_sum (fun i _ => hb i) (Finset.mem_univ i₀))
    have hterm : ∀ i, a i - (A / B) * b i ≤
        a i * Real.log (a i / b i) - a i * Real.log (A / B) := by
      intro i
      rcases eq_or_lt_of_le (ha i) with hai0 | haipos
      · rw [← hai0]
        simp only [zero_sub, zero_mul, sub_zero]
        have hnn : 0 ≤ (A / B) * b i := mul_nonneg (div_nonneg (le_of_lt hApos) (le_of_lt hBpos)) (hb i)
        linarith
      · have hbipos := hsupp i haipos
        have hrpos : 0 < (A * b i) / (B * a i) := div_pos (mul_pos hApos hbipos) (mul_pos hBpos haipos)
        have hlog := Real.log_le_sub_one_of_pos hrpos
        have hlog_eq : Real.log ((A * b i) / (B * a i)) =
            Real.log (A / B) - Real.log (a i / b i) := by
          rw [Real.log_div (ne_of_gt (mul_pos hApos hbipos)) (ne_of_gt (mul_pos hBpos haipos)),
              Real.log_mul (ne_of_gt hApos) (ne_of_gt hbipos),
              Real.log_mul (ne_of_gt hBpos) (ne_of_gt haipos),
              Real.log_div (ne_of_gt hApos) (ne_of_gt hBpos),
              Real.log_div (ne_of_gt haipos) (ne_of_gt hbipos)]
          ring
        rw [hlog_eq] at hlog
        have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt haipos)
        have hrhs : a i * ((A * b i) / (B * a i) - 1) = (A / B) * b i - a i := by
          field_simp [ne_of_gt haipos, ne_of_gt hBpos]
          ring
        rw [hrhs] at hmul
        linarith
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hterm i)
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_sub_distrib, ← Finset.sum_mul] at hsum
    change A - (A / B) * B ≤ (∑ i, a i * Real.log (a i / b i)) - A * Real.log (A / B) at hsum
    rw [div_mul_cancel₀ A (ne_of_gt hBpos), sub_self] at hsum
    linarith

/-- KL data-processing inequality under marginalization over the first coordinate:
`KL(p_2 ‖ q_2) ≤ KL(p ‖ q)`. -/
theorem kl_marginal_le {α β : Type*} [Fintype α] [Fintype β] {p q : α × β → ℝ}
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x) (hsupp : ∀ x, 0 < p x → 0 < q x) :
    klFin (fun b => ∑ a, p (a, b)) (fun b => ∑ a, q (a, b)) ≤ klFin p q := by
  unfold klFin
  rw [Fintype.sum_prod_type_right]
  refine Finset.sum_le_sum (fun b _ => ?_)
  exact log_sum_inequality (fun a => hp (a, b)) (fun a => hq (a, b)) (fun a => hsupp (a, b))

/-- Pointwise rational lower bound behind Pinsker's inequality:
for all `u > 0`, `3 (u - 1)^2 / (2 u + 4) ≤ u log u - u + 1`. -/
private lemma pinsker_pointwise {u : ℝ} (hu : 0 < u) :
    3 * (u - 1) ^ 2 / (2 * u + 4) ≤ u * Real.log u - u + 1 := by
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
    · have hmono : MonotoneOn g (Set.Ici (1 : ℝ)) := by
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
    · have hanti : AntitoneOn g (Set.Ioc (0 : ℝ) 1) := by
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
`(∑ k, |p_k - q_k|)^2 ≤ 2 KL(p ‖ q)`. -/
theorem pinsker_l1 {n : ℕ} {p q : Fin n → ℝ}
    (hp : ∀ k, 0 ≤ p k) (hp_sum : ∑ k, p k = 1)
    (hq : ∀ k, 0 < q k) (hq_sum : ∑ k, q k = 1) :
    (∑ k, |p k - q k|) ^ 2 ≤ 2 * klFin p q := by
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
  have hsum_bound : ∑ k, (p k - q k) ^ 2 / w k ≤ klFin p q := by
    have hs := Finset.sum_le_sum (s := Finset.univ) (fun k _ => hterm k)
    have hr : ∑ k, (p k * Real.log (p k / q k) - p k + q k) = klFin p q := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, hp_sum, hq_sum]
      unfold klFin
      ring
    linarith
  have hw_sum : ∑ k, w k = 2 := by
    simp only [w, Finset.sum_add_distrib, ← Finset.mul_sum, hp_sum, hq_sum]
    norm_num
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

/-! ## Section 3: Proposition 1 (Conditional mode) and Scope for Gibbs (`α > 1`) -/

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
  have hbox : IsCompact (Set.pi Set.univ fun _ : Fin K => Set.Icc (0 : ℝ) 1) :=
    isCompact_univ_pi (fun _ => isCompact_Icc)
  have hsub : m.Simplex ⊆ Set.pi Set.univ fun _ : Fin K => Set.Icc (0 : ℝ) 1 := by
    intro x hx k _
    refine ⟨hx.1 k, ?_⟩
    rw [← hx.2]
    exact Finset.single_le_sum (fun j _ => hx.1 j) (Finset.mem_univ k)
  have hclosed : IsClosed m.Simplex := by
    have h1 : IsClosed { x : Fin K → ℝ | ∀ k, 0 ≤ x k } := by
      have : { x : Fin K → ℝ | ∀ k, 0 ≤ x k } = ⋂ k : Fin K, { x | 0 ≤ x k } := by
        ext x; simp
      rw [this]
      exact isClosed_iInter fun k => isClosed_le continuous_const (continuous_apply k)
    have h2 : IsClosed { x : Fin K → ℝ | ∑ k, x k = 1 } :=
      isClosed_eq (continuous_finset_sum _ fun k _ => continuous_apply k) continuous_const
    exact h1.inter h2
  exact hbox.of_isClosed_subset hclosed hsub

lemma d_continuous (g : Fin G) : Continuous (fun x => m.d x g) := by
  unfold d
  exact continuous_const.add
    (continuous_const.mul (continuous_finset_sum _ fun k _ => (continuous_apply k).mul continuous_const))

lemma F_continuousOn : ContinuousOn m.F m.Simplex := by
  unfold F
  refine continuousOn_finset_sum _ fun g _ => ?_
  refine continuousOn_const.mul ?_
  exact ContinuousOn.log (m.d_continuous g).continuousOn (fun x hx => ne_of_gt (m.d_pos hx g))

/-- First-order directional derivative of `F` along `t ↦ x + t • v` at `t = 0`. -/
theorem hasDerivAt_F_line {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (v : Fin K → ℝ) :
    HasDerivAt (fun t : ℝ => m.F (x + t • v)) (∑ k, v k * m.s x k) 0 := by
  have hterm : ∀ g : Fin G,
      HasDerivAt (fun t : ℝ => m.w g * Real.log (m.d (x + t • v) g))
        (m.w g * ((m.τ * ∑ k, v k * m.A k g) / m.d x g)) 0 := by
    intro g
    have hd : HasDerivAt (fun t : ℝ => m.d (x + t • v) g) (m.τ * ∑ k, v k * m.A k g) 0 := by
      have heq : (fun t : ℝ => m.d (x + t • v) g) =
          fun t => m.d x g + t * (m.τ * ∑ k, v k * m.A k g) := by
        ext t
        simp only [d, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul,
          Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
        ring
      rw [heq]
      have h := (hasDerivAt_const (0 : ℝ) (m.d x g)).add
        ((hasDerivAt_id (0 : ℝ)).mul_const (m.τ * ∑ k, v k * m.A k g))
      simpa using h
    have hd0 : m.d (x + (0 : ℝ) • v) g ≠ 0 := by
      simpa using ne_of_gt (m.d_pos hx g)
    have hlog := hd.log hd0
    simpa [zero_smul, add_zero] using hlog.const_mul (m.w g)
  have hsum := HasDerivAt.sum (u := Finset.univ) (fun g _ => hterm g)
  convert hsum using 1
  unfold s
  simp_rw [← mul_assoc, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun g _ => ?_)
  rw [Finset.sum_div, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun k _ => by ring)

/-- **Bonus:** Exact second directional derivative (Hessian quadratic form) of `F`:
`v^T ∇²F(x) v = - τ^2 ∑ g, (w_g / d_g(x)^2) (∑ k, v_k A_{kg})^2 ≤ 0`. -/
theorem hasDerivAt_grad_line {x : Fin K → ℝ} (hx : x ∈ m.Simplex) (v : Fin K → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ k, v k * m.s (x + t • v) k)
      (-∑ g, m.w g / (m.d x g) ^ 2 * (m.τ * ∑ k, v k * m.A k g) ^ 2) 0 := by
  have heq : (fun t : ℝ => ∑ k, v k * m.s (x + t • v) k) =
      fun t => ∑ g, m.w g * (m.τ * ∑ k, v k * m.A k g) / m.d (x + t • v) g := by
    ext t
    unfold s
    simp_rw [← mul_assoc, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [heq]
  have hterm : ∀ g : Fin G,
      HasDerivAt (fun t : ℝ => m.w g * (m.τ * ∑ k, v k * m.A k g) / m.d (x + t • v) g)
        (-(m.w g / (m.d x g) ^ 2 * (m.τ * ∑ k, v k * m.A k g) ^ 2)) 0 := by
    intro g
    have hd : HasDerivAt (fun t : ℝ => m.d (x + t • v) g) (m.τ * ∑ k, v k * m.A k g) 0 := by
      have heqd : (fun t : ℝ => m.d (x + t • v) g) =
          fun t => m.d x g + t * (m.τ * ∑ k, v k * m.A k g) := by
        ext t
        simp only [d, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul,
          Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
        ring
      rw [heqd]
      have h := (hasDerivAt_const (0 : ℝ) (m.d x g)).add
        ((hasDerivAt_id (0 : ℝ)).mul_const (m.τ * ∑ k, v k * m.A k g))
      simpa using h
    have hd0 : m.d (x + (0 : ℝ) • v) g ≠ 0 := by
      simpa using ne_of_gt (m.d_pos hx g)
    have hdiv := (hasDerivAt_const (0 : ℝ) (m.w g * (m.τ * ∑ k, v k * m.A k g))).div hd hd0
    convert hdiv using 1
    simp only [zero_smul, add_zero, zero_mul, zero_sub]
    ring
  have hsum := HasDerivAt.sum (u := Finset.univ) (fun g _ => hterm g)
  simpa [Finset.sum_neg_distrib] using hsum

/-- First-order concavity inequality: `F(y) - F(x) ≤ ∇F(x)^T (y - x)` for all `x, y ∈ Δ`. -/
theorem F_le_tangent {x y : Fin K → ℝ} (hx : x ∈ m.Simplex) (hy : y ∈ m.Simplex) :
    m.F y - m.F x ≤ ∑ k, (y k - x k) * m.s x k := by
  have h1 : m.F y - m.F x = ∑ g, m.w g * Real.log (m.d y g / m.d x g) := by
    unfold F
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    rw [Real.log_div (ne_of_gt (m.d_pos hy g)) (ne_of_gt (m.d_pos hx g))]
    ring
  have h2 : ∑ g, m.w g * Real.log (m.d y g / m.d x g) ≤
      ∑ g, m.w g * (m.d y g / m.d x g - 1) := by
    refine Finset.sum_le_sum (fun g _ => ?_)
    exact mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (m.d_pos hy g) (m.d_pos hx g)))
      (m.w_nonneg g)
  have h3 : ∑ g, m.w g * (m.d y g / m.d x g - 1) = ∑ k, (y k - x k) * m.s x k := by
    unfold s
    simp_rw [← mul_assoc, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    have hd := ne_of_gt (m.d_pos hx g)
    have hdiff := m.d_sub y x g
    have hsum : ∑ k, (y k - x k) * m.τ * (m.w g * m.A k g / m.d x g) =
        m.w g * (m.τ * ∑ k, (y k - x k) * m.A k g) / m.d x g := by
      rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl (fun k _ => by ring)
    rw [hsum, ← hdiff]
    field_simp [hd]
  linarith

/-- **Proposition 1 (Concavity):** `F` is concave on the unit simplex `Δ`. -/
theorem F_concave : ConcaveOn ℝ m.Simplex m.F := by
  refine ⟨m.simplex_convex, ?_⟩
  intro x hx y hy a b ha hb hab
  unfold F
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun g _ => ?_)
  rw [m.d_convex_comb x y a b hab g]
  have hlog := strictConcaveOn_log_Ioi.concaveOn.2
    (Set.mem_Ioi.mpr (m.d_pos hx g)) (Set.mem_Ioi.mpr (m.d_pos hy g)) ha hb hab
  simp only [smul_eq_mul] at hlog
  have hmul := mul_le_mul_of_nonneg_left hlog (m.w_nonneg g)
  linarith

/-- **Proposition 1 (Upper level sets are convex):** Unimodality of the `α = 1` posterior. -/
theorem F_upper_level_set_convex (c : ℝ) :
    Convex ℝ { x ∈ m.Simplex | c ≤ m.F x } := by
  intro x hx y hy a b ha hb hab
  refine ⟨m.simplex_convex hx.1 hy.1 ha hb hab, ?_⟩
  have hconc := m.F_concave.2 hx.1 hy.1 ha hb hab
  simp only [smul_eq_mul] at hconc
  have hc : c = a * c + b * c := by rw [← add_mul, hab, one_mul]
  nlinarith [hx.2, hy.2]

/-- **Proposition 1 (Exact iff strict-concavity criterion):**
`F` is strictly concave on `Δ` iff `ker(A_{·, E}^T) ∩ 1^⊥ = {0}`
(equivalently `rank([A_{·, E}  1]) = K`). -/
theorem strictConcaveOn_F_iff :
    StrictConcaveOn ℝ m.Simplex m.F ↔ m.Identifiable := by
  constructor
  · intro hsc v hv hzero
    by_contra hvne
    have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr m.hK
    let u₀ := m.uniformPoint
    have hu₀ : u₀ ∈ m.RelIntSimplex := m.uniformPoint_mem_relInt
    have hbound : ∃ ε : ℝ, 0 < ε ∧ ∀ k, ε * |v k| ≤ 1 / (K : ℝ) := by
      let Mv : ℝ := 1 + ∑ k, |v k|
      have hMv : 0 < Mv := by
        have : 0 ≤ ∑ k, |v k| := Finset.sum_nonneg (fun k _ => abs_nonneg _)
        dsimp only [Mv]; linarith
      refine ⟨(1 / (K : ℝ)) / Mv, div_pos (div_pos one_pos hKpos) hMv, fun k => ?_⟩
      have hle : |v k| ≤ Mv := by
        have h1 : |v k| ≤ ∑ j, |v j| :=
          Finset.single_le_sum (fun j _ => abs_nonneg (v j)) (Finset.mem_univ k)
        dsimp only [Mv]; linarith
      calc
        (1 / (K : ℝ)) / Mv * |v k|
            ≤ (1 / (K : ℝ)) / Mv * Mv :=
              mul_le_mul_of_nonneg_left hle (le_of_lt (div_pos (div_pos one_pos hKpos) hMv))
        _ = 1 / (K : ℝ) := div_mul_cancel₀ _ (ne_of_gt hMv)
    obtain ⟨ε, hε, hεb⟩ := hbound
    let x : Fin K → ℝ := u₀ + ε • v
    let y : Fin K → ℝ := u₀ - ε • v
    have hx : x ∈ m.Simplex := by
      refine ⟨fun k => ?_, ?_⟩
      · simp only [x, u₀, uniformPoint, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        have := hεb k
        have h1 : -(ε * |v k|) ≤ ε * v k := by
          rw [← mul_neg]
          exact mul_le_mul_of_nonneg_left (neg_abs_le (v k)) (le_of_lt hε)
        linarith
      · simp only [x, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
          ← Finset.mul_sum, hu₀.2, hv, mul_zero, add_zero]
    have hy : y ∈ m.Simplex := by
      refine ⟨fun k => ?_, ?_⟩
      · simp only [y, u₀, uniformPoint, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        have := hεb k
        have h1 : ε * v k ≤ ε * |v k| :=
          mul_le_mul_of_nonneg_left (le_abs_self (v k)) (le_of_lt hε)
        linarith
      · simp only [y, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_sub_distrib,
          ← Finset.mul_sum, hu₀.2, hv, mul_zero, sub_zero]
    have hxy : x ≠ y := by
      intro heq
      apply hvne
      ext k
      have hk := congr_fun heq k
      simp only [x, y, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at hk
      have h2 : 2 * ε * v k = 0 := by linarith
      have : (2 * ε) ≠ 0 := by linarith
      exact (mul_eq_zero.mp h2).resolve_left this
    have hmid : (1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y = u₀ := by
      ext k
      simp only [x, y, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    have hstrict := hsc.2 hx hy hxy (by norm_num : (0 : ℝ) < 1 / 2)
      (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
    rw [hmid] at hstrict
    have hFx : m.F x = m.F u₀ := by
      unfold F
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rcases eq_or_lt_of_le (m.w_nonneg g) with hw0 | hwpos
      · rw [← hw0]; simp
      · congr 2
        have hdx : m.d x g - m.d u₀ g = 0 := by
          rw [m.d_sub]
          have : ∑ k, (x k - u₀ k) * m.A k g = ε * ∑ k, v k * m.A k g := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            simp only [x, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
          rw [this, hzero g ((m.w_pos_iff g).mp hwpos), mul_zero, mul_zero]
        linarith
    have hFy : m.F y = m.F u₀ := by
      unfold F
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rcases eq_or_lt_of_le (m.w_nonneg g) with hw0 | hwpos
      · rw [← hw0]; simp
      · congr 2
        have hdy : m.d y g - m.d u₀ g = 0 := by
          rw [m.d_sub]
          have : ∑ k, (y k - u₀ k) * m.A k g = -ε * ∑ k, v k * m.A k g := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            simp only [y, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
          rw [this, hzero g ((m.w_pos_iff g).mp hwpos), mul_zero, mul_zero]
        linarith
    rw [hFx, hFy] at hstrict
    simp only [smul_eq_mul] at hstrict
    linarith
  · intro hident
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
    have hex : ∃ g : Fin G, 0 < m.w g ∧ m.d x g ≠ m.d y g := by
      by_contra h
      push_neg at h
      apply hvne
      apply hident _ hvsum
      intro g hg
      have hdg : m.d x g = m.d y g := h g ((m.w_pos_iff g).mpr hg)
      have hsub := m.d_sub x y g
      rw [hdg, sub_self] at hsub
      exact (mul_eq_zero.mp hsub.symm).resolve_left (ne_of_gt m.hτ_pos)
    obtain ⟨g₀, hg₀_pos, hg₀_ne⟩ := hex
    unfold F
    simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_lt_sum (fun g _ => ?_) ⟨g₀, Finset.mem_univ g₀, ?_⟩
    · rw [m.d_convex_comb x y a b hab g]
      have hlog := strictConcaveOn_log_Ioi.concaveOn.2
        (Set.mem_Ioi.mpr (m.d_pos hx g)) (Set.mem_Ioi.mpr (m.d_pos hy g))
        (le_of_lt ha) (le_of_lt hb) hab
      simp only [smul_eq_mul] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (m.w_nonneg g)
      linarith
    · rw [m.d_convex_comb x y a b hab g₀]
      have hlog := strictConcaveOn_log_Ioi.2
        (Set.mem_Ioi.mpr (m.d_pos hx g₀)) (Set.mem_Ioi.mpr (m.d_pos hy g₀))
        hg₀_ne ha hb hab
      simp only [smul_eq_mul] at hlog
      have hmul := mul_lt_mul_of_pos_left hlog hg₀_pos
      linarith

/-- Linear-algebra equivalence: `Identifiable` holds iff `v ↦ (A_{·, E}^T v, 1^T v)`
is injective, i.e., `rank([A_{·, E}  1]) = K`. -/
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
    · ext ⟨g, hg⟩; simpa using hzero g hg
    · simpa using hv

theorem exists_global_maximizer :
    ∃ xstar ∈ m.Simplex, ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar :=
  m.simplex_isCompact.exists_isMaxOn ⟨m.uniformPoint, m.uniformPoint_mem_simplex⟩
    m.F_continuousOn

theorem maximizer_set_convex :
    Convex ℝ { x ∈ m.Simplex | ∀ y ∈ m.Simplex, m.F y ≤ m.F x } := by
  intro x hx y hy a b ha hb hab
  refine ⟨m.simplex_convex hx.1 hy.1 ha hb hab, fun u hu => ?_⟩
  have h1 := m.F_concave.2 hx.1 hy.1 ha hb hab
  simp only [smul_eq_mul] at h1
  have hcomb : m.F u = a * m.F u + b * m.F u := by rw [← add_mul, hab, one_mul]
  nlinarith [hx.2 u hu, hy.2 u hu]

/-- **Proposition 1 (Unique mode under rank criterion):**
Under `Identifiable`, `F` attains a unique global mode `x^* ∈ Δ`. -/
theorem exists_unique_global_maximizer (hident : m.Identifiable) :
    ∃! xstar, xstar ∈ m.Simplex ∧ ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar := by
  obtain ⟨xstar, hmem, hmax⟩ := m.exists_global_maximizer
  refine ⟨xstar, ⟨hmem, hmax⟩, ?_⟩
  intro u ⟨humem, humax⟩
  by_contra hne
  have hsc := (m.strictConcaveOn_F_iff.mpr hident).2
    humem hmem hne (by norm_num : (0 : ℝ) < 1 / 2)
    (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  have hmid : (1 / 2 : ℝ) • u + (1 / 2 : ℝ) • xstar ∈ m.Simplex :=
    m.simplex_convex humem hmem (by norm_num) (by norm_num) (by norm_num)
  have hle := hmax _ hmid
  have heq : m.F u = m.F xstar := le_antisymm (hmax u humem) (humax xstar hmem)
  simp only [smul_eq_mul, heq] at hsc
  linarith

/-- **Scope for Gibbs (`α > 1`):** Strict concavity of `logPost α` on `ri(Δ)` regardless of rank. -/
theorem strictConcaveOn_logPost {α : ℝ} (hα : 1 < α) :
    StrictConcaveOn ℝ m.RelIntSimplex (m.logPost α) := by
  refine ⟨m.relIntSimplex_convex, ?_⟩
  intro x hx y hy hxy a b ha hb hab
  have hF := m.F_concave.2 (m.relInt_subset_simplex hx) (m.relInt_subset_simplex hy)
    (le_of_lt ha) (le_of_lt hb) hab
  have hne_coord : ∃ k : Fin K, x k ≠ y k := by
    by_contra h
    push_neg at h
    exact hxy (funext h)
  obtain ⟨k₀, hk₀⟩ := hne_coord
  have hprior : a * (∑ k, Real.log (x k)) + b * (∑ k, Real.log (y k)) <
      ∑ k, Real.log ((a • x + b • y) k) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_lt_sum (fun k _ => ?_) ⟨k₀, Finset.mem_univ k₀, ?_⟩
    · have hlog := strictConcaveOn_log_Ioi.concaveOn.2
        (Set.mem_Ioi.mpr (hx.1 k)) (Set.mem_Ioi.mpr (hy.1 k))
        (le_of_lt ha) (le_of_lt hb) hab
      simpa [smul_eq_mul] using hlog
    · have hlog := strictConcaveOn_log_Ioi.2
        (Set.mem_Ioi.mpr (hx.1 k₀)) (Set.mem_Ioi.mpr (hy.1 k₀)) hk₀ ha hb hab
      simpa [smul_eq_mul] using hlog
  have hα' : 0 < α - 1 := sub_pos.mpr hα
  have hD := m.D_pos
  unfold logPost
  simp only [smul_eq_mul] at hF ⊢
  nlinarith

lemma postDensity_eq_exp_logPost {α : ℝ} {x : Fin K → ℝ} (hx : x ∈ m.RelIntSimplex) :
    m.postDensity α x = Real.exp (m.logPost α x) := by
  unfold postDensity logPost F w
  have hDF : m.D * ∑ g, m.X g / m.D * Real.log (m.d x g) =
      ∑ g, m.X g * Real.log (m.d x g) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun g _ => ?_)
    have hDne := ne_of_gt m.D_pos
    field_simp [hDne]
  rw [hDF, Real.exp_add, Real.exp_sum, Finset.mul_sum, Real.exp_sum]
  congr 1
  · refine Finset.prod_congr rfl (fun g _ => ?_)
    rw [Real.rpow_def_of_pos (m.d_pos (m.relInt_subset_simplex hx) g), mul_comm]
  · refine Finset.prod_congr rfl (fun k _ => ?_)
    rw [Real.rpow_def_of_pos (hx.1 k), mul_comm]

lemma postDensity_boundary_eq_zero {α : ℝ} (hα : 1 < α) {x : Fin K → ℝ}
    (hx : x ∈ m.Simplex) (hnot : x ∉ m.RelIntSimplex) :
    m.postDensity α x = 0 := by
  have hex : ∃ k : Fin K, x k = 0 := by
    by_contra h
    push_neg at h
    exact hnot ⟨fun k => lt_of_le_of_ne (hx.1 k) (Ne.symm (h k)), hx.2⟩
  obtain ⟨k₀, hk₀⟩ := hex
  unfold postDensity
  have hzero : ∏ k, (x k) ^ (α - 1) = 0 := by
    refine Finset.prod_eq_zero (Finset.mem_univ k₀) ?_
    rw [hk₀, Real.zero_rpow (ne_of_gt (sub_pos.mpr hα))]
  rw [hzero, mul_zero]

lemma postDensity_continuousOn {α : ℝ} (hα : 1 < α) :
    ContinuousOn (m.postDensity α) m.Simplex := by
  unfold postDensity
  refine ContinuousOn.mul ?_ ?_
  · refine continuousOn_finset_prod _ fun g _ => ?_
    exact ContinuousOn.rpow_const (m.d_continuous g).continuousOn
      (fun x hx => Or.inl (ne_of_gt (m.d_pos hx g)))
  · refine continuousOn_finset_prod _ fun k _ => ?_
    exact ContinuousOn.rpow_const (continuous_apply k).continuousOn
      (fun _ _ => Or.inr (le_of_lt (sub_pos.mpr hα)))

/-- **Scope for Gibbs (`α > 1`):** Unique interior mode in `ri(Δ)` regardless of rank. -/
theorem exists_unique_interior_mode_alpha_gt_one {α : ℝ} (hα : 1 < α) :
    ∃! xstar, xstar ∈ m.RelIntSimplex ∧
      ∀ x ∈ m.RelIntSimplex, m.logPost α x ≤ m.logPost α xstar := by
  obtain ⟨xstar, hmem, hmax⟩ :=
    m.simplex_isCompact.exists_isMaxOn ⟨m.uniformPoint, m.uniformPoint_mem_simplex⟩
      (m.postDensity_continuousOn hα)
  have hrel : xstar ∈ m.RelIntSimplex := by
    by_contra hnot
    have h0 := m.postDensity_boundary_eq_zero hα hmem hnot
    have hpos : 0 < m.postDensity α m.uniformPoint := by
      rw [m.postDensity_eq_exp_logPost m.uniformPoint_mem_relInt]
      exact Real.exp_pos _
    have hle : m.postDensity α m.uniformPoint ≤ m.postDensity α xstar :=
      hmax m.uniformPoint_mem_simplex
    linarith
  have hmax_log : ∀ x ∈ m.RelIntSimplex, m.logPost α x ≤ m.logPost α xstar := by
    intro x hx
    have hle : m.postDensity α x ≤ m.postDensity α xstar :=
      hmax (m.relInt_subset_simplex hx)
    rw [m.postDensity_eq_exp_logPost hx, m.postDensity_eq_exp_logPost hrel] at hle
    exact Real.exp_le_exp.mp hle
  refine ⟨xstar, ⟨hrel, hmax_log⟩, ?_⟩
  intro u ⟨hurel, humax⟩
  by_contra hne
  have hsc := (m.strictConcaveOn_logPost hα).2
    hurel hrel hne (by norm_num : (0 : ℝ) < 1 / 2)
    (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  have hmid : (1 / 2 : ℝ) • u + (1 / 2 : ℝ) • xstar ∈ m.RelIntSimplex :=
    m.relIntSimplex_convex hurel hrel (by norm_num) (by norm_num) (by norm_num)
  have hle := hmax_log _ hmid
  have heq : m.logPost α u = m.logPost α xstar :=
    le_antisymm (hmax_log u hurel) (humax xstar hrel)
  simp only [smul_eq_mul, heq] at hsc
  linarith

/-! ## Section 4: Proposition 2 via the single Allocation Identity `(S1)` -/

/-- **Allocation Identity `(S1)`:** For any `x ∈ Δ` and `y ∈ ri(Δ)`,
```
  F(y) - F(x) = KL(P_x ‖ P_y) + m(x) ∑_{k: x_k > 0} T_k(x) log(y_k / x_k).
```
Note that `T_k(x) = 0` whenever `x_k = 0`, so zero entries of `x` drop out automatically. -/
theorem allocation_identity {x y : Fin K → ℝ}
    (hx : x ∈ m.Simplex) (hy : y ∈ m.RelIntSimplex) :
    m.F y - m.F x =
      klFin (m.P x) (m.P y) + m.mFree x * ∑ k, m.T x k * Real.log (y k / x k) := by
  have hys := m.relInt_subset_simplex hy
  have hm := ne_of_gt (m.mFree_pos hx)
  -- Expand KL(P_x ‖ P_y) by separating the gene-rate ratio d_g(y)/d_g(x) and the free-source ratio x_k/y_k.
  have hkl : klFin (m.P x) (m.P y) =
      (m.F y - m.F x) - m.mFree x * ∑ k, m.T x k * Real.log (y k / x k) := by
    unfold klFin
    rw [Fintype.sum_prod_type]
    have hgene : ∀ g : Fin G,
        ∑ j : Option (Fin K), m.P x (g, j) * Real.log (m.P x (g, j) / m.P y (g, j)) =
          m.w g * Real.log (m.d y g / m.d x g) -
            ∑ k, m.P x (g, some k) * Real.log (y k / x k) := by
      intro g
      rw [Fintype.sum_option]
      have hbg : m.P x (g, none) * Real.log (m.P x (g, none) / m.P y (g, none)) =
          m.P x (g, none) * Real.log (m.d y g / m.d x g) := by
        simp only [P]
        rcases eq_or_lt_of_le (m.w_nonneg g) with hw0 | hwpos
        · rw [← hw0]; simp
        · rcases eq_or_lt_of_le (m.hb_nonneg g) with hb0 | hbpos
          · rw [← hb0]; simp
          · congr 2
            have hwne := ne_of_gt hwpos
            have hbne := ne_of_gt hbpos
            have hdx := ne_of_gt (m.d_pos hx g)
            have hdy := ne_of_gt (m.d_pos hys g)
            field_simp [hwne, hbne, hdx, hdy]
            ring
      have hfree : ∀ k : Fin K,
          m.P x (g, some k) * Real.log (m.P x (g, some k) / m.P y (g, some k)) =
            m.P x (g, some k) * Real.log (m.d y g / m.d x g) -
              m.P x (g, some k) * Real.log (y k / x k) := by
        intro k
        simp only [P]
        rcases eq_or_lt_of_le (m.w_nonneg g) with hw0 | hwpos
        · rw [← hw0]; simp
        · rcases eq_or_lt_of_le (hx.1 k) with hxk0 | hxkpos
          · rw [← hxk0]; simp
          · have hdx := m.d_pos hx g
            have hdy := m.d_pos hys g
            have hratio :
                (m.w g * (m.τ * x k * m.A k g / m.d x g)) /
                  (m.w g * (m.τ * y k * m.A k g / m.d y g)) =
                (m.d y g / m.d x g) / (y k / x k) := by
              have hwne := ne_of_gt hwpos
              have hτne := ne_of_gt m.hτ_pos
              have hAne := ne_of_gt (m.hA_pos k g)
              have hxne := ne_of_gt hxkpos
              have hyne := ne_of_gt (hy.1 k)
              field_simp [hwne, hτne, hAne, hxne, hyne, ne_of_gt hdx, ne_of_gt hdy]
              ring
            rw [hratio, Real.log_div (ne_of_gt (div_pos hdy hdx))
              (ne_of_gt (div_pos (hy.1 k) hxkpos))]
            ring
      rw [hbg]
      simp_rw [hfree, Finset.sum_sub_distrib]
      have hcomb :
          m.P x (g, none) * Real.log (m.d y g / m.d x g) +
            ∑ k, m.P x (g, some k) * Real.log (m.d y g / m.d x g) =
          m.w g * Real.log (m.d y g / m.d x g) := by
        rw [← Finset.sum_mul, ← add_mul]
        have htot : m.P x (g, none) + ∑ k, m.P x (g, some k) = m.w g := by
          simpa [Fintype.sum_option] using m.P_sum_source hx g
        rw [htot]
      linarith
    simp_rw [hgene, Finset.sum_sub_distrib]
    have hFdiff : ∑ g, m.w g * Real.log (m.d y g / m.d x g) = m.F y - m.F x := by
      unfold F
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      rw [Real.log_div (ne_of_gt (m.d_pos hys g)) (ne_of_gt (m.d_pos hx g))]
      ring
    have hTsum :
        ∑ g, ∑ k, m.P x (g, some k) * Real.log (y k / x k) =
          m.mFree x * ∑ k, m.T x k * Real.log (y k / x k) := by
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [← Finset.sum_mul]
      have hmarg : ∑ g, m.P x (g, some k) = m.mFree x * m.T x k := by
        rw [m.P_sum_gene hx (some k)]
        simp only [Qsrc, T]
        exact (mul_div_cancel₀ _ hm).symm
      rw [hmarg, mul_assoc]
    rw [hFdiff, hTsum]
  linarith

/-! ### Part 4.1: Exact EM surrogate optimality and monotone ascent from `(S1)` -/

/-- EM surrogate optimality: at `x ∈ ri(Δ)`, the per-read EM surrogate
`m(x) ∑ k, T_k(x) log y_k` is uniquely maximized at `y = T(x)` with loss `m(x) KL(T(x) ‖ y)`. -/
theorem em_surrogate_loss {x y : Fin K → ℝ}
    (hx : x ∈ m.RelIntSimplex) (hy : y ∈ m.RelIntSimplex) :
    m.mFree x * ∑ k, m.T x k * Real.log (m.T x k) -
        m.mFree x * ∑ k, m.T x k * Real.log (y k) =
      m.mFree x * klFin (m.T x) y := by
  have hT := m.T_mem_relInt hx
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  unfold klFin
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [Real.log_div (ne_of_gt (hT.1 k)) (ne_of_gt (hy.1 k))]
  ring

/-- **Proposition 2 (Exact EM ascent identity from `(S1)`):**
`F(T(x)) - F(x) = KL(P_x ‖ P_{T(x)}) + m(x) KL(T(x) ‖ x)`. -/
theorem emStep_ascent_exact {x : Fin K → ℝ} (hx : x ∈ m.RelIntSimplex) :
    m.F (m.T x) - m.F x =
      klFin (m.P x) (m.P (m.T x)) + m.mFree x * klFin (m.T x) x :=
  m.allocation_identity (m.relInt_subset_simplex hx) (m.T_mem_relInt hx)

/-- **Proposition 2 (Quantitative EM monotone ascent):**
`F(T(x)) - F(x) ≥ m(x) KL(T(x) ‖ x) ≥ 0`. -/
theorem emStep_ascent {x : Fin K → ℝ} (hx : x ∈ m.RelIntSimplex) :
    m.mFree x * klFin (m.T x) x ≤ m.F (m.T x) - m.F x := by
  have hxs := m.relInt_subset_simplex hx
  have hT := m.T_mem_relInt hx
  have hTs := m.relInt_subset_simplex hT
  have hklP : 0 ≤ klFin (m.P x) (m.P (m.T x)) :=
    klFin_nonneg (m.P_nonneg hxs) (m.P_sum hxs) (m.P_nonneg hTs) (m.P_sum hTs)
      (m.P_support_le hxs hT)
  linarith [m.emStep_ascent_exact hx]

theorem emStep_monotone {x : Fin K → ℝ} (hx : x ∈ m.RelIntSimplex) :
    m.F x ≤ m.F (m.T x) := by
  have hxs := m.relInt_subset_simplex hx
  have hT := m.T_mem_relInt hx
  have hTs := m.relInt_subset_simplex hT
  have hklT : 0 ≤ klFin (m.T x) x :=
    klFin_nonneg (fun k => hTs.1 k) hTs.2 (fun k => hxs.1 k) hxs.2 (fun k _ => hx.1 k)
  have hnn : 0 ≤ m.mFree x * klFin (m.T x) x := mul_nonneg (le_of_lt (m.mFree_pos hxs)) hklT
  linarith [m.emStep_ascent hx]

theorem emIter_F_monotone {x₀ : Fin K → ℝ} (hx₀ : x₀ ∈ m.RelIntSimplex) :
    Monotone (fun t => m.F (m.emIter x₀ t)) :=
  monotone_nat_of_le_succ (fun t => by
    rw [m.emIter_succ]
    exact m.emStep_monotone (m.emIter_mem_relInt hx₀ t))

/-! ### Part 4.2: KKT fixed point, source-marginal KL decomposition, and KL-Lyapunov descent -/

/-- KKT optimality conditions at any global maximizer `x^* ∈ Δ`:
`s_k(x^*) ≤ m(x^*)` for all `k`, with equality whenever `x^*_k > 0`. -/
theorem maximizer_kkt {xstar : Fin K → ℝ} (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar) :
    (∀ k, m.s xstar k ≤ m.mFree xstar) ∧
    (∀ k, 0 < xstar k → m.s xstar k = m.mFree xstar) := by
  have hle : ∀ k, m.s xstar k ≤ m.mFree xstar := by
    intro k
    let e : Fin K → ℝ := fun j => if j = k then 1 else 0
    have he : e ∈ m.Simplex := by
      refine ⟨fun j => by by_cases h : j = k <;> simp [e, h], ?_⟩
      simp [e]
    let v : Fin K → ℝ := e - xstar
    have hderiv := m.hasDerivAt_F_line hxs v
    have hnonpos : ∑ j, v j * m.s xstar j ≤ 0 := by
      by_contra hpos
      push_neg at hpos
      have hslope := hderiv.tendsto_slope_zero_right
      have hev : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t⁻¹ * (m.F (xstar + t • v) - m.F xstar) := by
        have hmem := hslope.eventually (Ioi_mem_nhds hpos)
        filter_upwards [hmem] with t ht
        simpa [slope_def_field, zero_smul, add_zero, div_eq_inv_mul] using ht
      have hsmall : ∀ᶠ t in 𝓝[>] (0 : ℝ), t ∈ Set.Ioo (0 : ℝ) 1 :=
        Ioo_mem_nhdsGT zero_lt_one
      obtain ⟨t, ht_pos_slope, ht_mem⟩ := (hev.and hsmall).exists
      have hconv : xstar + t • v ∈ m.Simplex := by
        have heq : xstar + t • v = (1 - t) • xstar + t • e := by
          ext j
          simp only [v, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
        rw [heq]
        exact m.simplex_convex hxs he (by linarith [ht_mem.2]) (le_of_lt ht_mem.1) (by ring)
      have hdiff : m.F (xstar + t • v) - m.F xstar ≤ 0 := sub_nonpos.mpr (hmax _ hconv)
      have hprod : t⁻¹ * (m.F (xstar + t • v) - m.F xstar) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr (le_of_lt ht_mem.1)) hdiff
      linarith
    have hval : ∑ j, v j * m.s xstar j = m.s xstar k - m.mFree xstar := by
      simp only [v, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
      have h1 : ∑ j, e j * m.s xstar j = m.s xstar k := by simp [e]
      rw [h1]; rfl
    linarith
  refine ⟨hle, ?_⟩
  intro k hkpos
  have hsum_zero : ∑ j, xstar j * (m.mFree xstar - m.s xstar j) = 0 := by
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hxs.2, one_mul]
    change m.mFree xstar - m.mFree xstar = 0
    ring
  have hterm_zero : xstar k * (m.mFree xstar - m.s xstar k) = 0 := by
    have hnn : ∀ j ∈ Finset.univ, 0 ≤ xstar j * (m.mFree xstar - m.s xstar j) :=
      fun j _ => mul_nonneg (hxs.1 j) (sub_nonneg.mpr (hle j))
    exact (Finset.sum_eq_zero_iff_of_nonneg hnn).mp hsum_zero k (Finset.mem_univ k)
  have hdiff0 := (mul_eq_zero.mp hterm_zero).resolve_left (ne_of_gt hkpos)
  linarith

/-- Every global maximizer `x^* ∈ Δ` is a fixed point: `T(x^*) = x^*`. -/
theorem maximizer_fixed_point {xstar : Fin K → ℝ} (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar) :
    m.T xstar = xstar := by
  have hkkt := (m.maximizer_kkt hxs hmax).2
  have hm := ne_of_gt (m.mFree_pos hxs)
  ext k
  unfold T
  rcases eq_or_lt_of_le (hxs.1 k) with h0 | hkpos
  · rw [← h0, zero_mul, zero_div]
  · rw [hkkt k hkpos, mul_div_cancel_right₀ _ hm]

/-- Exact source-marginal divergence expansion:
`KL(Q_x ‖ Q_y) = kl(m(x), m(y)) + m(x) KL(T(x) ‖ T(y))`. -/
theorem kl_Qsrc_eq {x y : Fin K → ℝ} (hx : x ∈ m.Simplex) (hy : y ∈ m.RelIntSimplex) :
    klFin (m.Qsrc x) (m.Qsrc y) =
      klBern (m.mFree x) (m.mFree y) + m.mFree x * klFin (m.T x) (m.T y) := by
  have hys := m.relInt_subset_simplex hy
  have hmx := m.mFree_pos hx
  have hmy := m.mFree_pos hys
  have hTy := m.T_mem_relInt hy
  have hTx := m.T_mem_simplex hx
  unfold klFin klBern
  rw [Fintype.sum_option]
  simp only [Qsrc]
  have hfree :
      ∑ k, (x k * m.s x k) * Real.log ((x k * m.s x k) / (y k * m.s y k)) =
        m.mFree x * Real.log (m.mFree x / m.mFree y) +
          m.mFree x * ∑ k, m.T x k * Real.log (m.T x k / m.T y k) := by
    have hterm : ∀ k : Fin K,
        (x k * m.s x k) * Real.log ((x k * m.s x k) / (y k * m.s y k)) =
          m.mFree x * m.T x k * Real.log (m.mFree x / m.mFree y) +
            m.mFree x * (m.T x k * Real.log (m.T x k / m.T y k)) := by
      intro k
      have hxk_eq : x k * m.s x k = m.mFree x * m.T x k := by
        unfold T; exact (mul_div_cancel₀ _ (ne_of_gt hmx)).symm
      have hyk_eq : y k * m.s y k = m.mFree y * m.T y k := by
        unfold T; exact (mul_div_cancel₀ _ (ne_of_gt hmy)).symm
      rw [hxk_eq, hyk_eq]
      rcases eq_or_lt_of_le (hTx.1 k) with ht0 | htpos
      · rw [← ht0]; simp
      · have hratio : (m.mFree x * m.T x k) / (m.mFree y * m.T y k) =
            (m.mFree x / m.mFree y) * (m.T x k / m.T y k) := by ring
        rw [hratio, Real.log_mul (ne_of_gt (div_pos hmx hmy))
          (ne_of_gt (div_pos htpos (hTy.1 k)))]
        ring
    simp_rw [hterm, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, hTx.2, mul_one]
  rw [hfree]
  ring

/-- **Source-marginal data-processing bound:**
`KL(P_x ‖ P_y) ≥ kl(m(x), m(y)) + m(x) KL(T(x) ‖ T(y))`. -/
theorem kl_P_ge_source {x y : Fin K → ℝ} (hx : x ∈ m.Simplex) (hy : y ∈ m.RelIntSimplex) :
    klBern (m.mFree x) (m.mFree y) + m.mFree x * klFin (m.T x) (m.T y) ≤
      klFin (m.P x) (m.P y) := by
  have hxs := hx
  have hys := m.relInt_subset_simplex hy
  have hdp := kl_marginal_le (m.P_nonneg hxs) (m.P_nonneg hys) (m.P_support_le hxs hy)
  have hmarg_x : (fun j => ∑ g, m.P x (g, j)) = m.Qsrc x := funext (m.P_sum_gene hxs)
  have hmarg_y : (fun j => ∑ g, m.P y (g, j)) = m.Qsrc y := funext (m.P_sum_gene hys)
  rw [hmarg_x, hmarg_y, m.kl_Qsrc_eq hxs hy] at hdp
  exact hdp

/-- **Proposition 2 (Strong KL-Lyapunov step with Bernoulli divergence surplus):**
```
  (F(x^*) - F(x_t)) + kl(m_*, m_t) ≤ m_* [KL(x^* ‖ x_t) - KL(x^* ‖ T(x_t))].
```
-/
theorem kl_lyapunov_step_strong {xstar xt : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar)
    (hxt : xt ∈ m.RelIntSimplex) :
    (m.F xstar - m.F xt) + klBern (m.mFree xstar) (m.mFree xt) ≤
      m.mFree xstar * (klFin xstar xt - klFin xstar (m.T xt)) := by
  have hfix : m.T xstar = xstar := m.maximizer_fixed_point hxs hmax
  have hs1 := m.allocation_identity hxs hxt
  rw [hfix] at hs1
  have hsum_neg : ∑ k, xstar k * Real.log (xt k / xstar k) = -klFin xstar xt := by
    unfold klFin
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rcases eq_or_lt_of_le (hxs.1 k) with h0 | hkpos
    · rw [← h0]; simp
    · rw [Real.log_div (ne_of_gt (hxt.1 k)) (ne_of_gt hkpos),
          Real.log_div (ne_of_gt hkpos) (ne_of_gt (hxt.1 k))]
      ring
  rw [hsum_neg] at hs1
  have hdp := m.kl_P_ge_source hxs hxt
  rw [hfix] at hdp
  linarith

/-- **Proposition 2 (KL-Lyapunov descent):**
`0 ≤ F(x^*) - F(x_t) ≤ m(x^*) [KL(x^* ‖ x_t) - KL(x^* ‖ T(x_t))]`. -/
theorem kl_lyapunov_step {xstar xt : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar)
    (hxt : xt ∈ m.RelIntSimplex) :
    m.F xstar - m.F xt ≤
      m.mFree xstar * (klFin xstar xt - klFin xstar (m.T xt)) := by
  have hxts := m.relInt_subset_simplex hxt
  have hstrong := m.kl_lyapunov_step_strong hxs hmax hxt
  have hbern : 0 ≤ klBern (m.mFree xstar) (m.mFree xt) :=
    klBern_nonneg
      (le_of_lt (m.mFree_pos hxs)) (m.mFree_le_one hxs)
      (le_of_lt (m.mFree_pos hxts)) (m.mFree_le_one hxts)
      (fun _ => m.mFree_pos hxts)
      (fun hlt => by
        have hpos : 0 < 1 - m.mFree xstar := sub_pos.mpr hlt
        have hpos' : 0 < 1 - m.mFree xt :=
          (m.one_sub_mFree_pos_iff hxts).mpr ((m.one_sub_mFree_pos_iff hxs).mp hpos)
        linarith)
  linarith

lemma kl_lyapunov_antitone {xstar x₀ : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar)
    (hx₀ : x₀ ∈ m.RelIntSimplex) :
    Antitone (fun t => klFin xstar (m.emIter x₀ t)) := by
  refine antitone_nat_of_succ_le (fun t => ?_)
  rw [m.emIter_succ]
  have hxt := m.emIter_mem_relInt hx₀ t
  have hstep := m.kl_lyapunov_step hxs hmax hxt
  have hgap : 0 ≤ m.F xstar - m.F (m.emIter x₀ t) :=
    sub_nonneg.mpr (hmax _ (m.relInt_subset_simplex hxt))
  have hm := m.mFree_pos hxs
  nlinarith

/-! ### Part 4.3: O(1/t) rate and full-sequence convergence via Pinsker's inequality -/

/-- **Proposition 2 (`O(1/t)` objective convergence rate):**
`0 ≤ F(x^*) - F(x_t) ≤ (m(x^*) / t) KL(x^* ‖ x_0)` for every `t ≥ 1`. -/
theorem emIter_suboptimality_bound {xstar x₀ : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar)
    (hx₀ : x₀ ∈ m.RelIntSimplex) {t : ℕ} (ht : 0 < t) :
    m.F xstar - m.F (m.emIter x₀ t) ≤ m.mFree xstar * klFin xstar x₀ / (t : ℝ) := by
  have hm := m.mFree_pos hxs
  have htpos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht
  have htele :
      ∑ s ∈ Finset.range t, (m.F xstar - m.F (m.emIter x₀ s)) ≤
        m.mFree xstar * (klFin xstar x₀ - klFin xstar (m.emIter x₀ t)) := by
    have hstep : ∀ s ∈ Finset.range t,
        m.F xstar - m.F (m.emIter x₀ s) ≤
          m.mFree xstar * (klFin xstar (m.emIter x₀ s) - klFin xstar (m.emIter x₀ (s + 1))) := by
      intro s _
      rw [m.emIter_succ]
      exact m.kl_lyapunov_step hxs hmax (m.emIter_mem_relInt hx₀ s)
    have hsum := Finset.sum_le_sum hstep
    rw [← Finset.mul_sum] at hsum
    have htelescope : ∀ n : ℕ,
        ∑ s ∈ Finset.range n,
          (klFin xstar (m.emIter x₀ s) - klFin xstar (m.emIter x₀ (s + 1))) =
        klFin xstar (m.emIter x₀ 0) - klFin xstar (m.emIter x₀ n) := by
      intro n
      induction n with
      | zero => simp
      | succ n ih => rw [Finset.sum_range_succ, ih]; ring
    rw [htelescope t] at hsum
    simpa [emIter] using hsum
  have hklt : 0 ≤ klFin xstar (m.emIter x₀ t) :=
    klFin_nonneg hxs.1 hxs.2 (m.relInt_subset_simplex (m.emIter_mem_relInt hx₀ t)).1
      (m.emIter_mem_relInt hx₀ t).2 (fun k _ => (m.emIter_mem_relInt hx₀ t).1 k)
  have hmono_sum :
      (t : ℝ) * (m.F xstar - m.F (m.emIter x₀ t)) ≤
        ∑ s ∈ Finset.range t, (m.F xstar - m.F (m.emIter x₀ s)) := by
    have hle : ∀ s ∈ Finset.range t,
        m.F xstar - m.F (m.emIter x₀ t) ≤ m.F xstar - m.F (m.emIter x₀ s) := fun s hs => by
      linarith [m.emIter_F_monotone hx₀ (le_of_lt (Finset.mem_range.mp hs))]
    calc
      (t : ℝ) * (m.F xstar - m.F (m.emIter x₀ t))
          = ∑ _s ∈ Finset.range t, (m.F xstar - m.F (m.emIter x₀ t)) := by simp; ring
      _ ≤ ∑ s ∈ Finset.range t, (m.F xstar - m.F (m.emIter x₀ s)) := Finset.sum_le_sum hle
  rw [le_div_iff₀ htpos]
  nlinarith

theorem emIter_F_tendsto {xstar x₀ : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar)
    (hx₀ : x₀ ∈ m.RelIntSimplex) :
    Tendsto (fun t => m.F (m.emIter x₀ t)) atTop (nhds (m.F xstar)) := by
  let C := m.mFree xstar * klFin xstar x₀
  have hlower : Tendsto (fun t : ℕ => m.F xstar - C / (t : ℝ)) atTop (nhds (m.F xstar)) := by
    have hdiv : Tendsto (fun t : ℕ => C / (t : ℝ)) atTop (nhds 0) :=
      tendsto_const_div_atTop_nhds_zero_nat C
    simpa using tendsto_const_nhds.sub hdiv
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlower tendsto_const_nhds ?_ ?_
  · filter_upwards [Filter.eventually_ge_atTop 1] with t ht
    have hb := m.emIter_suboptimality_bound hxs hmax hx₀ (Nat.succ_le_iff.mp ht)
    dsimp only [C]; linarith
  · exact Filter.Eventually.of_forall (fun t =>
      hmax _ (m.relInt_subset_simplex (m.emIter_mem_relInt hx₀ t)))

/-- **Proposition 2 (Global iterate convergence without requiring full rank):**
From any `x₀ ∈ ri(Δ)`, the iterates `x_t` converge to a global maximizer `u ∈ Δ`
via compactness, continuity, KL monotonicity, and Pinsker's inequality. -/
theorem emIter_tendsto_maximizer {x₀ : Fin K → ℝ} (hx₀ : x₀ ∈ m.RelIntSimplex) :
    ∃ u ∈ m.Simplex, (∀ x ∈ m.Simplex, m.F x ≤ m.F u) ∧
      Tendsto (m.emIter x₀) atTop (nhds u) := by
  obtain ⟨xstar, hxs, hmax⟩ := m.exists_global_maximizer
  have hmem : ∀ t, m.emIter x₀ t ∈ m.Simplex := fun t =>
    m.relInt_subset_simplex (m.emIter_mem_relInt hx₀ t)
  obtain ⟨u, hu, φ, hφ_mono, hφ_lim⟩ := m.simplex_isCompact.tendsto_subseq hmem
  have hFu : m.F u = m.F xstar := by
    have h1 : Tendsto (fun j => m.F (m.emIter x₀ (φ j))) atTop (nhds (m.F u)) :=
      (m.F_continuousOn u hu).tendsto.comp
        (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hφ_lim
          (Filter.Eventually.of_forall (fun j => hmem (φ j))))
    have h2 : Tendsto (fun j => m.F (m.emIter x₀ (φ j))) atTop (nhds (m.F xstar)) :=
      (m.emIter_F_tendsto hxs hmax hx₀).comp hφ_mono.tendsto_atTop
    exact tendsto_nhds_unique h1 h2
  have humax : ∀ x ∈ m.Simplex, m.F x ≤ m.F u := fun x hx => by
    rw [hFu]; exact hmax x hx
  let a : ℕ → ℝ := fun t => klFin u (m.emIter x₀ t)
  have ha_sub : Tendsto (fun j => a (φ j)) atTop (nhds 0) := by
    have hterm : ∀ k : Fin K,
        Tendsto (fun j => u k * Real.log (u k / m.emIter x₀ (φ j) k)) atTop (nhds 0) := by
      intro k
      rcases eq_or_lt_of_le (hu.1 k) with h0 | hkpos
      · simp [← h0]
      · have hcoord : Tendsto (fun j => m.emIter x₀ (φ j) k) atTop (nhds (u k)) :=
          (continuous_apply k).continuousAt.tendsto.comp hφ_lim
        have hdiv : Tendsto (fun j => u k / m.emIter x₀ (φ j) k) atTop (nhds 1) := by
          have hne := ne_of_gt hkpos
          have h : Tendsto (fun j => u k / m.emIter x₀ (φ j) k) atTop (nhds (u k / u k)) :=
            tendsto_const_nhds.div hcoord hne
          simpa [div_self hne] using h
        have hlog : Tendsto (fun j => Real.log (u k / m.emIter x₀ (φ j) k)) atTop (nhds 0) := by
          simpa [Real.log_one] using (Real.continuousAt_log one_ne_zero).tendsto.comp hdiv
        simpa using tendsto_const_nhds.mul hlog
    simpa [a, klFin] using tendsto_finset_sum Finset.univ (fun k _ => hterm k)
  have ha_anti : Antitone a := m.kl_lyapunov_antitone hu humax hx₀
  have ha_nn : ∀ t, 0 ≤ a t := fun t =>
    klFin_nonneg hu.1 hu.2 (hmem t).1 (hmem t).2 (fun k _ => (m.emIter_mem_relInt hx₀ t).1 k)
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
  have hlim : Tendsto (m.emIter x₀) atTop (nhds u) := by
    rw [tendsto_pi_nhds]
    intro k
    have hbound : ∀ t, |m.emIter x₀ t k - u k| ≤ Real.sqrt (2 * a t) := by
      intro t
      have hp := pinsker_l1 hu.1 hu.2 (m.emIter_mem_relInt hx₀ t).1 (hmem t).2
      have hcoord_le : |u k - m.emIter x₀ t k| ≤ ∑ j, |u j - m.emIter x₀ t j| :=
        Finset.single_le_sum (f := fun j => |u j - m.emIter x₀ t j|)
          (fun j _ => abs_nonneg _) (Finset.mem_univ k)
      have h1 : (∑ j, |u j - m.emIter x₀ t j|) ≤ Real.sqrt (2 * a t) := by
        rw [← Real.sqrt_sq (Finset.sum_nonneg (fun j _ => abs_nonneg _))]
        exact Real.sqrt_le_sqrt hp
      rw [abs_sub_comm]
      exact le_trans hcoord_le h1
    have hrhs : Tendsto (fun t => Real.sqrt (2 * a t)) atTop (nhds 0) := by
      have h1 : Tendsto (fun t => 2 * a t) atTop (nhds 0) := by
        simpa using tendsto_const_nhds.mul ha_lim
      have hcomp := (Real.continuous_sqrt.continuousAt.tendsto).comp h1
      rwa [Real.sqrt_zero] at hcomp
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero (fun t => norm_nonneg _) (fun t => ?_) hrhs
    simpa [Real.norm_eq_abs] using hbound t
  exact ⟨u, hu, humax, hlim⟩

/-- **Proposition 2 (Unique iterate convergence under rank criterion):**
Under Proposition 1's rank criterion, `x_t → x^*` to the unique global mode. -/
theorem emIter_tendsto_unique_maximizer (hident : m.Identifiable)
    {xstar x₀ : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ x ∈ m.Simplex, m.F x ≤ m.F xstar)
    (hx₀ : x₀ ∈ m.RelIntSimplex) :
    Tendsto (m.emIter x₀) atTop (nhds xstar) := by
  obtain ⟨u, hu, humax, hlim⟩ := m.emIter_tendsto_maximizer hx₀
  obtain ⟨w, _, huniq⟩ := m.exists_unique_global_maximizer hident
  have huw : u = w := huniq u ⟨hu, humax⟩
  have hsw : xstar = w := huniq xstar ⟨hxs, hmax⟩
  rwa [huw, ← hsw] at hlim

/-! ### Part 4.4: Computable per-read Frank-Wolfe optimality certificate -/

/-- Maximum partial derivative `max_k s_k(x)`. -/
def maxGrad (x : Fin K → ℝ) : ℝ :=
  Finset.univ.sup' ⟨⟨0, m.hK⟩, Finset.mem_univ _⟩ (m.s x)

/-- Exact simplex linear-maximization identity:
`max_{y ∈ Δ} ∇F(x)^T (y - x) = max_k s_k(x) - m(x)`. -/
theorem frank_wolfe_linear_max (x : Fin K → ℝ) :
    (∀ y ∈ m.Simplex, ∑ k, (y k - x k) * m.s x k ≤ m.maxGrad x - m.mFree x) ∧
    (∃ y ∈ m.Simplex, ∑ k, (y k - x k) * m.s x k = m.maxGrad x - m.mFree x) := by
  constructor
  · intro y hy
    have h1 : ∑ k, y k * m.s x k ≤ m.maxGrad x := by
      have hle : ∀ k ∈ Finset.univ, y k * m.s x k ≤ y k * m.maxGrad x :=
        fun k hk => mul_le_mul_of_nonneg_left (Finset.le_sup' (m.s x) hk) (hy.1 k)
      calc
        ∑ k, y k * m.s x k ≤ ∑ k, y k * m.maxGrad x := Finset.sum_le_sum hle
        _ = (∑ k, y k) * m.maxGrad x := (Finset.sum_mul _ _ _).symm
        _ = m.maxGrad x := by rw [hy.2, one_mul]
    have hsplit : ∑ k, (y k - x k) * m.s x k = (∑ k, y k * m.s x k) - m.mFree x := by
      simp_rw [sub_mul, Finset.sum_sub_distrib]; rfl
    linarith
  · obtain ⟨kstar, _, hkstar⟩ :=
      Finset.exists_mem_eq_sup' ⟨⟨0, m.hK⟩, Finset.mem_univ _⟩ (m.s x)
    let y : Fin K → ℝ := fun j => if j = kstar then 1 else 0
    have hy : y ∈ m.Simplex := by
      refine ⟨fun j => by by_cases h : j = kstar <;> simp [y, h], ?_⟩
      simp [y]
    refine ⟨y, hy, ?_⟩
    simp_rw [sub_mul, Finset.sum_sub_distrib]
    have h1 : ∑ j, y j * m.s x j = m.s x kstar := by simp [y]
    rw [h1, ← hkstar]; rfl

/-- **Frank-Wolfe per-read optimality certificate:**
`0 ≤ F(x^*) - F(x) ≤ max_k s_k(x) - m(x)`. -/
theorem frank_wolfe_duality_gap {xstar x : Fin K → ℝ}
    (hxs : xstar ∈ m.Simplex)
    (hmax : ∀ y ∈ m.Simplex, m.F y ≤ m.F xstar)
    (hx : x ∈ m.Simplex) :
    0 ≤ m.F xstar - m.F x ∧ m.F xstar - m.F x ≤ m.maxGrad x - m.mFree x := by
  refine ⟨sub_nonneg.mpr (hmax x hx), ?_⟩
  exact le_trans (m.F_le_tangent hx hxs) ((m.frank_wolfe_linear_max x).1 xstar hxs)

end Model

end Scprism

end
