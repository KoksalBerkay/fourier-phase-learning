module
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.Analysis.Convex.Jensen
public import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog

public section
open MeasureTheory Filter Topology
namespace FourierRecovery

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- A randomized decoder assigns mass w to a particular column.
The likelihood above the cutoff is charged in full. -/
theorem column_bound (L w : Ω → ℝ) (b : ℝ)
    (hw : ∀ x, w x ∈ Set.Icc (0:ℝ) 1)
    (hi : Integrable w μ) (hg : Integrable (fun x => L x * w x) μ)
    (ht : Integrable (fun x => if b < L x then L x else 0) μ)
    (hb : 0 ≤ b) :
    (∫ x, L x * w x ∂μ) ≤
      (∫ x, if b < L x then L x else 0 ∂μ) + b * ∫ x, w x ∂μ := by
  rw [← integral_const_mul, ← integral_add ht (hi.const_mul b)]
  apply integral_mono hg (ht.add (hi.const_mul b))
  intro x
  change L x * w x ≤ (if b < L x then L x else 0) + b * w x
  split
  · next h =>
      exact le_add_of_le_of_nonneg
        (mul_le_of_le_one_right (hb.trans h.le) (hw x).2) (mul_nonneg hb (hw x).1)
  · next h =>
      rw [zero_add]
      exact mul_le_mul_of_nonneg_right (le_of_not_gt h) (hw x).1

/-- Uniform-prior converse on any observation space, with a common
upper bound p on the planted tail probabilities. -/
theorem decoder_bound [IsProbabilityMeasure μ] {M : ℕ} (hM : 0 < M) (L w : Fin M → Ω → ℝ) (b p : ℝ)
    (hw : ∀ j x, w j x ∈ Set.Icc (0:ℝ) 1)
    (hn : ∀ x, ∑ j, w j x = 1)
    (hi : ∀ j, Integrable (w j) μ)
    (hg : ∀ j, Integrable (fun x => L j x * w j x) μ)
    (ht : ∀ j, Integrable (fun x => if b < L j x then L j x else 0) μ)
    (hp : ∀ j, (∫ x, if b < L j x then L j x else 0 ∂μ) ≤ p)
    (hb : 0 ≤ b) :
    (∑ j, ∫ x, L j x * w j x ∂μ) / M ≤ p + b / M := by
  have h : (∑ j, ∫ x, w j x ∂μ) = 1 := by
    rw [← integral_finsetSum _ (fun j _ => hi j)]
    simp [hn]
  have k := Finset.sum_le_sum (s := Finset.univ) (fun j _ =>
    (column_bound (L j) (w j) b (hw j) (hi j) (hg j) (ht j) hb).trans
      (add_le_add_left (hp j) _))
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, h, mul_one, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at k
  have hm : (0 : ℝ) < M := by exact_mod_cast hM
  rw [div_le_iff₀ hm, add_mul, div_mul_cancel₀ _ hm.ne', mul_comm p]
  exact k

/-- Transfer tail limits at two cutoffs to recovery success. -/
theorem window {s lo hi err : ℕ → ℝ} {p : ℝ}
    (lower : ∀ n, lo n - err n ≤ s n) (upper : ∀ n, s n ≤ hi n + err n)
    (hl : Tendsto lo atTop (𝓝 p)) (hu : Tendsto hi atTop (𝓝 p))
    (he : Tendsto err atTop (𝓝 0)) : Tendsto s atTop (𝓝 p) := by
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le
    (by simpa using hl.sub he : Tendsto (fun n => lo n - err n) atTop (𝓝 p))
    (by simpa using hu.add he : Tendsto (fun n => hi n + err n) atTop (𝓝 p)) lower upper

end FourierRecovery

namespace FourierRecovery

/-- Under a planted law P, the selected score dominates the true one.
On a wrong decision above b, a competing likelihood must exceed b.
Only the first moment of the sum of competing scores is needed. -/
theorem mle_bound {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {M : ℕ} (j : Fin M) (L : Fin M → Ω → ℝ) (pick : Ω → Fin M)
    (b : ℝ) (hb : 0 < b) (hn : ∀ k x, 0 ≤ L k x)
    (best : ∀ x, L j x ≤ L (pick x) x)
    (hi : Integrable (fun x => if b < L j x then (1:ℝ) else 0) P)
    (hs : Integrable (fun x => if pick x = j then (1:ℝ) else 0) P)
    (hc : ∀ k, k ≠ j → Integrable (L k) P)
    (hm : ∀ k, k ≠ j → (∫ x, L k x ∂P) = 1) :
    (∫ x, if b < L j x then (1:ℝ) else 0 ∂P) - M / b ≤
      (∫ x, if pick x = j then (1:ℝ) else 0 ∂P) := by
  classical
  let S := Finset.univ.erase j
  have hj : ∀ k ∈ S, k ≠ j := fun _ hk => (Finset.mem_erase.mp hk).1
  have hg : Integrable (fun x => ∑ k ∈ S, L k x) P :=
    integrable_finsetSum _ (fun k hk => hc k (hj k hk))
  have hmass : (∫ x, ∑ k ∈ S, L k x ∂P) ≤ (M : ℝ) := by
    rw [integral_finsetSum _ (fun k hk => hc k (hj k hk))]
    calc
      _ = ∑ _k ∈ S, (1:ℝ) := Finset.sum_congr rfl (fun k hk => hm k (hj k hk))
      _ = (S.card : ℝ) := by simp
      _ ≤ M := by exact_mod_cast (Finset.card_le_univ S).trans_eq (Fintype.card_fin M)
  rw [sub_le_iff_le_add]
  refine le_trans ?_ (add_le_add_right (div_le_div_of_nonneg_right hmass hb.le) _)
  rw [← integral_div, ← integral_add hs (hg.div_const b)]
  apply integral_mono hi (hs.add (hg.div_const b))
  intro x
  have h0 := div_nonneg (Finset.sum_nonneg (s := S) (fun k _ => hn k x)) hb.le
  change (if b < L j x then (1:ℝ) else 0) ≤
    (if pick x = j then (1:ℝ) else 0) + (∑ k ∈ S, L k x) / b
  split
  · next h =>
      split
      · exact le_add_of_nonneg_right h0
      · next hw =>
          rw [zero_add, le_div_iff₀ hb, one_mul]
          exact (h.le.trans (best x)).trans (Finset.single_le_sum
            (fun k _ => hn k x) (Finset.mem_erase.mpr ⟨hw, Finset.mem_univ _⟩))
  · split <;> positivity

end FourierRecovery

namespace FourierRecovery

/-- Averaging copies of a density under finitely many measure-preserving
bijections contracts its forward divergence from the base probability.
For nested rotation groups, take coset representatives as the maps. -/
theorem kl_average {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [Fintype ι]
    (q r : Ω → ℝ) (T : ι → Ω ≃ᵐ Ω) (w : ι → ℝ)
    (hT : ∀ i, MeasurePreserving (T i) μ μ)
    (hw : ∀ i, 0 ≤ w i) (hw1 : ∑ i, w i = 1)
    (hq : ∀ x, 0 ≤ q x) (hr : ∀ x, r x = ∑ i, w i * q (T i x))
    (hi : ∀ i, Integrable (fun x => q (T i x) * Real.log (q (T i x))) μ)
    (ha : Integrable (fun x => r x * Real.log (r x)) μ) :
    (∫ x, r x * Real.log (r x) ∂μ) ≤ ∫ x, q x * Real.log (q x) ∂μ := by
  let F := fun i x => w i * (q (T i x) * Real.log (q (T i x)))
  have hF : ∀ i, Integrable (F i) μ := fun i => (hi i).const_mul (w i)
  calc
    _ ≤ ∫ x, ∑ i, F i x ∂μ := by
      apply integral_mono ha (integrable_finsetSum _ (fun i _ => hF i))
      intro x
      simpa only [hr, smul_eq_mul, F] using
        Real.convexOn_mul_log.map_sum_le (w := w) (p := fun i => q (T i x))
          (fun i _ => hw i) hw1 (fun i _ => hq (T i x))
    _ = ∑ i, w i * (∫ x, q x * Real.log (q x) ∂μ) := by
      rw [integral_finsetSum _ (fun i _ => hF i)]
      apply Finset.sum_congr rfl
      intro i _
      unfold F
      rw [integral_const_mul, (hT i).integral_comp' (fun x => q x * Real.log (q x))]
    _ = _ := by rw [← Finset.sum_mul, hw1, one_mul]

end FourierRecovery
