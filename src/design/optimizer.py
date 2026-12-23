"""Sustainability-constrained NSGA-II inverse materials design using EvKAN-Attn surrogates."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from pymatgen.core import Composition, Element
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from src.data.featurizers import formulas_to_tensors
from src.design.charge_neutrality import (
    get_nonzero_oxidation_states,
    get_pauling_eneg,
    is_charge_neutral_counts,
)
from smact.screening import pauling_test
from src.design.sustainability import (
    DEFAULT_SUSTAINABILITY_WEIGHTS,
    load_elements_db,
    score_composition,
)
from src.train.trainer import predict_evkan

VALIDATION_LABEL = "computational, not experimentally validated"
EXCLUDED_GAP_ELEMENTS = frozenset({"Pm", "Tc", "Th", "U", "Xe"})
ELEMENT_Z: dict[str, int] = {Element.from_Z(z).symbol: z for z in range(1, 119)}


def bounded_simplex_repair(
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    zero_thresh: float = 1e-4,
) -> np.ndarray:
    """Project a composition vector onto {v : lb <= v <= ub, sum(v) = 1} cleanly.

    Uses exact bisection on the Lagrange multiplier lambda for
    v_i(lam) = clip(x_i - lam, lb_i, ub_i), then zeros optional trace
    entries below ``zero_thresh`` (where ``lb_i == 0``) and re-projects.
    """
    v = np.asarray(x, dtype=np.float64).copy()
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    v = np.clip(v, lb, ub)

    def _project(vec: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray) -> np.ndarray:
        lo = float(np.min(vec - hi_b) - 1.0)
        hi = float(np.max(vec - lo_b) + 1.0)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(np.clip(vec - mid, lo_b, hi_b)))
            if s > 1.0:
                lo = mid
            else:
                hi = mid
        out = np.clip(vec - 0.5 * (lo + hi), lo_b, hi_b)
        # Absorb tiny numerical residual into element with most slack
        diff = 1.0 - float(np.sum(out))
        if abs(diff) > 0.0:
            if diff > 0:
                slack = hi_b - out
            else:
                slack = out - lo_b
            idx = int(np.argmax(slack))
            out[idx] = float(np.clip(out[idx] + diff, lo_b[idx], hi_b[idx]))
        return out

    out = _project(v, lb, ub)
    if zero_thresh > 0.0:
        tiny_opt = (lb == 0.0) & (out < zero_thresh)
        if np.any(tiny_opt):
            ub_eff = np.where(tiny_opt, 0.0, ub)
            if np.sum(lb) <= 1.0 <= np.sum(ub_eff):
                out = _project(np.where(tiny_opt, 0.0, out), lb, ub_eff)
    return np.clip(out, lb, ub)


def canonical_pairs_to_formula(pairs: Sequence[tuple[str, float]], decimals: int = 4) -> str:
    """Format normalized (element, fraction) pairs as a readable stoichiometric formula."""
    sorted_pairs = sorted(
        [(el, float(fr)) for el, fr in pairs if fr > 1e-6],
        key=lambda kv: ELEMENT_Z[kv[0]],
    )
    parts = []
    for el, fr in sorted_pairs:
        val_str = f"{fr:.{decimals}f}".rstrip("0").rstrip(".")
        parts.append(f"{el}{val_str}")
    return "".join(parts)


def pairs_to_reduced_formula(pairs: Sequence[tuple[str, float]], tol: float = 1e-4) -> str:
    """Compute canonical pymatgen reduced formula string (for duplicate/training checks)."""
    clean = [(el, float(fr)) for el, fr in pairs if float(fr) > tol]
    if not clean:
        return ""
    rats = [Fraction(fr).limit_denominator(24) for _, fr in clean]
    if all(abs(fr - float(r)) < 1e-4 for (_, fr), r in zip(clean, rats)):
        lcm_den = 1
        for r in rats:
            lcm_den = (lcm_den * r.denominator) // math.gcd(lcm_den, r.denominator)
        counts = [int(r * lcm_den) for r in rats]
        if sum(counts) <= 64:
            return Composition({el: c for (el, _), c in zip(clean, counts)}).reduced_formula
    comp_dict = {el: round(fr, 5) for el, fr in clean}
    return Composition(comp_dict).reduced_formula


def compute_training_element_bounds(
    train_pairs_list: Sequence[Sequence[tuple[str, float]]],
    fe_min_fraction: float = 0.5,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extract sorted elements and [min, max] molar fraction bounds seen in steel training data."""
    elems = sorted({el for ps in train_pairs_list for el, _ in ps}, key=lambda e: ELEMENT_Z[e])
    n_el = len(elems)
    mins = np.full(n_el, np.inf, dtype=np.float64)
    maxs = np.zeros(n_el, dtype=np.float64)

    for ps in train_pairs_list:
        d = dict(ps)
        for i, el in enumerate(elems):
            val = float(d.get(el, 0.0))
            if val < mins[i]:
                mins[i] = val
            if val > maxs[i]:
                maxs[i] = val

    fe_idx = elems.index("Fe")
    mins[fe_idx] = max(mins[fe_idx], float(fe_min_fraction))
    if np.sum(mins) > 1.0 or np.sum(maxs) < 1.0:
        raise ValueError("Infeasible element fraction bounds extracted from training set")
    return elems, mins, maxs


class SteelCompositionRepair(Repair):
    """Pymoo Repair guaranteeing non-negative, bounded, unit-sum Fe-based steel compositions."""

    def __init__(self, lb: np.ndarray, ub: np.ndarray, zero_thresh: float = 1e-4) -> None:
        super().__init__()
        self.lb = np.asarray(lb, dtype=np.float64)
        self.ub = np.asarray(ub, dtype=np.float64)
        self.zero_thresh = float(zero_thresh)

    def _do(self, problem: Problem, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float64)
        for i in range(len(X)):
            out[i] = bounded_simplex_repair(X[i], self.lb, self.ub, zero_thresh=self.zero_thresh)
        return out


class SurrogateBatchMixin:
    """Shared batched GPU/CPU surrogate evaluation for pymoo composition problems."""

    def _evaluate_compositions(
        self,
        pairs_batch: list[list[tuple[str, float]]],
        max_len: int,
    ) -> dict[str, np.ndarray]:
        atomic_nums = [[ELEMENT_Z[el] for el, _ in ps] for ps in pairs_batch]
        fracs = [[float(fr) for _, fr in ps] for ps in pairs_batch]
        elem_ids, frac_t, pad_mask = formulas_to_tensors(atomic_nums, fracs, max_len=max_len)
        return predict_evkan(
            self.model,  # type: ignore[attr-defined]
            elem_ids,
            frac_t,
            pad_mask,
            self.scaler,  # type: ignore[attr-defined]
            batch_size=max(512, len(pairs_batch)),
        )


class SteelInverseProblem(Problem, SurrogateBatchMixin):
    """NSGA-II problem for Fe-based high-strength sustainable steel inverse design.

    Objectives (all minimized):
      f0: -y_hat (maximize mode) or |y_hat - target_strength| (target mode)
      f1: epistemic_std (uncertainty)
      f2: sum_i f_i * S(e_i) (sustainability risk)
    """

    def __init__(
        self,
        elements: Sequence[str],
        lb: np.ndarray,
        ub: np.ndarray,
        model: torch.nn.Module,
        scaler: Any,
        mode: str = "maximize",
        target_strength_mpa: float = 2000.0,
        weights: Mapping[str, float] | None = None,
        db: dict[str, Any] | None = None,
        zero_thresh: float = 1e-4,
    ) -> None:
        if mode not in {"maximize", "target"}:
            raise ValueError(f"Unsupported steel objective mode: {mode!r}")
        super().__init__(
            n_var=len(elements),
            n_obj=3,
            n_ieq_constr=0,
            xl=np.asarray(lb, dtype=np.float64),
            xu=np.asarray(ub, dtype=np.float64),
        )
        self.elements = list(elements)
        self.lb = np.asarray(lb, dtype=np.float64)
        self.ub = np.asarray(ub, dtype=np.float64)
        self.model = model
        self.scaler = scaler
        self.mode = mode
        self.target_strength_mpa = float(target_strength_mpa)
        self.weights = dict(DEFAULT_SUSTAINABILITY_WEIGHTS if weights is None else weights)
        self.db = db or load_elements_db()
        self.zero_thresh = float(zero_thresh)

        self.elem_sust = np.array(
            [
                float(score_composition([(el, 1.0)], weights=self.weights, db=self.db)["sustainability_score"])
                for el in self.elements
            ],
            dtype=np.float64,
        )

    def decode_row(self, x_row: np.ndarray) -> list[tuple[str, float]]:
        v = bounded_simplex_repair(x_row, self.lb, self.ub, zero_thresh=self.zero_thresh)
        return [(el, float(fr)) for el, fr in zip(self.elements, v) if fr > 1e-8]

    def _evaluate(self, X: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        pairs_batch = [self.decode_row(X[i]) for i in range(len(X))]
        preds = self._evaluate_compositions(pairs_batch, max_len=len(self.elements))
        y_hat = preds["y_pred"]
        epi = preds["epistemic_std"]
        sust = X @ self.elem_sust

        if self.mode == "maximize":
            f0 = -y_hat
        else:
            f0 = np.abs(y_hat - self.target_strength_mpa)
        out["F"] = np.column_stack([f0, epi, sust])


def get_valid_gap_elements(
    train_pairs_list: Sequence[Sequence[tuple[str, float]]],
    db: dict[str, Any] | None = None,
) -> list[str]:
    """Return sorted training elements eligible for band-gap inverse design."""
    data = db or load_elements_db()
    seen = {el for ps in train_pairs_list for el, _ in ps}
    valid = []
    for el in sorted(seen, key=lambda e: ELEMENT_Z[e]):
        if el in EXCLUDED_GAP_ELEMENTS:
            continue
        if get_nonzero_oxidation_states(el):
            valid.append(el)
    return valid


def _reduce_counts(counts: list[int]) -> list[int]:
    g = 0
    for c in counts:
        g = math.gcd(g, int(c))
    if g > 1:
        return [int(c) // g for c in counts]
    return [int(c) for c in counts]


def _repair_counts_for_neutrality(
    elems: list[str],
    init_counts: list[int],
    max_stoich_count: int,
) -> list[int] | None:
    """Attempt fast deterministic integer stoichiometry balancing for given elements."""
    k = len(elems)
    oxi_lists = [get_nonzero_oxidation_states(el) for el in elems]
    if any(len(ox) == 0 for ox in oxi_lists):
        return None

    # 1. Check current reduced counts first
    reduced = _reduce_counts(init_counts)
    ok, _ = is_charge_neutral_counts(elems, reduced)
    if ok and max(reduced) <= max_stoich_count:
        return reduced

    # 2. Exact balance via (sum positive q_i * a_i, sum |q_j| * b_j) cross-scaling
    pos_choices = [[q for q in ox if q > 0] for ox in oxi_lists]
    neg_choices = [[q for q in ox if q < 0] for ox in oxi_lists]

    best_candidate: list[int] | None = None
    best_dist = 10**9
    enegs = [get_pauling_eneg(el) for el in elems]

    # Enumerate cation/anion roles across slots (each slot assigned + or - sign if available)
    n_masks = 1 << k
    for mask in range(1, n_masks - 1):
        # bit i == 1 => positive oxidation state, 0 => negative oxidation state
        slot_q_lists: list[list[int]] = []
        possible = True
        for i in range(k):
            choices = pos_choices[i] if ((mask >> i) & 1) else neg_choices[i]
            if not choices:
                possible = False
                break
            slot_q_lists.append(choices)
        if not possible:
            continue

        # Product of candidate oxidation states (for k <= 4, typically <= 24 combos)
        combos: list[tuple[int, ...]] = [()]
        for qs in slot_q_lists:
            combos = [c + (q,) for c in combos for q in qs[:4]]
            if len(combos) > 64:
                combos = combos[:64]

        for q_vec in combos:
            if not pauling_test(list(q_vec), enegs, elems):
                continue
            # Try both unit seeds and clipped initial counts
            for seed_counts in ([1] * k, [min(c, 4) for c in init_counts]):
                pos_sum = sum(seed_counts[i] * q_vec[i] for i in range(k) if q_vec[i] > 0)
                neg_sum = sum(seed_counts[i] * (-q_vec[i]) for i in range(k) if q_vec[i] < 0)
                if pos_sum <= 0 or neg_sum <= 0:
                    continue
                g = math.gcd(pos_sum, neg_sum)
                mul_pos = neg_sum // g
                mul_neg = pos_sum // g
                new_c = [
                    seed_counts[i] * (mul_pos if q_vec[i] > 0 else mul_neg)
                    for i in range(k)
                ]
                new_c = _reduce_counts(new_c)
                if max(new_c) <= max_stoich_count:
                    dist = sum(abs(new_c[i] - init_counts[i]) for i in range(k))
                    if dist < best_dist:
                        best_dist = dist
                        best_candidate = new_c
    return best_candidate


class BandGapRepair(Repair):
    """Repair discrete element selection and stoichiometries to guarantee 2..K charge-neutral compounds."""

    def __init__(
        self,
        elements: Sequence[str],
        min_elements: int = 2,
        max_elements: int = 4,
        max_stoich_count: int = 8,
    ) -> None:
        super().__init__()
        self.elements = list(elements)
        self.n_elems = len(self.elements)
        self.min_elements = int(min_elements)
        self.max_elements = int(max_elements)
        self.max_stoich_count = int(max_stoich_count)

        self.anion_indices = [
            i for i, el in enumerate(self.elements) if any(q < 0 for q in get_nonzero_oxidation_states(el))
        ]
        self.cation_indices = [
            i for i, el in enumerate(self.elements) if any(q > 0 for q in get_nonzero_oxidation_states(el))
        ]

    def decode_to_gene(
        self,
        x_row: np.ndarray,
    ) -> tuple[np.ndarray, list[str], list[int], bool]:
        k_max = self.max_elements
        k = int(np.clip(np.round(x_row[0]), self.min_elements, self.max_elements))

        # Decode element indices & deduplicate within active k slots
        raw_idxs = [int(np.clip(np.round(x_row[1 + i]), 0, self.n_elems - 1)) for i in range(k_max)]
        active_idxs: list[int] = []
        used: set[int] = set()
        for j in range(k):
            idx = raw_idxs[j]
            while idx in used:
                idx = (idx + 1) % self.n_elems
            used.add(idx)
            active_idxs.append(idx)

        raw_counts = [
            int(np.clip(np.round(x_row[1 + k_max + i]), 1, self.max_stoich_count))
            for i in range(k)
        ]

        # Ensure mixed cation/anion polarity exists among active elements
        active_elems = [self.elements[idx] for idx in active_idxs]
        has_pos = any(any(q > 0 for q in get_nonzero_oxidation_states(el)) for el in active_elems)
        has_neg = any(any(q < 0 for q in get_nonzero_oxidation_states(el)) for el in active_elems)

        if not has_neg and self.anion_indices:
            # Replace last active slot deterministically with an anion not already used
            seed_idx = raw_idxs[-1] % len(self.anion_indices)
            for offset in range(len(self.anion_indices)):
                cand_idx = self.anion_indices[(seed_idx + offset) % len(self.anion_indices)]
                if cand_idx not in used:
                    used.remove(active_idxs[-1])
                    active_idxs[-1] = cand_idx
                    used.add(cand_idx)
                    break
        if not has_pos and self.cation_indices:
            seed_idx = raw_idxs[0] % len(self.cation_indices)
            for offset in range(len(self.cation_indices)):
                cand_idx = self.cation_indices[(seed_idx + offset) % len(self.cation_indices)]
                if cand_idx not in used:
                    used.remove(active_idxs[0])
                    active_idxs[0] = cand_idx
                    used.add(cand_idx)
                    break

        active_elems = [self.elements[idx] for idx in active_idxs]
        repaired_counts = _repair_counts_for_neutrality(
            active_elems, raw_counts, max_stoich_count=self.max_stoich_count
        )
        is_neutral = repaired_counts is not None
        final_counts = repaired_counts if repaired_counts is not None else _reduce_counts(raw_counts)

        # Write canonicalized discrete values back into gene vector
        gene = np.asarray(x_row, dtype=np.float64).copy()
        gene[0] = float(k)
        for j in range(k):
            gene[1 + j] = float(active_idxs[j])
            gene[1 + k_max + j] = float(final_counts[j])
        # Fill inactive slots deterministically with unused indices and count 1
        for j in range(k, k_max):
            idx = raw_idxs[j]
            while idx in used:
                idx = (idx + 1) % self.n_elems
            used.add(idx)
            gene[1 + j] = float(idx)
            gene[1 + k_max + j] = 1.0

        return gene, active_elems, final_counts, is_neutral

    def _do(self, problem: Problem, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float64)
        for i in range(len(X)):
            out[i], _, _, _ = self.decode_to_gene(X[i])
        return out


class BandGapInverseProblem(Problem, SurrogateBatchMixin):
    """NSGA-II problem for sustainable charge-neutral solar absorber band-gap design.

    Objectives (all minimized):
      f0: |clip(y_hat, 0) - target_band_gap_ev|
      f1: epistemic_std
      f2: sum_i f_i * S(e_i)
    Constraint:
      G0 <= 0 iff charge-neutral SMACT oxidation states exist
    """

    def __init__(
        self,
        elements: Sequence[str],
        model: torch.nn.Module,
        scaler: Any,
        target_band_gap_ev: float = 1.34,
        min_elements: int = 2,
        max_elements: int = 4,
        max_stoich_count: int = 8,
        weights: Mapping[str, float] | None = None,
        db: dict[str, Any] | None = None,
    ) -> None:
        self.elements = list(elements)
        self.min_elements = int(min_elements)
        self.max_elements = int(max_elements)
        self.max_stoich_count = int(max_stoich_count)
        self.repair = BandGapRepair(
            elements=self.elements,
            min_elements=self.min_elements,
            max_elements=self.max_elements,
            max_stoich_count=self.max_stoich_count,
        )

        k_max = self.max_elements
        n_var = 1 + 2 * k_max
        xl = np.array(
            [self.min_elements - 0.49] + [0.0] * k_max + [1.0] * k_max,
            dtype=np.float64,
        )
        xu = np.array(
            [self.max_elements + 0.49]
            + [float(len(self.elements) - 1)] * k_max
            + [float(self.max_stoich_count)] * k_max,
            dtype=np.float64,
        )
        super().__init__(n_var=n_var, n_obj=3, n_ieq_constr=1, xl=xl, xu=xu)

        self.model = model
        self.scaler = scaler
        self.target_band_gap_ev = float(target_band_gap_ev)
        self.weights = dict(DEFAULT_SUSTAINABILITY_WEIGHTS if weights is None else weights)
        self.db = db or load_elements_db()

        self.elem_sust = {
            el: float(score_composition([(el, 1.0)], weights=self.weights, db=self.db)["sustainability_score"])
            for el in self.elements
        }

    def decode_row(self, x_row: np.ndarray) -> tuple[list[tuple[str, float]], bool]:
        _, elems, counts, ok = self.repair.decode_to_gene(x_row)
        total = float(sum(counts))
        pairs = [(el, float(c) / total) for el, c in zip(elems, counts)]
        pairs.sort(key=lambda kv: ELEMENT_Z[kv[0]])
        return pairs, ok

    def _evaluate(self, X: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        pairs_batch: list[list[tuple[str, float]]] = []
        neutral_flags: list[bool] = []
        sust_vals = np.empty(len(X), dtype=np.float64)

        for i in range(len(X)):
            pairs, ok = self.decode_row(X[i])
            pairs_batch.append(pairs)
            neutral_flags.append(ok)
            sust_vals[i] = sum(fr * self.elem_sust[el] for el, fr in pairs)

        preds = self._evaluate_compositions(pairs_batch, max_len=self.max_elements)
        y_hat = np.clip(preds["y_pred"], 0.0, None)
        epi = preds["epistemic_std"]
        f0 = np.abs(y_hat - self.target_band_gap_ev)

        out["F"] = np.column_stack([f0, epi, sust_vals])
        out["G"] = np.array([[0.0 if ok else 1.0] for ok in neutral_flags], dtype=np.float64)


def composition_l1_distance(
    pairs_a: Sequence[tuple[str, float]],
    pairs_b: Sequence[tuple[str, float]],
) -> float:
    """Compute half the L1 composition vector distance in [0, 1]."""
    da = dict(pairs_a)
    db = dict(pairs_b)
    all_els = set(da) | set(db)
    return 0.5 * sum(abs(da.get(el, 0.0) - db.get(el, 0.0)) for el in all_els)


def deduplicate_and_filter_pareto(
    F: np.ndarray,
    pairs_list: Sequence[list[tuple[str, float]]],
    l1_tol: float = 0.02,
    max_exported: int = 60,
) -> list[int]:
    """Select non-dominated, compositionally distinct indices sorted cleanly."""
    if len(F) == 0:
        return []
    nds = NonDominatedSorting()
    front0 = list(nds.do(F, only_non_dominated_front=True))
    front0.sort(key=lambda idx: (float(F[idx, 0]), float(F[idx, 1]), float(F[idx, 2])))

    kept: list[int] = []
    for idx in front0:
        cand_pairs = pairs_list[idx]
        if any(composition_l1_distance(cand_pairs, pairs_list[k]) < l1_tol for k in kept):
            continue
        kept.append(idx)
        if len(kept) >= max_exported:
            break
    return kept


def annotate_candidates(
    pairs_list: Sequence[list[tuple[str, float]]],
    F: np.ndarray,
    preds: dict[str, np.ndarray],
    train_pairs_all: Sequence[Sequence[tuple[str, float]]],
    train_formulas_all: Sequence[str],
    train_reduced_set: set[str],
    task: str,
    mode: str,
    target_value: float | None,
    db: dict[str, Any],
    weights: Mapping[str, float],
    neutrality_reasons: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Package optimized Pareto candidates with provenance, overlap, and uncertainty metadata."""
    # Precompute L1 checks only against training rows sharing at least one element
    train_dicts = [dict(ps) for ps in train_pairs_all]
    candidates: list[dict[str, Any]] = []

    for i, pairs in enumerate(pairs_list):
        if task == "matbench_expt_gap":
            y_disp = float(max(0.0, float(preds["y_pred"][i])))
            y_raw = float(preds["y_pred"][i])
            target_err = float(abs(y_disp - float(target_value or 1.34)))
        else:
            y_disp = float(preds["y_pred"][i])
            y_raw = y_disp
            target_err = float(F[i, 0])

        sust_info = score_composition(pairs, weights=weights, db=db)
        red_f = pairs_to_reduced_formula(pairs)
        cand_els = set(dict(pairs))

        best_dist = 1.0
        best_formula = ""
        for t_idx, td in enumerate(train_dicts):
            if not (cand_els & set(td)):
                continue
            d = 0.5 * sum(abs(dict(pairs).get(el, 0.0) - td.get(el, 0.0)) for el in (cand_els | set(td)))
            if d < best_dist:
                best_dist = d
                best_formula = str(train_formulas_all[t_idx])
                if best_dist < 1e-6:
                    break

        in_train = (red_f in train_reduced_set) or (best_dist < 0.005)
        frac_formula = canonical_pairs_to_formula(pairs, decimals=4)
        entry: dict[str, Any] = {
            "rank": len(candidates) + 1,
            "formula": red_f if task == "matbench_expt_gap" and red_f else frac_formula,
            "normalized_formula": frac_formula,
            "reduced_formula": red_f,
            "predicted_value": round(y_disp, 5),
            "raw_predicted_value": round(y_raw, 5),
            "aleatoric_std": round(float(preds["aleatoric_std"][i]), 5),
            "epistemic_std": round(float(preds["epistemic_std"][i]), 5),
            "target_error": round(target_err, 5),
            "sustainability_score": round(float(sust_info["sustainability_score"]), 5),
            "missing_sustainability_fields": sust_info["missing_fields_present"],
            "n_elements": len(pairs),
            "elements": [
                {
                    "symbol": item["symbol"],
                    "fraction": round(float(item["fraction"]), 6),
                    "element_score": item["element_score"],
                    "supply_risk_tier": item["supply_risk_tier"],
                    "toxicity_flag": item["toxicity_flag"],
                    "missing_fields": item["missing_fields"],
                }
                for item in sust_info["elements"]
            ],
            "in_training_data": bool(in_train),
            "closest_training_formula": best_formula,
            "l1_distance_to_nearest_train": round(float(best_dist), 5),
            "validation_status": VALIDATION_LABEL,
            "task": task,
            "objective_mode": mode,
        }
        if neutrality_reasons is not None:
            entry["charge_neutral"] = True
            entry["neutrality_check"] = neutrality_reasons[i]
        candidates.append(entry)

    return candidates


def run_nsga2_steels(
    elements: Sequence[str],
    lb: np.ndarray,
    ub: np.ndarray,
    model: torch.nn.Module,
    scaler: Any,
    train_pairs_all: Sequence[Sequence[tuple[str, float]]],
    train_formulas_all: Sequence[str],
    train_reduced_set: set[str],
    db: dict[str, Any],
    mode: str = "maximize",
    target_strength_mpa: float = 2000.0,
    weights: Mapping[str, float] | None = None,
    pop_size: int = 120,
    n_gen: int = 120,
    l1_tol: float = 0.02,
    max_exported: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute NSGA-II inverse design for sustainable high-strength Fe-based alloys."""
    w = dict(DEFAULT_SUSTAINABILITY_WEIGHTS if weights is None else weights)
    problem = SteelInverseProblem(
        elements=elements,
        lb=lb,
        ub=ub,
        model=model,
        scaler=scaler,
        mode=mode,
        target_strength_mpa=target_strength_mpa,
        weights=w,
        db=db,
    )
    repair = SteelCompositionRepair(lb=lb, ub=ub)
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        repair=repair,
        eliminate_duplicates=False,
    )
    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)
    pop_X = np.atleast_2d(res.pop.get("X"))
    pop_F = np.atleast_2d(res.pop.get("F"))
    pop_pairs = [problem.decode_row(pop_X[i]) for i in range(len(pop_X))]

    kept_idx = deduplicate_and_filter_pareto(pop_F, pop_pairs, l1_tol=l1_tol, max_exported=max_exported)
    sel_pairs = [pop_pairs[i] for i in kept_idx]
    sel_F = pop_F[kept_idx]
    sel_preds = problem._evaluate_compositions(sel_pairs, max_len=len(elements))

    candidates = annotate_candidates(
        pairs_list=sel_pairs,
        F=sel_F,
        preds=sel_preds,
        train_pairs_all=train_pairs_all,
        train_formulas_all=train_formulas_all,
        train_reduced_set=train_reduced_set,
        task="matbench_steels",
        mode=mode,
        target_value=target_strength_mpa if mode == "target" else None,
        db=db,
        weights=w,
    )
    return {
        "mode": mode,
        "target_strength_mpa": target_strength_mpa if mode == "target" else None,
        "n_population": int(len(pop_X)),
        "n_pareto_exported": int(len(candidates)),
        "candidates": candidates,
    }


def run_nsga2_gap(
    elements: Sequence[str],
    model: torch.nn.Module,
    scaler: Any,
    train_pairs_all: Sequence[Sequence[tuple[str, float]]],
    train_formulas_all: Sequence[str],
    train_reduced_set: set[str],
    db: dict[str, Any],
    target_band_gap_ev: float = 1.34,
    min_elements: int = 2,
    max_elements: int = 4,
    max_stoich_count: int = 8,
    weights: Mapping[str, float] | None = None,
    pop_size: int = 160,
    n_gen: int = 150,
    l1_tol: float = 0.02,
    max_exported: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute NSGA-II inverse design for sustainable charge-neutral solar absorbers."""
    w = dict(DEFAULT_SUSTAINABILITY_WEIGHTS if weights is None else weights)
    problem = BandGapInverseProblem(
        elements=elements,
        model=model,
        scaler=scaler,
        target_band_gap_ev=target_band_gap_ev,
        min_elements=min_elements,
        max_elements=max_elements,
        max_stoich_count=max_stoich_count,
        weights=w,
        db=db,
    )
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=10),
        mutation=PM(eta=15),
        repair=problem.repair,
        eliminate_duplicates=False,
    )
    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)
    pop_X = np.atleast_2d(res.pop.get("X"))
    pop_F = np.atleast_2d(res.pop.get("F"))
    pop_G = np.atleast_2d(res.pop.get("G"))

    feasible_mask = pop_G[:, 0] <= 0.0
    feas_indices = np.where(feasible_mask)[0]
    feas_F = pop_F[feas_indices]

    feas_pairs: list[list[tuple[str, float]]] = []
    for idx in feas_indices:
        pairs, _ = problem.decode_row(pop_X[idx])
        feas_pairs.append(pairs)

    kept_local = deduplicate_and_filter_pareto(feas_F, feas_pairs, l1_tol=l1_tol, max_exported=max_exported)
    sel_pairs = [feas_pairs[i] for i in kept_local]
    sel_F = feas_F[kept_local]
    sel_preds = problem._evaluate_compositions(sel_pairs, max_len=max_elements)

    # Verify charge neutrality string cleanly for provenance
    from src.design.charge_neutrality import is_charge_neutral_formula

    reasons = [is_charge_neutral_formula(ps)[1] for ps in sel_pairs]
    candidates = annotate_candidates(
        pairs_list=sel_pairs,
        F=sel_F,
        preds=sel_preds,
        train_pairs_all=train_pairs_all,
        train_formulas_all=train_formulas_all,
        train_reduced_set=train_reduced_set,
        task="matbench_expt_gap",
        mode="target",
        target_value=target_band_gap_ev,
        db=db,
        weights=w,
        neutrality_reasons=reasons,
    )
    return {
        "mode": "target",
        "target_band_gap_ev": target_band_gap_ev,
        "n_population": int(len(pop_X)),
        "n_feasible": int(len(feas_indices)),
        "n_pareto_exported": int(len(candidates)),
        "candidates": candidates,
    }
