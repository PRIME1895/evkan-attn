"""Phase 4 unit tests for uncertainty metrics, deep ensemble aggregation, OOD splits, and interpretability."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.data.datasets import load_task_dataframe
from src.data.scalers import TargetScaler
from src.eval.interpretability import export_kan_spline_curves, extract_attention_for_formulas
from src.eval.ood_and_stress import build_leave_cluster_ood_split, build_leave_element_ood_split
from src.eval.uncertainty import (
    compute_band_gap_slices,
    compute_calibration_curve,
    compute_sparsification_curve,
    compute_uncertainty_correlations,
    evaluate_ood_separation,
    gaussian_nll_from_std,
    student_t_nll_from_params,
)
from src.models.ensemble import aggregate_ensemble_predictions
from src.models.evkan_attn import EvKANAttn


def test_calibration_and_sparsification_invariants() -> None:
    """Calibration and sparsification must obey oracle dominance and bounded ECE."""
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 2.0, size=200)
    noise = rng.normal(0.0, 0.5, size=200)
    y_pred = y_true + noise
    sig = np.full(200, 0.5)

    cal = compute_calibration_curve(y_true, y_pred, sig)
    assert len(cal["levels"]) == len(cal["gaussian_observed"])
    assert 0.0 <= cal["gaussian_ece"] <= 1.0
    assert 0.85 <= cal["coverage_95_gaussian"] <= 1.0

    # When uncertainty equals |error|, AUSE should be ~0
    abs_err = np.abs(y_true - y_pred)
    sp = compute_sparsification_curve(y_true, y_pred, abs_err)
    assert sp["ause_abs"] < 1e-6
    assert sp["model_mae"][-1] <= sp["model_mae"][0]

    gnll = gaussian_nll_from_std(y_true, y_pred, sig)
    assert np.isfinite(gnll).all()

    tnll = student_t_nll_from_params(
        y_true, y_pred, np.full(200, 2.0), np.full(200, 4.0), np.full(200, 0.5)
    )
    assert np.isfinite(tnll).all()


def test_uncertainty_correlations_and_band_gap_slices() -> None:
    """Correlations and metal/non-metal non-negative clipping must match exact math."""
    abs_err = np.array([0.1, 0.2, 0.5, 1.0, 2.0])
    ale = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
    epi = np.array([0.05, 0.1, 0.25, 0.5, 1.0])
    corr = compute_uncertainty_correlations(abs_err, ale, epi)
    assert corr["total_std"]["spearman_rho"] > 0.99

    y_true = np.array([0.0, 0.0, 1.2, 2.4])
    y_pred = np.array([-0.3, 0.2, 1.0, 2.6])
    slices = compute_band_gap_slices(y_true, y_pred, ale[:4], epi[:4])
    assert slices["fraction_negative_raw_preds"] == 0.25
    assert slices["overall_nonneg_clipped"]["mae"] < slices["overall_raw"]["mae"]
    assert slices["metals_zero_gap"]["n"] == 2
    assert math.isclose(slices["metals_zero_gap"]["mae"], 0.1, abs_tol=1e-12)
    assert slices["non_metals_positive_gap"]["n"] == 2


def test_ood_separation_and_ensemble_aggregation() -> None:
    """OOD metrics and Lakshminarayanan ensemble decomposition must match closed forms."""
    id_epi = np.array([0.1, 0.2, 0.15, 0.12])
    ood_epi = np.array([0.8, 0.9, 1.1, 0.95])
    sep = evaluate_ood_separation(id_epi, ood_epi, id_epi, id_epi, id_epi, ood_epi)
    assert sep["epi_auroc"] == 1.0
    assert sep["epi_ratio_mean"] > 4.0
    assert sep["epi_mannwhitney_p_greater"] < 0.05

    means = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    ale_vars = [np.array([0.2, 0.4]), np.array([0.6, 0.8])]
    agg = aggregate_ensemble_predictions(means, ale_vars)
    assert np.allclose(agg["y_pred"], [2.0, 3.0])
    assert np.allclose(agg["aleatoric_var"], [0.4, 0.6])
    assert np.allclose(agg["epistemic_var"], [1.0, 1.0])
    assert np.allclose(agg["total_var"], [1.4, 1.6])


def test_ood_split_builders_disjoint() -> None:
    """Leave-element and leave-cluster OOD splits must have zero leakage."""
    steels = load_task_dataframe("matbench_steels")
    w_split = build_leave_element_ood_split(steels, {"W"}, seed=42)
    assert set(w_split["inner_train"]).isdisjoint(w_split["ood_test"])
    assert set(w_split["id_test"]).isdisjoint(w_split["ood_test"])
    assert len(w_split["ood_test"]) == 16

    c_split, meta = build_leave_cluster_ood_split(steels, n_clusters=5, min_cluster_size=20, seed=42)
    assert set(c_split["inner_train"]).isdisjoint(c_split["ood_test"])
    assert set(c_split["id_test"]).isdisjoint(c_split["ood_test"])
    assert meta["heldout_count"] == len(c_split["ood_test"])


def test_interpretability_extractors() -> None:
    """Attention heatmaps and B-spline curves must extract with valid shapes and caveats."""
    model = EvKANAttn(d_model=32, d_elem=16, d_frac=16, n_layers=2, n_heads=4, d_kan_hidden=16, d_head_hidden=16)
    scaler = TargetScaler().fit(np.array([0.0, 1.0, 2.0, 3.0]))
    attn_items = extract_attention_for_formulas(model, scaler, ["Fe2O3", "CuInSe2"], clip_nonneg=True)
    assert len(attn_items) == 2
    assert attn_items[0]["y_pred"] >= 0.0
    assert len(attn_items[1]["layer_avg_attention"]) == 2
    assert len(attn_items[1]["layer_avg_attention"][0]) == 3

    sp = export_kan_spline_curves(model, "matbench_expt_gap", top_k=4, num_points=50)
    assert "not proven physical laws" in sp["caveat"]
    assert len(sp["curves"]) > 0
    assert len(sp["curves"][0]["x"]) == 50
