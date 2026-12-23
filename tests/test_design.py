"""Unit and integration tests for Phase 5 sustainability-constrained inverse design."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.scalers import TargetScaler
from src.design.charge_neutrality import is_charge_neutral_counts, is_charge_neutral_formula
from src.design.optimizer import (
    VALIDATION_LABEL,
    BandGapRepair,
    SteelCompositionRepair,
    bounded_simplex_repair,
    composition_l1_distance,
    deduplicate_and_filter_pareto,
    run_nsga2_gap,
    run_nsga2_steels,
)
from src.design.sustainability import compute_element_sustainability, load_elements_db, score_composition
from src.models.evkan_attn import EvKANAttn


def test_elements_db_structure_and_missing_markers() -> None:
    db = load_elements_db()
    els = db["elements"]
    assert len(els) == 118
    assert "sources" in db["metadata"]
    assert "normalization" in db["metadata"]

    for sym in ["Fe", "Co", "Mo", "Ni", "Pb", "Cd", "Te"]:
        assert sym in els
        assert els[sym]["missing_hhi_reserve"] is False
        assert els[sym]["missing_crustal_abundance"] is False
        assert els[sym]["supply_risk_tier"] in {"low", "moderate", "high"}
        assert els[sym]["toxicity_flag"] in {"low", "moderate", "high"}

    # Explicitly marked missing values
    assert els["H"]["missing_hhi_reserve"] is True
    assert els["H"]["supply_risk_norm"] is None
    assert els["H"]["supply_risk_tier"] == "unknown"

    assert els["Tc"]["missing_hhi_reserve"] is True
    assert els["Tc"]["missing_crustal_abundance"] is True
    assert els["Tc"]["supply_risk_norm"] is None
    assert els["Tc"]["scarcity_norm"] is None


def test_adjustable_sustainability_weights() -> None:
    db = load_elements_db()
    cd_low_tox = compute_element_sustainability("Cd", weights={"hhi_reserve": 1.0, "scarcity": 0.0, "toxicity": 0.0}, db=db)
    cd_high_tox = compute_element_sustainability("Cd", weights={"hhi_reserve": 0.0, "scarcity": 0.0, "toxicity": 1.0}, db=db)
    assert cd_low_tox["score"] < 0.25
    assert cd_high_tox["score"] == pytest.approx(1.0)

    # Renormalizes smoothly when HHI_r is missing (e.g., H)
    h_res = compute_element_sustainability("H", db=db)
    assert "hhi_reserve" in h_res["missing_fields"]
    assert 0.0 < h_res["score"] < 1.0

    comp_res = score_composition([("Fe", 0.9), ("Co", 0.1)], db=db)
    assert comp_res["sustainability_score"] == pytest.approx(
        0.9 * compute_element_sustainability("Fe", db=db)["score"]
        + 0.1 * compute_element_sustainability("Co", db=db)["score"],
        rel=1e-6,
    )


def test_charge_neutrality_known_compounds() -> None:
    # Known valid semiconductors / oxides
    for elems, counts in [
        (["Cu", "In", "Se"], [1, 1, 2]),
        (["Cu", "Zn", "Sn", "S"], [2, 1, 1, 4]),
        (["Ba", "Sn", "O"], [1, 1, 3]),
        (["Ag", "Ga", "S"], [1, 1, 2]),
        (["Fe", "O"], [2, 3]),
    ]:
        ok, states = is_charge_neutral_counts(elems, counts)
        assert ok is True, f"Expected neutral: {elems} {counts}"
        assert states is not None
        assert sum(c * q for c, q in zip(counts, states)) == 0

    assert is_charge_neutral_formula([("Cu", 0.25), ("In", 0.25), ("Se", 0.5)])[0] is True

    # Invalid / metallic / imbalanced cases
    for elems, counts in [
        (["Cu", "Zn"], [2, 1]),
        (["Fe", "Ni"], [3, 1]),
        (["Ca", "F"], [1, 1]),
        (["Na", "F"], [2, 1]),
        (["Al", "O"], [1, 1]),
    ]:
        ok, _ = is_charge_neutral_counts(elems, counts)
        assert ok is False, f"Expected non-neutral: {elems} {counts}"

    assert is_charge_neutral_formula([("Si", 1.0)])[0] is False


def test_bounded_simplex_and_steel_repair() -> None:
    lb = np.array([0.55, 0.0, 0.0, 0.0])
    ub = np.array([0.85, 0.20, 0.20, 0.15])
    repair = SteelCompositionRepair(lb=lb, ub=ub, zero_thresh=1e-4)

    rng = np.random.default_rng(123)
    X_raw = rng.uniform(-0.2, 1.2, size=(64, 4))
    X_rep = repair._do(None, X_raw)  # type: ignore[arg-type]

    for row in X_rep:
        assert np.all(row >= lb - 1e-12)
        assert np.all(row <= ub + 1e-12)
        assert np.sum(row) == pytest.approx(1.0, abs=1e-10)
        assert row[0] >= 0.55 - 1e-12

    edge = bounded_simplex_repair(np.array([0.75, 0.15, 0.10, 5e-5]), lb, ub, zero_thresh=1e-4)
    assert edge[3] == 0.0
    assert np.sum(edge) == pytest.approx(1.0, abs=1e-10)


def test_bandgap_repair_charge_neutrality() -> None:
    elems = ["Cu", "Zn", "Sn", "Fe", "Ti", "O", "S", "Se"]
    repair = BandGapRepair(elements=elems, min_elements=2, max_elements=4, max_stoich_count=8)

    rng = np.random.default_rng(7)
    X_raw = np.column_stack(
        [
            rng.uniform(1.6, 4.4, size=40),
            rng.uniform(0.0, len(elems) - 1, size=(40, 4)),
            rng.uniform(1.0, 8.0, size=(40, 4)),
        ]
    )
    X_rep = repair._do(None, X_raw)  # type: ignore[arg-type]

    n_neutral = 0
    for row in X_rep:
        _, chosen_elems, chosen_counts, ok = repair.decode_to_gene(row)
        assert 2 <= len(chosen_elems) <= 4
        assert len(set(chosen_elems)) == len(chosen_elems)
        assert all(1 <= c <= 8 for c in chosen_counts)
        if ok:
            n_neutral += 1
            verified, _ = is_charge_neutral_counts(chosen_elems, chosen_counts)
            assert verified is True
    assert n_neutral >= 32


def test_smoke_nsga2_steels_and_gap_with_labels_and_overlap() -> None:
    torch.manual_seed(0)
    db = load_elements_db()
    model = EvKANAttn(d_model=32, d_elem=16, d_frac=16, n_layers=1, n_heads=4, dropout=0.0)
    model.eval()
    scaler = TargetScaler().fit(np.array([1000.0, 1500.0, 2000.0]))

    steels_elems = ["Fe", "Cr", "Ni", "Co", "Mo", "C"]
    lb = np.array([0.60, 0.05, 0.01, 0.01, 0.01, 0.0])
    ub = np.array([0.85, 0.20, 0.20, 0.20, 0.08, 0.02])
    train_pairs = [[("Fe", 0.70), ("Cr", 0.12), ("Ni", 0.10), ("Co", 0.05), ("Mo", 0.02), ("C", 0.01)]]
    train_red = {"Fe70Cr12Ni10Co5Mo2C1"}

    for mode in ("maximize", "target"):
        res = run_nsga2_steels(
            elements=steels_elems,
            lb=lb,
            ub=ub,
            model=model,
            scaler=scaler,
            train_pairs_all=train_pairs,
            train_formulas_all=["Fe0.7Cr0.12Ni0.1Co0.05Mo0.02C0.01"],
            train_reduced_set=train_red,
            db=db,
            mode=mode,
            target_strength_mpa=1600.0,
            pop_size=12,
            n_gen=6,
            l1_tol=0.02,
            max_exported=10,
            seed=42,
        )
        cands = res["candidates"]
        assert len(cands) >= 1
        for i, c in enumerate(cands):
            assert c["validation_status"] == VALIDATION_LABEL
            assert c["objective_mode"] == mode
            frac_sum = sum(el["fraction"] for el in c["elements"])
            assert frac_sum == pytest.approx(1.0, abs=1e-4)
            fe_el = [el for el in c["elements"] if el["symbol"] == "Fe"]
            assert len(fe_el) == 1 and fe_el[0]["fraction"] >= 0.60 - 1e-4
            for j in range(i + 1, len(cands)):
                pa = [(e["symbol"], e["fraction"]) for e in c["elements"]]
                pb = [(e["symbol"], e["fraction"]) for e in cands[j]["elements"]]
                assert composition_l1_distance(pa, pb) >= 0.02 - 1e-5

    # Smoke Band Gap optimization & training overlap detection
    gap_elems = ["Cu", "In", "Zn", "Sn", "O", "S", "Se"]
    gap_scaler = TargetScaler().fit(np.array([0.0, 1.34, 2.5]))
    gap_res = run_nsga2_gap(
        elements=gap_elems,
        model=model,
        scaler=gap_scaler,
        train_pairs_all=[[("Cu", 0.25), ("In", 0.25), ("Se", 0.5)]],
        train_formulas_all=["CuInSe2"],
        train_reduced_set={"CuInSe2"},
        db=db,
        target_band_gap_ev=1.34,
        pop_size=16,
        n_gen=8,
        l1_tol=0.02,
        max_exported=10,
        seed=42,
    )
    assert gap_res["n_feasible"] > 0
    assert len(gap_res["candidates"]) >= 1
    for c in gap_res["candidates"]:
        assert c["validation_status"] == VALIDATION_LABEL
        assert c["charge_neutral"] is True
        assert c["predicted_value"] >= 0.0
        assert 2 <= c["n_elements"] <= 4
        assert isinstance(c["in_training_data"], bool)

    # Explicit deduplication check
    F_dup = np.array([[0.1, 0.2, 0.3], [0.15, 0.21, 0.31], [0.3, 0.1, 0.1]])
    ps_dup = [
        [("Cu", 0.5), ("O", 0.5)],
        [("Cu", 0.505), ("O", 0.495)],  # within 0.02 L1 distance
        [("Zn", 0.5), ("S", 0.5)],
    ]
    kept = deduplicate_and_filter_pareto(F_dup, ps_dup, l1_tol=0.02, max_exported=10)
    assert kept == [0, 2]
