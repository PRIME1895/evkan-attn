"""Phase 1 data pipeline tests: formula parsing, normalization, splits, and scalers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.data.datasets import load_task_dataframe
from src.data.formula_parser import parse_formula, parse_to_pairs
from src.data.scalers import FeatureScaler, TargetScaler
from src.data.splits import build_cv_splits


@pytest.mark.parametrize(
    "formula,expected",
    [
        ("Fe2O3", {"O": 0.6, "Fe": 0.4}),
        ("Ag(AuS)2", {"S": 0.4, "Ag": 0.2, "Au": 0.4}),
        ("Ag(W3Br7)2", {"Br": 14 / 21, "Ag": 1 / 21, "W": 6 / 21}),
        ("K3[Fe(CN)6]", {"C": 6 / 16, "N": 6 / 16, "K": 3 / 16, "Fe": 1 / 16}),
        ("[NH4]2SO4", {"H": 8 / 15, "N": 2 / 15, "O": 4 / 15, "S": 1 / 15}),
        ("Na2[Fe(CN)5(NO)]", {"C": 5 / 15, "N": 6 / 15, "O": 1 / 15, "Na": 2 / 15, "Fe": 1 / 15}),
        ("Ag0.5Ge1Pb1.75S4", {"S": 4 / 7.25, "Ge": 1 / 7.25, "Ag": 0.5 / 7.25, "Pb": 1.75 / 7.25}),
        ("Ba0.05Sr0.95TiO3", {"O": 0.6, "Ti": 0.2, "Sr": 0.19, "Ba": 0.01}),
        ("  H2 O  ", {"H": 2 / 3, "O": 1 / 3}),
    ],
)
def test_parser_valid_formulas_and_normalization(
    formula: str, expected: dict[str, float]
) -> None:
    """Parser must handle brackets, nested parentheses, decimals, and normalize sums to 1."""
    parsed = parse_formula(formula)
    pairs = dict(parse_to_pairs(formula))

    assert set(pairs.keys()) == set(expected.keys())
    for elem, exp_frac in expected.items():
        assert math.isclose(pairs[elem], exp_frac, rel_tol=1e-9, abs_tol=1e-12)

    assert math.isclose(sum(parsed.fractions), 1.0, rel_tol=1e-9, abs_tol=1e-12)
    assert all(frac > 0.0 for frac in parsed.fractions)
    assert list(parsed.atomic_numbers) == sorted(parsed.atomic_numbers)


@pytest.mark.parametrize(
    "bad_formula",
    [
        "",
        "   ",
        "Xx2O3",
        "Fe(O2",
        "Fe2O-1",
        "Fe0O3",
        "Fe0.00O3",
        "12345",
        "Zz2O3",
    ],
)
def test_parser_rejects_invalid_formulas(bad_formula: str) -> None:
    """Parser must raise ValueError on malformed, dummy, negative, or zero-coeff inputs."""
    with pytest.raises(ValueError):
        parse_formula(bad_formula)


def test_parser_rejects_non_string() -> None:
    """Non-string formula inputs must fail explicitly."""
    with pytest.raises(ValueError):
        parse_formula(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "dataset_name,expected_n",
    [("matbench_steels", 312), ("matbench_expt_gap", 4604)],
)
def test_dataset_counts_normalization_and_cv_disjointness(
    dataset_name: str, expected_n: int
) -> None:
    """Verify exact N, normalized fractions, and strict train/val/test disjointness."""
    df = load_task_dataframe(dataset_name)
    assert len(df) == expected_n
    assert not df["target"].isna().any()
    assert all(math.isclose(sum(fr), 1.0, rel_tol=1e-9, abs_tol=1e-12) for fr in df["fractions"])

    splits = build_cv_splits(dataset_name, df, val_fraction=0.15, seed=42)
    assert len(splits) == 5

    all_test: list[int] = []
    for sp in splits:
        tr = set(sp.outer_train_idx.tolist())
        te = set(sp.outer_test_idx.tolist())
        itr = set(sp.inner_train_idx.tolist())
        ival = set(sp.inner_val_idx.tolist())

        assert tr.isdisjoint(te)
        assert itr.isdisjoint(ival)
        assert itr.isdisjoint(te)
        assert ival.isdisjoint(te)
        assert itr | ival == tr
        assert tr | te == set(range(expected_n))
        all_test.extend(sp.outer_test_idx.tolist())

    assert len(all_test) == expected_n
    assert len(set(all_test)) == expected_n


def test_target_scaler_isolation_and_variance_scaling() -> None:
    """TargetScaler must fit on train only and scale variances by std^2."""
    scaler = TargetScaler()
    with pytest.raises(RuntimeError):
        scaler.transform(np.array([1.0]))

    y_train = np.array([10.0, 20.0, 30.0])
    y_test = np.array([1000.0, -500.0])

    y_tr_scaled = scaler.fit_transform(y_train)
    assert np.isclose(np.mean(y_tr_scaled), 0.0)
    assert np.isclose(np.std(y_tr_scaled), 1.0)

    # Transforming extreme test values must not mutate fitted statistics
    _ = scaler.transform(y_test)
    assert np.isclose(scaler.mean_, 20.0)
    expected_std = np.std(y_train)
    assert np.isclose(scaler.std_, expected_std)

    recovered = scaler.inverse_transform(y_tr_scaled)
    assert np.allclose(recovered, y_train)

    var_scaled = np.array([0.25, 1.0])
    std_scaled = np.sqrt(var_scaled)
    assert np.allclose(scaler.unscale_std(std_scaled), std_scaled * expected_std)
    assert np.allclose(scaler.unscale_variance(var_scaled), var_scaled * (expected_std**2))


def test_feature_scaler_isolation() -> None:
    """FeatureScaler must impute and scale strictly using training columns."""
    fs = FeatureScaler()
    with pytest.raises(RuntimeError):
        fs.transform(np.array([[1.0, 2.0]]))

    X_train = np.array([[1.0, 10.0], [3.0, 20.0], [np.nan, 30.0]])
    X_test = np.array([[999.0, 999.0], [np.nan, -999.0]])

    X_tr_out = fs.fit_transform(X_train)
    assert np.isfinite(X_tr_out).all()
    train_mean_col0 = fs.imputer.statistics_[0]
    assert np.isclose(train_mean_col0, 2.0)

    mean_before = fs.scaler.mean_.copy()
    _ = fs.transform(X_test)
    assert np.allclose(fs.scaler.mean_, mean_before)
