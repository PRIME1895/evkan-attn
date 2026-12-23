"""Unit tests for KANLinear, baseline models, and Magpie/Mat2Vec featurizers."""

from __future__ import annotations

import numpy as np
import torch

from src.data.datasets import load_task_dataframe
from src.data.featurizers import formulas_to_tensors, load_mat2vec_matrix
from src.eval.metrics import aggregate_fold_metrics, compute_regression_metrics
from src.models.baselines import CrabNetReimpl, EWKANStyleModel, count_trainable_parameters
from src.models.kan import KAN, KANLinear


def test_kan_linear_partition_of_unity_and_grad() -> None:
    """B-spline bases inside grid interior must satisfy partition of unity and backprop cleanly."""
    layer = KANLinear(in_features=4, out_features=3, grid_size=5, spline_degree=3, grid_range=(-2.0, 2.0))
    x = torch.linspace(-1.99, 1.99, 50).unsqueeze(-1).expand(50, 4).requires_grad_(True)
    bases = layer.b_splines(x)
    assert bases.shape == (50, 4, 8)
    assert torch.allclose(bases.sum(dim=-1), torch.ones(50, 4), atol=1e-5)

    out = layer(x)
    assert out.shape == (50, 3)
    loss = out.pow(2).mean() + 1e-3 * layer.regularization_loss()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.spline_weight.grad).all()

    xs, curves = layer.evaluate_edge_curves(num_points=40)
    assert xs.shape == (40,)
    assert curves.shape == (3, 4, 40)


def test_ewkan_style_is_permutation_invariant_and_compact() -> None:
    """EWKAN-style linear fraction pooling must be invariant to element order and padding."""
    model = EWKANStyleModel(embed_dim=7, grid_size=5, spline_degree=2, base_activation="relu")
    assert count_trainable_parameters(model) < 5000

    ids_a = torch.tensor([[26, 8, 0], [47, 79, 16]], dtype=torch.long)
    frac_a = torch.tensor([[0.4, 0.6, 0.0], [0.2, 0.4, 0.4]], dtype=torch.float32)
    mask_a = ids_a == 0

    ids_b = torch.tensor([[8, 26, 0, 0], [16, 47, 79, 0]], dtype=torch.long)
    frac_b = torch.tensor([[0.6, 0.4, 0.0, 0.0], [0.4, 0.2, 0.4, 0.0]], dtype=torch.float32)
    mask_b = ids_b == 0

    model.eval()
    with torch.no_grad():
        out_a = model(ids_a, frac_a, mask_a)
        out_b = model(ids_b, frac_b, mask_b)
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_crabnet_reimpl_forward_and_padding() -> None:
    """CrabNet reimplementation must run cleanly and ignore padding slots."""
    m2v = load_mat2vec_matrix()
    assert m2v.shape == (119, 200)
    assert torch.allclose(m2v[0], torch.zeros(200))

    model = CrabNetReimpl(d_model=64, n_layers=2, heads=4, dim_feedforward=128, out_hidden=(64, 32))
    model.eval()
    ids_a = torch.tensor([[26, 8], [47, 16]], dtype=torch.long)
    frac_a = torch.tensor([[0.4, 0.6], [0.5, 0.5]], dtype=torch.float32)
    mask_a = ids_a == 0

    ids_b = torch.tensor([[8, 26, 0], [16, 47, 0]], dtype=torch.long)
    frac_b = torch.tensor([[0.6, 0.4, 0.0], [0.5, 0.5, 0.0]], dtype=torch.float32)
    mask_b = ids_b == 0

    with torch.no_grad():
        pred_a, std_a = model(ids_a, frac_a, mask_a)
        pred_b, std_b = model(ids_b, frac_b, mask_b)
    assert pred_a.shape == (2,) and std_a.shape == (2,)
    assert torch.allclose(pred_a, pred_b, atol=1e-5)
    assert torch.allclose(std_a, std_b, atol=1e-5)


def test_formulas_to_tensors_and_metrics() -> None:
    """Tensorizer and regression metric aggregator must produce exact shapes and statistics."""
    df = load_task_dataframe("matbench_steels").head(5)
    ids, fracs, mask = formulas_to_tensors(df["atomic_numbers"].tolist(), df["fractions"].tolist())
    assert ids.shape[0] == 5
    assert torch.allclose(fracs.sum(dim=1), torch.ones(5), atol=1e-6)
    assert (ids[mask] == 0).all()

    m1 = compute_regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    m2 = compute_regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.0, 3.5]))
    agg = aggregate_fold_metrics([m1, m2])
    assert abs(m1["mae"] - 1.0 / 3.0) < 1e-12
    assert agg["mae"]["mean"] == (m1["mae"] + m2["mae"]) / 2.0
    assert agg["mae"]["std"] >= 0.0
