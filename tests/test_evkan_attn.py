"""Phase 3 tests for EvKAN-Attn invariants, evidential loss, unscaling, and 16-sample overfit."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import t as student_t
import torch

from src.data.datasets import load_task_dataframe
from src.data.featurizers import formulas_to_tensors
from src.data.scalers import TargetScaler
from src.models.baselines import count_trainable_parameters
from src.models.evkan_attn import EvKANAttn
from src.train.losses import evidential_loss, nig_nll_loss, nig_to_moments
from src.train.seed import get_device, get_peak_vram_mb, reset_peak_vram, seed_everything
from src.train.trainer import unscale_evidential_outputs


def test_evidential_head_output_constraints_and_moments() -> None:
    """NIG outputs must strictly satisfy nu > 0, alpha > 1, beta > 0 even for extreme inputs."""
    model = EvKANAttn(d_model=64, d_elem=32, d_frac=32, n_layers=2, n_heads=4)
    model.eval()
    ids = torch.tensor([[26, 8, 0], [14, 8, 22], [82, 52, 0]], dtype=torch.long)
    fracs = torch.tensor([[0.4, 0.6, 0.0], [0.2, 0.6, 0.2], [0.5, 0.5, 0.0]], dtype=torch.float32)
    mask = ids == 0

    with torch.no_grad():
        out = model(ids, fracs, mask)

    assert torch.isfinite(out.gamma).all()
    assert (out.nu > 0.0).all()
    assert (out.alpha > 1.0).all()
    assert (out.beta > 0.0).all()
    assert (out.aleatoric_var > 0.0).all()
    assert (out.epistemic_var > 0.0).all()

    mean, ale, epi = nig_to_moments(out.gamma, out.nu, out.alpha, out.beta)
    assert torch.allclose(mean, out.gamma)
    assert torch.allclose(ale, out.beta / (out.alpha - 1.0))
    assert torch.allclose(epi, out.beta / (out.nu * (out.alpha - 1.0)))


def test_padding_mask_zero_attention_and_invariance() -> None:
    """Padding slots must receive zero attention weight and not alter outputs."""
    model = EvKANAttn(d_model=64, d_elem=32, d_frac=32, n_layers=2, n_heads=4, dropout=0.0)
    model.eval()

    ids_compact = torch.tensor([[26, 8]], dtype=torch.long)
    frac_compact = torch.tensor([[0.4, 0.6]], dtype=torch.float32)
    mask_compact = ids_compact == 0

    ids_padded = torch.tensor([[26, 0, 8, 0, 0]], dtype=torch.long)
    frac_padded = torch.tensor([[0.4, 0.0, 0.6, 0.0, 0.0]], dtype=torch.float32)
    mask_padded = ids_padded == 0

    with torch.no_grad():
        out_c = model(ids_compact, frac_compact, mask_compact)
        out_p = model(ids_padded, frac_padded, mask_padded)

    for attn in out_p.attn_weights:
        # Columns & rows at padded indices (1, 3, 4) must be identically 0.0
        assert torch.allclose(attn[:, :, :, [1, 3, 4]], torch.zeros(1, 4, 5, 3), atol=1e-7)
        assert torch.allclose(attn[:, :, [1, 3, 4], :], torch.zeros(1, 4, 3, 5), atol=1e-7)

    assert torch.allclose(out_c.gamma, out_p.gamma, atol=1e-6)
    assert torch.allclose(out_c.aleatoric_var, out_p.aleatoric_var, atol=1e-6)
    assert torch.allclose(out_c.epistemic_var, out_p.epistemic_var, atol=1e-6)


def test_permutation_invariance() -> None:
    """Shuffling element order must yield identical predictions and NIG parameters."""
    model = EvKANAttn(d_model=64, d_elem=32, d_frac=32, n_layers=2, n_heads=4, dropout=0.0)
    model.eval()

    ids_a = torch.tensor([[26, 24, 28, 12], [29, 49, 34, 0]], dtype=torch.long)
    frac_a = torch.tensor([[0.65, 0.15, 0.12, 0.08], [0.25, 0.25, 0.50, 0.0]], dtype=torch.float32)
    mask_a = ids_a == 0

    ids_b = torch.tensor([[12, 28, 26, 24], [34, 0, 29, 49]], dtype=torch.long)
    frac_b = torch.tensor([[0.08, 0.12, 0.65, 0.15], [0.50, 0.0, 0.25, 0.25]], dtype=torch.float32)
    mask_b = ids_b == 0

    with torch.no_grad():
        out_a = model(ids_a, frac_a, mask_a)
        out_b = model(ids_b, frac_b, mask_b)

    assert torch.allclose(out_a.gamma, out_b.gamma, atol=1e-5)
    assert torch.allclose(out_a.nu, out_b.nu, atol=1e-5)
    assert torch.allclose(out_a.alpha, out_b.alpha, atol=1e-5)
    assert torch.allclose(out_a.beta, out_b.beta, atol=1e-5)


def test_nig_nll_matches_scipy_student_t_and_finite_gradients() -> None:
    """NIG Student-t NLL must match scipy.stats.t.logpdf exactly and have finite gradients."""
    y = torch.tensor([1.2, -0.5, 0.0], dtype=torch.float64)
    gamma = torch.tensor([0.9, -0.2, 0.3], dtype=torch.float64, requires_grad=True)
    nu = torch.tensor([1.5, 0.4, 2.2], dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor([2.3, 1.4, 4.0], dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([0.8, 0.3, 1.1], dtype=torch.float64, requires_grad=True)

    nll = nig_nll_loss(y, gamma, nu, alpha, beta)
    df = (2.0 * alpha).detach().numpy()
    scale = torch.sqrt(beta * (1.0 + nu) / (nu * alpha)).detach().numpy()
    expected = -student_t.logpdf(y.numpy(), df=df, loc=gamma.detach().numpy(), scale=scale)
    assert np.allclose(nll.detach().numpy(), expected, rtol=1e-6, atol=1e-7)

    loss, _, _ = evidential_loss(y, gamma, nu, alpha, beta, reg_weight=0.05)
    loss.backward()
    for p in (gamma, nu, alpha, beta):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_target_unscaling_variances_by_std_squared() -> None:
    """Variances must scale by sigma_y^2 and stds by sigma_y."""
    scaler = TargetScaler().fit(np.array([100.0, 200.0, 300.0]))
    res = unscale_evidential_outputs(
        gamma_s=np.array([0.0, 1.0]),
        ale_var_s=np.array([0.25, 0.5]),
        epi_var_s=np.array([0.1, 0.2]),
        scaler=scaler,
    )
    assert np.allclose(res["y_pred"], [200.0, 200.0 + scaler.std_])
    assert np.allclose(res["aleatoric_var"], np.array([0.25, 0.5]) * (scaler.std_**2))
    assert np.allclose(res["epistemic_var"], np.array([0.1, 0.2]) * (scaler.std_**2))
    assert np.allclose(res["aleatoric_std"], np.sqrt([0.25, 0.5]) * scaler.std_)
    assert np.allclose(res["epistemic_std"], np.sqrt([0.1, 0.2]) * scaler.std_)


@pytest.mark.parametrize("dataset_name", ["matbench_steels", "matbench_expt_gap"])
def test_overfit_16_samples_on_device_and_vram_budget(dataset_name: str) -> None:
    """EvKAN-Attn must cleanly overfit 16 real samples within laptop VRAM (< 1.5 GB)."""
    seed_everything(42)
    device = get_device(prefer_cuda=True)
    reset_peak_vram(device)

    df = load_task_dataframe(dataset_name).iloc[:16]
    elem_ids, fracs, pad_mask = formulas_to_tensors(
        df["atomic_numbers"].tolist(), df["fractions"].tolist()
    )
    y_raw = df["target"].to_numpy(dtype=np.float64)
    scaler = TargetScaler().fit(y_raw)
    y_s = torch.tensor(scaler.transform(y_raw), dtype=torch.float32, device=device)

    elem_ids = elem_ids.to(device)
    fracs = fracs.to(device)
    pad_mask = pad_mask.to(device)

    model = EvKANAttn(
        d_model=64,
        d_elem=32,
        d_frac=32,
        n_layers=2,
        n_heads=4,
        d_kan_hidden=32,
        d_head_hidden=32,
        dropout=0.0,
    ).to(device)
    assert count_trainable_parameters(model) < 250_000

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    init_mae = None
    final_mae = None
    for step in range(250):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(elem_ids, fracs, pad_mask)
        loss, _, _ = evidential_loss(y_s, out.gamma, out.nu, out.alpha, out.beta, reg_weight=0.005)
        assert torch.isfinite(loss)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        optimizer.step()

        if step == 0 or step == 249:
            with torch.no_grad():
                pred = scaler.inverse_transform(out.gamma.cpu().numpy())
                mae = float(np.mean(np.abs(y_raw - pred)))
                if step == 0:
                    init_mae = mae
                else:
                    final_mae = mae

    peak_vram_mb = get_peak_vram_mb(device)
    assert init_mae is not None and final_mae is not None
    assert final_mae < 0.2 * init_mae, f"Failed to overfit 16 samples: {init_mae:.3f} -> {final_mae:.3f}"
    assert peak_vram_mb < 1536.0, f"Peak VRAM {peak_vram_mb:.1f} MiB exceeded 1.5 GB"


def test_ablation_variants_and_mlp_param_parity() -> None:
    """Ablation variants must run cleanly and MLP ablation must match KAN parameter count."""
    base = EvKANAttn(use_kan=True)
    mlp = EvKANAttn(use_kan=False)
    p_base = count_trainable_parameters(base)
    p_mlp = count_trainable_parameters(mlp)
    assert abs(p_base - p_mlp) / p_base < 0.02

    ids = torch.tensor([[26, 8], [14, 8]], dtype=torch.long)
    fracs = torch.tensor([[0.4, 0.6], [0.33, 0.67]], dtype=torch.float32)
    mask = ids == 0

    for variant in (
        mlp,
        EvKANAttn(use_attention=False),
        EvKANAttn(use_fraction_encoding=False),
        EvKANAttn(evidential=False),
    ):
        out = variant(ids, fracs, mask)
        assert out.gamma.shape == (2,)
        assert torch.isfinite(out.gamma).all()
        out.gamma.sum().backward()
