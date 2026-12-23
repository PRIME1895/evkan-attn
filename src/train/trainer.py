"""GPU-accelerated EvKAN-Attn trainer with inner-validation lambda tuning and unscaling."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.data.scalers import TargetScaler
from src.models.baselines import count_trainable_parameters
from src.models.evkan_attn import EvKANAttn
from src.train.losses import evidential_loss, nig_nll_loss
from src.train.seed import get_peak_vram_mb, reset_peak_vram, seed_everything


def gaussian_nll_loss(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Mean Gaussian negative log-likelihood for heteroscedastic deep ensemble members."""
    return 0.5 * (torch.log(2.0 * np.pi * var) + (y - mu).pow(2) / var).mean()


def save_evkan_checkpoint(
    path: Path,
    model: EvKANAttn,
    scaler: TargetScaler,
    model_kwargs: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    """Persist trained model state, TargetScaler stats, and metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "scaler": scaler.state_dict(),
            "model_kwargs": model_kwargs,
            "meta": meta,
        },
        path,
    )


def load_evkan_checkpoint(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[EvKANAttn, TargetScaler, dict[str, Any]]:
    """Restore trained EvKANAttn model and TargetScaler from disk."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model = EvKANAttn(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    scaler = TargetScaler.from_state_dict(payload["scaler"])
    return model, scaler, payload.get("meta", {})


def unscale_evidential_outputs(
    gamma_s: np.ndarray,
    ale_var_s: np.ndarray,
    epi_var_s: np.ndarray,
    scaler: TargetScaler,
) -> dict[str, np.ndarray]:
    """Unscale standardized prediction and NIG variances into original target units.

    Mean shifts and scales linearly: y_hat = std * gamma_s + mean.
    Variances scale by std^2; standard deviations scale by std.
    """
    y_pred = scaler.inverse_transform(gamma_s)
    ale_var = scaler.unscale_variance(ale_var_s)
    epi_var = scaler.unscale_variance(epi_var_s)
    ale_std = np.sqrt(np.clip(ale_var, a_min=0.0, a_max=None))
    epi_std = np.sqrt(np.clip(epi_var, a_min=0.0, a_max=None))
    return {
        "y_pred": y_pred,
        "aleatoric_var": ale_var,
        "epistemic_var": epi_var,
        "aleatoric_std": ale_std,
        "epistemic_std": epi_std,
    }


@torch.no_grad()
def predict_evkan(
    model: EvKANAttn,
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    scaler: TargetScaler,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Run batched inference and return unscaled predictions, stds, variances, and NIG params."""
    model.eval()
    device = model.input_proj.weight.device

    gammas, nus, alphas, betas, ales, epis = [], [], [], [], [], []
    for i in range(0, len(elem_ids), batch_size):
        out = model(
            elem_ids[i : i + batch_size].to(device),
            fracs[i : i + batch_size].to(device),
            pad_mask[i : i + batch_size].to(device),
        )
        gammas.append(out.gamma.cpu().numpy())
        nus.append(out.nu.cpu().numpy())
        alphas.append(out.alpha.cpu().numpy())
        betas.append(out.beta.cpu().numpy())
        ales.append(out.aleatoric_var.cpu().numpy())
        epis.append(out.epistemic_var.cpu().numpy())

    gamma_s = np.concatenate(gammas, axis=0)
    ale_var_s = np.concatenate(ales, axis=0)
    epi_var_s = np.concatenate(epis, axis=0)
    unscaled = unscale_evidential_outputs(gamma_s, ale_var_s, epi_var_s, scaler)
    unscaled.update(
        {
            "gamma_scaled": gamma_s,
            "nu": np.concatenate(nus, axis=0),
            "alpha": np.concatenate(alphas, axis=0),
            "beta_scaled": np.concatenate(betas, axis=0),
            "nll_scaled_terms": {
                "gamma": gamma_s,
                "nu": np.concatenate(nus, axis=0),
                "alpha": np.concatenate(alphas, axis=0),
                "beta": np.concatenate(betas, axis=0),
            },
        }
    )
    return unscaled


def _train_single_run(
    model_kwargs: dict[str, Any],
    tr_ids: torch.Tensor,
    tr_frac: torch.Tensor,
    tr_mask: torch.Tensor,
    y_tr_s: torch.Tensor,
    val_ids: torch.Tensor,
    val_frac: torch.Tensor,
    val_mask: torch.Tensor,
    y_val_s: torch.Tensor,
    y_val_true: np.ndarray,
    scaler: TargetScaler,
    device: torch.device,
    seed: int,
    reg_weight: float,
    kan_reg_weight: float,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    max_epochs: int,
    batch_size: int,
    patience: int,
    head_mode: str,
    min_epochs: int = 15,
) -> tuple[EvKANAttn, dict[str, Any]]:
    seed_everything(seed)
    model = EvKANAttn(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    n_tr = tr_ids.shape[0]
    best_score = float("inf")
    best_val_mae = float("inf")
    best_val_nll = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            out = model(tr_ids[idx], tr_frac[idx], tr_mask[idx])
            if head_mode == "evidential":
                loss, _, _ = evidential_loss(
                    y_tr_s[idx], out.gamma, out.nu, out.alpha, out.beta, reg_weight=reg_weight
                )
            elif head_mode == "gaussian":
                loss = gaussian_nll_loss(y_tr_s[idx], out.gamma, out.aleatoric_var)
            else:
                loss = F.mse_loss(out.gamma, y_tr_s[idx])

            if kan_reg_weight > 0.0:
                loss = loss + kan_reg_weight * model.kan_regularization_loss()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_out = model(val_ids, val_frac, val_mask)
            val_pred = scaler.inverse_transform(val_out.gamma.cpu().numpy())
            val_mae = float(np.mean(np.abs(y_val_true - val_pred)))
            if head_mode == "evidential":
                val_nll_s = nig_nll_loss(
                    y_val_s, val_out.gamma, val_out.nu, val_out.alpha, val_out.beta
                ).mean()
                val_nll = float(val_nll_s.item() + np.log(scaler.std_))
                score = val_nll
            elif head_mode == "gaussian":
                val_nll_s = gaussian_nll_loss(y_val_s, val_out.gamma, val_out.aleatoric_var)
                val_nll = float(val_nll_s.item() + np.log(scaler.std_))
                score = val_nll
            else:
                val_nll = float("nan")
                score = val_mae

        if score < best_score:
            best_score = score
            best_val_mae = val_mae
            best_val_nll = val_nll
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        elif epoch >= min_epochs:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "val_score": best_score,
        "val_mae": best_val_mae,
        "val_nll": best_val_nll,
        "n_params": count_trainable_parameters(model),
    }


def train_eval_evkan_fold(
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    targets: np.ndarray,
    inner_tr_idx: np.ndarray,
    inner_val_idx: np.ndarray,
    outer_te_idx: np.ndarray,
    model_kwargs: dict[str, Any],
    train_cfg: dict[str, Any],
    task_name: str,
    device: torch.device,
    seed: int,
    tune_lambda: bool = True,
    fixed_lambda: float = 0.01,
    lambda_grid_override: list[float] | None = None,
) -> tuple[EvKANAttn, TargetScaler, dict[str, np.ndarray], dict[str, Any]]:
    """Train EvKAN-Attn on one fold, tuning evidence lambda on inner_val only."""
    t0 = time.perf_counter()
    reset_peak_vram(device)

    scaler = TargetScaler().fit(targets[inner_tr_idx])
    y_tr_s = torch.tensor(scaler.transform(targets[inner_tr_idx]), dtype=torch.float32, device=device)
    y_val_s = torch.tensor(scaler.transform(targets[inner_val_idx]), dtype=torch.float32, device=device)
    y_val_true = targets[inner_val_idx]

    tr_ids = elem_ids[inner_tr_idx].to(device, non_blocking=True)
    tr_frac = fracs[inner_tr_idx].to(device, non_blocking=True)
    tr_mask = pad_mask[inner_tr_idx].to(device, non_blocking=True)

    val_ids = elem_ids[inner_val_idx].to(device, non_blocking=True)
    val_frac = fracs[inner_val_idx].to(device, non_blocking=True)
    val_mask = pad_mask[inner_val_idx].to(device, non_blocking=True)

    head_mode = model_kwargs.get("head_mode") or (
        "evidential" if model_kwargs.get("evidential", True) else "mse"
    )
    if head_mode == "evidential" and tune_lambda:
        lambda_candidates = list(lambda_grid_override or train_cfg["lambda_grid"])
    else:
        lambda_candidates = [fixed_lambda]

    best_model: EvKANAttn | None = None
    best_meta: dict[str, Any] = {}
    best_sel_score = float("inf")
    lambda_history: list[dict[str, Any]] = []

    max_epochs = int(train_cfg["epochs_by_task"][task_name])
    batch_size = int(train_cfg["batch_size_by_task"][task_name])
    min_epochs = int(train_cfg.get("min_epochs", 15))

    for lam_idx, lam in enumerate(lambda_candidates):
        model, run_meta = _train_single_run(
            model_kwargs=model_kwargs,
            tr_ids=tr_ids,
            tr_frac=tr_frac,
            tr_mask=tr_mask,
            y_tr_s=y_tr_s,
            val_ids=val_ids,
            val_frac=val_frac,
            val_mask=val_mask,
            y_val_s=y_val_s,
            y_val_true=y_val_true,
            scaler=scaler,
            device=device,
            seed=seed + lam_idx,
            reg_weight=float(lam),
            kan_reg_weight=float(train_cfg["kan_reg_weight"]),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            grad_clip=float(train_cfg["grad_clip"]),
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=int(train_cfg["patience"]),
            head_mode=head_mode,
            min_epochs=min_epochs,
        )
        lambda_history.append({"lambda": float(lam), **run_meta})
        if run_meta["val_score"] < best_sel_score:
            best_sel_score = run_meta["val_score"]
            best_model = model
            best_meta = {"selected_lambda": float(lam), **run_meta}

    assert best_model is not None
    test_preds = predict_evkan(
        best_model,
        elem_ids[outer_te_idx],
        fracs[outer_te_idx],
        pad_mask[outer_te_idx],
        scaler,
    )
    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = get_peak_vram_mb(device)

    best_meta.update(
        {
            "elapsed_sec": round(elapsed_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "lambda_tuning": lambda_history,
        }
    )
    return best_model, scaler, test_preds, best_meta
