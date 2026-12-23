"""Heteroscedastic Deep Ensemble baseline reusing the EvKANAttn backbone."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from src.data.scalers import TargetScaler
from src.models.baselines import count_trainable_parameters
from src.models.evkan_attn import EvKANAttn
from src.train.seed import get_peak_vram_mb, reset_peak_vram
from src.train.trainer import _train_single_run, predict_evkan


def train_eval_deep_ensemble_fold(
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
    n_members: int = 5,
) -> tuple[list[EvKANAttn], TargetScaler, dict[str, np.ndarray], dict[str, Any]]:
    """Train an M-member Gaussian heteroscedastic deep ensemble on identical splits."""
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

    ens_kwargs = dict(model_kwargs)
    ens_kwargs["head_mode"] = "gaussian"
    ens_kwargs["evidential"] = False

    max_epochs = int(train_cfg["epochs_by_task"][task_name])
    batch_size = int(train_cfg["batch_size_by_task"][task_name])
    min_epochs = int(train_cfg.get("min_epochs", 15))

    members: list[EvKANAttn] = []
    member_preds: list[np.ndarray] = []
    member_ale_vars: list[np.ndarray] = []
    best_epochs: list[int] = []

    for m in range(n_members):
        model, run_meta = _train_single_run(
            model_kwargs=ens_kwargs,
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
            seed=seed + 1000 * m,
            reg_weight=0.0,
            kan_reg_weight=float(train_cfg["kan_reg_weight"]),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            grad_clip=float(train_cfg["grad_clip"]),
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=int(train_cfg["patience"]),
            head_mode="gaussian",
            min_epochs=min_epochs,
        )
        pred_m = predict_evkan(
            model, elem_ids[outer_te_idx], fracs[outer_te_idx], pad_mask[outer_te_idx], scaler
        )
        members.append(model)
        member_preds.append(pred_m["y_pred"])
        member_ale_vars.append(pred_m["aleatoric_var"])
        best_epochs.append(int(run_meta["best_epoch"]))

    agg = aggregate_ensemble_predictions(member_preds, member_ale_vars)
    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = get_peak_vram_mb(device)

    meta = {
        "n_members": n_members,
        "n_params_per_member": count_trainable_parameters(members[0]),
        "n_params_total": n_members * count_trainable_parameters(members[0]),
        "best_epochs": best_epochs,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
    return members, scaler, agg, meta


def aggregate_ensemble_predictions(
    member_means: list[np.ndarray],
    member_ale_vars: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Lakshminarayanan et al. (2017) mixture decomposition into aleatoric and epistemic variance."""
    means = np.stack(member_means, axis=0)
    ale_vars = np.stack(member_ale_vars, axis=0)
    ens_mean = np.mean(means, axis=0)
    ale_var = np.mean(ale_vars, axis=0)
    epi_var = np.var(means, axis=0, ddof=0)
    tot_var = ale_var + epi_var
    return {
        "y_pred": ens_mean,
        "aleatoric_var": ale_var,
        "epistemic_var": epi_var,
        "total_var": tot_var,
        "aleatoric_std": np.sqrt(np.clip(ale_var, a_min=0.0, a_max=None)),
        "epistemic_std": np.sqrt(np.clip(epi_var, a_min=0.0, a_max=None)),
        "total_std": np.sqrt(np.clip(tot_var, a_min=0.0, a_max=None)),
    }


def predict_deep_ensemble(
    members: list[EvKANAttn],
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    scaler: TargetScaler,
) -> dict[str, np.ndarray]:
    """Run inference across all ensemble members and aggregate moments."""
    means, ale_vars = [], []
    for model in members:
        p = predict_evkan(model, elem_ids, fracs, pad_mask, scaler)
        means.append(p["y_pred"])
        ale_vars.append(p["aleatoric_var"])
    return aggregate_ensemble_predictions(means, ale_vars)
