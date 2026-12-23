"""Out-of-distribution splits and stress tests (label noise & subsampling)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.model_selection import ShuffleSplit

from src.eval.metrics import compute_regression_metrics
from src.eval.uncertainty import evaluate_ood_separation, gaussian_nll_from_std, student_t_nll_from_params
from src.models.baselines import fit_predict_magpie_xgb
from src.models.ensemble import predict_deep_ensemble, train_eval_deep_ensemble_fold
from src.train.seed import seed_everything
from src.train.trainer import predict_evkan, train_eval_evkan_fold


def build_leave_element_ood_split(
    df: pd.DataFrame,
    heldout_elements: set[str],
    seed: int = 42,
    id_test_fraction: float = 0.15,
    val_fraction: float = 0.15,
) -> dict[str, np.ndarray]:
    """Hold out all compounds containing any element in ``heldout_elements`` as OOD."""
    has_heldout = np.asarray(
        [bool(set(elems) & heldout_elements) for elems in df["elements"]],
        dtype=bool,
    )
    ood_idx = np.flatnonzero(has_heldout)
    id_idx = np.flatnonzero(~has_heldout)
    if len(ood_idx) < 10 or len(id_idx) < 50:
        raise ValueError(
            f"OOD split too small: id={len(id_idx)}, ood={len(ood_idx)} for {heldout_elements}"
        )

    sp1 = ShuffleSplit(n_splits=1, test_size=id_test_fraction, random_state=seed)
    rel_trval, rel_te = next(sp1.split(id_idx))
    id_trval = id_idx[rel_trval]
    id_test = np.sort(id_idx[rel_te])

    sp2 = ShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed + 1)
    rel_tr, rel_val = next(sp2.split(id_trval))
    inner_train = np.sort(id_trval[rel_tr])
    inner_val = np.sort(id_trval[rel_val])

    assert set(inner_train.tolist()).isdisjoint(set(inner_val.tolist()))
    assert set(inner_train.tolist()).isdisjoint(set(id_test.tolist()))
    assert set(inner_train.tolist()).isdisjoint(set(ood_idx.tolist()))
    assert set(id_test.tolist()).isdisjoint(set(ood_idx.tolist()))
    return {
        "inner_train": inner_train,
        "inner_val": inner_val,
        "id_test": id_test,
        "ood_test": np.sort(ood_idx),
    }


def build_leave_cluster_ood_split(
    df: pd.DataFrame,
    n_clusters: int = 5,
    min_cluster_size: int = 30,
    seed: int = 42,
    id_test_fraction: float = 0.15,
    val_fraction: float = 0.15,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Cluster normalized composition vectors with KMeans and hold out one cluster as OOD."""
    vocab = sorted({el for elems in df["elements"] for el in elems})
    idx_map = {el: j for j, el in enumerate(vocab)}
    X_comp = np.zeros((len(df), len(vocab)), dtype=np.float64)
    for i, pairs in enumerate(df["pairs"]):
        for el, fr in pairs:
            X_comp[i, idx_map[el]] = fr

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    labels = km.fit_predict(X_comp)
    counts = {int(c): int(np.sum(labels == c)) for c in range(n_clusters)}

    # Pick smallest cluster >= min_cluster_size so remaining ID data stays substantial
    eligible = [(c, cnt) for c, cnt in counts.items() if cnt >= min_cluster_size]
    if not eligible:
        eligible = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    heldout_cluster, heldout_cnt = min(eligible, key=lambda x: x[1])

    ood_idx = np.flatnonzero(labels == heldout_cluster)
    id_idx = np.flatnonzero(labels != heldout_cluster)

    sp1 = ShuffleSplit(n_splits=1, test_size=id_test_fraction, random_state=seed)
    rel_trval, rel_te = next(sp1.split(id_idx))
    id_trval = id_idx[rel_trval]
    id_test = np.sort(id_idx[rel_te])

    sp2 = ShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed + 1)
    rel_tr, rel_val = next(sp2.split(id_trval))
    inner_train = np.sort(id_trval[rel_tr])
    inner_val = np.sort(id_trval[rel_val])

    return (
        {
            "inner_train": inner_train,
            "inner_val": inner_val,
            "id_test": id_test,
            "ood_test": np.sort(ood_idx),
        },
        {
            "n_clusters": n_clusters,
            "cluster_counts": counts,
            "heldout_cluster": heldout_cluster,
            "heldout_count": heldout_cnt,
        },
    )


def evaluate_ood_experiment(
    name: str,
    split: dict[str, np.ndarray],
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    targets: np.ndarray,
    model_kwargs: dict[str, Any],
    train_cfg: dict[str, Any],
    task_name: str,
    device: torch.device,
    seed: int,
    n_ensemble_members: int = 5,
) -> dict[str, Any]:
    """Train EvKAN-Attn and Deep Ensemble on ID train/val and compare ID vs OOD UQ."""
    model, scaler, id_preds, ev_meta = train_eval_evkan_fold(
        elem_ids=elem_ids,
        fracs=fracs,
        pad_mask=pad_mask,
        targets=targets,
        inner_tr_idx=split["inner_train"],
        inner_val_idx=split["inner_val"],
        outer_te_idx=split["id_test"],
        model_kwargs=model_kwargs,
        train_cfg=train_cfg,
        task_name=task_name,
        device=device,
        seed=seed,
        tune_lambda=False,
        fixed_lambda=0.01,
    )
    ood_preds = predict_evkan(
        model,
        elem_ids[split["ood_test"]],
        fracs[split["ood_test"]],
        pad_mask[split["ood_test"]],
        scaler,
    )
    y_id = targets[split["id_test"]]
    y_ood = targets[split["ood_test"]]
    ev_sep = evaluate_ood_separation(
        id_epi_std=id_preds["epistemic_std"],
        ood_epi_std=ood_preds["epistemic_std"],
        id_ale_std=id_preds["aleatoric_std"],
        ood_ale_std=ood_preds["aleatoric_std"],
        id_abs_err=np.abs(y_id - id_preds["y_pred"]),
        ood_abs_err=np.abs(y_ood - ood_preds["y_pred"]),
    )

    members, ens_scaler, ens_id, ens_meta = train_eval_deep_ensemble_fold(
        elem_ids=elem_ids,
        fracs=fracs,
        pad_mask=pad_mask,
        targets=targets,
        inner_tr_idx=split["inner_train"],
        inner_val_idx=split["inner_val"],
        outer_te_idx=split["id_test"],
        model_kwargs=model_kwargs,
        train_cfg=train_cfg,
        task_name=task_name,
        device=device,
        seed=seed,
        n_members=n_ensemble_members,
    )
    ens_ood = predict_deep_ensemble(
        members,
        elem_ids[split["ood_test"]],
        fracs[split["ood_test"]],
        pad_mask[split["ood_test"]],
        ens_scaler,
    )
    ens_sep = evaluate_ood_separation(
        id_epi_std=ens_id["epistemic_std"],
        ood_epi_std=ens_ood["epistemic_std"],
        id_ale_std=ens_id["aleatoric_std"],
        ood_ale_std=ens_ood["aleatoric_std"],
        id_abs_err=np.abs(y_id - ens_id["y_pred"]),
        ood_abs_err=np.abs(y_ood - ens_ood["y_pred"]),
    )

    return {
        "split_name": name,
        "evkan_attn": {
            "id_metrics": compute_regression_metrics(y_id, id_preds["y_pred"]),
            "ood_metrics": compute_regression_metrics(y_ood, ood_preds["y_pred"]),
            "separation": ev_sep,
            "selected_lambda": ev_meta["selected_lambda"],
        },
        "deep_ensemble": {
            "id_metrics": compute_regression_metrics(y_id, ens_id["y_pred"]),
            "ood_metrics": compute_regression_metrics(y_ood, ens_ood["y_pred"]),
            "separation": ens_sep,
        },
        "raw_distributions": {
            "evkan_id_epi": id_preds["epistemic_std"].tolist(),
            "evkan_ood_epi": ood_preds["epistemic_std"].tolist(),
            "evkan_id_ale": id_preds["aleatoric_std"].tolist(),
            "evkan_ood_ale": ood_preds["aleatoric_std"].tolist(),
            "ens_id_epi": ens_id["epistemic_std"].tolist(),
            "ens_ood_epi": ens_ood["epistemic_std"].tolist(),
        },
    }


def run_stress_tests_for_task(
    task_name: str,
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    X_magpie: np.ndarray,
    targets: np.ndarray,
    inner_tr_idx: np.ndarray,
    inner_val_idx: np.ndarray,
    outer_te_idx: np.ndarray,
    model_kwargs: dict[str, Any],
    train_cfg: dict[str, Any],
    fixed_lambda: float,
    noise_levels: list[float],
    subsample_fractions: list[float],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Run label-noise injection and training-set subsampling stress tests on fold 0."""
    y_test = targets[outer_te_idx]
    train_std = float(np.std(targets[inner_tr_idx]))

    noise_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for eta in noise_levels:
        y_noisy = targets.copy()
        if eta > 0.0:
            noise_scale = float(eta) * train_std
            y_noisy[inner_tr_idx] += rng.normal(0.0, noise_scale, size=len(inner_tr_idx))
            y_noisy[inner_val_idx] += rng.normal(0.0, noise_scale, size=len(inner_val_idx))

        _, scaler, preds, _ = train_eval_evkan_fold(
            elem_ids=elem_ids,
            fracs=fracs,
            pad_mask=pad_mask,
            targets=y_noisy,
            inner_tr_idx=inner_tr_idx,
            inner_val_idx=inner_val_idx,
            outer_te_idx=outer_te_idx,
            model_kwargs=model_kwargs,
            train_cfg=train_cfg,
            task_name=task_name,
            device=device,
            seed=seed,
            tune_lambda=False,
            fixed_lambda=fixed_lambda,
        )
        ev_metrics = compute_regression_metrics(y_test, preds["y_pred"])
        beta_orig = preds["beta_scaled"] * (scaler.std_**2)
        ev_nll = float(
            np.mean(
                student_t_nll_from_params(
                    y_test, preds["y_pred"], preds["nu"], preds["alpha"], beta_orig
                )
            )
        )

        xgb_pred, _ = fit_predict_magpie_xgb(
            X_magpie[inner_tr_idx],
            y_noisy[inner_tr_idx],
            X_magpie[inner_val_idx],
            y_noisy[inner_val_idx],
            X_magpie[outer_te_idx],
            seed=seed,
        )
        xgb_metrics = compute_regression_metrics(y_test, xgb_pred)

        noise_rows.append(
            {
                "noise_fraction_std": float(eta),
                "noise_abs_std": float(eta * train_std),
                "evkan_mae": ev_metrics["mae"],
                "evkan_rmse": ev_metrics["rmse"],
                "evkan_r2": ev_metrics["r2"],
                "evkan_nll": ev_nll,
                "mean_aleatoric_std": float(np.mean(preds["aleatoric_std"])),
                "mean_epistemic_std": float(np.mean(preds["epistemic_std"])),
                "xgb_mae": xgb_metrics["mae"],
                "xgb_rmse": xgb_metrics["rmse"],
            }
        )

    # Subsampling: nested subsets of inner_train
    seed_everything(seed)
    perm_tr = rng.permutation(inner_tr_idx)
    subsample_rows: list[dict[str, Any]] = []
    for frac in subsample_fractions:
        n_sub = max(16, int(round(float(frac) * len(inner_tr_idx))))
        sub_tr = np.sort(perm_tr[:n_sub])

        _, scaler, preds, _ = train_eval_evkan_fold(
            elem_ids=elem_ids,
            fracs=fracs,
            pad_mask=pad_mask,
            targets=targets,
            inner_tr_idx=sub_tr,
            inner_val_idx=inner_val_idx,
            outer_te_idx=outer_te_idx,
            model_kwargs=model_kwargs,
            train_cfg=train_cfg,
            task_name=task_name,
            device=device,
            seed=seed,
            tune_lambda=False,
            fixed_lambda=fixed_lambda,
        )
        ev_metrics = compute_regression_metrics(y_test, preds["y_pred"])
        beta_orig = preds["beta_scaled"] * (scaler.std_**2)
        ev_nll = float(
            np.mean(
                student_t_nll_from_params(
                    y_test, preds["y_pred"], preds["nu"], preds["alpha"], beta_orig
                )
            )
        )

        xgb_pred, _ = fit_predict_magpie_xgb(
            X_magpie[sub_tr],
            targets[sub_tr],
            X_magpie[inner_val_idx],
            targets[inner_val_idx],
            X_magpie[outer_te_idx],
            seed=seed,
        )
        xgb_metrics = compute_regression_metrics(y_test, xgb_pred)

        subsample_rows.append(
            {
                "train_fraction": float(frac),
                "n_train": int(n_sub),
                "evkan_mae": ev_metrics["mae"],
                "evkan_rmse": ev_metrics["rmse"],
                "evkan_r2": ev_metrics["r2"],
                "evkan_nll": ev_nll,
                "mean_aleatoric_std": float(np.mean(preds["aleatoric_std"])),
                "mean_epistemic_std": float(np.mean(preds["epistemic_std"])),
                "xgb_mae": xgb_metrics["mae"],
                "xgb_rmse": xgb_metrics["rmse"],
            }
        )

    return {
        "label_noise": noise_rows,
        "subsampling": subsample_rows,
    }
