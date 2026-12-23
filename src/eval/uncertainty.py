"""Uncertainty evaluation metrics: NLL, calibration, sparsification, correlations, OOD, slices."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.eval.metrics import compute_regression_metrics


def student_t_nll_from_params(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nu: np.ndarray,
    alpha: np.ndarray,
    beta_orig: np.ndarray,
) -> np.ndarray:
    """Compute per-sample Student-t NLL directly in original target units."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    nu_a = np.asarray(nu, dtype=np.float64)
    alpha_a = np.asarray(alpha, dtype=np.float64)
    beta_a = np.asarray(beta_orig, dtype=np.float64)
    df = 2.0 * alpha_a
    scale = np.sqrt(beta_a * (1.0 + nu_a) / (nu_a * alpha_a))
    return -stats.t.logpdf(yt, df=df, loc=yp, scale=scale)


def gaussian_nll_from_std(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    total_std: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute per-sample Gaussian NLL in original target units."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sig = np.clip(np.asarray(total_std, dtype=np.float64), a_min=eps, a_max=None)
    return 0.5 * np.log(2.0 * math.pi * (sig**2)) + 0.5 * ((yt - yp) / sig) ** 2


def compute_calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    total_std: np.ndarray,
    levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    nu: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
    beta_orig: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute empirical vs expected central interval coverage and RMS calibration error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sig = np.clip(np.asarray(total_std, dtype=np.float64), a_min=1e-8, a_max=None)
    abs_err = np.abs(yt - yp)

    gaussian_obs: list[float] = []
    student_obs: list[float] = []
    use_t = nu is not None and alpha is not None and beta_orig is not None
    if use_t:
        df = 2.0 * np.asarray(alpha, dtype=np.float64)
        t_scale = np.sqrt(
            np.asarray(beta_orig, dtype=np.float64)
            * (1.0 + np.asarray(nu, dtype=np.float64))
            / (np.asarray(nu, dtype=np.float64) * np.asarray(alpha, dtype=np.float64))
        )

    for p in levels:
        z = float(stats.norm.ppf(0.5 + p / 2.0))
        gaussian_obs.append(float(np.mean(abs_err <= z * sig)))
        if use_t:
            q_t = stats.t.ppf(0.5 + p / 2.0, df=df)
            student_obs.append(float(np.mean(abs_err <= q_t * t_scale)))

    lvl_arr = np.asarray(levels, dtype=np.float64)
    g_arr = np.asarray(gaussian_obs, dtype=np.float64)
    g_rmsce = float(np.sqrt(np.mean((g_arr - lvl_arr) ** 2)))
    g_ece = float(np.mean(np.abs(g_arr - lvl_arr)))

    res: dict[str, Any] = {
        "levels": list(levels),
        "gaussian_observed": gaussian_obs,
        "gaussian_rmsce": g_rmsce,
        "gaussian_ece": g_ece,
        "coverage_95_gaussian": gaussian_obs[-1],
        "mean_pi95_width_gaussian": float(2.0 * stats.norm.ppf(0.975) * np.mean(sig)),
    }
    if use_t:
        t_arr = np.asarray(student_obs, dtype=np.float64)
        res.update(
            {
                "student_t_observed": student_obs,
                "student_t_rmsce": float(np.sqrt(np.mean((t_arr - lvl_arr) ** 2))),
                "student_t_ece": float(np.mean(np.abs(t_arr - lvl_arr))),
                "coverage_95_student_t": student_obs[-1],
            }
        )
    return res


def compute_sparsification_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    fractions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute sparsification MAE curve, oracle curve, and AUSE."""
    if fractions is None:
        fractions = np.linspace(0.0, 0.9, 19)

    abs_err = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
    unc = np.asarray(uncertainty, dtype=np.float64)
    n = len(abs_err)

    order_unc = np.argsort(-unc, kind="mergesort")
    order_oracle = np.argsort(-abs_err, kind="mergesort")

    model_mae: list[float] = []
    oracle_mae: list[float] = []
    for f in fractions:
        drop = int(round(float(f) * n))
        keep = max(1, n - drop)
        model_mae.append(float(np.mean(abs_err[order_unc[-keep:]])))
        oracle_mae.append(float(np.mean(abs_err[order_oracle[-keep:]])))

    m_arr = np.asarray(model_mae, dtype=np.float64)
    o_arr = np.asarray(oracle_mae, dtype=np.float64)
    base_mae = float(np.mean(abs_err))
    ause_abs = float(np.trapezoid(m_arr - o_arr, fractions))
    ause_norm = float(ause_abs / max(base_mae, 1e-12))

    return {
        "rejected_fractions": [round(float(x), 4) for x in fractions],
        "model_mae": model_mae,
        "oracle_mae": oracle_mae,
        "random_mae": [base_mae for _ in fractions],
        "ause_abs": ause_abs,
        "ause_norm": ause_norm,
    }


def compute_uncertainty_correlations(
    abs_err: np.ndarray,
    ale_std: np.ndarray,
    epi_std: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute Pearson and Spearman correlation of uncertainties with |y - y_hat|."""
    err = np.asarray(abs_err, dtype=np.float64)
    ale = np.asarray(ale_std, dtype=np.float64)
    epi = np.asarray(epi_std, dtype=np.float64)
    tot = np.sqrt(ale**2 + epi**2)

    out: dict[str, dict[str, float]] = {}
    for name, arr in (("total_std", tot), ("aleatoric_std", ale), ("epistemic_std", epi)):
        if np.std(arr) < 1e-12 or np.std(err) < 1e-12:
            pr, pp, sr, sp = 0.0, 1.0, 0.0, 1.0
        else:
            p_res = stats.pearsonr(err, arr)
            s_res = stats.spearmanr(err, arr)
            pr, pp = float(p_res.statistic), float(p_res.pvalue)
            sr, sp = float(s_res.statistic), float(s_res.pvalue)
        out[name] = {
            "pearson_r": pr,
            "pearson_p": pp,
            "spearman_rho": sr,
            "spearman_p": sp,
        }
    return out


def compute_band_gap_slices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ale_std: np.ndarray | None = None,
    epi_std: np.ndarray | None = None,
) -> dict[str, Any]:
    """Report raw & non-negative clipped band gap metrics, split by metals (0) vs non-metals (>0)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp_raw = np.asarray(y_pred, dtype=np.float64)
    yp_clip = np.clip(yp_raw, a_min=0.0, a_max=None)

    metal_mask = yt == 0.0
    nonmetal_mask = yt > 0.0

    def _slice_stats(mask: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
        res = compute_regression_metrics(yt[mask], preds[mask]) if mask.sum() > 1 else {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
        # For constant all-zero y_true on metals, r2_score is 0.0 or undefined
        if np.allclose(yt[mask], 0.0):
            res["r2"] = None
            res["mae"] = float(np.mean(np.abs(preds[mask] - yt[mask])))
            res["rmse"] = float(np.sqrt(np.mean((preds[mask] - yt[mask]) ** 2)))
        res["n"] = int(mask.sum())
        if ale_std is not None and epi_std is not None:
            res["mean_ale_std"] = float(np.mean(ale_std[mask]))
            res["mean_epi_std"] = float(np.mean(epi_std[mask]))
        return res

    return {
        "overall_raw": compute_regression_metrics(yt, yp_raw),
        "overall_nonneg_clipped": compute_regression_metrics(yt, yp_clip),
        "metals_zero_gap": _slice_stats(metal_mask, yp_clip),
        "non_metals_positive_gap": _slice_stats(nonmetal_mask, yp_clip),
        "fraction_negative_raw_preds": float(np.mean(yp_raw < 0.0)),
    }


def evaluate_ood_separation(
    id_epi_std: np.ndarray,
    ood_epi_std: np.ndarray,
    id_ale_std: np.ndarray,
    ood_ale_std: np.ndarray,
    id_abs_err: np.ndarray,
    ood_abs_err: np.ndarray,
) -> dict[str, Any]:
    """Quantify whether epistemic (and aleatoric) uncertainty rises on OOD vs ID samples."""
    id_e = np.asarray(id_epi_std, dtype=np.float64)
    ood_e = np.asarray(ood_epi_std, dtype=np.float64)
    id_a = np.asarray(id_ale_std, dtype=np.float64)
    ood_a = np.asarray(ood_ale_std, dtype=np.float64)

    labels = np.concatenate([np.zeros(len(id_e), dtype=int), np.ones(len(ood_e), dtype=int)])
    auroc_epi = float(roc_auc_score(labels, np.concatenate([id_e, ood_e])))
    auroc_ale = float(roc_auc_score(labels, np.concatenate([id_a, ood_a])))

    mw_epi = stats.mannwhitneyu(ood_e, id_e, alternative="greater")
    mw_ale = stats.mannwhitneyu(ood_a, id_a, alternative="greater")

    return {
        "n_id": int(len(id_e)),
        "n_ood": int(len(ood_e)),
        "id_mae": float(np.mean(id_abs_err)),
        "ood_mae": float(np.mean(ood_abs_err)),
        "id_epi_mean": float(np.mean(id_e)),
        "id_epi_median": float(np.median(id_e)),
        "ood_epi_mean": float(np.mean(ood_e)),
        "ood_epi_median": float(np.median(ood_e)),
        "epi_ratio_mean": float(np.mean(ood_e) / max(np.mean(id_e), 1e-12)),
        "epi_auroc": auroc_epi,
        "epi_mannwhitney_p_greater": float(mw_epi.pvalue),
        "id_ale_mean": float(np.mean(id_a)),
        "ood_ale_mean": float(np.mean(ood_a)),
        "ale_ratio_mean": float(np.mean(ood_a) / max(np.mean(id_a), 1e-12)),
        "ale_auroc": auroc_ale,
        "ale_mannwhitney_p_greater": float(mw_ale.pvalue),
    }
