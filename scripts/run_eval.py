"""Phase 4 comprehensive evaluation runner: 3-seed EvKAN-Attn, ablations, ensemble, OOD, stress, plots."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.datasets import load_task_dataframe
from src.data.featurizers import compute_magpie_features, formulas_to_tensors
from src.data.splits import build_cv_splits
from src.eval.interpretability import export_kan_spline_curves, extract_attention_for_formulas
from src.eval.metrics import aggregate_fold_metrics, compute_regression_metrics
from src.eval.ood_and_stress import (
    build_leave_cluster_ood_split,
    build_leave_element_ood_split,
    evaluate_ood_experiment,
    run_stress_tests_for_task,
)
from src.eval.plotting import (
    plot_calibration_and_sparsification,
    plot_model_comparison,
    plot_ood_shifts,
    plot_stress_tests,
    plot_interpretability,
)
from src.eval.uncertainty import (
    compute_band_gap_slices,
    compute_calibration_curve,
    compute_sparsification_curve,
    compute_uncertainty_correlations,
    gaussian_nll_from_std,
    student_t_nll_from_params,
)
from src.models.ensemble import train_eval_deep_ensemble_fold
from src.train.seed import get_device, seed_everything
from src.train.trainer import load_evkan_checkpoint, save_evkan_checkpoint, train_eval_evkan_fold


def _eval_prediction_df(df_preds: pd.DataFrame, is_evidential: bool, task_name: str) -> dict[str, Any]:
    y_true = df_preds["y_true"].to_numpy(dtype=np.float64)
    y_pred = df_preds["y_pred"].to_numpy(dtype=np.float64)
    ale_std = df_preds["aleatoric_std"].to_numpy(dtype=np.float64)
    epi_std = df_preds["epistemic_std"].to_numpy(dtype=np.float64)
    tot_std = np.sqrt(ale_std**2 + epi_std**2)

    if is_evidential:
        nu = df_preds["nu"].to_numpy(dtype=np.float64)
        alpha = df_preds["alpha"].to_numpy(dtype=np.float64)
        beta_orig = df_preds["beta_orig"].to_numpy(dtype=np.float64)
        t_nll = float(np.mean(student_t_nll_from_params(y_true, y_pred, nu, alpha, beta_orig)))
        cal = compute_calibration_curve(y_true, y_pred, tot_std, nu=nu, alpha=alpha, beta_orig=beta_orig)
    else:
        nu = alpha = beta_orig = None
        t_nll = None
        cal = compute_calibration_curve(y_true, y_pred, tot_std)

    g_nll = float(np.mean(gaussian_nll_from_std(y_true, y_pred, tot_std)))
    sp_tot = compute_sparsification_curve(y_true, y_pred, tot_std)
    sp_epi = compute_sparsification_curve(y_true, y_pred, epi_std)
    corr = compute_uncertainty_correlations(np.abs(y_true - y_pred), ale_std, epi_std)

    out: dict[str, Any] = {
        "overall_metrics": compute_regression_metrics(y_true, y_pred),
        "student_t_nll": t_nll,
        "gaussian_nll": g_nll,
        "mean_aleatoric_std": float(np.mean(ale_std)),
        "mean_epistemic_std": float(np.mean(epi_std)),
        "mean_total_std": float(np.mean(tot_std)),
        "calibration": cal,
        "sparsification_total": sp_tot,
        "sparsification_epistemic": sp_epi,
        "uncertainty_error_correlation": corr,
    }
    if task_name == "matbench_expt_gap":
        out["band_gap_slices"] = compute_band_gap_slices(y_true, y_pred, ale_std, epi_std)
    return out


def run_main_3seed(cfg: dict[str, Any], root: Path, device: torch.device, resume: bool = True) -> dict[str, Any]:
    eval_dir = root / "results" / "eval"
    ckpt_dir = root / "results" / "checkpoints"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    out_json = eval_dir / "main_3seed_results.json"
    if resume and out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    seeds = [int(s) for s in cfg["seeds"]]
    val_fraction = float(cfg["val_fraction"])
    model_kwargs = dict(cfg["model"])
    model_kwargs["grid_range"] = tuple(model_kwargs["grid_range"])
    train_cfg = dict(cfg["training"])

    report: dict[str, Any] = {}
    for task_name in ("matbench_steels", "matbench_expt_gap"):
        df = load_task_dataframe(task_name)
        targets = df["target"].to_numpy(dtype=np.float64)
        elem_ids, fracs, pad_mask = formulas_to_tensors(
            df["atomic_numbers"].tolist(), df["fractions"].tolist()
        )
        splits = build_cv_splits(task_name, df, val_fraction=val_fraction, seed=seeds[0])

        selected_lambdas_by_fold: dict[int, float] = {}
        seed_summaries: list[dict[str, Any]] = []
        all_fold_metrics: list[dict[str, float]] = []
        all_pred_rows: list[dict[str, Any]] = []
        peak_vram_max = 0.0
        total_time = 0.0
        n_params = 0

        for s_idx, seed in enumerate(seeds):
            fold_metrics: list[dict[str, Any]] = []
            seed_rows: list[dict[str, Any]] = []

            for sp in splits:
                tune = s_idx == 0
                fixed_lam = selected_lambdas_by_fold.get(sp.fold, 0.01)
                model, scaler, preds, meta = train_eval_evkan_fold(
                    elem_ids=elem_ids,
                    fracs=fracs,
                    pad_mask=pad_mask,
                    targets=targets,
                    inner_tr_idx=sp.inner_train_idx,
                    inner_val_idx=sp.inner_val_idx,
                    outer_te_idx=sp.outer_test_idx,
                    model_kwargs=model_kwargs,
                    train_cfg=train_cfg,
                    task_name=task_name,
                    device=device,
                    seed=seed + sp.fold * 100,
                    tune_lambda=tune,
                    fixed_lambda=fixed_lam,
                )
                if tune:
                    selected_lambdas_by_fold[sp.fold] = float(meta["selected_lambda"])
                    save_evkan_checkpoint(
                        ckpt_dir / f"{task_name}_seed{seed}_fold{sp.fold}.pt",
                        model,
                        scaler,
                        model_kwargs,
                        meta,
                    )

                n_params = int(meta["n_params"])
                peak_vram_max = max(peak_vram_max, float(meta["peak_vram_mb"]))
                total_time += float(meta["elapsed_sec"])

                y_te = targets[sp.outer_test_idx]
                fm = compute_regression_metrics(y_te, preds["y_pred"])
                beta_orig = preds["beta_scaled"] * (scaler.std_**2)
                nll = float(
                    np.mean(
                        student_t_nll_from_params(
                            y_te, preds["y_pred"], preds["nu"], preds["alpha"], beta_orig
                        )
                    )
                )
                fold_row = {
                    "seed": seed,
                    "fold": sp.fold,
                    "selected_lambda": float(meta["selected_lambda"]),
                    "nll": nll,
                    **fm,
                }
                fold_metrics.append(fold_row)
                all_fold_metrics.append(fold_row)

                for pos, raw_i in enumerate(sp.outer_test_idx):
                    row = {
                        "task": task_name,
                        "seed": seed,
                        "fold": sp.fold,
                        "mbid": str(df.iloc[raw_i]["mbid"]),
                        "formula": str(df.iloc[raw_i]["formula"]),
                        "y_true": float(y_te[pos]),
                        "y_pred": float(preds["y_pred"][pos]),
                        "aleatoric_std": float(preds["aleatoric_std"][pos]),
                        "epistemic_std": float(preds["epistemic_std"][pos]),
                        "nu": float(preds["nu"][pos]),
                        "alpha": float(preds["alpha"][pos]),
                        "beta_orig": float(beta_orig[pos]),
                    }
                    seed_rows.append(row)
                    all_pred_rows.append(row)

                print(
                    f"[MAIN][{task_name}][seed={seed}][fold={sp.fold}] "
                    f"lam={meta['selected_lambda']} | MAE={fm['mae']:.4f} | "
                    f"R2={fm['r2']:.4f} | NLL={nll:.4f} | {meta['elapsed_sec']:.1f}s",
                    flush=True,
                )

            s_agg = aggregate_fold_metrics(fold_metrics, keys=("mae", "rmse", "r2", "nll"))
            seed_summaries.append({"seed": seed, "summary": s_agg, "per_fold": fold_metrics})

        # Seed-averaged predictions per compound across 3 seeds for UQ & band-gap slicing
        pred_df = pd.DataFrame(all_pred_rows)
        pred_df.to_csv(eval_dir / f"{task_name}_evkan_3seed_predictions.csv", index=False)

        seed0_df = pred_df[pred_df["seed"] == seeds[0]].reset_index(drop=True)
        seed_means = aggregate_fold_metrics(
            [
                {
                    "mae": s["summary"]["mae"]["mean"],
                    "rmse": s["summary"]["rmse"]["mean"],
                    "r2": s["summary"]["r2"]["mean"],
                    "nll": s["summary"]["nll"]["mean"],
                }
                for s in seed_summaries
            ],
            keys=("mae", "rmse", "r2", "nll"),
        )
        fold_level_summary = aggregate_fold_metrics(all_fold_metrics, keys=("mae", "rmse", "r2", "nll"))

        report[task_name] = {
            "n_params": n_params,
            "peak_vram_mb": round(peak_vram_max, 2),
            "total_elapsed_sec": round(total_time, 2),
            "selected_lambdas_by_fold": selected_lambdas_by_fold,
            "seed_summaries": seed_summaries,
            "seed_level_summary": seed_means,
            "fold_level_summary": fold_level_summary,
            "uq_diagnostics_seed0": _eval_prediction_df(seed0_df, is_evidential=True, task_name=task_name),
        }

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_ablations(
    cfg: dict[str, Any], root: Path, device: torch.device, resume: bool = True
) -> dict[str, Any]:
    eval_dir = root / "results" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / "ablations_results.json"
    if resume and out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    seed = int(cfg["seeds"][0])
    val_fraction = float(cfg["val_fraction"])
    base_kwargs = dict(cfg["model"])
    base_kwargs["grid_range"] = tuple(base_kwargs["grid_range"])
    train_cfg = dict(cfg["training"])
    ab_lams = list(train_cfg["ablation_lambda_grid"])

    ablation_defs = {
        "no_attention": {"use_attention": False},
        "mlp_instead_of_kan": {"use_kan": False},
        "no_evidential_mse": {"evidential": False, "head_mode": "mse"},
        "no_fraction_encoding": {"use_fraction_encoding": False},
    }

    report: dict[str, Any] = {}
    for task_name in ("matbench_steels", "matbench_expt_gap"):
        df = load_task_dataframe(task_name)
        targets = df["target"].to_numpy(dtype=np.float64)
        elem_ids, fracs, pad_mask = formulas_to_tensors(
            df["atomic_numbers"].tolist(), df["fractions"].tolist()
        )
        splits = build_cv_splits(task_name, df, val_fraction=val_fraction, seed=seed)

        task_abs: dict[str, Any] = {}
        for ab_name, overrides in ablation_defs.items():
            ab_cache = eval_dir / f"{task_name}_ablation_{ab_name}.json"
            if resume and ab_cache.exists():
                task_abs[ab_name] = json.loads(ab_cache.read_text(encoding="utf-8"))
                continue

            ab_kwargs = {**base_kwargs, **overrides}
            is_ev = bool(ab_kwargs.get("evidential", True))
            fold_metrics: list[dict[str, Any]] = []
            pred_rows: list[dict[str, Any]] = []
            peak_vram = 0.0
            elapsed = 0.0
            n_params = 0

            for sp in splits:
                _, scaler, preds, meta = train_eval_evkan_fold(
                    elem_ids=elem_ids,
                    fracs=fracs,
                    pad_mask=pad_mask,
                    targets=targets,
                    inner_tr_idx=sp.inner_train_idx,
                    inner_val_idx=sp.inner_val_idx,
                    outer_te_idx=sp.outer_test_idx,
                    model_kwargs=ab_kwargs,
                    train_cfg=train_cfg,
                    task_name=task_name,
                    device=device,
                    seed=seed + sp.fold * 100,
                    tune_lambda=is_ev,
                    lambda_grid_override=ab_lams,
                )
                n_params = int(meta["n_params"])
                peak_vram = max(peak_vram, float(meta["peak_vram_mb"]))
                elapsed += float(meta["elapsed_sec"])

                y_te = targets[sp.outer_test_idx]
                fm = compute_regression_metrics(y_te, preds["y_pred"])
                fold_metrics.append({"fold": sp.fold, "selected_lambda": meta["selected_lambda"], **fm})
                for pos, raw_i in enumerate(sp.outer_test_idx):
                    pred_rows.append(
                        {
                            "mbid": str(df.iloc[raw_i]["mbid"]),
                            "y_true": float(y_te[pos]),
                            "y_pred": float(preds["y_pred"][pos]),
                        }
                    )

            agg = aggregate_fold_metrics(fold_metrics)
            ab_res: dict[str, Any] = {
                "n_params": n_params,
                "peak_vram_mb": round(peak_vram, 2),
                "elapsed_sec": round(elapsed, 2),
                "summary": agg,
                "per_fold": fold_metrics,
            }
            if task_name == "matbench_expt_gap":
                pdf = pd.DataFrame(pred_rows)
                ab_res["band_gap_slices"] = compute_band_gap_slices(
                    pdf["y_true"].to_numpy(), pdf["y_pred"].to_numpy()
                )
            task_abs[ab_name] = ab_res
            ab_cache.write_text(json.dumps(ab_res, indent=2) + "\n", encoding="utf-8")
            print(
                f"[ABLATION][{task_name}][{ab_name}] params={n_params} | "
                f"MAE={agg['mae']['mean']:.4f}+/-{agg['mae']['std']:.4f} | "
                f"R2={agg['r2']['mean']:.4f}+/-{agg['r2']['std']:.4f} | {elapsed:.1f}s",
                flush=True,
            )

        report[task_name] = task_abs

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_ensemble(
    cfg: dict[str, Any], root: Path, device: torch.device, resume: bool = True
) -> dict[str, Any]:
    eval_dir = root / "results" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / "deep_ensemble_results.json"
    if resume and out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    seed = int(cfg["seeds"][0])
    val_fraction = float(cfg["val_fraction"])
    n_members = int(cfg["ensemble_members"])
    model_kwargs = dict(cfg["model"])
    model_kwargs["grid_range"] = tuple(model_kwargs["grid_range"])
    train_cfg = dict(cfg["training"])

    report: dict[str, Any] = {}
    for task_name in ("matbench_steels", "matbench_expt_gap"):
        df = load_task_dataframe(task_name)
        targets = df["target"].to_numpy(dtype=np.float64)
        elem_ids, fracs, pad_mask = formulas_to_tensors(
            df["atomic_numbers"].tolist(), df["fractions"].tolist()
        )
        splits = build_cv_splits(task_name, df, val_fraction=val_fraction, seed=seed)

        fold_metrics: list[dict[str, Any]] = []
        pred_rows: list[dict[str, Any]] = []
        peak_vram = 0.0
        elapsed = 0.0
        n_params_total = 0

        for sp in splits:
            _, _, preds, meta = train_eval_deep_ensemble_fold(
                elem_ids=elem_ids,
                fracs=fracs,
                pad_mask=pad_mask,
                targets=targets,
                inner_tr_idx=sp.inner_train_idx,
                inner_val_idx=sp.inner_val_idx,
                outer_te_idx=sp.outer_test_idx,
                model_kwargs=model_kwargs,
                train_cfg=train_cfg,
                task_name=task_name,
                device=device,
                seed=seed + sp.fold * 100,
                n_members=n_members,
            )
            n_params_total = int(meta["n_params_total"])
            peak_vram = max(peak_vram, float(meta["peak_vram_mb"]))
            elapsed += float(meta["elapsed_sec"])

            y_te = targets[sp.outer_test_idx]
            fm = compute_regression_metrics(y_te, preds["y_pred"])
            nll = float(np.mean(gaussian_nll_from_std(y_te, preds["y_pred"], preds["total_std"])))
            fold_metrics.append({"fold": sp.fold, "nll": nll, **fm})

            for pos, raw_i in enumerate(sp.outer_test_idx):
                pred_rows.append(
                    {
                        "task": task_name,
                        "fold": sp.fold,
                        "mbid": str(df.iloc[raw_i]["mbid"]),
                        "y_true": float(y_te[pos]),
                        "y_pred": float(preds["y_pred"][pos]),
                        "aleatoric_std": float(preds["aleatoric_std"][pos]),
                        "epistemic_std": float(preds["epistemic_std"][pos]),
                    }
                )
            print(
                f"[ENSEMBLE][{task_name}][fold={sp.fold}] MAE={fm['mae']:.4f} | "
                f"R2={fm['r2']:.4f} | NLL={nll:.4f} | {meta['elapsed_sec']:.1f}s",
                flush=True,
            )

        pred_df = pd.DataFrame(pred_rows)
        pred_df.to_csv(eval_dir / f"{task_name}_ensemble_predictions.csv", index=False)
        agg = aggregate_fold_metrics(fold_metrics, keys=("mae", "rmse", "r2", "nll"))
        report[task_name] = {
            "n_members": n_members,
            "n_params_total": n_params_total,
            "peak_vram_mb": round(peak_vram, 2),
            "elapsed_sec": round(elapsed, 2),
            "summary": agg,
            "per_fold": fold_metrics,
            "uq_diagnostics": _eval_prediction_df(pred_df, is_evidential=False, task_name=task_name),
        }

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_ood_and_stress(
    cfg: dict[str, Any],
    main_results: dict[str, Any],
    root: Path,
    device: torch.device,
    resume: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eval_dir = root / "results" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ood_json = eval_dir / "ood_results.json"
    stress_json = eval_dir / "stress_results.json"

    seed = int(cfg["seeds"][0])
    val_fraction = float(cfg["val_fraction"])
    model_kwargs = dict(cfg["model"])
    model_kwargs["grid_range"] = tuple(model_kwargs["grid_range"])
    train_cfg = dict(cfg["training"])
    n_members = int(cfg["ensemble_members"])

    if resume and ood_json.exists():
        ood_results = json.loads(ood_json.read_text(encoding="utf-8"))
    else:
        ood_results = []
        steels_df = load_task_dataframe("matbench_steels")
        steels_y = steels_df["target"].to_numpy(dtype=np.float64)
        s_ids, s_frac, s_mask = formulas_to_tensors(
            steels_df["atomic_numbers"].tolist(), steels_df["fractions"].tolist()
        )

        # 1. Steels: Leave-W-Out & Leave-Cluster-Out
        w_split = build_leave_element_ood_split(steels_df, {"W"}, seed=seed)
        ood_results.append(
            evaluate_ood_experiment(
                "Steels: Leave-W-Out",
                w_split, s_ids, s_frac, s_mask, steels_y,
                model_kwargs, train_cfg, "matbench_steels", device, seed, n_members,
            )
        )
        c_split, c_meta = build_leave_cluster_ood_split(steels_df, n_clusters=5, min_cluster_size=30, seed=seed)
        c_res = evaluate_ood_experiment(
            "Steels: Leave-Cluster-Out",
            c_split, s_ids, s_frac, s_mask, steels_y,
            model_kwargs, train_cfg, "matbench_steels", device, seed, n_members,
        )
        c_res["cluster_meta"] = c_meta
        ood_results.append(c_res)

        # 2. Expt gap: Leave-Te-Out & Leave-Halides-Out
        gap_df = load_task_dataframe("matbench_expt_gap")
        gap_y = gap_df["target"].to_numpy(dtype=np.float64)
        g_ids, g_frac, g_mask = formulas_to_tensors(
            gap_df["atomic_numbers"].tolist(), gap_df["fractions"].tolist()
        )
        te_split = build_leave_element_ood_split(gap_df, {"Te"}, seed=seed)
        ood_results.append(
            evaluate_ood_experiment(
                "Gap: Leave-Te-Out",
                te_split, g_ids, g_frac, g_mask, gap_y,
                model_kwargs, train_cfg, "matbench_expt_gap", device, seed, n_members,
            )
        )
        hal_split = build_leave_element_ood_split(gap_df, {"F", "Cl", "Br", "I"}, seed=seed)
        ood_results.append(
            evaluate_ood_experiment(
                "Gap: Leave-Halides-Out",
                hal_split, g_ids, g_frac, g_mask, gap_y,
                model_kwargs, train_cfg, "matbench_expt_gap", device, seed, n_members,
            )
        )
        ood_json.write_text(json.dumps(ood_results, indent=2) + "\n", encoding="utf-8")

    if resume and stress_json.exists():
        stress_results = json.loads(stress_json.read_text(encoding="utf-8"))
    else:
        stress_results = {}
        for task_name in ("matbench_steels", "matbench_expt_gap"):
            df = load_task_dataframe(task_name)
            targets = df["target"].to_numpy(dtype=np.float64)
            X_magpie, _ = compute_magpie_features(df, dataset_name=task_name, use_cache=True)
            elem_ids, fracs, pad_mask = formulas_to_tensors(
                df["atomic_numbers"].tolist(), df["fractions"].tolist()
            )
            sp0 = build_cv_splits(task_name, df, val_fraction=val_fraction, seed=seed)[0]
            lam = float(main_results[task_name]["selected_lambdas_by_fold"].get("0", main_results[task_name]["selected_lambdas_by_fold"].get(0, 0.01)))
            stress_results[task_name] = run_stress_tests_for_task(
                task_name=task_name,
                elem_ids=elem_ids,
                fracs=fracs,
                pad_mask=pad_mask,
                X_magpie=X_magpie,
                targets=targets,
                inner_tr_idx=sp0.inner_train_idx,
                inner_val_idx=sp0.inner_val_idx,
                outer_te_idx=sp0.outer_test_idx,
                model_kwargs=model_kwargs,
                train_cfg=train_cfg,
                fixed_lambda=lam,
                noise_levels=list(cfg["stress_tests"]["noise_levels"]),
                subsample_fractions=list(cfg["stress_tests"]["subsample_fractions"]),
                device=device,
                seed=seed,
            )
        stress_json.write_text(json.dumps(stress_results, indent=2) + "\n", encoding="utf-8")

    return ood_results, stress_results


def run_analyze(
    cfg: dict[str, Any],
    main_results: dict[str, Any],
    ablation_results: dict[str, Any],
    ensemble_results: dict[str, Any],
    ood_results: list[dict[str, Any]],
    stress_results: dict[str, Any],
    root: Path,
    device: torch.device,
) -> dict[str, Any]:
    eval_dir = root / "results" / "eval"
    fig_dir = root / "results" / "figures"
    ckpt_dir = root / "results" / "checkpoints"
    fig_dir.mkdir(parents=True, exist_ok=True)

    baselines_summary = json.loads(
        (root / "results" / "baselines" / "baselines_summary.json").read_text(encoding="utf-8")
    )
    seed0 = int(cfg["seeds"][0])

    # Load fold-0 checkpoints for interpretability exports
    steels_df = load_task_dataframe("matbench_steels")
    gap_df = load_task_dataframe("matbench_expt_gap")

    m_steels, sc_steels, _ = load_evkan_checkpoint(ckpt_dir / f"matbench_steels_seed{seed0}_fold0.pt", device=device)
    m_gap, sc_gap, _ = load_evkan_checkpoint(ckpt_dir / f"matbench_expt_gap_seed{seed0}_fold0.pt", device=device)

    attn_steels = extract_attention_for_formulas(
        m_steels, sc_steels, [str(steels_df.iloc[0]["formula"])], clip_nonneg=False
    )
    attn_gap = extract_attention_for_formulas(
        m_gap, sc_gap, ["Ag0.5Ge1Pb1.75S4", "CuInSe2"], clip_nonneg=True
    )
    splines_steels = export_kan_spline_curves(
        m_steels, "matbench_steels", top_k=6, out_path=eval_dir / "splines_steels.json"
    )
    splines_gap = export_kan_spline_curves(
        m_gap, "matbench_expt_gap", top_k=6, out_path=eval_dir / "splines_gap.json"
    )

    unified = {
        "config": cfg,
        "caveat": (
            "Meinert et al. (2023) demonstrate that Deep Evidential Regression's decomposition into "
            "aleatoric and epistemic uncertainty is a heuristic driven by loss regularization rather "
            "than exact Bayesian inference. Claims are restricted strictly to observed metrics."
        ),
        "tasks": {},
        "ood_experiments": [
            {k: v for k, v in item.items() if k != "raw_distributions"} for item in ood_results
        ],
        "stress_tests": stress_results,
        "interpretability": {
            "attention_examples": attn_steels + attn_gap,
            "splines_files": ["splines_steels.json", "splines_gap.json"],
        },
    }

    for task_name in ("matbench_steels", "matbench_expt_gap"):
        unified["tasks"][task_name] = {
            "evkan_attn_3seed": {
                k: v
                for k, v in main_results[task_name].items()
                if k != "uq_diagnostics_seed0"
            },
            "ablations": ablation_results[task_name],
            "deep_ensemble": {
                k: v for k, v in ensemble_results[task_name].items() if k != "uq_diagnostics"
            },
            "uq_metrics": {
                "evkan_attn": main_results[task_name]["uq_diagnostics_seed0"],
                "deep_ensemble": ensemble_results[task_name]["uq_diagnostics"],
            },
        }

    (eval_dir / "eval_summary.json").write_text(
        json.dumps(unified, indent=2) + "\n", encoding="utf-8"
    )

    # Generate all Matplotlib figures
    plot_model_comparison(unified, baselines_summary, fig_dir / "model_comparison.png")
    plot_calibration_and_sparsification(unified, fig_dir)
    plot_ood_shifts(ood_results, fig_dir / "ood_epistemic_shift.png")
    plot_stress_tests(stress_results, fig_dir / "stress_tests.png")
    plot_interpretability(attn_steels + attn_gap[:1], [splines_steels, splines_gap], fig_dir)

    return unified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("main", "ablations", "ensemble", "ood_stress", "analyze", "all"),
        default="all",
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs" / "phase4_eval.json").read_text(encoding="utf-8"))
    seed_everything(int(cfg["seeds"][0]))
    device = get_device(prefer_cuda=True)
    resume = not args.no_resume

    main_res = ab_res = ens_res = ood_res = stress_res = None
    if args.stage in ("main", "all"):
        main_res = run_main_3seed(cfg, root, device, resume=resume)
    if args.stage in ("ablations", "all"):
        ab_res = run_ablations(cfg, root, device, resume=resume)
    if args.stage in ("ensemble", "all"):
        ens_res = run_ensemble(cfg, root, device, resume=resume)
    if args.stage in ("ood_stress", "all"):
        if main_res is None:
            main_res = json.loads((root / "results" / "eval" / "main_3seed_results.json").read_text())
        ood_res, stress_res = run_ood_and_stress(cfg, main_res, root, device, resume=resume)
    if args.stage in ("analyze", "all"):
        eval_dir = root / "results" / "eval"
        if main_res is None:
            main_res = json.loads((eval_dir / "main_3seed_results.json").read_text())
        if ab_res is None:
            ab_res = json.loads((eval_dir / "ablations_results.json").read_text())
        if ens_res is None:
            ens_res = json.loads((eval_dir / "deep_ensemble_results.json").read_text())
        if ood_res is None:
            ood_res = json.loads((eval_dir / "ood_results.json").read_text())
        if stress_res is None:
            stress_res = json.loads((eval_dir / "stress_results.json").read_text())
        run_analyze(cfg, main_res, ab_res, ens_res, ood_res, stress_res, root, device)
        print("Phase 4 analysis and figures saved successfully.")


if __name__ == "__main__":
    main()
