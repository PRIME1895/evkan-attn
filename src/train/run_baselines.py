"""Run all Phase 2 baseline models across the 5 official Matbench folds."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.datasets import TASK_SPECS, load_task_dataframe
from src.data.featurizers import compute_magpie_features, formulas_to_tensors
from src.data.splits import build_cv_splits
from src.eval.metrics import aggregate_fold_metrics, compute_regression_metrics
from src.models.baselines import (
    fit_predict_dummy,
    fit_predict_magpie_rf,
    fit_predict_magpie_xgb,
    train_eval_crabnet_fold,
    train_eval_ewkan_style_fold,
)
from src.train.seed import get_device, get_peak_vram_mb, reset_peak_vram, seed_everything


def run_baselines_for_task(
    task_name: str,
    cfg: dict[str, Any],
    out_dir: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Evaluate all 5 baselines across the 5 official outer folds of one Matbench task."""
    seed = int(cfg["seed"])
    val_fraction = float(cfg["val_fraction"])
    device = get_device(prefer_cuda=True)

    df = load_task_dataframe(task_name)
    splits = build_cv_splits(task_name, df, val_fraction=val_fraction, seed=seed)
    targets = df["target"].to_numpy(dtype=np.float64)

    X_magpie, _ = compute_magpie_features(df, dataset_name=task_name, use_cache=True)
    elem_ids, fracs, pad_mask = formulas_to_tensors(
        df["atomic_numbers"].tolist(), df["fractions"].tolist()
    )

    model_keys = ("dummy_mean", "magpie_rf", "magpie_xgb", "crabnet_reimpl", "ewkan_style")
    task_results: dict[str, Any] = {
        "task": task_name,
        "unit": TASK_SPECS[task_name]["unit"],
        "n_samples": int(len(df)),
        "device": str(device),
        "models": {},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    all_pred_rows: list[dict[str, Any]] = []

    for model_key in model_keys:
        model_cfg = cfg["models"][model_key]
        cache_json = out_dir / f"{task_name}_{model_key}.json"
        cache_csv = out_dir / f"{task_name}_{model_key}_predictions.csv"

        if resume and cache_json.exists() and cache_csv.exists():
            cached_res = json.loads(cache_json.read_text(encoding="utf-8"))
            task_results["models"][model_key] = cached_res
            all_pred_rows.extend(pd.read_csv(cache_csv).to_dict("records"))
            s = cached_res["summary"]
            print(
                f"[{task_name}] {model_key:15s} (cached) | "
                f"MAE={s['mae']['mean']:.4f}+/-{s['mae']['std']:.4f} | "
                f"RMSE={s['rmse']['mean']:.4f}+/-{s['rmse']['std']:.4f} | "
                f"R2={s['r2']['mean']:.4f}+/-{s['r2']['std']:.4f}"
            )
            continue

        fold_metrics: list[dict[str, Any]] = []
        fold_meta: list[dict[str, Any]] = []
        model_pred_rows: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        reset_peak_vram(device)

        for sp in splits:
            fold_t0 = time.perf_counter()
            fold_seed = seed + sp.fold * 100
            seed_everything(fold_seed)

            y_outer_tr = targets[sp.outer_train_idx]
            y_outer_te = targets[sp.outer_test_idx]
            y_inner_tr = targets[sp.inner_train_idx]
            y_inner_val = targets[sp.inner_val_idx]

            meta: dict[str, Any] = {}
            if model_key == "dummy_mean":
                pred_te = fit_predict_dummy(y_outer_tr, len(y_outer_te))
            elif model_key == "magpie_rf":
                pred_te, meta = fit_predict_magpie_rf(
                    X_magpie[sp.inner_train_idx],
                    y_inner_tr,
                    X_magpie[sp.inner_val_idx],
                    y_inner_val,
                    X_magpie[sp.outer_train_idx],
                    y_outer_tr,
                    X_magpie[sp.outer_test_idx],
                    seed=fold_seed,
                    n_estimators=int(model_cfg["n_estimators"]),
                    max_features_grid=tuple(model_cfg["max_features_grid"]),
                    min_samples_leaf_grid=tuple(model_cfg["min_samples_leaf_grid"]),
                )
            elif model_key == "magpie_xgb":
                pred_te, meta = fit_predict_magpie_xgb(
                    X_magpie[sp.inner_train_idx],
                    y_inner_tr,
                    X_magpie[sp.inner_val_idx],
                    y_inner_val,
                    X_magpie[sp.outer_test_idx],
                    seed=fold_seed,
                    n_estimators=int(model_cfg["n_estimators"]),
                    learning_rate=float(model_cfg["learning_rate"]),
                    max_depth_grid=tuple(model_cfg["max_depth_grid"]),
                    subsample=float(model_cfg["subsample"]),
                    colsample_bytree=float(model_cfg["colsample_bytree"]),
                    early_stopping_rounds=int(model_cfg["early_stopping_rounds"]),
                )
            elif model_key == "crabnet_reimpl":
                pred_te, meta = train_eval_crabnet_fold(
                    elem_ids,
                    fracs,
                    pad_mask,
                    targets,
                    sp.inner_train_idx,
                    sp.inner_val_idx,
                    sp.outer_test_idx,
                    device=device,
                    seed=fold_seed,
                    cfg=model_cfg,
                    max_epochs=int(model_cfg["epochs_by_task"][task_name]),
                    batch_size=int(model_cfg["batch_size_by_task"][task_name]),
                )
            elif model_key == "ewkan_style":
                pred_te, meta = train_eval_ewkan_style_fold(
                    elem_ids,
                    fracs,
                    pad_mask,
                    targets,
                    sp.inner_train_idx,
                    sp.inner_val_idx,
                    sp.outer_test_idx,
                    device=device,
                    seed=fold_seed,
                    cfg=model_cfg,
                    max_epochs=int(model_cfg["epochs_by_task"][task_name]),
                    batch_size=int(model_cfg["batch_size_by_task"][task_name]),
                )
            else:
                raise ValueError(f"Unknown model key {model_key}")

            metrics = compute_regression_metrics(y_outer_te, pred_te)
            fold_metrics.append({"fold": sp.fold, **metrics})
            fold_meta.append({"fold": sp.fold, **meta})

            for idx_pos, raw_idx in enumerate(sp.outer_test_idx):
                model_pred_rows.append(
                    {
                        "task": task_name,
                        "model": model_key,
                        "fold": sp.fold,
                        "mbid": str(df.iloc[raw_idx]["mbid"]),
                        "formula": str(df.iloc[raw_idx]["formula"]),
                        "y_true": float(y_outer_te[idx_pos]),
                        "y_pred": float(pred_te[idx_pos]),
                    }
                )

            print(
                f"  [{task_name}][{model_key}] fold {sp.fold}: "
                f"MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f} "
                f"({time.perf_counter() - fold_t0:.1f}s)",
                flush=True,
            )

        elapsed_sec = time.perf_counter() - t0
        peak_vram_mb = (
            get_peak_vram_mb(device) if model_key in ("crabnet_reimpl", "ewkan_style") else 0.0
        )
        summary = aggregate_fold_metrics(fold_metrics)

        model_result = {
            "label": model_cfg["label"],
            "summary": summary,
            "per_fold": fold_metrics,
            "fold_meta": fold_meta,
            "elapsed_sec": round(elapsed_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
        }
        task_results["models"][model_key] = model_result
        cache_json.write_text(json.dumps(model_result, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame(model_pred_rows).to_csv(cache_csv, index=False)
        all_pred_rows.extend(model_pred_rows)

        print(
            f"[{task_name}] {model_key:15s} | "
            f"MAE={summary['mae']['mean']:.4f}+/-{summary['mae']['std']:.4f} | "
            f"RMSE={summary['rmse']['mean']:.4f}+/-{summary['rmse']['std']:.4f} | "
            f"R2={summary['r2']['mean']:.4f}+/-{summary['r2']['std']:.4f} | "
            f"time={elapsed_sec:.1f}s | vram={peak_vram_mb:.1f} MiB",
            flush=True,
        )

    pd.DataFrame(all_pred_rows).to_csv(out_dir / f"{task_name}_predictions.csv", index=False)
    return task_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-resume", action="store_true", help="Recompute all models even if cached")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    cfg_path = root / "configs" / "phase2_baselines.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = root / "results" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_report: dict[str, Any] = {"config": cfg, "tasks": {}}
    for task_name in ("matbench_steels", "matbench_expt_gap"):
        full_report["tasks"][task_name] = run_baselines_for_task(
            task_name, cfg, out_dir, resume=not args.no_resume
        )

    report_path = out_dir / "baselines_summary.json"
    report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved baseline summary to {report_path}")


if __name__ == "__main__":
    main()
