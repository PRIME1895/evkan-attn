"""Profile Phase 3 EvKAN-Attn parameter count, peak CUDA VRAM, and fold-0 training time."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.datasets import load_task_dataframe
from src.data.featurizers import formulas_to_tensors
from src.data.splits import build_cv_splits
from src.eval.metrics import compute_regression_metrics
from src.train.seed import get_device, seed_everything
from src.train.trainer import train_eval_evkan_fold


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs" / "phase3_evkan_attn.json").read_text(encoding="utf-8"))

    seed = int(cfg["seed"])
    val_fraction = float(cfg["val_fraction"])
    model_kwargs = dict(cfg["model"])
    model_kwargs["grid_range"] = tuple(model_kwargs["grid_range"])
    train_cfg = dict(cfg["training"])

    seed_everything(seed)
    device = get_device(prefer_cuda=True)

    report: dict[str, Any] = {
        "config": cfg,
        "device": str(device),
        "fold_0_profiles": {},
    }

    for task_name in ("matbench_steels", "matbench_expt_gap"):
        df = load_task_dataframe(task_name)
        sp = build_cv_splits(task_name, df, val_fraction=val_fraction, seed=seed)[0]
        targets = df["target"].to_numpy(dtype=np.float64)
        elem_ids, fracs, pad_mask = formulas_to_tensors(
            df["atomic_numbers"].tolist(), df["fractions"].tolist()
        )

        _, _, preds, meta = train_eval_evkan_fold(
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
            seed=seed,
            tune_lambda=True,
        )
        fold_metrics = compute_regression_metrics(targets[sp.outer_test_idx], preds["y_pred"])
        report["fold_0_profiles"][task_name] = {
            "n_params": meta["n_params"],
            "selected_lambda": meta["selected_lambda"],
            "best_epoch": meta["best_epoch"],
            "peak_vram_mb": meta["peak_vram_mb"],
            "elapsed_sec": meta["elapsed_sec"],
            "val_mae": round(meta["val_mae"], 4),
            "val_nll": round(meta["val_nll"], 4),
            "fold_0_test_metrics": fold_metrics,
            "mean_aleatoric_std": float(np.mean(preds["aleatoric_std"])),
            "mean_epistemic_std": float(np.mean(preds["epistemic_std"])),
            "lambda_tuning": meta["lambda_tuning"],
        }
        print(
            f"[{task_name}] fold_0 | params={meta['n_params']} | "
            f"lam={meta['selected_lambda']} | vram={meta['peak_vram_mb']:.2f} MiB | "
            f"time={meta['elapsed_sec']:.1f}s | test_MAE={fold_metrics['mae']:.4f} | "
            f"test_R2={fold_metrics['r2']:.4f} | ale_std={np.mean(preds['aleatoric_std']):.3f} | "
            f"epi_std={np.mean(preds['epistemic_std']):.3f}",
            flush=True,
        )

    out_path = root / "results" / "phase3_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Phase 3 profile to {out_path}")


if __name__ == "__main__":
    main()
