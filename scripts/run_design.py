"""Run Phase 5 sustainability-constrained NSGA-II inverse materials design."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.datasets import load_task_dataframe
from src.data.splits import build_cv_splits
from src.design.optimizer import (
    EXCLUDED_GAP_ELEMENTS,
    VALIDATION_LABEL,
    compute_training_element_bounds,
    get_valid_gap_elements,
    pairs_to_reduced_formula,
    run_nsga2_gap,
    run_nsga2_steels,
)
from src.design.sustainability import load_elements_db
from src.train.seed import get_device, seed_everything
from src.train.trainer import load_evkan_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def plot_pareto_fronts(
    steels_train_y: np.ndarray,
    steels_candidates: list[dict[str, Any]],
    gap_train_y: np.ndarray,
    gap_candidates: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Create a 2-panel Pareto front figure for steels and solar band gap."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)

    # Panel A: Steels (Yield Strength vs Sustainability Score)
    ax = axes[0]
    if steels_candidates:
        s_sust = np.array([c["sustainability_score"] for c in steels_candidates])
        s_y = np.array([c["predicted_value"] for c in steels_candidates])
        s_epi = np.array([c["epistemic_std"] for c in steels_candidates])
        sc0 = ax.scatter(
            s_sust,
            s_y,
            c=s_epi,
            cmap="viridis",
            s=65,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
            label="NSGA-II Pareto Front (Maximize)",
        )
        cbar0 = fig.colorbar(sc0, ax=ax)
        cbar0.set_label("Epistemic Std (MPa)")
        # Pick lowest S(x), middle strength, and top strength cleanly inside plot bounds
        by_sust = sorted(range(len(steels_candidates)), key=lambda i: steels_candidates[i]["sustainability_score"])
        ann_idxs = [by_sust[0], by_sust[len(by_sust) // 2], 0]
        offsets = [(14, 18), (16, -18), (-28, -26)]
        has = ["left", "left", "right"]
        for k_i, idx in enumerate(ann_idxs):
            c = steels_candidates[idx]
            ax.annotate(
                f"#{c['rank']} ({c['predicted_value']:.0f} MPa)",
                (c["sustainability_score"], c["predicted_value"]),
                xytext=offsets[k_i],
                textcoords="offset points",
                ha=has[k_i],
                fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.85),
            )
    ax.axhline(
        float(np.max(steels_train_y)),
        color="crimson",
        linestyle="--",
        linewidth=1.1,
        label=f"Train max = {np.max(steels_train_y):.0f} MPa",
    )
    ax.set_xlabel("Weighted Sustainability Risk Score S(x)  (lower is better)")
    ax.set_ylabel("Predicted Yield Strength (MPa)")
    ax.set_title("Steels: Strength vs. Sustainability Risk")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Band Gap (|Gap - 1.34 eV| vs Sustainability Score)
    ax = axes[1]
    if gap_candidates:
        g_sust = np.array([c["sustainability_score"] for c in gap_candidates])
        g_err = np.array([c["target_error"] for c in gap_candidates])
        g_epi = np.array([c["epistemic_std"] for c in gap_candidates])
        sc1 = ax.scatter(
            g_sust,
            g_err,
            c=g_epi,
            cmap="plasma",
            s=65,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
            label="NSGA-II Charge-Neutral Pareto Front",
        )
        cbar1 = fig.colorbar(sc1, ax=ax)
        cbar1.set_label("Epistemic Std (eV)")
        # Annotate low-error sustainable & lowest-error points without overlapping legend
        by_low_err_sust = sorted(
            [c for c in gap_candidates if c["target_error"] < 0.25],
            key=lambda c: c["sustainability_score"],
        )
        picks: list[dict[str, Any]] = [gap_candidates[0]]
        if by_low_err_sust:
            picks.append(by_low_err_sust[0])
            if len(by_low_err_sust) > 3:
                picks.append(by_low_err_sust[len(by_low_err_sust) // 2])
        seen_r: set[int] = set()
        for k_i, c in enumerate(picks):
            if c["rank"] in seen_r:
                continue
            seen_r.add(c["rank"])
            dx, dy = (-14, 18) if k_i == 0 else ((14, 16) if k_i == 1 else (12, 16))
            ha_dir = "right" if k_i == 0 else "left"
            ax.annotate(
                c["reduced_formula"],
                (c["sustainability_score"], c["target_error"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha_dir,
                fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.85),
            )
    ax.set_xlabel("Weighted Sustainability Risk Score S(x)  (lower is better)")
    ax.set_ylabel("|Predicted Band Gap - 1.34 eV|  (eV, lower is better)")
    ax.set_title("Solar Absorbers: Band-Gap Target Error vs. Sustainability")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "EvKAN-Attn NSGA-II Inverse Design Pareto Fronts\n"
        "(All candidates: computational, not experimentally validated)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads((ROOT / "configs" / "phase5_design.json").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    fold_idx = int(cfg["surrogate_checkpoint_fold"])
    weights = cfg["sustainability_weights"]

    seed_everything(seed, deterministic=True)
    device = get_device(prefer_cuda=True)
    db = load_elements_db(ROOT / "data" / "elements.json")

    # 1. Steels Inverse Design (maximize + target modes)
    steels_df = load_task_dataframe("matbench_steels")
    steels_split = build_cv_splits("matbench_steels", steels_df, val_fraction=0.15, seed=seed)[fold_idx]
    steels_tr = steels_df.iloc[steels_split.outer_train_idx]
    steels_elems, lb_steels, ub_steels = compute_training_element_bounds(
        steels_tr["pairs"].tolist(),
        fe_min_fraction=float(cfg["steels"]["fe_min_fraction"]),
    )
    steels_ckpt = ROOT / "results" / "checkpoints" / f"matbench_steels_seed{seed}_fold{fold_idx}.pt"
    steels_model, steels_scaler, _ = load_evkan_checkpoint(steels_ckpt, device=device)

    steels_tr_pairs = steels_tr["pairs"].tolist()
    steels_tr_formulas = steels_tr["formula"].tolist()
    steels_tr_red_set = {pairs_to_reduced_formula(ps) for ps in steels_tr_pairs}

    print("Running NSGA-II on matbench_steels (mode=maximize)...")
    res_steels_max = run_nsga2_steels(
        elements=steels_elems,
        lb=lb_steels,
        ub=ub_steels,
        model=steels_model,
        scaler=steels_scaler,
        train_pairs_all=steels_tr_pairs,
        train_formulas_all=steels_tr_formulas,
        train_reduced_set=steels_tr_red_set,
        db=db,
        mode="maximize",
        target_strength_mpa=float(cfg["steels"]["target_strength_mpa"]),
        weights=weights,
        pop_size=int(cfg["steels"]["pop_size"]),
        n_gen=int(cfg["steels"]["n_gen"]),
        l1_tol=float(cfg["steels"]["dedup_l1_tol"]),
        max_exported=int(cfg["steels"]["max_exported"]),
        seed=seed,
    )

    print("Running NSGA-II on matbench_steels (mode=target)...")
    res_steels_tgt = run_nsga2_steels(
        elements=steels_elems,
        lb=lb_steels,
        ub=ub_steels,
        model=steels_model,
        scaler=steels_scaler,
        train_pairs_all=steels_tr_pairs,
        train_formulas_all=steels_tr_formulas,
        train_reduced_set=steels_tr_red_set,
        db=db,
        mode="target",
        target_strength_mpa=float(cfg["steels"]["target_strength_mpa"]),
        weights=weights,
        pop_size=int(cfg["steels"]["pop_size"]),
        n_gen=int(cfg["steels"]["n_gen"]),
        l1_tol=float(cfg["steels"]["dedup_l1_tol"]),
        max_exported=int(cfg["steels"]["max_exported"]),
        seed=seed,
    )

    steels_export = {
        "task": "matbench_steels",
        "units": "MPa",
        "surrogate": f"EvKAN-Attn (seed={seed}, fold={fold_idx})",
        "validation_status": VALIDATION_LABEL,
        "default_mode": cfg["steels"]["default_mode"],
        "target_strength_mpa": float(cfg["steels"]["target_strength_mpa"]),
        "default_weights": weights,
        "search_elements": steels_elems,
        "training_element_bounds": {
            el: {"min": round(float(lb_steels[i]), 6), "max": round(float(ub_steels[i]), 6)}
            for i, el in enumerate(steels_elems)
        },
        "modes": {
            "maximize": res_steels_max,
            "target": res_steels_tgt,
        },
        "candidates": res_steels_max["candidates"],
    }
    web_data_dir = ROOT / "web" / "data"
    web_data_dir.mkdir(parents=True, exist_ok=True)
    (web_data_dir / "pareto_steels.json").write_text(
        json.dumps(steels_export, indent=2), encoding="utf-8"
    )

    # 2. Band Gap Inverse Design (1.34 eV solar absorber, charge neutral)
    gap_df = load_task_dataframe("matbench_expt_gap")
    gap_split = build_cv_splits("matbench_expt_gap", gap_df, val_fraction=0.15, seed=seed)[fold_idx]
    gap_tr = gap_df.iloc[gap_split.outer_train_idx]
    gap_tr_pairs = gap_tr["pairs"].tolist()
    gap_tr_formulas = gap_tr["formula"].tolist()
    gap_tr_red_set = {str(r) for r in gap_tr["reduced_formula"].tolist()}
    gap_elems = get_valid_gap_elements(gap_tr_pairs, db=db)

    gap_ckpt = ROOT / "results" / "checkpoints" / f"matbench_expt_gap_seed{seed}_fold{fold_idx}.pt"
    gap_model, gap_scaler, _ = load_evkan_checkpoint(gap_ckpt, device=device)

    print("Running NSGA-II on matbench_expt_gap (target=1.34 eV, charge neutral)...")
    res_gap = run_nsga2_gap(
        elements=gap_elems,
        model=gap_model,
        scaler=gap_scaler,
        train_pairs_all=gap_tr_pairs,
        train_formulas_all=gap_tr_formulas,
        train_reduced_set=gap_tr_red_set,
        db=db,
        target_band_gap_ev=float(cfg["gap"]["target_band_gap_ev"]),
        min_elements=int(cfg["gap"]["min_elements"]),
        max_elements=int(cfg["gap"]["max_elements"]),
        max_stoich_count=int(cfg["gap"]["max_stoich_count"]),
        weights=weights,
        pop_size=int(cfg["gap"]["pop_size"]),
        n_gen=int(cfg["gap"]["n_gen"]),
        l1_tol=float(cfg["gap"]["dedup_l1_tol"]),
        max_exported=int(cfg["gap"]["max_exported"]),
        seed=seed,
    )

    gap_export = {
        "task": "matbench_expt_gap",
        "units": "eV",
        "surrogate": f"EvKAN-Attn (seed={seed}, fold={fold_idx})",
        "validation_status": VALIDATION_LABEL,
        "target_band_gap_ev": float(cfg["gap"]["target_band_gap_ev"]),
        "default_weights": weights,
        "min_elements": int(cfg["gap"]["min_elements"]),
        "max_elements": int(cfg["gap"]["max_elements"]),
        "eligible_elements_count": len(gap_elems),
        "eligible_elements": gap_elems,
        "excluded_elements": sorted(EXCLUDED_GAP_ELEMENTS),
        "excluded_elements_reason": (
            "Pm has no documented non-zero SMACT oxidation states; Tc/Pm/Th/U are "
            "radioactive; Xe is a noble gas."
        ),
        "n_population": res_gap["n_population"],
        "n_feasible": res_gap["n_feasible"],
        "n_pareto_exported": res_gap["n_pareto_exported"],
        "candidates": res_gap["candidates"],
    }
    (web_data_dir / "pareto_gap.json").write_text(
        json.dumps(gap_export, indent=2), encoding="utf-8"
    )

    # 3. Plot and Save Design Summary
    fig_path = ROOT / "results" / "figures" / "pareto_fronts.png"
    plot_pareto_fronts(
        steels_train_y=steels_tr["target"].to_numpy(),
        steels_candidates=res_steels_max["candidates"],
        gap_train_y=gap_tr["target"].to_numpy(),
        gap_candidates=res_gap["candidates"],
        out_path=fig_path,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "config": cfg,
        "device": str(device),
        "elapsed_seconds": round(elapsed, 3),
        "steels_maximize": {
            "n_pareto_exported": res_steels_max["n_pareto_exported"],
            "n_in_training_data": sum(1 for c in res_steels_max["candidates"] if c["in_training_data"]),
            "best_predicted_strength_mpa": (
                max(c["predicted_value"] for c in res_steels_max["candidates"])
                if res_steels_max["candidates"]
                else None
            ),
            "lowest_sustainability_score": (
                min(c["sustainability_score"] for c in res_steels_max["candidates"])
                if res_steels_max["candidates"]
                else None
            ),
            "top_5": res_steels_max["candidates"][:5],
        },
        "steels_target": {
            "n_pareto_exported": res_steels_tgt["n_pareto_exported"],
            "n_in_training_data": sum(1 for c in res_steels_tgt["candidates"] if c["in_training_data"]),
            "lowest_target_error_mpa": (
                min(c["target_error"] for c in res_steels_tgt["candidates"])
                if res_steels_tgt["candidates"]
                else None
            ),
            "top_5": res_steels_tgt["candidates"][:5],
        },
        "gap_target_1_34_ev": {
            "n_feasible_population": res_gap["n_feasible"],
            "n_population": res_gap["n_population"],
            "n_pareto_exported": res_gap["n_pareto_exported"],
            "n_in_training_data": sum(1 for c in res_gap["candidates"] if c["in_training_data"]),
            "lowest_target_error_ev": (
                min(c["target_error"] for c in res_gap["candidates"])
                if res_gap["candidates"]
                else None
            ),
            "lowest_sustainability_score": (
                min(c["sustainability_score"] for c in res_gap["candidates"])
                if res_gap["candidates"]
                else None
            ),
            "top_10": res_gap["candidates"][:10],
        },
    }
    design_dir = ROOT / "results" / "design"
    design_dir.mkdir(parents=True, exist_ok=True)
    (design_dir / "design_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Phase 5 complete in {elapsed:.2f}s | "
        f"Steels max candidates={res_steels_max['n_pareto_exported']}, "
        f"Steels target candidates={res_steels_tgt['n_pareto_exported']}, "
        f"Gap feasible={res_gap['n_feasible']}/{res_gap['n_population']} -> {res_gap['n_pareto_exported']} Pareto."
    )


if __name__ == "__main__":
    main()
