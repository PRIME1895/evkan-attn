"""Matplotlib figure generators for Phase 4 evaluation and interpretability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _init_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
        }
    )


def plot_model_comparison(
    eval_summary: dict[str, Any],
    baselines_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 5-fold MAE (mean +/- std) comparing baselines, EvKAN-Attn, ensemble, and ablations."""
    _init_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for ax, task_name, title in [
        (axes[0], "matbench_steels", "matbench_steels: 5-Fold MAE (MPa)"),
        (axes[1], "matbench_expt_gap", "matbench_expt_gap: 5-Fold MAE (eV)"),
    ]:
        labels, means, stds, colors = [], [], [], []
        b_models = baselines_summary["tasks"][task_name]["models"]
        for key, lbl, col in [
            ("dummy_mean", "Dummy Mean", "#94a3b8"),
            ("magpie_rf", "Magpie RF", "#64748b"),
            ("magpie_xgb", "Magpie XGBoost", "#334155"),
            ("crabnet_reimpl", "CrabNet (Reimpl)", "#0ea5e9"),
            ("ewkan_style", "EWKAN-style", "#14b8a6"),
        ]:
            labels.append(lbl)
            means.append(b_models[key]["summary"]["mae"]["mean"])
            stds.append(b_models[key]["summary"]["mae"]["std"])
            colors.append(col)

        t_eval = eval_summary["tasks"][task_name]
        labels.append("EvKAN-Attn (3-seed)")
        means.append(t_eval["evkan_attn_3seed"]["fold_level_summary"]["mae"]["mean"])
        stds.append(t_eval["evkan_attn_3seed"]["fold_level_summary"]["mae"]["std"])
        colors.append("#2563eb")

        labels.append("Deep Ensemble (5x)")
        means.append(t_eval["deep_ensemble"]["summary"]["mae"]["mean"])
        stds.append(t_eval["deep_ensemble"]["summary"]["mae"]["std"])
        colors.append("#7c3aed")

        for ab_key, ab_lbl in [
            ("no_attention", "Abl: No Attn"),
            ("mlp_instead_of_kan", "Abl: MLP"),
            ("no_evidential_mse", "Abl: MSE"),
            ("no_fraction_encoding", "Abl: No Frac"),
        ]:
            labels.append(ab_lbl)
            means.append(t_eval["ablations"][ab_key]["summary"]["mae"]["mean"])
            stds.append(t_eval["ablations"][ab_key]["summary"]["mae"]["std"])
            colors.append("#f59e0b")

        y_pos = np.arange(len(labels))[::-1]
        ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.9, capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("MAE (lower is better)")
        ax.set_title(title)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_calibration_and_sparsification(eval_summary: dict[str, Any], out_dir: Path) -> None:
    """Plot reliability diagrams and sparsification curves for EvKAN-Attn vs Deep Ensemble."""
    _init_style()

    # 1. Calibration
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, task_name, title in [
        (axes[0], "matbench_steels", "Calibration: matbench_steels"),
        (axes[1], "matbench_expt_gap", "Calibration: matbench_expt_gap"),
    ]:
        t_eval = eval_summary["tasks"][task_name]
        ev_cal = t_eval["uq_metrics"]["evkan_attn"]["calibration"]
        ens_cal = t_eval["uq_metrics"]["deep_ensemble"]["calibration"]
        lvls = np.asarray(ev_cal["levels"])

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Ideal calibration")
        ax.plot(lvls, ev_cal["student_t_observed"], "o-", color="#2563eb",
                label=f"EvKAN-Attn Student-t (ECE={ev_cal['student_t_ece']:.3f})")
        ax.plot(lvls, ev_cal["gaussian_observed"], "s--", color="#60a5fa",
                label=f"EvKAN-Attn Gaussian (ECE={ev_cal['gaussian_ece']:.3f})")
        ax.plot(lvls, ens_cal["gaussian_observed"], "^-", color="#7c3aed",
                label=f"Deep Ensemble (ECE={ens_cal['gaussian_ece']:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Expected Confidence Level")
        ax.set_ylabel("Observed Empirical Coverage")
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=7.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "uncertainty_calibration.png")
    plt.close(fig)

    # 2. Sparsification
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, task_name, title in [
        (axes[0], "matbench_steels", "Sparsification: matbench_steels (MPa)"),
        (axes[1], "matbench_expt_gap", "Sparsification: matbench_expt_gap (eV)"),
    ]:
        t_eval = eval_summary["tasks"][task_name]
        sp_ev_tot = t_eval["uq_metrics"]["evkan_attn"]["sparsification_total"]
        sp_ev_epi = t_eval["uq_metrics"]["evkan_attn"]["sparsification_epistemic"]
        sp_ens = t_eval["uq_metrics"]["deep_ensemble"]["sparsification_total"]
        q = sp_ev_tot["rejected_fractions"]

        ax.plot(q, sp_ev_tot["oracle_mae"], "k:", linewidth=1.4, label="Oracle (|y - yhat|)")
        ax.plot(q, sp_ev_tot["random_mae"], "--", color="#94a3b8", label="Random baseline")
        ax.plot(q, sp_ev_tot["model_mae"], "o-", markersize=3.5, color="#2563eb",
                label=f"EvKAN-Attn sigma_tot (AUSE={sp_ev_tot['ause_norm']:.3f})")
        ax.plot(q, sp_ev_epi["model_mae"], "d--", markersize=3.5, color="#0ea5e9",
                label=f"EvKAN-Attn sigma_epi (AUSE={sp_ev_epi['ause_norm']:.3f})")
        ax.plot(q, sp_ens["model_mae"], "^-", markersize=3.5, color="#7c3aed",
                label=f"Deep Ensemble sigma_tot (AUSE={sp_ens['ause_norm']:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Rejected Fraction (Highest Uncertainty Dropped)")
        ax.set_ylabel("Remaining MAE")
        ax.legend(fontsize=7.2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "uncertainty_sparsification.png")
    plt.close(fig)


def plot_ood_shifts(ood_results: list[dict[str, Any]], out_path: Path) -> None:
    """Plot ID vs OOD epistemic uncertainty distributions for EvKAN-Attn and Deep Ensemble."""
    _init_style()
    n = len(ood_results)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.3))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, ood_results):
        raw = res["raw_distributions"]
        data = [
            raw["evkan_id_epi"],
            raw["evkan_ood_epi"],
            raw["ens_id_epi"],
            raw["ens_ood_epi"],
        ]
        bp = ax.boxplot(
            data,
            tick_labels=["Ev ID", "Ev OOD", "Ens ID", "Ens OOD"],
            patch_artist=True,
            showfliers=False,
        )
        colors = ["#93c5fd", "#2563eb", "#c4b5fd", "#7c3aed"]
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
        ev_auroc = res["evkan_attn"]["separation"]["epi_auroc"]
        ens_auroc = res["deep_ensemble"]["separation"]["epi_auroc"]
        ax.set_title(f"{res['split_name']}\nAUROC: Ev={ev_auroc:.2f}, Ens={ens_auroc:.2f}", fontsize=8.5)
        ax.set_ylabel("Epistemic Std (target units)")
        ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_stress_tests(stress_results: dict[str, Any], out_path: Path) -> None:
    """Plot label-noise injection and subsampling stress curves for both tasks."""
    _init_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8))

    for row_idx, (task_name, unit) in enumerate(
        [("matbench_steels", "MPa"), ("matbench_expt_gap", "eV")]
    ):
        st = stress_results[task_name]
        noise = st["label_noise"]
        etas = [r["noise_fraction_std"] for r in noise]
        ax_n = axes[row_idx, 0]
        ax_n.plot(etas, [r["evkan_mae"] for r in noise], "o-", color="#2563eb", label="EvKAN-Attn MAE")
        ax_n.plot(etas, [r["xgb_mae"] for r in noise], "s--", color="#334155", label="Magpie XGB MAE")
        ax_n.set_title(f"{task_name}: Injected Label Noise")
        ax_n.set_xlabel("Noise Std / Train Target Std")
        ax_n.set_ylabel(f"Clean Test MAE ({unit})")
        ax_n2 = ax_n.twinx()
        ax_n2.plot(etas, [r["mean_aleatoric_std"] for r in noise], "^:", color="#dc2626", label="Mean sigma_ale")
        ax_n2.plot(etas, [r["mean_epistemic_std"] for r in noise], "d:", color="#f59e0b", label="Mean sigma_epi")
        ax_n2.set_ylabel(f"Predicted Uncertainty ({unit})")
        h1, l1 = ax_n.get_legend_handles_labels()
        h2, l2 = ax_n2.get_legend_handles_labels()
        ax_n.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7)

        sub = st["subsampling"]
        fracs = [r["train_fraction"] for r in sub]
        ax_s = axes[row_idx, 1]
        ax_s.plot(fracs, [r["evkan_mae"] for r in sub], "o-", color="#2563eb", label="EvKAN-Attn MAE")
        ax_s.plot(fracs, [r["xgb_mae"] for r in sub], "s--", color="#334155", label="Magpie XGB MAE")
        ax_s.set_title(f"{task_name}: Training-Set Subsampling")
        ax_s.set_xlabel("Fraction of Inner Training Set Used")
        ax_s.set_ylabel(f"Test MAE ({unit})")
        ax_s2 = ax_s.twinx()
        ax_s2.plot(fracs, [r["mean_epistemic_std"] for r in sub], "d:", color="#f59e0b", label="Mean sigma_epi")
        ax_s2.plot(fracs, [r["mean_aleatoric_std"] for r in sub], "^:", color="#dc2626", label="Mean sigma_ale")
        ax_s2.set_ylabel(f"Predicted Uncertainty ({unit})")
        hs1, ls1 = ax_s.get_legend_handles_labels()
        hs2, ls2 = ax_s2.get_legend_handles_labels()
        ax_s.legend(hs1 + hs2, ls1 + ls2, loc="upper right", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_interpretability(
    attn_items: list[dict[str, Any]],
    spline_payloads: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """Plot attention heatmaps and top learned B-spline edge activations."""
    _init_style()

    # Attention heatmaps
    n_attn = len(attn_items)
    fig, axes = plt.subplots(1, n_attn, figsize=(5.4 * n_attn, 4.5))
    if n_attn == 1:
        axes = [axes]
    for ax, item in zip(axes, attn_items):
        mat = np.asarray(item["layer_avg_attention"][-1], dtype=np.float64)
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=max(float(mat.max()), 1e-6))
        labels = item["labels"]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7.5)
        raw_title = item["formula"]
        if len(raw_title) > 36:
            raw_title = f"Steel alloy ({item['labels'][0]} ... {len(item['labels'])} elems)"
        ax.set_title(
            f"{raw_title}\nPred={item['y_pred']:.2f} | ale={item['aleatoric_std']:.2f}, epi={item['epistemic_std']:.2f}",
            fontsize=8.5,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "interpretability_attention.png")
    plt.close(fig)

    # B-spline edge sensitivity plots (prioritize final NIG output layer curves)
    fig, axes = plt.subplots(1, len(spline_payloads), figsize=(11.5, 4.4))
    if len(spline_payloads) == 1:
        axes = [axes]
    for ax, sp_data in zip(axes, spline_payloads):
        final_curves = [
            c for c in sp_data["curves"]
            if c["module"] == "evidential_head" and c["layer_idx"] == 1
        ][:6]
        if not final_curves:
            final_curves = [c for c in sp_data["curves"] if c["module"] == "evidential_head"][:6]
        for c in final_curves:
            ax.plot(c["x"], c["y"], linewidth=1.6, label=f"{c['out_label']} (in {c['in_idx']}, L1={c['l1_importance']:.3f})")
        ax.set_title(f"{sp_data['task']}: Top NIG Head B-Splines\n(Surrogate sensitivities, not physical laws)")
        ax.set_xlabel("Normalized Hidden Activation (x)")
        ax.set_ylabel("Learned Edge Output phi(x)")
        ax.legend(fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "interpretability_splines.png")
    plt.close(fig)
