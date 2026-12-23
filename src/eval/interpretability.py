"""Attention heatmap and B-spline curve extraction for EvKAN-Attn interpretability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.featurizers import formulas_to_tensors
from src.data.formula_parser import parse_formula
from src.data.scalers import TargetScaler
from src.models.evkan_attn import EvKANAttn
from src.models.kan import KAN


@torch.no_grad()
def extract_attention_for_formulas(
    model: EvKANAttn,
    scaler: TargetScaler,
    formulas: list[str],
    clip_nonneg: bool = False,
) -> list[dict[str, Any]]:
    """Extract head-averaged attention matrices and predictions for a list of formulas."""
    model.eval()
    device = model.input_proj.weight.device

    results: list[dict[str, Any]] = []
    for formula in formulas:
        parsed = parse_formula(formula)
        elem_ids, fracs, pad_mask = formulas_to_tensors(
            [parsed.atomic_numbers], [parsed.fractions]
        )
        out = model(
            elem_ids.to(device),
            fracs.to(device),
            pad_mask.to(device),
        )
        y_pred = float(scaler.inverse_transform(out.gamma.cpu().numpy())[0])
        if clip_nonneg:
            y_pred = max(0.0, y_pred)
        ale_std = float(np.sqrt(scaler.unscale_variance(out.aleatoric_var.cpu().numpy())[0]))
        epi_std = float(np.sqrt(scaler.unscale_variance(out.epistemic_var.cpu().numpy())[0]))

        labels = [f"{el} ({fr:.3f})" for el, fr in parsed.pairs]
        layers_avg: list[list[list[float]]] = []
        for attn in out.attn_weights:
            # attn shape: (1, n_heads, L, L) -> average across heads
            avg_mat = attn[0].mean(dim=0).cpu().numpy().tolist()
            layers_avg.append(avg_mat)

        results.append(
            {
                "formula": formula,
                "labels": labels,
                "y_pred": y_pred,
                "aleatoric_std": ale_std,
                "epistemic_std": epi_std,
                "layer_avg_attention": layers_avg,
            }
        )
    return results


@torch.no_grad()
def export_kan_spline_curves(
    model: EvKANAttn,
    task_name: str,
    top_k: int = 8,
    num_points: int = 100,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Extract top-magnitude univariate B-spline edge activations from trained KAN layers."""
    model.eval()
    curves_data: list[dict[str, Any]] = []

    candidates: list[tuple[str, KAN]] = []
    if isinstance(model.evidential_head.head, KAN):
        candidates.append(("evidential_head", model.evidential_head.head))
    for b_idx, block in enumerate(model.blocks):
        if isinstance(block.ffn, KAN):
            candidates.append((f"attn_block_{b_idx}_ffn", block.ffn))

    head_output_names = {0: "gamma (mean)", 1: "nu (mean evidence)", 2: "alpha (shape)", 3: "beta (scale)"}

    for module_name, kan_mod in candidates:
        for l_idx, layer in enumerate(kan_mod.layers):
            x_vals, curves = layer.evaluate_edge_curves(num_points=num_points)
            # Importance metric: L1 mean magnitude over evaluated domain
            mags = curves.abs().mean(dim=-1)  # (out_features, in_features)
            flat = []
            for o in range(mags.shape[0]):
                for i in range(mags.shape[1]):
                    flat.append((float(mags[o, i].item()), o, i))
            flat.sort(key=lambda t: t[0], reverse=True)

            is_final_head = module_name == "evidential_head" and l_idx == len(kan_mod.layers) - 1
            for score, o, i in flat[:top_k]:
                out_label = head_output_names.get(o, f"out_{o}") if is_final_head else f"hidden_{o}"
                curves_data.append(
                    {
                        "id": f"{module_name}.L{l_idx}.{i}->{o}",
                        "module": module_name,
                        "layer_idx": l_idx,
                        "in_idx": i,
                        "out_idx": o,
                        "out_label": out_label,
                        "l1_importance": round(score, 5),
                        "x": [round(float(v), 4) for v in x_vals.tolist()],
                        "y": [round(float(v), 5) for v in curves[o, i].tolist()],
                    }
                )

    payload = {
        "task": task_name,
        "caveat": (
            "Surrogate edge sensitivities learned by EvKAN-Attn KAN layers; "
            "diagnostic visualizations, not proven physical laws."
        ),
        "curves": curves_data,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
