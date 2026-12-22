"""Run exploratory data analysis on matbench_steels and matbench_expt_gap."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.datasets import TASK_SPECS, load_task_dataframe


def _canonical_rounded_key(pairs: tuple[tuple[str, float], ...], decimals: int) -> tuple[tuple[str, float], ...]:
    return tuple((el, round(frac, decimals)) for el, frac in pairs)


def analyze_dataset(dataset_name: str, df: pd.DataFrame) -> dict[str, Any]:
    """Compute target, composition, element frequency, and duplicate statistics."""
    targets = df["target"].to_numpy(dtype=float)
    n_elems = df["n_elements"].to_numpy(dtype=int)

    elem_counts: Counter[str] = Counter()
    for elems in df["elements"]:
        elem_counts.update(elems)

    q25, median, q75 = np.percentile(targets, [25, 50, 75])
    iqr = float(q75 - q25)
    lower_fence = float(q25 - 1.5 * iqr)
    upper_fence = float(q75 + 1.5 * iqr)
    n_outliers = int(np.sum((targets < lower_fence) | (targets > upper_fence)))

    mean_val = float(np.mean(targets))
    std_pop = float(np.std(targets))
    skewness = float(np.mean(((targets - mean_val) / (std_pop if std_pop > 0 else 1.0)) ** 3))

    exact_formula_dups = int(df["formula"].duplicated().sum())
    reduced_dups = int(df["reduced_formula"].duplicated().sum())
    norm_6_keys = [_canonical_rounded_key(p, 6) for p in df["pairs"]]
    norm_6_series = pd.Series(norm_6_keys)
    norm_6_dups = int(norm_6_series.duplicated().sum())
    norm_4_dups = int(
        pd.Series([_canonical_rounded_key(p, 4) for p in df["pairs"]]).duplicated().sum()
    )

    dup_mask = norm_6_series.duplicated(keep=False).to_numpy()
    dup_groups: list[list[dict[str, Any]]] = []
    if dup_mask.any():
        dup_df = df.loc[dup_mask, ["mbid", "formula", "target"]].copy()
        dup_df["norm_key"] = [norm_6_keys[i] for i in np.flatnonzero(dup_mask)]
        for _, grp in dup_df.groupby("norm_key", sort=False):
            dup_groups.append(
                [
                    {"mbid": str(r["mbid"]), "formula": str(r["formula"]), "target": float(r["target"])}
                    for _, r in grp.iterrows()
                ]
            )

    n_elem_dist = {
        str(k): int(v) for k, v in sorted(Counter(n_elems.tolist()).items(), key=lambda x: x[0])
    }

    sorted_elems = elem_counts.most_common()
    rare_lt5 = [el for el, c in sorted_elems if c < 5]

    stats: dict[str, Any] = {
        "dataset": dataset_name,
        "unit": TASK_SPECS[dataset_name]["unit"],
        "n_samples": int(len(df)),
        "target_stats": {
            "mean": mean_val,
            "std_pop": std_pop,
            "std_sample": float(np.std(targets, ddof=1)),
            "min": float(np.min(targets)),
            "q25": float(q25),
            "median": float(median),
            "q75": float(q75),
            "max": float(np.max(targets)),
            "iqr": iqr,
            "iqr_outlier_count": n_outliers,
            "skewness": skewness,
        },
        "elements_per_compound": {
            "min": int(np.min(n_elems)),
            "max": int(np.max(n_elems)),
            "mean": float(np.mean(n_elems)),
            "median": float(np.median(n_elems)),
            "distribution": n_elem_dist,
        },
        "element_frequency": {
            "n_unique_elements": len(sorted_elems),
            "top_15": [
                {"element": el, "count": int(cnt), "pct": round(100.0 * cnt / len(df), 2)}
                for el, cnt in sorted_elems[:15]
            ],
            "rare_elements_lt5_count": len(rare_lt5),
            "rare_elements_lt5_sample": rare_lt5[:15],
        },
        "duplicates": {
            "exact_formula_string": exact_formula_dups,
            "reduced_formula": reduced_dups,
            "normalized_6dp": norm_6_dups,
            "normalized_4dp": norm_4_dups,
            "normalized_6dp_groups": dup_groups,
        },
    }

    if dataset_name == "matbench_expt_gap":
        n_zero = int(np.sum(targets == 0.0))
        nonzero = targets[targets > 0.0]
        pv_window = int(np.sum((targets >= 1.1) & (targets <= 1.6)))
        stats["band_gap_breakdown"] = {
            "zero_gap_count": n_zero,
            "zero_gap_share": float(n_zero / len(df)),
            "nonzero_gap_count": int(len(nonzero)),
            "nonzero_gap_share": float(len(nonzero) / len(df)),
            "nonzero_mean": float(np.mean(nonzero)),
            "nonzero_std_pop": float(np.std(nonzero)),
            "nonzero_median": float(np.median(nonzero)),
            "pv_window_1p1_to_1p6_count": pv_window,
        }

    return stats


def make_eda_plots(
    steels_df: pd.DataFrame,
    gap_df: pd.DataFrame,
    steels_stats: dict[str, Any],
    gap_stats: dict[str, Any],
    out_dir: Path,
) -> list[str]:
    """Generate clean EDA figures and return saved filenames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    # 1. Target distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    y_steels = steels_df["target"].to_numpy()
    axes[0].hist(y_steels, bins=24, color="#2563eb", edgecolor="white", alpha=0.88)
    axes[0].axvline(np.mean(y_steels), color="#dc2626", linestyle="--", linewidth=1.5,
                    label=f"Mean: {np.mean(y_steels):.1f} MPa")
    axes[0].axvline(np.median(y_steels), color="#0f766e", linestyle=":", linewidth=1.5,
                    label=f"Median: {np.median(y_steels):.1f} MPa")
    axes[0].set_title(f"matbench_steels (N = {len(steels_df)})")
    axes[0].set_xlabel("Yield Strength (MPa)")
    axes[0].set_ylabel("Compounds")
    axes[0].legend(frameon=True, fontsize=8)

    y_gap = gap_df["target"].to_numpy()
    zero_pct = 100.0 * gap_stats["band_gap_breakdown"]["zero_gap_share"]
    axes[1].hist(y_gap, bins=36, color="#0d9488", edgecolor="white", alpha=0.88)
    axes[1].axvline(1.34, color="#b45309", linestyle="--", linewidth=1.5, label="PV target: 1.34 eV")
    axes[1].set_title(f"matbench_expt_gap (N = {len(gap_df)}, {zero_pct:.1f}% metals at 0 eV)")
    axes[1].set_xlabel("Experimental Band Gap (eV)")
    axes[1].set_ylabel("Compounds")
    axes[1].legend(frameon=True, fontsize=8)

    fig.tight_layout()
    p1 = out_dir / "target_distributions.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Elements per compound
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, st, title, color in [
        (axes[0], steels_stats, "matbench_steels: Elements per Alloy", "#1d4ed8"),
        (axes[1], gap_stats, "matbench_expt_gap: Elements per Compound", "#0f766e"),
    ]:
        dist = st["elements_per_compound"]["distribution"]
        xs = [int(k) for k in dist]
        ys = [dist[k] for k in dist]
        ax.bar(xs, ys, color=color, edgecolor="white", alpha=0.9)
        ax.set_xticks(xs)
        ax.set_title(title)
        ax.set_xlabel("Distinct Elements (k)")
        ax.set_ylabel("Count")
    fig.tight_layout()
    p2 = out_dir / "elements_per_compound.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Top-15 Element frequencies
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    for ax, st, title, color in [
        (axes[0], steels_stats, "matbench_steels: All 14 Elements", "#2563eb"),
        (axes[1], gap_stats, "matbench_expt_gap: Top 15 Elements", "#0d9488"),
    ]:
        top = st["element_frequency"]["top_15"][::-1]
        labels = [item["element"] for item in top]
        counts = [item["count"] for item in top]
        ax.barh(labels, counts, color=color, alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel("Occurrences across compounds")
    fig.tight_layout()
    p3 = out_dir / "element_frequencies.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3.name)

    return saved


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    steels_df = load_task_dataframe("matbench_steels")
    gap_df = load_task_dataframe("matbench_expt_gap")

    steels_stats = analyze_dataset("matbench_steels", steels_df)
    gap_stats = analyze_dataset("matbench_expt_gap", gap_df)

    plots = make_eda_plots(steels_df, gap_df, steels_stats, gap_stats, out_dir)

    steels_elems = {item["element"] for item in steels_df["elements"].explode().value_counts().index.to_frame(name="element").to_dict("records")}
    gap_elems = set(gap_df["elements"].explode().unique().tolist())

    summary = {
        "datasets": {
            "matbench_steels": steels_stats,
            "matbench_expt_gap": gap_stats,
        },
        "combined_vocabulary": {
            "steels_unique_elements": steels_stats["element_frequency"]["n_unique_elements"],
            "gap_unique_elements": gap_stats["element_frequency"]["n_unique_elements"],
            "union_unique_elements": len(set(steels_df["elements"].explode().unique().tolist()) | gap_elems),
        },
        "plots": plots,
    }
    summary_path = out_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
