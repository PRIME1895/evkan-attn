"""Dataset loaders for matbench_steels and matbench_expt_gap via matminer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from matminer.datasets import load_dataset

from src.data.formula_parser import parse_formula

TASK_SPECS: dict[str, dict[str, Any]] = {
    "matbench_steels": {
        "expected_n": 312,
        "composition_col": "composition",
        "target_col": "yield strength",
        "unit": "MPa",
        "display_name": "Matbench Steels (Yield Strength)",
    },
    "matbench_expt_gap": {
        "expected_n": 4604,
        "composition_col": "composition",
        "target_col": "gap expt",
        "unit": "eV",
        "display_name": "Matbench Experimental Band Gap",
    },
}


def compute_mbids(dataset_name: str, n_rows: int) -> list[str]:
    """Generate canonical Matbench IDs matching ``matbench.data_ops.load``."""
    id_n_zeros = math.floor(math.log(n_rows, 10)) + 1
    prefix = dataset_name.replace("matbench", "mb").replace("_", "-")
    return [f"{prefix}-{i + 1:0{id_n_zeros}d}" for i in range(n_rows)]


def load_task_dataframe(dataset_name: str) -> pd.DataFrame:
    """Load a Matbench composition task via matminer, assert counts, and parse formulas."""
    if dataset_name not in TASK_SPECS:
        raise ValueError(f"Unsupported dataset {dataset_name!r}; expected one of {list(TASK_SPECS)}")

    spec = TASK_SPECS[dataset_name]
    raw_df = load_dataset(dataset_name).reset_index(drop=True)

    expected_n = spec["expected_n"]
    if len(raw_df) != expected_n:
        raise AssertionError(f"{dataset_name}: expected N={expected_n}, got N={len(raw_df)}")

    comp_col = spec["composition_col"]
    target_col = spec["target_col"]
    if raw_df[comp_col].isna().any() or raw_df[target_col].isna().any():
        raise AssertionError(f"{dataset_name}: unexpected missing values in raw dataset")

    mbids = compute_mbids(dataset_name, len(raw_df))
    parsed_list = [parse_formula(str(formula)) for formula in raw_df[comp_col]]

    for pf in parsed_list:
        if not np.isclose(sum(pf.fractions), 1.0, rtol=1e-9, atol=1e-12):
            raise AssertionError(f"Fraction normalization check failed for {pf.raw_formula}")

    df = pd.DataFrame(
        {
            "mbid": mbids,
            "formula": raw_df[comp_col].astype(str).tolist(),
            "target": raw_df[target_col].astype(float).to_numpy(),
            "pairs": [pf.pairs for pf in parsed_list],
            "elements": [pf.elements for pf in parsed_list],
            "fractions": [pf.fractions for pf in parsed_list],
            "atomic_numbers": [pf.atomic_numbers for pf in parsed_list],
            "n_elements": [len(pf.elements) for pf in parsed_list],
            "reduced_formula": [pf.reduced_formula for pf in parsed_list],
        }
    )
    return df
