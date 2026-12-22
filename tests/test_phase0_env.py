"""Phase 0 environment, CUDA, and Matbench fold-reproduction verification tests."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from scripts.verify_matbench_folds import EXPECTED_COUNTS, TARGET_TASKS, reproduce_kfold_splits

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MODULES = [
    "torch",
    "numpy",
    "pandas",
    "sklearn",
    "xgboost",
    "pymatgen",
    "matminer",
    "smact",
    "pymoo",
    "fastapi",
    "uvicorn",
    "matplotlib",
    "pytest",
    "httpx",
]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_packages_importable(module_name: str) -> None:
    """All core libraries required by EvKAN-Attn must import cleanly."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_cuda_available_and_vram_measurable() -> None:
    """PyTorch must detect the RTX 3050 CUDA device and run a tensor step."""
    import torch

    assert torch.cuda.is_available(), "Expected CUDA GPU to be available"
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(32, 64, device=device, requires_grad=True)
    w = torch.randn(64, 16, device=device, requires_grad=True)
    loss = (x @ w).pow(2).mean()
    loss.backward()
    torch.cuda.synchronize(device)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    assert peak_bytes > 0
    assert loss.isfinite().item()


def test_phase0_artifacts_exist() -> None:
    """Phase 0 config and fold verification results must exist and be valid."""
    env_cfg = json.loads((ROOT / "configs" / "phase0_env.json").read_text(encoding="utf-8"))
    fold_rep = json.loads((ROOT / "results" / "phase0_fold_verification.json").read_text(encoding="utf-8"))
    assert env_cfg["cuda_available"] is True
    assert env_cfg["matbench_protocol"]["random_state"] == 18012019
    for task in TARGET_TASKS:
        assert fold_rep["tasks"][task]["all_folds_exact_match"] is True


def test_reproduced_matbench_folds_match_official_validation() -> None:
    """Reproduced matminer+KFold splits must match Matbench's official validation file 100%."""
    subset_path = ROOT / "data" / "matbench_v0.1_validation_subset.json"
    assert subset_path.exists(), (
        "Missing data/matbench_v0.1_validation_subset.json; run scripts/verify_matbench_folds.py"
    )
    official = json.loads(subset_path.read_text(encoding="utf-8"))

    for task_name in TARGET_TASKS:
        n_rows, reproduced = reproduce_kfold_splits(task_name)
        assert n_rows == EXPECTED_COUNTS[task_name]

        expected_splits = official["splits"][task_name]
        assert list(reproduced.keys()) == [f"fold_{i}" for i in range(5)]

        all_test_ids: list[str] = []
        for fold_key in reproduced:
            rep = reproduced[fold_key]
            exp = expected_splits[fold_key]
            assert rep["train"] == exp["train"], f"{task_name} {fold_key} train mismatch"
            assert rep["test"] == exp["test"], f"{task_name} {fold_key} test mismatch"
            assert set(rep["train"]).isdisjoint(set(rep["test"]))
            assert len(rep["train"]) + len(rep["test"]) == n_rows
            all_test_ids.extend(rep["test"])

        assert len(all_test_ids) == n_rows
        assert len(set(all_test_ids)) == n_rows
