"""Verify reproduced Matbench v0.1 5-fold splits against official validation JSON.

This script reproduces the official Matbench v0.1 regression splits for
``matbench_steels`` and ``matbench_expt_gap`` using ``matminer`` and
``sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=18012019)``
and verifies exact ID-by-ID equality against Matbench's upstream
``matbench_v0.1_validation.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

from matminer.datasets import load_dataset
from sklearn.model_selection import KFold

OFFICIAL_VALIDATION_URL = (
    "https://raw.githubusercontent.com/materialsproject/matbench/"
    "main/matbench/matbench_v0.1_validation.json"
)
TARGET_TASKS = ("matbench_steels", "matbench_expt_gap")
EXPECTED_COUNTS = {
    "matbench_steels": 312,
    "matbench_expt_gap": 4604,
}
OFFICIAL_KFOLD_PARAMS = {
    "n_splits": 5,
    "shuffle": True,
    "random_state": 18012019,
}


def compute_mbids(dataset_name: str, n_rows: int) -> list[str]:
    """Generate Matbench IDs matching ``matbench.data_ops.load``."""
    id_n_zeros = math.floor(math.log(n_rows, 10)) + 1
    prefix = dataset_name.replace("matbench", "mb").replace("_", "-")
    return [f"{prefix}-{i + 1:0{id_n_zeros}d}" for i in range(n_rows)]


def reproduce_kfold_splits(dataset_name: str) -> tuple[int, dict[str, dict[str, list[str]]]]:
    """Load a dataset via matminer and reproduce Matbench v0.1 5-fold splits."""
    df = load_dataset(dataset_name)
    n_rows = len(df)
    mbids = compute_mbids(dataset_name, n_rows)

    kfold = KFold(**OFFICIAL_KFOLD_PARAMS)
    splits: dict[str, dict[str, list[str]]] = {}
    for fold_idx, (train_ix, test_ix) in enumerate(kfold.split(df)):
        splits[f"fold_{fold_idx}"] = {
            "train": [mbids[i] for i in train_ix],
            "test": [mbids[i] for i in test_ix],
        }
    return n_rows, splits


def download_official_validation(cache_path: Path, refresh: bool = False) -> tuple[dict[str, Any], str]:
    """Download Matbench v0.1 official validation JSON (gzip-compressed) and compute SHA-256."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if refresh or not cache_path.exists():
        req = urllib.request.Request(
            OFFICIAL_VALIDATION_URL,
            headers={"Accept-Encoding": "gzip", "User-Agent": "evkan-attn-verifier/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                import gzip

                raw = gzip.decompress(raw)
        cache_path.write_bytes(raw)
    else:
        raw = cache_path.read_bytes()

    sha256 = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), sha256


def verify_and_export(
    root: Path,
    refresh_official: bool = False,
) -> dict[str, Any]:
    """Verify reproduced folds against official Matbench validation splits and save artifacts."""
    external_json = root / "data" / "external" / "matbench_v0.1_validation.json"
    subset_path = root / "data" / "matbench_v0.1_validation_subset.json"
    report_path = root / "results" / "phase0_fold_verification.json"

    if external_json.exists() and not refresh_official:
        official_full, sha256 = download_official_validation(external_json, refresh=False)
        subset_payload = _extract_subset(official_full, sha256)
        subset_path.write_text(json.dumps(subset_payload, indent=2) + "\n", encoding="utf-8")
    elif refresh_official or not subset_path.exists():
        official_full, sha256 = download_official_validation(external_json, refresh=refresh_official)
        subset_payload = _extract_subset(official_full, sha256)
        subset_path.write_text(json.dumps(subset_payload, indent=2) + "\n", encoding="utf-8")
    else:
        subset_payload = json.loads(subset_path.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "official_source": OFFICIAL_VALIDATION_URL,
        "official_validation_sha256": subset_payload["source_sha256"],
        "kfold_params": OFFICIAL_KFOLD_PARAMS,
        "tasks": {},
    }

    for task_name in TARGET_TASKS:
        n_rows, reproduced = reproduce_kfold_splits(task_name)
        expected_n = EXPECTED_COUNTS[task_name]
        if n_rows != expected_n:
            raise AssertionError(f"{task_name}: expected {expected_n} rows, got {n_rows}")

        official_splits = subset_payload["splits"][task_name]
        if list(reproduced.keys()) != list(official_splits.keys()):
            raise AssertionError(f"{task_name}: fold keys mismatch")

        fold_stats: dict[str, dict[str, Any]] = {}
        for fold_key, rep_fold in reproduced.items():
            off_fold = official_splits[fold_key]
            exact_train = rep_fold["train"] == off_fold["train"]
            exact_test = rep_fold["test"] == off_fold["test"]
            overlap = set(rep_fold["train"]) & set(rep_fold["test"])
            if not (exact_train and exact_test) or overlap:
                raise AssertionError(
                    f"{task_name} {fold_key} mismatch: "
                    f"exact_train={exact_train}, exact_test={exact_test}, overlap={len(overlap)}"
                )
            fold_stats[fold_key] = {
                "n_train": len(rep_fold["train"]),
                "n_test": len(rep_fold["test"]),
                "exact_train_match": exact_train,
                "exact_test_match": exact_test,
                "overlap_count": len(overlap),
            }

        summary["tasks"][task_name] = {
            "n_samples": n_rows,
            "all_folds_exact_match": True,
            "folds": fold_stats,
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _extract_subset(official_full: dict[str, Any], sha256: str) -> dict[str, Any]:
    """Extract only target tasks from the 46 MB Matbench validation JSON."""
    return {
        "source_url": OFFICIAL_VALIDATION_URL,
        "source_sha256": sha256,
        "metadata": official_full["metadata"],
        "splits": {
            task: official_full["splits"][task] for task in TARGET_TASKS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download of upstream matbench_v0.1_validation.json",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    summary = verify_and_export(root, refresh_official=args.refresh)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
