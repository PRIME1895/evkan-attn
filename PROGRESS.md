# Project Progress (`PROGRESS.md`)

## Phase 0 — Plan and Environment (Completed)

- **Machine & CUDA inspection:**
  - OS: Arch Linux (`Linux-6.18.70-1-lts-x86_64-with-glibc2.44`)
  - CPU / RAM: 12th Gen Intel Core i5-12500H (12 cores / 16 logical CPUs), 15 GiB RAM
  - GPU / VRAM: NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` physical VRAM; `3790.0 MiB` CUDA-usable reported by PyTorch), driver `620.85.02`, CUDA UMD `13.5`, PyTorch CUDA runtime `13.2` (`torch==2.16.0+cu132`)
- **Compatibility findings & resolution:**
  - System Python (`3.14.10`) conflicts with `SMACT==4.0.2` (`requires_python >=3.11,<3.14`).
  - `matbench==0.6` hard-pins legacy dependencies (`matminer==0.7.4`, `scipy==1.7.3`, `scikit-learn==1.0.1`, `monty==2022.4.26`) incompatible with `SMACT==4.0.2`, modern `matminer==0.10.1`, `torch==2.16.0`, and Python 3.12 + GCC 16.
  - Provisioned a Python `3.12.15` virtual environment (`.venv`) with all versions pinned in `requirements.txt` and `configs/phase0_env.json`.
  - Reproduced Matbench v0.1's official 5-fold splits via `matminer.datasets.load_dataset` + `KFold(n_splits=5, shuffle=True, random_state=18012019)` in `scripts/verify_matbench_folds.py`. Verified **100% exact ID-level train/test match and 0 overlap** across all 5 folds on `matbench_steels` ($N=312$) and `matbench_expt_gap` ($N=4,604$) against upstream `matbench_v0.1_validation.json` (saved subset in `data/matbench_v0.1_validation_subset.json` and verification log in `results/phase0_fold_verification.json`).
- **Planning & documentation:**
  - Authored `docs/IMPLEMENTATION_PLAN.md` (phased roadmap, 9-item risk register, time estimate) and Phase 0 entries in `docs/VIVA_NOTES.md`.
- **Verification:** `pytest tests/test_phase0_env.py` passed (`17/17` tests).

## Phase 1 — Data Pipeline & EDA (Completed)

- **Data modules (`src/data/`):**
  - [formula_parser.py](file:///home/PRIME1895/Ev-KAN/src/data/formula_parser.py): `pymatgen`-backed formula parser supporting parentheses, square brackets, nested groups, and decimals while rejecting empty/malformed/dummy/zero-coefficient inputs and enforcing canonical sorting by atomic number $Z$ with $\sum f_i = 1.0$.
  - [datasets.py](file:///home/PRIME1895/Ev-KAN/src/data/datasets.py): Loads `matbench_steels` (asserted $N=312$, MPa) and `matbench_expt_gap` (asserted $N=4,604$, eV) via `matminer`, verifying zero nulls and normalized stoichiometry across all 4,916 compounds.
  - [splits.py](file:///home/PRIME1895/Ev-KAN/src/data/splits.py): Reproduces official Matbench 5-fold outer splits (`KFold(n_splits=5, shuffle=True, random_state=18012019)`) verified against `matbench_v0.1_validation_subset.json`, plus deterministic 15% inner validation splits (stratified on `target == 0.0` for `matbench_expt_gap`).
  - [scalers.py](file:///home/PRIME1895/Ev-KAN/src/data/scalers.py): Leak-free `TargetScaler` (with analytical `unscale_std` and `unscale_variance` scaling by $\sigma_y^2$) and `FeatureScaler`.
- **Exploratory Data Analysis (`scripts/run_eda.py`, `docs/EDA.md`):**
  - Generated [eda_summary.json](file:///home/PRIME1895/Ev-KAN/results/eda/eda_summary.json), [EDA.md](file:///home/PRIME1895/Ev-KAN/docs/EDA.md), and 3 plots in `results/eda/`.
  - Key findings: `53.21%` (`2,450/4,604`) of `matbench_expt_gap` are zero-gap metals; steels average `11.72` elements/compound with `Co`, `Ni`, `Mo` in 100% of rows; `matbench_expt_gap` spans `81` unique elements and contains `3` normalized stoichiometry duplicate pairs with divergent experimental band gaps (`Cu1.8S1`/`Cu9S5`, `In1.5Cu0.5Se2.5`/`In3CuSe5`, `Te0.5Se0.5`/`TeSe`).
- **Verification:** `pytest tests/test_phase0_env.py tests/test_data.py` passed (`40/40` tests).
- **Awaiting user approval before starting Phase 2 (Baselines).**
