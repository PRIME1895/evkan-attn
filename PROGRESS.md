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

## Phase 2 — Baselines (Completed)

- **Modules & configs:** [seed.py](file:///home/PRIME1895/Ev-KAN/src/train/seed.py), [featurizers.py](file:///home/PRIME1895/Ev-KAN/src/data/featurizers.py), [kan.py](file:///home/PRIME1895/Ev-KAN/src/models/kan.py), [baselines.py](file:///home/PRIME1895/Ev-KAN/src/models/baselines.py), [metrics.py](file:///home/PRIME1895/Ev-KAN/src/eval/metrics.py), [run_baselines.py](file:///home/PRIME1895/Ev-KAN/src/train/run_baselines.py), [phase2_baselines.json](file:///home/PRIME1895/Ev-KAN/configs/phase2_baselines.json), [test_baselines.py](file:///home/PRIME1895/Ev-KAN/tests/test_baselines.py).
- **Important implementation labels:**
  - `crabnet_reimpl`: Faithful PyTorch reimplementation of Wang et al. (2021) (`SubCrab` with `data/mat2vec.csv`, linear + log2 `FractionalEncoder`, 3-layer 4-head Transformer, `RobustL1` loss; `11,987,206` params) since official `crabnet==2.0.8` requires Python `<3.11`.
  - `ewkan_style`: Attention-free linear-pooled composition KAN following Zu et al. (`arXiv:2604.04636v1`, 2026) (`[n, 2n+1, 1]`, `ReLU` residual + quadratic B-splines `g=5, degree=2`), with `n in {7, 16}` (`1,985` or `6,987` params) selected on inner validation and documented `AdamW` + `MSE` training (unspecified in preprint).
- **5-Fold Outer CV Results (mean ± std across 5 folds, saved in [baselines_summary.json](file:///home/PRIME1895/Ev-KAN/results/baselines/baselines_summary.json)):**
  - `matbench_steels` (MPa): `dummy_mean` MAE `229.74 ± 10.84` / RMSE `301.22 ± 23.99` / $R^2$ `-0.009 ± 0.006`; `magpie_rf` MAE `106.59 ± 13.98` / RMSE `154.13 ± 30.82` / $R^2$ `0.725 ± 0.116`; `magpie_xgb` MAE `104.93 ± 18.60` / RMSE `155.62 ± 35.11` / $R^2$ `0.724 ± 0.104`; `crabnet_reimpl` MAE `136.74 ± 26.49` / RMSE `206.89 ± 36.68` / $R^2$ `0.515 ± 0.148` (`314.6 MiB` VRAM); `ewkan_style` MAE `126.23 ± 12.22` / RMSE `186.79 ± 17.04` / $R^2$ `0.601 ± 0.103` (`32.5 MiB` VRAM).
  - `matbench_expt_gap` (eV): `dummy_mean` MAE `1.1435 ± 0.0347` / RMSE `1.4438 ± 0.0791` / $R^2$ `-0.0024 ± 0.0018`; `magpie_rf` MAE `0.4441 ± 0.0207` / RMSE `0.8177 ± 0.0700` / $R^2$ `0.676 ± 0.049`; `magpie_xgb` MAE `0.4194 ± 0.0174` / RMSE `0.7962 ± 0.0663` / $R^2$ `0.693 ± 0.045`; `crabnet_reimpl` MAE `0.4644 ± 0.0467` / RMSE `0.9860 ± 0.0871` / $R^2$ `0.532 ± 0.056` (`326.1 MiB` VRAM); `ewkan_style` MAE `0.5562 ± 0.0238` / RMSE `1.0357 ± 0.0940` / $R^2$ `0.484 ± 0.057` (`33.5 MiB` VRAM).
- **Verification:** `pytest` passed (`44/44` tests).

## Phase 3 — EvKAN-Attn Model (Completed)

- **Model & training modules:** [evkan_attn.py](file:///home/PRIME1895/Ev-KAN/src/models/evkan_attn.py), [losses.py](file:///home/PRIME1895/Ev-KAN/src/train/losses.py), [trainer.py](file:///home/PRIME1895/Ev-KAN/src/train/trainer.py), [phase3_evkan_attn.json](file:///home/PRIME1895/Ev-KAN/configs/phase3_evkan_attn.json), [profile_evkan_phase3.py](file:///home/PRIME1895/Ev-KAN/scripts/profile_evkan_phase3.py), [test_evkan_attn.py](file:///home/PRIME1895/Ev-KAN/tests/test_evkan_attn.py).
- **Architecture highlights:**
  - `152,420` trainable parameters (vs `11,987,206` in CrabNet reimpl; parameter-matched `MLP` ablation has `153,284` params).
  - L2-normalized frozen `Mat2Vec` projection + learned residual element embedding (`d_elem=32`) concatenated with continuous linear+$\log_{10}$ `SinusoidalFractionEncoding` (`d_frac=32`), 2-layer 4-head composition-restricted masked self-attention with custom cubic De Boor `KANLinear` feed-forward blocks (`grid_size=5, spline_degree=3, base_activation="silu"`), fraction-weighted pooling, and NIG evidential KAN head $(\gamma, \nu, \alpha, \beta)$ with `softplus + eps` positivity and $\alpha > 1 + \varepsilon$.
  - Student-t marginal NLL verified numerically against `scipy.stats.t.logpdf`, plus evidence regularizer $|y-\gamma|(2\nu+\alpha)$ tuned over $\lambda \in \{0.001, 0.005, 0.01, 0.05, 0.1\}$ strictly on inner validation NLL.
- **Fold-0 Hardware & Sanity Profile ([phase3_profile.json](file:///home/PRIME1895/Ev-KAN/results/phase3_profile.json)):**
  - `matbench_steels` fold 0: `152,420` params, peak VRAM `65.18 MiB`, `20.81s` (5-$\lambda$ search), selected $\lambda=0.01$, fold-0 test MAE `125.40` MPa / $R^2$ `0.6353`.
  - `matbench_expt_gap` fold 0: `152,420` params, peak VRAM `73.64 MiB`, `88.42s` (5-$\lambda$ search), selected $\lambda=0.001$, fold-0 test MAE `0.4271` eV / $R^2$ `0.5214`.
- **Verification:** `pytest` passed (`52/52` tests, including output constraints, padding mask zero-attention & invariance, permutation invariance, exact `scipy` NLL match, $\sigma_y^2$ variance unscaling, 16-sample overfit on GPU, and ablation variant parity).

## Phase 4 — Comprehensive Evaluation (Completed)

- **Modules & configs:** [uncertainty.py](file:///home/PRIME1895/Ev-KAN/src/eval/uncertainty.py), [ensemble.py](file:///home/PRIME1895/Ev-KAN/src/models/ensemble.py), [ood_and_stress.py](file:///home/PRIME1895/Ev-KAN/src/eval/ood_and_stress.py), [interpretability.py](file:///home/PRIME1895/Ev-KAN/src/eval/interpretability.py), [plotting.py](file:///home/PRIME1895/Ev-KAN/src/eval/plotting.py), [run_eval.py](file:///home/PRIME1895/Ev-KAN/scripts/run_eval.py), [phase4_eval.json](file:///home/PRIME1895/Ev-KAN/configs/phase4_eval.json), [test_eval.py](file:///home/PRIME1895/Ev-KAN/tests/test_eval.py).
- **3-Seed 5-Fold `EvKAN-Attn` (`152,420` params, saved in [eval_summary.json](file:///home/PRIME1895/Ev-KAN/results/eval/eval_summary.json)):**
  - `matbench_steels`: MAE `110.47 ± 16.39` MPa (`seed 42`: `108.37 ± 15.74`), RMSE `162.45 ± 30.90` MPa, $R^2$ `0.695 ± 0.110`, Student-t NLL `6.481`, peak VRAM `66.46 MiB`. Beats `CrabNet Reimpl` (`136.74`) and `EWKAN-style` (`126.23`), closely trailing `Magpie XGBoost` (`104.93`).
  - `matbench_expt_gap`: MAE `0.4303 ± 0.0329` eV (`seed 42` clipped MAE `0.4157` eV; metals `0.1828` eV vs non-metals `0.6806` eV), RMSE `0.9731 ± 0.0982` eV, $R^2$ `0.541 ± 0.081`, NLL `-0.390`, peak VRAM `74.93 MiB`. Beats `CrabNet Reimpl` (`0.4644`), `EWKAN-style` (`0.5562`), and `Magpie RF` (`0.4441`), while `Magpie XGBoost` leads in RMSE/`R²` (`0.796` / `0.693`).
- **Ablations (seed 42, 5 folds):** Removing fraction encoding (`136.94` MPa / `0.4644` eV) or attention (`123.45` MPa / `0.4443` eV) consistently hurts accuracy; parameter-matched `MLP` (`153,284` params) matches overall accuracy (`107.68` MPa / `0.4243` eV), and pure `MSE` improves band-gap $R^2$ (`0.627` vs `0.564`) at the cost of losing UQ.
- **UQ vs. 5-Member Deep Ensemble (`758,890` params):**
  - `matbench_steels`: Deep Ensemble achieves lower MAE (`104.84` vs `110.47`), NLL (`6.318` vs `6.564`), and ECE (`0.037` vs `0.158`).
  - `matbench_expt_gap`: `EvKAN-Attn` achieves much better MAE (`0.4303` vs `0.5832` eV), NLL (`-0.477` vs `+0.703`), and Student-t ECE (`0.083` vs `0.137`, 95% coverage `89.73%`), while the ensemble has tighter ranking (`AUSE 0.084` vs `0.244`, Spearman `0.840` vs `0.708`).
- **OOD & Stress Tests (with Meinert et al. 2023 caveat):** Deep Ensemble raises $\sigma_{\text{epi}}$ reliably on all 4 OOD splits (`AUROC 0.680–0.795`); `EvKAN-Attn` raises $\sigma_{\text{epi}}$ on `Gap: Leave-Halides-Out` (`ratio 1.36, p=1.46e-6`) and `Steels: Leave-Cluster-Out` (`AUROC 0.661, p=4.74e-3`) but fails on `Gap: Leave-Te-Out` (`ratio 0.72, AUROC 0.478`), and label noise inflates both $\sigma_{\text{ale}}$ and $\sigma_{\text{epi}}$—empirically supporting Meinert et al. (2023). Subsampling (`20% -> 100%`) improves MAE and reduces $\sigma_{\text{epi}}$ on both tasks.
- **Interpretability & Figures:** Saved 7 figures in `results/figures/` and spline JSONs (`results/eval/splines_*.json`).
- **Verification:** `pytest` passed (`57/57` tests).
- **Phase 5 Approved (`Phase 5 -> Completed`):** Implemented sustainability-constrained NSGA-II inverse design.

### Phase 5 — Sustainability-Constrained Inverse Design (`Completed`)
- **Modules & configs:** [build_elements_db.py](file:///home/PRIME1895/Ev-KAN/scripts/build_elements_db.py), [elements.json](file:///home/PRIME1895/Ev-KAN/data/elements.json), [sustainability.py](file:///home/PRIME1895/Ev-KAN/src/design/sustainability.py), [charge_neutrality.py](file:///home/PRIME1895/Ev-KAN/src/design/charge_neutrality.py), [optimizer.py](file:///home/PRIME1895/Ev-KAN/src/design/optimizer.py), [run_design.py](file:///home/PRIME1895/Ev-KAN/scripts/run_design.py), [phase5_design.json](file:///home/PRIME1895/Ev-KAN/configs/phase5_design.json), [test_design.py](file:///home/PRIME1895/Ev-KAN/tests/test_design.py).
- **Database & Constraints:** Built `118`-element [elements.json](file:///home/PRIME1895/Ev-KAN/data/elements.json) with documented SMACT `HHI_reserve` (`missing=41`), `crustal_abundance_ppm` (`missing=32`), curated toxicity flags, and adjustable weighted scoring $S(\mathbf{x}) = \sum f_i S(e_i)$ (`0.4 / 0.3 / 0.3` default). Enforced Fe-based training `[min, max]` bounded-simplex repair for steels and SMACT oxidation-state + Pauling electronegativity charge neutrality (`2–4` elements, `76` stable training elements) for semiconductors.
- **NSGA-II Pareto Results (GPU `cuda:0`, `24.68s`, surrogate `seed=42, fold=0`, saved in [design_summary.json](file:///home/PRIME1895/Ev-KAN/results/design/design_summary.json) & [pareto_fronts.png](file:///home/PRIME1895/Ev-KAN/results/figures/pareto_fronts.png)):**
  - `matbench_steels` (`maximize` default): `43` deduplicated Pareto candidates (`in_training_data=0`), up to `2456.15` MPa ($\sigma_{\text{epi}}=30.43$ MPa, $S=0.1344$) and down to $S=0.07696$; `target=2000 MPa` option: `60` candidates (lowest error `0.013` MPa).
  - `matbench_expt_gap` (`target=1.34 eV`): `160/160` final population charge-neutral feasible, `60` deduplicated candidates (`in_training_data=0`), lowest error `0.00038` eV (`Sb4MoN4`, `1.3404` eV) and lowest risk $S=0.02809$ (`AlSiO6`), all labeled **`computational, not experimentally validated`** and exported to [pareto_steels.json](file:///home/PRIME1895/Ev-KAN/web/data/pareto_steels.json) and [pareto_gap.json](file:///home/PRIME1895/Ev-KAN/web/data/pareto_gap.json).
- **Verification:** `pytest` passed (`63/63` tests).
- **Awaiting user approval before starting Phase 6 (Web Workbench & UID Documentation).**
