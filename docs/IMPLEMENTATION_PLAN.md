# EvKAN-Attn Implementation Plan, Risk Register & Time Estimate

**Project:** EvKAN-Attn: Uncertainty-Aware Kolmogorov–Arnold Composition Attention Networks for Sustainable Inverse Materials Design with an Interactive Web Workbench  
**Courses:** 23CHY115 (Introduction to Materials Informatics) & User Interface Design (HTML5, CSS3, Vanilla JS)  
**Target Hardware (Observed in Phase 0):**
- **OS / Kernel:** Arch Linux (`x86_64`, Linux `6.18.70-1-lts`)
- **CPU / RAM:** 12th Gen Intel Core i5-12500H (12 cores / 16 threads), 15 GiB RAM
- **GPU / VRAM:** NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB (4 GiB) VRAM
- **Driver / CUDA:** NVIDIA Driver `620.85.02`, CUDA UMD `13.5` (no local `nvcc`; PyTorch Linux wheels bundle CUDA runtime + cuDNN)

---

## 1. Environment & Compatibility Decision

PyPI metadata resolution revealed three hard constraints:
1. System Python `3.14.10` is unsupported by `smact==4.0.2` (`requires_python >=3.11,<3.14`).
2. `matbench==0.6` pins `matminer==0.7.4`, `scipy==1.7.3`, `monty==2022.4.26`, and `scikit-learn==1.0.1` (from 2021–2022), which conflict with modern `matminer==0.10.1`, `smact==4.0.2`, `pymatgen>=2024`, `torch`, and GCC 16 / Python 3.12.
3. `crabnet==2.0.8` requires `python >=3.7,<3.11`.

**Resolution for Phase 0 (aligned with Master Prompt fallback):**
- Create `.venv` using **Python 3.12.15** (`cpython-3.12`) with pinned versions of `torch` (CUDA-enabled), `numpy`, `pandas<3`, `scikit-learn`, `xgboost`, `pymatgen`, `matminer>=0.10.1`, `smact>=4.0`, `pymoo`, `fastapi`, `uvicorn`, `matplotlib`, `pytest`, and `httpx`.
- Load `matbench_steels` ($N=312$) and `matbench_expt_gap` ($N=4,604$) via `matminer.datasets.load_dataset`, assign official Matbench IDs (`mb-steels-XXX`, `mb-expt-gap-XXXX`), reproduce the official 5-fold splits via `sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=18012019)` (matching `materialsproject/matbench/scripts/mvb01_generate_validation.py`), and **verify 100% fold-index identity against Matbench's official `matbench_v0.1_validation.json`**.
- For CrabNet in Phase 2, either run official `crabnet` in an isolated legacy Python 3.10 auxiliary environment (if compatible with the driver) or implement a clearly labelled faithful PyTorch reimplementation inside `.venv` (to be confirmed with the user at the Phase 0 checkpoint).

---

## 2. Repository Layout

```text
Ev-KAN/
├── configs/        # YAML/JSON configs for splits, baselines, EvKAN-Attn, ablations, NSGA-II
├── data/           # Cached dataset snapshots, validation reference subset, elements.json
├── docs/           # IMPLEMENTATION_PLAN.md, VIVA_NOTES.md, EDA.md, UID.md, REPORT.md, SLIDES.md
├── src/
│   ├── data/       # Dataset loaders, formula parser, Magpie featurizer, PyTorch Dataset/collator
│   ├── models/     # Baselines (RF/XGB/CrabNet/EWKAN-style), KANLinear, EvKANAttn, DeepEnsemble
│   ├── train/      # Seeding, Evidential NIG loss + regularizer, training loops, checkpoints
│   ├── eval/       # 5-fold metrics, calibration, sparsification, OOD splits, stress tests, plots
│   ├── design/     # Sustainability scoring S(e), pymoo NSGA-II inverse optimization + repair
│   └── api/        # FastAPI backend (/health, /predict) serving trained checkpoints
├── web/            # Pure HTML5 / CSS3 / Vanilla JS workbench + exported Pareto & spline JSONs
├── tests/          # Pytest suites (env/folds, data, model invariants, API, JS parser parity)
├── results/        # Fold predictions, per-seed metrics JSONs, peak VRAM/time logs, figures
├── scripts/        # CLI entrypoints for data prep, training, evaluation, design, export
├── PROGRESS.md     # Phase-by-phase checkpoint log
└── README.md       # Setup & single-command reproduction guide
```

---

## 3. Phased Implementation Plan

| Phase | Scope & Deliverables | Key Modules / Outputs | Gate Verification |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Machine inspection, plan/risks/time estimate, repo layout, Python 3.12 `.venv` with pinned `requirements.txt`, CUDA check, Matbench official fold reproduction & verification against `matbench_v0.1_validation.json`, initial `VIVA_NOTES.md` & `PROGRESS.md`. | `docs/IMPLEMENTATION_PLAN.md`, `requirements.txt`, `scripts/verify_matbench_folds.py`, `tests/test_phase0_env.py` | CUDA check passes; all 5 train/test folds on both datasets match `matbench_v0.1_validation.json` 100%; `pytest` passes. |
| **Phase 1** | Formula parser (`pymatgen`), strict normalization ($\sum f_i = 1$), official 5-fold outer splits + deterministic inner validation split, leak-free train-only scaler fitting, EDA report (`steels` $N=312$, `expt_gap` $N=4,604$, zero-gap share, duplicates, element stats). | `src/data/`, `docs/EDA.md`, `results/eda/`, `tests/test_data.py` | Assert $N=312$ & $N=4604$, parser edge cases (brackets/decimals/invalid), fraction sum = 1, zero train/test overlap. |
| **Phase 2** | Baselines across official 5-fold splits: Dummy Mean, Magpie + Random Forest, Magpie + XGBoost, CrabNet (official or clearly labelled reimplementation), EWKAN-style composition KAN (linear fraction-weighted pooling, grounded in Zu et al. 2026). Record MAE, RMSE, $R^2$ per fold (mean $\pm$ std). | `src/models/baselines.py`, `src/train/run_baselines.py`, `results/baselines/`, `tests/test_baselines.py` | Zero test leakage; Magpie features fit/imputed cleanly; all baseline tables saved with exact configs. |
| **Phase 3** | EvKAN-Attn architecture: element embedding + sinusoidal fraction encoding, masked composition-restricted multi-head self-attention (padding masked, permutation-invariant), clean custom `KANLinear` (SiLU residual + trainable De Boor B-spline basis), fraction-weighted pooling, Deep Evidential Regression head $(\gamma, \nu, \alpha, \beta)$ with target-scale variance unscaling, Amini et al. (2020) Student-t NLL + evidence regularizer tuned on inner val only. | `src/models/kan.py`, `src/models/evkan_attn.py`, `src/train/losses.py`, `src/train/trainer.py`, `tests/test_evkan_attn.py` | Tests for output constraints ($\nu>0, \alpha>1, \beta>0$), padding invariance, permutation invariance, finite gradients, 16-sample overfit, VRAM $< 1.5$ GB. |
| **Phase 4** | Multi-seed (3 seeds) 5-fold evaluation vs all baselines; ablations (no attention, MLP parity, MSE head, no fraction encoding); uncertainty evaluation (coverage, calibration, NLL, sparsification, $|\text{err}|$-uncertainty correlation vs Deep Ensemble); OOD leave-element/cluster-out tests; noise & subsampling stress tests; metal vs non-metal band gap breakdown + non-negative display clipping; attention heatmaps & B-spline curves; carry Meinert et al. (2023) caveat. | `src/eval/`, `scripts/run_eval.py`, `results/eval/`, `results/figures/`, `web/data/splines_*.json` | Full JSON/CSV traceability of every metric and figure; statistical checks and OOD epistemic behavior documented honestly. |
| **Phase 5** | Build documented `data/elements.json` (`HHI_R`, crustal abundance from `smact`, documented toxicity flags, missing marked explicitly); adjustable weighted $S(e)$; NSGA-II (`pymoo`) with 3 minimization objectives, custom `Repair` ($\sum f_i=1, f_i \ge 0$), steels (maximize default + target mode option, Fe-based & training-range constrained) and band gap (1.34 eV target, max elements, training elements, SMACT/pymatgen charge neutrality); deduplication, training-overlap flagging, `computational, not experimentally validated` labeling; export to `web/data/pareto_*.json`. | `src/design/`, `data/elements.json`, `web/data/pareto_steels.json`, `web/data/pareto_gap.json`, `tests/test_design.py` | All Pareto solutions feasible ($\sum f_i=1$), charge-neutrality tested for gap, deduplicated, labeled, and cross-checked against training set. |
| **Phase 6** | FastAPI backend (`GET /health`, `POST /predict`) + pure semantic HTML5 / CSS3 / Vanilla JS workbench (no frameworks or chart libs): live regex formula composer, task selector, sustainability sliders, dual uncertainty bars, risk-tier element badges (color + text label), Canvas/DOM interactive Pareto chart + sortable table, B-spline sensitivity viewer, About/Limitations page, offline mode fallback (no fabricated predictions), light/dark themes, WCAG AA & keyboard accessibility, `docs/UID.md` (with blank user test result slots), JS parser parity tests matching Python parser. | `src/api/`, `web/`, `docs/UID.md`, `tests/test_api.py`, `tests/test_js_parser.mjs` (or node test) | API tests pass; JS parser matches Python parser across shared formula corpus; offline & error/empty/loading states verified visually/via checks. |
| **Phase 7** | `README.md` with single-command workflows, `docs/REPORT.md` (complete academic report + Meinert et al. 2023 caveat + strictly grounded tables/figures), publisher/DOI audit of all 7 abstract references, abstract claim-vs-evidence diff list, slides outline + 5-minute demo script, student/advisor placeholders preserved. | `README.md`, `docs/REPORT.md`, `docs/SLIDES_AND_DEMO.md`, `docs/ABSTRACT_AUDIT.md`, final `PROGRESS.md` & `VIVA_NOTES.md` | Fresh-clone reproduction verified; full test suite passes; every number traced to `results/`. |

---

## 4. Risk Register & Mitigations

| # | Risk | Likelihood / Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| 1 | **`matbench` / `crabnet` Python version & legacy pin conflicts** (`scipy==1.7.3`, `sklearn==1.0.1` fail on Python 3.12 + GCC 16) | **High / High** | Use Python 3.12 `.venv` with `matminer>=0.10.1` + `smact>=4.0` and verify 100% fold-index identity against Matbench's official `matbench_v0.1_validation.json`. Address CrabNet cleanly via isolated Python 3.10 check or clearly labelled PyTorch reimplementation. |
| 2 | **4 GiB VRAM limit on RTX 3050 Laptop GPU** | **Medium / Medium** | Keep EvKAN-Attn compact ($d_{\text{model}} \in [64, 128]$, 2–3 attention layers, small B-spline grid), batch size 32–64, profile `torch.cuda.max_memory_allocated()`, keep peak VRAM well under 1.5 GB. |
| 3 | **Small-sample overfitting on `matbench_steels` ($N=312$)** & strong tree baselines (RF/XGBoost on Magpie) | **High / Medium** | Tune hyperparameters & $\lambda$ strictly on inner validation split; use weight decay + compact KAN parameter budget; report honestly if Magpie XGBoost/RF outperforms neural baselines on $N=312$ tabular alloys and analyze inductive bias differences. |
| 4 | **Evidential Regression instability & Meinert et al. (2023) heuristic limitation** | **High / High** | Enforce strict positivity via `softplus(.) + eps` (`alpha` shifted by `+1 + eps`), scale target variance analytically by $\sigma_y^2$, tune $\lambda$ on validation NLL/calibration, benchmark directly against a Deep Ensemble, and explicitly report Meinert et al. (2023) caveats. |
| 5 | **Accidental data leakage** (scalers, Magpie `impute_nan`, element ranges, OOD) | **Medium / High** | Strict per-fold training-only fit transforms; automated assertions verifying zero index overlap and scaler state isolation. |
| 6 | **Missing / inconsistent sustainability metadata** (`HHI_R`, toxicity) | **Medium / Medium** | Extract `HHI_R` and `crustal_abundance` programmatically from `smact.Element`, explicitly record units/normalization/sources in `data/elements.json`, mark missing fields as `null`, and document toxicity flags from authoritative lists (e.g., RoHS/EU critical & heavy metals). |
| 7 | **NSGA-II infeasible stoichiometry or slow runtime** | **Medium / Medium** | Implement pymoo `Repair` for simplex normalization ($\sum f_i=1, f_i \ge 0$) and sparsity clamping, restrict search space to training elements/bounds, batch surrogate forward passes on GPU, and enforce SMACT/pymatgen oxidation-state neutrality for semiconductors. |
| 8 | **Python (`pymatgen`) vs JS regex parser mismatch** | **Medium / Medium** | Build a shared JSON test fixture of valid, nested-bracket, decimal, hydrate/space, and malformed formulas verified identically in `pytest` and Node/JS tests. |
| 9 | **Abstract citation or claim discrepancies** | **Medium / High** | Audit all 7 citations in `DOC-20261121-WA0032.pdf` against CrossRef/DOIs in Phase 7 without silent replacements, and document any empirical deviations transparently. |

---

## 5. Time Estimate

*Estimated wall-clock time across engineering, GPU/CPU training, evaluation, and verification:*
- **Phase 0 (Plan, Environment, Fold Verification):** ~30–45 min
- **Phase 1 (Data Pipeline, Parsers, EDA):** ~45–60 min
- **Phase 2 (Baselines: Dummy, RF, XGBoost, CrabNet, EWKAN-style on 5 folds):** ~1.5–2.5 hours (including Matminer Magpie featurization + neural training across 5 folds × 2 tasks)
- **Phase 3 (EvKAN-Attn Implementation & Invariant Tests):** ~1.5–2 hours
- **Phase 4 (Full 3-Seed Evaluation, Ablations, Ensemble, OOD, Stress Tests, Interpretability):** ~3–4.5 hours (mostly 5-fold × 3-seed GPU training & ablations across both datasets)
- **Phase 5 (Sustainability DB & NSGA-II Inverse Design):** ~1–1.5 hours
- **Phase 6 (FastAPI + Pure HTML/CSS/JS Workbench + `UID.md` + Parity Tests):** ~2–3 hours
- **Phase 7 (Reference Audit, Report, Abstract Alignment, Slides & Final QA):** ~1.5–2 hours
- **Total Estimated Time:** **~11.5–16.5 hours** across the 8 phased checkpoints.
