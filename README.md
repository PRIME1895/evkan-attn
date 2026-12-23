# EvKAN-Attn: Uncertainty-Aware Kolmogorov–Arnold Composition Attention Networks for Sustainable Inverse Materials Design

Interdisciplinary project covering **23CHY115 — Introduction to Materials Informatics** and **User Interface Design (HTML5, CSS3, Vanilla JavaScript)**.

## Repository Structure

```text
Ev-KAN/
├── configs/        # Experiment and optimization configurations
├── data/           # Curated datasets, Matbench split verification subset, elements.json
├── docs/           # Implementation plan, viva notes, EDA, UID spec, report, slides
├── src/
│   ├── data/       # Formula parsing, Matbench/Matminer loading, Magpie featurization
│   ├── models/     # Baselines, KAN layers, EvKAN-Attn, Deep Ensemble
│   ├── train/      # Evidential loss, training loops, reproducibility utilities
│   ├── eval/       # Cross-validation metrics, UQ calibration, OOD & stress tests
│   ├── design/     # Sustainability scoring & pymoo NSGA-II inverse optimization
│   └── api/        # FastAPI inference service
├── web/            # Pure HTML5/CSS3/Vanilla JS interactive workbench
├── tests/          # Automated Python and JavaScript test suites
├── results/        # Logged metrics, figures, and run configs
├── scripts/        # CLI entrypoints
├── PROGRESS.md     # Phased execution log
└── requirements.txt
```

## Setup (Phase 0)

Requires Python 3.12 (see `docs/IMPLEMENTATION_PLAN.md` and `configs/phase0_env.json` for why Python 3.12 is used instead of system 3.14 or legacy `matbench==0.6` pins):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/verify_matbench_folds.py
.venv/bin/python -m scripts.run_eda
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m src.train.run_baselines
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.profile_evkan_phase3
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.run_eval --stage all
.venv/bin/python -m scripts.build_elements_db
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.run_design
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/pytest

# Launch the interactive web workbench + FastAPI prediction server
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/uvicorn src.api.app:app --host 127.0.0.1 --port 8000
# Then open http://127.0.0.1:8000/ in your browser
# (Or run `python3 -m http.server 8001 --directory web` to preview pure Offline Mode)
```
