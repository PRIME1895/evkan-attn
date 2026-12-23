# EvKAN-Attn: Uncertainty-Aware Kolmogorov–Arnold Composition Attention Networks for Sustainable Inverse Materials Design

Interdisciplinary project covering **23CHY115 — Introduction to Materials Informatics** and **User Interface Design (HTML5, CSS3, Vanilla JavaScript)**.

- **Team:** `[Student Name(s)]` | `[Roll Number(s)]`
- **Advisor:** `[Faculty Name]` | `[Department / Semester]`

## Repository Structure

```text
Ev-KAN/
├── configs/        # Pinned Phase 0–5 JSON experiment configurations
├── data/           # Curated Matbench/Matminer caches, fold subset, Mat2Vec, elements.json
├── docs/           # REPORT.md, UID.md, VIVA_NOTES.md, SLIDES_AND_DEMO.md, EDA.md
├── src/
│   ├── data/       # Formula parsing, Matbench/Matminer loading, Magpie featurization
│   ├── models/     # Baselines (RF/XGB/CrabNet/EWKAN-style), KAN, EvKAN-Attn, Deep Ensemble
│   ├── train/      # Evidential Student-t NLL loss, training loops, reproducibility helpers
│   ├── eval/       # CV metrics, UQ calibration, OOD & stress tests, interpretability, plots
│   ├── design/     # Sustainability scoring, SMACT neutrality, pymoo NSGA-II optimizer
│   └── api/        # FastAPI /health & /predict service + static web serving
├── web/            # Pure HTML5/CSS3/Vanilla JS workbench + offline precomputed JSONs
├── tests/          # Automated Python and Node.js test suites (66 tests)
├── results/        # JSON summaries, predictions CSVs, figures, gitignored checkpoints
├── scripts/        # CLI entrypoints
├── PROGRESS.md     # Phased execution log
└── requirements.txt
```

## Fresh-Clone Setup & Reproduction Commands

Requires **Python 3.12** (`configs/phase0_env.json` documents why Python 3.12 is used instead of system 3.14 or legacy `matbench==0.6` pins) and **Node.js** (for JS parser parity verification):

```bash
# 1. Create environment and install pinned dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Verify reproduced 5-fold splits match Matbench v0.1 validation & run EDA
.venv/bin/python scripts/verify_matbench_folds.py
.venv/bin/python -m scripts.run_eda

# 3. Train and benchmark all 5 baseline models (Dummy, RF, XGBoost, CrabNet Reimpl, EWKAN-style)
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m src.train.run_baselines

# 4. Evaluate 3-seed EvKAN-Attn, ablations, Deep Ensemble, OOD, stress tests, and plots
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.run_eval --stage all

# 5. Build elements sustainability database & run NSGA-II inverse optimization
.venv/bin/python -m scripts.build_elements_db
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.run_design

# 6. Run complete Python + JavaScript verification test suite
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/pytest

# 7. Launch interactive web workbench + FastAPI backend
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/uvicorn src.api.app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/ (or serve static files on another port for Offline Mode):
# python3 -m http.server 8001 --directory web
```

*(Optionally run `CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.profile_evkan_phase3` to reproduce Phase 3 single-fold VRAM/timing profiling.)*

## Key Documentation
- **Final Technical Report & Abstract/Reference Audit:** [docs/REPORT.md](docs/REPORT.md)
- **User Interface Design Deliverable:** [docs/UID.md](docs/UID.md)
- **Viva Questions & Module Explanations:** [docs/VIVA_NOTES.md](docs/VIVA_NOTES.md)
- **Presentation Slides & 5-Min Demo Script:** [docs/SLIDES_AND_DEMO.md](docs/SLIDES_AND_DEMO.md)
- **Exploratory Data Analysis Report:** [docs/EDA.md](docs/EDA.md)
- **Execution History:** [PROGRESS.md](PROGRESS.md)
