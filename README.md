# EvKAN-Attn: Uncertainty-Aware Kolmogorov–Arnold Composition Attention Networks for Sustainable Inverse Materials Design

An end-to-end, fully reproducible machine learning and interactive web workbench pipeline for composition-only materials property prediction, uncertainty auditing, sustainability-constrained NSGA-II inverse design, and human-in-the-loop candidate screening.

Built as an interdisciplinary academic project spanning **23CHY115 — Introduction to Materials Informatics** and **User Interface Design (HTML5, CSS3, Vanilla JavaScript)**.

| Field | Details |
|---|---|
| **Authors** | `[Student Name(s)]` (`[Roll Number(s)]`) |
| **Advisor** | `[Faculty Name]` · `[Department / Semester]` |
| **Benchmarks** | `matbench_steels` ($N = 312$, yield strength, MPa) · `matbench_expt_gap` ($N = 4,604$, band gap, eV) |
| **Model Footprint** | `152,420` trainable parameters · `66.46–74.93 MiB` peak GPU VRAM |
| **Automated Verification** | `66 / 66` Python & Node.js tests passing (`tests/`) |

---

## Core Highlights

- **Compact Composition-Only Surrogate (`EvKAN-Attn`):** Combines fixed 200-d `Mat2Vec` element embeddings with dual linear/log-scale sinusoidal atomic fraction encodings, permutation-invariant masked multi-head self-attention (zero attention on padding), De Boor cubic B-spline Kolmogorov–Arnold (`KANLinear`) feed-forward blocks, fraction-weighted pooling, and a single-pass Normal-Inverse-Gamma (NIG) evidential regression head.
- **Rigorous, Honest Benchmarking & Ablations:** Reproduced official Matbench v0.1 5-fold cross-validation splits (`100%` ID overlap verified against Matbench hashes) with strictly fold-isolated target/feature scalers, 3-seed evaluation (`42, 1042, 2042`), 4 architectural/loss ablations, a 5-member Deep Ensemble baseline, 4 OOD split evaluations, and synthetic noise/subsampling stress tests.
- **Explicit Uncertainty Auditing (Meinert et al., 2023 Caveat):** Empirically reports both strengths (`expt_gap` Spearman error correlation $\rho = 0.708$, `Leave-Halides-Out` shift detection $p = 1.46\times 10^{-6}$) and failure modes (`Leave-Te-Out` AUROC `0.478`, coupled aleatoric/epistemic inflation under target noise), avoiding overstated disentanglement claims.
- **Sustainability-Constrained Inverse Design (`NSGA-II`):** Searches over `data/elements.json` (`118` elements tracking SMACT reserve Herfindahl–Hirschman Index `HHI_R` from Gaultois & Sparks 2013, crustal abundance, and toxicity flags with explicit missing markers) to minimize target error, epistemic uncertainty, and elemental sustainability risk:
  - **Steels (`matbench_steels`):** Supports both `maximize` strength (default) and `target = 2000.0` MPa modes within fold-0 Fe-based training bounds (`43` and `60` deduplicated Pareto candidates; `0` matching training rows).
  - **Solar Absorbers (`matbench_expt_gap`, target `1.34` eV):** Enforces `2–4` non-radioactive/non-noble elements, SMACT formal oxidation-state neutrality, and Pauling electronegativity ordering (`160/160` feasible in final population; `60` deduplicated candidates; `0` in training).
- **Zero-Framework Web Workbench + FastAPI Dual Mode:** Responsive pure HTML5/CSS3/Vanilla JS interface featuring Canvas2D interactive visualizations, Light/Dark WCAG AA themes, live Formula Composer with tested Python–JS parser parity, live sustainability weight sliders, separated aleatoric/epistemic gauges, triple-cued element risk badges, and automatic **Offline Mode** over precomputed Pareto/spline JSONs.

---

## Architecture & Scientific Lineage

```text
Normalized Composition {(e_i, f_i)}   (sum f_i = 1, Z-sorted)
        │
        ├─► Fixed Mat2Vec (200-d) ──┐
        │                           ├─► Linear Projection (d_model = 64)
        └─► Sin/Cos Fraction (32-d) ┘          │
                                               ▼
                             Masked Multi-Head Self-Attention (2 layers, 4 heads)
                                    + De Boor Cubic B-Spline KAN FFN Blocks
                                               │
                                               ▼
                                Fraction-Weighted Pooling: z = Σ f_i h_i
                                               │
                                               ▼
                          Evidential KAN Head ─► (γ, ν, α, β) ─► ŷ, σ_ale, σ_epi
```

Conceptual lineage incorporates two pillars from Taylor D. Sparks' materials informatics work alongside Kolmogorov–Arnold and evidential methods:
1. **Composition-Restricted Attention & Matbench Methodology:** Wang et al. (*CrabNet*, *npj Comput. Mater.* 2021) for element-restricted self-attention over formula stoichiometries and `Mat2Vec` domain embeddings.
2. **Resource & Supply-Risk Metrics (`HHI_R`):** Gaultois, Sparks et al. (*Chem. Mater.* 2013), whose Herfindahl–Hirschman reserve concentration and crustal abundance framework underpins our `SMACT`-sourced sustainability scoring.

---

## Key Empirical Results

Summary metrics below trace directly to [`results/baselines/baselines_summary.json`](results/baselines/baselines_summary.json) and [`results/eval/eval_summary.json`](results/eval/eval_summary.json):

| Model | Params | Steels MAE (MPa) | Steels $R^2$ | Expt Gap MAE (eV) | Expt Gap $R^2$ | Notes |
|---|---:|---|---|---|---|---|
| `Dummy Mean` | `0` | `229.74 ± 10.84` | `-0.009 ± 0.006` | `1.1435 ± 0.0347` | `-0.002 ± 0.002` | Fold-mean reference |
| `Magpie RF` (132-d) | — | `106.59 ± 13.98` | `0.725 ± 0.116` | `0.4441 ± 0.0207` | `0.676 ± 0.049` | Tabular descriptor tree |
| `Magpie XGBoost` (132-d) | — | **`104.93 ± 18.60`** | `0.724 ± 0.104` | **`0.4194 ± 0.0174`** | **`0.693 ± 0.045`** | Best overall accuracy |
| `CrabNet Reimpl` | `11,987,206` | `136.74 ± 26.49` | `0.515 ± 0.148` | `0.4644 ± 0.0467` | `0.531 ± 0.056` | Full Transformer baseline |
| `EWKAN-style` (`d=7/16`) | `1,929–6,987` | `126.23 ± 12.22` | `0.601 ± 0.103` | `0.5562 ± 0.0238` | `0.484 ± 0.057` | Attention-free KAN pooling |
| **`EvKAN-Attn` (3-seed × 5-fold)** | **`152,420`** | `110.47 ± 16.39` | `0.695 ± 0.110` | `0.4303 ± 0.0329` | `0.541 ± 0.081` | **Beats neural baselines; `< 75 MiB` VRAM** |
| `Deep Ensemble (5× EvKAN)` | `758,890` | `104.84 ± 18.59` | **`0.747 ± 0.081`** | `0.5832 ± 0.0351` | `0.531 ± 0.040` | Best steels calibration & all-OOD AUROC |

<p align="center">
  <img src="results/figures/model_comparison.png" alt="5-Fold Model Comparison across Steels and Band Gap" width="88%">
</p>

### Pareto Inverse Design Summary ([`results/design/design_summary.json`](results/design/design_summary.json))

All generated compositions carry `"validation_status": "computational, not experimentally validated"` and check L1 overlap against training compositions:
- **Steels (`maximize` default):** Up to `2456.15` MPa ($\sigma_{\text{epi}} = 30.43$ MPa, $S = 0.1344$), illustrating epistemic uncertainty rising above `72` MPa when pushing `Co` down to `0.01%` (`S = 0.1067`, `2024.5` MPa).
- **Band Gap (`1.34` eV target):** `60` charge-neutral Pauling-screened candidates reaching down to `0.00038` eV target error (`Sb4MoN4`) and lowest risk $S = 0.02809$ (`AlSiO6`).

<p align="center">
  <img src="results/figures/pareto_fronts.png" alt="NSGA-II Sustainability vs Performance Pareto Fronts" width="88%">
</p>

---

## Interactive Web Workbench & Backend API

Built strictly with semantic HTML5, responsive CSS3 Grid/Flexbox, and vanilla ES-module JavaScript (zero React/Vue/Bootstrap/Tailwind/chart libraries):
- **FastAPI Backend (`src/api/app.py`):** Exposes `GET /health` and `POST /predict` with live formula parsing, property prediction, non-negative band-gap clipping, separated aleatoric/epistemic standard deviations, custom weighted sustainability scoring, SMACT charge-neutrality verification, and training proximity lookup.
- **Honest Offline Fallback:** When the backend is unreachable, the UI enables **Offline Mode**, continuing live formula parsing/normalization, sustainability re-scoring, precomputed Pareto candidate screening, and B-spline inspection while refusing to fabricate predictions for uncached formulas.
- **Accessible Design (`docs/UID.md`):** Light/Dark themes (`>= 4.5:1` WCAG AA contrast), skip links, keyboard tab/table navigation, and triple-encoded risk tiers (color + border pattern + explicit text cue: `LOW RISK`, `MOD RISK`, `HIGH RISK`, `UNKNOWN`).

---

## Repository Layout

```text
Ev-KAN/
├── configs/                  # Pinned JSON experiment configs (phase0..phase5)
├── data/                     # elements.json, Mat2Vec embeddings, Matbench validation subset
├── docs/                     # Full report, UID spec, viva Q&As, EDA report, slides & demo
├── results/
│   ├── baselines/            # Baseline fold CSVs & JSON metrics
│   ├── design/               # NSGA-II inverse design summary
│   ├── eda/                  # EDA JSON & plots
│   ├── eval/                 # 3-seed CV, ablations, UQ, OOD, stress tests, spline curves
│   └── figures/              # Publication figures rendered in REPORT.md & README
├── scripts/                  # CLI workflows (verify_matbench_folds, run_eda, run_eval, run_design...)
├── src/
│   ├── api/                  # FastAPI /health & /predict service + static web serving
│   ├── data/                 # Formula parser, Matminer/Matbench loaders, Magpie featurizer, scalers
│   ├── design/               # Sustainability scoring, SMACT neutrality checks, NSGA-II optimizer
│   ├── eval/                 # Calibration, sparsification, OOD splits, stress tests, plotting
│   ├── models/               # KANLinear, EvKANAttn, baselines, Deep Ensemble
│   └── train/                # Evidential NIG losses, training loop, determinism utilities
├── tests/                    # 66 automated Python & Node.js tests (including Python/JS parser parity)
├── web/                      # Zero-framework web workbench & precomputed offline JSON caches
├── PROGRESS.md               # Phase-by-phase build log
└── requirements.txt          # Pinned Python 3.12 dependencies
```

---

## Quickstart & Reproduction

**Prerequisites:** Linux/macOS/WSL with **Python 3.12**, **Node.js** (for JS parser parity checks), and optionally a CUDA GPU (`PyTorch 2.16.0+cu132`; laptop GPU `>= 4 GB` VRAM tested using `< 75 MiB`).

### 1. Environment Setup
```bash
git clone https://github.com/PRIME1895/evkan-attn.git
cd evkan-attn
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Run Full Pipeline (Step-by-Step Reproduction)
```bash
# Verify Matbench v0.1 5-fold reproduction & run Exploratory Data Analysis
.venv/bin/python scripts/verify_matbench_folds.py
.venv/bin/python -m scripts.run_eda

# Train & evaluate all 5 baselines (Dummy, Magpie RF, XGBoost, CrabNet Reimpl, EWKAN-style)
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m src.train.run_baselines

# Run full 3-seed EvKAN-Attn evaluation, ablations, Deep Ensemble, OOD, stress tests & plots
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.run_eval --stage all

# Build documented element sustainability DB & run NSGA-II inverse design
.venv/bin/python -m scripts.build_elements_db
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.run_design

# Run complete Python + Node.js verification test suite (66 tests)
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/pytest
```
*(Optionally run `CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -m scripts.profile_evkan_phase3` to reproduce Phase 3 single-fold timing and peak VRAM measurements.)*

### 3. Launch the Interactive Web Workbench
```bash
# Online API + Web UI (recommended)
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/uvicorn src.api.app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/

# Pure static Offline Mode demo (no ML backend)
python3 -m http.server 8001 --directory web
```

---

## Documentation Index

- **[Technical Report & Abstract/DOI Audit](docs/REPORT.md):** Full methodology, observed benchmark & uncertainty tables, explicit diffs rewriting unsupported abstract claims, and publisher DOI audit across all cited papers.
- **[User Interface Design (`UID.md`)](docs/UID.md):** Personas, user task flows, wireframes, WCAG AA rationale, Nielsen heuristic evaluation, and blank usability testing protocol.
- **[Viva Examination Notes](docs/VIVA_NOTES.md):** Module-by-module design rationales and examiner Q&As covering Phases 0–7.
- **[Slides & 5-Minute Demo Script](docs/SLIDES_AND_DEMO.md):** 12-slide presentation structure and timed live demo script.
- **[Exploratory Data Analysis](docs/EDA.md):** Target distributions, element frequencies, duplicate stoichiometries, and zero-gap share analysis.
- **[Implementation Plan](docs/IMPLEMENTATION_PLAN.md)** & **[Execution Log](PROGRESS.md):** Architecture risk register and phased commit history.

---

## Scientific Scope & Caveats

All property predictions and NSGA-II inverse-design candidates are **computational, not experimentally validated**. SMACT oxidation states and Pauling electronegativity balance do not establish thermodynamic convex-hull stability ($E_{\text{hull}}$), crystal phase purity, or experimental synthesizability. Following Meinert et al. (2023), evidential aleatoric/epistemic decomposition is treated strictly as an empirical heuristic rather than exact Bayesian posterior uncertainty.
