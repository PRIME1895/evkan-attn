# EvKAN-Attn: Presentation Slides Outline & 5-Minute Live Demo Script

**Project Title:** EvKAN-Attn: Uncertainty-Aware Kolmogorov–Arnold Composition Attention Networks for Sustainable Inverse Materials Design with an Interactive Web Workbench  
**Courses:** 23CHY115 (Introduction to Materials Informatics) & User Interface Design (HTML5, CSS3, Vanilla JS)  
**Team:** `[Student Name(s)]` | `[Roll Number(s)]` | `[Faculty Name]` | `[Department / Semester]`

---

## Part 1: Slide-by-Slide Presentation Outline (12 Slides)

### Slide 1 — Title & Interdisciplinary Scope
- Title, courses (`23CHY115` Materials Informatics + User Interface Design), student & advisor placeholders.
- Core thesis: bridge compact stoichiometry-only deep learning, single-pass uncertainty estimation, sustainability-aware inverse design, and accessible zero-framework UI screening.

### Slide 2 — Motivation & Scientific Context
- Experimental materials datasets are small (`matbench_steels`: $N = 312$), noisy (`matbench_expt_gap`: $N = 4,604$, `53.21%` metals), and lack 3D crystal coordinates at screening time.
- Building on Taylor Sparks' group's foundations in composition self-attention (`CrabNet`, Wang et al., 2021) and Herfindahl–Hirschman elemental supply-risk analysis (`HHI_R`, Gaultois & Sparks, 2013), we investigate whether replacing CrabNet's MLPs with KANs + Evidential Regression enables safer inverse design.

### Slide 3 — `EvKAN-Attn` Architecture (`152,420` Parameters)
- **Input:** Fixed `200`-d `Mat2Vec` embeddings + linear/log sinusoidal fraction encoding (`32`-d + `32`-d -> `64`-d).
- **Transformer Trunk:** 2 masked multi-head self-attention layers (`4` heads, strictly masked padding) + KAN FFN residual layers (`G=5`, cubic B-splines) + fraction-weighted pooling.
- **Evidential NIG Head:** Single-pass prediction $\hat{y}=\gamma$, aleatoric variance $\beta/(\alpha-1)$, epistemic variance $\beta/[\nu(\alpha-1)]$, trained via Student-t NLL + inner-validation-tuned regularizer $\lambda$.
- **Compute Footprint:** Fits easily on RTX 3050 Laptop (`65.2–74.9 MiB` peak VRAM, well under `1.5 GB`).

### Slide 4 — Data Governance & Reproducible Evaluation Protocol
- Official Matbench v0.1 5-fold CV reproduced identically via `matminer` + `KFold(..., random_state=18012019)` (`100%` ID overlap verified against Matbench validation hashes).
- Strictly leak-free inside-fold scalers; variance unscaled by $\text{std}^2$; 3 seeds (`42, 1042, 2042`) across 5 folds; 66 automated Python + Node.js tests.

### Slide 5 — Benchmark Results (`matbench_steels` & `matbench_expt_gap`)
- Embed `results/figures/model_comparison.png`.
- **Wins:** Beats `CrabNet Reimpl` (`136.74` -> `110.47` MPa; `0.4644` -> `0.4303` eV) and attention-free `EWKAN-style` (`126.23` MPa; `0.5562` eV) on both tasks, plus `Magpie RF` on `expt_gap` (`0.4441` -> `0.4303` eV).
- **Honest Limits:** `Magpie XGBoost` remains ahead (`104.93` MPa / `0.4194` eV, $R^2$ `0.693` vs `0.541`); zero-gap metals MAE `0.1828` eV vs non-metals `0.6806` eV (`11.66%` negative raw preds clipped cleanly).

### Slide 6 — Ablation Study: What Actually Matters?
- Removing fraction encoding degrades Steels (`108.37` -> `136.94` MPa) and Gap (`0.4162` -> `0.4644` eV).
- Removing attention degrades Steels (`123.45` MPa) and Gap (`0.4443` eV).
- Parameter-matched `MLP` (`153,284` params) matches overall accuracy (`107.68` MPa / `0.4243` eV), and pure `MSE` improves Gap $R^2$ (`0.627` vs `0.564`)—demonstrating that masked attention + fraction encoding drive accuracy while evidential learning trades some fit sharpness for single-pass UQ.

### Slide 7 — Uncertainty Calibration, OOD Splits & Stress Tests
- Embed `results/figures/uncertainty_calibration.png` and `results/figures/ood_epistemic_shift.png`.
- Strong in-distribution error correlation on Gap (Spearman $\rho = 0.708$) and elevated $\sigma_{\text{epi}}$ on `Leave-Halides-Out` (`1.36x`, $p = 1.46 \times 10^{-6}$) & `Steels-Cluster-Out` (`AUROC 0.661`).
- **Meinert et al. (2023) Confirmation:** Fails on `Leave-Te-Out` (`AUROC 0.478`, Mat2Vec proximity to Se/S) and label noise inflates both $\sigma_{\text{ale}}$ and $\sigma_{\text{epi}}$, whereas a 5-member Deep Ensemble separates all 4 OOD splits (`AUROC 0.68–0.80`) at `5x` parameter cost (`758,890`).

### Slide 8 — Model Interpretability (Diagnostic Visualizations)
- Embed `results/figures/interpretability_attention.png` & `results/figures/interpretability_splines.png`.
- Self-attention focuses asymmetrically across major matrix/dopant elements (`Fe, Co, Ni`, `Cu, In, Se`) and exported B-splines show smooth nonlinear edge mappings—presented strictly as model diagnostics rather than proven physical laws.

### Slide 9 — Sustainability-Constrained Inverse Design (`NSGA-II`)
- Embed `results/figures/pareto_fronts.png`.
- `data/elements.json` (`118` elements: SMACT `HHI_r`, crustal scarcity, toxicity flags, explicit missing markers).
- Steels (`43` max / `60` target candidates, Fe $\ge 0.62$, `0/43` in train): illustrates strength–Co-reduction–epistemic uncertainty trade-off (`2456` MPa @ `Co=9.2%`, $\sigma_{\text{epi}}=30.4$ -> `2025` MPa @ `Co=0.01%`, $\sigma_{\text{epi}}=72.3$).
- Solar `1.34 eV` (`160/160` SMACT Pauling charge-neutral feasible, `60` deduplicated candidates, `0/60` in train, all flagged **`computational, not experimentally validated`**).

### Slide 10 — Interactive Web Workbench (`HTML5 / CSS3 / Vanilla JS + FastAPI`)
- Architecture: `/health` & `/predict` FastAPI API with seamless automatic **Offline Mode** over static Pareto/spline/element JSONs.
- All 8 views: live regex formula composer, task toggle, live sustainability sliders, separate aleatoric/epistemic bars, triple-cued risk tags (hue + border pattern + text label), interactive Canvas2D Pareto explorer, B-spline viewer, About/limitations.

### Slide 11 — User Interface Design & Accessibility Validation (`docs/UID.md`)
- 3 personas, desktop/mobile wireframes, Light & Dark WCAG AA themes, WAI-ARIA tabs & keyboard table navigation, Nielsen's 10 heuristics evaluation, Python-vs-JS parser parity tested in CI (`node`), and blank formative usability test plan ready for human sessions.

### Slide 12 — Abstract Audit, Key Limitations & Conclusion
- Summary of transparent abstract revisions (tempering "mathematical disentanglement" and "curbing small-sample overfitting" claims cleanly to match ablations and Meinert et al. 2023) + reference audit (all 7 abstract citations DOI-verified; Taylor Sparks lineage confirmed across both Ref 3 CrabNet and Gaultois & Sparks 2013 HHI).

---

## Part 2: Timed 5-Minute Live Demo Script

### Setup (Before Timer Starts)
Open two terminal windows in `/home/PRIME1895/Ev-KAN`:
- Terminal 1: ready to run `CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/uvicorn src.api.app:app --host 127.0.0.1 --port 8000`
- Browser: open at `http://127.0.0.1:8000/` (Desktop `1366x850`).

### Script Timeline

- **`0:00 – 0:45` | Introduction & Live Composer Validation**
  - *Action:* Point to **API Online (Live Inference)** badge. Type a broken formula `Fe(O2]` into Formula Composer to trigger the live mismatched-bracket validation message, then select example `Fe0.70Cr0.12Ni0.10Co0.05Mo0.02C0.01` and click **Evaluate**.
  - *Say:* "Client-side validation uses an atomic-number-sorted recursive parser tested identically against Python's `pymatgen` backend. Below the KPI card (`MPa`), aleatoric noise ($\sigma_{\text{ale}}$) and epistemic novelty ($\sigma_{\text{epi}}$) appear in two separate meters alongside the Meinert et al. (2023) caveat and computational disclaimer badge."

- **`0:45 – 1:40` | Element Risk Badges & Live Sustainability Re-Scoring**
  - *Action:* Hover over the Element Breakdown tags (`LOW RISK`, `MOD RISK`, `HIGH RISK` — note solid/dashed/double borders + explicit text). Slide **Toxicity** up from `30%` to `80%` and watch `S(x)` re-score in real time across both the dashboard and Pareto scatter/table.
  - *Say:* "We never rely on color alone for supply-risk accessibility. Element metrics trace to `data/elements.json` with SMACT `HHI_R` from Gaultois & Sparks (2013), crustal scarcity, and toxicity flags with missing data explicitly tracked."

- **`1:40 – 2:45` | Steels Pareto Exploration (`Maximize` vs `Target`) & Solar Band Gap Switch**
  - *Action:* Click **Sort by Sustainability** on the Steels Pareto table, select a low-cobalt steel candidate (~`2025 MPa`), and point out how $\sigma_{\text{epi}}$ rises when moving into sparse low-Co regions. Next, toggle **Steels Objective** to `Target 2000 MPa`, then click **Band Gap (eV)** in the header. Check `Hide High Risk / High Toxicity Elements` and sort `Target Error`.
  - *Say:* "All 60 band-gap candidates satisfy SMACT + Pauling charge neutrality (`160/160` feasible in NSGA-II), `0` match training compositions, and all carry the unvalidated computational badge."

- **`2:45 – 3:40` | B-Spline Sensitivity Viewer & Dark Theme Accessibility**
  - *Action:* Switch to **B-Spline Sensitivity Viewer** tab (`ArrowRight` keyboard shortcut), switch module filter to `evidential_head`, hover cursor over the Canvas plot to show live $(x, \phi(x))$ readout, and toggle **Dark Theme** in header.
  - *Say:* "Built strictly with pure HTML5, CSS3, and vanilla Canvas2D—no React or charting libraries. Dark mode maintains WCAG AA contrast across all risk badges and plots."

- **`3:40 – 4:30` | Honest Offline Mode Demonstration**
  - *Action:* In Terminal 1 press `Ctrl+C` to stop Uvicorn. Click **Retry API** in the UI to trigger **Offline Mode (Precomputed)**. Click a Pareto row (`Cu`/`Ga`/`Si` candidate) -> loads cleanly from cache; then type an unknown formula `TiO2` and click **Evaluate** -> point to explicit warning showing parsed fractions + sustainability score with **`Unavailable (Offline)`** for property prediction.
  - *Say:* "When the backend is offline, exploration and sustainability weighting continue seamlessly, but the app refuses to fabricate predictions for arbitrary unseen formulas."

- **`4:30 – 5:00` | Wrap-Up & Honest Findings**
  - *Action:* Click **Method & Limitations** tab and highlight key points.
  - *Say:* "Summarising our experiments: `EvKAN-Attn` beats CrabNet Reimpl and EWKAN-style under 75 MiB VRAM, while Magpie+XGBoost remains stronger and Deep Ensembles outperform single-pass evidential UQ on hard OOD shifts like `Leave-Te-Out`. All code, tests (`66/66`), and traced outputs are reproducible via README."
