# EvKAN-Attn Interactive Workbench — User Interface Design (`docs/UID.md`)

**Courses:** User Interface Design (HTML5, CSS3, Vanilla JavaScript) & Introduction to Materials Informatics (`23CHY115`)  
**Scope:** Uncertainty-aware composition property exploration, sustainability risk weighting, and Pareto candidate selection without external JS/CSS frameworks or charting libraries.

---

## 1. User Personas

### Persona A — Dr. Ananya Rao (Alloy & Photovoltaics Screening Researcher)
- **Background:** Materials scientist running early-stage alloy and semiconductor composition triage before expensive DFT relaxations or arc-melting synthesis.
- **Goals:** Quickly test candidate chemical formulas (`Fe-Cr-Ni-Co-Mo`, `Cu-Zn-Sn-S`), inspect predicted target values, distinguish *data noise* ($\sigma_{\text{ale}}$) from *compositional extrapolation* ($\sigma_{\text{epi}}$), and check whether candidates already appear in training data.
- **Pain Points:** Black-box ML dashboards hide confidence bounds, silently return unphysical negative band gaps, or hide training-set overlap.

### Persona B — Vikram Nair (Critical Minerals & Sustainability Analyst)
- **Background:** Supply-chain engineer reviewing proposed laboratory candidates for critical-material supply concentration (Herfindahl–Hirschman Index reserve, `HHI_r`), crustal scarcity, and RoHS/toxicity flags.
- **Goals:** Dynamically re-weight sustainability priorities (`HHI_r`, scarcity, toxicity), filter out high-risk elements (`Co`, `Pb`, `Cd`, `Te`), and inspect per-element contribution badges without editing Python code.
- **Pain Points:** Risk metrics buried in static PDFs or communicated solely via red/green color dots inaccessible to colorblind reviewers.

### Persona C — Meera Iyer (Materials Informatics Graduate Student)
- **Background:** Student inspecting how composition attention and Kolmogorov–Arnold spline activations transform inputs and preparing viva demonstrations.
- **Goals:** Inspect learned KAN B-spline curves, compare `Maximize Yield Strength` vs `Target 2000 MPa` alloy objectives, and verify model limitations cleanly even when running offline in a classroom demo.
- **Pain Points:** Apps that crash or show misleading dummy numbers when a local ML backend is stopped.

---

## 2. Core User Tasks

| Task ID | User Task | Entry Path | Success Criterion |
|---|---|---|---|
| **T1** | Compose & validate a chemical formula with brackets/decimals and normalize to atomic fractions sum = 1.0 | Formula Composer (`#formula-input`) | Live fraction readout appears; malformed formulas show explicit, readable error message. |
| **T2** | Switch between **Steels Yield Strength (MPa)** and **Solar Band Gap (eV)** domains | Header Task Switcher (`matbench_steels` / `matbench_expt_gap`) | Units, example chips, Pareto front data, steel objective selector, and B-spline curves update atomically. |
| **T3** | Evaluate a candidate and compare separate **Aleatoric** vs **Epistemic** uncertainty bars and element risk tags | Click **Evaluate** (or select Pareto row) | KPI displays prediction + computational disclaimer badge; two distinct progress bars report $\sigma_{\text{ale}}$ and $\sigma_{\text{epi}}$; each element tag shows color, border pattern, and explicit text tier (`LOW RISK`, `MOD RISK`, `HIGH RISK`, `UNKNOWN`). |
| **T4** | Re-weight sustainability criteria live (`HHI Reserve`, `Crustal Scarcity`, `Toxicity`) and re-rank Pareto candidates | Sustainability Risk Weight Sliders | All Pareto candidates and active breakdown recalculate $S(\mathbf{x})$ live in browser; scatter plot and table update immediately. |
| **T5** | Filter, sort, hover/click Pareto points on Canvas, and load a chosen candidate into the dashboard | NSGA-II Pareto Explorer | Filters narrow points by text, max $\sigma_{\text{epi}}$, high-risk exclusion, and training novelty; table sorting and Canvas hit-testing synchronize selection. |
| **T6** | Inspect learned univariate B-spline edge responses with caveat visibility | **B-Spline Sensitivity Viewer** tab | Module filter selects `attention_ffn` / `evidential_head`; Canvas plots $\phi(x)$ with interactive crosshair coordinates and displays diagnostic disclaimer. |
| **T7** | Use workbench cleanly when backend API is offline | Stop FastAPI server / load static HTML | Status pill turns **Offline Mode**, alert banner warns users, precomputed exploration remains responsive, and arbitrary formulas display parsed composition without fabricated predictions. |

---

## 3. Wireframes

### 3.1 Desktop Layout (`>= 981 px`, 2-Column CSS Grid)

```text
+-----------------------------------------------------------------------------------+
| [EK] EvKAN-Attn Workbench   [API Status Pill]  [Steels (MPa) | Band Gap (eV)] [Dark]|
| Tabs: [Composer & Pareto Explorer]  [B-Spline Sensitivity Viewer]  [Method & About] |
+-----------------------------------------------------------------------------------+
| OFFLINE BANNER (visible only if /health unreachable + [Retry API] button)         |
+---------------------------+-------------------------------------------------------+
| LEFT COLUMN (360px)       | RIGHT COLUMN (minmax(0, 1fr))                         |
|                           |                                                       |
| [Formula Composer Card]   | [Prediction & Uncertainty Dashboard]                  |
|  Formula Input + [Eval]   |  Badge: COMPUTATIONAL, NOT EXPERIMENTALLY VALIDATED   |
|  Live Validation Status   |  [KPI: Property (MPa/eV)]   [KPI: Sustainability S(x)]  |
|  Normalized Fractions Box |  Aleatoric σ_ale  [===========-------]  value         |
|  [Quick Example Chips]    |  Epistemic σ_epi  [======------------]  value         |
|                           |  Caveat: Meinert et al. (2023) heuristic note         |
| [Sustainability Sliders]  |  Element Risk Tags:                                   |
|  HHI Reserve    [40%]     |   [Fe LOW RISK] [Cr HIGH RISK] [Co HIGH RISK] ...     |
|  Scarcity       [30%]     +-------------------------------------------------------+
|  Toxicity       [30%]     | [NSGA-II Pareto Candidate Explorer]                   |
|  [Reset (40/30/30)]       |  Steels Mode: [Maximize Strength | Target 2000 MPa]   |
|                           |  Filter Bar: [Search] [Max σ_epi] [No High Risk] [Nov]|
|                           |  +---------------------------------------------------+ |
|                           |  | <canvas> Interactive Scatter Plot + Colorbar      | |
|                           |  +---------------------------------------------------+ |
|                           |  Sortable Data Table (Rank | Formula | Pred | Err | σ |S)|
+---------------------------+-------------------------------------------------------+
```

### 3.2 Mobile Layout (`<= 980 px`, Single-Column Stack)
```text
+---------------------------------------+
| [EK] EvKAN-Attn Workbench             |
| [Status Pill] [Steels | Gap] [Theme]  |
| Tabs (horizontal scrollable strip)    |
+---------------------------------------+
| Formula Composer Card                 |
+---------------------------------------+
| Sustainability Weight Sliders         |
+---------------------------------------+
| Prediction & Uncertainty Dashboard    |
|  KPI cards (auto-fit flex/grid wrap)  |
|  Aleatoric & Epistemic bars           |
|  Wrapping Element Risk Tags           |
+---------------------------------------+
| NSGA-II Pareto Explorer               |
|  Filter controls (2x2 or 1x4 grid)    |
|  Responsive <canvas> (DPR scaled)     |
|  Horizontally scrollable table        |
+---------------------------------------+
```

---

## 4. Key Design Decisions & Rationale

1. **Zero-Framework Vanilla Stack (HTML5 + CSS3 + ES Modules):** Eliminates build step, avoids dependency drift, keeps bundle lightweight, and exposes clean semantic markup (`<header>`, `<nav role="tablist">`, `<main>`, `<aside>`, `<footer>`).
2. **Color + Border Pattern + Explicit Text Tier Badges (WCAG 1.4.1):** Supply-risk badges never depend on color alone: `LOW RISK` uses a solid green-tinted border, `MOD RISK` uses a dashed amber border, `HIGH RISK` uses a thick double-weight red border, and `UNKNOWN` uses a dotted slate border, each paired with explicit text labels (`LOW RISK`, `MOD RISK`, `HIGH RISK`, `UNKNOWN`) and toxicity text achieving >= 4.5:1 text contrast in both light and dark modes.
3. **Separated Aleatoric vs Epistemic Gauges:** Plotting two distinct horizontal progress meters rather than a single combined error bar highlights compositional novelty vs irreducible target noise, paired directly with the Meinert et al. (2023) heuristic disclaimer.
4. **Honest Offline Fallback:** Static JSON caches (`pareto_steels.json`, `pareto_gap.json`, `elements.json`, `splines_*.json`) allow full Pareto exploration, client-side formula parsing/normalization, and live weight re-scoring without a server, while explicitly withholding unknown property estimates when `/health` is unreachable.
5. **Custom Canvas2D Rendering with HiDPI Scaling & Table Sync:** Interactive Pareto and B-spline plots render natively on `<canvas>` scaled by `window.devicePixelRatio`, with keyboard-accessible table rows (`tabindex="0"`, `Enter`/`Space` selection) providing full keyboard parity for pointer hover/click.
6. **Shared Regex/Recursive-Descent Parser Parity (`web/js/parser.js` vs `src/data/formula_parser.py`):** Client-side formula validation uses the exact 118-element IUPAC table and atomic-number sorting order of the Python backend, preventing client/server divergence.

---

## 5. Nielsen's 10 Usability Heuristics Evaluation

| # | Heuristic | Workbench Implementation | Residual Gap / Mitigation |
|---|---|---|---|
| 1 | **Visibility of system status** | Live API Online / Offline pill, spinner during `/predict`, active weight `%` outputs, live formula validity indicator. | None critical; offline alert offers instant `[Retry API]`. |
| 2 | **Match between system and the real world** | Familiar chemical formula notation (`K3[Fe(CN)6]`, `Cu2ZnSnS4`), physical units (`MPa`, `eV`), materials risk terminology (`HHI Reserve`, `SMACT Charge Neutral`). | Latent KAN edge indices (`in_16 -> hidden_19`) remain abstract; mitigated by explicit L1 importance labels and caveat banner. |
| 3 | **User control and freedom** | Instant task toggle, steel objective switcher, quick example chips, one-click `Reset (40/30/30)` sustainability weights, theme switcher. | Sorting and filters do not persist across browser reloads (intentional clean session state). |
| 4 | **Consistency and standards** | Unified typography (`system-ui` + `monospace` for formulas/metrics), standard WAI-ARIA tabs with `ArrowLeft`/`ArrowRight`, uniform computational badge wording. | Column sorting indicators follow standard HTML `aria-sort` triangles. |
| 5 | **Error prevention** | Live keystroke parser flags unclosed brackets, unknown elements, negative/zero stoichiometries before submission; empty/negative weights safely renormalize. | Unknown formulas offline block prediction rather than computing invalid estimates. |
| 6 | **Recognition rather than recall** | Quick example chips per domain, hover tooltips on Pareto scatter & splines, inline element tier/toxicity badges. | Users do not need to memorize element HHI scores or atomic fractions. |
| 7 | **Flexibility and efficiency of use** | Click/keyboard-select any candidate row directly into Composer; search filter matches symbols or formulas; sortable columns. | Power users can directly inspect exported JSON or call FastAPI `/predict`. |
| 8 | **Aesthetic and minimalist design** | Clean 2-column grid with restrained color palette reserved for status tiers, epistemic color scale, and focus rings; clear separation of Workbench, Splines, and About views. | Dense steel formulas truncate smoothly in example chips while preserving full title hover tooltips. |
| 9 | **Help users recognize, diagnose, and recover from errors** | Descriptive parser diagnostics (e.g., `Mismatched bracket: expected ')' but found ']'`, `Zero stoichiometric coefficient is not allowed`) and explicit filter empty-state hints. | Offline alert includes actionable retry button and clear guidance against `file://`. |
| 10 | **Help and documentation** | Dedicated **Method & Limitations** tab detailing `EvKAN-Attn` architecture, honest benchmark tradeoffs, Meinert et al. (2023) UQ caveat, and design limitations. | Inline contextual micro-copy explains aleatoric vs epistemic uncertainty. |

---

## 6. Formative Usability Test Plan *(Results Left Intentionally Blank Until Live Sessions)*

### 6.1 Participant Profile & Setup
- **Target Sample:** `N = 5` participants (materials engineering students/researchers + CS/UID peers).
- **Environment:** Desktop (`1366x768` / `1440x900`) and Mobile viewport (`390x844`), covering both **Live API** and simulated **Offline Mode**.
- **Ethics & Consent:** Verbal/written informed consent obtained prior to recording screen/think-aloud audio; no personally identifiable data stored in application state.

### 6.2 Protocol & Scenario Prompts
1. **Warm-up (2 min):** Brief orientation without demonstrating controls.
2. **Task Scenario A — Error Handling & Composer (3 min):** Type `Fe(O2` and `Cu2ZnSnS4`; observe recovery and normalized atomic fractions.
3. **Task Scenario B — Uncertainty & Risk Comparison (4 min):** Compare `Al0.0291...Co0.092...` vs a low-cobalt steel candidate; explain which element triggers high risk and how $\sigma_{\text{epi}}$ differs from $\sigma_{\text{ale}}$.
4. **Task Scenario C — Sustainability Trade-off Exploration (4 min):** Switch to **Band Gap (eV)**, maximize **Toxicity** slider weight (`80%+`), filter out high-risk elements, and identify a novel charge-neutral candidate near `1.34 eV`.
5. **Task Scenario D — Offline Robustness (2 min):** Stop API backend, attempt evaluating `TiO2` vs selecting an exported Pareto candidate; confirm user understands offline limitation.
6. **Post-Test Debrief & SUS (3 min):** Administer standard 10-item System Usability Scale (1–5 Likert) + open-ended feedback.

### 6.3 Evaluation Metrics & Blank Results Sheet

| Metric / Task | Target Benchmark | P1 | P2 | P3 | P4 | P5 | Mean / Notes |
|---|---|---|---|---|---|---|---|
| Task A Completion (`Pass / Fail` & Time s) | `100% Pass`, `< 45s` | — | — | — | — | — | `[Pending real sessions]` |
| Task B Completion (`Pass / Fail` & Time s) | `>= 80% Pass`, `< 90s` | — | — | — | — | — | `[Pending real sessions]` |
| Task C Completion (`Pass / Fail` & Time s) | `>= 80% Pass`, `< 120s` | — | — | — | — | — | `[Pending real sessions]` |
| Task D Offline Comprehension (`Pass / Fail`) | `100% Pass` | — | — | — | — | — | `[Pending real sessions]` |
| SUS Score (`0–100`) | `>= 75` | — | — | — | — | — | `[Pending real sessions]` |
| Critical / Cosmetic Usability Issues Found | Count | — | — | — | — | — | `[Pending real sessions]` |

*(Note: All participant rows remain intentionally blank until supervised usability testing sessions are conducted.)*
