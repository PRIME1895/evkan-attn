# Viva Preparation Notes (`docs/VIVA_NOTES.md`)

Running notes explaining every module, engineering decision, mathematical formula, and likely examiner questions with concise defense answers.

---

## Phase 0: Environment, Hardware Constraints & Benchmark Fold Verification

### What This Phase Sets Up
- Inspects local compute hardware (Arch Linux, Intel Core i5-12500H, 15 GiB RAM, NVIDIA RTX 3050 Laptop GPU with `4096 MiB` physical / `3790.0 MiB` CUDA-usable VRAM, driver `620.85.02`, CUDA UMD `13.5`).
- Provisions a pinned Python `3.12.15` virtual environment (`.venv`) containing PyTorch (`2.16.0+cu132` with CUDA runtime `13.2`), NumPy `2.5.5`, Pandas `2.3.3`, scikit-learn `1.10.0`, XGBoost `3.5.0`, Pymatgen `2026.10.24`, Matminer `0.10.1`, SMACT `4.0.2`, pymoo `0.6.2`, FastAPI `0.168.4`, Uvicorn `0.58.0`, Matplotlib `3.11.2`, pytest `9.2.0`, and httpx `0.29.0` (frozen in `requirements.txt` and `configs/phase0_env.json`).
- Verifies exact reproduction of Matbench v0.1's official 5-fold outer splits (`matbench_steels` $N=312$, `matbench_expt_gap` $N=4,604$) directly against Matbench's upstream `matbench_v0.1_validation.json` via `scripts/verify_matbench_folds.py` and `tests/test_phase0_env.py` (with verified subset saved in `data/matbench_v0.1_validation_subset.json` and verification log in `results/phase0_fold_verification.json`).
- Verified CUDA peak memory tracking requires explicit `torch.cuda.init()` before calling `torch.cuda.reset_peak_memory_stats(device)` in PyTorch 2.16 due to lazy CUDA context initialization.

### Why These Choices Were Made
- **Why Python 3.12 instead of system Python 3.14 or Python 3.10?**
  - System Python `3.14.10` violates `smact==4.0.2`'s constraint (`>=3.11,<3.14`).
  - Python 3.12 supports modern PyTorch CUDA wheels, `smact>=4.0`, `matminer>=0.10`, `pymatgen`, `pymoo`, and `fastapi` cleanly.
- **Why load via `matminer` and verify folds instead of installing `matbench==0.6` directly?**
  - `matbench==0.6` hard-pins 2021–2022 packages (`matminer==0.7.4`, `scipy==1.7.3`, `scikit-learn==1.0.1`, `monty==2022.4.26`), which cannot coexist with `smact>=4.0`, modern `pymatgen`/`torch`, or Python 3.12 + GCC 16.
  - Inspecting `materialsproject/matbench/scripts/mvb01_generate_validation.py` shows Matbench v0.1 generates its regression folds strictly using `matminer.datasets.load_dataset` + `sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=18012019)`. Reproducing this and verifying 100% ID equality against Matbench's official `matbench_v0.1_validation.json` guarantees identical evaluation splits without breaking modern libraries.
- **Why pin all dependencies in `requirements.txt` and seed everything?**
  - Reproducibility requires exact package versions and deterministic seeds (`random`, `numpy`, `torch`, CUDA/cuDNN) saved alongside every config and metric output.

### Likely Examiner Questions & Answers

1. **Q: Why didn't you use the official `matbench` Python package directly, and how do we know your 5-fold CV splits match the Matbench leaderboard?**
   - **A:** `matbench==0.6` hard-pins `scipy==1.7.3` and `scikit-learn==1.0.1`, which conflict with modern `smact`, `pymatgen`, `torch`, and Python 3.12. Instead, we load the exact underlying datasets (`matbench_steels`, `matbench_expt_gap`) from `matminer`, reproduce Matbench's split generator (`KFold(n_splits=5, shuffle=True, random_state=18012019)`), and assert 100% index and Matbench-ID (`mb-*`) equality on every fold against Matbench's official `matbench_v0.1_validation.json` file.

2. **Q: Your machine has no `nvcc` compiler installed. How does PyTorch still run on the RTX 3050 GPU?**
   - **A:** PyTorch's prebuilt Linux wheels bundle the CUDA runtime libraries (`libcudart`, `cuBLAS`, `cuDNN`, `NVRTC`) inside the wheel dependencies, requiring only a compatible NVIDIA kernel driver (`620.85.02`, supporting up to CUDA 13.5) on the host. `nvcc` is only needed when compiling custom CUDA C++ extensions from source.

3. **Q: With only 4 GiB of VRAM on an RTX 3050 Laptop GPU, can you really train Transformer + KAN models on 4,604 compounds?**
   - **A:** Yes. Composition-only models operate on short sequences of unique elements per formula (typically $k \le 10$ tokens per compound) rather than 3D crystal graphs or long text sequences. Keeping hidden width compact ($d_{\text{model}} \approx 64\text{--}128$) and mini-batch size modest (32–64) keeps peak GPU VRAM well below 1.5 GB, which we directly measure and log with `torch.cuda.max_memory_allocated()`.

---

## Phase 1: Data Pipeline, Formula Parsing, Splits & EDA

### Module Summary
- **`src/data/formula_parser.py` (`parse_formula`, `parse_to_pairs`, `ParsedFormula`):**
  - **What it does:** Wraps `pymatgen.core.Composition` with explicit input checks (non-empty strings, regex rejection of explicit zero coefficients like `Fe0O3`, `Element(sym)` validation to reject dummy symbols like `Xx`, positive finite amounts), normalizes elemental amounts so $\sum f_i = 1.0$, and canonically sorts elements by atomic number $Z$.
  - **Why chosen:** `pymatgen.Composition` silently accepts `DummySpecies` like `"Xx"` and silently drops zero-amount terms like `Fe0O3`. Explicit guards prevent bad user formulas from turning into silent wrong predictions in both training and the web workbench. Sorting by $Z$ provides deterministic arrays while we still verify permutation invariance separately in Phase 3.
- **`src/data/datasets.py` (`load_task_dataframe`, `TASK_SPECS`):**
  - **What it does:** Loads `matbench_steels` and `matbench_expt_gap` via `matminer`, generates official `mb-*` IDs, asserts exact counts ($N=312$ and $N=4,604$) and zero nulls, and parses/normalizes every row.
- **`src/data/splits.py` (`build_outer_splits`, `make_inner_val_split`, `build_cv_splits`):**
  - **What it does:** Reproduces Matbench's 5 outer folds (`KFold(n_splits=5, shuffle=True, random_state=18012019)`), asserts exact ID match with `matbench_v0.1_validation_subset.json`, and partitions each outer training fold into `inner_train` (85%) and `inner_val` (15%)—stratifying on `target == 0.0` for `matbench_expt_gap` so the 53.21% zero-gap metal share stays balanced across validation splits.
- **`src/data/scalers.py` (`TargetScaler`, `FeatureScaler`):**
  - **What it does:** Fits standardization statistics strictly on training rows (`inner_train`), prevents `transform` before `fit`, and analytically unscales both standard deviations ($\sigma_{\text{orig}} = s \cdot \sigma_y$) and variances ($\sigma^2_{\text{orig}} = v \cdot \sigma_y^2$).
- **`scripts/run_eda.py` & `docs/EDA.md`:**
  - **What it does:** Computes target stats, elements-per-compound histograms, element frequencies, duplicate checks (string, reduced formula, and 6 d.p. normalized composition), and generates Matplotlib plots in `results/eda/`.

### Likely Examiner Questions & Answers

1. **Q: Why did you hold out a validation split *inside* each outer training fold instead of using early stopping on the outer test fold?**
   - **A:** Early stopping or hyperparameter selection on the outer test fold leaks test information and yields optimistically biased benchmark metrics. Holding out a deterministic 15% inner validation split inside each outer training fold preserves strict Matbench nested cross-validation hygiene.

2. **Q: Why do `TargetScaler.unscale_variance` and `unscale_std` multiply by $\sigma_y^2$ and $\sigma_y$ respectively without adding $\mu_y$?**
   - **A:** Under an affine transformation $y = \sigma_y \tilde{y} + \mu_y$, shifting by the constant mean $\mu_y$ leaves spread unchanged: $\text{Var}(y) = \sigma_y^2 \text{Var}(\tilde{y})$ and $\text{Std}(y) = \sigma_y \text{Std}(\tilde{y})$. Adding $\mu_y$ only applies to the location prediction $\hat{y} = \sigma_y \tilde{\gamma} + \mu_y$.

3. **Q: Why did your EDA find 3 duplicate compositions in `matbench_expt_gap` when `reduced_formula` reported 0 duplicates?**
   - **A:** Pymatgen's `reduced_formula` does not scale non-integer decimal formulas (e.g., `Cu1.8S1` vs. `Cu9S5`, or `In1.5Cu0.5Se2.5` vs. `In3CuSe5`, or `Te0.5Se0.5` vs. `TeSe`). Once normalized to atomic fractions, those 3 pairs have identical stoichiometry but differing experimental band gaps (e.g., `2.30 eV` vs. `0.00 eV` for `Cu1.8S1` vs. `Cu9S5`), reflecting polymorph ambiguity and measurement noise when crystal structure is absent.

4. **Q: What does the EDA reveal about inverse design difficulty on `matbench_steels`?**
   - **A:** All 312 alloys in `matbench_steels` contain 10–13 elements and 100% of them contain `Co`, `Ni`, and `Mo`. Therefore, optimizing steels to reduce scarce/costly `Co`, `Mo`, and `Ni` moves into sparsely covered corners of composition space—making epistemic uncertainty ($\sigma_{\text{epi}}$) essential to flag extrapolation risk.

---

## Phase 2: Baselines (`Dummy`, `Magpie RF/XGB`, `CrabNet Reimpl`, `EWKAN-style`)

### Module Summary
- **`src/train/seed.py`:** Deterministic RNG seeding across Python, NumPy, and PyTorch (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`) plus CUDA peak VRAM measurement helpers.
- **`src/data/featurizers.py`:**
  - `compute_magpie_features`: Computes 132-d Magpie composition statistics (`ElementProperty.from_preset("magpie", impute_nan=False)`) leaving any missing values un-imputed so `FeatureScaler` fits fold-specific imputation strictly on training rows.
  - `load_mat2vec_matrix`: Loads the 200-d Mat2Vec element table (`data/mat2vec.csv`, verified $Z=1..118$) with zero padding at index `0`.
  - `formulas_to_tensors`: Pads variable-length `(Z, f)` compounds into `(elem_ids, fracs, pad_mask)`.
- **`src/models/kan.py` (`KANLinear`, `KAN`):** Clean self-contained PyTorch De Boor B-spline layer $\phi(x) = w_b\, b(x) + w_s \sum_l c_l B_{l,p}(x)$ supporting configurable `base_activation` (`ReLU` for EWKAN-style, `SiLU` for EvKAN-Attn), `grid_size`, `spline_degree`, L1/entropy regularization, and exact `evaluate_edge_curves()`.
- **`src/models/baselines.py`:**
  - **Dummy Mean:** `DummyRegressor(strategy="mean")` sanity floor.
  - **Magpie RF & XGBoost:** Tree ensembles on 132-d Magpie features (`FeatureScaler` fit strictly on training subsets; RF hyperparameters tuned on `inner_val` then refit on `outer_train`; XGBoost early-stopped on `inner_val`).
  - **CrabNet (faithful PyTorch reimplementation, Wang et al. 2021):** Because official `crabnet==2.0.8` requires Python `<3.11`, we implement `SubCrab` directly in PyTorch: frozen Mat2Vec embeddings + linear & log2 sinusoidal `FractionalEncoder` (`resolution=5000`), 3-layer 4-head Transformer encoder (`d_model=512`, `dim_feedforward=2048`), residual MLP head `[1024, 512, 256, 128]`, masked element averaging, fractional jitter (`fudge=0.02`), and `RobustL1` heteroscedastic Laplace loss, early-stopped on `inner_val`.
  - **EWKAN-style (Zu et al., 2026, `arXiv:2604.04636v1`):** Follows all confirmed paper equations: learnable element embeddings $E \in \mathbb{R}^{119 \times n}$, linear fraction-weighted pooling $f_{\text{comp}} = \sum_i f_i e_i$ (zero attention), and 2-layer KAN `[n, 2n+1, 1]` with `b(x) = ReLU(x)` residual basis and quadratic (`spline_degree=2`, order $k=3$) B-splines on `grid_size=5` intervals. Because optimizer, learning rate, batch size, and loss were not reported in the preprint, it is explicitly labelled **EWKAN-style** and trained with `AdamW` + standardized `MSELoss` + `inner_val` early stopping.
- **`src/eval/metrics.py`:** Computes per-fold `MAE`, `RMSE`, and `R^2` and aggregates `mean` $\pm$ `std` (`ddof=1`).

### Likely Examiner Questions & Answers

1. **Q: Why does CrabNet use `d_model=512` and `[1024, 512, 256, 128]` (~12M parameters) while EWKAN uses only `[7, 15, 1]` or `[16, 33, 1]` (~2K–8K parameters)?**
   - **A:** CrabNet was designed for large composition databases (tens of thousands of entries) with deep Transformer + MLP residual heads, which easily overparameterizes ultra-small experimental datasets like `matbench_steels` ($N=312$). EWKAN achieves extreme parameter efficiency via learnable univariate B-splines on low-dimensional embeddings, though its linear pooling discards pairwise inter-element context.

2. **Q: Why couldn't you run `ElementProperty.from_preset("magpie", impute_nan=True)` globally before splitting?**
   - **A:** Global imputation or standardization computes cross-dataset means before cross-validation splits, leaking test distribution statistics into training. Setting `impute_nan=False` and fitting `FeatureScaler` inside each fold preserves strict fold isolation.

3. **Q: Why did you label your KAN baseline "EWKAN-style" instead of "EWKAN"?**
   - **A:** Following scientific reproducibility rules, while `arXiv:2604.04636v1` confirms linear weighted embedding pooling, `[n, 2n+1, 1]` widths, `ReLU` residual basis, `g=5`, and quadratic B-splines (`order=3`), the preprint omits optimizer, learning-rate schedule, batch size, and training loss details. Labelling it "EWKAN-style" makes that distinction transparent.

4. **Q: What did your Phase 2 baselines actually reveal on the two benchmarks?**
   - **A:** On tiny `matbench_steels` ($N=312$), compact `EWKAN-style` (MAE `126.23 ± 12.22` MPa, `32.5 MiB` VRAM) beat 12M-param `CrabNet` (`136.74 ± 26.49` MPa, `314.6 MiB` VRAM) because `CrabNet` overfits ~211 training samples, though `Magpie XGBoost` (`104.93 ± 18.60` MPa) and `Magpie RF` (`106.59 ± 13.98` MPa) led overall using hand-crafted elemental statistics. Conversely, on 81-element `matbench_expt_gap` ($N=4,604$), `CrabNet` (`0.4644 ± 0.0467` eV MAE) beat attention-free `EWKAN-style` (`0.5562 ± 0.0238` eV MAE) because self-attention models inter-element interactions that linear pooling drops, while `Magpie XGBoost` achieved `0.4194 ± 0.0174` eV MAE. This directly motivates `EvKAN-Attn` combining attention, domain element features, and compact KAN heads.

---

## Phase 3: EvKAN-Attn Model Architecture

### Module Summary
- **`src/models/evkan_attn.py` (`EvKANAttn`, `SinusoidalFractionEncoding`, `CompositionAttentionBlock`, `EvidentialHead`):**
  - **Input Representation:** Each constituent element $e_i$ combines a frozen L2-normalized 200-d `Mat2Vec` domain embedding projected to `d_elem=32` with a learned residual embedding (`padding_idx=0` zeroed) and `LayerNorm`, concatenated with a continuous differentiable 32-d `SinusoidalFractionEncoding` combining linear-$f_i$ and $\log_{10}(f_i)$ Fourier features (resolving trace dopants like $10^{-4}$ in steels without CrabNet's non-differentiable 5000-bin discretization).
  - **Composition-Restricted Masked Self-Attention:** Explicit scaled dot-product multi-head self-attention (`2` layers, `4` heads, `d_model=64`) masks padded keys (`-1e9` before softmax) and zeroes padded query rows/outputs so padded tokens receive exactly `0.0` attention and never leak into real tokens. Zero sequence-position encoding guarantees strict permutation invariance across arbitrary element orderings.
  - **KAN Interaction & Head Layers:** Replaces dense feed-forward MLPs with clean custom `KANLinear` / `KAN` layers (`SiLU` residual base + cubic `degree=3` De Boor B-splines on `grid_size=5` intervals). Supports ablation toggles (`use_attention`, `use_kan` with parameter-matched MLP, `use_fraction_encoding`, `evidential`) cleanly in one codebase.
  - **Fraction-Weighted Pooling:** Aggregates contextualized element vectors via convex stoichiometry weights $z = \sum_i f_i h_i$.
  - **Deep Evidential Regression Head:** Outputs Normal-Inverse-Gamma parameters $(\gamma, \nu, \alpha, \beta)$ with $\nu = \text{softplus}(\cdot) + \varepsilon$, $\alpha = \text{softplus}(\cdot) + 1 + \varepsilon$, $\beta = \text{softplus}(\cdot) + \varepsilon$ ($\varepsilon = 10^{-4}$), yielding $\hat{y} = \gamma$, $\sigma_{\text{ale}}^2 = \frac{\beta}{\alpha - 1}$, and $\sigma_{\text{epi}}^2 = \frac{\beta}{\nu(\alpha - 1)}$.
- **`src/train/losses.py` (`nig_nll_loss`, `evidential_reg_loss`, `evidential_loss`):** Exact Student-t marginal NLL (verified numerically against `scipy.stats.t.logpdf`) plus evidence regularizer $|y - \gamma|(2\nu + \alpha)$ following Amini et al. (2020).
- **`src/train/trainer.py`:** GPU-resident training with `TargetScaler`, inner-validation tuning of $\lambda \in \{0.001, 0.005, 0.01, 0.05, 0.1\}$ via validation Student-t NLL ($\text{NLL}_{\text{orig}} = \text{NLL}_{\text{scaled}} + \log\sigma_y$), and exact variance unscaling ($\sigma^2_{\text{orig}} = \sigma_y^2 \sigma^2_{\text{scaled}}$).

### Likely Examiner Questions & Answers

1. **Q: Why use a custom `KANLinear` implementation instead of `pykan` or an external repo?**
   - **A:** `efficient-kan` is not packaged on PyPI and `pykan` carries heavy symbolic-plotting dependencies and older training conventions. Writing a clean De Boor B-spline `KANLinear` with cuBLAS `F.linear` contraction gives full mathematical transparency, avoids Triton JIT slowdowns on GPU, and exposes `evaluate_edge_curves()` directly for Phase 4/6 interpretability.

2. **Q: How do you guarantee padding never affects attention and element order never changes predictions?**
   - **A:** First, there is no sequence-index positional encoding—each token depends only on `(Z_i, f_i)`. Second, `CompositionAttentionBlock` fills `-1e9` on all padded key positions before `softmax`, zeroes padded rows/outputs before `LayerNorm`/FFN residuals, and pools via $\sum_i f_i h_i$ where padded $f_i=0$. Both properties are verified by exact tests in `tests/test_evkan_attn.py`.

3. **Q: Why scale predicted variances by $\sigma_y^2$ when undoing `TargetScaler`?**
   - **A:** Because standardized targets satisfy $\tilde{y} = (y - \mu_y)/\sigma_y$, any variance in standardized units transforms quadratically under scaling by $\sigma_y$: $\text{Var}(y) = \sigma_y^2 \text{Var}(\tilde{y})$, while standard deviations ($\sigma_{\text{ale}}, \sigma_{\text{epi}}$) scale linearly by $\sigma_y$. Similarly, the continuous Student-t NLL in original units shifts by $+\log\sigma_y$.

4. **Q: Why tune the evidence regularizer weight $\lambda$ on inner validation NLL instead of fixing a constant?**
   - **A:** Too small a $\lambda$ lets the head inflate $(\nu, \alpha)$ on training residuals (underestimating uncertainty), whereas too large a $\lambda$ suppresses $(\nu, \alpha)$ toward $(\varepsilon, 1+\varepsilon)$ and degrades accuracy. Tuning $\lambda$ strictly on `inner_val` balances sharpness and calibration without leaking outer test splits. On fold-0 profiling (`results/phase3_profile.json`), inner validation selected $\lambda = 0.01$ on `matbench_steels` (`152,420` params, `65.18 MiB` peak VRAM, `20.8s`) and $\lambda = 0.001$ on `matbench_expt_gap` (`73.64 MiB` peak VRAM, `88.4s`)—well below the `1.5 GB` laptop VRAM budget.

---

## Phase 4: Comprehensive Evaluation, Ablations, UQ, OOD & Stress Tests

### Module Summary
- **`src/eval/uncertainty.py`:** Implements Student-t marginal NLL and Gaussian NLL in original units, empirical vs. expected central-interval calibration curves (`ECE`, `RMSCE`, 95% coverage & mean interval width), sparsification error curves (`AUSE` vs. oracle error ranking), Pearson/Spearman uncertainty-error correlations, non-negative band-gap clipping with separate metal ($E_g = 0$) vs. non-metal ($E_g > 0$) evaluation, and ID vs. OOD separation statistics (AUROC and one-sided Mann–Whitney U tests).
- **`src/models/ensemble.py`:** Reuses the exact `EvKANAttn` backbone with `head_mode="gaussian"` across $M=5$ independent seeds, applying Lakshminarayanan et al. (2017) mixture decomposition ($\sigma_{\text{ale}}^2 = \frac{1}{M}\sum \sigma_{\text{ale}, m}^2$, $\sigma_{\text{epi}}^2 = \frac{1}{M}\sum (\mu_m - \bar{\mu})^2$) for direct comparison against single-pass evidential UQ.
- **`src/eval/ood_and_stress.py`:** Builds leak-free leave-element-out (`Steels: Leave-W-Out`, `Gap: Leave-Te-Out`, `Gap: Leave-Halides-Out`) and K-Means leave-cluster-out (`Steels: Leave-Cluster-Out`) OOD splits, plus training-only Gaussian label-noise injection ($\eta \in \{0.0, 0.1, 0.25, 0.5\}\sigma_{\text{train}}$) and nested training-set subsampling ($\{20\%, 40\%, 60\%, 80\%, 100\%\}$) compared alongside `Magpie XGBoost`.
- **`src/eval/interpretability.py` & `src/eval/plotting.py`:** Extracts head-averaged attention heatmaps and top-magnitude univariate B-spline edge activations (`results/eval/splines_*.json`) labeled explicitly as surrogate sensitivities rather than physical laws.

### Likely Examiner Questions & Answers

1. **Q: What is the theoretical caveat with Deep Evidential Regression's aleatoric/epistemic split (Meinert et al., 2023)?**
   - **A:** Meinert et al. (AAAI 2023) proved that Deep Evidential Regression is a regularization-steered heuristic rather than exact second-order Bayesian inference: the regularizer $|y-\gamma|(2\nu+\alpha)$ induces optimization coupling between $\gamma$, $\nu$, and $\alpha$ that can cause $(\sigma_{\text{ale}}, \sigma_{\text{epi}})$ to conflate or vary sensitively with $\lambda$. That is why we test OOD behavior, noise injection, calibration, sparsification, and a 5-member Deep Ensemble empirically and report only what the data actually shows.

2. **Q: Why evaluate `matbench_expt_gap` separately on metals ($E_g = 0$) vs. non-metals ($E_g > 0$) and clip displayed predictions at zero?**
   - **A:** Over half (`53.21%`) of `matbench_expt_gap` consists of zero-gap metals. Physical band gaps cannot be negative, so clipping negative regression outputs at `0.0` eV removes unphysical predictions, while separate metal/non-metal reporting exposes whether a model merely predicts near-zero averages or genuinely discriminates semiconductors from metals.

3. **Q: What does AUSE (Area Under Sparsification Error) measure compared to calibration ECE?**
   - **A:** Calibration checks whether interval widths match true error frequencies globally (average scale accuracy). Sparsification and AUSE check *ranking* quality—whether dropping the most uncertain compounds reduces test MAE almost as steeply as an oracle sorting by true $|y - \hat{y}|$.

4. **Q: Why match the MLP ablation parameter count (`153,284` vs `152,420`) to `EvKAN-Attn`?**
   - **A:** Each `KANLinear` edge holds $G + p + 2$ scalar parameters (`10x` a standard linear weight for `G=5, p=3`). If an MLP ablation kept the same hidden width `32`, it would have ~`5x` fewer parameters and confound architectural inductive bias with raw capacity. Scaling the MLP hidden width by `10x` isolates the spline activation mechanism at matched parameter budget.

5. **Q: Did your OOD and noise-injection experiments support or challenge Deep Evidential Regression's epistemic/aleatoric disentanglement?**
   - **A:** They empirically confirmed **Meinert et al. (2023)**'s nuance! While single-pass `EvKAN-Attn` gave strong in-distribution error correlation on `matbench_expt_gap` (Spearman $\rho = 0.708$) and increased $\sigma_{\text{epi}}$ on `Gap: Leave-Halides-Out` (ratio `1.36`, $p = 1.46 \times 10^{-6}$) and `Steels: Leave-Cluster-Out` (AUROC `0.661`, $p = 4.74 \times 10^{-3}$), it failed to elevate $\sigma_{\text{epi}}$ on `Gap: Leave-Te-Out` (ratio `0.72`, AUROC `0.478`) because `Mat2Vec` smoothly relates unseen `Te` to `Se`/`S`, and injected label noise increased *both* $\sigma_{\text{ale}}$ and $\sigma_{\text{epi}}$. In contrast, the `5x` Deep Ensemble raised $\sigma_{\text{epi}}$ reliably on all 4 OOD splits (AUROC `0.68–0.80`), though at `5x` cost and worse MAE on `expt_gap` (`0.583` vs `0.430` eV). We report these strengths and limitations transparently.

---

## Phase 5: Sustainability-Constrained Inverse Design (`src/design/`, `scripts/build_elements_db.py`, `scripts/run_design.py`)

### 1. Element Sustainability Database & Scoring (`scripts/build_elements_db.py`, `src/design/sustainability.py`)
- **What it does:** Generates `data/elements.json` for all `118` elements recording SMACT supply concentration (`HHI_reserve`), SMACT `crustal_abundance_ppm`, curated environmental/toxicity tier (`low`, `moderate`, `high`), explicit missing-value flags (`missing_hhi_reserve=41`, `missing_crustal_abundance=32`), normalization formulas, and supply-risk tiers (`low`, `moderate`, `high`, `unknown`). `score_composition()` computes $S(\mathbf{x}) = \sum_i f_i S(e_i)$ using runtime-adjustable weights $(w_{\text{hhi}}, w_{\text{scarcity}}, w_{\text{tox}})$ (default `0.4 / 0.3 / 0.3`), renormalizing weights over non-missing fields when an element lacks an indicator (e.g., `H` lacks SMACT `HHI_r`).
- **Why it was chosen:** Keeping risk factors normalized in `[0, 1]` with explicit sources and missing-data flags avoids silent zero-imputation (which would falsely reward elements with undocumented supply risk) and enables live re-weighting in the Phase 6 web workbench without re-running optimization.

### 2. Charge Neutrality & Feasibility (`src/design/charge_neutrality.py`)
- **What it does:** Screens candidate discrete compositions using SMACT's documented non-zero oxidation states plus `smact.screening.pauling_test` (with a pymatgen `oxi_state_guesses` fallback for `is_charge_neutral_formula`).
- **Why it was chosen:** Enforcing mixed cation/anion polarity and Pauling electronegativity ordering rules out unphysical intermetallics or inverted oxidation assignments (e.g., assigning negative charge to an electropositive metal against electronegative chalcogens/pnictides).

### 3. NSGA-II Multi-Objective Optimization & Repair (`src/design/optimizer.py`, `scripts/run_design.py`)
- **What it does:** Runs 3-objective minimization in `pymoo` (`NSGA2`) over the fold-0 `seed=42` `EvKAN-Attn` surrogate on GPU:
  1. Target objective: `-y_hat` (`maximize` default) or `|y_hat - target|` (`target=2000.0` MPa) for Fe-based steels (`Fe >= max(train_min, 0.50)`, element bounds strictly within training `[min, max]`); `|clip(y_hat, 0) - 1.34|` for `2–4` element charge-neutral semiconductors over `76` stable training elements (excluding radioactive `Tc/Pm/Th/U` and noble `Xe`).
  2. Epistemic uncertainty $\sigma_{\text{epi}}(\mathbf{x})$ to steer away from under-constrained compositional extrapolation.
  3. Sustainability risk $S(\mathbf{x}) = \sum_i f_i S(e_i)$.
- **Repairs & Post-processing:** Steel offspring undergo exact bisection bounded-simplex projection (`sum(f) = 1`, `lb <= f <= ub`, optional trace thresholding) after crossover and mutation. Band-gap offspring undergo deterministic GCD-balanced stoichiometry repair for mixed-polarity charge neutrality plus a hard feasibility inequality constraint (`160/160` feasible in final population). Non-dominated solutions are L1-deduplicated (`l1_tol = 0.02`), checked against training compositions (`in_training_data`, `closest_training_formula`, `l1_distance_to_nearest_train`), labeled `"computational, not experimentally validated"`, and exported to `web/data/pareto_steels.json` and `web/data/pareto_gap.json`.

### Likely Phase 5 Viva Questions & Answers
1. **Q: Why use exact bounded simplex projection after crossover and mutation instead of a soft penalty on $\sum f_i \neq 1$?**
   - **A:** Soft penalties waste search budget on off-simplex compositions that violate physical mass balance and lie outside `EvKAN-Attn`'s training manifold ($\sum f_i = 1$). Exact bisection projection onto $\{v : \mathbf{l} \le v \le \mathbf{u}, \sum v_i = 1\}$ guarantees every evaluated steel offspring is strictly feasible and stays within the training element bounds (`Fe in [0.620, 0.860]`).

2. **Q: Why optimize continuous fractions for steels but bounded small integer stoichiometries (`2–4` elements) for band-gap semiconductors?**
   - **A:** Structural steels are solid-solution / maraging alloys whose compositions vary continuously across up to 14 alloying elements. In contrast, stoichiometric crystalline semiconductors require charge-balanced integer ratios (`A_a B_b C_c`) of `2–4` elements, which SMACT oxidation-state balancing and Pauling electronegativity testing enforce directly in discrete count space (`160/160` feasible).

3. **Q: What interesting materials-informatics trade-off did NSGA-II reveal on steels?**
   - **A:** Peak predicted strength (`2456.15` MPa) uses `Co=9.2%` and `Ni=9.8%` with low epistemic uncertainty (`30.43` MPa) and sustainability score `0.1344`. Pushing Co down toward `0.01%` lowers risk to `0.1067` at `2024.5` MPa, while causing $\sigma_{\text{epi}}$ to rise above `72` MPa—showing the model transparently flags sparse Co-lean high-strength regimes.

4. **Q: Why do you flag training overlap AND label every candidate `computational, not experimentally validated`?**
   - **A:** First, an inverse optimizer can rediscover known training compounds without genuine discovery; measuring L1 distance and canonical reduced-formula match quantifies novelty (`0/43` steel and `0/60` band-gap Pareto candidates match training rows). Second, surrogate ML predictions and SMACT heuristics cannot confirm crystal phase stability, synthesizability, or mechanical/optoelectronic testing without DFT and laboratory synthesis.

---

## Phase 6: Interactive Web Workbench & UID (`src/api/app.py`, `web/`, `docs/UID.md`)

### 1. FastAPI Backend (`src/api/app.py`)
- **What it does:** Serves `GET /health` and `POST /predict` over the fold-0 `seed=42` `EvKAN-Attn` surrogates (`matbench_steels` in MPa and `matbench_expt_gap` in eV) and mounts `web/` statically at `/` with CORS enabled.
- **Why it was chosen:** Separating `/predict` from static `web/` JSON caches allows live evaluation of arbitrary valid user formulas on GPU/CPU while letting the identical frontend gracefully switch into **Offline Mode** over static files when the API is unreachable. Invalid formulas raise clean HTTP 422 diagnostics, negative band-gap predictions are clipped cleanly to `>= 0.0` eV while preserving `raw_predicted_value`, and SMACT Pauling charge-neutrality status + closest training composition (L1 distance) are returned per request.

### 2. Zero-Framework Frontend & Shared Formula Parser (`web/index.html`, `web/styles.css`, `web/js/{parser,charts,app}.js`)
- **What it does:** Implements all 8 interactive views using pure semantic HTML5, responsive CSS3 Grid/Flexbox with light/dark custom properties, ES-module vanilla JavaScript, and native HiDPI Canvas2D scatter/spline charts (`zero` external UI or charting libraries).
- **Why it was chosen:** Satisfies strict UID vanilla-stack rules and eliminates client/server divergence by matching `web/js/parser.js` directly against `src/data/formula_parser.py` via cross-language automated parity tests (`node tests/test_parser_parity.mjs`). Color-coded element risk badges always pair hue with distinct border styles and explicit text labels (`LOW RISK`, `MOD RISK`, `HIGH RISK`, `UNKNOWN`), two separate meters display $\sigma_{\text{ale}}$ vs $\sigma_{\text{epi}}$, and Offline Mode never fabricates unknown predictions.

### Likely Phase 6 Viva Questions & Answers
1. **Q: How do you guarantee the JavaScript formula parser agrees with Python's `pymatgen` parser?**
   - **A:** Both parsers share the exact 118-element IUPAC symbol table, sort normalized `(element, fraction)` pairs by ascending atomic number `Z`, enforce strictly positive finite stoichiometric coefficients, and verify balanced matching brackets (`()`, `[]`). In `tests/test_api_and_js_parser.py`, `pytest` executes Node (`tests/test_parser_parity.mjs`) over shared valid and malformed inputs and asserts `<= 1e-9` fraction parity; this test even caught a discrepancy where `pymatgen` ignored mismatched `[` vs `)`, prompting us to add `_validate_brackets()` in Python as well.

2. **Q: What happens if a user types an arbitrary novel formula while the FastAPI backend is down?**
   - **A:** On startup or timeout (`1600ms`), `/health` marks Offline Mode active with a visible banner. For an exact precomputed Pareto candidate (`L1 < 1e-3`), the UI displays its cached result flagged as `Offline Precomputed Cache` with live client-side sustainability re-scoring. For any other unknown formula, the dashboard explicitly reports `Unavailable (Offline)` for the property/uncertainty bars while still showing exact client-side stoichiometry and sustainability breakdown—never showing an invented prediction.

3. **Q: How does the interface satisfy WCAG accessibility without sacrificing information density?**
   - **A:** Semantic landmarks (`header`, `nav[role=tablist]`, `main`, `aside`), WAI-ARIA Left/Right tab switching, `:focus-visible` rings, >= 4.5:1 AA contrast across both Light and Dark themes, keyboard-focusable table rows paired with Canvas hover/click selection, and triple visual+border+text risk cues so color is never the sole indicator.

---

## Phase 7: Final Report, Reference Audit & Submission (`docs/REPORT.md`, `docs/SLIDES_AND_DEMO.md`, `README.md`)

### 1. Publisher Reference Audit & Taylor Sparks Lineage
- **What was audited:** All 7 references in `DOC-20261121-WA0032.pdf` were checked directly against publisher DOIs and proceedings indices (`Dunn 2020`, `Zhuo 2018`, `Wang & Sparks 2021`, `De Breuck 2021`, `Amini 2020`, `Liu 2025`, `Zu 2026`). All 7 match real publications (`Nano Letters 26(15)` 2026, `ICLR 2025 Oral`, etc.).
- **Taylor Sparks conceptual overlap:** Verified two direct pillars from **Taylor D. Sparks (University of Utah)**: (1) **CrabNet** (Wang, Kauwe, Murdock, & Sparks, 2021, Ref 3)—composition-restricted element attention + Mat2Vec embeddings + fractional encodings + Matbench evaluation baselines; and (2) **Gaultois, Sparks et al. (2013)**—introducing Herfindahl–Hirschman Index reserve concentration (`HHI_R`) and crustal scarcity screening in materials informatics, supplied through `SMACT`.

### 2. Rewriting Unsupported Abstract Claims
- **Why edits were documented explicitly:** Experimental findings did not fully support unconstrained claims of *mathematical disentanglement* (`Gap: Leave-Te-Out` failed with `AUROC = 0.478`; label noise inflated both $\sigma_{\text{ale}}$ and $\sigma_{\text{epi}}$, supporting Meinert et al. 2023) or *KAN layers preventing MLP small-sample overfitting* (`MLP Instead of KAN` with `153,284` params achieved `107.68` MPa vs `110.47` MPa and `0.4243` eV vs `0.4303` eV). Following Rule 1 and Rule 2, `docs/REPORT.md` provides a corrected abstract paired with a point-by-point list of changes.

### Likely Phase 7 Viva Questions & Answers
1. **Q: If `Magpie + XGBoost` and parameter-matched `MLP` performed competitively or better in MAE/R², why keep `EvKAN-Attn`?**
   - **A:** `EvKAN-Attn` still significantly beats the end-to-end neural baselines (`CrabNet Reimpl` `11.99M` params and attention-free `EWKAN-style`) in a compact `152k`-parameter footprint (`~75 MiB` VRAM), achieves best Student-t NLL (`-0.477`) and calibration (`ECE = 0.083`) on experimental band gaps alongside strong Spearman error correlation (`0.708`), and supplies differentiable composition-attention + spline inspection that tree models lack. Crucially, reporting where XGBoost and Deep Ensembles outperform it demonstrates scientific honesty.

2. **Q: What does this project intentionally NOT claim?**
   - **A:** It does not claim experimental validation or DFT convex-hull phase stability for any NSGA-II candidate, does not claim causal physical law discovery from latent KAN spline plots, and explicitly adopts Meinert et al. (2023)'s warning that single-pass evidential epistemic/aleatoric splits are heuristic.







