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
