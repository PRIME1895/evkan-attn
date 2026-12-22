# Phase 1 Exploratory Data Analysis (`docs/EDA.md`)

Generated programmatically by [run_eda.py](file:///home/PRIME1895/Ev-KAN/scripts/run_eda.py) from Matbench datasets loaded via `matminer` and verified against [eda_summary.json](file:///home/PRIME1895/Ev-KAN/results/eda/eda_summary.json).

---

## 1. Dataset Overview & Integrity

| Dataset | Samples ($N$) | Target Column | Unit | Missing Values | Unique Elements |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `matbench_steels` | 312 | `yield strength` | MPa | 0 | 14 |
| `matbench_expt_gap` | 4,604 | `gap expt` | eV | 0 | 81 |

All 14 elements present in `matbench_steels` are a subset of the 81 elements present in `matbench_expt_gap` (`union_unique_elements = 81`). Every formula parses cleanly with `pymatgen` into normalized `(element, atomic fraction)` pairs summing to `1.0`.

---

## 2. Target Distributions

| Statistic | `matbench_steels` (MPa) | `matbench_expt_gap` (eV, all) | `matbench_expt_gap` (eV, $> 0$) |
| :--- | ---: | ---: | ---: |
| **Count** | 312 | 4,604 | 2,154 |
| **Mean** | 1,421.00 | 0.976 | 2.086 |
| **Pop. Std ($\sigma$)** | 301.41 | 1.445 | 1.465 |
| **Sample Std ($s$)** | 301.89 | 1.445 | — |
| **Min** | 1,005.90 | 0.000 | — |
| **Q25** | 1,219.48 | 0.000 | — |
| **Median** | 1,344.20 | 0.000 | 1.930 |
| **Q75** | 1,576.08 | 1.8125 | — |
| **Max** | 2,510.30 | 11.700 | — |
| **Skewness** | +1.397 | +1.932 | — |
| **1.5×IQR Outliers** | 13 | 121 | — |

### Zero Band-Gap Share (`matbench_expt_gap`)
- **Zero band gap ($E_g = 0$ eV, metals):** `2,450 / 4,604` (**53.21%**).
- **Non-zero band gap ($E_g > 0$ eV, non-metals):** `2,154 / 4,604` (**46.79%**).
- **Photovoltaic window ($1.1 \le E_g \le 1.6$ eV around 1.34 eV):** `308` compounds.

Because more than half of `matbench_expt_gap` sits at `0.0 eV`, our inner validation split (`src/data/splits.py`) stratifies on `(gap == 0.0)` to preserve metal/non-metal balance, and Phase 4 will evaluate metals and non-metals separately alongside overall metrics.

![Target Distributions](../results/eda/target_distributions.png)

---

## 3. Elements per Compound

| Dataset | Min $k$ | Max $k$ | Mean $k$ | Median $k$ | Distribution |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `matbench_steels` | 10 | 13 | 11.72 | 12.0 | `10`: 1, `11`: 100, `12`: 197, `13`: 14 |
| `matbench_expt_gap` | 2 | 4 | 3.05 | 3.0 | `2`: 1,041, `3`: 2,287, `4`: 1,276 |

Steels are dense multi-component alloys (10–13 elements per sample, mostly 12), whereas `matbench_expt_gap` covers binary, ternary, and quaternary inorganic solids (739 entries use parenthesized stoichiometric groups like `Ag(AuS)2`).

![Elements per Compound](../results/eda/elements_per_compound.png)

---

## 4. Element Frequencies

- **`matbench_steels` (14 elements total):** `Al`, `Si`, `Cr`, `Mn`, `Fe`, `Co`, `Ni`, and `Mo` appear in **100.0%** (`312/312`) of alloys; `V` and `Nb` appear in **99.36%** (`310/312`); `C` in **91.67%** (`286/312`); `Ti` in **62.50%** (`195/312`); `N` in **13.78%** (`43/312`); and `W` in **5.13%** (`16/312`). Zero elements occur fewer than 5 times. Notice that **all 312 training steels contain Co, Ni, and Mo**, meaning inverse design minimizing scarce/costly alloying elements (Co, Mo, Ni) pushes composition vectors toward the edge of observed training stoichiometry—directly motivating epistemic uncertainty tracking ($\sigma_{\text{epi}}$).
- **`matbench_expt_gap` (81 elements total):** Top elements are `O` (`1,090`, 23.68%), `Se` (`676`, 14.68%), `S` (`652`, 14.16%), `Te` (`418`, 9.08%), `Cu` (`390`, 8.47%), `Ga` (`371`, 8.06%), `In` (`366`, 7.95%), `Ge` (`354`, 7.69%), `Li` (`346`, 7.52%), `P` (`340`, 7.38%), `Sb` (`338`, 7.34%), `Ba` (`269`, 5.84%), `Si` (`260`, 5.65%), `Sn` (`258`, 5.60%), and `B` (`238`, 5.17%). One element (`Xe`) appears fewer than 5 times.

![Element Frequencies](../results/eda/element_frequencies.png)

---

## 5. Duplicates & Composition Ambiguity

| Check | `matbench_steels` | `matbench_expt_gap` |
| :--- | ---: | ---: |
| Exact raw formula string duplicates | 0 | 0 |
| Pymatgen `reduced_formula` duplicates | 0 | 0 |
| Normalized fraction duplicates (rounded to 6 d.p.) | 0 | **3 pairs** |
| Normalized fraction duplicates (rounded to 4 d.p.) | 0 | **3 pairs** |

Inspection of the 3 normalized stoichiometry duplicate pairs in `matbench_expt_gap` reveals identical compositions recorded under different formula notations (because `pymatgen.Composition.reduced_formula` preserves non-integer stoichiometries) with **divergent experimental band gaps**:

1. `mb-expt-gap-1087` (`Cu1.8S1`, $E_g = 2.30$ eV) vs. `mb-expt-gap-1121` (`Cu9S5`, $E_g = 0.00$ eV)
2. `mb-expt-gap-1785` (`In1.5Cu0.5Se2.5`, $E_g = 1.24$ eV) vs. `mb-expt-gap-1829` (`In3CuSe5`, $E_g = 0.60$ eV)
3. `mb-expt-gap-3856` (`Te0.5Se0.5`, $E_g = 1.00$ eV) vs. `mb-expt-gap-3881` (`TeSe`, $E_g = 1.58$ eV)

We retain all 4,604 rows unchanged to preserve exact comparability with the official Matbench v0.1 protocol, while noting that these identical-composition, differing-gap pairs represent genuine **irreducible aleatoric / polymorph-missingness noise** in composition-only modeling.
