"""Build documented elemental sustainability lookup table ``data/elements.json``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import smact
from pymatgen.core import Element

from src.data.datasets import load_task_dataframe

# Documented toxicological & regulatory classification:
# High (1.0): EU RoHS 3 restricted heavy metals (Cd, Hg, Pb), IARC Group 1 / ATSDR high-priority
# toxic metalloids/elements (Be, As, Tl, Sb, Te), and radioactive elements (Tc, Pm, Z >= 84).
HIGH_TOXICITY_ELEMENTS = {
    "Be", "As", "Cd", "Sb", "Te", "Hg", "Tl", "Pb",
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
    "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
}

# Moderate (0.5): occupational/environmental concern metals & sensitizers (IARC/EU CMR: Cr, Co, Ni, V, Se)
MODERATE_TOXICITY_ELEMENTS = {"V", "Cr", "Co", "Ni", "Se"}

CA_FLOOR_PPM = 1e-6
CA_MAX_PPM = 461000.0  # Oxygen crustal abundance in SMACT/CRC (461,000 mg/kg)


def _classify_supply_risk_tier(hhi_r: float | None) -> str:
    """US DOJ / FTC Herfindahl-Hirschman concentration tiers (<1500, 1500-2500, >2500)."""
    if hhi_r is None:
        return "unknown"
    if hhi_r < 1500.0:
        return "low"
    if hhi_r <= 2500.0:
        return "moderate"
    return "high"


def build_elements_database(root: Path) -> dict[str, Any]:
    """Assemble 118-element sustainability metadata from SMACT and pymatgen."""
    steels_df = load_task_dataframe("matbench_steels")
    gap_df = load_task_dataframe("matbench_expt_gap")
    steels_vocab = {el for elems in steels_df["elements"] for el in elems}
    gap_vocab = {el for elems in gap_df["elements"] for el in elems}

    log_max = math.log10(CA_MAX_PPM)
    log_min = math.log10(CA_FLOOR_PPM)

    elements_map: dict[str, dict[str, Any]] = {}
    for z in range(1, 119):
        pg_el = Element.from_Z(z)
        sym = pg_el.symbol
        try:
            sm_el = smact.Element(sym)
            raw_hhi = getattr(sm_el, "HHI_r", None)
            raw_hhi_p = getattr(sm_el, "HHI_p", None)
            raw_ca = getattr(sm_el, "crustal_abundance", None)
            oxi_states = [int(x) for x in (getattr(sm_el, "oxidation_states", None) or []) if x != 0]
        except Exception:
            raw_hhi, raw_hhi_p, raw_ca, oxi_states = None, None, None, []

        hhi_r = None if (raw_hhi is None or (isinstance(raw_hhi, float) and math.isnan(raw_hhi))) else float(raw_hhi)
        hhi_p = None if (raw_hhi_p is None or (isinstance(raw_hhi_p, float) and math.isnan(raw_hhi_p))) else float(raw_hhi_p)
        ca_ppm = None if (raw_ca is None or (isinstance(raw_ca, float) and math.isnan(raw_ca))) else float(raw_ca)

        supply_risk_norm = (
            None if hhi_r is None else round(float(min(max(hhi_r / 10000.0, 0.0), 1.0)), 6)
        )
        if ca_ppm is None:
            scarcity_norm = None
        else:
            log_ca = math.log10(max(ca_ppm, CA_FLOOR_PPM))
            scarcity_norm = round(float(min(max((log_max - log_ca) / (log_max - log_min), 0.0), 1.0)), 6)

        if sym in HIGH_TOXICITY_ELEMENTS:
            tox_flag = "high"
            tox_norm = 1.0
        elif sym in MODERATE_TOXICITY_ELEMENTS:
            tox_flag = "moderate"
            tox_norm = 0.5
        else:
            tox_flag = "low"
            tox_norm = 0.0

        elements_map[sym] = {
            "symbol": sym,
            "atomic_number": z,
            "name": pg_el.long_name,
            "atomic_mass": float(pg_el.atomic_mass),
            "hhi_reserve": hhi_r,
            "hhi_production": hhi_p,
            "crustal_abundance_ppm": ca_ppm,
            "missing_hhi_reserve": hhi_r is None,
            "missing_crustal_abundance": ca_ppm is None,
            "supply_risk_norm": supply_risk_norm,
            "scarcity_norm": scarcity_norm,
            "toxicity_flag": tox_flag,
            "toxicity_norm": tox_norm,
            "supply_risk_tier": _classify_supply_risk_tier(hhi_r),
            "oxidation_states": oxi_states,
            "in_matbench_steels": sym in steels_vocab,
            "in_matbench_expt_gap": sym in gap_vocab,
        }

    return {
        "metadata": {
            "version": "1.0",
            "default_weights": {
                "hhi_reserve": 0.4,
                "scarcity": 0.3,
                "toxicity": 0.3,
            },
            "sources": {
                "hhi_reserve": (
                    "Gaultois et al. (2013), Chem. Mater. 25(15), 2911-2920 via SMACT 4.0.2 "
                    "(smact.Element.HHI_r), Herfindahl-Hirschman Index on 0-10000 scale; null when missing."
                ),
                "crustal_abundance_ppm": (
                    "CRC Handbook of Chemistry and Physics via SMACT 4.0.2 "
                    "(smact.Element.crustal_abundance) in mg/kg (ppm); null when missing."
                ),
                "toxicity_flag": (
                    "Three-tier flag (low=0.0, moderate=0.5, high=1.0) documented from EU RoHS 3 "
                    "(Cd, Hg, Pb), ATSDR/IARC Group 1 toxic elements (Be, As, Sb, Te, Tl), "
                    "occupational/CMR metals (V, Cr, Co, Ni, Se), and radiotoxicity (Tc, Pm, Z>=84)."
                ),
                "oxidation_states": "SMACT 4.0.2 (smact.Element.oxidation_states, nonzero).",
            },
            "normalization": {
                "supply_risk_norm": "clip(hhi_reserve / 10000, 0, 1); null if hhi_reserve is missing.",
                "scarcity_norm": (
                    "clip((log10(461000) - log10(max(crustal_abundance_ppm, 1e-6))) / "
                    "(log10(461000) - log10(1e-6)), 0, 1); null if crustal_abundance_ppm is missing."
                ),
                "toxicity_norm": "low -> 0.0, moderate -> 0.5, high -> 1.0.",
                "supply_risk_tier": (
                    "US DOJ/FTC HHI thresholds: low (<1500), moderate (1500-2500), "
                    "high (>2500), unknown (missing)."
                ),
                "composite_score_missing_policy": (
                    "Weighted mean over non-missing components for that element (weights renormalized "
                    "to sum to 1 over available fields; missing raw fields remain null)."
                ),
            },
        },
        "elements": elements_map,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    db = build_elements_database(root)
    out_path = root / "data" / "elements.json"
    out_path.write_text(json.dumps(db, indent=2) + "\n", encoding="utf-8")
    n_missing_hhi = sum(1 for v in db["elements"].values() if v["missing_hhi_reserve"])
    n_missing_ca = sum(1 for v in db["elements"].values() if v["missing_crustal_abundance"])
    print(f"Saved {len(db['elements'])} elements to {out_path} (missing HHI_r={n_missing_hhi}, missing CA={n_missing_ca})")


if __name__ == "__main__":
    main()
