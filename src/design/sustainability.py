"""Documented weighted sustainability scoring S(element) and composition scoring."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_ELEMENTS_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "elements.json"
DEFAULT_SUSTAINABILITY_WEIGHTS = {
    "hhi_reserve": 0.4,
    "scarcity": 0.3,
    "toxicity": 0.3,
}


@lru_cache(maxsize=4)
def load_elements_db(path: Path = DEFAULT_ELEMENTS_DB_PATH) -> dict[str, Any]:
    """Load and cache ``data/elements.json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_element_sustainability(
    symbol: str,
    weights: Mapping[str, float] | None = None,
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute S(element) in [0, 1] as a weighted sum over non-missing normalized risk factors."""
    data = db or load_elements_db()
    if symbol not in data["elements"]:
        raise KeyError(f"Unknown element symbol {symbol!r} in elements database")

    w_in = dict(DEFAULT_SUSTAINABILITY_WEIGHTS if weights is None else weights)
    el = data["elements"][symbol]

    components = {
        "hhi_reserve": el["supply_risk_norm"],
        "scarcity": el["scarcity_norm"],
        "toxicity": el["toxicity_norm"],
    }

    active_weight_sum = 0.0
    weighted_sum = 0.0
    missing_fields: list[str] = []
    for key, val in components.items():
        w = max(0.0, float(w_in.get(key, 0.0)))
        if val is None:
            missing_fields.append(key)
            continue
        weighted_sum += w * float(val)
        active_weight_sum += w

    score = float(weighted_sum / active_weight_sum) if active_weight_sum > 0.0 else 0.0
    return {
        "symbol": symbol,
        "score": score,
        "supply_risk_tier": el["supply_risk_tier"],
        "toxicity_flag": el["toxicity_flag"],
        "missing_fields": missing_fields,
        "components": components,
    }


def score_composition(
    pairs: Sequence[tuple[str, float]],
    weights: Mapping[str, float] | None = None,
    db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute sum_i f_i * S(e_i) and per-element metadata for a normalized composition."""
    data = db or load_elements_db()
    total_score = 0.0
    element_details: list[dict[str, Any]] = []
    any_missing: set[str] = set()

    for sym, frac in pairs:
        f = float(frac)
        el_res = compute_element_sustainability(sym, weights=weights, db=data)
        total_score += f * el_res["score"]
        any_missing.update(el_res["missing_fields"])
        element_details.append(
            {
                "symbol": sym,
                "fraction": f,
                "element_score": round(el_res["score"], 6),
                "supply_risk_tier": el_res["supply_risk_tier"],
                "toxicity_flag": el_res["toxicity_flag"],
                "missing_fields": el_res["missing_fields"],
            }
        )

    return {
        "sustainability_score": float(total_score),
        "weights_used": dict(DEFAULT_SUSTAINABILITY_WEIGHTS if weights is None else weights),
        "missing_fields_present": sorted(any_missing),
        "elements": element_details,
    }
