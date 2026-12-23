"""SMACT / pymatgen oxidation-state charge-neutrality screening for inorganic compounds."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Sequence

import smact
from pymatgen.core import Composition
from smact.screening import pauling_test


@lru_cache(maxsize=128)
def get_pauling_eneg(symbol: str) -> float | None:
    """Fetch Pauling electronegativity for an element from SMACT."""
    try:
        val = smact.Element(symbol).pauling_eneg
        return float(val) if val is not None else None
    except Exception:
        return None


@lru_cache(maxsize=128)
def get_nonzero_oxidation_states(symbol: str) -> tuple[int, ...]:
    """Fetch documented nonzero oxidation states for an element from SMACT."""
    try:
        el = smact.Element(symbol)
        states = tuple(int(s) for s in (el.oxidation_states or []) if s != 0)
        return states
    except Exception:
        return ()


def is_charge_neutral_counts(
    elements: Sequence[str],
    counts: Sequence[int],
    require_mixed_polarity: bool = True,
    use_pauling_test: bool = True,
) -> tuple[bool, tuple[int, ...] | None]:
    """Check if integer stoichiometry counts admit charge-neutral SMACT oxidation states."""
    if len(elements) != len(counts) or len(elements) == 0:
        return False, None

    oxi_lists = [get_nonzero_oxidation_states(el) for el in elements]
    if any(len(ox) == 0 for ox in oxi_lists):
        return False, None
    enegs = [get_pauling_eneg(el) for el in elements] if use_pauling_test else None

    # Sort descending by count or prune suffix bounds for microsecond backtracking
    n = len(elements)
    suffix_min = [0] * (n + 1)
    suffix_max = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        c = int(counts[i])
        suffix_min[i] = suffix_min[i + 1] + c * min(oxi_lists[i])
        suffix_max[i] = suffix_max[i + 1] + c * max(oxi_lists[i])

    chosen = [0] * n

    def _dfs(idx: int, running_charge: int) -> bool:
        if running_charge + suffix_min[idx] > 0 or running_charge + suffix_max[idx] < 0:
            return False
        if idx == n:
            if running_charge != 0:
                return False
            if require_mixed_polarity and n >= 2:
                if not (any(q > 0 for q in chosen) and any(q < 0 for q in chosen)):
                    return False
            if enegs is not None and not pauling_test(chosen, enegs, list(elements)):
                return False
            return True
        c = int(counts[idx])
        for q in oxi_lists[idx]:
            chosen[idx] = q
            if _dfs(idx + 1, running_charge + c * q):
                return True
        return False

    if _dfs(0, 0):
        return True, tuple(chosen)
    return False, None


def is_charge_neutral_formula(
    pairs: Sequence[tuple[str, float]],
    max_denominator: int = 24,
) -> tuple[bool, str]:
    """Check charge neutrality for normalized (element, fraction) pairs via SMACT + pymatgen."""
    if len(pairs) < 2:
        return False, "single_element"

    elems = [el for el, _ in pairs]
    # Convert atomic fractions to clean small integers via rational approximation
    ratios = [Fraction(float(fr)).limit_denominator(max_denominator) for _, fr in pairs]
    lcm_den = 1
    for r in ratios:
        lcm_den = (lcm_den * r.denominator) // math_gcd(lcm_den, r.denominator)
    counts = [int(r * lcm_den) for r in ratios]
    g = 0
    for c in counts:
        g = math_gcd(g, c)
    if g > 1:
        counts = [c // g for c in counts]

    if sum(counts) <= 64:
        ok, states = is_charge_neutral_counts(elems, counts)
        if ok:
            return True, f"smact:{dict(zip(elems, states or ()))}"

    # Fallback check with pymatgen oxi_state_guesses for integer/simple formulas
    try:
        comp = Composition(dict(zip(elems, counts)))
        guesses = comp.oxi_state_guesses(max_sites=32)
        if guesses:
            return True, f"pymatgen:{guesses[0]}"
    except Exception:
        pass
    return False, "not_charge_neutral"


def math_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)
