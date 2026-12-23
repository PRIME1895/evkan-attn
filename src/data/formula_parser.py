"""Stoichiometric formula parser built on pymatgen with strict validation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from pymatgen.core import Composition, Element

_ZERO_COEFF_RE = re.compile(r"(?:[A-Za-z\)\]])0+(?:\.0+)?(?![.\d])")


def _validate_brackets(formula: str) -> None:
    """Reject mismatched or unclosed () / [] brackets before pymatgen parsing."""
    pairs = {")": "(", "]": "["}
    stack: list[str] = []
    for ch in formula:
        if ch in ("(", "["):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                raise ValueError(f"Mismatched or unexpected bracket {ch!r} in {formula!r}")
            stack.pop()
    if stack:
        raise ValueError(f"Unclosed bracket {stack[-1]!r} in {formula!r}")


@dataclass(frozen=True)
class ParsedFormula:
    """Canonical normalized composition representation of a chemical formula."""

    raw_formula: str
    pairs: tuple[tuple[str, float], ...]
    elements: tuple[str, ...]
    fractions: tuple[float, ...]
    atomic_numbers: tuple[int, ...]
    reduced_formula: str


def parse_formula(formula: str) -> ParsedFormula:
    """Parse a chemical formula with pymatgen into normalized (element, atomic fraction) pairs.

    Raises:
        ValueError: If the formula is empty, malformed, contains invalid/dummy elements,
            negative or zero stoichiometric coefficients, or fails normalization.
    """
    if not isinstance(formula, str):
        raise ValueError(f"Formula must be a string, got {type(formula).__name__}")

    cleaned = formula.strip()
    if not cleaned:
        raise ValueError("Formula cannot be empty")

    if _ZERO_COEFF_RE.search(cleaned):
        raise ValueError(f"Zero stoichiometric coefficient is not allowed in {formula!r}")

    _validate_brackets(cleaned)

    try:
        comp = Composition(cleaned)
    except Exception as exc:
        raise ValueError(f"Invalid chemical formula {formula!r}: {exc}") from exc

    el_amt = comp.get_el_amt_dict()
    if not el_amt:
        raise ValueError(f"No valid elements parsed from {formula!r}")

    validated: list[tuple[int, str, float]] = []
    total = 0.0
    for sym, amt in el_amt.items():
        try:
            elem = Element(sym)
        except Exception as exc:
            raise ValueError(f"Unknown or non-element species {sym!r} in {formula!r}") from exc

        val = float(amt)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid amount {amt!r} for element {sym!r} in {formula!r}")

        validated.append((elem.Z, elem.symbol, val))
        total += val

    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(f"Total atomic amount must be positive in {formula!r}")

    # Canonical sort by atomic number Z ensures deterministic feature ordering.
    validated.sort(key=lambda item: item[0])

    pairs = tuple((sym, amt / total) for _, sym, amt in validated)
    frac_sum = sum(frac for _, frac in pairs)
    if not math.isclose(frac_sum, 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Normalized fractions sum to {frac_sum}, expected 1.0")

    return ParsedFormula(
        raw_formula=cleaned,
        pairs=pairs,
        elements=tuple(sym for sym, _ in pairs),
        fractions=tuple(frac for _, frac in pairs),
        atomic_numbers=tuple(z for z, _, _ in validated),
        reduced_formula=comp.reduced_formula,
    )


def parse_to_pairs(formula: str) -> list[tuple[str, float]]:
    """Parse a formula string into a list of ``(element, atomic_fraction)`` pairs."""
    return list(parse_formula(formula).pairs)
