/**
 * Pure vanilla ES-module stoichiometric formula parser matching src/data/formula_parser.py.
 * Supports nested (), [], decimals, internal/outer whitespace, and atomic fraction normalization.
 */

export const ELEMENT_SYMBOLS = [
  "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
  "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
  "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
  "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
  "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
  "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
  "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
  "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
  "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
  "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

export const ELEMENT_Z = Object.fromEntries(
  ELEMENT_SYMBOLS.map((sym, idx) => [sym, idx + 1]),
);

export class FormulaParserError extends Error {
  constructor(message) {
    super(message);
    this.name = "FormulaParserError";
  }
}

/**
 * Parse a chemical formula string into canonically Z-sorted normalized (element, fraction) pairs.
 * Throws FormulaParserError on invalid syntax, unknown symbols, unmatched brackets, or <= 0 coefficients.
 */
export function parseFormula(formula) {
  if (typeof formula !== "string") {
    throw new FormulaParserError(`Formula must be a string, got ${typeof formula}.`);
  }
  const cleaned = formula.trim();
  if (!cleaned) {
    throw new FormulaParserError("Formula cannot be empty.");
  }

  let pos = 0;
  const n = cleaned.length;

  function skipWhitespace() {
    while (pos < n && /\s/.test(cleaned[pos])) {
      pos += 1;
    }
  }

  function parseOptionalNumber() {
    skipWhitespace();
    const rest = cleaned.slice(pos);
    const match = rest.match(/^(?:\d+(?:\.\d+)?|\.\d+)/);
    if (!match) {
      return 1.0;
    }
    const token = match[0];
    // Reject immediately contiguous extra dots like 1.2.3
    const nextIdx = pos + token.length;
    if (nextIdx < n && cleaned[nextIdx] === ".") {
      throw new FormulaParserError(`Malformed decimal coefficient near '${cleaned.slice(pos, pos + 8)}'.`);
    }
    const val = Number(token);
    if (!Number.isFinite(val) || val <= 0) {
      throw new FormulaParserError(`Zero or non-positive stoichiometric coefficient '${token}' is not allowed.`);
    }
    pos += token.length;
    return val;
  }

  function parseGroup(expectedClosing) {
    const counts = Object.create(null);
    let itemCount = 0;

    while (pos < n) {
      skipWhitespace();
      if (pos >= n) {
        break;
      }
      const ch = cleaned[pos];

      if (expectedClosing !== null && ch === expectedClosing) {
        if (itemCount === 0) {
          throw new FormulaParserError("Empty bracket group is not allowed.");
        }
        pos += 1;
        return counts;
      }

      if (ch === ")" || ch === "]") {
        if (expectedClosing === null) {
          throw new FormulaParserError(`Unmatched closing bracket '${ch}' at position ${pos}.`);
        }
        throw new FormulaParserError(`Mismatched bracket: expected '${expectedClosing}' but found '${ch}'.`);
      }

      if (ch === "(" || ch === "[") {
        const closing = ch === "(" ? ")" : "]";
        pos += 1;
        const inner = parseGroup(closing);
        const mult = parseOptionalNumber();
        for (const [el, amt] of Object.entries(inner)) {
          counts[el] = (counts[el] || 0) + amt * mult;
        }
        itemCount += 1;
        continue;
      }

      if (/[A-Z]/.test(ch)) {
        const symMatch = cleaned.slice(pos).match(/^[A-Z][a-z]*/);
        const sym = symMatch[0];
        if (!Object.prototype.hasOwnProperty.call(ELEMENT_Z, sym)) {
          throw new FormulaParserError(`Unknown chemical element symbol '${sym}'.`);
        }
        pos += sym.length;
        const amt = parseOptionalNumber();
        counts[sym] = (counts[sym] || 0) + amt;
        itemCount += 1;
        continue;
      }

      if (ch === "-") {
        throw new FormulaParserError(`Negative stoichiometric coefficient or invalid '-' at position ${pos}.`);
      }
      if (/[\d.]/.test(ch)) {
        throw new FormulaParserError(`Number at position ${pos} must follow an element symbol or closing bracket.`);
      }
      throw new FormulaParserError(`Unexpected character '${ch}' at position ${pos}.`);
    }

    if (expectedClosing !== null) {
      throw new FormulaParserError(`Unclosed bracket: missing '${expectedClosing}'.`);
    }
    return counts;
  }

  const counts = parseGroup(null);
  const entries = Object.entries(counts);
  if (entries.length === 0) {
    throw new FormulaParserError(`No valid elements parsed from '${cleaned}'.`);
  }

  let total = 0;
  for (const [, amt] of entries) {
    if (!Number.isFinite(amt) || amt <= 0) {
      throw new FormulaParserError("Total atomic amounts must be positive and finite.");
    }
    total += amt;
  }
  if (!Number.isFinite(total) || total <= 0) {
    throw new FormulaParserError("Total atomic amount must be positive.");
  }

  // Canonical sort by atomic number Z matches Python parse_formula
  entries.sort((a, b) => ELEMENT_Z[a[0]] - ELEMENT_Z[b[0]]);

  const pairs = entries.map(([el, amt]) => [el, amt / total]);
  const elements = pairs.map(([el]) => el);
  const fractions = pairs.map(([, fr]) => fr);
  const atomicNumbers = elements.map((el) => ELEMENT_Z[el]);

  const normalizedFormula = pairs
    .map(([el, fr]) => {
      const s = Number(fr.toFixed(4)).toString();
      return `${el}${s}`;
    })
    .join("");

  return {
    rawFormula: cleaned,
    pairs,
    elements,
    fractions,
    atomicNumbers,
    normalizedFormula,
  };
}
