import assert from "node:assert/strict";
import { FormulaParserError, parseFormula } from "../web/js/parser.js";

const rawInput = process.argv[2];
if (!rawInput) {
  console.error("Expected JSON payload argument");
  process.exit(2);
}

const cases = JSON.parse(rawInput);

for (const item of cases.valid) {
  const parsed = parseFormula(item.formula);
  assert.equal(parsed.elements.length, item.elements.length, `element count mismatch for ${item.formula}`);
  assert.deepEqual(parsed.elements, item.elements, `element order mismatch for ${item.formula}`);
  assert.deepEqual(parsed.atomicNumbers, item.atomic_numbers, `atomic_numbers mismatch for ${item.formula}`);

  let sum = 0;
  for (let i = 0; i < parsed.fractions.length; i += 1) {
    const diff = Math.abs(parsed.fractions[i] - item.fractions[i]);
    assert.ok(diff <= 1e-9, `fraction mismatch for ${item.formula} element ${item.elements[i]}: ${parsed.fractions[i]} vs ${item.fractions[i]}`);
    sum += parsed.fractions[i];
  }
  assert.ok(Math.abs(sum - 1.0) <= 1e-9, `fraction sum != 1 for ${item.formula}`);
}

for (const badFormula of cases.invalid) {
  assert.throws(
    () => parseFormula(badFormula),
    (err) => err instanceof FormulaParserError || err instanceof Error,
    `Expected JS parser to reject invalid formula ${JSON.stringify(badFormula)}`,
  );
}

console.log(JSON.stringify({ valid_checked: cases.valid.length, invalid_checked: cases.invalid.length }));
