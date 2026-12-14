// Glossary request sizing fields, with PySide6's values:
// - glossary_max_output_tokens: -1 (default) uses the main Max Output Tokens; a positive number is
//   the glossary's own limit.
// - manual_context_limit: how many earlier extraction exchanges a request remembers (default 5,
//   0 keeps none). It is a count, not a token budget.

export const DEFAULT_GLOSSARY_MAX_OUTPUT_TOKENS = -1;
export const DEFAULT_MANUAL_CONTEXT_LIMIT = 5;

function whole(value: unknown): number | null {
  const n = typeof value === "number" ? value : Number(String(value ?? "").trim());
  return Number.isFinite(n) && String(value ?? "").trim() !== "" ? Math.trunc(n) : null;
}

/** The stored glossary output limit: -1 (main limit) or a positive token count. */
export function glossaryMaxOutputTokens(value: unknown): number {
  const n = whole(value);
  if (n === null || n === 0 || n < -1) return DEFAULT_GLOSSARY_MAX_OUTPUT_TOKENS;
  return n;
}

/** The stored context limit: a whole number of exchanges, at least 0. */
export function manualContextLimit(value: unknown): number {
  const n = whole(value);
  if (n === null) return DEFAULT_MANUAL_CONTEXT_LIMIT;
  return Math.max(0, n);
}
