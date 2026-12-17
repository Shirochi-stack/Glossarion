// The stored form of `glossary_placeholder_texts`, as PySide6's Placeholder Text dialog writes it
// (GlossaryManager_GUI._store_placeholder_texts): {name: text, "@conditions": {name: [condition, ...]}}.
// A text or condition list equal to the built-in one is not stored.

export const CONDITIONS_KEY = "@conditions";

export type PlaceholderConfig = Record<string, unknown>;

function parse(stored: unknown): Record<string, unknown> {
  if (typeof stored === "string") {
    try {
      const v = JSON.parse(stored) as unknown;
      return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
    } catch {
      return {};
    }
  }
  return stored && typeof stored === "object" && !Array.isArray(stored) ? (stored as Record<string, unknown>) : {};
}

/** `_stored_placeholder_texts`: the string values. */
export function storedTexts(stored: unknown): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(parse(stored))) if (typeof v === "string") out[k] = v;
  return out;
}

/** `_stored_placeholder_conditions`: {name: [...]} for the known placeholder names. */
export function storedConditions(stored: unknown, names: string[]): Record<string, string[]> {
  const raw = parse(stored)[CONDITIONS_KEY];
  const out: Record<string, string[]> = {};
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return out;
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (names.includes(k) && Array.isArray(v)) out[k] = v.filter((c): c is string => typeof c === "string");
  }
  return out;
}

function compose(texts: Record<string, string>, conditions: Record<string, string[]>): PlaceholderConfig {
  const data: PlaceholderConfig = { ...texts };
  if (Object.keys(conditions).length > 0) data[CONDITIONS_KEY] = conditions;
  return data;
}

const sameList = (a: string[], b: string[]) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Save (the dialog's 💾 Save) one placeholder's text and conditions. */
export function savePlaceholder(
  stored: unknown,
  names: string[],
  item: { name: string; default: string; default_conditions: string[] },
  text: string,
  conditions: string[],
): PlaceholderConfig {
  const texts = storedTexts(stored);
  if (text === item.default) delete texts[item.name];
  else texts[item.name] = text;
  const conds = storedConditions(stored, names);
  if (sameList(conditions, item.default_conditions)) delete conds[item.name];
  else conds[item.name] = [...conditions];
  return compose(texts, conds);
}

/** Reset to Default: one placeholder's stored text and conditions removed. */
export function resetPlaceholder(stored: unknown, names: string[], name: string): PlaceholderConfig {
  const texts = storedTexts(stored);
  const conds = storedConditions(stored, names);
  delete texts[name];
  delete conds[name];
  return compose(texts, conds);
}

/** The dialog's status line (`refresh_status`). */
export function placeholderStatus(opts: {
  stored: boolean;
  conditionsEdited: boolean;
  unsaved: boolean;
}): string {
  let label = opts.stored ? "Edited" : "Default text";
  if (opts.conditionsEdited) label += ", edited conditions";
  if (opts.unsaved) label += " (unsaved changes)";
  return label;
}

// Interactive Images placeholder texts (PySide6 interactive_images_core.set_placeholder_text):
// {name: text} in `interactive_images_placeholder_texts` (known names only, a text equal to the
// built-in one left out); `reference_line` keeps its own key.
export const II_PLACEHOLDER_TEXTS_KEY = "interactive_images_placeholder_texts";
export const II_REFERENCE_LINE_KEY = "interactive_images_reference_line";

/** The [setting key, value] to write when an Interactive Images placeholder's text is saved. */
export function setInteractivePlaceholderText(
  stored: unknown,
  names: string[],
  item: { name: string; default: string },
  text: string,
): [string, unknown] {
  if (item.name === "reference_line") return [II_REFERENCE_LINE_KEY, text];
  const known = names.filter((n) => n !== "reference_line");
  const texts: Record<string, string> = {};
  if (stored && typeof stored === "object" && !Array.isArray(stored)) {
    for (const [k, v] of Object.entries(stored as Record<string, unknown>)) {
      if (known.includes(k) && typeof v === "string") texts[k] = v;
    }
  }
  if (text === item.default) delete texts[item.name];
  else texts[item.name] = text;
  return [II_PLACEHOLDER_TEXTS_KEY, texts];
}

/** The first condition not used yet (by itself or its opposite), for "Add condition". */
export function nextUnusedCondition(options: string[], conditions: string[]): string | null {
  const opposite = (v: string) => (v.startsWith("!") ? v.slice(1) : `!${v}`);
  return options.find((v) => !conditions.includes(v) && !conditions.includes(opposite(v))) ?? null;
}
