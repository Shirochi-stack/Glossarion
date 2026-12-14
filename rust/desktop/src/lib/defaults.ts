// PySide6's defaults for the settings the desktop app reads directly (the same values as the
// Settings screen's taxonomy defaults; rust/scripts/sync_settings_defaults.py checks those).

/** The model PySide6 uses when none is saved. */
export const DEFAULT_MODEL = "authgpt/gpt-6-luna";
/** translation_temperature */
export const DEFAULT_TEMPERATURE = 0.3;
/** manual_glossary_temperature */
export const DEFAULT_GLOSSARY_TEMPERATURE = 0.3;
/** delay (settings_rules.DEFAULT_DELAY) */
export const DEFAULT_DELAY = 3;
/** The range max of a config without delay (settings_rules.DEFAULT_DELAY_MAX): a new user waits 3-7 s. */
export const DEFAULT_DELAY_MAX = 7;

/** The model a config runs with: the saved one, else PySide6's default. */
export function configModel(config: Record<string, unknown>): string {
  const saved = config.model;
  return typeof saved === "string" && saved.trim() ? saved : DEFAULT_MODEL;
}

/** Whether the post-translation QA scan runs (scan_phase_enabled, on by default in PySide6). */
export function postQaScanEnabled(config: Record<string, unknown>): boolean {
  return Boolean(config.post_qa_scan ?? config.scan_phase_enabled ?? true);
}
