import type { ConfigImportRequest, ConfigImportResult } from "../../lib/api";

/**
 * The Import Config request for a picked file: the path in the desktop app (the engine reads it
 * and finds Glossarion's key file beside it), else the parsed contents (browser tab).
 */
export function importRequestFor(source: { path?: string; config?: Record<string, unknown> }): ConfigImportRequest {
  if (source.path) return { source_path: source.path };
  return { config: source.config ?? {} };
}

/** The same import again with Glossarion's key file (desktop: its path; browser tab: its text). */
export function withKeyFile(req: ConfigImportRequest, key: { path?: string; text?: string }): ConfigImportRequest {
  const next: ConfigImportRequest = { ...req };
  delete next.key_file;
  delete next.fernet_key;
  if (key.path) next.key_file = key.path;
  else if (key.text !== undefined) next.fernet_key = key.text;
  return next;
}

function places(list: string[]): string {
  return `${list.slice(0, 3).join(", ")}${list.length > 3 ? ", …" : ""}`;
}

/** The footer message after an import, and whether the user should be offered the key file picker. */
export function describeImportResult(res: ConfigImportResult): { text: string; needsKey: boolean } {
  const skipped = res.skipped_encrypted ?? [];
  const decrypted = res.decrypted ?? [];
  let text = `Imported ${res.imported} settings (safety backup: ${res.backup})`;
  if (decrypted.length > 0) {
    text += `. Decrypted ${decrypted.length} encrypted (ENC:) API key${decrypted.length === 1 ? "" : "s"}${res.key_source ? ` with ${res.key_source}` : ""}`;
  }
  if (skipped.length > 0) {
    text += `. Skipped ${skipped.length} encrypted (ENC:) API key${skipped.length === 1 ? "" : "s"} (${places(skipped)}): no Glossarion encryption key decrypts ${skipped.length === 1 ? "it" : "them"}. Choose Glossarion's key file (.glossarion_key next to Glossarion's config.json, or glossarion_key.txt on macOS), or enter ${skipped.length === 1 ? "it" : "them"} again in Keys & Endpoints.`;
  }
  return { text, needsKey: skipped.length > 0 };
}
