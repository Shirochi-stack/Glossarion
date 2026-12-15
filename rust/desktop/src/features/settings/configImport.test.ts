import { describe, expect, it } from "vitest";
import { describeImportResult, importRequestFor, withKeyFile } from "./configImport";

describe("Import Config with Glossarion's encrypted keys", () => {
  it("sends the picked path in the desktop app and the contents in a browser tab", () => {
    expect(importRequestFor({ path: "C:/Glossarion/config.json" })).toEqual({ source_path: "C:/Glossarion/config.json" });
    expect(importRequestFor({ config: { model: "gpt-4o" } })).toEqual({ config: { model: "gpt-4o" } });
  });

  it("runs the same import again with the chosen key file", () => {
    const req = importRequestFor({ path: "/g/config.json" });
    expect(withKeyFile(req, { path: "/keys/.glossarion_key" })).toEqual({ source_path: "/g/config.json", key_file: "/keys/.glossarion_key" });
    const browser = importRequestFor({ config: { a: 1 } });
    const withText = withKeyFile(browser, { text: "abc=" });
    expect(withText).toEqual({ config: { a: 1 }, fernet_key: "abc=" });
    // A second choice replaces the first.
    expect(withKeyFile(withText, { path: "/k" })).toEqual({ config: { a: 1 }, key_file: "/k" });
  });

  it("offers the key file picker only when keys were left out", () => {
    const ok = describeImportResult({ imported: 10, backup: "b.json", decrypted: ["api_key"], key_source: "/g/.glossarion_key", skipped_encrypted: [] });
    expect(ok.needsKey).toBe(false);
    expect(ok.text).toContain("Decrypted 1 encrypted (ENC:) API key with /g/.glossarion_key");
    const left = describeImportResult({ imported: 10, backup: "b.json", skipped_encrypted: ["api_key", "multi_api_keys[0].api_key"] });
    expect(left.needsKey).toBe(true);
    expect(left.text).toContain("Skipped 2 encrypted (ENC:) API keys (api_key, multi_api_keys[0].api_key)");
    expect(left.text).toContain("Choose Glossarion's key file");
  });
});
