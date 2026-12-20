// Glossarion Setup carries Glossarion's version (src/app_version.py), as the Rust desktop app does. This
// writes it into package.json, src-tauri/tauri.conf.json and src-tauri/Cargo.toml (the engine workspace's
// version is synced by rust/desktop/scripts/sync-version.mjs).
//   node scripts/sync-version.mjs           write the version
//   node scripts/sync-version.mjs --check   exit 1 if any file differs
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(here, "..", "..");
const check = process.argv.includes("--check");
const py = readFileSync(join(repo, "src", "app_version.py"), "utf8");
const match = py.match(/^APP_VERSION\s*=\s*["']([0-9]+(?:\.[0-9]+)*)["']/m);
if (!match) {
  console.error("sync-version: APP_VERSION not found in src/app_version.py");
  process.exit(1);
}
const version = match[1];
const stale = [];

function update(rel, transform) {
  const path = join(here, rel);
  const before = readFileSync(path, "utf8");
  const after = transform(before);
  if (after === before) return;
  stale.push(rel);
  if (!check) writeFileSync(path, after);
}

const setJson = (text) => {
  const eol = text.includes("\r\n") ? "\r\n" : "\n";
  const data = JSON.parse(text);
  data.version = version;
  return JSON.stringify(data, null, 2).replace(/\n/g, eol) + eol;
};
update("package.json", setJson);
update("src-tauri/tauri.conf.json", setJson);
update("src-tauri/Cargo.toml", (t) => t.replace(/^version = "[^"]*"/m, `version = "${version}"`));

if (stale.length) {
  console.log(`${check ? "stale" : "updated"}: ${stale.join(", ")} -> ${version}`);
  if (check) process.exit(1);
} else {
  console.log(`up to date: ${version}`);
}
