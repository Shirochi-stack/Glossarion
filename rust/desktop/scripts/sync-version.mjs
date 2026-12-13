#!/usr/bin/env node
// Glossarion Rust carries Glossarion's version (src/app_version.py APP_VERSION) so its updater
// compares against the same release tags. This writes that version into package.json,
// package-lock.json, src-tauri/tauri.conf.json, src-tauri/Cargo.toml and the engine workspace's
// Cargo.toml. CI (build-rust.yml) and the run_rust_experimental launchers run it before building.
//
//   node scripts/sync-version.mjs           write the version
//   node scripts/sync-version.mjs --check   exit 1 if any file differs
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const desktop = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(desktop, "..", "..");
const check = process.argv.includes("--check");

const appVersionPy = readFileSync(join(repo, "src", "app_version.py"), "utf8");
const match = appVersionPy.match(/^APP_VERSION\s*=\s*["']([0-9]+(?:\.[0-9]+)*)["']/m);
if (!match) {
  console.error("sync-version: APP_VERSION not found in src/app_version.py");
  process.exit(1);
}
const version = match[1];
let stale = [];

function update(rel, transform) {
  const path = join(desktop, rel);
  const before = readFileSync(path, "utf8");
  const after = transform(before);
  if (after === before) return;
  stale.push(rel);
  if (!check) writeFileSync(path, after);
}

function setJsonVersion(text, apply) {
  const eol = text.includes("\r\n") ? "\r\n" : "\n";
  const data = JSON.parse(text);
  apply(data);
  return JSON.stringify(data, null, 2).replace(/\n/g, eol) + eol;
}

// [package] / [workspace.package] version: the first `version = "..."` line of that table.
function setTomlVersion(text, table) {
  const lines = text.split(/(\r?\n)/);
  let inTable = false;
  for (let i = 0; i < lines.length; i += 2) {
    const line = lines[i];
    const header = line.match(/^\s*\[([^\]]+)\]\s*$/);
    if (header) {
      inTable = header[1].trim() === table;
      continue;
    }
    if (inTable && /^\s*version\s*=\s*"[^"]*"/.test(line)) {
      lines[i] = line.replace(/"[^"]*"/, `"${version}"`);
      return lines.join("");
    }
  }
  throw new Error(`no version in [${table}]`);
}

update("package.json", (t) => setJsonVersion(t, (d) => { d.version = version; }));
update("package-lock.json", (t) => setJsonVersion(t, (d) => {
  d.version = version;
  if (d.packages && d.packages[""]) d.packages[""].version = version;
}));
update(join("src-tauri", "tauri.conf.json"), (t) => setJsonVersion(t, (d) => { d.version = version; }));
update(join("src-tauri", "Cargo.toml"), (t) => setTomlVersion(t, "package"));
update(join("..", "engine", "Cargo.toml"), (t) => setTomlVersion(t, "workspace.package"));

if (check) {
  if (stale.length) {
    console.error(`sync-version: not at ${version}: ${stale.join(", ")}`);
    process.exit(1);
  }
  console.log(`sync-version: all files at ${version}`);
} else {
  console.log(`sync-version: ${version}${stale.length ? ` (updated ${stale.join(", ")})` : " (already current)"}`);
}
