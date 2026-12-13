# Orion

A fast, native desktop studio for translating EPUB novels, TXT books, subtitles (SRT/VTT), manga, and RPG Maker projects with LLM providers.

## What It Does
- **Translation Pipeline**: Linear and concurrent batch translation with smart HTML chunking, chapter range filtering, rolling story summaries, and multipass refinement.
- **Glossary Studio**: Automatic term extraction, deduplication, fuzzy matching, and per-book/global glossary management.
- **EPUB Studio & Compiler**: Built-in side-by-side reader (Translated / Original), TOC & spine inspector, metadata translation, and EPUB 3 compilation.
- **QA Scanner & SDLXLIFF**: Automated post-translation QA (missing images, repetition loops, truncation, foreign script, glossary checks), HTML/JSON reports, and aligned SDLXLIFF review.
- **Providers & Key Pools**: OpenAI-compatible, Anthropic, Gemini, Ollama/local, and custom provider adapters with multi-key rotation, cooldown/Retry-After handling, and per-key reasoning/temperature overrides.

## Stack
- **Engine (`engine/`)**: Rust 5-crate workspace (`glossarion-core`, `glossarion-providers`, `glossarion-qa`, `glossarion-translator`, `glossarion-server` on Axum + SQLite WAL).
- **Desktop (`desktop/`)**: Tauri v2 + React 19 + TypeScript + Tailwind CSS v4 + Zustand.

## Usage

### Prerequisites
- Rust toolchain (`cargo`)
- Node.js 20+ (`npm`)
- Linux Tauri system deps (`webkit2gtk-4.1`, `libayatana-appindicator` / `gtk3`)

### Development
```bash
cd desktop
npm install
npm run tauri dev
```

### Build Local Binary
```bash
# Fast native binary only (recommended on Linux)
cd desktop && npm run tauri build -- --no-bundle

# Run it
./desktop/src-tauri/target/release/glossarion-desktop
```
For full installers (AppImage / `.deb` / `.rpm`), omit `-- --no-bundle`.

### Tests
```bash
cargo test --manifest-path engine/Cargo.toml --workspace
cd desktop && npm run build
```
