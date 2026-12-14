# Glossarion Rust (experimental)

An experimental native desktop app for Glossarion, built with Tauri v2, React and a Rust engine. It translates EPUB novels, TXT books, subtitles (SRT/VTT), manga and RPG Maker projects with LLM providers. Glossarion's main desktop app is still the PySide6 GUI (`src/translator_gui.py`).

What doesn't work yet: [KNOWN_GAPS.md](KNOWN_GAPS.md).

Glossarion Rust keeps its own data folder (`io.glossarion.rust` in the platform data folder: `%APPDATA%` on Windows, `~/Library/Application Support` on macOS, `~/.local/share` on Linux). It never reads or writes Glossarion's `~/.glossarion`.

## What It Does
- **Translation Pipeline**: Linear and concurrent batch translation with smart HTML chunking, chapter range filtering, rolling story summaries, and multipass refinement.
- **Glossary Studio**: Automatic term extraction, deduplication, fuzzy matching, and per-book/global glossary management.
- **EPUB Studio & Compiler**: Built-in side-by-side reader (Translated / Original), TOC & spine inspector, metadata translation, and EPUB 3 compilation.
- **QA Scanner & SDLXLIFF**: Automated post-translation QA (missing images, repetition loops, truncation, foreign script, glossary checks), HTML/JSON reports, and aligned SDLXLIFF review.
- **Providers & Key Pools**: OpenAI-compatible, Anthropic, Gemini, Ollama/local, and custom provider adapters with multi-key rotation, cooldown/Retry-After handling, and per-key reasoning/temperature overrides.
- **Updates**: Settings › About & Updates checks Glossarion's GitHub releases (once a day on start, or on demand) and installs this platform's `R_Glossarion_Rust_v…` file.

## Downloaded when needed

Nothing heavy ships inside the app. On first run a short **Optional downloads** screen (Settings › Optional downloads later) lists what can be fetched, each with its size:

- **Tokenizer tables** (o200k_base and cl100k_base from OpenAI's openaipublic, 5.1 MB, on by default): exact token counts and the OpenAI script ban. Skipped, they download automatically the first time they are needed, with progress in the Live Activity log; until then token counts use a character estimate.
- **Manga** (ONNX Runtime and the default models, off by default): also offered by the Manga tab's `Download dependencies` button.
- **PyTorch** (libtorch 2.14.1, off by default), with a **CPU / GPU** choice: CPU (192 MB download on Windows, 122 MB on Linux, 99 MB on Apple Silicon) or GPU, CUDA 12.6 for NVIDIA cards on Windows and Linux x64 (4.80 GB / 2.27 GB download, about 3.7 GB on disk). The same choice picks the ONNX Runtime build for Manga: CPU, CUDA (Windows / Linux x64; it uses the CUDA and cuDNN libraries of the PyTorch GPU download when that is installed) or CoreML on macOS. A GPU that cannot start falls back to the CPU with a line in the log. libtorch is opened at runtime with `libloading`; the app never links it and starts without it. No manga option runs on libtorch yet (see KNOWN_GAPS.md).

Downloads land in `deps/<name>/<version>/` in the data folder, checked against a pinned size and SHA-256, staged as `.part` files that resume, and never half-installed.

## Stack
- **Engine (`engine/`)**: Rust workspace (`glossarion-core`, `glossarion-providers`, `glossarion-qa`, `glossarion-translator`, `glossarion-server` on Axum + SQLite WAL, `glossarion-update` for the updater's release choice). The desktop app runs the server in-process on `127.0.0.1` with a random per-launch bearer token.
- **Desktop (`desktop/`)**: Tauri v2 + React 19 + TypeScript + Tailwind CSS v4 + Zustand.

The version is Glossarion's (`src/app_version.py`); `desktop/scripts/sync-version.mjs` writes it into `package.json`, `tauri.conf.json` and the `Cargo.toml` files.

## Usage

### Prerequisites
- Rust toolchain (`cargo`, https://rustup.rs/)
- Node.js 20+ (`npm`)
- Linux: the Tauri system packages, e.g. on Debian/Ubuntu `libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libdbus-1-dev pkg-config build-essential file patchelf`

### Run from source
From the repository root:
```bash
./run_rust_experimental.sh          # macOS / Linux: npm run tauri dev
./run_rust_experimental.sh build    # release build
```
On Windows:
```bat
run_rust_experimental.bat
run_rust_experimental.bat build
```

Or by hand:
```bash
cd rust/desktop
npm ci
node scripts/sync-version.mjs
npm run tauri dev
```

### Standalone engine server
```bash
cargo run --manifest-path rust/engine/Cargo.toml -p glossarion-server -- --port 8765
```
Without `--token` / `GLOSSARION_TOKEN` it generates a random token and prints it. The data folder is `--data-dir`, `GLOSSARION_DATA_DIR`, or the platform data folder above.

### Tests
```bash
cargo test --manifest-path rust/engine/Cargo.toml --workspace
cd rust/desktop && npm run build && npx vitest run
```

### CI
`.github/workflows/build-rust.yml` builds Windows, macOS (universal) and Linux (AppImage) on pull requests that touch `rust/`, on `v*` tags (attaching the files to that tag's existing release) and on manual dispatch.

## Licence
GNU AGPL v3 (the repository's `LICENSE`).
