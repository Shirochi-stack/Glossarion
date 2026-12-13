#!/usr/bin/env sh
# Glossarion Rust (experimental): the Tauri v2 + React desktop app in rust/ (rust/desktop + rust/engine),
# run from source (macOS / Linux). An experimental alternative GUI; translator_gui.py (PySide6) stays the main
# app. It keeps its own data folder (io.glossarion.rust under the platform data dir), never Glossarion's.
#   ./run_rust_experimental.sh          opens the app in development mode (npm run tauri dev)
#   ./run_rust_experimental.sh build    builds the release app (npm run tauri build) into rust/desktop/src-tauri/target/release
# Needs Rust (cargo, https://rustup.rs/) and Node.js 20 or newer (https://nodejs.org/).
# macOS also needs the Xcode command line tools: xcode-select --install
# Linux also needs the WebKitGTK / GTK system packages Tauri builds against, e.g. on Debian/Ubuntu:
#   sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
#     libdbus-1-dev pkg-config build-essential file patchelf
# The first run installs the npm packages and compiles the engine (several minutes); later runs start much faster.
set -e
cd "$(dirname "$0")/rust/desktop"

if ! command -v cargo >/dev/null 2>&1; then
    echo "Error: Glossarion Rust needs the Rust toolchain (cargo). Install it from https://rustup.rs/" >&2
    exit 1
fi
if ! command -v npm >/dev/null 2>&1; then
    echo "Error: Glossarion Rust needs Node.js 20 or newer (npm). Install it from https://nodejs.org/" >&2
    exit 1
fi
if [ "$(uname -s)" = Linux ]; then
    if ! command -v pkg-config >/dev/null 2>&1 || ! pkg-config --exists webkit2gtk-4.1 gtk+-3.0 2>/dev/null; then
        echo "Error: the WebKitGTK 4.1 / GTK 3 development packages are missing. On Debian/Ubuntu:" >&2
        echo "  sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \\" >&2
        echo "    libdbus-1-dev pkg-config build-essential file patchelf" >&2
        exit 1
    fi
fi

if [ ! -d node_modules ]; then
    echo "Installing the npm packages (npm ci) ..."
    npm ci
fi

# The app carries Glossarion's version (src/app_version.py) so its updater compares like the releases.
node scripts/sync-version.mjs

if [ "${1:-}" = build ]; then
    exec npm run tauri build
fi
exec npm run tauri dev