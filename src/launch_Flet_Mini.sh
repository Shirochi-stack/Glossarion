#!/usr/bin/env sh
# Flet Mini: the Flet app in src/mobile as a desktop window, run from source (macOS / Linux).
# An optional, minimalist alternative GUI; translator_gui.py (PySide6) stays the main app.
# First launch creates src/mobile/.venv and installs its packages (a few minutes); later launches start at once.
# Linux also needs GTK 3 and mpv libraries for the Flet window, e.g. on Debian/Ubuntu:
#   sudo apt install libgtk-3-0 libmpv2
set -e
cd "$(dirname "$0")/mobile"
# Keep the venv separate: a PYTHONPATH or user site-packages would shadow its packages.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

VENV_PY="$PWD/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    BASE_PY=""
    for candidate in python3.12 python3.13 python3.14 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && \
           "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
            BASE_PY="$candidate"
            break
        fi
    done
    if [ -z "$BASE_PY" ]; then
        echo "Error: Flet Mini needs Python 3.12 or newer (with the venv module)." >&2
        exit 1
    fi
    echo "Creating src/mobile/.venv with $BASE_PY ..."
    "$BASE_PY" -m venv .venv
fi

"$VENV_PY" tools/flet_mini_setup.py

# Opens at the desktop size, with the desktop layout.
GLOSSARION_FLET_MINI=1 exec "$VENV_PY" app/main.py "$@"
