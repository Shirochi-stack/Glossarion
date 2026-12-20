# Installer art and previews

Total about 410 KB (limit 2 MB art, 300 KB per preview).

## Halgakos art (transparent webp, trimmed to the figure)

Made with Codex gpt-6.3-astra through the halgakos-art-gen skill (gen.py, 1024x1024, background transparent). Refs for every job: `assets/Halgakos_NoChibi_happy_transparent.png` (full body, shrunk to 1100 px) and `assets/site/halgakos-chibi.png` (2x). Shared prompt start: Halgakos on-model (long pink hair, cat ears, two dark horns, white angel wing and dark bat wing, pink tail, black and white gothic dress, thigh-high stockings), slim, young, cute; transparent background; exactly two arms and hands with five fingers; wings and tail attached; no text. Then the pose line below. Converted with Pillow (crop to alpha bbox, LANCZOS resize, webp quality 82).

| File | Size px | Bytes | Pose line |
|---|---|---|---|
| halgakos_welcome.webp | 742x900 | 104100 | standing, smiling, right hand waving at shoulder height, left arm relaxed |
| halgakos_picking.webp | 462x560 | 56020 | three-quarter view, right hand on chin, left hand on hip, head tilted |
| halgakos_working.webp | 411x560 | 51230 | walking, hugging one plain blue box with both hands |
| halgakos_done.webp | 480x600 | 73678 | both arms up cheering, eyes closed, wings spread, sparkles and confetti |

## GUI previews (main window, same size 1280x853, webp)

Taken from the current code (v9.15.35), English, empty demo profiles, no keys or books.

| File | Bytes | How |
|---|---|---|
| preview_pyside6.webp | 64948 | Real `translator_gui.py` on Windows, scratch `GLOSSARION_APP_DIR`/`GLOSSARION_LIBRARY_DIR`, `WA_DontShowOnScreen`, `grab()` at 1500x1000 (2550x1700 px), resized |
| preview_flet.webp | 32506 | Real `src/mobile/app/main.py` desktop window, scratch storage, welcome pref seeded, window resized, Win32 PrintWindow (about 1395x917), resized |
| preview_rust.webp | 27682 | Real `rust/desktop` UI served by vite in a browser at 1400x933, against a small stand-in HTTP server (no Rust server), screenshot 1280x853 |