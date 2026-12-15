# Glossarion Rust: every change since the original Orion zip (14 Dec 2026)

This lists what changed between the Orion zip provided by Discord user laotzi (`orion-main (2).zip`) and `rust/` on main today. It comes in four steps:
1. **Bringing the zip in** ([PR 333](https://github.com/Shirochi-stack/Glossarion/pull/333)): security fixes, layout, updater and builds. It also includes laotzi's later handoff patch (Orion d2d25f2 → 3f3275c). Section 0.
2. **The 10-agent gap-closing swarm,** integrated as [PR 353](https://github.com/Shirochi-stack/Glossarion/pull/353).
3. **AuthGem parity** ([PR 352](https://github.com/Shirochi-stack/Glossarion/pull/352), merged through 353).
4. **The fixes after you tested it:** [PR 355](https://github.com/Shirochi-stack/Glossarion/pull/355), [PR 356](https://github.com/Shirochi-stack/Glossarion/pull/356), [PR 357](https://github.com/Shirochi-stack/Glossarion/pull/357), [PR 358](https://github.com/Shirochi-stack/Glossarion/pull/358).
5. **Round 3, closing the remaining gaps** (the round-3 integration PR, merging PRs 390-399). Section 5.

---

## 0. Changes made when the zip was brought in (PR 333)

| Area | What changed |
|---|---|
| **Name and data folder** | Renamed "Glossarion Rust (experimental)". It keeps its own data folder (`io.glossarion.rust`), separate from PySide6's `~/.glossarion`. |
| **Security** | The local engine's access token is now 32 random bytes, and only the app itself may call the engine. Files open without a shell, and executables and scripts are refused. Links open only if they are http(s). Book asset names can't reach outside the book folder. |
| **Remote engine** | Hidden in the desktop build, because a stored remote address could lock you out. The error screen got a "Use the built-in engine" button. |
| **Layout** | The empty space at the sides is filled: settings use two columns, and the width caps on Translate, Library, Progress, QA and EPUB Studio are removed (up to 6 covers per row). |
| **Version** | Follows Glossarion's own version number, shown in Settings → About & Updates. |
| **Updater** | Checks GitHub once a day and from a button. It downloads this platform's `R_` file, checks its size and SHA-256, and installs it. PySide6's updater ignores the `R_` files. |
| **Launchers and builds** | `run_rust_experimental.bat` / `.sh` launchers. A GitHub workflow builds Windows, macOS and Linux and attaches the files to a release. |
| **laotzi's handoff patch** | Applied as sent: glossary CSV header import, bulk import with dedup, metadata translation fixes. The patch itself removes the old 95% fuzzy merge on import. |
| **Licence** | Every crate is AGPL-3.0-only, like the rest of Glossarion. |

> **Important:** nothing here has been run in a real app against real services yet. Every change compiled and passed unit tests in CI, but no live sign-ins, API calls or real manga pages were tried. Treat it as "built and tested on paper".

---

## 1. The most critical changes

These change how translations come out, so they matter most.

| Change | Before | Now |
|---|---|---|
| **Chunk splitter** | Rust had its own simple splitter | Ported from PySide6's `chapter_splitter.py`. It understands the HTML tree: it unwraps containers, packs chunks evenly, and splits long paragraphs by sentence inside their own tag. It has line mode and the break-split cap. |
| **Chunk budget** | Fixed guess | Same formula as PySide6: max output tokens − 500, divided by the compression factor, or your manual chunk size. The "12.0k chunk budget" chip is now editable in place. |
| **System prompts** | An invented "Default" prompt ("You are a literary translator…") | PySide6's 20 built-in profiles, word for word and in the same order, with **Universal** as the default. Taken from PySide6's code by `rust/scripts/sync_prompt_profiles.py`, not retyped. |
| **Glossary and refinement prompts** | Invented presets ("Xianxia / Cultivation", "Korean Webnovel"…) | PySide6's own default texts. The invented presets are gone. |
| **Previous-chunk memory and history** | Rust-only "Previous chunk ending" text, 4000-character caps | Sent the way PySide6 sends them: memory blocks, the chunk prompt, include-source and rolling history settings, no caps. |
| **Rolling summary** | Partly wired | Per chapter, with every PySide6 setting (prompts, role, exchanges, max entries, mode, tokens, temperature), stored in PySide6's file format. |
| **Glossary in requests** | Glossary pasted into the system prompt | Sent as PySide6 does: an assistant memory message. The append-glossary toggle and prompt work, and the single-pass glossary header uses PySide6's text. |
| **API delay** | Not enforced | Waits between every API call like PySide6's send interval. Ranges such as "5-7" draw a new wait each call, and a key's own delay wins. |
| **Hidden prompt texts** | Several Rust-only sentences added to requests | Removed. Only PySide6's texts and your own settings are sent. |
| **AuthGem (`authgem/`)** | Different from PySide6 in ~20 ways | Matches PySide6: prompt labels, live model list, thinking levels, retries, error handling, Google login, numbered accounts (`authgem2/`…) and the served-model swap. |

---

## 2. Everything else, by area

### Translation settings
- **Context mode:** picked up from the older settings (contextual, rolling summary) when no explicit value is saved.
- **Refinement:** user prompts work for every mode, with `{target_lang}`, `{QA_Issues}` and `{html}`. Full+Raw sends the raw source the way PySide6 does.
- **Batching:** the direct and conservative modes work, including batch size and group size.
- **Metadata (title, description):** translated with PySide6's prompt and request shape.
- **Target language chip:** "AUTO → EN" is a dropdown with PySide6's language list, plus a typed custom language.

### Providers
- **API providers added:**
  - Mistral, Groq, Together, Perplexity, xAI, Chutes, Fireworks, ElectronHub, NanoGPT, SambaNova, Poe, OpenCode / Zen, LM Studio and local servers;
  - Azure, Vertex AI Model Garden, Cohere, AI21, Replicate, Aleph Alpha, Hugging Face;
  - DeepL and paid Google Translate;
  - about 15 regional providers (Qwen, Zhipu, Moonshot, Baidu…).
- **Model routing:** bare model names route like PySide6 (`grok-4`, `command-r-plus`, `kimi-`…).
- **Local models:** `ollamapull/` starts Ollama and pulls the model. `koboldpull/` downloads KoboldCpp and the GGUF.
- **Browser and sign-in providers:** authds (DeepSeek web), authchatgpt, authgrok, authnan, authgem-vertex, antigravity, authza / za, ocagy and search/gemini.
- **Numbered accounts:** `authgptN`, `authcdN`, `authndN` and `authgemN`, each with its own sign-in.
- **Model setup window:** it now fits a normal window. The provider list and model list scroll separately, and the manual-ID row is always visible. Three other dialogs got the same fix.

### QA scanner
- **AI Hunter:** ported in full: every similarity method and mode, and all its thresholds and weights.
- **Custom mode:** added, driven by your custom-mode settings.
- **Quick Scan:** respects the sample size setting.
- **AI truncation detection:** with its own key pool.

### Formats
- **PDF input and output:** in pure Rust, nothing to download. Export PDF now writes a real PDF.
- **More inputs:** HTML / XHTML files, HTML ZIPs, and image ZIP / CBZ archives.
- **Subtitles:** ASS, SSA, SBV and LRC.
- **SDLXLIFF:** translation, plus MT Preview / Inject, Flag Inaccurate and Undo All Edits.
- **Sidecars and cleanup:** MD / TXT sidecar output, and the EPUB tag fixes.
- **EPUB build settings:** cover, gallery, navigation and NCX-only (on by default, like PySide6).

### Manga
- **Image list panel:** works like PySide6's: add files or a folder, drag and drop, reorder, remove, clear, thumbnails or a list. Takes six image types plus CBZ / ZIP.
- **Detectors:** all three RT-DETR versions with a picker (full 168 MB, int8 44 MB, v4-small int8 11 MB), plus custom ONNX detectors.
- **OCR:** manga-ocr, Hayai OCR, RapidOCR (manga and Korean), Google, Azure, Azure Document Intelligence and custom API.
- **Cleaning:** a local model (LaMa, anime, AOT), your own image-edit model, Replicate, hybrid, or none. **LaMa is optional now.**
- **Typesetting:** with fonts, auto-fit, shadow and background.
- **Requests:** manga, OCR and image requests now go through the normal key pools, retries and fallback.
- **Pop-up panels:** On-Demand Models and the other panels close when you click outside them or press Escape.
- **Image translation inside EPUB chapters,** and RPG Maker translation.

### Other features
- **Script ban:** a real sampler-level ban, as PySide6 does it.
- **Request scheduling:** time windows, weekdays and timezones per key.
- **Relations diagram:** view only.
- **Text-to-speech:** read-aloud in the EPUB reader.
- **Google Drive sync** and **share-by-link hosting.**

### Downloads and size
- **Nothing heavy is packaged.** ONNX Runtime and the manga models download only when you agree. The Manga tab shows a "Download dependencies" button with sizes, and it only fetches the models your settings actually use.
- **Tokenizer tables** (5 MB) download by themselves on first use, with progress in the log.
- **Welcome screen** on first run (and in Settings → Optional downloads):
  - tokenizer tables: on by default;
  - manga: off by default.
- **Smaller app:**

  | | Before | Now |
  |---|---|---|
  | Windows exe | 22.1 MB | 16.4 MB (16.8 MB with PR 358) |
  | Windows zip | 9.8 MB | 7.9 MB |
  | macOS DMG | 24.3 MB | 19.3 MB |

- **Build check:** CI fails if a bundle ever contains ONNX Runtime, a model or the tokenizer tables.

### Removed on purpose
- **Direct Text Translator:** removed (your call).
- **`authgem-key/`:** never added; native Gemini covers it.
- **Discord bot:** removed completely.
- **Python sidecar mode:** removed. Rust uses only its own engine.

---

## 3. Still missing in Rust

The full list is in `rust/KNOWN_GAPS.md`. The main ones after round 3:

- **Cannot work in the Rust app:** `autharena/`. Glossarion runs LMArenaBridge inside its own Python worker with a Qt WebEngine browser that mints the reCAPTCHA tokens; Rust has neither, and Arena refuses headless Chrome. Its sign-in buttons are disabled with that reason.
- **Manga, not available:** EasyOCR (the only ONNX exports read differently from EasyOCR's own weights), Qwen2-VL OCR (its ONNX export needs a vision encoder, M-RoPE decoder and tokenizer pipeline that are not ported), MAT's own checkpoint and .pt / .ckpt / .safetensors inpainting files (only a picked .onnx file runs). The YOLOv8 FP16 path was never run on a real NVIDIA GPU.
- **PDF:** no CSS layout in PDF output, and PySide6's layout render modes read the text as Fast Semantic does.
- **Smaller leftovers:** the image job's contextual history, CBZ of generated pictures and manual glossary file; Interactive Images prompt-profile switching, "New style from a prompt", .css import, single-character generation from the editor and non-NanoGPT video models; the encrypted Antigravity account file; the Ollama Settings dialog.
- **Settings:** none of the 926 settings is shown and read by nothing any more (13 after #388, 80 after #375, 486 before it). 48 settings that nothing reads are hidden with their reason (mostly settings PySide6 saves but never reads, Python-only runtime switches and PySide6 window state), plus 2 the desktop app keeps as state. A few read settings still behave differently: the 5 Python-only manga keys, `pdf_render_mode`'s layout modes and the legacy CSV column order. The list is in `rust/KNOWN_GAPS.md` section 1.

---

## 4. Optional PyTorch and the PDF crash fix ([PR 358](https://github.com/Shirochi-stack/Glossarion/pull/358))

- **Optional PyTorch download:** CPU or GPU, off by default, on the welcome screen and in Settings → Optional downloads.

  | | CPU | GPU (CUDA) |
  |---|---|---|
  | Windows | 192 MB | 4.8 GB |
  | Linux | 122 MB | 2.3 GB |
  | Apple silicon Mac | 99 MB | none |
  | Intel Mac | none | none |

  - The app never links PyTorch in. It's loaded only if downloaded, and CI checks the app starts without it.
  - It doesn't turn on any manga option yet. YOLOv8 is published only in Python's PyTorch format, and EasyOCR and MAT need Python code. They stay greyed out with that reason.
- **GPU for ONNX Runtime:** the same CPU/GPU choice picks the ONNX Runtime build used by the manga detector, OCR and inpainting. That's CUDA on Windows and Linux and CoreML on Mac, falling back to CPU with a log line.
- **PDF crash fixed:** PDFs are read in a separate helper process, so a damaged file fails only its import instead of closing the app.
  - The alternative would have made the exe 63% bigger.
  - This fix costs about 0.1 MB.

Rust built from main (e23986a4) is attached to the published v9.15.30 release. The Windows exe is 16.8 MB.

---

## 5. Round 3: closing the remaining gaps

Ten groups worked in parallel (PRs 390-399), merged by one integration PR. Every heavy dependency downloads at runtime behind a question, pinned by size and SHA-256 and resumable; none is packaged, and CI fails a bundle that holds ONNX Runtime, a model, a torch library or ffmpeg.

- **YOLOv8 on PyTorch:** a small C ABI shim lets the app run TorchScript models on the libtorch download. CI builds it for Windows, Linux and Apple Silicon and exports the three YOLOv8 bubble detectors; on a real page they find the same boxes as ultralytics.
- **More local OCR and cleaning:** RapidOCR's builtin models, DocTR (OnnxTR exports), and your own .onnx file for MAT, Stable Diffusion and Ollama cleaning.
- **Manga fixes:** folder import walks subfolders, RapidOCR uses PySide6's exact PP-OCRv6 files, request images are compressed like PySide6's, and Hayai OCR now runs in CI on a real crop with PySide6's exact output.
- **New inputs:** single pictures and videos (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`) import as books; ffmpeg is a new optional download.
- **PDF:** images come out of PDFs, scanned PDFs become page images (PDFium is a new optional download for pages Rust cannot decode), the Vision OCR source prepass works, the rapid parallel PDF compiler and table grids are ported, and sidecars are written after each chapter.
- **QA and AI Hunter:** image-link repair by image identity, the sentence-embedding truncation check (all-MiniLM-L6-v2, a new optional download) and PySide6's "[RETRY]" duplicate-retry texts as editable settings.
- **Providers:** Async Batch for Groq and Mistral, Google Translate Free's target language, `fix_google_translate_html`, search/gemini's HTML-file follow-up and answer files, and the Antigravity proxy patches. Baidu and iFlytek were checked: PySide6 sends them as plain OpenAI requests too.
- **Voices and local models:** the local Halgakos voice, KoboldCpp voices and images, Google Cloud TTS, installing and updating Ollama, split-GGUF pulls, Ollama's token ban, and a download question before each of these.
- **Interactive Images:** the art-style picture, CSS style classes, narration, GIFs, and the editors for profiles, pictures, styles and prompts; the gender decision editor for the Relations & Gender Tracker.
- **Keys, review and misc:** importing Glossarion's encrypted `ENC:` keys with its Fernet key, the Placeholder Text dialog, the book review's prompt profiles, File Order dialog and Font Settings, and PySide6's library card sizes.

| Settings (taxonomy.json) | After #388 | After round 3 |
|---|---|---|
| Total | 919 | 926 |
| Read by the engine | 844 | 854 |
| Not read by the engine | 75 | 72 |
| Shown and not read by the engine | 35 | 22 (all read by the desktop app or another way) |
| Shown and read by nothing | 13 | 0 |
| Hidden and not read | 40 | 50 (48 read by nothing, 2 desktop state) |

Every round-3 feature compiled and passed CI (unit tests, the real-download tests for YOLOv8, Hayai OCR and ffmpeg, and the three platform builds). None was tried in a running app against live services.
