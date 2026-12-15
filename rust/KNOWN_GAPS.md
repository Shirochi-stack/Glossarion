# Glossarion Rust (experimental): known gaps

What does not work, or works differently from Glossarion, in the Rust app (`rust/`). Glossarion (the PySide6 app in `src/`) is the reference for how each feature should behave. This list describes the state after the "Rust gaps" integration PR (December 2026), read from the code; nothing here was tested in a running app, and the Rust engine was not built outside CI. Three things are left out of Rust on purpose and are not gaps: the `authgem-key/` provider (native Gemini covers it), the Direct Text Translator and the Discord bot (`discord_bot.py`).

## Summary

- **Works:** importing EPUB, TXT/MD, SRT/VTT, PDF, HTML, ZIP/CBZ, SDLXLIFF and the other subtitle formats; translating them (HTML-tree chunking, batch concurrency, contextual history or rolling summary with their prompt settings, glossary injection, multipass refinement, header and metadata translation, script ban); glossary extraction and LLM refinement; the QA scan in all four modes (Quick, Deep, AI Hunter, Custom) plus AI truncation detection; EPUB, PDF, MD/TXT output; SDLXLIFF review with machine translation; image translation and vision OCR; the manga pipeline (ONNX bubble detector, OCR, LaMa cleaning, typesetting); RPG Maker; text-to-speech, Google Drive sync, sharing hosts, the relations diagram, the book review generator, the Glossary Name Check (ONNX NER model or the heuristic), AI image review in the QA scan, image/video/audio/refinement output modes, the unified and parallel-EPUB glossaries, request scheduling; key pools with rotation, fallback and truncation-retry keys; most providers (rows 19-25 below); updates.
- **Still missing:** `autharena/` (answers with a "not available" message), Async Batch for Mistral and Groq, scanned-PDF OCR, `.mp4` and single-image input, the Vision mode's OCR source EPUB (`vision_ocr_source_prepass`), and the Python-only manga settings (see section 1).
- **Settings:** after the two settings rounds (#375 and #388), 5 of the 919 settings in taxonomy.json are shown and read by nothing, so changing them does nothing (down from 486 before #375, 80 after it and 13 after #388). 3 of the 5 do nothing in PySide6 either. 46 more settings that nothing reads are in the hidden list, each with its reason. The read settings that still behave differently from PySide6 are listed in section 1.
- **Prompts:** the built-in prompt texts that no setting can change are listed in section 3.

## 1. Settings that do nothing

Glossarion Rust shows every setting in `rust/engine/crates/glossarion-core/src/taxonomy.json` (served as-is by `GET /api/taxonomy`, `glossarion-server/src/parity.rs`). The Settings screen draws them generically (`rust/desktop/src/features/settings/SettingsWorkspace.tsx`, `rust/desktop/src/lib/settings.ts`). It skips settings that have `managed_by` set (those are edited in their own panels), and it never shows the taxonomy's top-level `hidden` list.

| | main before #375 | after #375 | after round 2 (#388) |
|---|---|---|---|
| Settings in taxonomy.json (categories plus `hidden`) | 919 | 919 (282 nested under `manga_settings`, `qa_scanner_settings` and `ai_hunter_config`) | **919** |
| Read by the engine (script) | 446 | 785 | **844** |
| Not read by the engine (script) | 473 | 134 | **75** |
| Shown in the Settings screen and not read by the engine (script) | 447 | 98 | **35** |
| Of those, read another way (see below) | | 20 | 22 |
| **Shown or managed, and read by nothing** | | 80 (78 shown, 2 managed) | **13** (13 shown, 0 managed) |
| Not read by the engine and hidden (taxonomy `hidden`) | | 34 | 40 (38 read by nothing, 2 kept by the desktop app as state) |

**How this was counted.** A script lists every key in taxonomy.json (categories and `hidden`) and searches the engine's Rust code (`rust/engine/**/*.rs` and `rust/desktop/src-tauri/src/*.rs`, excluding `config.rs`, `#[cfg(test)]` modules and `tests/`) for the quoted key. That finds every config getter (`get_str("k")`, `get_bool_any(&["k", ...])`, `get_u64_any`, `get_f64_any`, `cfg.get("k")`). Nested keys only count when the full dotted key appears, because the store keeps them flat; the QA scanner and AI Hunter read theirs by full name. A key only mentioned in `config.rs` doesn't count; a key counts when the engine reads its alias (`config.rs` `ALIAS_PAIRS`). `enabled` and `temperature` always count as not read, because the engine quotes them as request-body and key-pool fields. The script does not search the desktop frontend; the keys only the frontend reads were found by searching `rust/desktop/src/**/*.ts` and `*.tsx` (excluding `*.test.*` files) by hand.

22 of the 35 shown keys the script lists do work another way and are not listed below:
- Read by the desktop app (18): `auto_dpi_scale`, `gui_font_scale`, `gui_scale_factor`, `model_mousewheel_locked`, `profile_mousewheel_locked`, `multi_api_key_tree_font_size`, `epub_library_sort`, `epub_library_card_size`, `sdlxliff_one_column_layout`, `sdlxliff_one_row_layout`, `sdlxliff_two_column_layout`, `retranslation_show_model_info`, `profile_name_autofill`, `auto_update_check`, `qa_auto_search_output`, `show_cmd`, `glossary_editor_tree_font_size`, `experimental_translate_all` (Manga Studio's Brush, Eraser and Clear Strokes).
- Read through a built name (2): `glossary_candidate_count` and `glossary_custom_stop_sequences`, recorded in the payload's anti-duplicate snapshot as PySide6 records them.
- `fuzzy_auto_mapping`: PySide6 always locks it to the glossary mode (on only in "Off (Fuzzy Mapping)"). The Glossary Files panel writes it the same way, and the engine takes fuzzy matching from the glossary mode (`glossarion-translator/src/glossary_files.rs`).
- `temperature`, read as the translation temperature.

**Read, but not working like PySide6:**
- Manga keys that stay Python-only (`PYTHON_ONLY_KEYS` in `glossarion-translator/src/manga_settings.rs`): PyTorch precision, PyTorch-to-ONNX conversion and quantization, the inpainter worker process and the YOLO detection cap. They are hidden; the engine only reads them to say in the job log that Rust ignores them.
- `custom_entry_types` / `custom_glossary_fields` / `glossary_placeholder_texts` / `include_description`: the extraction and refinement prompts are built from them as PySide6 builds them, and custom columns are stored, edited and exported. PySide6's legacy CSV export writes a custom-column row with the description last, under the wrong header; Rust writes each row in the header's order. Rust has no placeholder text dialog, so `glossary_placeholder_texts` can only come from a PySide6 config.
- The gender tracker's decisions: extraction, injection and the Exclude Gender Column decision work, but the desktop has no editor for setting a decision yet (`gender_tracking::set_decisions` exists in core).
- `epub_library_card_size`: maps to grid column counts, which only approximates PySide6's card sizes.

**Hidden, with reasons.** The 48 hidden settings the engine does not read have their reason in the taxonomy's `hidden` list (`readonly` field); 2 of them (`last_update_check_time`, `multi_api_key_tree_heights`) are state the desktop app keeps. In short:
- Rust has no PyTorch, Python worker processes or Qt event loop: `qwen2vl_model_size` (Qwen2-VL OCR), `enable_gui_yield`, `qa_scanner_settings.use_thread_executor` (Rust always scans with threads in one process).
- pdf-extract reads a PDF in one pass in its own worker process: `pdf_extraction_workers`, `pdf_async_page_threshold`.
- reqwest has no host-pool count: `http_pool_connections` (the pool size is wired).
- PySide6 never reads them either: `glossary_duplicate_key_mode`, `glossary_duplicate_custom_field`, `glossary_format_instructions`, `glossary_history_rolling` (forced on; Rust always uses the rolling window), `glossary_translation_prompt` (only a disabled path reads it), the five `*_trim_count` fields, `use_thread_pool_extraction`, `context_window_size`, `lang_prompt_behavior`, `forced_source_lang`, `synthetic_merge_headers`, `process_webnovel_images`, `target_image_tokens`, `qa_scanner_settings.cache_auto_size`, `qa_scanner_settings.cache_translation_artifacts`, `manga_settings.advanced.force_deep_cleanup_each_image`, `manga_settings.inpainting.enable_cache`, and eight manga keys PySide6 saves but never reads: `manga_settings.rendering.font_scale` and `manga_settings.rendering.font_size_mode` (the renderer reads the top-level `manga_font_size_mode`, as Rust does), `manga_settings.dilation_iterations` (a legacy copy of Text Bubble Dilation Iterations), `manga_settings.inpainting.batch_size` (Inpainting Concurrency: neither the translator nor the local inpainter reads it), `manga_settings.preprocessing.denoise_strength` and `noise_threshold` (no preprocessing step denoises), `manga_custom_image_edit_model_path` (a copy of `manga_custom-image-edit_model_path`, the key the image edit cleaning reads) and `manga_inpaint_quality` (Cloud Quality, kept on the translator and never used).
- No Rust counterpart: `use_sorted_fallback` (Rust's header translation has no failing OPF match to fall back from), `skip_non_spine_special_files` (Rust compiles only spine chapters), `use_header_as_output` (turned off on desktop too).
- PySide6 window state with no webview equivalent: `glossary_mode_dialog_shown` (PySide6's Welcome guide; Rust's first-run screen keeps its own flag), `last_epub_path`, `last_input_files`, `selected_files` (the Library is the file list and the app reopens the last book from its own state), and the three `qa_*_patterns_dialog_geometry` keys (the patterns are edited inline in Settings).
- Kept elsewhere: `enabled` (a field of each key-pool entry, read per entry).

The descriptions come from the setting's tooltip, or else Glossarion's tooltip in `src/settings_schema_data.py`. A `*` means neither app has a tooltip, so the description is the label and group. "Python use" names the `src/` module(s) that read the setting.

What the 5 are, in short:
- 3 that PySide6 saves but never reads either: `glossary_max_text_size`, `rapidocr_detection_mode` and `rapidocr_use_recognition`.
- `vision_ocr_source_prepass`: the Vision mode's OCR source EPUB (`output/OCR/<stem>_OCR.epub`) is not built; Rust's Vision mode runs OCR per chapter.
- `skip_image_title_translation`: it only affects PySide6's standalone image-file job, and Glossarion Rust cannot import a single image file.

### Dead settings by Settings section

#### Extraction & Parsing > Images & Vision (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Vision OCR Source Prepass | `vision_ocr_source_prepass` | * Vision OCR Source Prepass; env `VISION_OCR_SOURCE_PREPASS` | `run_env.py` |

#### Extraction & Parsing > Glossary (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Glossary Max Text Size | `glossary_max_text_size` | * Extraction Settings: Glossary Max Text Size; env `GLOSSARY_MAX_TEXT_SIZE` (read, never used) | `app.py`, `discord_bot.py` |

#### Extraction & Parsing > Manga (2)

PySide6 saves these and its translator never reads them.

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| RapidOCR Detection Mode | `rapidocr_detection_mode` | * RapidOCR Detection Mode; env `MANGA_RAPIDOCR_DETECTION_MODE` | `manga_env.py`, `manga_settings_defaults.py` (exported only) |
| RapidOCR Use Recognition | `rapidocr_use_recognition` | * RapidOCR Use Recognition; env `MANGA_RAPIDOCR_USE_RECOGNITION` | `manga_env.py`, `manga_settings_defaults.py` (exported only) |

#### Metadata & TOC > Chapter Headers (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Skip Image Title Translation (Use Original Filename) | `skip_image_title_translation` | When enabled, image title/filename translation is skipped. | `image_job.py`, `other_settings.py` |

## 2. Dead or partial features

Status: **partial**: some of it works; **missing**: not in the Rust app at all; **different**: works, but not the way Glossarion does it. Only what is still open is listed.

### Translate and QA

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 1 | `translator/src/batch.rs` | partial | Async Batch works with OpenAI-compatible, Anthropic and Gemini providers. Glossarion also sends Mistral and Groq batches (`src/async_batch_core.py`). |
| 2 | `providers/src/adapter_google_translate_free.rs` | different | Google Translate Free finds the target language by looking for "into <language>" in the system prompt. If your prompt doesn't say that, it translates into English. |
| 3 | `glossarion-qa/src/lib.rs` | ported | The per-check toggles, thresholds, report formats and caches of the QA scanner are read (`checks.rs`, `file_checks.rs`, `cache.rs`). The Glossary Name Check is ported (`glossary_name_check.rs`, with an ONNX NER model or the heuristic). Auto Link / Image Tag Repair (`image_repair.rs`) repairs by image identity like `image_reference_map.py`: the output folder keeps PySide6's `image_reference_map.json` (identity = source EPUB path + SHA-256), so a reference follows its image when the source EPUB renames or re-encodes it; PySide6's `image_rename_map.json` is read when the folder has one. Rust has no extracted `images/` folder (the book build takes images from the source EPUB by file name), so only file names are repaired, not folders. The silent truncation check compares borderline endings with all-MiniLM-L6-v2 sentence embeddings (`embed.rs`, its official ONNX export on ONNX Runtime) once "QA sentence embeddings" is downloaded on the Optional downloads screen; until then it takes PySide6's no-embedding branch. |
| 4 | `glossarion-qa/src/lib.rs`, `ai_checks.rs`, `runner.rs` | ported | The AI thinking-preamble check (`ThinkingPreambleCheck`, inside the AI artifacts check as in `detect_ai_artifacts`), AI image review (`image_review.rs`, with the AI truncation checker's model and keys) and AI truncation detection (with the AI Truncation Detection key pool). |
| 5 | `glossarion-qa/src/hunter.rs`, `translator/src/duplicate_retry.rs` | ported | AI Hunter and Custom mode follow `ai_hunter_enhanced.py`, Unicode NFC normalisation included. Retry Duplicate Bodies rewrites the user message on each retry with PySide6's "[RETRY]" / "[ATTEMPT n]" / "Chapter n:" texts, which are settings (`ai_hunter_config.duplicate_retry_prompt_first` / `_attempt` / `_later`) whose defaults are Python's wording. |

### Manga

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 6 | `translator/src/manga_settings.rs` `PYTHON_ONLY_KEYS` | different | 7 `manga_settings.*` keys describe Glossarion's Python runtime (PyTorch precision, ONNX conversion and quantization of PyTorch models, the inpainter worker process, the YOLO detection cap). Rust ignores them and says so in the job log. Tiling, OCR preprocessing, the cloud OCR flow (confidence, Azure merge, fallback OCR, ROI locality, RT-DETR concurrency), Auto Iterations, the RAM cap, model unloading, panel preload / stagger, debug and log flags and intermediate images work as in PySide6 (`manga_imgproc.rs`, `manga_cloud_flow.rs`, `manga_ram.rs`, `manga_debug.rs`), and so does the compression of the images sent to the model (JPEG quality capped at 95, progressive; lossy WEBP at its quality). The inpainter worker process changes nothing in the output: PySide6 only uses it to keep the Python inpainter in another process, and Rust runs ONNX in-process. |
| 7 | `translator/src/manga_options.rs` (Manga Options panel) | partial | Ported without PyTorch: all three RT-DETR ONNX exports (full, INT8, V4 Small INT8) and a custom .onnx detector; OCR with Manga OCR, Hayai OCR and RapidOCR (PP-OCRv6 manga / PP-OCRv5 Korean ONNX), Google Cloud Vision, Azure Computer Vision, Azure Document Intelligence and custom-api (vision model); cleaning with the aot / anime / lama ONNX inpainters, an image edit model (custom endpoint, Image Gen / Edit key pool or main model), Replicate, hybrid, or none. Not available, because each needs PyTorch and has no usable ONNX export: YOLOv8 detectors (only ultralytics .pt pickles upstream: `ogkalu/comic-speech-bubble-detector-yolov8m`, `comic-text-segmenter-yolov8m`, `manga-text-detector-yolov8s` publish no TorchScript or ONNX file), Qwen2-VL OCR (transformers), EasyOCR (only unofficial ONNX uploads), MAT and Stable Diffusion inpainting; DocTR (OnnxTR exports exist, pipeline not ported). The optional PyTorch download (section 4) does not change this: it is the libtorch runtime alone, reached through its C ABI, and running any of these on it needs model code Glossarion Rust does not have (a TorchScript runner and YOLO pre/post-processing for YOLOv8, which also needs a TorchScript export made with `yolo export model=<file>.pt format=torchscript` and hosted somewhere pinned; the Python model code of transformers, EasyOCR, MAT and diffusers for the rest); `ollama` inpainting (Ollama has no image output API); RapidOCR `builtin` (the Python package's bundled models). The panel shows them disabled with these reasons. Text size follows `manga_font_size_mode` as in PySide6; `manga_settings.rendering.font_size_mode` / `font_scale`, which PySide6 saves but never reads, are hidden (section 1). |
| 8 | `translator/src/manga_vision.rs`, `manga_ocr_local.rs`, `manga_cloud.rs`, `manga_pipeline.rs` | partial | Detection, local OCR and inpainting run through ONNX Runtime and follow `manga_translator.py`: on the CPU, or with GPU chosen on the Optional downloads screen on CUDA (Windows / Linux x64, the official CUDA 12 build) or CoreML (macOS); a session whose GPU provider fails is built again on the CPU and the log says why. The GPU path is checked by CI's build and unit tests only, not on a real GPU. ONNX Runtime and the models are not in the app: the Manga tab asks to download only what the chosen options use (see section 4). The Hayai OCR decoder (its first step fed the empty past-key-value tensor) runs in CI on a real crop with the real model files, and reads it exactly as PySide6's `hayai_ocr.py` does (same token ids). Folder import walks subfolders like PySide6's Add Folder (files before subfolders, natural order, `*_translated` / `translated` / glossary folders skipped, every CBZ unpacked). RapidOCR uses the very PP-OCRv6 v0.2 files PySide6 pins (`manga_det_v0.2.onnx`, `manga_rec_v0.2.onnx` and its dictionary, same size and SHA-256), from the upstream history; PySide6's commit id itself is gone upstream. |

### Settings, keys and config

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 9 | `glossarion-core/src/config.rs` `strip_encrypted_values`; Settings > Import Config and the first-start import | different | Encrypted `ENC:...` API keys in a Glossarion `config.json` can't be decrypted (the Fernet key lives next to the Glossarion install). Both imports leave them out and log the skipped places, so you have to enter those keys again. |
| 10 | section 1 | missing | 5 settings appear in Settings but have no effect; 3 of them do nothing in PySide6 either. |

### Desktop shell

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 11 | `desktop/src-tauri/src/sidecar.rs` | different | The Python sidecar mode (`GLOSSARION_ENGINE=python`) is gone; the app always runs the embedded Rust engine or a remote `glossarion-server`. |

### Inputs and features Glossarion has that the Rust app doesn't

| # | Glossarion module | Status | Effect for the user |
|---|---|---|---|
| 12 | single image and `.mp4` input | missing | Single images and videos can't be imported (`.mp4` needs ffmpeg, a system library). Scanned PDFs have no text layer and need OCR, which is not ported (nor is image extraction from PDFs, nor the rapid parallel compiler, `pdf_workspace_compiler.py`). |
| 13 | `interactive_images_*.py` | partial | Picture generation works (`glossarion-translator/src/interactive_images.rs`: planner, character profiles and reference pictures, Gemini and OpenAI-compatible image models, the 18 Interactive Images settings), from Translate > Run > Interactive Images or after each translation. The Relations & Gender Tracker is a gender source, as PySide6's confident_gender uses it. Not ported: the art-style book picture, CSS style classes from the planner, the per-chapter media extras (GIF, narration) and the editor dialogs (profiles, references, prompts). |
| 14 | `review_generator.py`, `review_dialog.py` | ported | Translate > Run > Generate Review… (`glossarion-translator/src/review.rs`, the "review" job; `glossarion-server/src/book_review.rs` for Save, Delete and Restore): 50/50 Split Mode, Full Review Mode with Wrap Chunks and the Final Prompt, Volume Mode, Review all Files, and PySide6's two prompts. The panel lists Library books instead of the dialog's file combo, orders volumes by numerical file name (no drag-and-drop File Order dialog), and has no font settings or prompt profiles. |
| 15 | `tts_core.py`, `reader_tts_ui.py`, `halgakos_local_voice.py` | ported | Text-to-speech (`glossarion-extras/src/tts.rs`) routes like Glossarion: a `koboldpull/` KoboldCpp voice model, the local Halgakos voice, Inworld, Google Cloud Text-to-Speech (REST with the service-account file of `google_cloud_credentials`, or the Google Vision credentials; an API key is not accepted, as in Glossarion), Gemini TTS and OpenAI-compatible `/audio/speech`. The Audio / TTS key pool is in Settings > Keys. Different: the local Halgakos voice runs Qwen3-TTS 1.7B or 0.6B Base as KoboldCpp's pinned Q8 GGUF files (`koboldcpp/tts`, cloning the bundled Halgakos clip) instead of PyTorch; the reader's "Install the local Halgakos voice" adds it to the pool and the files download, after a question, the first time it reads. A long text is read in clips of whole sentences joined into one WAV. |
| 16 | `ollamapull.py`, `koboldpull.py`, `gguf_shards.py` | ported | `glossarion-providers/src/local_models.rs`: Ollama is installed with its official installer when it is missing (asked first; Glossarion installs without asking) and updated when a newer release is out (`ollama_settings.auto_update`, on by default; checked every 6 hours); a split GGUF on Hugging Face is downloaded part by part (SHA-256 checked, resumable), given to Ollama as blobs and created with `/api/create`, joined into one file first (`gguf.rs`) for an Ollama that refuses split files; "Block other scripts" sends `ollamapull/` requests to the llama-server that ships with Ollama with a `logit_bias` built from the model file's own vocabulary. KoboldCpp voice and image models download with their companion files after a download question (`download_confirm.rs`, shown by the desktop app) listing every file, its size and source; one KoboldCpp serves both. Not ported: the Ollama Settings dialog (its `ollama_settings` value is read when present), and the image aspect-ratio setting (`OPENAI_IMAGE_SIZE` / `openai_image_size` sets the size; none is sent otherwise, Glossarion's `auto` default). |
| 17 | `google_drive_core.py` | different | Drive sync uses the `drive.file` scope, so the app only sees files and folders it created. Nothing is ever deleted on Drive. |
| 18 | `epub_compiler.rs`, `pdf_writer.rs` | partial | PDF output is a hand-built PDF 1.5 with no system libraries: standard Times fonts (a system TrueType font is embedded only when the book needs other characters; override with `GLOSSARION_PDF_FONT`), no CSS layout, tables flattened to text, WebP/GIF images skipped. Sidecars (MD/TXT) are written when the book is compiled, not after each chapter. `pdf_render_*` is ignored; with `pdf_fast_rendering` and image compression on, every image goes in as JPEG at the compression quality. |

### Providers

The Rust app has these built-in providers (`glossarion-providers/src/manifest.rs`, `catalog.rs`, `rust/engine/providers/*.toml`), plus any custom OpenAI-compatible provider you add in Settings. `authgem-key/` is excluded on purpose, like the Direct Text Translator and the Discord bot.

| # | Glossarion route (`src/unified_api_client.py`) | Status |
|---|---|---|
| 19 | `vertex/` and `@` (Vertex AI Model Garden) | done (`adapter_apis.rs`): Claude through `rawPredict`, Gemini through `generateContent`, signed in with the service-account file of `google_cloud_credentials`, region from `vertex_ai_location`. No streaming and no image output. |
| 20 | Mistral, Cohere, AI21, Groq, Together, Perplexity, Replicate, xAI, Poe, Chutes, Fireworks, ElectronHub, NanoGPT, SambaNova, Azure, DeepL, Google Translate | done as built-in providers. Poe uses its official OpenAI-compatible API (key), not the browser-cookie route. Glossarion's `fix_google_translate_html` output repair is not ported. |
| 21 | Yi, Qwen, Zhipu, Moonshot, Baidu, Tencent, iFlytek, ByteDance, MiniMax, SenseNova, InternLM and other prefix-only routes | done as OpenAI-compatible providers. The vendors' own wire formats (Baidu ERNIE signing, iFlytek Spark websocket) are not implemented: those two work only through an OpenAI-compatible gateway at the base URL. |
| 22 | `lmstudio/`, `local/`, `ollamapull/`, `koboldpull/`, `opencode/`, `ocz/` | done. `koboldpull/` is image generation in a run and a voice for text-to-speech, as in Glossarion (row 16). `ocz/` does not need the genuine OpenCode binary that Glossarion's CLI route runs. |
| 23 | `authgem/`, `authds/`, `authchatgpt/`, `authnan/`, `authgrok/`, `authgem-vertex/`, `antigravity/`, `authza/`, `za/`, `ocagy/`, `search/gemini` | ported, including the numbered `antigravityN/`, `authzaN/`, `ocagyN/` routes. `search/gemini` runs in headless Chrome and shares the AuthGem profile; not ported: the second "send as HTML file" request and reading AI Mode's generated answer files. Antigravity: the JavaScript patches `antigravity_proxy.py` applies to the downloaded proxy are not ported. |
| 24 | `autharena/` | registered, but answers with a "not available yet" message: it needs LMArenaBridge plus an in-app browser relay for the arena.ai login. |
| 25 | Numbered accounts (`authgpt2/`, `authcd2/`, `authnd2/`, `authgem2/`, ...) | done. `authgpt`, `authcd` and `authnd`: "Add account" in Settings creates them with their own token files. `authgemN/` (up to 4 digits) resolves to `authgem/` and uses its Google sign-in, as in Glossarion, where every AuthGem route shares one Chrome profile. |

No `TODO`, `todo!()` or `unimplemented!()` remain in the Rust or TypeScript sources. The gaps above are features that do less than Glossarion's.

## 3. Prompt texts built into the engine

The owner's rule is that no fixed sentences get added to model requests: every prompt text is a setting whose default is Python's wording. Prompts added in the integration PR (manga OCR and translate prompts, vision OCR prompts, image chunk prompt, single-pass glossary header, AI truncation prompt, summary and chunk prompts, refinement user prompts, the AI Hunter and script-ban settings) are all settings with Python's default. These fixed texts are still left in the non-test code. "Python" says whether Glossarion's own text is fixed too.

| # | Where | Text (start) | Setting / Python |
|---|---|---|---|
| 1 | `refinement.rs:185` | "Translate remaining untranslated foreign text naturally" (the issue text for each fragment in partial modes) | none |
| 2 | `refinement.rs:980` | `<!-- QA: ... -->` before each fragment in `partial.b` | none |
| 3 | `glossarion-translator/src/tsettings.rs:22` | "[Instruction: Update the rolling summary using any prior summary context provided ...]" | fixed in Python too (`TransateKRtoEN.py`) |
| 4 | `providers/src/adapter_authnd.rs:561` | "System instructions:" (puts the system prompt in front of the first user message). The Opera adapter adds similar role labels; `adapter_authgem.rs` `build_prompt` writes the `[system]`, `[user]` and `[assistant]` headers exactly as `authds_auth.build_prompt` does (no header for a single message). | fixed in Python too |
| 5 | `providers/src/adapter_ocagy.rs:25`, `:315` | "Act only as a text-generation backend for Glossarion ..." and the `<SYSTEM_INSTRUCTIONS>` wrapper | fixed in Python too (`ocagy_cli.py`) |

The prompt profile, glossary prompt and refinement prompt defaults are PySide6's own texts, generated from the Python sources into `glossarion-core/src/builtin_prompt_profiles.json` by `rust/scripts/sync_prompt_profiles.py` (rerun it when a Python default changes). They are the editable defaults of settings (`system_prompt` and the 20 built-in profiles, `manual_glossary_prompt3`, `unified_auto_glosary_prompt3`, `refinement_*_system_prompt`, `metadata_batch_prompt`), not hidden text. Glossary prompt placeholders are filled as PySide6's builders fill them with default settings (entry types, custom fields, description, gender context and relations toggles are not read yet). The `drive.rs` folder note is UI text, not a model request.

## 4. Known limits

- **macOS build is unsigned.** The `.dmg` (universal) is neither signed nor notarized (`.github/workflows/build-rust.yml` has no signing step). Gatekeeper blocks the first launch: right-click the app and choose Open, or run `xattr -dr com.apple.quarantine "/Applications/Glossarion Rust (experimental).app"`.
- **Windows build is unsigned** and ships as a zip with a bare `.exe`, with no installer. SmartScreen may warn. It needs the WebView2 runtime, which Windows 11 already has.
- **Linux** is an AppImage for glibc 2.35 or newer (Ubuntu 22.04+).
- **Nothing is shared with Glossarion.** Glossarion Rust keeps its own data folder, `io.glossarion.rust` (`%APPDATA%`, `~/Library/Application Support` or `~/.local/share`). It never reads `~/.glossarion`. API keys, key pools, sign-in tokens, prompt profiles, glossaries and progress all start empty. Encrypted `ENC:` keys can't be imported (see #9). `GLOSSARION_DATA_DIR` (absolute path) moves the folder.
- **First-start import.** On first start, with an empty database, the engine imports a `config.json` it finds in its data folder or the current working folder (also `src/config.json`). Running from a repository checkout can therefore pick up a developer's Glossarion config.
- **The engine runs on `127.0.0.1`** on a random port, with a new bearer token each launch; every route checks the token and CORS allows only the Tauri origins. The Remote panel can connect to another `glossarion-server` over plain HTTP. The token is sent unencrypted, so only use it on a trusted network.
- **Secrets** (keys, refresh tokens) live in the app's config database under settings whose names end in `_key`, `_token` or `_secret`; the API returns them masked.
- **AuthND** needs Chrome, Chromium or Edge for its captcha step (`providers/src/auth/browser.rs`). `AUTHND_BROWSER`, `GLOSSARION_BROWSER` or `CHROME_PATH` can point to the browser. The same Chrome profile logic is used by AuthGem and `search/gemini`.
- **Manga dependencies download at runtime.** The release files carry no ONNX Runtime and no models (`ort` uses `load-dynamic`; CI fails a bundle that has either). The Manga tab's "Download dependencies" screen lists only what the chosen Manga Options use (`manga_options::required_models`): the official ONNX Runtime 1.22.0 archive for the system (69 MB on Windows, 25-27 MB on macOS, 7 MB on Linux; only the library is kept, in `deps/onnxruntime/1.22.0/` of the data folder) when any local model is used, plus the chosen RT-DETR export (168 / 43.8 / 11.1 MB), local OCR model and local inpainter in `models/manga/`. With the defaults (full RT-DETR, anime LaMa) that is about 427 MB on Windows; with the V4 Small INT8 detector and image edit cleaning about 83 MB; with a cloud OCR, image edit cleaning and detection off nothing at all. Every file is checked against a size and SHA-256 pinned in `glossarion-translator/src/manga_deps.rs` and `manga.rs`; a cancelled or broken download resumes from its `.part` file, and nothing gets its final name before it is whole. Image translation and vision OCR send pages to the vision model and need no ONNX. PDF input and output need no download either (pure Rust; system fonts only).
- **The QA sentence embedding model downloads at runtime, off by default.** The Optional downloads screen's "QA sentence embeddings" row fetches all-MiniLM-L6-v2's ONNX export and vocabulary from the sentence-transformers repository (one pinned revision, 86 MB, size and SHA-256 checked, resumable) into `deps/minilm_onnx/` and `deps/minilm_vocab/`. Nothing else downloads it. It runs on the manga row's ONNX Runtime, which the check downloads first when it is missing.
- **PyTorch (libtorch) downloads at runtime too, off by default.** The Optional downloads screen has a PyTorch row with a CPU / GPU choice: libtorch 2.14.1 from download.pytorch.org, CPU (Windows 192 MB download / 295 MB on disk, Linux 122 / 421 MB, Apple Silicon 99 / 370 MB) or GPU, CUDA 12.6 for NVIDIA on Windows and Linux x64 (4.80 GB / 3.75 GB, 2.27 GB / 3.71 GB). macOS has the CPU build only (PyTorch publishes no separate GPU build; its macOS build has MPS, which nothing here uses) and Intel Macs, Windows on ARM and Linux on ARM none. Only the runtime libraries and `build-version` are unpacked, into `deps/libtorch/2.14.1+cpu/` or `+cu126/`, checked against sizes and SHA-256 pinned in `glossarion-translator/src/torch_deps.rs`. The app never links libtorch (CI checks the exe's imports, the macOS load commands and the Linux NEEDED list, and fails a bundle with a torch or c10 library); after a download it opens the libraries with `libloading` and checks them through libtorch's C ABI. The same CPU / GPU choice picks the ONNX Runtime build for Manga (CUDA build 298 MB on Windows, 217 MB on Linux; CoreML on macOS), and the PyTorch GPU download supplies CUDA and cuDNN to it (on Windows every library it needs; on Linux the CUDA libraries, cuDNN must come from the system). **No manga option runs on libtorch yet** (see #7): the download is the runtime and the device choice, ready for a TorchScript runner.
- **A malformed PDF fails only its import.** pdf-extract panics on some malformed files, and the desktop release profile aborts on a panic, so `catch_unwind` alone could not stop a bad PDF from closing the app. PDF imports now run in a worker process: the app starts its own executable with `--glossarion-pdf-worker <file>` (`pdf_book::run_pdf_worker_if_requested`, first line of `main`), which prints the book as JSON and exits; a panic or a stack overflow ends only the worker and the import fails with a message naming the file. Tests and the standalone engine (which unwind) still read in-process behind the panic guard. Measured on CI for the other fix considered, panic = unwind in the release profile: Windows exe 17.5 MB to 28.6 MB (+63%), Linux binary 21.1 to 24.6 MB (+16%), so it was not kept; the worker costs no binary size.
- **Version** follows Glossarion's (`src/app_version.py`). The app's own updater only offers `R_Glossarion_Rust_v...` files, and Glossarion's updaters never offer them.
- **Checks run for this list:** in `rust/desktop`, `npm ci`, `npx tsc --noEmit` (clean) and `npx vitest run` (pass). The Rust engine is built and tested by CI only (`.github/workflows/build-rust.yml`).
