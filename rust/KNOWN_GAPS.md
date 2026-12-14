# Glossarion Rust (experimental): known gaps

What does not work, or works differently from Glossarion, in the Rust app (`rust/`). Glossarion (the PySide6 app in `src/`) is the reference for how each feature should behave. This list describes the state after the "Rust gaps" integration PR (December 2026), read from the code; nothing here was tested in a running app, and the Rust engine was not built outside CI. Three things are left out of Rust on purpose and are not gaps: the `authgem-key/` provider (native Gemini covers it), the Direct Text Translator and the Discord bot (`discord_bot.py`).

## Summary

- **Works:** importing EPUB, TXT/MD, SRT/VTT, PDF, HTML, ZIP/CBZ, SDLXLIFF and the other subtitle formats; translating them (HTML-tree chunking, batch concurrency, contextual history or rolling summary with their prompt settings, glossary injection, multipass refinement, header and metadata translation, script ban); glossary extraction and LLM refinement; the QA scan in all four modes (Quick, Deep, AI Hunter, Custom) plus AI truncation detection; EPUB, PDF, MD/TXT output; SDLXLIFF review with machine translation; image translation and vision OCR; the manga pipeline (ONNX bubble detector, OCR, LaMa cleaning, typesetting); RPG Maker; text-to-speech, Google Drive sync, sharing hosts, the relations diagram, the book review generator, request scheduling; key pools with rotation, fallback and truncation-retry keys; most providers (rows 19-25 below); updates.
- **Still missing:** AI image review in the QA scan, `autharena/` (answers with a "not available" message), Async Batch for Mistral and Groq, scanned-PDF OCR, `.mp4` and single-image input, and the Python-only manga settings (see section 1).
- **Settings:** after the settings PR (#375), 74 of the 919 settings in taxonomy.json are shown (or edited in their own panel) and read by nothing, so changing them does nothing (down from 486; 80 before the second settings round). 32 more not-read settings are in the hidden list. 34 read settings still behave differently from PySide6 (section 1).
- **Prompts:** the built-in prompt texts that no setting can change are listed in section 3.

## 1. Settings that do nothing

Glossarion Rust shows every setting in `rust/engine/crates/glossarion-core/src/taxonomy.json` (served as-is by `GET /api/taxonomy`, `glossarion-server/src/parity.rs`). The Settings screen draws them generically (`rust/desktop/src/features/settings/SettingsWorkspace.tsx`, `rust/desktop/src/lib/settings.ts`). It skips settings that have `managed_by` set (those are edited in their own panels), and it never shows the taxonomy's top-level `hidden` list.

| | main before #375 | after #375 | after round 2 |
|---|---|---|---|
| Settings in taxonomy.json (categories plus `hidden`) | 919 | 919 (282 nested under `manga_settings`, `qa_scanner_settings` and `ai_hunter_config`) | **919** |
| Read by the engine (script) | 446 | 785 | **791** |
| Read by the desktop app only (script) | | | **19** |
| Not read (script) | 473 | 134 | **109** |
| Shown in the Settings screen and not read (script) | 447 | 98 | **75** |
| Of those, read another way (see below) | | 20 | 3 |
| **Shown or managed, and read by nothing** | | 80 (78 shown, 2 managed) | **74** (72 shown, 2 managed) |
| Not read and hidden (taxonomy `hidden`) | | 34 | 32 |

**How this was counted.** A script lists every key in taxonomy.json (categories and `hidden`) and searches the engine's Rust code (`rust/engine/**/*.rs` and `rust/desktop/src-tauri/src/*.rs`, excluding `config.rs`, `#[cfg(test)]` modules and `tests/`) for the quoted key. That finds every config getter (`get_str("k")`, `get_bool_any(&["k", ...])`, `get_u64_any`, `get_f64_any`, `cfg.get("k")`). Nested keys only count when the full dotted key appears, because the store keeps them flat; the QA scanner and AI Hunter read theirs by full name. A key only mentioned in `config.rs` doesn't count; a key counts when the engine reads its alias (`config.rs` `ALIAS_PAIRS`). `enabled` and `temperature` always count as not read, because the engine quotes them as request-body and key-pool fields.

Since round 2 the script also searches the desktop frontend (`rust/desktop/src/**/*.ts` and `*.tsx`, excluding `*.test.*` files) for the quoted key or a property read of it (`config.key`). A key the engine doesn't read but the frontend does counts as "read by the desktop app".

The keys read by the desktop app (19) are the 17 shown ones, plus two hidden ones the app keeps as state (`last_update_check_time`, `multi_api_key_tree_heights`). Three of the 75 shown keys do work another way and are not listed below:
- Read by the desktop app (17 shown): `auto_dpi_scale`, `gui_font_scale`, `gui_scale_factor`, `model_mousewheel_locked`, `profile_mousewheel_locked`, `multi_api_key_tree_font_size`, `epub_library_sort`, `epub_library_card_size`, `sdlxliff_one_column_layout`, `sdlxliff_one_row_layout`, `sdlxliff_two_column_layout`, `retranslation_show_model_info`, `profile_name_autofill`, `auto_update_check`, `qa_auto_search_output`, `show_cmd`, `glossary_editor_tree_font_size`.
- Read through a built name (2): `glossary_candidate_count` and `glossary_custom_stop_sequences`, recorded in the payload's anti-duplicate snapshot as PySide6 records them.
- `temperature`, read as the translation temperature.

**Read, but not working like PySide6:**
- 24 Python-only manga keys (`PYTHON_ONLY_KEYS` in `glossarion-translator/src/manga_settings.rs`): tiling, preprocessing thresholds, cloud OCR confidence, Azure merge multiplier, fallback OCR, ROI locality, RT-DETR concurrency, `font_scale`, the debug and log flags, parallel render, inpainting batch size, auto/bubble dilation iterations. The engine only reads them to say in the job log that Rust ignores them.
- `qa_scanner_settings.truncation_embed_threshold`: Rust has no embedding model and uses Python's no-embedding fallback.
- `max_output_tokens`: Rust has no "limit too large, retry with the provider's limit" step, so an unsaved limit is not sent.
- `manual_context_limit`, `compression_factor`: the glossary engine uses its own token budgets when they are unsaved.
- `partial_b2_entries_per_request`: a fixed 20, not PySide6's automatic -1.
- `custom_entry_types` / `custom_glossary_fields`: used for export columns and the entry-type filter; the extraction prompt placeholders keep PySide6's default texts.
- `glossary_placeholder_texts`: only the Glossary Refinement's `{surname_tracking_instruction}` text and conditions are read; the extraction prompt overrides are not.
- `interactive_images_include_gender`: uses glossary genders only.
- `pdf_fast_rendering`: only converts images the PDF writer cannot embed.

**Hidden, with reasons.** The 32 hidden settings that nothing reads mostly have their reason in the taxonomy's `hidden` list (`readonly` field). In short: Rust has no PyTorch, Python worker processes or Qt event loop (Qwen2-VL OCR, torch precision, ONNX conversion, worker RAM caps, model-pool cleanup, YOLO limits, the GUI yield, the thread-executor switch), pdf-extract reads a PDF in one pass (`pdf_extraction_workers`, `pdf_async_page_threshold`, `pdf_render_mode`), reqwest has no host-pool count (`http_pool_connections`), PySide6 never reads them either (`glossary_duplicate_key_mode`, `glossary_duplicate_custom_field`, `glossary_format_instructions`, `glossary_history_rolling`, the five `*_trim_count` fields, `glossary_translation_prompt`, `use_thread_pool_extraction`, `context_window_size`, `use_header_as_output`), or Rust keeps them elsewhere (`active_glossary_prompt_profiles`, `enabled`). PySide6 main-window state has no webview equivalent: `glossary_mode_dialog_shown` marks PySide6's Welcome guide as seen, which explains PySide6's own widgets (Rust's first-run screen is the dependency welcome, with its own flag). `last_epub_path`, `last_input_files` and `selected_files` are PySide6's file-field and file-dialog selection; the Rust app lists files in the Library and reopens the last book from its own state.

The descriptions come from the setting's tooltip, or else Glossarion's tooltip in `src/settings_schema_data.py`. A `*` means neither app has a tooltip, so the description is the label and group. "Python use" names the `src/` module(s) that read the setting.

What the 74 are, in short:
- Glossary: the unified cross-book glossary, fuzzy auto mapping, the Minimal smart sentence filter, the gender tracker, manual editor backups, `include_description` (needs prompt texts that don't exist yet), `manual_glossary_path`, the legacy `manual_glossary_prompt`, `save_glossary_in_output`, the Parallel EPUB Glossary tool, `append_glossary_auto_load` and `manual_glossary_map`.
- Chapter numbering (`chapter_number_offset`, `disable_zero_detection`, `enable_decimal_chapters`; Rust numbers by spine position), `never_consider_in_between_files_as_special`, and the Glossary Name Check (10 keys, not ported).
- `manual_custom_fields`, the image/video/audio/refinement output modes, the NanoGPT video and GTool prompts, `vision_ocr_source_prepass`.
- QA: AI image review (5 keys), `check_glossary_names`, `auto_repair_image_links`, and two cache keys PySide6 doesn't use either.
- Settings PySide6 also ignores (`glossary_max_text_size`, `process_webnovel_images`, `target_image_tokens`, `lang_prompt_behavior`, `forced_source_lang`, `synthetic_merge_headers`, four manga keys).
- `use_sorted_fallback`, `skip_non_spine_special_files`, `epub_details_show_special_files`, `skip_image_title_translation`, `allow_ai_markdown_headers`, `gemini_long_decode` (needs google-genai's client-side continuation), `preserve_asterisk_separator_lines`.

### Dead settings by Settings section

#### General > Library & Tools (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Manual Custom Fields | `manual_custom_fields` | * Library & Retranslation: Manual Custom Fields | `glossary_progress_core.py`, `manga_env.py` |

#### Models & Thinking > Model & Run (2)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto-Mapping (Auto-Fill) | `append_glossary_auto_load` | When Append Glossary is enabled, automatically Auto-Fill glossary mapping based on filename matching. | `glossary_document.py`, `settings_rules.py` |
| Manual Glossary Map (not shown) | `manual_glossary_map` | * Manual Glossary Map; env `GLOSSARY_MAPPING_SOURCE`, `MANUAL_GLOSSARY` | `headless_owner.py`, `input_preparation.py` |

#### Models & Thinking > Service Tier (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Long Decode (Gemini 4) | `gemini_long_decode` | Gemini 4 models write at most 65,536 output tokens per decode hop. | `run_env.py`, `other_settings.py` |

#### Extraction & Parsing > Engine & Filtering (14)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto-fix Strength | `glossary_name_check_autofix_level` | Which findings Auto-fix replaces (and the review pre-checks). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Chapter Number Offset | `chapter_number_offset` | * Chapter Extraction Settings: Chapter Number Offset; env `CHAPTER_NUMBER_OFFSET` | `other_settings.py` |
| Chapters Checked at Once | `glossary_name_check_workers` | How many chapters the named-entity model (NER) checks at the same time in the QA scan and the glossary name review, up to this device's cores (they... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Disable 0-based Chapter Detection | `disable_zero_detection` | * Chapter Extraction Settings: Disable 0-based Chapter Detection; env `DISABLE_ZERO_DETECTION` | `settings_schema_data.py` |
| Enable Decimal Chapter Detection (EPUBs) | `enable_decimal_chapters` | * Processing Options: Enable Decimal Chapter Detection (EPUBs); env `ENABLE_DECIMAL_CHAPTERS` | `settings_schema_data.py` |
| Glossary Name Check After Translation (Experimental) | `glossary_name_check` | After each chapter, finds glossary names the model spelled differently (e.g. | `glossary_name_check.py`, `other_settings.py` |
| Glossary Name Check Mode | `glossary_name_check_mode` | Auto-fix replaces one close spelling of a character name; Review first only logs what it finds. | `other_settings.py` |
| Name Check Minimum Raw Entry Length | `glossary_name_check_min_chars` | Glossary names shorter than this are not checked (default 2: a 1-character raw name such as 강 also occurs inside ordinary words; 0 = every length). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Names Keep Their Numbers | `glossary_name_check_match_numbers` | A spelling with another number, or none, is never taken for a glossary name ('Demon Kings' is not '72 Demon Kings'), and a name whose number is glu... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| NER Plural Exclusion | `glossary_name_check_plural_exclusion` | A glossary name in its plural (or singular) is the same name, word by word: 'Heroes of the Sword' for 'Hero of the Sword', 'Beastmen' for 'Beastman... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| NER Tense Exclusion (Not Recommended) | `glossary_name_check_tense_exclusion` | Not recommended: a glossary name in another verb form is the same name ('Fallen Angel' / 'Falling Angel', and 'will' + verb inside a title). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Never Consider in Between Files as Special | `never_consider_in_between_files_as_special` | For EPUB glossary extraction and parallel EPUB pairing, apply special-file keywords only to files before the first non-special document or after th... | `epub_special_files.py`, `interactive_images_progress_core.py` |
| Skip Plural / Tense Exclusion for | `glossary_name_check_inflection_skip_types` | Entry types whose names never count in another plural or verb form: personal names, where 'Luca' is not 'Lucas'. | `glossary_name_check.py`, `run_env.py` |
| Use Named Entity Recognition Model (NER) | `glossary_name_check_use_ner` | Finds the names in each translated chapter with an English named-entity model (person / place / organization; 104 MB, downloaded on first use). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |

#### Extraction & Parsing > Images & Vision (11)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Enable Audio Output Mode | `enable_audio_output_mode` | * Enable Audio Output Mode | `progress_core.py`, `run_env.py` |
| Enable Image Output Mode | `enable_image_output_mode` | * Enable Image Output Mode | `run_env.py`, `settings_rules.py` |
| Enable Refinement Output Mode | `enable_refinement_output_mode` | * Enable Refinement Output Mode | `progress_core.py`, `run_env.py` |
| Enable Video Output Mode | `enable_video_output_mode` | * Enable Video Output Mode | `run_env.py`, `settings_rules.py` |
| GTool Image Scan System Prompt | `gtool_filter_user_prompt` | * GTool Image Scan System Prompt | `other_settings.py` |
| GTool Image Scan User Prompt | `gtool_scan_user_prompt` | * GTool Image Scan User Prompt | `other_settings.py` |
| Process Long Images (Web Novel Style) | `process_webnovel_images` | * Image Translation & Vision API: Process Long Images (Web Novel Style); env `PROCESS_WEBNOVEL_IMAGES` | `settings_schema_data.py` |
| Target Image Tokens | `target_image_tokens` | * Target Image Tokens; env `TARGET_IMAGE_TOKENS` | `run_env.py`, `settings_persistence.py` |
| Video Duration | `nanogpt_video_duration` | * Image Translation & Vision API: Video Duration; env `NANOGPT_VIDEO_DURATION` | `interactive_images_core.py`, `other_settings.py` |
| Video Resolution | `nanogpt_video_resolution` | * Image Translation & Vision API: Video Resolution; env `NANOGPT_VIDEO_RESOLUTION` | `interactive_images_core.py`, `other_settings.py` |
| Vision OCR Source Prepass | `vision_ocr_source_prepass` | * Vision OCR Source Prepass; env `VISION_OCR_SOURCE_PREPASS` | `run_env.py` |

#### Extraction & Parsing > Glossary (22)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Bias | `glossary_gender_tracking_bias` | No Bias: suppress a gender variant when it appears at or below the rare-flip percentage. | `glossary_document.py`, `metadata_batch_translator.py` |
| Combine All Languages | `unified_glossary_combine_all_languages` | Put every source language into one glossary_unified.csv instead of one per language. | `app.py`, `async_batch_core.py` |
| Dynamic Limit Expansion | `glossary_include_all_characters` | Dynamic Limit Expansion: - Adds one sentence per detected character on top of 'Max sentences'. | `app.py`, `run_env.py` |
| Enable Unified Glossary | `enable_unified_glossary` | Merge every book's glossary into one deduplicated glossary_unified.csv per language (Glossary/Unified Glossary/-/) and send it alongside the main g... | `app.py`, `async_batch_core.py` |
| Fuzzy Auto-Mapping | `fuzzy_auto_mapping` | When enabled, auto-mapping will match files with similar names (e.g. | `settings_rules.py`, `GlossaryManager_GUI.py` |
| Generate Unified Glossary | `generate_unified_glossary` | Rebuild the unified glossary from every book folder under Glossary/ at the start of the next glossary run, reading the files in parallel (Parallel... | `app.py`, `async_batch_core.py` |
| Glossary Context Window | `glossary_context_window` | * Extraction Settings: Glossary Context Window | `discord_bot.py`, `GlossaryManager_GUI.py` |
| Glossary Max Sentences | `glossary_max_sentences` | * Extraction Settings: Glossary Max Sentences; env `GLOSSARY_MAX_SENTENCES` | `app.py`, `run_env.py` |
| Glossary Max Text Size | `glossary_max_text_size` | * Extraction Settings: Glossary Max Text Size; env `GLOSSARY_MAX_TEXT_SIZE` | `app.py`, `discord_bot.py` |
| Ignore Rare Gender Flips | `glossary_gender_noise_threshold` | * Ignore Rare Gender Flips; env `GLOSSARY_GENDER_NOISE_THRESHOLD` | `glossary_document.py`, `metadata_batch_translator.py` |
| Include Description Column | `include_description` | Add a description/context field to each glossary entry. | `discord_bot.py`, `run_env.py` |
| Manual Backups to Keep | `glossary_max_manual_backups` | * Manual Backups to Keep | `glossary_files.py`, `GlossaryManager_GUI.py` |
| Manual Glossary Path | `manual_glossary_path` | * Manual Glossary Path | `async_batch_core.py`, `direct_text_store.py` |
| Manual Glossary Prompt | `manual_glossary_prompt` | * Manual Glossary Prompt; env `GLOSSARY_SYSTEM_PROMPT` | `app.py`, `discord_bot.py` |
| Parallel EPUB Glossary Active Profile | `parallel_epub_glossary_active_profile` | * Parallel EPUB Glossary Active Profile | `parallel_epub_core.py` |
| Parallel EPUB Glossary Profiles (not shown) | `parallel_epub_glossary_profiles` | * Parallel EPUB Glossary Profiles | `parallel_epub_core.py` |
| Parallel EPUB Glossary Wrapper Prompt | `parallel_epub_glossary_wrapper_prompt` | * Parallel EPUB Glossary Wrapper Prompt | `parallel_epub_core.py`, `parallel_epub_glossary.py` |
| Parallel EPUB Pair Selection | `parallel_epub_pair_selection` | * Parallel EPUB Pair Selection | `parallel_epub_core.py`, `translator_gui.py` |
| Save Glossary Backup in Output | `save_glossary_in_output` | Also save duplicate glossary files in the current output/source folder. | `app.py`, `discord_bot.py` |
| Similarity | `fuzzy_auto_mapping_threshold` | * Similarity; env `FUZZY_AUTO_MAPPING_THRESHOLD` | `settings_rules.py`, `GlossaryManager_GUI.py` |
| Smart Filtering (Off: Send the Full Text) | `glossary_use_smart_filter` | Bypass all text filtering and send the entire novel to the extractor. | `run_env.py`, `GlossaryManager_GUI.py` |
| Unified Glossary Source Language | `unified_glossary_source_language` | * Unified Glossary Source Language; env `UNIFIED_GLOSSARY_SOURCE_LANGUAGE` | `app.py`, `async_batch_core.py` |

#### Extraction & Parsing > QA Scanner (9)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| AI image redo prompt (the Fix this image request) | `qa_scanner_settings.ai_image_redo_prompt` | * AI image redo prompt (the Fix this image request) | `prompt_defaults.py` |
| AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes) | `qa_scanner_settings.check_ai_image_review` | * AI Truncation Detector — API Settings: AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes) | `qa_image_review_core.py`, `qa_scan_runtime.py` |
| AI image review picture prompt (one per picture, {pictures}) | `qa_scanner_settings.ai_image_review_picture_prompt` | * AI image review picture prompt (one per picture, {pictures}) | `prompt_defaults.py` |
| AI image review prompt (one request per chapter) | `qa_scanner_settings.ai_image_review_prompt` | * AI image review prompt (one request per chapter) | `prompt_defaults.py` |
| Auto Link / Image Tag Repair (changes the chapter files) | `qa_scanner_settings.auto_repair_image_links` | Before a chapter is scanned, repairs its image and link tags when the scan would flag them: an image link that points at a renamed or re-encoded fi... | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Auto-size Caches Based on Available RAM | `qa_scanner_settings.cache_auto_size` | * Performance Cache Settings: Auto-size Caches Based on Available RAM | `qa_scan_runtime.py`, `settings_persistence.py` |
| Cache Translation Artifacts | `qa_scanner_settings.cache_translation_artifacts` | * Cache Translation Artifacts | `qa_scan_runtime.py` |
| Check Glossary Names with NER (Experimental) | `qa_scanner_settings.check_glossary_names` | Flags chapters where a glossary name from the source chapter was translated with a different spelling (e.g. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Redo failed pictures once (the Fix this image request) | `qa_scanner_settings.ai_image_review_redo` | * AI Truncation Detector — API Settings: Redo failed pictures once (the Fix this image request) | `qa_image_review_core.py`, `qa_scan_runtime.py` |

#### Extraction & Parsing > Manga (5)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Font Size Mode | `manga_settings.rendering.font_size_mode` | * Font Size Mode | `app.py`, `manga_settings_dialog.py` |
| Manga Custom Image Edit Model Path | `manga_custom_image_edit_model_path` | * Manga Custom Image Edit Model Path | `translator_gui.py` |
| Manga Inpaint Quality | `manga_inpaint_quality` | * Manga Inpaint Quality; env `MANGA_INPAINT_QUALITY` | `manga_env.py`, `manga_settings_defaults.py` |
| RapidOCR Detection Mode | `rapidocr_detection_mode` | * RapidOCR Detection Mode; env `MANGA_RAPIDOCR_DETECTION_MODE` | `manga_env.py`, `manga_settings_defaults.py` |
| RapidOCR Use Recognition | `rapidocr_use_recognition` | * RapidOCR Use Recognition; env `MANGA_RAPIDOCR_USE_RECOGNITION` | `manga_env.py`, `manga_settings_defaults.py` |

#### Metadata & TOC > Book Metadata (3)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Language to Use (Always Specify) | `forced_source_lang` | * Language to Use (Always Specify); env `FORCED_SOURCE_LANG` | `TransateKRtoEN.py`, `metadata_batch_translator.py` |
| Source Language in Prompts | `lang_prompt_behavior` | * Source Language in Prompts; env `LANG_PROMPT_BEHAVIOR` | `TransateKRtoEN.py`, `metadata_batch_translator.py` |
| Use Sorted Fallback | `use_sorted_fallback` | If standalone OPF-based matching fails, fall back to sorted index matching. | `translation_pipeline.py` |

#### Metadata & TOC > Table of Contents (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Skip Non-Spine Special Files in EPUB | `skip_non_spine_special_files` | Restores the legacy compiler filter. | `other_settings.py` |

#### Metadata & TOC > Chapter Headers (3)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Allow AI-created Markdown Headers | `allow_ai_markdown_headers` | Allow Markdown headings returned by the AI to become HTML heading tags, even when those headings did not come from source h1-h6 tags. | `translation_pipeline.py`, `other_settings.py` |
| Skip Image Title Translation (Use Original Filename) | `skip_image_title_translation` | When enabled, image title/filename translation is skipped. | `image_job.py`, `other_settings.py` |
| Synthetic Merge Headers | `synthetic_merge_headers` | Automatically merge split header fragments into clean chapter headings when compiling EPUBs. | `owner_state.py`, `settings_schema_data.py` |

#### EPUB & PDF Output > EPUB Build (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Show Special Files in Book Details | `epub_details_show_special_files` | * Show Special Files in Book Details | `epub_library.py`, `library_core.py` |

#### Network & Debug > HTTP & Proxy (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Keep Asterisk-only Lines as Text (Prevent <hr>) | `preserve_asterisk_separator_lines` | When enabled, standalone lines containing three or more consecutive asterisks—such as *****—remain literal text instead of becoming an HTML &lt;hr&... | `async_batch_core.py`, `run_env.py` |

## 2. Dead or partial features

Status: **partial**: some of it works; **missing**: not in the Rust app at all; **different**: works, but not the way Glossarion does it. Only what is still open is listed.

### Translate and QA

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 1 | `translator/src/batch.rs` | partial | Async Batch works with OpenAI-compatible, Anthropic and Gemini providers. Glossarion also sends Mistral and Groq batches (`src/async_batch_core.py`). |
| 2 | `providers/src/adapter_google_translate_free.rs` | different | Google Translate Free finds the target language by looking for "into <language>" in the system prompt. If your prompt doesn't say that, it translates into English. |
| 3 | `glossarion-qa/src/lib.rs` | partial | The per-check toggles, thresholds, report formats and caches of the QA scanner are read (`checks.rs`, `file_checks.rs`, `cache.rs`). Not ported: AI image review, the glossary name check and `auto_repair_image_links` (section 1). |
| 4 | `glossarion-qa/src/ai_checks.rs`, `runner.rs` | missing | AI image review (`qa_scanner_settings.ai_image_review_*`, `ai_image_redo_prompt`) and the AI thinking-preamble check are not ported. AI truncation detection is, with the AI Truncation Detection key pool. |
| 5 | `glossarion-qa/src/hunter.rs` | partial | AI Hunter and Custom mode follow `ai_hunter_enhanced.py`, except Unicode NFC normalisation (needs an extra crate; translator output is already composed). |

### Manga

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 6 | `translator/src/manga_settings.rs` `PYTHON_ONLY_KEYS` | different | 49 `manga_settings.*` keys describe Glossarion's Python runtime (PyTorch precision, worker-process RAM caps, ONNX conversion of PyTorch models, tiling, preprocessing thresholds). Rust ignores them and says so in the job log. |
| 7 | `translator/src/manga_options.rs` (Manga Options panel) | partial | Ported without PyTorch: all three RT-DETR ONNX exports (full, INT8, V4 Small INT8) and a custom .onnx detector; OCR with Manga OCR, Hayai OCR and RapidOCR (PP-OCRv6 manga / PP-OCRv5 Korean ONNX), Google Cloud Vision, Azure Computer Vision, Azure Document Intelligence and custom-api (vision model); cleaning with the aot / anime / lama ONNX inpainters, an image edit model (custom endpoint, Image Gen / Edit key pool or main model), Replicate, hybrid, or none. Not available, because each needs PyTorch and has no usable ONNX export: YOLOv8 detectors (only ultralytics .pt pickles upstream: `ogkalu/comic-speech-bubble-detector-yolov8m`, `comic-text-segmenter-yolov8m`, `manga-text-detector-yolov8s` publish no TorchScript or ONNX file), Qwen2-VL OCR (transformers), EasyOCR (only unofficial ONNX uploads), MAT and Stable Diffusion inpainting; DocTR (OnnxTR exports exist, pipeline not ported). The optional PyTorch download (section 4) does not change this: it is the libtorch runtime alone, reached through its C ABI, and running any of these on it needs model code Glossarion Rust does not have (a TorchScript runner and YOLO pre/post-processing for YOLOv8, which also needs a TorchScript export made with `yolo export model=<file>.pt format=torchscript` and hosted somewhere pinned; the Python model code of transformers, EasyOCR, MAT and diffusers for the rest); `ollama` inpainting (Ollama has no image output API); RapidOCR `builtin` (the Python package's bundled models). The panel shows them disabled with these reasons. `font_size_mode` is not read. |
| 8 | `translator/src/manga_vision.rs`, `manga_ocr_local.rs`, `manga_cloud.rs`, `manga_pipeline.rs` | partial | Detection, local OCR and inpainting run through ONNX Runtime and follow `manga_translator.py`: on the CPU, or with GPU chosen on the Optional downloads screen on CUDA (Windows / Linux x64, the official CUDA 12 build) or CoreML (macOS); a session whose GPU provider fails is built again on the CPU and the log says why. The GPU path is checked by CI's build and unit tests only, not on a real GPU. ONNX Runtime and the models are not in the app: the Manga tab asks to download only what the chosen options use (see section 4). The Hayai OCR decoder's first step feeds an empty past-key-value tensor; that path is only checked by CI's build, not against a real page. Folder import takes the images in the folder itself (PySide6 also walks subfolders). PySide6's pinned PP-OCRv6 revision no longer exists upstream; Rust pins the current revision (`det/manga_det.onnx`, `rec/manga_rec.onnx`). |

### Settings, keys and config

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 9 | `glossarion-core/src/config.rs` `strip_encrypted_values`; Settings > Import Config and the first-start import | different | Encrypted `ENC:...` API keys in a Glossarion `config.json` can't be decrypted (the Fernet key lives next to the Glossarion install). Both imports leave them out and log the skipped places, so you have to enter those keys again. |
| 10 | section 1 | missing | 460 settings appear in Settings but have no effect. |

### Desktop shell

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 11 | `desktop/src-tauri/src/sidecar.rs` | different | The Python sidecar mode (`GLOSSARION_ENGINE=python`) is gone; the app always runs the embedded Rust engine or a remote `glossarion-server`. |

### Inputs and features Glossarion has that the Rust app doesn't

| # | Glossarion module | Status | Effect for the user |
|---|---|---|---|
| 12 | single image and `.mp4` input | missing | Single images and videos can't be imported (`.mp4` needs ffmpeg, a system library). Scanned PDFs have no text layer and need OCR, which is not ported (nor is image extraction from PDFs, nor the rapid parallel compiler, `pdf_workspace_compiler.py`). |
| 13 | `interactive_images_*.py` | partial | Picture generation works (`glossarion-translator/src/interactive_images.rs`: planner, character profiles and reference pictures, Gemini and OpenAI-compatible image models, the 18 Interactive Images settings), from Translate > Run > Interactive Images or after each translation. Not ported: the Relations & Gender Tracker as a gender source (the glossary gender is used), the art-style book picture, CSS style classes from the planner, the per-chapter media extras (GIF, narration) and the editor dialogs (profiles, references, prompts). |
| 14 | `review_generator.py`, `review_dialog.py` | ported | Translate > Run > Generate Review… (`glossarion-translator/src/review.rs`, the "review" job; `glossarion-server/src/book_review.rs` for Save, Delete and Restore): 50/50 Split Mode, Full Review Mode with Wrap Chunks and the Final Prompt, Volume Mode, Review all Files, and PySide6's two prompts. The panel lists Library books instead of the dialog's file combo, orders volumes by numerical file name (no drag-and-drop File Order dialog), and has no font settings or prompt profiles. |
| 15 | `tts_core.py`, `reader_tts_ui.py` | partial | Text-to-speech uses Inworld, Gemini TTS and OpenAI-compatible `/audio/speech`. The local Halgakos voice, KoboldCpp voices and Google Cloud TTS are not in Rust. |
| 16 | `ollamapull.py`, `koboldpull.py` | partial | `ollamapull/<model>` and `koboldpull/hf.co/<user>/<repo>/<file.gguf>` are ported (`glossarion-providers/src/local_models.rs`). Not ported: installing or updating Ollama itself, the split-GGUF pull into Ollama, Ollama's token-ban llama.cpp server, a download confirmation dialog, and KoboldCpp voice and image models. |
| 17 | `google_drive_core.py` | different | Drive sync uses the `drive.file` scope, so the app only sees files and folders it created. Nothing is ever deleted on Drive. |
| 18 | `epub_compiler.rs`, `pdf_writer.rs` | partial | PDF output is a hand-built PDF 1.5 with no system libraries: standard Times fonts (a system TrueType font is embedded only when the book needs other characters; override with `GLOSSARION_PDF_FONT`), no CSS layout, tables flattened to text, WebP/GIF images skipped. Sidecars (MD/TXT) are written when the book is compiled, not after each chapter. Image compression settings, `pdf_render_*` and `pdf_fast_rendering` are ignored. |

### Providers

The Rust app has these built-in providers (`glossarion-providers/src/manifest.rs`, `catalog.rs`, `rust/engine/providers/*.toml`), plus any custom OpenAI-compatible provider you add in Settings. `authgem-key/` is excluded on purpose, like the Direct Text Translator and the Discord bot.

| # | Glossarion route (`src/unified_api_client.py`) | Status |
|---|---|---|
| 19 | `vertex/` and `@` (Vertex AI Model Garden) | done (`adapter_apis.rs`): Claude through `rawPredict`, Gemini through `generateContent`, signed in with the service-account file of `google_cloud_credentials`, region from `vertex_ai_location`. No streaming and no image output. |
| 20 | Mistral, Cohere, AI21, Groq, Together, Perplexity, Replicate, xAI, Poe, Chutes, Fireworks, ElectronHub, NanoGPT, SambaNova, Azure, DeepL, Google Translate | done as built-in providers. Poe uses its official OpenAI-compatible API (key), not the browser-cookie route. Glossarion's `fix_google_translate_html` output repair is not ported. |
| 21 | Yi, Qwen, Zhipu, Moonshot, Baidu, Tencent, iFlytek, ByteDance, MiniMax, SenseNova, InternLM and other prefix-only routes | done as OpenAI-compatible providers. The vendors' own wire formats (Baidu ERNIE signing, iFlytek Spark websocket) are not implemented: those two work only through an OpenAI-compatible gateway at the base URL. |
| 22 | `lmstudio/`, `local/`, `ollamapull/`, `koboldpull/`, `opencode/`, `ocz/` | done. `ocz/` does not need the genuine OpenCode binary that Glossarion's CLI route runs. |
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
- **PyTorch (libtorch) downloads at runtime too, off by default.** The Optional downloads screen has a PyTorch row with a CPU / GPU choice: libtorch 2.14.1 from download.pytorch.org, CPU (Windows 192 MB download / 295 MB on disk, Linux 122 / 421 MB, Apple Silicon 99 / 370 MB) or GPU, CUDA 12.6 for NVIDIA on Windows and Linux x64 (4.80 GB / 3.75 GB, 2.27 GB / 3.71 GB). macOS has the CPU build only (PyTorch publishes no separate GPU build; its macOS build has MPS, which nothing here uses) and Intel Macs, Windows on ARM and Linux on ARM none. Only the runtime libraries and `build-version` are unpacked, into `deps/libtorch/2.14.1+cpu/` or `+cu126/`, checked against sizes and SHA-256 pinned in `glossarion-translator/src/torch_deps.rs`. The app never links libtorch (CI checks the exe's imports, the macOS load commands and the Linux NEEDED list, and fails a bundle with a torch or c10 library); after a download it opens the libraries with `libloading` and checks them through libtorch's C ABI. The same CPU / GPU choice picks the ONNX Runtime build for Manga (CUDA build 298 MB on Windows, 217 MB on Linux; CoreML on macOS), and the PyTorch GPU download supplies CUDA and cuDNN to it (on Windows every library it needs; on Linux the CUDA libraries, cuDNN must come from the system). **No manga option runs on libtorch yet** (see #7): the download is the runtime and the device choice, ready for a TorchScript runner.
- **A malformed PDF fails only its import.** pdf-extract panics on some malformed files, and the desktop release profile aborts on a panic, so `catch_unwind` alone could not stop a bad PDF from closing the app. PDF imports now run in a worker process: the app starts its own executable with `--glossarion-pdf-worker <file>` (`pdf_book::run_pdf_worker_if_requested`, first line of `main`), which prints the book as JSON and exits; a panic or a stack overflow ends only the worker and the import fails with a message naming the file. Tests and the standalone engine (which unwind) still read in-process behind the panic guard. Measured on CI for the other fix considered, panic = unwind in the release profile: Windows exe 17.5 MB to 28.6 MB (+63%), Linux binary 21.1 to 24.6 MB (+16%), so it was not kept; the worker costs no binary size.
- **Version** follows Glossarion's (`src/app_version.py`). The app's own updater only offers `R_Glossarion_Rust_v...` files, and Glossarion's updaters never offer them.
- **Checks run for this list:** in `rust/desktop`, `npm ci`, `npx tsc --noEmit` (clean) and `npx vitest run` (pass). The Rust engine is built and tested by CI only (`.github/workflows/build-rust.yml`).
