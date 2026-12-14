# Glossarion Rust (experimental): known gaps

What does not work, or works differently from Glossarion, in the Rust app (`rust/`). Glossarion (the PySide6 app in `src/`) is the reference for how each feature should behave. This list describes the state after the "Rust gaps" integration PR (December 2026), read from the code; nothing here was tested in a running app, and the Rust engine was not built outside CI. Three things are left out of Rust on purpose and are not gaps: the `authgem-key/` provider (native Gemini covers it), the Direct Text Translator and the Discord bot (`discord_bot.py`).

## Summary

- **Works:** importing EPUB, TXT/MD, SRT/VTT, PDF, HTML, ZIP/CBZ, SDLXLIFF and the other subtitle formats; translating them (HTML-tree chunking, batch concurrency, contextual history or rolling summary with their prompt settings, glossary injection, multipass refinement, header and metadata translation, script ban); glossary extraction and LLM refinement; the QA scan in all four modes (Quick, Deep, AI Hunter, Custom) plus AI truncation detection; EPUB, PDF, MD/TXT output; SDLXLIFF review with machine translation; image translation and vision OCR; the manga pipeline (ONNX bubble detector, OCR, LaMa cleaning, typesetting); RPG Maker; text-to-speech, Google Drive sync, sharing hosts, the relations diagram, request scheduling; key pools with rotation, fallback and truncation-retry keys; most providers (rows 19-25 below); updates.
- **Still missing:** AI image review in the QA scan, Interactive Images picture generation, the book review generator, `autharena/` (answers with a "not available" message), Async Batch for Mistral and Groq, scanned-PDF OCR, `.mp4` and single-image input, and the Python-only manga settings (see section 1).
- **Settings:** 486 of the 919 settings in the Settings screen (taxonomy) are never read by the engine, so changing them does nothing (down from 805 of 932). 49 more are read only to tell the user in the job log that Rust ignores them.
- **Prompts:** the built-in prompt texts that no setting can change are listed in section 3.

## 1. Settings that do nothing

Glossarion Rust shows every setting in `rust/engine/crates/glossarion-core/src/taxonomy.json` (served as-is by `GET /api/taxonomy`, `glossarion-server/src/parity.rs`). The Settings screen draws them generically (`rust/desktop/src/features/settings/SettingsWorkspace.tsx`, `rust/desktop/src/lib/settings.ts`). It skips settings that have `managed_by` set (those are edited in their own panels), and it never shows the taxonomy's top-level `hidden` list.

| | Count |
|---|---|
| Settings in taxonomy.json (categories plus `hidden`) | **919** (637 top-level keys; 282 of the 919 are nested under `manga_settings`, `qa_scanner_settings` and `ai_hunter_config`) |
| Read by the engine | **433** (257 top-level, 176 nested) |
| Not read by the engine | **486** (380 top-level, 106 nested) |
| Shown in the Settings screen but not read | **460** |
| Not read and not shown (`managed_by` or `hidden`) | 26 |

Of the 433 read settings, 49 are only "read" so the engine can say they are ignored: `PYTHON_ONLY_KEYS` in `glossarion-translator/src/manga_settings.rs` (PyTorch precision, Python worker RAM caps, ONNX conversion of PyTorch models, tiling, preprocessing thresholds, and similar). They do nothing in Rust; the job log reports each one a user changed. Counting them as dead would give 535.

**How this was counted.** The same method as the previous version of this list, run again: a script listed every key in taxonomy.json (categories and `hidden`) and searched the engine's Rust code (`rust/engine/**/*.rs` and `rust/desktop/src-tauri/src/*.rs`, excluding `config.rs`, `#[cfg(test)]` modules and `tests/`) for the quoted key. That search finds every config getter (`get_str("k")`, `get_bool_any(&["k", ...])`, `get_u64_any`, `get_f64_any`, `cfg.get("k")`). Nested keys only count when the full dotted key appears, because the store keeps them flat. It also handles these cases:
- A key only mentioned in `config.rs` doesn't count as read. That file only masks secrets, syncs aliases and imports old configs.
- A key counts as read when the engine reads its alias (`config.rs` `ALIAS_PAIRS`), e.g. `REMOVE_AI_ARTIFACTS` through `remove_ai_artifacts`.
- `enabled` and `temperature` were removed by hand. The engine quotes them only as request-body and key-pool fields, never as these settings.
- New in this pass: 33 keys that a plain search cannot see because the engine builds them with `format!`. They count as read: 23 `ai_hunter_config.*` keys (`enabled`, `sample_size`, `ai_hunter_max_workers`, `detection_mode`, `thresholds.*`, `weights.*`, `multi_method_requirements.*`, `preprocessing.*`, `edge_filters.*`; `glossarion-qa/src/hunter.rs` `AiHunterConfig::from_lookup`) and 10 `qa_scanner_settings.custom_mode_settings.*` keys (`CustomModeSettings::from_lookup`). With the plain search alone the count would be 519.

The descriptions come from the setting's tooltip, or else Glossarion's tooltip in `src/settings_schema_data.py`. A `*` means neither app has a tooltip, so the description is the label and group. "Python use" names the `src/` module(s) that read the setting.

What the dead settings are, in short:
- The QA scanner's per-check toggles and thresholds (`qa_scanner_settings.check_*`, word-count ratios, quotation and punctuation checks, cache settings, report format, language settings, AI image review and AI thinking-preamble checks). The engine runs the same built-in checks every time; only the duplicate, foreign-character, strict-terms, sample-size, AI truncation and AI Hunter / Custom settings are read.
- The AI Hunter's language detection block, `retry_attempts` and `disable_temperature_change`.
- Glossary extraction extras (85): bias and logit-bias settings, alias-aware matching, auto compression, additional glossaries, backups and similar.
- Chapter header and book-title extras (`book_title_prompt`, `book_title_system_prompt`, skip-title toggles, `auto_inject_book_title`), the HTTP tuning and timeout block, Tor proxy, `retry_after` handling.
- Interactive Images, image compression and format settings, image output modes, watermark removal, custom image edit, reader and font styling, `pdf_render_*`, `pdf_fast_rendering`, `pdf_extraction_workers`, `pdf_use_rapid_workspace_compiler`.
- Review generator settings, RapidOCR and Qwen2-VL manga settings, desktop GUI settings of the PySide6 app (DPI scale, font scale, mouse-wheel locks, dialog state).

### Dead settings by Settings section

#### General > Appearance (7)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto DPI Scale | `auto_dpi_scale` | Automatically choose GUI scale factor based on your monitor resolution. | `dpi_setup.py`, `other_settings.py` |
| Card Size | `epub_library_card_size` | Choose compact or comfortable card density in the Library grid. | `epub_library.py` |
| GUI Font Scale | `gui_font_scale` | Scale text size across the desktop interface (1.0 = default). | `dpi_setup.py`, `other_settings.py` |
| GUI Scale Factor | `gui_scale_factor` | Manual UI zoom multiplier used when Auto DPI Scale is turned off. | `dpi_setup.py`, `other_settings.py` |
| Lock Mouse Wheel | `model_mousewheel_locked` | Prevent the mouse wheel from changing the main model selection. | `model_catalog_core.py`, `translator_gui.py` |
| Lock Mouse Wheel | `profile_mousewheel_locked` | Prevent the mouse wheel from changing the main profile selection. | `prompt_profiles.py`, `translator_gui.py` |
| Multi API Key Tree Font Size | `multi_api_key_tree_font_size` | * Multi API Key Tree Font Size | `multi_api_key_manager.py` |

#### General > Updates (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Check on Startup | `auto_update_check` | Check for newer Glossarion releases automatically on startup. | `run_env.py`, `translator_gui.py` |

#### General > Library & Tools (15)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Manual Custom Fields | `manual_custom_fields` | * Library & Retranslation: Manual Custom Fields | `glossary_progress_core.py`, `manga_env.py` |
| Manual Editing (Chapters ⋯) | `retranslation_manual_editing` | * Library & Retranslation: Manual Editing (Chapters ⋯) | `progress_core.py`, `sdlxliff_review_core.py` |
| Show Model Info in the Chapter List | `retranslation_show_model_info` | * Library & Retranslation: Show Model Info in the Chapter List | `progress_core.py` |
| Sort by | `epub_library_sort` | Default sort order for books in the Library workspace (date modified, title, or progress). | `epub_library.py` |
| Review Chunk Mode | `review_chunk_mode` | * Review & SDLXLIFF: Review Chunk Mode | `review_dialog.py` |
| Review Chunk Wrap | `review_chunk_wrap` | * Review & SDLXLIFF: Review Chunk Wrap | `review_dialog.py` |
| Review Final Prompt | `review_final_prompt` | * Review & SDLXLIFF: Review Final Prompt | `review_generator.py` |
| Review Spoiler Mode | `review_spoiler_mode` | * Review & SDLXLIFF: Review Spoiler Mode | `review_dialog.py` |
| Review System Prompt | `review_system_prompt` | * Review & SDLXLIFF: Review System Prompt | `review_generator.py` |
| Review Volume Mode | `review_volume_mode` | * Review & SDLXLIFF: Review Volume Mode | `review_dialog.py` |
| SDLXLIFF Reviewer: One-column Layout | `sdlxliff_one_column_layout` | * Review & SDLXLIFF: SDLXLIFF Reviewer: One-column Layout | `sdlxliff_review_core.py` |
| SDLXLIFF Reviewer: One-row Layout | `sdlxliff_one_row_layout` | * Review & SDLXLIFF: SDLXLIFF Reviewer: One-row Layout | `sdlxliff_review_core.py` |
| SDLXLIFF Reviewer: Two-column Layout | `sdlxliff_two_column_layout` | * Review & SDLXLIFF: SDLXLIFF Reviewer: Two-column Layout | `sdlxliff_review_core.py` |
| Async Poll Interval | `async_poll_interval` | Seconds between status checks when polling an Async Batch API job. | `async_api_processor.py`, `async_batch_core.py` |
| Async Wait for Completion | `async_wait_for_completion` | Keep the job running and automatically download results as soon as an Async Batch API job finishes. | `async_api_processor.py`, `async_batch_core.py` |

#### Models & Thinking > Model & Run (13)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Enabled | `enabled` | Master toggle for this feature group. | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Hide Unpolled Models | `model_manager_hide_unpolled_models` | Show only models confirmed by provider catalog polls within the past 7 days. | `multi_api_key_manager.py`, `translator_gui.py` |
| Threading Delay (s) | `thread_submission_delay` | Short delay (in seconds) between launching parallel worker requests to smooth out burst traffic and avoid instant 429 rate limits. | `app.py`, `discord_bot.py` |
| Assistant Profile | `active_assistant_prompt_profile` | Select a profile, or edit its name and save to rename it. | `prompt_profiles.py`, `translator_gui.py` |
| Assistant Prompt Profile Default | `assistant_prompt_profile_default` | * Prompts & Profiles: Assistant Prompt Profile Default | `prompt_profiles.py`, `translator_gui.py` |
| Enable Profile Name Autofill | `profile_name_autofill` | Complete existing profile names as you type in the main profile field. | `prompt_profiles.py`, `translator_gui.py` |
| System Prompt to User | `system_prompt_to_user` | Move the system prompt into the first user message. | `translator_gui.py` |
| Assistant Prompt Profiles (not shown) | `assistant_prompt_profiles` | * Assistant Prompt Profiles | `prompt_profiles.py`, `translator_gui.py` |
| Auto-Mapping (Auto-Fill) | `append_glossary_auto_load` | When Append Glossary is enabled, automatically Auto-Fill glossary mapping based on filename matching. | `glossary_document.py`, `settings_rules.py` |
| Custom Model List (not shown) | `custom_model_list` | * Custom Model List | `model_catalog_core.py`, `multi_api_key_manager.py` |
| Custom Prefix Routes (not shown) | `custom_prefix_routes` | * Custom Prefix Routes; env `CUSTOM_OPENAI_PREFIX_ROUTES` | `custom_endpoint_discovery.py`, `run_env.py` |
| Manual Glossary Map (not shown) | `manual_glossary_map` | * Manual Glossary Map; env `GLOSSARY_MAPPING_SOURCE`, `MANUAL_GLOSSARY` | `headless_owner.py`, `input_preparation.py` |
| Model Manager Removed Models (not shown) | `model_manager_removed_models` | * Model Manager Removed Models | `model_catalog_core.py`, `multi_api_key_manager.py` |

#### Models & Thinking > Streaming (4)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Allow forced-stream batch log (AuthGPT / AuthGrok / AuthGem / AuthCD / AuthZA / Arena / Antigravity / OcAgy) | `allow_authgpt_batch_stream_logs` | AuthGPT (authgpt/), AuthGrok (authgrok/), AuthGem (authgem/), AuthCD (authcd/), AuthZA (authza/), Antigravity (antigravity/), and OcAgy (ocagy/) al... | `async_batch_core.py`, `run_env.py` |
| Allow Streaming Logs During Batch Mode | `allow_batch_stream_logs` | Show streaming token logs even while batch translation is running. | `async_batch_core.py`, `run_env.py` |
| Enable GUI Responsiveness Yield | `enable_gui_yield` | * Response Handling & Retry Logic: Enable GUI Responsiveness Yield; env `ENABLE_GUI_YIELD` | `run_env.py`, `settings_persistence.py` |
| Resume Incomplete EPUB/PDF Chapters from Saved Chunks | `enable_chunk_progress` | EPUB/PDF-only checkpointing for chapters split into multiple API chunks. | `run_env.py`, `other_settings.py` |

#### Models & Thinking > Reasoning (10)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Anthropic: Force Adaptive Thinking | `anthropic_force_adaptive` | Forces adaptive thinking on all Claude models (Opus 4.6 uses adaptive automatically; unsupported older models may error). | `settings_rules.py` |
| AI Thinking Preamble Patterns | `qa_scanner_settings.ai_thinking_preamble_patterns` | * AI Thinking Preamble Patterns; env `QA_AI_THINKING_PREAMBLE_PATTERNS_JSON` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Thinking Preamble Patterns Are Regex | `qa_scanner_settings.ai_thinking_preamble_patterns_are_regex` | * AI Thinking Preamble Patterns Are Regex; env `QA_AI_THINKING_PREAMBLE_PATTERNS_ARE_REGEX` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Thinking Preamble Sample Size | `qa_scanner_settings.ai_thinking_preamble_sample_size` | * AI Thinking Preamble Sample Size; env `QA_AI_THINKING_PREAMBLE_SAMPLE_SIZE` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Detect AI thinking preambles (may produce false positives) | `qa_scanner_settings.check_ai_thinking_preamble` | Optionally flags phrases such as 'I need to verify' near the start of a file. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| DeepSeek: Use Responses API Format | `deepseek_use_responses_api` | Off: /v1/chat/completions with thinking+reasoning_effort. | `run_env.py` |
| Include Model Reasoning Metadata | `enable_thoughts` | Requests reasoning/thought metadata from providers when supported. | `run_env.py`, `settings_rules.py` |
| Lightweight Tasks Thinking Level | `lightweight_thinking_level` | Thinking intensity for lightweight tasks (title, metadata, TOC): 1=Minimal/None, 2=Low, 3=Medium, 4=High, 5=Max. | `extract_glossary_from_epub.py` |
| Skip Thinking for Book Title | `skip_book_title_thinking` | Disables thinking when translating the book title. | `extract_glossary_from_epub.py` |
| Skip Thinking for TOC / Headers | `skip_toc_thinking` | Disables thinking when translating chapter titles / TOC. | `extract_glossary_from_epub.py` |

#### Models & Thinking > Service Tier (12)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| API Preflight | `api_queue` | Preflight requests (0 = none, -1 = match active calls). | `settings_schema.py`, `settings_schema_data.py` |
| Auto-retry Duplicate Content | `retry_duplicate_bodies` | * Response Handling & Retry Logic: Auto-retry Duplicate Content; env `RETRY_DUPLICATE_BODIES` | `settings_schema_data.py` |
| Dispatch Order Timeout (s) | `dispatch_order_timeout` | * Response Handling & Retry Logic: Dispatch Order Timeout (s); env `ORDERED_BATCH_DISPATCH_TIMEOUT` | `run_env.py`, `settings_persistence.py` |
| Enable Parallel Processing | `enable_parallel_extraction` | * Response Handling & Retry Logic: Enable Parallel Processing; env `EXTRACTION_WORKERS` | `glossary_document.py`, `library_core.py` |
| Force Service Tier on Unknown Routes | `force_service_tier_unknown_routes` | Pass the selected service tier to other OpenAI-compatible providers and to NanoGPT/OpenRouter models outside the known OpenAI and Gemini families. | `other_settings.py` |
| Long Decode (Gemini 4) | `gemini_long_decode` | Gemini 4 models write at most 65,536 output tokens per decode hop. | `run_env.py`, `other_settings.py` |
| OpenAI / Gemini / OpenRouter Service Tier | `gemini_service_tier` | Also sends the selected service tier to OpenAI/Gemini models through NanoGPT and OpenRouter.off: do not send service_tier.standard: explicitly requ... | `run_env.py`, `other_settings.py` |
| Preserve Original Text on Failure | `preserve_original_text_on_failure` | When enabled, failed translation responses (timeouts, rate limits, extraction failures, etc.) return the original source text verbatim instead of a... | `TransateKRtoEN.py` |
| Save Blocked/prohibited Responses | `save_prohibited_results` | When enabled, blocked/prohibited/API-error responses are saved and marked as QA failed (PROHIBITED_CONTENT or API_ERROR). | `TransateKRtoEN.py`, `settings_persistence.py` |
| Save Interrupted Chapters | `save_partial_results` | When enabled, chapters interrupted by graceful stop are saved and marked as QA failed (PARTIAL/TRUNCATED) instead of staying pending. | `TransateKRtoEN.py`, `settings_persistence.py` |
| Treat Missing Finish Reason as Prohibited Content | `missing_finish_as_prohibited` | When enabled, responses with no finish_reason are forced to prohibited_content so the prohibited-content fallback path runs. | `settings_persistence.py`, `other_settings.py` |
| Workers | `extraction_workers` | Worker threads. | `glossary_document.py`, `library_core.py` |

#### Models & Thinking > Lightweight Skip (5)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Disable Empty Response = Safety Filter Check | `disable_empty_safety_heuristic` | When enabled, empty API responses will NOT be automatically classified as safety filter blocks (Check #4 heuristic). | `settings_persistence.py`, `other_settings.py` |
| Disable QA Marker Checks (Error-keyword Auto-fail) | `disable_qa_marker_checks` | * Response Handling & Retry Logic: Disable QA Marker Checks (Error-keyword Auto-fail); env `DISABLE_QA_MARKER_CHECKS` | `settings_schema_data.py` |
| Marker Length Limit | `qa_marker_length_limit` | * Response Handling & Retry Logic: Marker Length Limit; env `QA_MARKER_LENGTH_LIMIT` | `settings_schema_data.py` |
| Refusal Pattern Length Limit | `refusal_pattern_length_limit` | * Refusal Pattern Length Limit; env `REFUSAL_PATTERN_LENGTH_LIMIT` | `key_pool_service.py`, `scan_html_folder.py` |
| Unknown Finish as Prohibited | `unknown_finish_as_prohibited` | * Unknown Finish as Prohibited | `settings_persistence.py`, `other_settings.py` |

#### Extraction & Parsing > Engine & Filtering (38)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto-fix Strength | `glossary_name_check_autofix_level` | Which findings Auto-fix replaces (and the review pre-checks). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Chapter Number Offset | `chapter_number_offset` | * Chapter Extraction Settings: Chapter Number Offset; env `CHAPTER_NUMBER_OFFSET` | `other_settings.py` |
| Chapters Checked at Once | `glossary_name_check_workers` | How many chapters the named-entity model (NER) checks at the same time in the QA scan and the glossary name review, up to this device's cores (they... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Convert <br> Tags to <p> Paragraphs | `convert_br_to_paragraphs` | When enabled, &lt;p&gt;First&lt;br/&gt;Second&lt;/p&gt; becomes &lt;p&gt;First&lt;/p&gt;&lt;p&gt;Second&lt;/p&gt;. | `async_batch_core.py`, `run_env.py` |
| Custom Entry Types | `custom_entry_types` | * Custom Entry Types; env `GLOSSARY_CUSTOM_ENTRY_TYPES` | `async_batch_core.py`, `glossary_document.py` |
| Disable 0-based Chapter Detection | `disable_zero_detection` | * Chapter Extraction Settings: Disable 0-based Chapter Detection; env `DISABLE_ZERO_DETECTION` | `settings_schema_data.py` |
| Disable API Safety Filters (Gemini, Groq, Fireworks, etc.) | `disable_gemini_safety` | * Chapter Extraction Settings: Disable API Safety Filters (Gemini, Groq, Fireworks, etc.); env `DISABLE_GEMINI_SAFETY` | `app.py`, `async_batch_core.py` |
| Disable Compression for OpenRouter (Accept-Encoding) | `openrouter_accept_identity` | * Chapter Extraction Settings: Disable Compression for OpenRouter (Accept-Encoding); env `OPENROUTER_ACCEPT_IDENTITY` | `run_env.py`, `settings_persistence.py` |
| Enable Decimal Chapter Detection (EPUBs) | `enable_decimal_chapters` | * Processing Options: Enable Decimal Chapter Detection (EPUBs); env `ENABLE_DECIMAL_CHAPTERS` | `settings_schema_data.py` |
| Enable Single Line Break | `enhanced_single_line_break` | Use single newlines instead of double when converting with html2text. | `Chapter_Extractor.py`, `other_settings.py` |
| Enhanced Filtering | `enhanced_filtering` | * Enhanced Filtering; env `ENHANCED_FILTERING` | `Chapter_Extractor.py`, `TransateKRtoEN.py` |
| Escape Markdown Specials (Escape_snob) | `html2text_escape_snob` | When on, html2text escapes Markdown specials like (), [], * Enable to avoid accidental formatting; disable for plainer text output. | `Chapter_Extractor.py`, `run_env.py` |
| Extraction Mode | `extraction_mode` | * Extraction Mode; env `EXTRACTION_MODE`, `FILE_FILTERING_LEVEL` | `Chapter_Extractor.py`, `TransateKRtoEN.py` |
| File Filtering Level | `file_filtering_level` | * File Filtering Level; env `ENHANCED_FILTERING`, `EXTRACTION_MODE` | `app.py` |
| Fix Empty Attr Tags Bs | `fix_empty_attr_tags_bs` | * Fix Empty Attr Tags Bs | `other_settings.py` |
| Fix Empty Attribute Tags (Extraction) - LLM Token Fix | `fix_empty_attr_tags_extract` | * Processing Options: Fix Empty Attribute Tags (Extraction) - LLM Token Fix | `Chapter_Extractor.py`, `other_settings.py` |
| Fix Stray p&gt; Text (BeautifulSoup) - Gemma Token Fix by TK | `fix_stray_p_gt_bs` | * Chapter Extraction Settings: Fix Stray p&gt; Text (BeautifulSoup) - Gemma Token Fix by TK; env `FIX_STRAY_P_GT_BS` | `Chapter_Extractor.py`, `async_batch_core.py` |
| Force BeautifulSoup for DeepL / Google Translate / Google Free | `force_bs_for_traditional` | * Chapter Extraction Settings: Force BeautifulSoup for DeepL / Google Translate / Google Free; env `FORCE_BS_FOR_TRADITIONAL` | `Chapter_Extractor.py`, `app.py` |
| Gemini Safety Category Thresholds | `gemini_safety_category_thresholds` | Gemini threshold for 12 (12). | `run_env.py`, `other_settings.py` |
| Gemini Safety Threshold | `gemini_safety_threshold` | * Chapter Extraction Settings: Gemini Safety Threshold; env `GEMINI_SAFETY_THRESHOLD` | `run_env.py`, `other_settings.py` |
| Glossary Name Check After Translation (Experimental) | `glossary_name_check` | After each chapter, finds glossary names the model spelled differently (e.g. | `glossary_name_check.py`, `other_settings.py` |
| Glossary Name Check Mode | `glossary_name_check_mode` | Auto-fix replaces one close spelling of a character name; Review first only logs what it finds. | `other_settings.py` |
| Include Subfolders | `deep_scan` | * Include Subfolders | `owner_state.py`, `settings_schema_data.py` |
| Name Check Minimum Raw Entry Length | `glossary_name_check_min_chars` | Glossary names shorter than this are not checked (default 2: a 1-character raw name such as 강 also occurs inside ordinary words; 0 = every length). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Names Keep Their Numbers | `glossary_name_check_match_numbers` | A spelling with another number, or none, is never taken for a glossary name ('Demon Kings' is not '72 Demon Kings'), and a name whose number is glu... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| NER Plural Exclusion | `glossary_name_check_plural_exclusion` | A glossary name in its plural (or singular) is the same name, word by word: 'Heroes of the Sword' for 'Hero of the Sword', 'Beastmen' for 'Beastman... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| NER Tense Exclusion (Not Recommended) | `glossary_name_check_tense_exclusion` | Not recommended: a glossary name in another verb form is the same name ('Fallen Angel' / 'Falling Angel', and 'will' + verb inside a title). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Never Consider in Between Files as Special | `never_consider_in_between_files_as_special` | For EPUB glossary extraction and parallel EPUB pairing, apply special-file keywords only to files before the first non-special document or after th... | `epub_special_files.py`, `interactive_images_progress_core.py` |
| Preferred OpenRouter Provider | `openrouter_preferred_provider` | * Chapter Extraction Settings: Preferred OpenRouter Provider; env `OPENROUTER_PREFERRED_PROVIDER` | `run_env.py`, `settings_persistence.py` |
| Preserve Markdown Structure | `enhanced_preserve_structure` | Keeps markdown-style elements (headers, bold, lists) when using html2text so the model retains formatting cues. | `Chapter_Extractor.py`, `app.py` |
| Remove excessive empty p and br tags (all models) | `remove_excessive_empty_tags_all_models` | Chapter text sent to the model keeps at most 2 line breaks for each run of empty paragraphs / tags (empty tags are removed). | `async_batch_core.py`, `other_settings.py` |
| Remove excessive empty p and br tags (On-device) | `remove_excessive_empty_tags_on_device` | Chapter text sent to the on-device model keeps at most 2 line breaks for each run of empty paragraphs / tags (empty tags are removed). | `settings_schema.py`, `settings_schema_data.py` |
| SKIP Markdown -> HTML Tag Conversion | `skip_markdown_to_html` | Skip the markdown→HTML tag converter. | `other_settings.py` |
| Skip Plural / Tense Exclusion for | `glossary_name_check_inflection_skip_types` | Entry types whose names never count in another plural or verb form: personal names, where 'Luca' is not 'Lucas'. | `glossary_name_check.py`, `run_env.py` |
| Text Extraction Method | `text_extraction_method` | * Text Extraction Method; env `TEXT_EXTRACTION_METHOD`, `USE_HTML2TEXT` | `app.py`, `prompt_profiles.py` |
| Translate All Numbered HTML Files | `translate_all_numbered_html` | Translation-stage special-file override. | `library_core.py`, `progress_core.py` |
| Use Markdown2 Converter (Legacy) | `use_markdown2_converter` | When enabled, uses the markdown2 library for conversion.When disabled, falls back to the standard markdown library. | `other_settings.py` |
| Use Named Entity Recognition Model (NER) | `glossary_name_check_use_ner` | Finds the names in each translated chapter with an English named-entity model (person / place / organization; 104 MB, downloaded on first use). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |

#### Extraction & Parsing > Merging & Special Files (10)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Disable Section Merging | `disable_chapter_merging` | * Chapter Extraction Settings: Disable Section Merging; env `DISABLE_CHAPTER_MERGING` | `Chapter_Extractor.py`, `other_settings.py` |
| Emergency Glossary Compliance | `emergency_glossary_compliance` | Emergency Glossary CompliancePre-edits the source chapter text with the active glossary’s raw → translated replacements before sending it to the tr... | `metadata_batch_translator.py`, `other_settings.py` |
| Emergency Glossary Compliance Custom Types | `emergency_glossary_compliance_custom_types` | * Emergency Glossary Compliance Custom Types; env `EMERGENCY_GLOSSARY_COMPLIANCE_CUSTOM_TYPES` | `glossary_name_check.py`, `metadata_batch_translator.py` |
| Emergency Glossary Compliance Mode | `emergency_glossary_compliance_mode` | * Processing Options: Emergency Glossary Compliance Mode; env `EMERGENCY_GLOSSARY_COMPLIANCE_MODE` | `glossary_name_check.py`, `metadata_batch_translator.py` |
| Emergency Image Restoration | `emergency_image_restore` | * Processing Options: Emergency Image Restoration; env `EMERGENCY_IMAGE_RESTORE` | `translator_gui.py` |
| Emergency Paragraph Restoration | `emergency_paragraph_restore` | * Processing Options: Emergency Paragraph Restoration; env `EMERGENCY_PARAGRAPH_RESTORE` | `settings_schema_data.py` |
| Exact-match keywords (skip only if filename equals one of these) | `special_file_exact` | * Chapter Extraction Settings: Exact-match keywords (skip only if filename equals one of these); env `SPECIAL_FILE_EXACT` | `Chapter_Extractor.py`, `epub_special_files.py` |
| Minimum Raw Entry Length | `emergency_glossary_compliance_min_chars` | * Processing Options: Minimum Raw Entry Length; env `EMERGENCY_GLOSSARY_COMPLIANCE_MIN_CHARS` | `metadata_batch_translator.py`, `other_settings.py` |
| Substring keywords (skip if filename contains any of these) | `special_file_keywords` | * Chapter Extraction Settings: Substring keywords (skip if filename contains any of these); env `SPECIAL_FILE_KEYWORDS` | `Chapter_Extractor.py`, `epub_special_files.py` |
| Translate Special Files (Skip Override) | `translate_special_files` | * Chapter Extraction Settings: Translate Special Files (Skip Override); env `TRANSLATE_SPECIAL_FILES` | `Chapter_Extractor.py`, `epub_special_files.py` |

#### Extraction & Parsing > Token Fixes (2)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Fix Missing Tag Bracket - LLM Token Fix | `fix_missing_tag_bracket` | * Processing Options: Fix Missing Tag Bracket - LLM Token Fix; env `FIX_MISSING_TAG_BRACKET` | `other_settings.py` |
| Number Spacing Tokenization Fix | `number_spacing_token_fix` | * Processing Options: Number Spacing Tokenization Fix; env `NUMBER_SPACING_TOKEN_FIX` | `other_settings.py` |

#### Extraction & Parsing > Images & Vision (32)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Advanced Watermark Removal | `advanced_watermark_removal` | * Image Translation & Vision API: Advanced Watermark Removal; env `ADVANCED_WATERMARK_REMOVAL` | `settings_schema.py`, `settings_schema_data.py` |
| Batch Vision API Requests | `vision_ocr_batch_translation` | * Image Translation & Vision API: Batch Vision API Requests; env `VISION_OCR_BATCH_TRANSLATION` | `async_batch_core.py`, `run_env.py` |
| Custom Image Edit Full Page Output | `custom_image_edit_full_page_output` | * Custom Image Edit Full Page Output | `local_inpainter.py`, `manga_editor_core.py` |
| Custom Image Edit Prompt | `custom_image_edit_prompt` | * Custom Image Edit Prompt | `local_inpainter.py`, `manga_editor_core.py` |
| Custom Image Edit System Prompt | `custom_image_edit_system_prompt` | * Custom Image Edit System Prompt | `local_inpainter.py`, `manga_editor_core.py` |
| Custom Image Edit User Prompt | `custom_image_edit_user_prompt` | * Custom Image Edit User Prompt | `local_inpainter.py`, `manga_editor_core.py` |
| Direct image legacy mode: send tall chunks in one multimodal request (NOT RECOMMENDED) | `single_api_image_chunks` | * Image Translation & Vision API: Direct image legacy mode: send tall chunks in one multimodal request (NOT RECOMMENDED); env `SINGLE_API_IMAGE_CHU... | `settings_schema_data.py` |
| Enable Audio Output Mode | `enable_audio_output_mode` | * Enable Audio Output Mode | `progress_core.py`, `run_env.py` |
| Enable Image Output Mode | `enable_image_output_mode` | * Enable Image Output Mode | `run_env.py`, `settings_rules.py` |
| Enable Refinement Output Mode | `enable_refinement_output_mode` | * Enable Refinement Output Mode | `progress_core.py`, `run_env.py` |
| Enable Video Output Mode | `enable_video_output_mode` | * Enable Video Output Mode | `run_env.py`, `settings_rules.py` |
| Enable Watermark Removal | `enable_watermark_removal` | * Image Translation & Vision API: Enable Watermark Removal; env `ENABLE_WATERMARK_REMOVAL` | `settings_schema_data.py` |
| Fuzzy OCR Chunk Dedupe | `vision_ocr_fuzzy_chunk_dedupe` | * Image Translation & Vision API: Fuzzy OCR Chunk Dedupe; env `VISION_OCR_FUZZY_CHUNK_DEDUPE` | `image_translator.py` |
| GTool Image Scan System Prompt | `gtool_filter_user_prompt` | * GTool Image Scan System Prompt | `other_settings.py` |
| GTool Image Scan User Prompt | `gtool_scan_user_prompt` | * GTool Image Scan User Prompt | `other_settings.py` |
| Hide Labels and Remove OCR Images | `hide_image_translation_label` | * Image Translation & Vision API: Hide Labels and Remove OCR Images; env `HIDE_IMAGE_TRANSLATION_LABEL` | `settings_schema_data.py` |
| Max Image Dimension | `max_image_dimension` | * Max Image Dimension; env `MAX_IMAGE_DIMENSION` | `app.py`, `manga_settings_defaults.py` |
| Max Image Size Mb | `max_image_size_mb` | * Max Image Size Mb; env `MAX_IMAGE_SIZE_MB` | `run_env.py`, `settings_persistence.py` |
| Optimize for OCR (Maintain Text Clarity) | `optimize_for_ocr` | * Advanced Options: Optimize for OCR (Maintain Text Clarity); env `OPTIMIZE_FOR_OCR`, `PRESERVE_ORIGINAL_FORMATOPTIMIZE_FOR_OCR` | `run_env.py`, `settings_persistence.py` |
| Output Resolution | `image_output_resolution` | * Image Translation & Vision API: Output Resolution; env `IMAGE_OUTPUT_RESOLUTION` | `other_settings.py` |
| Preserve Original Image Format | `preserve_original_format` | * Advanced Options: Preserve Original Image Format | `settings_persistence.py`, `other_settings.py` |
| Preserve Transparency (PNG/WebP Only) | `preserve_transparency` | * Advanced Options: Preserve Transparency (PNG/WebP Only); env `PRESERVE_TRANSPARENCY` | `run_env.py`, `settings_persistence.py` |
| Process Long Images (Web Novel Style) | `process_webnovel_images` | * Image Translation & Vision API: Process Long Images (Web Novel Style); env `PROCESS_WEBNOVEL_IMAGES` | `settings_schema_data.py` |
| Progressive Encoding (JPEG) | `progressive_encoding` | * Advanced Options: Progressive Encoding (JPEG); env `PROGRESSIVE_ENCODING` | `run_env.py`, `settings_persistence.py` |
| Save Cleaned Images | `save_cleaned_images` | * Image Translation & Vision API: Save Cleaned Images; env `SAVE_CLEANED_IMAGES` | `settings_schema_data.py` |
| Smart Line-boundary Chunking | `image_smart_chunking` | * Image Translation & Vision API: Smart Line-boundary Chunking; env `IMAGE_SMART_CHUNKING` | `image_translator.py` |
| Target Image Tokens | `target_image_tokens` | * Target Image Tokens; env `TARGET_IMAGE_TOKENS` | `run_env.py`, `settings_persistence.py` |
| Video Duration | `nanogpt_video_duration` | * Image Translation & Vision API: Video Duration; env `NANOGPT_VIDEO_DURATION` | `interactive_images_core.py`, `other_settings.py` |
| Video Resolution | `nanogpt_video_resolution` | * Image Translation & Vision API: Video Resolution; env `NANOGPT_VIDEO_RESOLUTION` | `interactive_images_core.py`, `other_settings.py` |
| Vision OCR Batch Size | `vision_ocr_batch_size` | Parallel Vision API requests for OCR chunks and EPUB/PDF image output. | `async_batch_core.py`, `run_env.py` |
| Vision OCR Source Prepass | `vision_ocr_source_prepass` | * Vision OCR Source Prepass; env `VISION_OCR_SOURCE_PREPASS` | `run_env.py` |
| Webnovel Min Height | `webnovel_min_height` | * Webnovel Min Height; env `WEBNOVEL_MIN_HEIGHT` | `image_translator.py` |

#### Extraction & Parsing > Glossary (85)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Active Glossary Prompt Profiles (not shown) | `active_glossary_prompt_profiles` | * Active Glossary Prompt Profiles | `glossary_document.py` |
| Add Additional Glossary | `add_additional_glossary` | Always include an external glossary file (CSV/JSON/TXT/PDF/MD) alongside the generated glossary when calling the API. | `app.py`, `glossary_name_check.py` |
| Add Minimal Glossary Pass | `glossary_add_minimal_pass` | Run the Minimal extractor first, then merge its entries into the Balanced/Full glossary in the same folder. | `glossary_progress_core.py`, `run_env.py` |
| Additional Glossary Path | `additional_glossary_path` | * Additional Glossary Path; env `ADDITIONAL_GLOSSARY_PATH` | `run_env.py`, `GlossaryManager_GUI.py` |
| Alias-aware Name Matching | `glossary_alias_aware_name_matching` | Uses raw-name containment to identify given-name/full-name aliases. | `run_env.py`, `settings_persistence.py` |
| Auto | `glossary_auto_compression` | Automatically filter the glossary per chapter so only terms appearing in that chapter are injected into the prompt. | `settings_rules.py`, `GlossaryManager_GUI.py` |
| Automatic Backups to Keep | `glossary_max_backups` | Maximum number of glossary history snapshots retained per book before oldest snapshots are pruned. | `glossary_files.py`, `settings_persistence.py` |
| Automatic Glossary Generation | `enable_auto_glossary` | Off: No automatic glossary extraction + enables Auto-Mapping Off (Fuzzy Mapping): Off + enables Auto-Mapping + Fuzzy Auto-Mapping Manual Glossary O... | `app.py`, `discord_bot.py` |
| Bias | `glossary_gender_tracking_bias` | No Bias: suppress a gender variant when it appears at or below the rare-flip percentage. | `glossary_document.py`, `metadata_batch_translator.py` |
| Bias Against Common Words (The, And, Said) | `glossary_bias_common_words` | * Logit Bias: Bias Against Common Words (The, And, Said); env `GLOSSARY_BIAS_COMMON_WORDS` | `run_env.py`, `GlossaryManager_GUI.py` |
| Bias Against Repetitive Phrases | `glossary_bias_repetitive_phrases` | * Logit Bias: Bias Against Repetitive Phrases; env `GLOSSARY_BIAS_REPETITIVE_PHRASES` | `run_env.py`, `GlossaryManager_GUI.py` |
| Bias Strength | `glossary_logit_bias_strength` | * Logit Bias: Bias Strength; env `GLOSSARY_LOGIT_BIAS_STRENGTH` | `run_env.py`, `GlossaryManager_GUI.py` |
| Bypass Min-P Provider Allowlist | `glossary_bypass_min_p_allowlist` | Default Min-P allowlist: local/vLLM OpenAI-compatible endpoints OpenRouter, Fireworks, Chutes, NanoGPT NVIDIA, SambaNova, Opencode, custom OpenAI e... | `run_env.py`, `GlossaryManager_GUI.py` |
| Candidate Count (Gemini) | `glossary_candidate_count` | * Advanced: Candidate Count (Gemini); env `GLOSSARY_CANDIDATE_COUNT` | `run_env.py`, `GlossaryManager_GUI.py` |
| Combine All Languages | `unified_glossary_combine_all_languages` | Put every source language into one glossary_unified.csv instead of one per language. | `app.py`, `async_batch_core.py` |
| Compress Glossary Prompt | `compress_glossary_prompt` | Only send glossary entries that appear in the current source text. | `app.py`, `async_batch_core.py` |
| Compress Glossary Strict Matching Custom Types | `compress_glossary_strict_matching_custom_types` | * Compress Glossary Strict Matching Custom Types; env `COMPRESS_GLOSSARY_STRICT_MATCHING_CUSTOM_TYPES` | `app.py`, `discord_bot.py` |
| Compress Glossary Strict Matching Mode | `compress_glossary_strict_matching_mode` | Control which categories require strict whole-term matching during per-chapter glossary filtering. | `app.py`, `discord_bot.py` |
| Consider Translated Column | `compress_glossary_consider_translated_column` | When ON, glossary compression keeps an entry if either raw_name or translated_name appears in the source text. | `app.py`, `async_batch_core.py` |
| Custom Glossary Fields | `custom_glossary_fields` | * Custom Glossary Fields; env `GLOSSARY_CUSTOM_FIELDS` | `async_batch_core.py`, `discord_bot.py` |
| Custom Stop Sequences | `glossary_custom_stop_sequences` | * Custom Stop Sequences; env `GLOSSARY_CUSTOM_STOP_SEQUENCES` | `run_env.py`, `GlossaryManager_GUI.py` |
| Disable Glossary History | `disable_glossary_history` | When enabled, Extract Glossary will not send previous glossary extraction responses as contextual conversation history. | `run_env.py`, `GlossaryManager_GUI.py` |
| Disable Honorifics Filtering | `glossary_disable_honorifics_filter` | Keep honorific suffixes (-san, -sama, 师兄, etc.) intact instead of stripping them when deduplicating glossary names. | `discord_bot.py`, `glossary_document.py` |
| Dynamic Limit Expansion | `glossary_include_all_characters` | Dynamic Limit Expansion: - Adds one sentence per detected character on top of 'Max sentences'. | `app.py`, `run_env.py` |
| Dynamic Request Splitting | `glossary_enable_chapter_split` | Automatically split large chapters using token/output limits so each glossary request stays under size caps. | `async_batch_core.py`, `run_env.py` |
| Enable Automatic Backups Before Modifications | `glossary_auto_backup` | Save a timestamped snapshot of your glossary before extraction, refinement, or bulk edits. | `glossary_document.py`, `glossary_files.py` |
| Enable Logit Bias (OpenAI Only) | `glossary_logit_bias_enabled` | * Enable Logit Bias (OpenAI Only); env `GLOSSARY_LOGIT_BIAS_ENABLED` | `run_env.py`, `GlossaryManager_GUI.py` |
| Enable Unified Glossary | `enable_unified_glossary` | Merge every book's glossary into one deduplicated glossary_unified.csv per language (Glossary/Unified Glossary/-/) and send it alongside the main g... | `app.py`, `async_batch_core.py` |
| Filter CJK Script Entries | `glossary_cjk_script_filter` | Auto-detect CJK source text and reject entries where: • translated_name still contains CJK characters (untranslated) • raw_name has no CJK characte... | `run_env.py`, `GlossaryManager_GUI.py` |
| Fuzzy Auto-Mapping | `fuzzy_auto_mapping` | When enabled, auto-mapping will match files with similar names (e.g. | `settings_rules.py`, `GlossaryManager_GUI.py` |
| Generate Unified Glossary | `generate_unified_glossary` | Rebuild the unified glossary from every book folder under Glossary/ at the start of the next glossary run, reading the files in parallel (Parallel... | `app.py`, `async_batch_core.py` |
| Glossary Chapter Split Threshold | `glossary_chapter_split_threshold` | * Extraction Settings: Glossary Chapter Split Threshold; env `GLOSSARY_CHAPTER_SPLIT_THRESHOLD` | `app.py`, `discord_bot.py` |
| Glossary Context Window | `glossary_context_window` | * Extraction Settings: Glossary Context Window | `discord_bot.py`, `GlossaryManager_GUI.py` |
| Glossary Duplicate Algorithm | `glossary_duplicate_algorithm` | * Duplicate Detection: Glossary Duplicate Algorithm; env `GLOSSARY_DUPLICATE_ALGORITHM` | `run_env.py`, `settings_persistence.py` |
| Glossary Duplicate Custom Field | `glossary_duplicate_custom_field` | * Glossary Duplicate Custom Field; env `GLOSSARY_DUPLICATE_CUSTOM_FIELD` | `async_batch_core.py`, `discord_bot.py` |
| Glossary Duplicate Key Mode | `glossary_duplicate_key_mode` | * Glossary Duplicate Key Mode; env `GLOSSARY_DUPLICATE_KEY_MODE` | `async_batch_core.py`, `discord_bot.py` |
| Glossary Editor Tree Font Size | `glossary_editor_tree_font_size` | * Glossary Editor Tree Font Size | `GlossaryManager_GUI.py` |
| Glossary Entry Type Filter Mode | `glossary_entry_type_filter_mode` | * Entry Type Configuration: Glossary Entry Type Filter Mode; env `GLOSSARY_ENTRY_TYPE_FILTER_MODE` | `async_batch_core.py`, `run_env.py` |
| Glossary Filter Mode | `glossary_filter_mode` | * Glossary Filter Mode; env `GLOSSARY_FILTER_MODE` | `app.py`, `discord_bot.py` |
| Glossary Format Instructions | `glossary_format_instructions` | * Glossary Format Instructions; env `GLOSSARY_FORMAT_INSTRUCTIONS` | `app.py`, `run_env.py` |
| Glossary History Rolling | `glossary_history_rolling` | * Glossary History Rolling | `GlossaryManager_GUI.py` |
| Glossary Max Names | `glossary_max_names` | * Extraction Settings: Glossary Max Names; env `GLOSSARY_MAX_NAMES` | `app.py`, `discord_bot.py` |
| Glossary Max Sentences | `glossary_max_sentences` | * Extraction Settings: Glossary Max Sentences; env `GLOSSARY_MAX_SENTENCES` | `app.py`, `run_env.py` |
| Glossary Max Text Size | `glossary_max_text_size` | * Extraction Settings: Glossary Max Text Size; env `GLOSSARY_MAX_TEXT_SIZE` | `app.py`, `discord_bot.py` |
| Glossary Max Titles | `glossary_max_titles` | * Extraction Settings: Glossary Max Titles; env `GLOSSARY_MAX_TITLES` | `app.py`, `discord_bot.py` |
| Glossary Min Frequency | `glossary_min_frequency` | * Extraction Settings: Glossary Min Frequency; env `GLOSSARY_MIN_FREQUENCY` | `app.py`, `discord_bot.py` |
| Glossary Partial Ratio Weight | `glossary_partial_ratio_weight` | * Glossary Partial Ratio Weight; env `GLOSSARY_PARTIAL_RATIO_WEIGHT` | `run_env.py`, `settings_persistence.py` |
| Glossary Prompt Profile Defaults (not shown) | `glossary_prompt_profile_defaults` | * Glossary Prompt Profile Defaults | `glossary_document.py` |
| Glossary Request Merging | `glossary_request_merging_enabled` | Merge multiple small glossary requests before sending. | `async_batch_core.py`, `manga_runner.py` |
| Glossary Skip Frequency Check | `glossary_skip_frequency_check` | * Glossary Skip Frequency Check; env `GLOSSARY_SKIP_FREQUENCY_CHECK` | `run_env.py`, `GlossaryManager_GUI.py` |
| Glossary Target Language | `glossary_target_language` | Replaces {target_lang} in the system prompt with the value in the target language dropdown; synced across all target language dropdowns. | `ai_hunter_enhanced.py`, `app.py` |
| Glossary Translation Prompt | `glossary_translation_prompt` | * Glossary Translation Prompt; env `GLOSSARY_TRANSLATION_PROMPT` | `run_env.py`, `settings_persistence.py` |
| Group Affiliation Trim Count | `group_affiliation_trim_count` | * Group Affiliation Trim Count | `translator_gui.py` |
| Ignore Rare Gender Flips | `glossary_gender_noise_threshold` | * Ignore Rare Gender Flips; env `GLOSSARY_GENDER_NOISE_THRESHOLD` | `glossary_document.py`, `metadata_batch_translator.py` |
| Include Description Column | `include_description` | Add a description/context field to each glossary entry. | `discord_bot.py`, `run_env.py` |
| Limit Alias-aware Matching to Gendered Active Types | `glossary_alias_aware_gender_only` | When enabled, alias-aware matching only applies when both compared entries belong to active entry types with a gender field. | `run_env.py`, `settings_persistence.py` |
| Limit Substring Matcher to Gendered Active Types | `glossary_partial_ratio_gender_only` | When enabled, the partial-ratio substring matcher only applies when both compared entries belong to active entry types with a gender field. | `run_env.py`, `settings_persistence.py` |
| Locations Trim Count | `locations_trim_count` | * Locations Trim Count | `translator_gui.py` |
| Log Match Differences | `compress_glossary_shadow_log` | When ON, both the old and the new matcher run and their disagreements are written to logs/glossary_match_shadow/. | `app.py`, `async_batch_core.py` |
| Manual Backups to Keep | `glossary_max_manual_backups` | * Manual Backups to Keep | `glossary_files.py`, `GlossaryManager_GUI.py` |
| Manual Glossary Path | `manual_glossary_path` | * Manual Glossary Path | `async_batch_core.py`, `direct_text_store.py` |
| Manual Glossary Prompt | `manual_glossary_prompt` | * Manual Glossary Prompt; env `GLOSSARY_SYSTEM_PROMPT` | `app.py`, `discord_bot.py` |
| Min-P (Relative Cutoff) | `glossary_min_p` | * Core Parameters: Min-P (Relative Cutoff); env `GLOSSARY_MIN_P` | `run_env.py`, `GlossaryManager_GUI.py` |
| Output Legacy JSON Format | `glossary_output_legacy_json` | * Output Format: Output Legacy JSON Format; env `GLOSSARY_OUTPUT_LEGACY_JSON` | `glossary_progress_core.py`, `manga_env.py` |
| Parallel EPUB Glossary Active Profile | `parallel_epub_glossary_active_profile` | * Parallel EPUB Glossary Active Profile | `parallel_epub_core.py` |
| Parallel EPUB Glossary Profiles (not shown) | `parallel_epub_glossary_profiles` | * Parallel EPUB Glossary Profiles | `parallel_epub_core.py` |
| Parallel EPUB Glossary Wrapper Prompt | `parallel_epub_glossary_wrapper_prompt` | * Parallel EPUB Glossary Wrapper Prompt | `parallel_epub_core.py`, `parallel_epub_glossary.py` |
| Parallel EPUB Pair Selection | `parallel_epub_pair_selection` | * Parallel EPUB Pair Selection | `parallel_epub_core.py`, `translator_gui.py` |
| Precise Term Matching | `compress_glossary_precise_matching` | When ON, glossary compression uses script-aware matching: word boundaries for Latin terms, sub-word boundary checks for short CJK terms, and normal... | `app.py`, `async_batch_core.py` |
| Refer Trim Count | `refer_trim_count` | * Refer Trim Count | `translator_gui.py` |
| Remove Honorifics from Extracted Names | `strip_honorifics` | Remove suffixes from extracted names (e.g., '-nim', '-san'). | `app.py`, `run_env.py` |
| Require 100% Glossary Progress Before Translation | `glossary_require_complete_before_translation` | Start translation only after automatic glossary extraction and any enabled Minimal pass and refinement are complete. | `run_env.py`, `translation_pipeline.py` |
| Save Glossary Backup in Output | `save_glossary_in_output` | Also save duplicate glossary files in the current output/source folder. | `app.py`, `discord_bot.py` |
| Similarity | `fuzzy_auto_mapping_threshold` | * Similarity; env `FUZZY_AUTO_MAPPING_THRESHOLD` | `settings_rules.py`, `GlossaryManager_GUI.py` |
| Skip Glossary Retries for API_ERROR | `glossary_skip_api_error_retries` | When enabled, do not rerun glossary chapters whose only saved failure is API_ERROR. | `run_env.py`, `translation_pipeline.py` |
| Skip Identical Entries (Translated = Raw) | `glossary_skip_identical_entries` | Skip glossary entries where the translated name is identical to the raw name. | `run_env.py`, `GlossaryManager_GUI.py` |
| Skip Title/header-only Chapters | `glossary_skip_title_header_only` | Skip glossary API requests when a chapter's only text is inside the tag, heading tags (-), or both. | `interactive_images_progress_core.py`, `run_env.py` |
| Smart Filtering (Off: Send the Full Text) | `glossary_use_smart_filter` | Bypass all text filtering and send the entire novel to the extractor. | `run_env.py`, `GlossaryManager_GUI.py` |
| Title Trim Count | `title_trim_count` | * Title Trim Count | `translator_gui.py` |
| Top-K (Vocabulary Limit) | `glossary_top_k` | * Core Parameters: Top-K (Vocabulary Limit); env `GLOSSARY_TOP_K` | `run_env.py`, `GlossaryManager_GUI.py` |
| Top-P (Nucleus Sampling) | `glossary_top_p` | * Core Parameters: Top-P (Nucleus Sampling); env `GLOSSARY_TOP_P` | `run_env.py`, `GlossaryManager_GUI.py` |
| Traits Trim Count | `traits_trim_count` | * Traits Trim Count | `translator_gui.py` |
| Unified Glossary Source Language | `unified_glossary_source_language` | * Unified Glossary Source Language; env `UNIFIED_GLOSSARY_SOURCE_LANGUAGE` | `app.py`, `async_batch_core.py` |
| Update Output Files on Save | `update_html_on_save` | When enabled, saving will also replace updated translated names in direct files in the book output folder. | `glossary_document.py`, `GlossaryManager_GUI.py` |
| Use Legacy CSV Format | `glossary_use_legacy_csv` | * Output Format: Use Legacy CSV Format; env `GLOSSARY_USE_LEGACY_CSV` | `app.py`, `glossary_document.py` |

#### Extraction & Parsing > QA Scanner (103)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Additional Characters to Exclude from Detection | `qa_scanner_settings.excluded_characters` | * Foreign Character Detection: Additional Characters to Exclude from Detection | `config_store.py`, `qa_scan_runtime.py` |
| AI Artifact Patterns | `qa_scanner_settings.ai_artifact_patterns` | * AI Artifact Patterns; env `QA_AI_ARTIFACT_PATTERNS_JSON` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Artifact Patterns Are Regex | `qa_scanner_settings.ai_artifact_patterns_are_regex` | * AI Artifact Patterns Are Regex; env `QA_AI_ARTIFACT_PATTERNS_ARE_REGEX` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI image redo prompt (the Fix this image request) | `qa_scanner_settings.ai_image_redo_prompt` | * AI image redo prompt (the Fix this image request) | `prompt_defaults.py` |
| AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes) | `qa_scanner_settings.check_ai_image_review` | * AI Truncation Detector — API Settings: AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes) | `qa_image_review_core.py`, `qa_scan_runtime.py` |
| AI image review picture prompt (one per picture, {pictures}) | `qa_scanner_settings.ai_image_review_picture_prompt` | * AI image review picture prompt (one per picture, {pictures}) | `prompt_defaults.py` |
| AI image review prompt (one request per chapter) | `qa_scanner_settings.ai_image_review_prompt` | * AI image review prompt (one request per chapter) | `prompt_defaults.py` |
| AI Truncation API Key | `qa_scanner_settings.ai_truncation_api_key` | * AI Truncation API Key | `QA_Scanner_GUI.py` |
| AI Truncation Endpoint URL | `qa_scanner_settings.ai_truncation_endpoint_url` | * AI Truncation Endpoint URL | `QA_Scanner_GUI.py` |
| Arabic | `ai_hunter_config.language_detection.languages.arabic` | * Arabic | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Auto Link / Image Tag Repair (changes the chapter files) | `qa_scanner_settings.auto_repair_image_links` | Before a chapter is scanned, repairs its image and link tags when the scan would flag them: an image link that points at a renamed or re-encoded fi... | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Auto-search Output | `qa_auto_search_output` | * Auto-search Output; env `QA_AUTO_SEARCH_OUTPUT` | `run_env.py`, `QA_Scanner_GUI.py` |
| Auto-size Caches Based on Available RAM | `qa_scanner_settings.cache_auto_size` | * Performance Cache Settings: Auto-size Caches Based on Available RAM | `qa_scan_runtime.py`, `settings_persistence.py` |
| Auto: Use Recommended Default Multipliers | `qa_scanner_settings.use_auto_multipliers` | * Word Count Analysis: Auto: Use Recommended Default Multipliers | `QA_Scanner_GUI.py` |
| Automatically Save Report After Scan | `qa_scanner_settings.auto_save_report` | * Report Settings: Automatically Save Report After Scan; env `QA_AUTO_SAVE_REPORT` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Cache Content Hashes | `qa_scanner_settings.cache_content_hashes` | * Cache Content Hashes | `qa_scan_runtime.py` |
| Cache Normalize Text | `qa_scanner_settings.cache_normalize_text` | * Cache Normalize Text | `qa_scan_runtime.py` |
| Cache Semantic Fingerprint | `qa_scanner_settings.cache_semantic_fingerprint` | * Cache Semantic Fingerprint | `qa_scan_runtime.py` |
| Cache Similarity Ratio | `qa_scanner_settings.cache_similarity_ratio` | * Cache Similarity Ratio | `qa_scan_runtime.py` |
| Cache Structural Signature | `qa_scanner_settings.cache_structural_signature` | * Cache Structural Signature | `qa_scan_runtime.py` |
| Cache Translation Artifacts | `qa_scanner_settings.cache_translation_artifacts` | * Cache Translation Artifacts | `qa_scan_runtime.py` |
| Check ?! punctuation mismatches (compares with source file) | `qa_scanner_settings.check_punctuation_mismatch` | * Detection Options: Check ?! punctuation mismatches (compares with source file); env `QA_CHECK_PUNCTUATION_MISMATCH` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check for <body> Tag Consistency | `qa_scanner_settings.check_body_tag` | * Additional Checks: Check for <body> Tag Consistency; env `QA_CHECK_BODY_TAG` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check for AI artifacts ("Sure, here’s…", thinking tags, JSON) | `qa_scanner_settings.check_ai_artifacts` | * Detection Options: Check for AI artifacts ("Sure, here’s…", thinking tags, JSON); env `QA_CHECK_AI_ARTIFACTS` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check for Encoding Issues (�, □, ◇) | `qa_scanner_settings.check_encoding_issues` | * Detection Options: Check for Encoding Issues (�, □, ◇); env `QA_CHECK_ENCODING` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check for Excessive Repetition | `qa_scanner_settings.check_repetition` | * Detection Options: Check for Excessive Repetition; env `QA_CHECK_REPETITION` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check for glossary leakage (raw glossary entries in translation) | `qa_scanner_settings.check_glossary_leakage` | * Detection Options: Check for glossary leakage (raw glossary entries in translation); env `QA_CHECK_GLOSSARY_LEAKAGE` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check for Invalid Tag Nesting | `qa_scanner_settings.check_invalid_nesting` | * Additional Checks: Check for Invalid Tag Nesting; env `QA_CHECK_INVALID_NESTING` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check for Missing Tag Brackets (<p"Hello"</p>) | `qa_scanner_settings.check_missing_tag_bracket` | * Additional Checks: Check for Missing Tag Brackets (<p"Hello"</p>); env `QA_CHECK_MISSING_TAG_BRACKET` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check for potential truncation (last sentence missing ending punctuation) | `qa_scanner_settings.check_potential_truncation` | * Detection Options: Check for potential truncation (last sentence missing ending punctuation); env `QA_CHECK_POTENTIAL_TRUNCATION` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check for Translation Artifacts (MTL Notes, Watermarks) | `qa_scanner_settings.check_translation_artifacts` | * Detection Options: Check for Translation Artifacts (MTL Notes, Watermarks); env `QA_CHECK_ARTIFACTS` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check Glossary Names with NER (Experimental) | `qa_scanner_settings.check_glossary_names` | Flags chapters where a glossary name from the source chapter was translated with a different spelling (e.g. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check HTML Structure and Tag Consistency | `qa_scanner_settings.check_missing_html_tag` | * Additional Checks: Check HTML Structure and Tag Consistency; env `QA_CHECK_MISSING_HTML_TAG` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check link targets (links lost or changed from the source) | `qa_scanner_settings.check_link_targets` | Flags a chapter whose links differ from its source chapter: a link that is missing, or one whose address changed or was added. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Check quotation mark mismatches (compares with source file) | `qa_scanner_settings.check_quotation_mismatch` | Compares quotation marks across all visible source and translated text; HTML attributes and non-visible tags are ignored. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check source resources (images, links, tables, and graphics) | `qa_scanner_settings.check_missing_images` | Compares each translated chapter with its matched source chapter. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Chinese | `ai_hunter_config.language_detection.languages.chinese` | * Chinese | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Counting Mode | `qa_scanner_settings.counting_mode` | * Word Count Analysis: Counting Mode; env `QA_EXACT_CHAR_COUNT`, `QA_USE_WORD_COUNT` | `qa_scan_runtime.py`, `QA_Scanner_GUI.py` |
| Cross-reference Word Counts with Original Source File | `qa_scanner_settings.check_word_count_ratio` | * Word Count Analysis: Cross-reference Word Counts with Original Source File; env `QA_CHECK_WORD_COUNT_RATIO` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Custom Output Suffixes | `qa_scanner_settings.custom_output_suffixes` | * Custom Output Suffixes | `qa_scan_runtime.py`, `QA_Scanner_GUI.py` |
| Danish | `ai_hunter_config.language_detection.languages.danish` | * Danish | `ai_hunter_enhanced.py` |
| Detect chapters where all text is inside a single <h1>-<h6> tag | `qa_scanner_settings.check_all_text_in_header` | * Additional Checks: Detect chapters where all text is inside a single <h1>-<h6> tag; env `QA_CHECK_ALL_TEXT_IN_HEADER` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Detect invalid/custom HTML tags missing or invisible in translation | `qa_scanner_settings.check_invalid_tag_mismatch` | * Additional Checks: Detect invalid/custom HTML tags missing or invisible in translation; env `QA_CHECK_INVALID_TAG_MISMATCH` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Detect Unexpected Extra Headers (H1-h6 Tags) | `qa_scanner_settings.check_multiple_headers` | Compares the translated file's header count with its matched source. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Disable Temperature Change | `ai_hunter_config.disable_temperature_change` | * Disable Temperature Change | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Dutch | `ai_hunter_config.language_detection.languages.dutch` | * Dutch | `ai_hunter_enhanced.py` |
| Emoticon Patterns | `qa_scanner_settings.emoticon_patterns` | * Emoticon Patterns; env `QA_EMOTICON_PATTERNS_JSON` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Emoticon Patterns Are Regex | `qa_scanner_settings.emoticon_patterns_are_regex` | * Emoticon Patterns Are Regex; env `QA_EMOTICON_PATTERNS_ARE_REGEX` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Enable Performance Cache (Speeds Up Duplicate Detection) | `qa_scanner_settings.cache_enabled` | * Performance Cache Settings: Enable Performance Cache (Speeds Up Duplicate Detection); env `QA_CACHE_ENABLED` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| English | `ai_hunter_config.language_detection.languages.english` | * English | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Exclude ruby annotation tags (ruby / rb / rt) from foreign character detection | `qa_scanner_settings.exclude_ruby_tags` | Ignore text inside ruby, rb, rt, rp and rtc tags when counting foreign characters. | `TransateKRtoEN.py`, `run_env.py` |
| Finnish | `ai_hunter_config.language_detection.languages.finnish` | * Finnish | `ai_hunter_enhanced.py` |
| Flag excess punctuation (more ? or ! than source) | `qa_scanner_settings.flag_excess_punctuation` | * Detection Options: Flag excess punctuation (more ? or ! than source); env `QA_FLAG_EXCESS_PUNCTUATION` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Flag If Excess > | `qa_scanner_settings.excess_punctuation_threshold` | * Detection Options: Flag If Excess >; env `QA_EXCESS_PUNCTUATION_THRESHOLD` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Flag If Lost > | `qa_scanner_settings.punctuation_loss_threshold` | * Detection Options: Flag If Lost >; env `QA_PUNCTUATION_LOSS_THRESHOLD` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Flags HTML Files Missing Header Tags (H1-h6) | `qa_scanner_settings.check_missing_header_tags` | * Additional Checks: Flags HTML Files Missing Header Tags (H1-h6); env `QA_CHECK_MISSING_HEADER_TAGS` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| French | `ai_hunter_config.language_detection.languages.french` | * French | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| German | `ai_hunter_config.language_detection.languages.german` | * German | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Hindi | `ai_hunter_config.language_detection.languages.hindi` | * Hindi | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Ignore excess quotation marks (only flag missing marks) | `qa_scanner_settings.ignore_excess_quotation_marks` | Only reports quotation-count differences when the translated output contains fewer quotation marks than the source. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Italian | `ai_hunter_config.language_detection.languages.italian` | * Italian | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Japanese | `ai_hunter_config.language_detection.languages.japanese` | * Japanese | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Korean | `ai_hunter_config.language_detection.languages.korean` | * Korean | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Language Detection Enabled | `ai_hunter_config.language_detection.enabled` | * Language Detection Enabled | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Max Ratio (Normalized) | `qa_scanner_settings.word_count_max_ratio` | * Report Settings: Max Ratio (Normalized) | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| Maximum Surplus Tags Allowed (0-1) | `qa_scanner_settings.sdlxliff_tag_surplus_tolerance` | Allows this percentage of extra output p and h1-h6 tags relative to the source. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Min Ratio (Normalized) | `qa_scanner_settings.word_count_min_ratio` | * Report Settings: Min Ratio (Normalized) | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| Minimum File Length (Characters) | `qa_scanner_settings.min_file_length` | * File Processing: Minimum File Length (Characters); env `QA_MIN_FILE_LENGTH` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Minimum source tags retained (0-1, 1 = strict) | `qa_scanner_settings.sdlxliff_tag_retention_threshold` | Allows this percentage of extra output p and h1-h6 tags relative to the source. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Minimum Text Length for Spacing Check (Characters) | `qa_scanner_settings.min_text_length_for_spacing` | * File Processing: Minimum Text Length for Spacing Check (Characters) | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| Multi-dialogue Mode (Ignore Adjacent Missing Endings) | `qa_scanner_settings.ignore_consecutive_missing_quotations` | Suppresses missing-ending warnings when they occur in two or more consecutive paragraphs (pN, pN+1, ...). | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Norwegian | `ai_hunter_config.language_detection.languages.norwegian` | * Norwegian | `ai_hunter_enhanced.py` |
| Only Check for Incomplete Quotations | `qa_scanner_settings.only_check_incomplete_quotations` | Only flags paragraphs with an unmatched ending quotation and skips the source/output quotation-count comparison. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Polish | `ai_hunter_config.language_detection.languages.polish` | * Polish | `ai_hunter_enhanced.py` |
| Portuguese | `ai_hunter_config.language_detection.languages.portuguese` | * Portuguese | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| QA Text File Mode | `qa_text_file_mode` | * QA Text File Mode | `QA_Scanner_GUI.py` |
| Redo failed pictures once (the Fix this image request) | `qa_scanner_settings.ai_image_review_redo` | * AI Truncation Detector — API Settings: Redo failed pictures once (the Fix this image request) | `qa_image_review_core.py`, `qa_scan_runtime.py` |
| Report Format | `qa_scanner_settings.report_format` | * Report Format; env `QA_REPORT_FORMAT` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Retry Attempts | `ai_hunter_config.retry_attempts` | * Retry Attempts | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Russian | `ai_hunter_config.language_detection.languages.russian` | * Russian | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| SDLXLIFF Min Source Paragraph Tags | `qa_scanner_settings.sdlxliff_min_source_paragraph_tags` | Skips this SDLXLIFF tag-count check when the source file contains fewer non-empty and text-unit tags than this value. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Show Cache Hit/miss Statistics After Scan | `qa_scanner_settings.cache_show_stats` | * Performance Cache Settings: Show Cache Hit/miss Statistics After Scan | `qa_scan_runtime.py`, `settings_persistence.py` |
| Silent truncation detection (compares tail paragraphs via back-translation + embeddings) | `qa_scanner_settings.check_silent_truncation` | * Additional Checks: Silent truncation detection (compares tail paragraphs via back-translation + embeddings); env `QA_CHECK_SILENT_TRUNCATION` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Skip Stylistic Quotes and Possessive Apostrophes | `qa_scanner_settings.skip_stylistic_single_quotes` | Excludes balanced straight pairs such as 'Naught' and "honey", plus trailing possessive apostrophes such as Girls', protagonists', and ladies’, fro... | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Source Language (For Word-count Multiplier) | `qa_scanner_settings.source_language` | * Foreign Character Detection: Source Language (For Word-count Multiplier); env `QA_SOURCE_LANGUAGE` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Spanish | `ai_hunter_config.language_detection.languages.spanish` | * Spanish | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Swedish | `ai_hunter_config.language_detection.languages.swedish` | * Swedish | `ai_hunter_enhanced.py` |
| Target Language | `ai_hunter_config.language_detection.target_language` | * Target Language | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Target Language | `qa_scanner_settings.target_language` | * Foreign Character Detection: Target Language; env `QA_TARGET_LANGUAGE` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Thai | `ai_hunter_config.language_detection.languages.thai` | * Thai | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Threshold Characters | `ai_hunter_config.language_detection.threshold_characters` | * Threshold Characters | `ai_hunter_enhanced.py` |
| Treat square brackets [ ] as quotation marks | `qa_scanner_settings.include_square_brackets_as_quotations` | Includes [ and ] in source/output quotation totals and flags an unmatched [ as an incomplete quotation. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Truncation Borderline Score | `qa_scanner_settings.truncation_borderline_score` | * Truncation Borderline Score | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Truncation Cheap Threshold | `qa_scanner_settings.truncation_cheap_threshold` | Fast heuristic threshold used during Quick Scan to spot obvious truncated chapters. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Truncation Embed Threshold | `qa_scanner_settings.truncation_embed_threshold` | Semantic similarity threshold used by AI Hunter to flag truncated or incomplete chapters. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Truncation Length Threshold | `qa_scanner_settings.truncation_length_threshold` | Minimum percentage drop in translated length compared to source before QA flags a chapter as potentially truncated. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Turkish | `ai_hunter_config.language_detection.languages.turkish` | * Turkish | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Use SDLXLIFF subfolder for source -> output h1/p tag checks | `qa_scanner_settings.check_missing_beautifulsoup_tags` | Compares source and output p and h1-h6 tag counts from matching SDLXLIFF sidecars. | `qa_scan_runtime.py`, `run_env.py` |
| Use threads instead of processes (faster cold start, good for dev mode) | `qa_scanner_settings.use_thread_executor` | * Performance Cache Settings: Use threads instead of processes (faster cold start, good for dev mode); env `QA_USE_THREAD_EXECUTOR` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Vietnamese | `ai_hunter_config.language_detection.languages.vietnamese` | * Vietnamese | `ai_hunter_enhanced.py` |
| Warn when source and folder names don't match | `qa_scanner_settings.warn_name_mismatch` | Warn when the source EPUB filename and output folder name do not match. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Whitelist Emoticon Patterns | `qa_scanner_settings.whitelist_emoticon_patterns` | Ignore complete, listed emoticon patterns during foreign-character detection. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Word-count Multipliers (Per Language) | `qa_scanner_settings.word_count_multipliers` | Allows this percentage of extra output p and h1-h6 tags relative to the source. | `qa_scan_runtime.py`, `scan_html_folder.py` |

#### Extraction & Parsing > Manga (11)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Enable Experimental Editing Tools (Brush, Eraser) | `experimental_translate_all` | * Advanced: Enable Experimental Editing Tools (Brush, Eraser) | `manga_env.py`, `manga_image_preview.py` |
| Font Size Mode | `manga_settings.rendering.font_size_mode` | * Font Size Mode | `app.py`, `manga_settings_dialog.py` |
| Manga Custom Image Edit Model Path | `manga_custom_image_edit_model_path` | * Manga Custom Image Edit Model Path | `translator_gui.py` |
| Manga Custom-image-edit Model Path | `manga_custom-image-edit_model_path` | * Manga Custom-image-edit Model Path | `manga_env.py`, `manga_integration.py` |
| Manga Disable Inpaint Performance Mode | `manga_disable_inpaint_performance_mode` | * Manga Disable Inpaint Performance Mode | `local_inpainter.py`, `manga_editor_core.py` |
| Manga Inpaint Quality | `manga_inpaint_quality` | * Manga Inpaint Quality; env `MANGA_INPAINT_QUALITY` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Local Inpaint Model | `manga_local_inpaint_model` | * Manga Local Inpaint Model | `ImageRenderer.py`, `manga_editor_core.py` |
| Qwen2-VL Model Size | `qwen2vl_model_size` | * Qwen2-VL Model Size; env `MANGA_QWEN2VL_MODEL_SIZE` | `manga_env.py`, `manga_integration.py` |
| RapidOCR Detection Mode | `rapidocr_detection_mode` | * RapidOCR Detection Mode; env `MANGA_RAPIDOCR_DETECTION_MODE` | `manga_env.py`, `manga_settings_defaults.py` |
| RapidOCR Reading Model | `rapidocr_language` | Japanese / Chinese: PP-OCRv6 manga models (vertical and horizontal text, 23 MB download). | `manga_env.py`, `manga_integration.py` |
| RapidOCR Use Recognition | `rapidocr_use_recognition` | * RapidOCR Use Recognition; env `MANGA_RAPIDOCR_USE_RECOGNITION` | `manga_env.py`, `manga_settings_defaults.py` |

#### Context & Memory > Rolling Summary (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Context Window Size | `context_window_size` | How many previous chapters are kept in contextual history when Contextual Translation is enabled. | `run_env.py` |

#### Context & Memory > Compression & Resume (8)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Disable Input Token Limit | `token_limit_disabled` | Ignore the Input Token Limit below and rely on Manual Chunk Size and Max Output Tokens instead. | `app.py`, `async_batch_core.py` |
| Input Token Limit | `token_limit` | Hard cap on total input tokens sent per request (system prompt + glossary + context + chapter) when Disable Input Token Limit is off. | `app.py`, `async_batch_core.py` |
| Auto-retry Silent Truncation (Char-ratio) | `char_ratio_truncation_enabled` | Auto-retry logic for clear cases of truncation that the API does not report. | `other_settings.py` |
| Char-ratio Retry Attempts | `char_ratio_truncation_attempts` | How many times to retry a chapter if its translated length looks suspiciously short compared to the source. | `other_settings.py` |
| Forced Truncation Seconds | `forced_truncation_seconds` | How many consecutive seconds a streamed response may repeat the same text before Forced Truncation aborts and retries the call. | `other_settings.py` |
| Mark Glossary Forced Truncation as Complete | `mark_glossary_forced_truncation_complete` | A glossary request stopped by Forced Truncation counts as finished: its chapter is marked complete with the entries it has, instead of truncated, s... | `other_settings.py` |
| Skip check if output is less than N Characters | `char_ratio_min_output_chars` | Skip the character-ratio truncation check for very short chapters whose output is below this character count (avoids false alarms on brief interlud... | `other_settings.py` |
| Trigger Below (%) | `char_ratio_truncation_percent` | Trigger a silent-truncation retry when translated output length drops below this percentage of the expected length. | `other_settings.py` |

#### Metadata & TOC > Book Metadata (9)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Download Remote Image URLs | `download_remote_image_urls` | Download HTTP/HTTPS image URLs referenced by EPUB chapters and convert them to local PNG resources before image rename/mapping. | `Chapter_Extractor.py`, `run_env.py` |
| Language to Use (Always Specify) | `forced_source_lang` | * Language to Use (Always Specify); env `FORCED_SOURCE_LANG` | `TransateKRtoEN.py`, `metadata_batch_translator.py` |
| Metadata Batch Prompt | `metadata_batch_prompt` | * Metadata Batch Prompt; env `METADATA_BATCH_PROMPT` | `TransateKRtoEN.py`, `metadata_batch_translator.py` |
| Metadata Field Prompts | `metadata_field_prompts` | * Metadata Field Prompts; env `METADATA_FIELD_PROMPTS` | `TransateKRtoEN.py`, `metadata_batch_translator.py` |
| Metadata Translation Mode | `metadata_translation_mode` | * Metadata Translation Mode; env `METADATA_TRANSLATION_MODE` | `epub_converter.py`, `metadata_batch_translator.py` |
| Remote Image Download Interval | `remote_image_download_interval` | Minimum global delay between consecutive HTTP/HTTPS request starts. | `run_env.py`, `settings_persistence.py` |
| Remote Image Download Workers | `remote_image_download_workers` | Maximum number of remote image transfers that may be in flight. | `run_env.py`, `settings_persistence.py` |
| Source Language in Prompts | `lang_prompt_behavior` | * Source Language in Prompts; env `LANG_PROMPT_BEHAVIOR` | `TransateKRtoEN.py`, `metadata_batch_translator.py` |
| Use Sorted Fallback | `use_sorted_fallback` | If standalone OPF-based matching fails, fall back to sorted index matching. | `translation_pipeline.py` |

#### Metadata & TOC > Table of Contents (5)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Deduplicate Using Translated Titles | `deduplicate_toc_use_translated` | When Deduplicate TOC is enabled, use translated titles for exact-match deduplication instead of the raw source entries. | `other_settings.py` |
| Skip Duplicate Translation | `skip_duplicate_toc_translation` | When toc.ncx translation is enabled, identical source labels are translated once and duplicates reuse the first translation. | `run_env.py`, `other_settings.py` |
| Skip Non-Spine Special Files in EPUB | `skip_non_spine_special_files` | Restores the legacy compiler filter. | `other_settings.py` |
| Spine Order | `use_spine_order` | When enabled, the chapter range uses the exact EPUB spine (reading order) instead of chapter numbers extracted from filenames. | `headless_owner.py`, `run_env.py` |
| Use TOC Fallback Titles (Legacy) | `use_p_tag_toc_fallback` | When enabled, the TOC may fall back to the first tag and generic Chapter N titles if no header tags are present. | `run_env.py`, `other_settings.py` |

#### Metadata & TOC > Chapter Headers (16)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Allow AI-created Markdown Headers | `allow_ai_markdown_headers` | Allow Markdown headings returned by the AI to become HTML heading tags, even when those headings did not come from source h1-h6 tags. | `translation_pipeline.py`, `other_settings.py` |
| Auto-inject book title (loaded glossaries only, bypasses dedup) | `auto_inject_book_title` | When loading an existing glossary file, inject the book title row after load (not part of dedup). | `run_env.py`, `other_settings.py` |
| Book Title Prompt | `book_title_prompt` | * Book Title Prompt; env `BOOK_TITLE_PROMPT` | `async_batch_core.py`, `image_job.py` |
| Book Title System Prompt | `book_title_system_prompt` | * Book Title System Prompt; env `BOOK_TITLE_SYSTEM_PROMPT` | `async_batch_core.py`, `image_job.py` |
| Ignore Header | `ignore_header` | Skip translating visible header tags (h1/h2/h3) inside chapters. | `Chapter_Extractor.py`, `translation_pipeline.py` |
| Image Only Title Tag System Prompt | `image_only_title_tag_system_prompt` | * Dedicated System Prompt: Image Only Title Tag System Prompt; env `IMAGE_ONLY_TITLE_TAG_SYSTEM_PROMPT` | `app.py`, `run_env.py` |
| Include book title at top of glossary (during generation) | `include_book_title_glossary` | Adds the book title row while generating the glossary (before deduplication). | `other_settings.py` |
| Remove Duplicate H1-H6+P Pairs | `remove_duplicate_h1_p` | Remove paragraph tags that follow or precede H1-H6 tags with identical text. | `Chapter_Extractor.py`, `run_env.py` |
| Skip .TXT Book Title Translation | `skip_txt_title_translation` | When enabled, book title translation is skipped for .txt files. | `other_settings.py` |
| Skip Image Title Translation (Use Original Filename) | `skip_image_title_translation` | When enabled, image title/filename translation is skipped. | `image_job.py`, `other_settings.py` |
| Skip Title Tag Translation | `skip_title_tag_translation` | When enabled, HTML/XHTML tags are preserved without translation. | `Chapter_Extractor.py`, `app.py` |
| Synthetic Merge Headers | `synthetic_merge_headers` | Automatically merge split header fragments into clean chapter headings when compiling EPUBs. | `owner_state.py`, `settings_schema_data.py` |
| Translate Book Title / Metadata | `translate_book_title` | Translate the book title and selected metadata fields using your current model/profile. | `app.py`, `progress_core.py` |
| Update Headers in HTML Files | `update_html_headers` | Write translated headers back into the HTML chapters. | `epub_converter.py` |
| Use Header as Output | `use_header_as_output` | Name compiled output chapters using their translated header titles. | `settings_persistence.py`, `other_settings.py` |
| Use Title Tag | `use_title` | When enabled, HTML/XHTML tags are preserved without translation. | `Chapter_Extractor.py`, `other_settings.py` |

#### EPUB & PDF Output > EPUB Build (2)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Retain Source Extension (No 'response_' Prefix) | `retain_source_extension` | Keep the original chapter filename/extension instead of adding 'response_' and replacing the extension with '.html'. | `TransateKRtoEN.py`, `app.py` |
| Show Special Files in Book Details | `epub_details_show_special_files` | * Show Special Files in Book Details | `epub_library.py`, `library_core.py` |

#### EPUB & PDF Output > Styling & Fonts (8)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Reader Font Size | `epub_reader_font_size` | * Reader Font Size | `epub_library.py` |
| Reader Layout | `epub_reader_layout` | * Reader Layout | `epub_library.py` |
| Reader Line Spacing | `epub_reader_line_spacing` | * Reader Line Spacing | `epub_library.py` |
| Reader Theme | `epub_reader_theme` | * Reader Theme | `epub_library.py` |
| TOC Entries per Batch | `toc_ncx_per_batch` | Number of EPUB TOC/NCX entries translated per batch (-1 auto-batches). | `owner_state.py`, `settings_schema_data.py` |
| Translate TOC / PDF Bookmarks | `translate_toc_ncx` | For EPUB, translate the source toc.ncx/navigation labels. | `epub_converter.py`, `translation_artifacts.py` |
| Use & Translate TOC / PDF Bookmarks | `use_toc_ncx` | For EPUB, translate the source toc.ncx/navigation labels. | `epub_converter.py`, `run_env.py` |
| Use the Book's Own Table of Contents | `epub_reader_native_toc` | * Use the Book's Own Table of Contents | `epub_library.py` |

#### EPUB & PDF Output > PDF Export (7)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Async Page Threshold | `pdf_async_page_threshold` | * Chapter Extraction Settings: Async Page Threshold; env `PDF_ASYNC_PAGE_THRESHOLD` | `other_settings.py` |
| Extraction Workers | `pdf_extraction_workers` | Number of parallel PDF page-range workers. | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Fast Rendering | `pdf_fast_rendering` | Converts images to faster-decoding formats before PDF rendering. | `run_env.py`, `other_settings.py` |
| PDF Render Mode | `pdf_render_mode` | * Chapter Extraction Settings: PDF Render Mode; env `PDF_RENDER_MODE` | `epub_library.py`, `txt_processor.py` |
| Render Batch Size | `pdf_render_batch_size` | Number of chapters rendered per batch during PDF generation. | `run_env.py`, `other_settings.py` |
| Skip .PDF Book Title Translation | `skip_pdf_title_translation` | When enabled, the source PDF filename/title is kept unchanged. | `progress_core.py`, `other_settings.py` |
| Use Rapid Workspace Compiler | `pdf_use_rapid_workspace_compiler` | Uses the rapid workspace compiler for generated PDF output (default). | `run_env.py`, `other_settings.py` |

#### EPUB & PDF Output > Compression (10)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto-compress to Fit Token Limits | `auto_compress_enabled` | Automatically resize or re-encode oversized images when needed to stay within Vision-LLM payload limits. | `discord_bot.py`, `run_env.py` |
| Enable Image Compression | `enable_image_compression` | Compresses images and converts them to .webp for smaller file size. | `run_env.py`, `settings_persistence.py` |
| Exclude .GIF Compression | `exclude_gif_compression` | Skip compression for GIF images entirely | `run_env.py`, `other_settings.py` |
| Exclude Cover Page Compression | `exclude_cover_compression` | Skip compression for the cover page image | `run_env.py`, `other_settings.py` |
| Image Compression Format | `image_compression_format` | Target image format when compressing illustrations (auto preserves transparency with PNG/WebP and uses JPEG for photos). | `run_env.py`, `settings_persistence.py` |
| JPEG Quality | `jpeg_quality` | JPEG encoding quality (1–100; 85 balances crisp artwork with compact EPUB size). | `_pdf_worker.py`, `manga_env.py` |
| PNG Compression | `png_compression` | PNG lossless compression effort (0 = fastest/largest, 9 = smallest file). | `run_env.py`, `settings_persistence.py` |
| Quality | `image_compression_quality` | Compression quality (1-100). | `run_env.py`, `other_settings.py` |
| Save Compressed Images to Disk | `save_compressed_images` | * Advanced Options: Save Compressed Images to Disk; env `SAVE_COMPRESSED_IMAGES` | `run_env.py`, `settings_persistence.py` |
| WebP Quality | `webp_quality` | WebP encoding quality (1–100; 85 gives sharp images at much smaller size than JPEG). | `manga_env.py`, `manga_integration.py` |

#### EPUB & PDF Output > Interactive Images (18)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Aspect Ratio | `interactive_images_aspect_ratio` | * Models: Aspect Ratio | `interactive_images_core.py`, `interactive_images_gui.py` |
| Character Entry Types | `interactive_images_reference_mode` | * Which Characters: Character Entry Types | `interactive_images_core.py`, `interactive_images_gui.py` |
| Custom Character Entry Types | `interactive_images_reference_custom_types` | * Custom Character Entry Types | `interactive_images_core.py`, `interactive_images_gui.py` |
| Image Model | `interactive_images_image_model` | * Models: Image Model | `interactive_images_core.py`, `interactive_images_gui.py` |
| Image Subjects | `interactive_images_subjects` | * Image Subjects | `interactive_images_core.py`, `interactive_images_gui.py` |
| Include Gender with Character Names | `interactive_images_include_gender` | Sends a gender with a character's name only when it is confident: the glossary and the Relations & Gender Tracker agree, or one has it and the othe... | `interactive_images_core.py`, `interactive_images_gui.py` |
| Make missing profiles and pictures when a run starts | `interactive_images_reference_auto` | A run first writes the profile and draws the reference picture of every selected character that has none, so that run's pictures already use them. | `interactive_images_core.py`, `interactive_images_gui.py` |
| Max Characters | `interactive_images_reference_max_characters` | At most this many characters (in glossary order) get a profile and a picture; each costs one text and one image request. | `interactive_images_core.py`, `interactive_images_gui.py` |
| Max Reference Images Sent | `interactive_images_max_references` | * Models: Max Reference Images Sent | `interactive_images_core.py`, `interactive_images_gui.py` |
| Minimum Letters in the Name | `interactive_images_reference_min_chars` | * Which Characters: Minimum Letters in the Name | `interactive_images_core.py`, `interactive_images_gui.py` |
| Parallel Image Requests | `interactive_images_image_workers` | * Models: Parallel Image Requests | `interactive_images_core.py`, `interactive_images_gui.py` |
| Profile Passages | `interactive_images_profile_max_passages` | How many paragraphs that mention a character (reading the translated chapters in order) go into its profile request as {passages}. | `interactive_images_core.py`, `interactive_images_gui.py` |
| Ratios Auto Picks from | `interactive_images_aspect_choices` | * Ratios Auto Picks from | `interactive_images_core.py`, `interactive_images_gui.py` |
| Recompile the EPUB/PDF afterwards (if it was compiled) | `interactive_images_recompile_after` | * Models: Recompile the EPUB/PDF afterwards (if it was compiled) | `interactive_images_core.py`, `interactive_images_gui.py` |
| Resolution | `interactive_images_resolution` | * Models: Resolution | `interactive_images_core.py`, `interactive_images_gui.py` |
| Run Interactive Images After Each Translation | `interactive_images_auto_after_translation` | * Models: Run Interactive Images After Each Translation | `interactive_css_presets.py`, `interactive_images_core.py` |
| Skip Chapters with No Glossary | `interactive_images_skip_without_glossary` | A chapter whose translated text mentions none of the selected characters (the glossary entries the Characters page's entry types and minimum letter... | `interactive_images_core.py`, `interactive_images_gui.py` |
| Text Model | `interactive_images_text_model` | * Models: Text Model | `interactive_images_core.py`, `interactive_images_gui.py` |

#### Sampling & Anti-Dup > Core Parameters (7)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Bypass Min-P Provider Allowlist | `bypass_min_p_allowlist` | Default Min-P allowlist: local/vLLM OpenAI-compatible endpoints OpenRouter, Fireworks, Chutes, NanoGPT NVIDIA, SambaNova, Opencode, custom OpenAI e... | `other_settings.py` |
| Candidate Count (Gemini) | `candidate_count` | Number of candidate completions requested from Gemini per call (keep at 1 for normal translation). | `grpc_gemini_client.py`, `other_settings.py` |
| Custom Stop Sequences | `custom_stop_sequences` | Comma-separated strings that immediately stop generation if emitted by the model. | `other_settings.py` |
| Disable Temperature | `disable_temperature` | Omits the temperature parameter from API requests and uses the provider or model default. | `settings_rules.py` |
| Glossary Progress Refinement Temperature (Fallback) | `temperature` | * Core Sampling: Glossary Progress Refinement Temperature (Fallback) | `TransateKRtoEN.py`, `antigravity_proxy.py` |
| Min-P (Relative Cutoff) | `min_p` | Drops tokens whose probability is below Min-P times the top token probability (0.0 = disabled). | `ollama_settings.py`, `ollamapull.py` |
| Duplicate Detection Mode | `duplicate_detection_mode` | How strictly to compare outputs against recent chapters to catch accidental duplicate generations. | `TransateKRtoEN.py` |

#### Network & Debug > Keys & Endpoints (8)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Override Gemma routing (use OpenAI custom endpoint for Gemma models) | `override_gemma_for_custom_endpoint` | When enabled (default), Gemma models (e.g. | `other_settings.py` |
| Enable Anthropic Custom Endpoint | `force_native_anthropic` | Routes Claude models through the native Anthropic Messages API handler instead of OpenAI-compatible format. | `other_settings.py` |
| Anthropic Base URL | `anthropic_base_url` | Override base URL for Anthropic Claude API requests (leave blank for official api.anthropic.com). | `other_settings.py` |
| Enable Gemini Custom Endpoint | `use_gemini_openai_endpoint` | * Custom Provider Endpoints: Enable Gemini Custom Endpoint; env `USE_GEMINI_OPENAI_ENDPOINT` | `qa_scan_runtime.py` |
| Gemini Custom Endpoint | `gemini_openai_endpoint` | * Custom Provider Endpoints: Gemini Custom Endpoint; env `GEMINI_OPENAI_ENDPOINT` | `qa_scan_runtime.py` |
| Enable Custom Image Edit Endpoint | `use_custom_image_edit_endpoint` | Use the URL below as an override for image/video output and manga custom-image-edit inpainting. | `local_inpainter.py`, `manga_editor_core.py` |
| Custom Image Edit Endpoint | `custom_image_edit_endpoint` | Optional override for a local OpenAI-compatible image edit server, such as a GGUF image-edit runtime. | `local_inpainter.py`, `manga_editor_core.py` |
| Fallback Key Shuffle (skip keys on API delay cooldown, try next available) | `fallback_key_shuffle` | * Key Pool Toggles & Rotation: Fallback Key Shuffle (skip keys on API delay cooldown, try next available); env `FALLBACK_KEY_SHUFFLE` | `key_pools.py`, `rpgmaker_job.py` |

#### Network & Debug > HTTP & Proxy (18)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| AuthND Token Timeout (s) | `authnd_token_timeout` | * Response Handling & Retry Logic: AuthND Token Timeout (s); env `AUTHND_TOKEN_TIMEOUT` | `run_env.py`, `settings_persistence.py` |
| Auto Token Helper Limits | `authnd_token_concurrency_auto` | Automatically set AuthND token helper limits from CPU cores (token flows capped at 4, helper subprocesses capped at 8). | `run_env.py`, `settings_persistence.py` |
| Auto-retry Slow Processing (API Timeouts) | `retry_timeout` | Automatically retry requests that fail with a timeout error. | `discord_bot.py`, `run_env.py` |
| Connect Timeout (s) | `connect_timeout` | Maximum seconds allowed to establish the initial TCP/TLS connection to the API server. | `discord_bot.py`, `run_env.py` |
| Enable HTTP Timeout/pooling Overrides | `enable_http_tuning` | Override default HTTP connection pool sizes and timeouts below. | `discord_bot.py`, `run_env.py` |
| Enable TOR Proxy Rotation | `tor_proxy_enabled` | Applies to search/opera, search/opera-think, and ocz/. | `run_env.py`, `settings_persistence.py` |
| Ignore provider wait time (Retry-After), use local backoff | `ignore_retry_after` | Ignore long provider Retry-After headers and use local exponential backoff instead. | `discord_bot.py`, `run_env.py` |
| Keep Asterisk-only Lines as Text (Prevent <hr>) | `preserve_asterisk_separator_lines` | When enabled, standalone lines containing three or more consecutive asterisks—such as *****—remain literal text instead of becoming an HTML &lt;hr&... | `async_batch_core.py`, `run_env.py` |
| Pool Connections | `http_pool_connections` | Number of cached host connection pools kept alive by the HTTP client. | `discord_bot.py`, `run_env.py` |
| Pool Max Size | `http_pool_maxsize` | Maximum concurrent HTTP connections allowed per host (keep >= Batch Size). | `discord_bot.py`, `run_env.py` |
| Read Timeout (s) | `read_timeout` | Socket read timeout (seconds) waiting for the next chunk of data from the API server. | `run_env.py`, `other_settings.py` |
| Respect Provider Wait Time (Retry-After) | `respect_retry_after` | Honor the server Retry-After header duration on HTTP 429 rate-limit responses before reusing that key. | `discord_bot.py`, `settings_rules.py` |
| Timeout After (Seconds) | `chunk_timeout` | Maximum total seconds to wait for a single chapter/chunk request before timing out and triggering retry/fallback. | `discord_bot.py`, `glossary_progress_core.py` |
| Timeout Attempts | `timeout_retry_attempts` | How many times to retry a timed-out request before marking the chapter failed or falling back. | `run_env.py`, `other_settings.py` |
| Token Concurrency | `authnd_token_concurrency` | Automatically set AuthND token helper limits from CPU cores (token flows capped at 4, helper subprocesses capped at 8). | `run_env.py`, `settings_persistence.py` |
| Token Subprocess Limit | `authnd_token_subprocess_concurrency` | Automatically set AuthND token helper limits from CPU cores (token flows capped at 4, helper subprocesses capped at 8). | `run_env.py`, `settings_persistence.py` |
| Use HTTP-only for OpenRouter/NVIDIA (Bypass SDK) | `openrouter_use_http_only` | * Chapter Extraction Settings: Use HTTP-only for OpenRouter/NVIDIA (Bypass SDK); env `OPENROUTER_USE_HTTP_ONLY`, `USE_NVIDIA_HTTP` | `run_env.py`, `settings_persistence.py` |
| Use Thread Pool Extraction | `use_thread_pool_extraction` | * Use Thread Pool Extraction; env `USE_THREAD_POOL_EXTRACTION` | `settings_persistence.py` |

#### Network & Debug > Payloads & Debug (3)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Decode Images | `payload_summary_decode_images` | The payload summary's detail pages show the images each request sent (decoded into Payload Summary/details/images, about three quarters of their ba... | `payload_summary.py`, `other_settings.py` |
| Show CMD | `show_cmd` | * Show CMD | `console_window.py`, `other_settings.py` |
| Show Debug Buttons | `show_debug_buttons` | * Show Debug Buttons; env `DEBUG_MODE`, `DEBUG_SAVE_REQUEST_PAYLOADS_VERBOSE` | `enable_debug_mode.py`, `headless_owner.py` |

#### (not shown) (18)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Compress Glossary Strict Gender Matching (not shown) | `compress_glossary_strict_gender_matching` | * Compress Glossary Strict Gender Matching | `owner_state.py`, `settings_schema.py` |
| Custom Field Description Removed (not shown) | `custom_field_description_removed` | * Custom Field Description Removed | `discord_bot.py`, `glossary_document.py` |
| Glossary Mode Dialog Shown (not shown) | `glossary_mode_dialog_shown` | * Glossary Mode Dialog Shown | `translator_gui.py` |
| Glossary Placeholder Texts (not shown) | `glossary_placeholder_texts` | * Glossary Placeholder Texts; env `GLOSSARY_PLACEHOLDER_TEXTS` | `extract_glossary_from_epub.py`, `metadata_batch_translator.py` |
| Glossary Relations Field Name (not shown) | `glossary_relations_field_name` | * Glossary Relations Field Name; env `GLOSSARY_RELATIONS_FIELD` | `metadata_batch_translator.py`, `relations_tracking.py` |
| Has Gender (not shown) | `has_gender` | * Has Gender | `extract_glossary_from_epub.py`, `glossary_compressor.py` |
| Last EPUB Path (not shown) | `last_epub_path` | * Last EPUB Path | `glossary_document.py`, `input_preparation.py` |
| Last Input Files (not shown) | `last_input_files` | * Last Input Files | `input_preparation.py`, `sdlxliff_review_core.py` |
| Last Update Check Time (not shown) | `last_update_check_time` | * Last Update Check Time | `settings_persistence.py`, `update_core.py` |
| Legacy Structure (not shown) | `legacy_structure` | * Legacy Structure | `other_settings.py` |
| Multi API Key Tree Heights (not shown) | `multi_api_key_tree_heights` | * Multi API Key Tree Heights | `multi_api_key_manager.py` |
| Parallel EPUB Glossary Last Raw EPUB (not shown) | `parallel_epub_glossary_last_raw_epub` | * Parallel EPUB Glossary Last Raw EPUB | `parallel_epub_glossary.py`, `translator_gui.py` |
| Parallel EPUB Glossary Last Translated EPUB (not shown) | `parallel_epub_glossary_last_translated_epub` | * Parallel EPUB Glossary Last Translated EPUB | `parallel_epub_glossary.py`, `translator_gui.py` |
| PDF Fast Engine Migrated (not shown) | `pdf_fast_engine_migrated` | * PDF Fast Engine Migrated | `owner_state.py`, `settings_schema_data.py` |
| QA AI Artifact Patterns Dialog Geometry (not shown) | `qa_ai_artifact_patterns_dialog_geometry` | * QA AI Artifact Patterns Dialog Geometry | `QA_Scanner_GUI.py` |
| QA AI Preamble Patterns Dialog Geometry (not shown) | `qa_ai_preamble_patterns_dialog_geometry` | * QA AI Preamble Patterns Dialog Geometry | `QA_Scanner_GUI.py` |
| QA Emoticon Patterns Dialog Geometry (not shown) | `qa_emoticon_patterns_dialog_geometry` | * QA Emoticon Patterns Dialog Geometry | `QA_Scanner_GUI.py` |
| Selected Files (not shown) | `selected_files` | * Selected Files | `ImageRenderer.py`, `headless_owner.py` |

## 2. Dead or partial features

Status: **partial**: some of it works; **missing**: not in the Rust app at all; **different**: works, but not the way Glossarion does it. Only what is still open is listed.

### Translate and QA

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 1 | `translator/src/batch.rs` | partial | Async Batch works with OpenAI-compatible, Anthropic and Gemini providers. Glossarion also sends Mistral and Groq batches (`src/async_batch_core.py`). |
| 2 | `providers/src/adapter_google_translate_free.rs` | different | Google Translate Free finds the target language by looking for "into <language>" in the system prompt. If your prompt doesn't say that, it translates into English. |
| 3 | `glossarion-qa/src/lib.rs` | partial | The per-check toggles and thresholds of the QA scanner (`qa_scanner_settings.check_*` and the rest, section 1) are not read. Every scan runs the same built-in checks. |
| 4 | `glossarion-qa/src/ai_checks.rs`, `runner.rs` | missing | AI image review (`qa_scanner_settings.ai_image_review_*`, `ai_image_redo_prompt`) and the AI thinking-preamble check are not ported. AI truncation detection is, with the AI Truncation Detection key pool. |
| 5 | `glossarion-qa/src/hunter.rs` | partial | AI Hunter and Custom mode follow `ai_hunter_enhanced.py`, except the language detection block, `retry_attempts` and `disable_temperature_change` (not read), and Unicode NFC normalisation (needs an extra crate; translator output is already composed). |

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
| 13 | `interactive_images_*.py` | partial | Only the build side of Interactive Images is wired (the `interactive_css_enabled` toggle links the CSS when the book has it). Picture generation, character profiles and reference pictures are not in the Rust app. |
| 14 | `review_generator.py`, `review_dialog.py` | missing | No book review generator. |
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
