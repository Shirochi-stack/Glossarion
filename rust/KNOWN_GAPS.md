# Glossarion Rust (experimental): known gaps

What does not work, or works differently from Glossarion, in the Rust app (`rust/`). Glossarion (the PySide6 app in `src/`) is the reference for how each feature should behave. This list comes from reading the code at `adcdebdc` (December 2026); nothing here was tested in a running app. Line numbers are for that commit.

## Summary

- **Works:** importing EPUB, TXT/MD and SRT/VTT books; translating them (chunking, batch concurrency, contextual history or rolling summary, glossary injection, multipass refinement, header and metadata translation); glossary extraction and LLM refinement; glossary history; the heuristic QA scan and its reports; EPUB 3 compile; the EPUB reader; key pools with rotation, fallback and truncation-retry keys; the providers listed under "Providers" below; updates.
- **Broken:** the Direct Text translator (wrong route, always 404); the QA "AI Hunter" and "Custom" modes (both run a Quick Scan); the Python sidecar mode.
- **Stubs:** Export PDF (compiles an EPUB only); the NCX and Interactive Images toggles in EPUB Studio; SDLXLIFF review's MT preview, MT inject, Flag Inaccurate and Undo All Edits.
- **Manga:** text-only translation by a vision LLM, always into English. The ONNX bubble detector, inpainter and OCR models can be downloaded but are never used, and nothing is drawn back onto the page.
- **Settings:** 805 of the 932 settings in the Settings screen (taxonomy) are never read by the engine, so changing them does nothing.
- **Missing:** PDF and HTML input and output, image translation, Interactive Images, TTS, cloud sync, AI-assisted QA, and most of Glossarion's providers.
- **Prompts:** 18 prompt texts built into the engine have no setting to change them.

## 1. Settings that do nothing

Glossarion Rust shows every setting in `rust/engine/crates/glossarion-core/src/taxonomy.json` (served as-is by `GET /api/taxonomy`, `glossarion-server/src/parity.rs:118`). The Settings screen draws them generically (`rust/desktop/src/features/settings/SettingsWorkspace.tsx:355-363`, `rust/desktop/src/lib/settings.ts:35`). It skips settings that have `managed_by` set (those are edited in their own panels), and it never shows the taxonomy's top-level `hidden` list.

| | Count |
|---|---|
| Settings in taxonomy.json | **932** (653 top-level keys; 282 of the 932 are nested under `manga_settings`, `qa_scanner_settings` and `ai_hunter_config`) |
| Read by the engine | **127** (126 top-level keys) |
| Not read by the engine | **805** (527 top-level keys) |
| Shown in the Settings screen but not read | **772** |
| Not read and not shown (`managed_by` or `hidden`) | 33 |

Of the 282 nested settings, the engine reads 2 (`qa_scanner_settings.foreign_char_threshold` and `qa_scanner_settings.min_duplicate_word_count`). None of the 129 `manga_settings.*` or 51 `ai_hunter_config.*` settings are read.

**How this was counted.** A script listed every key in taxonomy.json and searched the engine's Rust code (`rust/engine/**/*.rs` and `rust/desktop/src-tauri/src/*.rs`, excluding `#[cfg(test)]` modules and `tests/`) for the quoted key. That search finds every config getter (`get_str("k")`, `get_bool_any(&["k", ...])`, `get_u64_any`, `get_f64_any`, `cfg.get("k")`). Nested keys only count when the full dotted key appears, because the store keeps them flat (`config.rs:191-202`, `config.rs:273`). It also handles these cases:
- A key only mentioned in `config.rs` doesn't count as read. That file only masks secrets, syncs aliases and imports old configs. This rules out `inpainter_keys`, `tts_keys` and `ai_truncation_detection_keys`: none of the 9 key pools (`profiles.rs:111`) uses them.
- A key counts as read when the engine reads its alias (`config.rs:152-190`), e.g. `REMOVE_AI_ARTIFACTS` through `remove_ai_artifacts`.
- `enabled` and `temperature` were removed by hand. The engine quotes them only as request-body and key-pool fields, never as these settings.

The descriptions come from the setting's tooltip, or else Glossarion's tooltip in `src/settings_schema_data.py`. A `*` means neither app has a tooltip, so the description is the label and group. "Python use" names the `src/` module(s) that read the setting.

Four settings that the Rust app's own screens set directly also do nothing:
- `delay`: the Translate tab's "Configure API call delay" link opens it (`TranslateWorkspace.tsx:1459`). Delays that do work: the run panel's `request_delay_ms` and each key's own delay.
- `force_ncx_only`, `interactive_css_enabled`: toggles in EPUB Studio.
- `qa_scanner_settings.quick_scan_sample_size`: set from the QA tab.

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

#### General > Paths & Backups (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Default Output Folder Override | `output_directory` | Optional custom folder where translated chapter HTML, glossaries, and compiled EPUBs are saved (defaults next to the source book). | `ImageRenderer.py`, `async_batch_core.py` |

#### General > Updates (1)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Check on Startup | `auto_update_check` | Check for newer Glossarion releases automatically on startup. | `run_env.py`, `translator_gui.py` |

#### General > Library & Tools (27)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Manual Custom Fields | `manual_custom_fields` | * Library & Retranslation: Manual Custom Fields | `glossary_progress_core.py`, `manga_env.py` |
| Manual Editing (Chapters ⋯) | `retranslation_manual_editing` | * Library & Retranslation: Manual Editing (Chapters ⋯) | `progress_core.py`, `sdlxliff_review_core.py` |
| Show Model Info in the Chapter List | `retranslation_show_model_info` | * Library & Retranslation: Show Model Info in the Chapter List | `progress_core.py` |
| Sort by | `epub_library_sort` | Default sort order for books in the Library workspace (date modified, title, or progress). | `epub_library.py` |
| Direct Text Attachment Prompt Role | `direct_text_attachment_prompt_role` | Role used for text typed alongside an attached file. | `translator_gui.py` |
| Direct Text Disable Auto Scroll | `direct_text_disable_auto_scroll` | * Direct Text Translator: Direct Text Disable Auto Scroll | `translator_gui.py` |
| Direct Text Force No Glossary | `direct_text_force_no_glossary` | * Direct Text Translator: Direct Text Force No Glossary | `direct_text_store.py` |
| Direct Text Glossary Override Mode | `direct_text_glossary_override_mode` | * Direct Text Translator: Direct Text Glossary Override Mode | `direct_text_store.py`, `translator_gui.py` |
| Direct Text Manual Glossary | `direct_text_manual_glossary` | * Direct Text Translator: Direct Text Manual Glossary | `direct_text_store.py` |
| Direct Text Output Mode | `direct_text_output_mode` | * Direct Text Translator: Direct Text Output Mode | `translator_gui.py` |
| Direct Text Rendered Card Limit | `direct_text_rendered_card_limit` | * Direct Text Translator: Direct Text Rendered Card Limit | `translator_gui.py` |
| Force Multipass Off | `direct_text_force_multipass_off` | Disables Multipass only for Direct Text runs. | `translator_gui.py` |
| Force Simple Mode | `direct_text_force_simple_mode` | Disables Multipass only for Direct Text runs. | `translator_gui.py` |
| Skip Prompt Profile | `direct_text_skip_prompt_profile` | Ignore the selected main-window prompt profile during Direct Text, regardless of whether that profile uses the system or user role. | `translator_gui.py` |
| Skip Prompt Profile (System Prompt) | `direct_text_skip_system_prompt_profile` | Ignore the selected main-window prompt profile during Direct Text, regardless of whether that profile uses the system or user role. | `translator_gui.py` |
| Skip Prompt Profile (User Prompt) | `direct_text_skip_user_prompt_profile` | Ignore the selected main-window prompt profile during Direct Text, regardless of whether that profile uses the system or user role. | `translator_gui.py` |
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

#### Models & Thinking > Model & Run (15)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Enabled | `enabled` | Master toggle for this feature group. | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Hide Unpolled Models | `model_manager_hide_unpolled_models` | Show only models confirmed by provider catalog polls within the past 7 days. | `multi_api_key_manager.py`, `translator_gui.py` |
| API Call Delay (S, or Range 5-7) | `delay` | Seconds between API calls, counted from when the previous call finished. | `app.py`, `settings_rules.py` |
| API Call Delay (S, or Range 5-7) | `delay_max` | Seconds between API calls, counted from when the previous call finished. | `settings_rules.py` |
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

#### Models & Thinking > Multipass & Refinement (9)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Full + Raw User Prompt (Optional) | `refinement_full_with_raw_user_prompt` | Optional extra instructions sent in the user message during Full + Raw refinement. | `run_env.py`, `translator_gui.py` |
| Raw Block Footer Prompt | `refinement_full_with_raw_raw_footer` | Footer marker placed immediately after the original source HTML in Full + Raw refinement prompts. | `run_env.py`, `translator_gui.py` |
| Raw Block Header Prompt | `refinement_full_with_raw_raw_header` | Header wrapper placed right before the original source HTML in Full + Raw refinement prompts. | `run_env.py`, `translator_gui.py` |
| Raw Prompt Role | `refinement_full_with_raw_raw_role` | Message role used to attach the original source HTML during Full + Raw refinement. | `run_env.py`, `translator_gui.py` |
| Refinement User Prompt | `refinement_user_prompt` | * Full & Raw Prompts: Refinement User Prompt; env `REFINEMENT_USER_PROMPT` | `run_env.py`, `translator_gui.py` |
| Refinement Failed User Prompt | `refinement_failed_user_prompt` | * Partial & Failed Prompts: Refinement Failed User Prompt; env `REFINEMENT_FAILED_USER_PROMPT` | `run_env.py`, `translator_gui.py` |
| Refinement Partial B User Prompt | `refinement_partial_b_user_prompt` | * Partial & Failed Prompts: Refinement Partial B User Prompt; env `REFINEMENT_PARTIAL_B_USER_PROMPT` | `run_env.py`, `translator_gui.py` |
| Refinement Partial B2 User Prompt | `refinement_partial_b2_user_prompt` | * Partial & Failed Prompts: Refinement Partial B2 User Prompt; env `REFINEMENT_PARTIAL_B2_USER_PROMPT` | `run_env.py`, `translator_gui.py` |
| Refinement Partial User Prompt | `refinement_partial_user_prompt` | * Partial & Failed Prompts: Refinement Partial User Prompt; env `REFINEMENT_PARTIAL_USER_PROMPT` | `run_env.py`, `translator_gui.py` |

#### Models & Thinking > Streaming (4)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Allow forced-stream batch log (AuthGPT / AuthGrok / AuthGem / AuthCD / AuthZA / Arena / Antigravity / OcAgy) | `allow_authgpt_batch_stream_logs` | AuthGPT (authgpt/), AuthGrok (authgrok/), AuthGem (authgem/), AuthCD (authcd/), AuthZA (authza/), Antigravity (antigravity/), and OcAgy (ocagy/) al... | `async_batch_core.py`, `run_env.py` |
| Allow Streaming Logs During Batch Mode | `allow_batch_stream_logs` | Show streaming token logs even while batch translation is running. | `async_batch_core.py`, `run_env.py` |
| Enable GUI Responsiveness Yield | `enable_gui_yield` | * Response Handling & Retry Logic: Enable GUI Responsiveness Yield; env `ENABLE_GUI_YIELD` | `run_env.py`, `settings_persistence.py` |
| Resume Incomplete EPUB/PDF Chapters from Saved Chunks | `enable_chunk_progress` | EPUB/PDF-only checkpointing for chapters split into multiple API chunks. | `run_env.py`, `other_settings.py` |

#### Models & Thinking > Reasoning (13)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Anthropic: Force Adaptive Thinking | `anthropic_force_adaptive` | Forces adaptive thinking on all Claude models (Opus 4.6 uses adaptive automatically; unsupported older models may error). | `settings_rules.py` |
| Disable All Thinking | `manga_settings.manual_edit.translate_this_text_disable_thinking` | Temporarily disables provider thinking/reasoning settings for the 'Translate This Text' context menu action. | `manga_editor_core.py`, `manga_settings_defaults.py` |
| Manga OCR Disable Thinking | `manga_settings.ocr.manga_ocr_disable_thinking` | * Manga OCR Disable Thinking; env `MANGA_OCR_DISABLE_THINKING` | `manga_editor_core.py`, `manga_env.py` |
| AI Thinking Preamble Patterns | `qa_scanner_settings.ai_thinking_preamble_patterns` | * AI Thinking Preamble Patterns; env `QA_AI_THINKING_PREAMBLE_PATTERNS_JSON` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Thinking Preamble Patterns Are Regex | `qa_scanner_settings.ai_thinking_preamble_patterns_are_regex` | * AI Thinking Preamble Patterns Are Regex; env `QA_AI_THINKING_PREAMBLE_PATTERNS_ARE_REGEX` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Thinking Preamble Sample Size | `qa_scanner_settings.ai_thinking_preamble_sample_size` | * AI Thinking Preamble Sample Size; env `QA_AI_THINKING_PREAMBLE_SAMPLE_SIZE` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Disable all thinking (removes thinking params for fast checks) | `qa_scanner_settings.ai_truncation_disable_thinking` | * AI Truncation Detector — API Settings: Disable all thinking (removes thinking params for fast checks) | `qa_image_review_core.py`, `scan_html_folder.py` |
| Detect AI thinking preambles (may produce false positives) | `qa_scanner_settings.check_ai_thinking_preamble` | Optionally flags phrases such as 'I need to verify' near the start of a file. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| DeepSeek: Use Responses API Format | `deepseek_use_responses_api` | Off: /v1/chat/completions with thinking+reasoning_effort. | `run_env.py` |
| Include Model Reasoning Metadata | `enable_thoughts` | Requests reasoning/thought metadata from providers when supported. | `run_env.py`, `settings_rules.py` |
| Lightweight Tasks Thinking Level | `lightweight_thinking_level` | Thinking intensity for lightweight tasks (title, metadata, TOC): 1=Minimal/None, 2=Low, 3=Medium, 4=High, 5=Max. | `extract_glossary_from_epub.py` |
| Skip Thinking for Book Title | `skip_book_title_thinking` | Disables thinking when translating the book title. | `extract_glossary_from_epub.py` |
| Skip Thinking for TOC / Headers | `skip_toc_thinking` | Disables thinking when translating chapter titles / TOC. | `extract_glossary_from_epub.py` |

#### Models & Thinking > Service Tier (13)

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
| Request Queue Schedule (not shown) | `request_queue_schedule` | * Request Queue Schedule; env `REQUEST_QUEUE_SCHEDULE` | `request_schedule.py`, `run_env.py` |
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

#### Extraction & Parsing > Engine & Filtering (47)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto-fix Strength | `glossary_name_check_autofix_level` | Which findings Auto-fix replaces (and the review pre-checks). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Batch Group Size | `batch_group_size` | Conservative mode multiplier applied to batch size | `app.py`, `manga_env.py` |
| Batching Mode | `batching_mode` | * Batching Mode; env `BATCHING_MODE`, `CONSERVATIVE_BATCHING` | `app.py`, `manga_env.py` |
| Chapter Number Offset | `chapter_number_offset` | * Chapter Extraction Settings: Chapter Number Offset; env `CHAPTER_NUMBER_OFFSET` | `other_settings.py` |
| Chapters Checked at Once | `glossary_name_check_workers` | How many chapters the named-entity model (NER) checks at the same time in the QA scan and the glossary name review, up to this device's cores (they... | `glossary_name_check.py`, `QA_Scanner_GUI.py` |
| Convert <br> Tags to <p> Paragraphs | `convert_br_to_paragraphs` | When enabled, &lt;p&gt;First&lt;br/&gt;Second&lt;/p&gt; becomes &lt;p&gt;First&lt;/p&gt;&lt;p&gt;Second&lt;/p&gt;. | `async_batch_core.py`, `run_env.py` |
| Custom Entry Types | `custom_entry_types` | * Custom Entry Types; env `GLOSSARY_CUSTOM_ENTRY_TYPES` | `async_batch_core.py`, `glossary_document.py` |
| Disable 0-based Chapter Detection | `disable_zero_detection` | * Chapter Extraction Settings: Disable 0-based Chapter Detection; env `DISABLE_ZERO_DETECTION` | `settings_schema_data.py` |
| Disable API Safety Filters (Gemini, Groq, Fireworks, etc.) | `disable_gemini_safety` | * Chapter Extraction Settings: Disable API Safety Filters (Gemini, Groq, Fireworks, etc.); env `DISABLE_GEMINI_SAFETY` | `app.py`, `async_batch_core.py` |
| Disable Automatic Cover Creation | `disable_automatic_cover_creation` | Disables heuristic cover selection and synthetic cover-page generation during EPUB compilation. | `other_settings.py` |
| Disable Compression for OpenRouter (Accept-Encoding) | `openrouter_accept_identity` | * Chapter Extraction Settings: Disable Compression for OpenRouter (Accept-Encoding); env `OPENROUTER_ACCEPT_IDENTITY` | `run_env.py`, `settings_persistence.py` |
| Disable Image Gallery in EPUB | `disable_epub_gallery` | Controls generation of the synthetic gallery XHTML item during EPUB compilation. | `other_settings.py` |
| Enable Decimal Chapter Detection (EPUBs) | `enable_decimal_chapters` | * Processing Options: Enable Decimal Chapter Detection (EPUBs); env `ENABLE_DECIMAL_CHAPTERS` | `settings_schema_data.py` |
| Enable Single Line Break | `enhanced_single_line_break` | Use single newlines instead of double when converting with html2text. | `Chapter_Extractor.py`, `other_settings.py` |
| Enhanced Filtering | `enhanced_filtering` | * Enhanced Filtering; env `ENHANCED_FILTERING` | `Chapter_Extractor.py`, `TransateKRtoEN.py` |
| Escape Markdown Specials (Escape_snob) | `html2text_escape_snob` | When on, html2text escapes Markdown specials like (), [], * Enable to avoid accidental formatting; disable for plainer text output. | `Chapter_Extractor.py`, `run_env.py` |
| Extraction Mode | `extraction_mode` | * Extraction Mode; env `EXTRACTION_MODE`, `FILE_FILTERING_LEVEL` | `Chapter_Extractor.py`, `TransateKRtoEN.py` |
| File Filtering Level | `file_filtering_level` | * File Filtering Level; env `ENHANCED_FILTERING`, `EXTRACTION_MODE` | `app.py` |
| Fix Empty Attr Tags Bs | `fix_empty_attr_tags_bs` | * Fix Empty Attr Tags Bs | `other_settings.py` |
| Fix Empty Attribute Tags (EPUB) - LLM Token Fix | `fix_empty_attr_tags_epub` | * Processing Options: Fix Empty Attribute Tags (EPUB) - LLM Token Fix; env `FIX_EMPTY_ATTR_TAGS_EPUB` | `other_settings.py` |
| Fix Empty Attribute Tags (Extraction) - LLM Token Fix | `fix_empty_attr_tags_extract` | * Processing Options: Fix Empty Attribute Tags (Extraction) - LLM Token Fix | `Chapter_Extractor.py`, `other_settings.py` |
| Fix Stray p&gt; Text (BeautifulSoup) - Gemma Token Fix by TK | `fix_stray_p_gt_bs` | * Chapter Extraction Settings: Fix Stray p&gt; Text (BeautifulSoup) - Gemma Token Fix by TK; env `FIX_STRAY_P_GT_BS` | `Chapter_Extractor.py`, `async_batch_core.py` |
| Fix Stray p&gt; Text (EPUB) - Gemma Token Fix by TK | `fix_stray_p_gt_epub` | * Processing Options: Fix Stray p&gt; Text (EPUB) - Gemma Token Fix by TK; env `FIX_STRAY_P_GT_EPUB` | `async_batch_core.py`, `run_env.py` |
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
| Output MD | `output_md` | * Processing Options: Output MD; env `OUTPUT_MD` | `other_settings.py` |
| Output TXT | `output_txt` | * Processing Options: Output TXT; env `OUTPUT_TXT` | `other_settings.py` |
| Preferred OpenRouter Provider | `openrouter_preferred_provider` | * Chapter Extraction Settings: Preferred OpenRouter Provider; env `OPENROUTER_PREFERRED_PROVIDER` | `run_env.py`, `settings_persistence.py` |
| Preserve Markdown Structure | `enhanced_preserve_structure` | Keeps markdown-style elements (headers, bold, lists) when using html2text so the model retains formatting cues. | `Chapter_Extractor.py`, `app.py` |
| Remove excessive empty p and br tags (all models) | `remove_excessive_empty_tags_all_models` | Chapter text sent to the model keeps at most 2 line breaks for each run of empty paragraphs / tags (empty tags are removed). | `async_batch_core.py`, `other_settings.py` |
| Remove excessive empty p and br tags (On-device) | `remove_excessive_empty_tags_on_device` | Chapter text sent to the on-device model keeps at most 2 line breaks for each run of empty paragraphs / tags (empty tags are removed). | `settings_schema.py`, `settings_schema_data.py` |
| SKIP Markdown -> HTML Tag Conversion | `skip_markdown_to_html` | Skip the markdown→HTML tag converter. | `other_settings.py` |
| Skip Plural / Tense Exclusion for | `glossary_name_check_inflection_skip_types` | Entry types whose names never count in another plural or verb form: personal names, where 'Luca' is not 'Lucas'. | `glossary_name_check.py`, `run_env.py` |
| Skip Unreferenced Images in EPUB | `skip_unreferenced_epub_images` | Filters EPUB payload and gallery image candidates against references discovered in compiled HTML/XHTML and CSS. | `other_settings.py` |
| Text Extraction Method | `text_extraction_method` | * Text Extraction Method; env `TEXT_EXTRACTION_METHOD`, `USE_HTML2TEXT` | `app.py`, `prompt_profiles.py` |
| Translate All Numbered HTML Files | `translate_all_numbered_html` | Translation-stage special-file override. | `library_core.py`, `progress_core.py` |
| Use Markdown2 Converter (Legacy) | `use_markdown2_converter` | When enabled, uses the markdown2 library for conversion.When disabled, falls back to the standard markdown library. | `other_settings.py` |
| Use Named Entity Recognition Model (NER) | `glossary_name_check_use_ner` | Finds the names in each translated chapter with an English named-entity model (person / place / organization; 104 MB, downloaded on first use). | `glossary_name_check.py`, `QA_Scanner_GUI.py` |

#### Extraction & Parsing > Merging & Special Files (17)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Attempts | `split_failed_retry_attempts` | * Chapter Extraction Settings: Attempts; env `SPLIT_FAILED_RETRY_ATTEMPTS` | `run_env.py`, `other_settings.py` |
| Auto-retry Split Failures | `retry_split_failed` | * Chapter Extraction Settings: Auto-retry Split Failures; env `RETRY_SPLIT_FAILED` | `run_env.py`, `other_settings.py` |
| Break Split Count | `break_split_count` | * Processing Options: Break Split Count; env `BREAK_SPLIT_COUNT` | `settings_schema_data.py` |
| Chapters per Request | `request_merge_count` | * Chapter Extraction Settings: Chapters per Request; env `REQUEST_MERGE_COUNT` | `discord_bot.py`, `other_settings.py` |
| Disable Fallback | `disable_merge_fallback` | * Chapter Extraction Settings: Disable Fallback; env `DISABLE_MERGE_FALLBACK` | `other_settings.py` |
| Disable Section Merging | `disable_chapter_merging` | * Chapter Extraction Settings: Disable Section Merging; env `DISABLE_CHAPTER_MERGING` | `Chapter_Extractor.py`, `other_settings.py` |
| Emergency Glossary Compliance | `emergency_glossary_compliance` | Emergency Glossary CompliancePre-edits the source chapter text with the active glossary’s raw → translated replacements before sending it to the tr... | `metadata_batch_translator.py`, `other_settings.py` |
| Emergency Glossary Compliance Custom Types | `emergency_glossary_compliance_custom_types` | * Emergency Glossary Compliance Custom Types; env `EMERGENCY_GLOSSARY_COMPLIANCE_CUSTOM_TYPES` | `glossary_name_check.py`, `metadata_batch_translator.py` |
| Emergency Glossary Compliance Mode | `emergency_glossary_compliance_mode` | * Processing Options: Emergency Glossary Compliance Mode; env `EMERGENCY_GLOSSARY_COMPLIANCE_MODE` | `glossary_name_check.py`, `metadata_batch_translator.py` |
| Emergency Image Restoration | `emergency_image_restore` | * Processing Options: Emergency Image Restoration; env `EMERGENCY_IMAGE_RESTORE` | `translator_gui.py` |
| Emergency Paragraph Restoration | `emergency_paragraph_restore` | * Processing Options: Emergency Paragraph Restoration; env `EMERGENCY_PARAGRAPH_RESTORE` | `settings_schema_data.py` |
| Exact-match keywords (skip only if filename equals one of these) | `special_file_exact` | * Chapter Extraction Settings: Exact-match keywords (skip only if filename equals one of these); env `SPECIAL_FILE_EXACT` | `Chapter_Extractor.py`, `epub_special_files.py` |
| Minimum Raw Entry Length | `emergency_glossary_compliance_min_chars` | * Processing Options: Minimum Raw Entry Length; env `EMERGENCY_GLOSSARY_COMPLIANCE_MIN_CHARS` | `metadata_batch_translator.py`, `other_settings.py` |
| Request Merging | `request_merging_enabled` | * Chapter Extraction Settings: Request Merging; env `REQUEST_MERGING_ENABLED` | `app.py`, `other_settings.py` |
| Split the Merge | `split_the_merge` | * Chapter Extraction Settings: Split the Merge; env `SPLIT_THE_MERGE` | `discord_bot.py`, `other_settings.py` |
| Substring keywords (skip if filename contains any of these) | `special_file_keywords` | * Chapter Extraction Settings: Substring keywords (skip if filename contains any of these); env `SPECIAL_FILE_KEYWORDS` | `Chapter_Extractor.py`, `epub_special_files.py` |
| Translate Special Files (Skip Override) | `translate_special_files` | * Chapter Extraction Settings: Translate Special Files (Skip Override); env `TRANSLATE_SPECIAL_FILES` | `Chapter_Extractor.py`, `epub_special_files.py` |

#### Extraction & Parsing > Token Fixes (4)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Allow emoticons and symbols from other scripts (kaomoji) | `script_ban_allow_kaomoji` | Lets kaomoji through the script ban: ¯\_(ツ)_/¯, (ノ°▽°)ノ, ಠ_ಠ, ٩(◕‿◕)۶, (╯°□°）╯︵ ┻━┻. | `ollama_settings_dialog.py`, `other_settings.py` |
| Fix Missing Tag Bracket - LLM Token Fix | `fix_missing_tag_bracket` | * Processing Options: Fix Missing Tag Bracket - LLM Token Fix; env `FIX_MISSING_TAG_BRACKET` | `other_settings.py` |
| Number Spacing Tokenization Fix | `number_spacing_token_fix` | * Processing Options: Number Spacing Tokenization Fix; env `NUMBER_SPACING_TOKEN_FIX` | `other_settings.py` |
| Whitelist Source Text | `script_ban_whitelist_source` | Every request blocked by Block other scripts may also use the characters of its own source text, so original names can be kept. | `ollama_settings_dialog.py`, `other_settings.py` |

#### Extraction & Parsing > Images & Vision (44)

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
| Enable Image Translation | `enable_image_translation` | * Enable Image Translation; env `ENABLE_IMAGE_TRANSLATION` | `app.py`, `settings_rules.py` |
| Enable Refinement Output Mode | `enable_refinement_output_mode` | * Enable Refinement Output Mode | `progress_core.py`, `run_env.py` |
| Enable Video Output Mode | `enable_video_output_mode` | * Enable Video Output Mode | `run_env.py`, `settings_rules.py` |
| Enable Watermark Removal | `enable_watermark_removal` | * Image Translation & Vision API: Enable Watermark Removal; env `ENABLE_WATERMARK_REMOVAL` | `settings_schema_data.py` |
| Fuzzy OCR Chunk Dedupe | `vision_ocr_fuzzy_chunk_dedupe` | * Image Translation & Vision API: Fuzzy OCR Chunk Dedupe; env `VISION_OCR_FUZZY_CHUNK_DEDUPE` | `image_translator.py` |
| GTool Image Scan System Prompt | `gtool_filter_user_prompt` | * GTool Image Scan System Prompt | `other_settings.py` |
| GTool Image Scan User Prompt | `gtool_scan_user_prompt` | * GTool Image Scan User Prompt | `other_settings.py` |
| Hide Labels and Remove OCR Images | `hide_image_translation_label` | * Image Translation & Vision API: Hide Labels and Remove OCR Images; env `HIDE_IMAGE_TRANSLATION_LABEL` | `settings_schema_data.py` |
| Image Chunk Height | `image_chunk_height` | * Image Chunk Height; env `IMAGE_CHUNK_HEIGHT` | `image_translator.py` |
| Image Chunk Min Overlap Pixels | `image_chunk_min_overlap_pixels` | * Image Chunk Min Overlap Pixels; env `IMAGE_CHUNK_MIN_OVERLAP_PIXELS` | `image_translator.py` |
| Image Chunk Overlap | `image_chunk_overlap` | * Image Chunk Overlap; env `IMAGE_CHUNK_OVERLAP_PERCENT` | `owner_state.py`, `settings_schema_data.py` |
| Keep OCR Image | `vision_ocr_keep_images` | * Image Translation & Vision API: Keep OCR Image; env `VISION_OCR_KEEP_IMAGES` | `run_env.py`, `other_settings.py` |
| Max Image Dimension | `max_image_dimension` | * Max Image Dimension; env `MAX_IMAGE_DIMENSION` | `app.py`, `manga_settings_defaults.py` |
| Max Image Size Mb | `max_image_size_mb` | * Max Image Size Mb; env `MAX_IMAGE_SIZE_MB` | `run_env.py`, `settings_persistence.py` |
| Max Images per Chapter V2 | `max_images_per_chapter_v2` | * Max Images per Chapter V2; env `MAX_IMAGES_PER_CHAPTER` | `owner_state.py`, `settings_schema_data.py` |
| Optimize for OCR (Maintain Text Clarity) | `optimize_for_ocr` | * Advanced Options: Optimize for OCR (Maintain Text Clarity); env `OPTIMIZE_FOR_OCR`, `PRESERVE_ORIGINAL_FORMATOPTIMIZE_FOR_OCR` | `run_env.py`, `settings_persistence.py` |
| Output Mode | `output_mode` | Output Mode Text – Normal text translation Vision – Translate text from images (OCR) Image – Image generation output Video – Video generation outpu... | `TransateKRtoEN.py`, `direct_text_stream.py` |
| Output Resolution | `image_output_resolution` | * Image Translation & Vision API: Output Resolution; env `IMAGE_OUTPUT_RESOLUTION` | `other_settings.py` |
| Preserve Original Image Format | `preserve_original_format` | * Advanced Options: Preserve Original Image Format | `settings_persistence.py`, `other_settings.py` |
| Preserve Transparency (PNG/WebP Only) | `preserve_transparency` | * Advanced Options: Preserve Transparency (PNG/WebP Only); env `PRESERVE_TRANSPARENCY` | `run_env.py`, `settings_persistence.py` |
| Process Long Images (Web Novel Style) | `process_webnovel_images` | * Image Translation & Vision API: Process Long Images (Web Novel Style); env `PROCESS_WEBNOVEL_IMAGES` | `settings_schema_data.py` |
| Progressive Encoding (JPEG) | `progressive_encoding` | * Advanced Options: Progressive Encoding (JPEG); env `PROGRESSIVE_ENCODING` | `run_env.py`, `settings_persistence.py` |
| Save Cleaned Images | `save_cleaned_images` | * Image Translation & Vision API: Save Cleaned Images; env `SAVE_CLEANED_IMAGES` | `settings_schema_data.py` |
| Skip Translation | `vision_ocr_skip_translation` | * Image Translation & Vision API: Skip Translation; env `VISION_OCR_SKIP_TRANSLATION` | `run_env.py`, `other_settings.py` |
| Smart Line-boundary Chunking | `image_smart_chunking` | * Image Translation & Vision API: Smart Line-boundary Chunking; env `IMAGE_SMART_CHUNKING` | `image_translator.py` |
| Target Image Tokens | `target_image_tokens` | * Target Image Tokens; env `TARGET_IMAGE_TOKENS` | `run_env.py`, `settings_persistence.py` |
| Use {context} where chapter/image context or alt text should be inserted. The default keeps it at the end. | `vision_ocr_user_prompt` | * User Prompt: Use {context} where chapter/image context or alt text should be inserted. The default keeps it at the end.; env `VISION_OCR_USER_PRO... | `prompt_defaults.py`, `run_env.py` |
| Video Duration | `nanogpt_video_duration` | * Image Translation & Vision API: Video Duration; env `NANOGPT_VIDEO_DURATION` | `interactive_images_core.py`, `other_settings.py` |
| Video Resolution | `nanogpt_video_resolution` | * Image Translation & Vision API: Video Resolution; env `NANOGPT_VIDEO_RESOLUTION` | `interactive_images_core.py`, `other_settings.py` |
| Vision OCR Batch Size | `vision_ocr_batch_size` | Parallel Vision API requests for OCR chunks and EPUB/PDF image output. | `async_batch_core.py`, `run_env.py` |
| Vision OCR Combined Context Prompt | `vision_ocr_combined_context_prompt` | * Vision OCR Combined Context Prompt; env `VISION_OCR_COMBINED_CONTEXT_PROMPT` | `prompt_defaults.py`, `run_env.py` |
| Vision OCR Prompt | `vision_ocr_prompt` | * System Prompt: Vision OCR Prompt; env `VISION_OCR_PROMPT` | `run_env.py`, `other_settings.py` |
| Vision OCR Source Prepass | `vision_ocr_source_prepass` | * Vision OCR Source Prepass; env `VISION_OCR_SOURCE_PREPASS` | `run_env.py` |
| Vision OCR Translation User Prompt | `vision_ocr_translation_user_prompt` | * Vision OCR Translation User Prompt; env `VISION_OCR_TRANSLATION_USER_PROMPT` | `prompt_defaults.py`, `run_env.py` |
| Webnovel Min Height | `webnovel_min_height` | * Webnovel Min Height; env `WEBNOVEL_MIN_HEIGHT` | `image_translator.py` |

#### Extraction & Parsing > Glossary (89)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Active Glossary Prompt Profiles (not shown) | `active_glossary_prompt_profiles` | * Active Glossary Prompt Profiles | `glossary_document.py` |
| Add Additional Glossary | `add_additional_glossary` | Always include an external glossary file (CSV/JSON/TXT/PDF/MD) alongside the generated glossary when calling the API. | `app.py`, `glossary_name_check.py` |
| Add Minimal Glossary Pass | `glossary_add_minimal_pass` | Run the Minimal extractor first, then merge its entries into the Balanced/Full glossary in the same folder. | `glossary_progress_core.py`, `run_env.py` |
| Additional Glossary Path | `additional_glossary_path` | * Additional Glossary Path; env `ADDITIONAL_GLOSSARY_PATH` | `run_env.py`, `GlossaryManager_GUI.py` |
| Alias-aware Name Matching | `glossary_alias_aware_name_matching` | Uses raw-name containment to identify given-name/full-name aliases. | `run_env.py`, `settings_persistence.py` |
| Append Glossary Prompt | `append_glossary_prompt` | * Glossary Append Format: Append Glossary Prompt; env `APPEND_GLOSSARY_PROMPT` | `app.py`, `async_batch_core.py` |
| Append Glossary to System Prompt | `append_glossary` | Send the current glossary to the model with every request. | `image_job.py`, `metadata_batch_translator.py` |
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
| Earlier Relations Shown | `glossary_relations_history_mode` | What the translation prompt shows when a relation changed: Previous one only (default): Ha-rin: Enemy [formerly Best Friend] Full history: Ha-rin:... | `metadata_batch_translator.py`, `relations_tracking.py` |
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
| Single Pass Glossary Header Prompt | `single_pass_glossary_header_prompt` | * Single Pass Glossary Header Prompt; env `SINGLE_PASS_GLOSSARY_HEADER_PROMPT` | `async_batch_core.py`, `run_env.py` |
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

#### Extraction & Parsing > QA Scanner (148)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Additional Characters to Exclude from Detection | `qa_scanner_settings.excluded_characters` | * Foreign Character Detection: Additional Characters to Exclude from Detection | `config_store.py`, `qa_scan_runtime.py` |
| AI Artifact Patterns | `qa_scanner_settings.ai_artifact_patterns` | * AI Artifact Patterns; env `QA_AI_ARTIFACT_PATTERNS_JSON` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Artifact Patterns Are Regex | `qa_scanner_settings.ai_artifact_patterns_are_regex` | * AI Artifact Patterns Are Regex; env `QA_AI_ARTIFACT_PATTERNS_ARE_REGEX` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Hunter Enabled | `ai_hunter_config.enabled` | * AI Hunter Enabled | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| AI image redo prompt (the Fix this image request) | `qa_scanner_settings.ai_image_redo_prompt` | * AI image redo prompt (the Fix this image request) | `prompt_defaults.py` |
| AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes) | `qa_scanner_settings.check_ai_image_review` | * AI Truncation Detector — API Settings: AI Image Review (checks the Interactive Images pictures against the characters and for drawing mistakes) | `qa_image_review_core.py`, `qa_scan_runtime.py` |
| AI image review picture prompt (one per picture, {pictures}) | `qa_scanner_settings.ai_image_review_picture_prompt` | * AI image review picture prompt (one per picture, {pictures}) | `prompt_defaults.py` |
| AI image review prompt (one request per chapter) | `qa_scanner_settings.ai_image_review_prompt` | * AI image review prompt (one request per chapter) | `prompt_defaults.py` |
| AI Truncation API Key | `qa_scanner_settings.ai_truncation_api_key` | * AI Truncation API Key | `QA_Scanner_GUI.py` |
| AI Truncation Detection (uses your API to detect truncated chapters) | `qa_scanner_settings.check_ai_truncation_detection` | * Additional Checks: AI Truncation Detection (uses your API to detect truncated chapters); env `QA_CHECK_AI_TRUNCATION_DETECTION` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| AI Truncation Endpoint URL | `qa_scanner_settings.ai_truncation_endpoint_url` | * AI Truncation Endpoint URL | `QA_Scanner_GUI.py` |
| AI Truncation Prompt Role | `qa_scanner_settings.ai_truncation_prompt_role` | * AI Truncation Prompt Role | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| API Call Delay | `qa_scanner_settings.ai_truncation_api_call_delay` | -1 = use global API call delay (and its range) A range like 5-7 waits a random time between the two before each call | `qa_image_review_core.py`, `scan_html_folder.py` |
| API Call Delay | `qa_scanner_settings.ai_truncation_api_call_delay_max` | -1 = use global API call delay (and its range) A range like 5-7 waits a random time between the two before each call | `QA_Scanner_GUI.py` |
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
| Character Threshold (%) | `ai_hunter_config.thresholds.character` | * Character Threshold (%) | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Character Weight | `ai_hunter_config.weights.character` | * Character Weight | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Check ?! punctuation mismatches (compares with source file) | `qa_scanner_settings.check_punctuation_mismatch` | * Detection Options: Check ?! punctuation mismatches (compares with source file); env `QA_CHECK_PUNCTUATION_MISMATCH` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Check All Pairs | `qa_scanner_settings.custom_mode_settings.check_all_pairs` | * Check All Pairs | `qa_scan_runtime.py`, `scan_html_folder.py` |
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
| Consecutive Chapters | `qa_scanner_settings.custom_mode_settings.consecutive_chapters` | * Consecutive Chapters | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Counting Mode | `qa_scanner_settings.counting_mode` | * Word Count Analysis: Counting Mode; env `QA_EXACT_CHAR_COUNT`, `QA_USE_WORD_COUNT` | `qa_scan_runtime.py`, `QA_Scanner_GUI.py` |
| Cross-reference Word Counts with Original Source File | `qa_scanner_settings.check_word_count_ratio` | * Word Count Analysis: Cross-reference Word Counts with Original Source File; env `QA_CHECK_WORD_COUNT_RATIO` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Custom Output Suffixes | `qa_scanner_settings.custom_output_suffixes` | * Custom Output Suffixes | `qa_scan_runtime.py`, `QA_Scanner_GUI.py` |
| Danish | `ai_hunter_config.language_detection.languages.danish` | * Danish | `ai_hunter_enhanced.py` |
| Detect chapters where all text is inside a single <h1>-<h6> tag | `qa_scanner_settings.check_all_text_in_header` | * Additional Checks: Detect chapters where all text is inside a single <h1>-<h6> tag; env `QA_CHECK_ALL_TEXT_IN_HEADER` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Detect invalid/custom HTML tags missing or invisible in translation | `qa_scanner_settings.check_invalid_tag_mismatch` | * Additional Checks: Detect invalid/custom HTML tags missing or invisible in translation; env `QA_CHECK_INVALID_TAG_MISMATCH` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Detect Unexpected Extra Headers (H1-h6 Tags) | `qa_scanner_settings.check_multiple_headers` | Compares the translated file's header count with its matched source. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Detection Mode | `ai_hunter_config.detection_mode` | * Detection Mode | `ai_hunter_enhanced.py`, `other_settings.py` |
| Disable Temperature Change | `ai_hunter_config.disable_temperature_change` | * Disable Temperature Change | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Dutch | `ai_hunter_config.language_detection.languages.dutch` | * Dutch | `ai_hunter_enhanced.py` |
| Emoticon Patterns | `qa_scanner_settings.emoticon_patterns` | * Emoticon Patterns; env `QA_EMOTICON_PATTERNS_JSON` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Emoticon Patterns Are Regex | `qa_scanner_settings.emoticon_patterns_are_regex` | * Emoticon Patterns Are Regex; env `QA_EMOTICON_PATTERNS_ARE_REGEX` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Enable Performance Cache (Speeds Up Duplicate Detection) | `qa_scanner_settings.cache_enabled` | * Performance Cache Settings: Enable Performance Cache (Speeds Up Duplicate Detection); env `QA_CACHE_ENABLED` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| English | `ai_hunter_config.language_detection.languages.english` | * English | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Exact Threshold (%) | `ai_hunter_config.thresholds.exact` | * Exact Threshold (%) | `ai_hunter_enhanced.py`, `QA_Scanner_GUI.py` |
| Exact Weight | `ai_hunter_config.weights.exact` | * Exact Weight | `ai_hunter_enhanced.py`, `QA_Scanner_GUI.py` |
| Exclude ruby annotation tags (ruby / rb / rt) from foreign character detection | `qa_scanner_settings.exclude_ruby_tags` | Ignore text inside ruby, rb, rt, rp and rtc tags when counting foreign characters. | `TransateKRtoEN.py`, `run_env.py` |
| Finnish | `ai_hunter_config.language_detection.languages.finnish` | * Finnish | `ai_hunter_enhanced.py` |
| Flag excess punctuation (more ? or ! than source) | `qa_scanner_settings.flag_excess_punctuation` | * Detection Options: Flag excess punctuation (more ? or ! than source); env `QA_FLAG_EXCESS_PUNCTUATION` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Flag If Excess > | `qa_scanner_settings.excess_punctuation_threshold` | * Detection Options: Flag If Excess >; env `QA_EXCESS_PUNCTUATION_THRESHOLD` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Flag If Lost > | `qa_scanner_settings.punctuation_loss_threshold` | * Detection Options: Flag If Lost >; env `QA_PUNCTUATION_LOSS_THRESHOLD` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Flags HTML Files Missing Header Tags (H1-h6) | `qa_scanner_settings.check_missing_header_tags` | * Additional Checks: Flags HTML Files Missing Header Tags (H1-h6); env `QA_CHECK_MISSING_HEADER_TAGS` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| French | `ai_hunter_config.language_detection.languages.french` | * French | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| German | `ai_hunter_config.language_detection.languages.german` | * German | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Hindi | `ai_hunter_config.language_detection.languages.hindi` | * Hindi | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Ignore Case | `ai_hunter_config.preprocessing.ignore_case` | * Ignore Case | `ai_hunter_enhanced.py` |
| Ignore excess quotation marks (only flag missing marks) | `qa_scanner_settings.ignore_excess_quotation_marks` | Only reports quotation-count differences when the translated output contains fewer quotation marks than the source. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Italian | `ai_hunter_config.language_detection.languages.italian` | * Italian | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Japanese | `ai_hunter_config.language_detection.languages.japanese` | * Japanese | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Korean | `ai_hunter_config.language_detection.languages.korean` | * Korean | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Language Detection Enabled | `ai_hunter_config.language_detection.enabled` | * Language Detection Enabled | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Max Length Ratio | `ai_hunter_config.edge_filters.max_length_ratio` | * Max Length Ratio | `ai_hunter_enhanced.py` |
| Max Ratio (Normalized) | `qa_scanner_settings.word_count_max_ratio` | * Report Settings: Max Ratio (Normalized) | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| Maximum Parallel Workers | `ai_hunter_config.ai_hunter_max_workers` | * Scanner Performance Settings: Maximum Parallel Workers; env `AI_HUNTER_MAX_WORKERS` | `ai_hunter_enhanced.py`, `run_env.py` |
| Maximum Surplus Tags Allowed (0-1) | `qa_scanner_settings.sdlxliff_tag_surplus_tolerance` | Allows this percentage of extra output p and h1-h6 tags relative to the source. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Methods Required | `ai_hunter_config.multi_method_requirements.methods_required` | * Methods Required | `ai_hunter_enhanced.py` |
| Min Duplicate Word Count | `qa_scanner_settings.custom_mode_settings.min_duplicate_word_count` | * Min Duplicate Word Count | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Min Length Ratio | `ai_hunter_config.edge_filters.min_length_ratio` | * Min Length Ratio | `ai_hunter_enhanced.py` |
| Min Methods | `ai_hunter_config.multi_method_requirements.min_methods` | * Min Methods | `ai_hunter_enhanced.py` |
| Min Ratio (Normalized) | `qa_scanner_settings.word_count_min_ratio` | * Report Settings: Min Ratio (Normalized) | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| Min Text Length | `ai_hunter_config.edge_filters.min_text_length` | * Min Text Length | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Min Text Length | `qa_scanner_settings.custom_mode_settings.min_text_length` | * Min Text Length | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Minhash Threshold | `qa_scanner_settings.custom_mode_settings.thresholds.minhash_threshold` | * Minhash Threshold | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Minimum File Length (Characters) | `qa_scanner_settings.min_file_length` | * File Processing: Minimum File Length (Characters); env `QA_MIN_FILE_LENGTH` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Minimum source tags retained (0-1, 1 = strict) | `qa_scanner_settings.sdlxliff_tag_retention_threshold` | Allows this percentage of extra output p and h1-h6 tags relative to the source. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Minimum Text Length for Spacing Check (Characters) | `qa_scanner_settings.min_text_length_for_spacing` | * File Processing: Minimum Text Length for Spacing Check (Characters) | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| Model | `qa_scanner_settings.ai_truncation_model` | * AI Truncation Detector — API Settings: Model | `QA_Scanner_GUI.py` |
| Multi-dialogue Mode (Ignore Adjacent Missing Endings) | `qa_scanner_settings.ignore_consecutive_missing_quotations` | Suppresses missing-ending warnings when they occur in two or more consecutive paragraphs (pN, pN+1, ...). | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Normalize Unicode | `ai_hunter_config.preprocessing.normalize_unicode` | * Normalize Unicode | `ai_hunter_enhanced.py` |
| Norwegian | `ai_hunter_config.language_detection.languages.norwegian` | * Norwegian | `ai_hunter_enhanced.py` |
| Only Check for Incomplete Quotations | `qa_scanner_settings.only_check_incomplete_quotations` | Only flags paragraphs with an unmatched ending quotation and skips the source/output quotation-count comparison. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Output Tokens | `qa_scanner_settings.ai_truncation_max_tokens` | -1 = use global output token limit | `QA_Scanner_GUI.py` |
| Pattern Threshold (%) | `ai_hunter_config.thresholds.pattern` | * Pattern Threshold (%) | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Pattern Weight | `ai_hunter_config.weights.pattern` | * Pattern Weight | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Polish | `ai_hunter_config.language_detection.languages.polish` | * Polish | `ai_hunter_enhanced.py` |
| Portuguese | `ai_hunter_config.language_detection.languages.portuguese` | * Portuguese | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Prompt sent to your AI model for each chapter check | `qa_scanner_settings.ai_truncation_prompt` | * Prompt sent to your AI model for each chapter check | `scan_html_folder.py`, `QA_Scanner_GUI.py` |
| QA Text File Mode | `qa_text_file_mode` | * QA Text File Mode | `QA_Scanner_GUI.py` |
| Quick Scan Sample Size | `qa_scanner_settings.quick_scan_sample_size` | Duplicate check sample size in characters. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Redo failed pictures once (the Fix this image request) | `qa_scanner_settings.ai_image_review_redo` | * AI Truncation Detector — API Settings: Redo failed pictures once (the Fix this image request) | `qa_image_review_core.py`, `qa_scan_runtime.py` |
| Remove Extra Whitespace | `ai_hunter_config.preprocessing.remove_extra_whitespace` | * Remove Extra Whitespace | `ai_hunter_enhanced.py` |
| Remove HTML Spacing | `ai_hunter_config.preprocessing.remove_html_spacing` | * Remove HTML Spacing | `ai_hunter_enhanced.py` |
| Report Format | `qa_scanner_settings.report_format` | * Report Format; env `QA_REPORT_FORMAT` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Retry Attempts | `ai_hunter_config.retry_attempts` | * Retry Attempts | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Russian | `ai_hunter_config.language_detection.languages.russian` | * Russian | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Sample Size | `ai_hunter_config.sample_size` | Duplicate check sample size in characters. | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Sample Size | `qa_scanner_settings.custom_mode_settings.sample_size` | Duplicate check sample size in characters. | `qa_scan_runtime.py`, `scan_html_folder.py` |
| SDLXLIFF Min Source Paragraph Tags | `qa_scanner_settings.sdlxliff_min_source_paragraph_tags` | Skips this SDLXLIFF tag-count check when the source file contains fewer non-empty and text-unit tags than this value. | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Semantic | `qa_scanner_settings.custom_mode_settings.thresholds.semantic` | * Semantic | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Semantic Threshold (%) | `ai_hunter_config.thresholds.semantic` | * Semantic Threshold (%) | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Semantic Weight | `ai_hunter_config.weights.semantic` | * Semantic Weight | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Show Cache Hit/miss Statistics After Scan | `qa_scanner_settings.cache_show_stats` | * Performance Cache Settings: Show Cache Hit/miss Statistics After Scan | `qa_scan_runtime.py`, `settings_persistence.py` |
| Silent truncation detection (compares tail paragraphs via back-translation + embeddings) | `qa_scanner_settings.check_silent_truncation` | * Additional Checks: Silent truncation detection (compares tail paragraphs via back-translation + embeddings); env `QA_CHECK_SILENT_TRUNCATION` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Similarity | `qa_scanner_settings.custom_mode_settings.thresholds.similarity` | * Similarity | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Skip Stylistic Quotes and Possessive Apostrophes | `qa_scanner_settings.skip_stylistic_single_quotes` | Excludes balanced straight pairs such as 'Naught' and "honey", plus trailing possessive apostrophes such as Girls', protagonists', and ladies’, fro... | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Source Language (For Word-count Multiplier) | `qa_scanner_settings.source_language` | * Foreign Character Detection: Source Language (For Word-count Multiplier); env `QA_SOURCE_LANGUAGE` | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Spanish | `ai_hunter_config.language_detection.languages.spanish` | * Spanish | `ai_hunter_enhanced.py`, `scan_html_folder.py` |
| Structural | `qa_scanner_settings.custom_mode_settings.thresholds.structural` | * Structural | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Structural Threshold (%) | `ai_hunter_config.thresholds.structural` | * Structural Threshold (%) | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Structural Weight | `ai_hunter_config.weights.structural` | * Structural Weight | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Swedish | `ai_hunter_config.language_detection.languages.swedish` | * Swedish | `ai_hunter_enhanced.py` |
| Tail Characters to Send | `qa_scanner_settings.ai_truncation_tail_chars` | * Additional Checks: Tail Characters to Send | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Target Language | `ai_hunter_config.language_detection.target_language` | * Target Language | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Target Language | `qa_scanner_settings.target_language` | * Foreign Character Detection: Target Language; env `QA_TARGET_LANGUAGE` | `TransateKRtoEN.py`, `qa_scan_runtime.py` |
| Temperature | `qa_scanner_settings.ai_truncation_temperature` | -1 = use global temperature | `QA_Scanner_GUI.py` |
| Text Threshold (%) | `ai_hunter_config.thresholds.text` | * Text Threshold (%) | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Text Weight | `ai_hunter_config.weights.text` | * Text Weight | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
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
| Word Overlap | `qa_scanner_settings.custom_mode_settings.thresholds.word_overlap` | * Word Overlap | `qa_scan_runtime.py`, `scan_html_folder.py` |
| Word-count Multipliers (Per Language) | `qa_scanner_settings.word_count_multipliers` | Allows this percentage of extra output p and h1-h6 tags relative to the source. | `qa_scan_runtime.py`, `scan_html_folder.py` |

#### Extraction & Parsing > Manga (164)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Aggressively Drop Very Short ASCII Tokens (Legacy) | `manga_settings.ocr.english_exclude_short_tokens` | * OCR: Aggressively Drop Very Short ASCII Tokens (Legacy) | `manga_settings_defaults.py`, `manga_translator.py` |
| Algorithm | `manga_settings.font_sizing.algorithm` | * Algorithm | `manga_env.py`, `manga_settings_defaults.py` |
| All Iterations | `manga_settings.all_iterations` | * Inpainting: All Iterations | `manga_settings_defaults.py`, `manga_translator.py` |
| API Timeout | `manga_settings.cloud_timeout` | * Replicate API: API Timeout | `manga_settings_defaults.py`, `manga_translator.py` |
| Auto Fit Style | `manga_settings.rendering.auto_fit_style` | * Auto Fit Style | `app.py`, `manga_env.py` |
| Auto Iterations (automatically set values based on OCR provider and B&W vs Color) | `manga_settings.auto_iterations` | * Inpainting: Auto Iterations (automatically set values based on OCR provider and B&W vs Color) | `app.py`, `manga_translator.py` |
| Auto Max Size | `manga_settings.rendering.auto_max_size` | * Auto Max Size | `app.py`, `manga_env.py` |
| Auto Min Size | `manga_settings.rendering.auto_min_size` | * Auto Min Size | `app.py`, `manga_env.py` |
| Auto-convert local models to ONNX for faster inference (recommended) | `manga_settings.advanced.auto_convert_to_onnx` | * Advanced: Auto-convert local models to ONNX for faster inference (recommended) | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Auto-detect Image Quality Issues | `manga_settings.preprocessing.auto_detect_quality` | * Preprocessing: Auto-detect Image Quality Issues | `app.py`, `manga_settings_defaults.py` |
| Automatically cleanup models after translation to free RAM | `manga_settings.advanced.auto_cleanup_models` | * Advanced: Automatically cleanup models after translation to free RAM | `app.py`, `bubble_detector.py` |
| Bubble Size Factor | `manga_settings.font_sizing.bubble_size_factor` | * Bubble Size Factor | `app.py`, `manga_env.py` |
| Chunk Height | `manga_settings.preprocessing.chunk_height` | * Preprocessing: Chunk Height | `app.py`, `local_inpainter.py` |
| Chunk Overlap | `manga_settings.preprocessing.chunk_overlap` | * Preprocessing: Chunk Overlap | `local_inpainter.py`, `manga_settings_defaults.py` |
| Cloud Inpaint Model | `manga_settings.cloud_inpaint_model` | * Cloud Inpaint Model | `manga_settings_defaults.py`, `manga_translator.py` |
| Cloud OCR Confidence | `manga_settings.ocr.cloud_ocr_confidence` | 0 = accept all (recommended, like comic-translate) Higher values filter low-confidence cloud OCR results | `manga_settings_defaults.py`, `manga_translator.py` |
| Cloud OCR Confidence | `manga_settings.ocr.confidence_threshold` | 0 = accept all (recommended, like comic-translate) Higher values filter low-confidence cloud OCR results | `manga_settings_defaults.py`, `manga_translator.py` |
| Concise Pipeline Logs (Reduce Noise) | `manga_settings.advanced.concise_logs` | * Advanced: Concise Pipeline Logs (Reduce Noise) | `manga_env.py`, `manga_translator.py` |
| Confidence | `manga_settings.ocr.bubble_confidence` | * OCR: Confidence | `app.py`, `manga_editor_core.py` |
| Contrast Adjustment | `manga_settings.preprocessing.contrast_threshold` | * Preprocessing: Contrast Adjustment | `manga_settings_defaults.py`, `manga_translator.py` |
| Convert in background (non-blocking; switches to ONNX when ready) | `manga_settings.advanced.auto_convert_to_onnx_background` | * Advanced: Convert in background (non-blocking; switches to ONNX when ready) | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Crop Margin | `manga_settings.advanced.hd_strategy_crop_margin` | * Preprocessing: Crop Margin | `app.py`, `local_inpainter.py` |
| Crop Trigger Size | `manga_settings.advanced.hd_strategy_crop_trigger_size` | * Preprocessing: Crop Trigger Size | `app.py`, `local_inpainter.py` |
| Custom Model Path | `manga_settings.ocr.custom_model_path` | * Custom Model Path | `manga_translator.py`, `manga_settings_dialog.py` |
| Denoise Strength | `manga_settings.preprocessing.denoise_strength` | * Preprocessing: Denoise Strength | `app.py`, `manga_settings_defaults.py` |
| Detection Mode | `manga_settings.ocr.text_detection_mode` | * OCR: Detection Mode | `manga_settings_defaults.py`, `manga_translator.py` |
| Detector Type | `manga_settings.ocr.detector_type` | * Detector Type | `app.py`, `manga_editor_core.py` |
| Dilation Iterations | `manga_settings.dilation_iterations` | * Dilation Iterations | `manga_settings_defaults.py` |
| Disable local inpainter worker process (may reduce concurrency issues) | `manga_settings.inpainting.disable_worker_process` | * Advanced: Disable local inpainter worker process (may reduce concurrency issues) | `manga_translator.py`, `run_env.py` |
| Empty Bubbles | `manga_settings.empty_bubble_dilation_iterations` | * Inpainting: Empty Bubbles | `app.py`, `manga_settings_defaults.py` |
| Empty Bubbles | `manga_settings.ocr.detect_empty_bubbles` | * OCR: Empty Bubbles | `ImageRenderer.py`, `app.py` |
| Enable AI-powered Bubble Detection (Overrides Traditional Merging) | `manga_settings.ocr.bubble_detection_enabled` | * OCR: Enable AI-powered Bubble Detection (Overrides Traditional Merging) | `app.py`, `manga_editor_core.py` |
| Enable Automatic Manga Format Detection (Reading Direction) | `manga_settings.advanced.format_detection` | * Advanced: Enable Automatic Manga Format Detection (Reading Direction) | `app.py`, `manga_settings_defaults.py` |
| Enable Automatic Rotation Correction for Tilted Text | `manga_settings.ocr.enable_rotation_correction` | * OCR: Enable Automatic Rotation Correction for Tilted Text | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Enable automatic tiling for inpainting (processes large images in tiles) | `manga_settings.preprocessing.inpaint_tiling_enabled` | * Preprocessing: Enable automatic tiling for inpainting (processes large images in tiles) | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Enable automatic tiling for inpainting (processes large images in tiles) | `manga_settings.tiling.enabled` | * Preprocessing: Enable automatic tiling for inpainting (processes large images in tiles) | `app.py`, `discord_bot.py` |
| Enable Debug Mode (Verbose Logging) | `manga_settings.advanced.debug_mode` | * Advanced: Enable Debug Mode (Verbose Logging) | `app.py`, `manga_integration.py` |
| Enable Experimental Editing Tools (Brush, Eraser) | `experimental_translate_all` | * Advanced: Enable Experimental Editing Tools (Brush, Eraser) | `manga_env.py`, `manga_image_preview.py` |
| Enable fallback OCR for empty blocks (Azure only) | `manga_settings.ocr.enable_fallback_ocr` | When enabled, if RT-DETR detects text bubbles but Azure OCR finds no text, the system will re-run OCR on those specific regions with padding and up... | `manga_settings_defaults.py`, `manga_translator.py` |
| Enable Image Preprocessing | `manga_settings.preprocessing.enabled` | * Enable Image Preprocessing | `app.py`, `discord_bot.py` |
| Enable Inpainting Cache (Speeds Up Repeated Processing) | `manga_settings.inpainting.enable_cache` | * Advanced: Enable Inpainting Cache (Speeds Up Repeated Processing) | `app.py`, `manga_settings_defaults.py` |
| Enable OCR Batching (Independent of Translation Batching) | `manga_settings.ocr.ocr_batch_enabled` | * Enable OCR Batching (Independent of Translation Batching) | `manga_settings_defaults.py`, `manga_translator.py` |
| Enable parallel panel translation (process multiple images concurrently) | `manga_settings.advanced.parallel_panel_translation` | * Advanced: Enable parallel panel translation (process multiple images concurrently) | `app.py`, `bubble_detector.py` |
| Enable Parallel Processing | `manga_settings.advanced.parallel_processing` | * Advanced: Enable Parallel Processing | `app.py`, `manga_env.py` |
| Enable Parallel Rendering (Per-region Overlays) | `manga_settings.advanced.render_parallel` | * Advanced: Enable Parallel Rendering (Per-region Overlays) | `manga_translator.py`, `manga_settings_dialog.py` |
| Enable RAM Cap | `manga_settings.advanced.ram_cap_enabled` | * Advanced: Enable RAM Cap | `manga_settings_defaults.py`, `manga_translator.py` |
| Enable ROI-based OCR locality and batching (uses bubble detection) | `manga_settings.ocr.roi_locality_enabled` | * Enable ROI-based OCR locality and batching (uses bubble detection) | `manga_settings_defaults.py`, `manga_translator.py` |
| English Exclude Threshold | `manga_settings.ocr.english_exclude_threshold` | * OCR: English Exclude Threshold | `manga_settings_defaults.py`, `manga_translator.py` |
| Exclude Primarily English Text (Tunable Threshold) | `manga_settings.ocr.exclude_english_text` | * OCR: Exclude Primarily English Text (Tunable Threshold) | `manga_settings_defaults.py`, `manga_translator.py` |
| Fixed Font Size | `manga_settings.rendering.fixed_font_size` | * Fixed Font Size | `manga_settings_dialog.py` |
| Font Scale | `manga_settings.rendering.font_scale` | * Font Scale | `manga_settings_dialog.py` |
| Font Size Mode | `manga_settings.rendering.font_size_mode` | * Font Size Mode | `app.py`, `manga_settings_dialog.py` |
| Force deep model cleanup after every image (slowest, lowest RAM) | `manga_settings.advanced.force_deep_cleanup_each_image` | * Advanced: Force deep model cleanup after every image (slowest, lowest RAM) | `manga_settings_dialog.py` |
| Format | `manga_settings.compression.format` | * Preprocessing: Format | `image_translator.py`, `manga_env.py` |
| Free Text | `manga_settings.free_text_dilation_iterations` | * Inpainting: Free Text | `app.py`, `manga_settings_defaults.py` |
| Free Text | `manga_settings.ocr.detect_free_text` | * OCR: Free Text | `app.py`, `manga_editor_core.py` |
| Gate Floor Over Baseline (MB) | `manga_settings.advanced.ram_min_floor_over_baseline_mb` | * Advanced: Gate Floor Over Baseline (MB) | `manga_settings_defaults.py`, `manga_translator.py` |
| Gate Timeout (Sec) | `manga_settings.advanced.ram_gate_timeout_sec` | * Advanced: Gate Timeout (Sec) | `manga_settings_defaults.py`, `manga_translator.py` |
| Inference Steps (SD Only) | `manga_settings.cloud_inference_steps` | * Replicate API: Inference Steps (SD Only) | `manga_settings_defaults.py`, `manga_translator.py` |
| Inpainting Concurrency | `manga_settings.inpainting.batch_size` | * Advanced: Inpainting Concurrency | `app.py`, `discord_bot.py` |
| Inpainting Prompt | `manga_settings.cloud_inpaint_prompt` | * Replicate API: Inpainting Prompt | `manga_settings_defaults.py`, `manga_translator.py` |
| JPEG Quality | `manga_settings.compression.jpeg_quality` | * Preprocessing: JPEG Quality | `manga_env.py`, `manga_integration.py` |
| Kernel Size | `manga_settings.dilation_kernel_size` | * Inpainting: Kernel Size | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Language Hints | `manga_settings.ocr.language_hints` | * OCR: Language Hints | `google_vision_rest.py`, `manga_models.py` |
| Line Spacing | `manga_settings.font_sizing.line_spacing` | * Line Spacing | `app.py`, `manga_env.py` |
| Local Method | `manga_settings.inpainting.local_method` | * Local Method | `app.py`, `manga_env.py` |
| Manga Bg Opacity | `manga_bg_opacity` | * Manga Bg Opacity; env `MANGA_BG_OPACITY` | `app.py`, `manga_env.py` |
| Manga Bg Reduction | `manga_bg_reduction` | * Manga Bg Reduction; env `MANGA_BG_REDUCTION` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Bg Style | `manga_bg_style` | * Manga Bg Style; env `MANGA_BG_STYLE` | `app.py`, `manga_env.py` |
| Manga Constrain to Bubble | `manga_constrain_to_bubble` | * Manga Constrain to Bubble; env `MANGA_CONSTRAIN_TO_BUBBLE` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Create Subfolder | `manga_create_subfolder` | * Manga Create Subfolder; env `MANGA_CREATE_SUBFOLDER` | `run_env.py` |
| Manga Custom Image Edit Model Path | `manga_custom_image_edit_model_path` | * Manga Custom Image Edit Model Path | `translator_gui.py` |
| Manga Custom-image-edit Model Path | `manga_custom-image-edit_model_path` | * Manga Custom-image-edit Model Path | `manga_env.py`, `manga_integration.py` |
| Manga Disable Inpaint Performance Mode | `manga_disable_inpaint_performance_mode` | * Manga Disable Inpaint Performance Mode | `local_inpainter.py`, `manga_editor_core.py` |
| Manga Font Path | `manga_font_path` | * Manga Font Path; env `MANGA_FONT_PATH` | `manga_env.py`, `manga_models.py` |
| Manga Font Size | `manga_font_size` | * Manga Font Size; env `MANGA_FONT_SIZE` | `app.py`, `manga_env.py` |
| Manga Font Size Mode | `manga_font_size_mode` | * Manga Font Size Mode; env `MANGA_FONT_SIZE_MODE` | `app.py`, `manga_env.py` |
| Manga Font Size Multiplier | `manga_font_size_multiplier` | * Manga Font Size Multiplier; env `MANGA_FONT_SIZE_MULTIPLIER` | `app.py`, `manga_env.py` |
| Manga Font Style | `manga_font_style` | * Manga Font Style; env `MANGA_FONT_STYLE` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Force Caps Lock | `manga_force_caps_lock` | * Manga Force Caps Lock; env `MANGA_FORCE_CAPS_LOCK` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Free Text Only Bg Opacity | `manga_free_text_only_bg_opacity` | * Manga Free Text Only Bg Opacity; env `MANGA_FREE_TEXT_ONLY_BG_OPACITY` | `app.py`, `manga_editor_core.py` |
| Manga Full Page Context | `manga_full_page_context` | * Manga Full Page Context; env `MANGA_FULL_PAGE_CONTEXT` | `manga_editor_core.py`, `manga_env.py` |
| Manga Full Page Context Prompt | `manga_full_page_context_prompt` | * Manga Full Page Context Prompt; env `MANGA_FULL_PAGE_CONTEXT_PROMPT_LEN` | `manga_env.py`, `manga_integration.py` |
| Manga Inpaint Dilation | `manga_inpaint_dilation` | * Manga Inpaint Dilation; env `MANGA_INPAINT_DILATION` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Inpaint Passes | `manga_inpaint_passes` | * Manga Inpaint Passes; env `MANGA_INPAINT_PASSES` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Inpaint Quality | `manga_inpaint_quality` | * Manga Inpaint Quality; env `MANGA_INPAINT_QUALITY` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Local Inpaint Model | `manga_local_inpaint_model` | * Manga Local Inpaint Model | `ImageRenderer.py`, `manga_editor_core.py` |
| Manga Max Font Size | `manga_max_font_size` | * Manga Max Font Size; env `MANGA_MAX_FONT_SIZE` | `app.py`, `manga_env.py` |
| Manga OCR Prompt | `manga_ocr_prompt` | * Manga OCR Prompt; env `MANGA_OCR_PROMPT_LEN` | `manga_env.py`, `manga_integration.py` |
| Manga Output Token Limit | `manga_settings.manual_edit.manga_output_token_limit` | * Manga Output Token Limit | `manga_editor_core.py`, `manga_integration.py` |
| Manga Shadow Blur | `manga_shadow_blur` | * Manga Shadow Blur; env `MANGA_SHADOW_BLUR` | `app.py`, `manga_env.py` |
| Manga Shadow Color | `manga_shadow_color` | * Manga Shadow Color; env `MANGA_SHADOW_COLOR` | `app.py`, `manga_env.py` |
| Manga Shadow Enabled | `manga_shadow_enabled` | * Manga Shadow Enabled; env `MANGA_SHADOW_ENABLED` | `app.py`, `manga_env.py` |
| Manga Shadow Offset X | `manga_shadow_offset_x` | * Manga Shadow Offset X; env `MANGA_SHADOW_OFFSET_X` | `app.py`, `manga_env.py` |
| Manga Shadow Offset Y | `manga_shadow_offset_y` | * Manga Shadow Offset Y; env `MANGA_SHADOW_OFFSET_Y` | `app.py`, `manga_env.py` |
| Manga Skip Inpainting | `manga_skip_inpainting` | * Manga Skip Inpainting; env `MANGA_SKIP_INPAINTING` | `ImageRenderer.py`, `app.py` |
| Manga Strict Text Wrapping | `manga_strict_text_wrapping` | * Manga Strict Text Wrapping; env `MANGA_STRICT_TEXT_WRAPPING` | `manga_env.py`, `manga_settings_defaults.py` |
| Manga Text Color | `manga_text_color` | * Manga Text Color; env `MANGA_TEXT_COLOR` | `app.py`, `manga_env.py` |
| Manga Visual Context Enabled | `manga_visual_context_enabled` | * Manga Visual Context Enabled; env `MANGA_VISUAL_CONTEXT_ENABLED` | `manga_editor_core.py`, `manga_env.py` |
| Mask Dilation | `manga_settings.mask_dilation` | * Inpainting: Mask Dilation | `app.py`, `manga_settings_defaults.py` |
| Max Concurrent Panels | `manga_settings.advanced.panel_max_workers` | * Advanced: Max Concurrent Panels | `app.py`, `bubble_detector.py` |
| Max Detections | `manga_settings.ocr.bubble_max_detections_yolo` | * OCR: Max Detections | `app.py`, `bubble_detector.py` |
| Max Dimension | `manga_settings.preprocessing.max_image_dimension` | * Preprocessing: Max Dimension | `app.py`, `manga_settings_defaults.py` |
| Max Lines | `manga_settings.font_sizing.max_lines` | * Max Lines | `app.py`, `manga_env.py` |
| Max RAM (MB) | `manga_settings.advanced.ram_cap_mb` | * Advanced: Max RAM (MB) | `manga_settings_defaults.py`, `manga_translator.py` |
| Max Total Pixels | `manga_settings.preprocessing.max_image_pixels` | * Preprocessing: Max Total Pixels | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Max Workers | `manga_settings.advanced.max_workers` | Maximum worker threads. | `ImageRenderer.py`, `app.py` |
| Merge Distance | `manga_settings.ocr.merge_nearby_threshold` | * OCR: Merge Distance | `manga_settings_defaults.py`, `manga_translator.py` |
| Merge Multiplier | `manga_settings.ocr.azure_merge_multiplier` | * OCR: Merge Multiplier | `manga_settings_defaults.py`, `manga_translator.py` |
| Method | `manga_settings.inpainting.method` | * Method | `app.py`, `image_translator.py` |
| Min Chars to Exclude as English | `manga_settings.ocr.english_exclude_min_chars` | * OCR: Min Chars to Exclude as English | `manga_settings_defaults.py`, `manga_translator.py` |
| Min Region Size | `manga_settings.ocr.min_region_size` | 0 = disabled, 32-50 = recommended range | `manga_settings_defaults.py`, `manga_translator.py` |
| Min ROI Area | `manga_settings.ocr.roi_min_area_px` | * OCR: Min ROI Area | `manga_translator.py`, `manga_settings_dialog.py` |
| Min ROI Side | `manga_settings.ocr.roi_min_side_px` | * OCR: Min ROI Side | `manga_translator.py`, `manga_settings_dialog.py` |
| Min Text Length | `manga_settings.ocr.min_text_length` | * OCR: Min Text Length | `manga_settings_defaults.py`, `manga_translator.py` |
| Model | `manga_settings.ocr.bubble_model_path` | * OCR: Model | `local_inpainter.py`, `manga_editor_core.py` |
| Model ID | `manga_settings.cloud_custom_version` | * Replicate API: Model ID | `manga_settings_defaults.py`, `manga_translator.py` |
| Negative Prompt (SD Only) | `manga_settings.cloud_negative_prompt` | * Replicate API: Negative Prompt (SD Only) | `manga_settings_defaults.py`, `manga_translator.py` |
| Noise Threshold | `manga_settings.preprocessing.noise_threshold` | * Preprocessing: Noise Threshold | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| OCR Batch Size | `manga_settings.ocr.ocr_batch_size` | * OCR Batch Size | `manga_settings_defaults.py`, `manga_translator.py` |
| OCR Max Concurrency | `manga_settings.ocr.ocr_max_concurrency` | * OCR Max Concurrency | `manga_settings_defaults.py`, `manga_translator.py` |
| OCR Max Retries | `manga_settings.ocr.ocr_max_retries` | 0 = disabled (fastest), 5 = maximum | `manga_settings_defaults.py`, `manga_translator.py` |
| OCR Request Delay | `manga_settings.ocr.ocr_request_delay_ms` | Base delay before OCR requests. | `manga_runner.py`, `manga_settings_defaults.py` |
| Overall Enhancement | `manga_settings.preprocessing.enhancement_strength` | * Preprocessing: Overall Enhancement | `app.py`, `manga_settings_defaults.py` |
| Override Manga Image Request Format/quality | `manga_settings.compression.enabled` | When off, manga translation keeps request images in their original format whenever possible. | `app.py`, `discord_bot.py` |
| Panel Start Stagger | `manga_settings.advanced.panel_start_stagger_ms` | * Advanced: Panel Start Stagger | `app.py`, `manga_runner.py` |
| PNG Compression | `manga_settings.compression.png_compress_level` | * Preprocessing: PNG Compression | `manga_env.py`, `manga_integration.py` |
| Prefer Larger | `manga_settings.font_sizing.prefer_larger` | * Prefer Larger | `app.py`, `manga_env.py` |
| Preload Local Inpainting Instances for Panel-parallel Runs | `manga_settings.advanced.preload_local_inpainting_for_panels` | * Advanced: Preload Local Inpainting Instances for Panel-parallel Runs | `app.py`, `manga_translator.py` |
| Preserve Empty RT-DETR Blocks (No OCR Text) | `manga_settings.ocr.preserve_empty_blocks` | When enabled, regions detected by RT-DETR that have no matched OCR lines will still be kept. | `manga_settings_defaults.py`, `manga_translator.py` |
| Prompt Template | `manga_settings.manual_edit.translate_prompt` | Template for the translate prompt. | `manga_editor_core.py`, `manga_settings_defaults.py` |
| Quantize ONNX Models to INT8 (Dynamic) | `manga_settings.advanced.onnx_quantize` | * Advanced: Quantize ONNX Models to INT8 (Dynamic) | `bubble_detector.py`, `local_inpainter.py` |
| Qwen2-VL Model Size | `qwen2vl_model_size` | * Qwen2-VL Model Size; env `MANGA_QWEN2VL_MODEL_SIZE` | `manga_env.py`, `manga_integration.py` |
| RAM Cap Mode | `manga_settings.advanced.ram_cap_mode` | * RAM Cap Mode | `manga_settings_defaults.py`, `manga_translator.py` |
| RapidOCR Detection Mode | `rapidocr_detection_mode` | * RapidOCR Detection Mode; env `MANGA_RAPIDOCR_DETECTION_MODE` | `manga_env.py`, `manga_settings_defaults.py` |
| RapidOCR Reading Model | `rapidocr_language` | Japanese / Chinese: PP-OCRv6 manga models (vertical and horizontal text, 23 MB download). | `manga_env.py`, `manga_integration.py` |
| RapidOCR Use Recognition | `rapidocr_use_recognition` | * RapidOCR Use Recognition; env `MANGA_RAPIDOCR_USE_RECOGNITION` | `manga_env.py`, `manga_settings_defaults.py` |
| Reduce RAM with Quantized Models (Global Switch) | `manga_settings.advanced.quantize_models` | * Advanced: Reduce RAM with Quantized Models (Global Switch) | `bubble_detector.py`, `local_inpainter.py` |
| Resize Limit (Long Edge) | `manga_settings.advanced.hd_strategy_resize_limit` | * Preprocessing: Resize Limit (Long Edge) | `app.py`, `local_inpainter.py` |
| ROI Max Side (0=off) | `manga_settings.ocr.roi_max_side` | * OCR: ROI Max Side (0=off) | `manga_translator.py`, `manga_settings_dialog.py` |
| ROI Padding Ratio | `manga_settings.ocr.roi_padding_ratio` | * OCR: ROI Padding Ratio | `manga_translator.py`, `manga_settings_dialog.py` |
| RT-DETR Concurrency | `manga_settings.ocr.rtdetr_max_concurrency` | Maximum concurrent RT-DETR region OCR calls (rate limiting handled via delays) | `bubble_detector.py`, `manga_translator.py` |
| RT-DETR Confidence | `manga_settings.ocr.rtdetr_confidence` | * RT-DETR Confidence | `app.py`, `manga_integration.py` |
| RT-DETR Model URL | `manga_settings.ocr.rtdetr_model_url` | * RT-DETR Model URL | `manga_editor_core.py`, `manga_env.py` |
| RT-DETR Onnx Variant | `manga_settings.ocr.rtdetr_onnx_variant` | * RT-DETR Onnx Variant | `app.py`, `manga_env.py` |
| Save Intermediate Images (Preprocessed, Detection Overlays) | `manga_settings.advanced.save_intermediate` | * Advanced: Save Intermediate Images (Preprocessed, Detection Overlays) | `app.py`, `manga_files_core.py` |
| Sharpness Enhancement | `manga_settings.preprocessing.sharpness_threshold` | * Preprocessing: Sharpness Enhancement | `manga_settings_defaults.py`, `manga_translator.py` |
| Skip RT-DETR region merging (preserve all detected regions) | `manga_settings.ocr.skip_rtdetr_merging` | When enabled, overlapping RT-DETR regions will NOT be merged. | `manga_settings_defaults.py`, `manga_translator.py` |
| Strategy | `manga_settings.advanced.hd_strategy` | * Preprocessing: Strategy | `app.py`, `local_inpainter.py` |
| Target Language | `manga_settings.manual_edit.translate_target_language` | The language to translate text into. | `manga_editor_core.py`, `manga_settings_defaults.py` |
| Text Bubbles | `manga_settings.bubble_dilation_iterations` | * Inpainting: Text Bubbles | `manga_settings_defaults.py` |
| Text Bubbles | `manga_settings.ocr.detect_text_bubbles` | * OCR: Text Bubbles | `app.py`, `manga_editor_core.py` |
| Text Bubbles | `manga_settings.text_bubble_dilation_iterations` | * Inpainting: Text Bubbles | `app.py`, `manga_settings_defaults.py` |
| Tile Overlap | `manga_settings.preprocessing.inpaint_tile_overlap` | * Preprocessing: Tile Overlap | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Tile Overlap | `manga_settings.tiling.tile_overlap` | * Preprocessing: Tile Overlap | `app.py`, `manga_translator.py` |
| Tile Size | `manga_settings.preprocessing.inpaint_tile_size` | * Preprocessing: Tile Size | `manga_settings_defaults.py`, `manga_settings_dialog.py` |
| Tile Size | `manga_settings.tiling.tile_size` | * Preprocessing: Tile Size | `app.py`, `manga_translator.py` |
| Torch Precision | `manga_settings.advanced.torch_precision` | * Advanced: Torch Precision | `app.py`, `bubble_detector.py` |
| Translate This Text Output Token Limit | `manga_settings.manual_edit.translate_this_text_tokens` | Token limit for 'Translate This Text'. | `manga_editor_core.py`, `manga_settings_defaults.py` |
| Unload Models After Translation (Reset Translator Instance) | `manga_settings.advanced.unload_models_after_translation` | * Advanced: Unload Models After Translation (Reset Translator Instance) | `manga_models.py`, `manga_runner.py` |
| Use RT-DETR to guide OCR (Google/Azure only - others already do this) | `manga_settings.ocr.use_rtdetr_for_ocr_regions` | When enabled, RT-DETR first detects all text regions (text bubbles + free text), then your OCR provider reads each region separately. | `manga_env.py`, `manga_integration.py` |
| Use Same for All | `manga_settings.use_all_iterations` | * Inpainting: Use Same for All | `manga_settings_defaults.py`, `manga_translator.py` |
| WebP Quality | `manga_settings.compression.webp_quality` | * Preprocessing: WebP Quality | `manga_env.py`, `manga_integration.py` |
| Webtoon Mode | `manga_settings.advanced.webtoon_mode` | * Advanced: Webtoon Mode | `app.py`, `manga_settings_defaults.py` |

#### Context & Memory > Rolling Summary (10)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Max Tokens | `rolling_summary_max_tokens` | Token budget cap for the rolling summary (-1 uses the model default). | `settings_schema_data.py` |
| Role | `summary_role` | Message role (system or user) used to inject the rolling summary into translation requests. | `async_batch_core.py`, `run_env.py` |
| Rolling Summary Mode | `rolling_summary_mode` | How new summaries combine with previous ones: replace keeps a single condensed summary; append accumulates entries up to Retain. | `owner_state.py`, `settings_schema.py` |
| Use Rolling Summary | `use_rolling_summary` | Maintain a compact running summary of recent chapters and pass it into subsequent prompts to keep plot continuity across long books. | `async_batch_core.py`, `run_env.py` |
| Memory Summary System Prompt | `rolling_summary_system_prompt` | * Rolling Summary Prompts: Memory Summary System Prompt; env `ROLLING_SUMMARY_SYSTEM_PROMPT` | `async_batch_core.py`, `run_env.py` |
| Memory Summary User Prompt | `rolling_summary_user_prompt` | * Rolling Summary Prompts: Memory Summary User Prompt; env `ROLLING_SUMMARY_USER_PROMPT` | `async_batch_core.py`, `prompt_defaults.py` |
| Context Window Size | `context_window_size` | How many previous chapters are kept in contextual history when Contextual Translation is enabled. | `run_env.py` |
| Contextual Translation | `contextual` | Include recent translated chapters directly in the conversation history for tighter tone and pronoun continuity (uses more input tokens). | `app.py` |
| Include previous source text in history/memory (Not Recommended) | `include_source_in_history` | Adds the raw source text to the summary request. | `settings_schema_data.py` |
| Translation History Rolling | `translation_history_rolling` | Slide the translation history window forward automatically as new chapters finish instead of resetting at the limit. | `app.py` |

#### Context & Memory > Compression & Resume (16)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto Compression Factor | `auto_compression_factor` | Automatically estimate the Input→Output expansion ratio from the source language (e.g. | `discord_bot.py`, `settings_rules.py` |
| Disable Input Token Limit | `token_limit_disabled` | Ignore the Input Token Limit below and rely on Manual Chunk Size and Max Output Tokens instead. | `app.py`, `async_batch_core.py` |
| Input Token Limit | `token_limit` | Hard cap on total input tokens sent per request (system prompt + glossary + context + chapter) when Disable Input Token Limit is off. | `app.py`, `async_batch_core.py` |
| Chunk Prompt | `translation_chunk_prompt` | Template injected into each part when a chapter is split into multiple chunks (supports {chunk_idx} and {total_chunks}) so the model knows it is co... | `image_job.py`, `prompt_defaults.py` |
| Enable Chunk Prompt | `enable_translation_chunk_prompt` | Adds the chunk prompt template when a chapter is split into multiple chunks. | `run_env.py`, `settings_persistence.py` |
| HTML Tags or Lines | `previous_chunk_context_limit` | How much previous chunk context to include. | `run_env.py`, `settings_persistence.py` |
| Image Chunk Prompt | `image_chunk_prompt` | Template used to label split parts when translating image-heavy pages across multiple chunks. | `image_job.py`, `prompt_defaults.py` |
| Translation Chunk Prompt Role | `translation_chunk_prompt_role` | Message role (system, user, or assistant) used when injecting the Chunk Prompt template on multi-chunk chapters. | `run_env.py`, `settings_persistence.py` |
| Auto-retry Silent Truncation (Char-ratio) | `char_ratio_truncation_enabled` | Auto-retry logic for clear cases of truncation that the API does not report. | `other_settings.py` |
| Char-ratio Retry Attempts | `char_ratio_truncation_attempts` | How many times to retry a chapter if its translated length looks suspiciously short compared to the source. | `other_settings.py` |
| Forced Truncation Seconds | `forced_truncation_seconds` | How many consecutive seconds a streamed response may repeat the same text before Forced Truncation aborts and retries the call. | `other_settings.py` |
| Mark Glossary Forced Truncation as Complete | `mark_glossary_forced_truncation_complete` | A glossary request stopped by Forced Truncation counts as finished: its chapter is marked complete with the entries it has, instead of truncated, s... | `other_settings.py` |
| Skip check if output is less than N Characters | `char_ratio_min_output_chars` | Skip the character-ratio truncation check for very short chapters whose output is below this character count (avoids false alarms on brief interlud... | `other_settings.py` |
| Trigger Below (%) | `char_ratio_truncation_percent` | Trigger a silent-truncation retry when translated output length drops below this percentage of the expected length. | `other_settings.py` |
| Use AI Truncation Detection Keys | `use_ai_truncation_detection_keys` | Use a dedicated key pool for AI-assisted truncation checks. | `config_store.py`, `instance_plan.py` |
| AI Truncation Detection Keys (not shown) | `ai_truncation_detection_keys` | * AI Truncation Detection Keys; env `AI_TRUNCATION_DETECTION_API_KEYS` | `api_key_encryption.py`, `config_store.py` |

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

#### Metadata & TOC > Table of Contents (6)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Deduplicate TOC | `deduplicate_toc` | Skip duplicate TOC entries with the exact same title. | `run_env.py`, `other_settings.py` |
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

#### EPUB & PDF Output > EPUB Build (3)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Retain Source Extension (No 'response_' Prefix) | `retain_source_extension` | Keep the original chapter filename/extension instead of adding 'response_' and replacing the extension with '.html'. | `TransateKRtoEN.py`, `app.py` |
| Show Special Files in Book Details | `epub_details_show_special_files` | * Show Special Files in Book Details | `epub_library.py`, `library_core.py` |
| Use HTML Method for EPUB (Better for preserving whitespaces) | `epub_use_html_method` | Serialize using HTML path instead of strict XHTML/XML. | `run_env.py`, `other_settings.py` |

#### EPUB & PDF Output > Styling & Fonts (12)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Attach CSS to Chapters (May fix or cause styling issues) | `attach_css_to_chapters` | Reattach the original EPUB's CSS to each chapter when rebuilding. | `app.py`, `interactive_css_presets.py` |
| EPUB Layout | `epub_layout_mode` | Controls the internal folder structure of the compiled EPUB: • Auto — Detect the layout from the source EPUB and preserve it. | `run_env.py`, `other_settings.py` |
| Interactive Styles | `interactive_css_enabled` | Link the book's glossarion_interactive.css (after your Attach CSS file) and mark the chapter bodies with glx-book when Interactive Images runs. | `interactive_css_presets.py`, `interactive_images_core.py` |
| Reader Font Size | `epub_reader_font_size` | * Reader Font Size | `epub_library.py` |
| Reader Layout | `epub_reader_layout` | * Reader Layout | `epub_library.py` |
| Reader Line Spacing | `epub_reader_line_spacing` | * Reader Line Spacing | `epub_library.py` |
| Reader Theme | `epub_reader_theme` | * Reader Theme | `epub_library.py` |
| TOC Entries per Batch | `toc_ncx_per_batch` | Number of EPUB TOC/NCX entries translated per batch (-1 auto-batches). | `owner_state.py`, `settings_schema_data.py` |
| Translate TOC / PDF Bookmarks | `translate_toc_ncx` | For EPUB, translate the source toc.ncx/navigation labels. | `epub_converter.py`, `translation_artifacts.py` |
| Use & Translate TOC / PDF Bookmarks | `use_toc_ncx` | For EPUB, translate the source toc.ncx/navigation labels. | `epub_converter.py`, `run_env.py` |
| Use NCX-only Navigation (Compatibility Mode) | `force_ncx_only` | Force NCX-only navigation in the output EPUB (no modern nav file). | `other_settings.py` |
| Use the Book's Own Table of Contents | `epub_reader_native_toc` | * Use the Book's Own Table of Contents | `epub_library.py` |

#### EPUB & PDF Output > PDF Export (18)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Alignment | `pdf_page_number_alignment` | * Output Settings: Alignment; env `PDF_PAGE_NUMBER_ALIGNMENT` | `run_env.py`, `other_settings.py` |
| Async Page Threshold | `pdf_async_page_threshold` | * Chapter Extraction Settings: Async Page Threshold; env `PDF_ASYNC_PAGE_THRESHOLD` | `other_settings.py` |
| Enable PDF Output | `enable_pdf_output` | Adds an extra step after EPUB conversion to create a PDF from the output folder, retaining all images. | `run_env.py`, `other_settings.py` |
| Extraction Workers | `pdf_extraction_workers` | Number of parallel PDF page-range workers. | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Fast Rendering | `pdf_fast_rendering` | Converts images to faster-decoding formats before PDF rendering. | `run_env.py`, `other_settings.py` |
| Generate Table of Contents | `pdf_generate_toc` | Creates a table of contents page after the cover page in the PDF | `run_env.py`, `other_settings.py` |
| Header Alignment | `pdf_header_alignment` | * Chapter Extraction Settings: Header Alignment; env `PDF_HEADER_ALIGNMENT` | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Include Page Numbers in TOC | `pdf_toc_page_numbers` | Show page numbers next to each entry in the table of contents | `run_env.py`, `other_settings.py` |
| Page Numbers | `pdf_page_numbers` | Adds a semi-transparent page number footer to each page | `run_env.py`, `other_settings.py` |
| Paragraph Alignment | `pdf_paragraph_alignment` | * Chapter Extraction Settings: Paragraph Alignment; env `PDF_PARAGRAPH_ALIGNMENT` | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Paragraph Justification | `pdf_paragraph_justification` | * Chapter Extraction Settings: Paragraph Justification; env `PDF_PARAGRAPH_JUSTIFICATION` | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| PDF Output Format | `pdf_output_format` | * Chapter Extraction Settings: PDF Output Format; env `PDF_OUTPUT_FORMAT` | `other_settings.py` |
| PDF Render Mode | `pdf_render_mode` | * Chapter Extraction Settings: PDF Render Mode; env `PDF_RENDER_MODE` | `epub_library.py`, `txt_processor.py` |
| Render Batch Size | `pdf_render_batch_size` | Number of chapters rendered per batch during PDF generation. | `run_env.py`, `other_settings.py` |
| Right-to-left Paragraph Layout (RTL) | `pdf_rtl_paragraph_layout` | Display extracted and translated PDF text from right to left. | `TransateKRtoEN.py`, `_pdf_extraction_worker.py` |
| Skip .PDF Book Title Translation | `skip_pdf_title_translation` | When enabled, the source PDF filename/title is kept unchanged. | `progress_core.py`, `other_settings.py` |
| Use PDF Table of Contents for Sections | `pdf_use_toc_sections` | * Chapter Extraction Settings: Use PDF Table of Contents for Sections; env `PDF_USE_TOC_SECTIONS` | `progress_core.py`, `other_settings.py` |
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

#### Sampling & Anti-Dup > Core Parameters (8)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Bypass Min-P Provider Allowlist | `bypass_min_p_allowlist` | Default Min-P allowlist: local/vLLM OpenAI-compatible endpoints OpenRouter, Fireworks, Chutes, NanoGPT NVIDIA, SambaNova, Opencode, custom OpenAI e... | `other_settings.py` |
| Candidate Count (Gemini) | `candidate_count` | Number of candidate completions requested from Gemini per call (keep at 1 for normal translation). | `grpc_gemini_client.py`, `other_settings.py` |
| Custom Stop Sequences | `custom_stop_sequences` | Comma-separated strings that immediately stop generation if emitted by the model. | `other_settings.py` |
| Disable Temperature | `disable_temperature` | Omits the temperature parameter from API requests and uses the provider or model default. | `settings_rules.py` |
| Glossary Progress Refinement Temperature (Fallback) | `temperature` | * Core Sampling: Glossary Progress Refinement Temperature (Fallback) | `TransateKRtoEN.py`, `antigravity_proxy.py` |
| Min-P (Relative Cutoff) | `min_p` | Drops tokens whose probability is below Min-P times the top token probability (0.0 = disabled). | `ollama_settings.py`, `ollamapull.py` |
| Check Last | `duplicate_lookback_chapters` | How many recent chapters to compare against when checking for duplicate output. | `TransateKRtoEN.py`, `ai_hunter_enhanced.py` |
| Duplicate Detection Mode | `duplicate_detection_mode` | How strictly to compare outputs against recent chapters to catch accidental duplicate generations. | `TransateKRtoEN.py` |

#### Sampling & Anti-Dup > Logit Bias (5)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Block other scripts in translations (adaptive, all models) | `block_other_scripts` | Bans tokens of other writing systems at the sampler so the output stays in the target script. | `ollama_settings_dialog.py`, `other_settings.py` |
| Common Words (The, And, Said) | `bias_common_words` | Apply a gentle logit bias against overused filler words (the, and, said) on providers that support logit_bias. | `other_settings.py` |
| Enable Word Bias | `logit_bias_enabled` | Makes the words ticked below less likely in the answer (OpenAI logit_bias). | `other_settings.py` |
| Overused Words (Suddenly, Instantly, Slightly, Faintly, …) | `bias_repetitive_phrases` | suddenly, instantly, immediately, slightly, faintly, indeed, however, actually, really, very | `other_settings.py` |
| Strength (0 = Off) | `logit_bias_strength` | Intensity of the logit bias adjustment (0 = off; negative values suppress targeted tokens). | `other_settings.py` |

#### Network & Debug > Keys & Endpoints (22)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Override Gemma routing (use OpenAI custom endpoint for Gemma models) | `override_gemma_for_custom_endpoint` | When enabled (default), Gemma models (e.g. | `other_settings.py` |
| Enable Anthropic Custom Endpoint | `force_native_anthropic` | Routes Claude models through the native Anthropic Messages API handler instead of OpenAI-compatible format. | `other_settings.py` |
| Anthropic Base URL | `anthropic_base_url` | Override base URL for Anthropic Claude API requests (leave blank for official api.anthropic.com). | `other_settings.py` |
| Enable Gemini Custom Endpoint | `use_gemini_openai_endpoint` | * Custom Provider Endpoints: Enable Gemini Custom Endpoint; env `USE_GEMINI_OPENAI_ENDPOINT` | `qa_scan_runtime.py` |
| Gemini Custom Endpoint | `gemini_openai_endpoint` | * Custom Provider Endpoints: Gemini Custom Endpoint; env `GEMINI_OPENAI_ENDPOINT` | `qa_scan_runtime.py` |
| Enable Custom Image Edit Endpoint | `use_custom_image_edit_endpoint` | Use the URL below as an override for image/video output and manga custom-image-edit inpainting. | `local_inpainter.py`, `manga_editor_core.py` |
| Custom Image Edit Endpoint | `custom_image_edit_endpoint` | Optional override for a local OpenAI-compatible image edit server, such as a GGUF image-edit runtime. | `local_inpainter.py`, `manga_editor_core.py` |
| TTS Endpoint Override (/audio/speech) | `openai_tts_endpoint` | * Custom Provider Endpoints: TTS Endpoint Override (/audio/speech); env `OPENAI_TTS_ENDPOINT` | `interactive_images_runner.py`, `tts_core.py` |
| TTS Voice/File | `tts_voice` | * Custom Provider Endpoints: TTS Voice/File; env `TTS_VOICE` | `interactive_images_runner.py`, `key_pool_service.py` |
| AuthGem Project | `authgem_project` | * Cloud & Account Credentials: AuthGem Project | `translator_gui.py` |
| Use auto-provisioned API key with Z.AI General API | `authza_use_general_api` | OFF uses the ZCode login-plan JWT and subscription quota. | `run_env.py`, `other_settings.py` |
| Fallback Key Shuffle (skip keys on API delay cooldown, try next available) | `fallback_key_shuffle` | * Key Pool Toggles & Rotation: Fallback Key Shuffle (skip keys on API delay cooldown, try next available); env `FALLBACK_KEY_SHUFFLE` | `key_pools.py`, `rpgmaker_job.py` |
| Use Inpainter Keys | `use_inpainter_keys` | * Key Pool Toggles & Rotation: Use Inpainter Keys; env `USE_INPAINTER_KEYS` | `config_store.py`, `image_job.py` |
| Use TTS Keys | `use_tts_keys` | * Key Pool Toggles & Rotation: Use TTS Keys | `config_store.py`, `image_job.py` |
| Inpainter Keys (not shown) | `inpainter_keys` | * Inpainter Keys; env `INPAINTER_API_KEYS` | `api_key_encryption.py`, `config_store.py` |
| TTS Keys (not shown) | `tts_keys` | * TTS Keys | `api_key_encryption.py`, `config_store.py` |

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

#### Network & Debug > Payloads & Debug (5)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Auto-update | `payload_summary_auto_update` | Rebuild the readable payload summary (Payload Summary/logistics.html) when a translation or glossary extraction finishes, and when one is stopped,... | `payload_summary.py`, `other_settings.py` |
| Decode Images | `payload_summary_decode_images` | The payload summary's detail pages show the images each request sent (decoded into Payload Summary/details/images, about three quarters of their ba... | `payload_summary.py`, `other_settings.py` |
| Payload Cleanup Limit | `payload_cleanup_limit_mb` | The Payloads and http_requests debug folders are trimmed to this size, oldest files first, at startup and exit. | `shutdown_utils.py`, `other_settings.py` |
| Show CMD | `show_cmd` | * Show CMD | `console_window.py`, `other_settings.py` |
| Show Debug Buttons | `show_debug_buttons` | * Show Debug Buttons; env `DEBUG_MODE`, `DEBUG_SAVE_REQUEST_PAYLOADS_VERBOSE` | `enable_debug_mode.py`, `headless_owner.py` |

#### (not shown) (21)

| Setting | Key | What it does in Python Glossarion | Python use |
|---|---|---|---|
| Compress Glossary Strict Gender Matching (not shown) | `compress_glossary_strict_gender_matching` | * Compress Glossary Strict Gender Matching | `owner_state.py`, `settings_schema.py` |
| Conservative Batch Multiplier (not shown) | `conservative_batch_multiplier` | * Conservative Batch Multiplier | `owner_state.py`, `settings_schema.py` |
| Conservative Batching (not shown) | `conservative_batching` | * Conservative Batching | `owner_state.py`, `settings_schema.py` |
| Custom Field Description Removed (not shown) | `custom_field_description_removed` | * Custom Field Description Removed | `discord_bot.py`, `glossary_document.py` |
| Glossary Mode Dialog Shown (not shown) | `glossary_mode_dialog_shown` | * Glossary Mode Dialog Shown | `translator_gui.py` |
| Glossary Placeholder Texts (not shown) | `glossary_placeholder_texts` | * Glossary Placeholder Texts; env `GLOSSARY_PLACEHOLDER_TEXTS` | `extract_glossary_from_epub.py`, `metadata_batch_translator.py` |
| Glossary Relations Field Name (not shown) | `glossary_relations_field_name` | * Glossary Relations Field Name; env `GLOSSARY_RELATIONS_FIELD` | `metadata_batch_translator.py`, `relations_tracking.py` |
| Has Gender (not shown) | `has_gender` | * Has Gender | `extract_glossary_from_epub.py`, `glossary_compressor.py` |
| Last EPUB Path (not shown) | `last_epub_path` | * Last EPUB Path | `glossary_document.py`, `input_preparation.py` |
| Last Input Files (not shown) | `last_input_files` | * Last Input Files | `input_preparation.py`, `sdlxliff_review_core.py` |
| Last Update Check Time (not shown) | `last_update_check_time` | * Last Update Check Time | `settings_persistence.py`, `update_core.py` |
| Legacy Structure (not shown) | `legacy_structure` | * Legacy Structure | `other_settings.py` |
| Max Images per Chapter (not shown) | `max_images_per_chapter` | * Max Images per Chapter | `image_translator.py` |
| Multi API Key Tree Heights (not shown) | `multi_api_key_tree_heights` | * Multi API Key Tree Heights | `multi_api_key_manager.py` |
| Parallel EPUB Glossary Last Raw EPUB (not shown) | `parallel_epub_glossary_last_raw_epub` | * Parallel EPUB Glossary Last Raw EPUB | `parallel_epub_glossary.py`, `translator_gui.py` |
| Parallel EPUB Glossary Last Translated EPUB (not shown) | `parallel_epub_glossary_last_translated_epub` | * Parallel EPUB Glossary Last Translated EPUB | `parallel_epub_glossary.py`, `translator_gui.py` |
| PDF Fast Engine Migrated (not shown) | `pdf_fast_engine_migrated` | * PDF Fast Engine Migrated | `owner_state.py`, `settings_schema_data.py` |
| QA AI Artifact Patterns Dialog Geometry (not shown) | `qa_ai_artifact_patterns_dialog_geometry` | * QA AI Artifact Patterns Dialog Geometry | `QA_Scanner_GUI.py` |
| QA AI Preamble Patterns Dialog Geometry (not shown) | `qa_ai_preamble_patterns_dialog_geometry` | * QA AI Preamble Patterns Dialog Geometry | `QA_Scanner_GUI.py` |
| QA Emoticon Patterns Dialog Geometry (not shown) | `qa_emoticon_patterns_dialog_geometry` | * QA Emoticon Patterns Dialog Geometry | `QA_Scanner_GUI.py` |
| Selected Files (not shown) | `selected_files` | * Selected Files | `ImageRenderer.py`, `headless_owner.py` |

## 2. Dead or partial features

Status: **broken**: the button errors or runs something else; **stub**: there is a route, but it does no work; **partial**: some of it works; **missing**: not in the Rust app at all; **different**: works, but not the way Glossarion does it.

### Translate

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 1 | `desktop/src/lib/api.ts:944` calls `/api/translate/text`; the server route is `/api/tools/direct-text` (`glossarion-server/src/lib.rs:300`) | broken | The Direct Text Translator modal always fails with a 404 error. |
| 2 | `TranslateWorkspace.tsx:1459` opens `delay` | stub | The "Configure API call delay" link opens a setting the engine never reads. |
| 3 | `translator/src/runner.rs:1055` reads only `context_mode` | different | An imported Glossarion config with `contextual` or `use_rolling_summary` on still runs with context Off until you pick a Context Mode. The Context Mode box works its value out from those old keys (`SettingsWorkspace.tsx:373-382`), so it can show "Contextual History" while the engine runs with context Off. |
| 4 | `runner.rs:1345` | different | The glossary is always added to the system prompt unless the glossary mode is `no_glossary`. `append_glossary` has no effect. |
| 5 | `translator/src/batch.rs:125-366` | partial | Async Batch works with OpenAI-compatible and Anthropic providers only. Glossarion also sends Gemini, Mistral and Groq batches (`src/async_batch_core.py:3607-3760`). |
| 6 | `providers/src/adapter_google_translate_free.rs:17` | different | Google Translate Free finds the target language by looking for "into <language>" in the system prompt. If your prompt doesn't say that, it translates into English. |
| 7 | `translator/src/chunker.rs:86` | different | Chapter splitting cuts at `</p>`, `</div>`, `</h1-6>`, `</li>`, `</blockquote>` and `<br>` with a regex. Glossarion's `chapter_splitter.py` walks the HTML tree and goes into wrapper elements. Chunks can therefore end with unclosed tags, and a long run with no punctuation is cut in half even mid-tag. |
| 8 | `runner.rs:1759` | partial | The rolling summary always uses a built-in prompt, temperature 0.2 and 400 max tokens. `rolling_summary_system_prompt`, `rolling_summary_user_prompt` and the other summary settings are ignored. |

### EPUB Studio and output

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 9 | `EpubStudioWorkspace.tsx:558` sends `pdf_after_epub`; server `compile` job | done | Export PDF now compiles the EPUB and writes a PDF next to it (`pdf_writer.rs`, hand-built PDF 1.5, no system libraries). Text is laid out with the standard Times fonts; a system TrueType font is embedded only when the book needs other characters (CJK etc., override with `GLOSSARION_PDF_FONT`). Limits: no CSS layout, tables are flattened to text, WebP/GIF images are skipped (JPEG and PNG are embedded). |
| 10 | `EpubStudioWorkspace.tsx:541` (`force_ncx_only`) | stub | The NCX Compatibility toggle does nothing. |
| 11 | `EpubStudioWorkspace.tsx:545` (`interactive_css_enabled`) | partial | The toggle now works for the build: when on and the book has `Interactive_Images/glossarion_interactive.css`, the compiled EPUB links it and wraps chapter bodies in `glx-book`. Generating the pictures themselves is still missing (see 36). The toggle default is now off, as in Python. |
| 12 | `glossarion-core/src/epub_compiler.rs` | done | PDF output (`pdf_writer.rs`), MD/TXT sidecars (`sidecar.rs`, `output_md` / `output_txt`, written into `MD/` and `TXT/` at compile time), EPUBs from HTML files and HTML ZIP folders (`html_book.rs`) and from image ZIP/CBZ files (`image_archive.rs`). Limit: sidecars are made when the book is compiled, not after each chapter. |
| 13 | settings `epub_*`, `pdf_*`, styling and fonts (section 1) | partial | Now read by the build (`EpubBuildOptions`, `PdfOptions`): `force_ncx_only`, `epub_layout_mode`, `attach_css_to_chapters` (+ `epub_css_override_path`), `epub_use_html_method`, `disable_epub_gallery`, `disable_automatic_cover_creation`, `skip_unreferenced_epub_images`, `fix_empty_attr_tags_epub`, `fix_stray_p_gt_epub`, `deduplicate_toc`, `interactive_css_enabled`, `enable_pdf_output`, `pdf_output_format`, `pdf_page_numbers`, `pdf_page_number_alignment`, `pdf_generate_toc`, `pdf_toc_page_numbers`, `pdf_header_alignment`, `pdf_paragraph_alignment`, `pdf_paragraph_justification`, `pdf_rtl_paragraph_layout`, `pdf_use_toc_sections`, `output_md`, `output_txt`. Still ignored: image compression and format settings, `pdf_render_*`, `pdf_fast_rendering`, `pdf_extraction_workers`, `pdf_use_rapid_workspace_compiler` (no WeasyPrint here), reader and font styling settings. |

### QA Scan

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 14 | `QAWorkspace.tsx:21` sends `ai-hunter`; `glossarion-qa/src/lib.rs:19-25` only knows `ai_hunter` | broken | Choosing "AI Hunter" runs a Quick Scan. |
| 15 | `QAWorkspace.tsx:33` sends `custom` | stub | "Custom Mode" runs a Quick Scan. Of the 100 `qa_scanner_settings.*` thresholds, only 2 are read. |
| 16 | `glossarion-qa/src/lib.rs:993`, `:1353` | partial | The engine's AI Hunter mode only looks for AI-artifact phrases. Duplicate detection is a word-set overlap that runs in Quick and Deep scans. Glossarion's AI Hunter (`ai_hunter_enhanced.py`) compares chapters by semantic, structural, character and pattern similarity, with weights and thresholds. |
| 17 | `translator/src/dispatch.rs:119` (`KeyContext::QaScan` is never used) | missing | There are no AI-assisted QA checks: no AI truncation detection and no AI image review. The QA Scan key pool is never used. |
| 18 | `QAWorkspace.tsx:1004` | stub | The quick-scan sample size field does nothing. |

### Progress and SDLXLIFF review

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 19 | `glossarion-server/src/parity.rs:1669` | stub | "Generate Machine Translation Preview" translates nothing. It reloads the piece and reports `translated: 0`. |
| 20 | `parity.rs:1697` | stub | "Inject Machine Translation" only reloads the piece. |
| 21 | `parity.rs:1661` | stub | "Flag Inaccurate" only reloads the piece. Nothing is flagged. |
| 22 | `parity.rs:1588` (used by `SdlxliffReviewModal.tsx:236`) | stub | "Undo All Edits" only reloads the piece, so a row you already saved stays changed. |

### Manga

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 23 | `translator/src/manga.rs:29-57`; no ONNX crate in any `Cargo.toml` | downloaded, unused | The RT-DETR bubble detector (~38 MB), LaMa inpainter (~98 MB) and MangaOCR (~175 MB) can be downloaded, but no code loads them. |
| 24 | `manga.rs:44-46` | different | The entry called "LaMa Text Inpainter (FP16)" saves as `lama_fp16.onnx` but downloads `lama_fp32.onnx`. |
| 25 | `manga.rs:55` | partial | MangaOCR downloads only `encoder_model.onnx`. OCR also needs a decoder and a vocabulary, so it could not run even with a runtime. |
| 26 | `manga.rs:539-649` | partial | A vision LLM reads each page and returns text (`.txt`/`.json` and an HTML export). There is no bubble detection, cleaning, inpainting or typesetting, so no translated page images. Glossarion's `manga_translator.py` makes them. |
| 27 | `manga.rs:135`, `:571`, `:598`, `:626` | partial | Manga is always translated into English with a built-in prompt and 2,048 max tokens. `output_language`, `manga_ocr_prompt`, `manga_full_page_context_prompt` and all 129 `manga_settings.*` are ignored. |
| 28 | `manga.rs:558-647` | partial | Manga sends its own HTTP request for three adapter kinds: Anthropic, Gemini, and everything else as OpenAI `/chat/completions`. Auth providers (AuthGPT, AuthGem, AuthND, AuthCD, Opera, Google Translate Free) get an OpenAI-style request they don't accept. It picks one key per run, with no retry, fallback or truncation handling. |

### RPG Maker

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 29 | `runner.rs:3721` | partial | Always translates into English with a built-in prompt, temperature 0.2 and 4,096 max tokens. It uses no glossary. |

### Settings, keys and config

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 30 | `parity.rs:234-292` | broken | Settings > Import Config takes a Glossarion `config.json` as-is. Encrypted `ENC:...` API keys are saved as the literal key text, and requests with them fail authentication. The automatic first-start import (`glossarion-server/src/lib.rs:148-178`, `config.rs:600-644`) skips `ENC:` keys and logs a warning instead. Either way, you have to enter your keys again. |
| 31 | `config.rs:21-23` vs `profiles.rs:111` | missing | The `inpainter_keys`, `tts_keys` and `ai_truncation_detection_keys` pools are not among the 9 pools, so the Key Pools panel doesn't show them and nothing uses them. |
| 32 | section 1 | missing | 772 settings appear in Settings but have no effect. |

### Desktop shell

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 33 | `desktop/src-tauri/src/sidecar.rs:112-177` | broken | `GLOSSARION_ENGINE=python` starts `python -m sidecar.server`, but there is no `sidecar` package in `src/`, so the app never connects. |

### Inputs Glossarion takes that the Rust app doesn't

| # | Where | Status | Effect for the user |
|---|---|---|---|
| 34 | `glossarion-server/src/lib.rs` import | partial | Import now takes `.pdf`, `.html`/`.htm`/`.xhtml`, `.zip`/`.cbz` (HTML or image archives, wrapped into an EPUB under `<output>/source_epub/`), `.sdlxliff`, `.ass`, `.ssa`, `.sbv` and `.lrc` (via `book_formats.rs`). Still missing: single images and `.mp4` (needs ffmpeg; not feasible without a system library). Scanned PDFs have no text layer and need OCR. |

### Glossarion features with no Rust counterpart

| # | Glossarion module | Status | Effect for the user |
|---|---|---|---|
| 35 | `image_translator.py`, `image_job.py`, `vision_ocr_source_epub.py` | missing | Images in EPUB chapters are not translated, and there is no vision OCR of image-only books. |
| 36 | `interactive_images_*.py` | missing | Only the build side of Interactive Images is wired (see 11). Picture generation, character profiles and reference pictures are not in the Rust app. |
| 37 | `pdf_extractor.py`, `pdf_workspace_compiler.py` | partial | PDF input (`pdf_book.rs`: text per page, bookmark sections) and PDF output (`pdf_writer.rs`) exist. Not ported: OCR, image extraction from PDFs, the rapid parallel compiler. |
| 38 | `script_ban_core.py` (`block_other_scripts`) | missing | There is no script ban, so the model can still write in other scripts. |
| 39 | `tts_core.py`, `reader_tts_ui.py` | missing | No text-to-speech reader. |
| 40 | `drive_sync_core.py`, `library_cloud.py` | missing | No Google Drive or library cloud sync. |
| 41 | `share_hosting_*.py` | missing | No uploading to file-sharing hosts. |
| 42 | `review_generator.py`, `review_dialog.py` | missing | No book review generator. |
| 43 | `relations_diagram_dialog.py` | missing | No relations diagram. Relations and gender context is still added to prompts (`postprocess.rs:435`). |
| 44 | `request_schedule.py` (`request_queue_schedule`) | missing | No request scheduling. |
| 45 | `ollamapull.py`, `koboldpull.py` | partial | `ollamapull/<model>` finds Ollama, starts `ollama serve`, pulls the model with progress lines and chats (`glossarion-providers/src/local_models.rs`). `koboldpull/hf.co/<user>/<repo>/<file.gguf>` downloads KoboldCpp and the GGUF (SHA-256 checked), starts it and chats. Not ported: installing or updating Ollama itself (install it from ollama.com), the split-GGUF pull into Ollama, Ollama's token-ban llama.cpp server, a download confirmation dialog (the sizes are printed as status lines first), and KoboldCpp voice and image models (the Rust app has no voice or image pipeline, so KoboldCpp loads the GGUF as a text model). |
| 46 | `discord_bot.py` | missing | No Discord bot. |

### Providers

The Rust app has these built-in providers (`glossarion-providers/src/manifest.rs:209-575`, `rust/engine/providers/*.toml`): `openai`, `anthropic`, `gemini`, `openrouter`, `literouter`, `deepseek`, `nvidia`, `ollama`, `authcd`, `authgem`, `authgpt`, `authnd`, `opera` (`search/opera`, `search/opera-think`), `google-translate-free`, the API providers of `glossarion-providers/src/catalog.rs` (rows 47-53 below), plus any custom OpenAI-compatible provider you add in Settings.

| # | Glossarion route (`src/unified_api_client.py:3406-3545`, `:9771-9880`) | Status |
|---|---|---|
| 47 | `vertex/` and `@` (Vertex AI Model Garden) | done. `vertex/<model>`, `vertex_ai/<model>` and any `name@version` route to the `vertex` adapter (`adapter_apis.rs`): Claude through `rawPredict`, Gemini through `generateContent`, signed in with the service-account file of `google_cloud_credentials` (`google_auth.rs`), region from `vertex_ai_location`. No streaming and no image output. |
| 48 | `azure` | done. `azure/<deployment>`; the endpoint is the key's custom endpoint or `AZURE_OPENAI_ENDPOINT`, the version `azure_api_version`. |
| 49 | Mistral, Cohere, AI21, Groq, Together, Perplexity, Replicate, xAI (`grok`), Poe, Chutes, Fireworks, ElectronHub (`eh/`), NanoGPT (`nan/`), SambaNova (`sam/`) | done as built-in providers (`glossarion-providers/src/catalog.rs`). Bare names route like Glossarion (`mistral-large-latest`, `command-r-plus`, `grok-4`, `sonar-pro`); NanoGPT always streams; xAI multi-agent models use the Responses API. Poe uses its official OpenAI-compatible API (key), not the browser-cookie route. |
| 50 | Prefix-only routes for Yi, Qwen, Zhipu (`glm`), Moonshot (`kimi`), Baidu, Tencent, iFlytek, ByteDance, MiniMax, SenseNova, InternLM and others | done as built-in OpenAI-compatible providers (`yi`, `qwen`, `baichuan`, `zhipu`, `moonshot`, `baidu`, `tencent`, `iflytek`, `bytedance`, `minimax`, `sensenova`, `internlm`, `tii`, `microsoft`, `databricks`, `salesforce`, `alephalpha`, `huggingface`). The vendors' own non-OpenAI wire formats (Baidu ERNIE signing, iFlytek Spark websocket) are not implemented: those two work only through an OpenAI-compatible gateway at the base URL. |
| 51 | DeepL, paid Google Translate (`google-translate`) | done. DeepL sends the first user message with the language from the prompt; `google-translate` uses the v2 REST API with an API key or the service-account file. Glossarion's `fix_google_translate_html` output repair is not ported. |
| 52 | `lmstudio/`, `local/`, `ollamapull/`, `koboldpull/` | done (`lmstudio/` on `localhost:1234`, `local/` on `GLOSSARION_LOCAL_LLM_URL` or `127.0.0.1:8080`). See #45 for the managed ones. |
| 53 | `opencode/`, `ocz/` (OpenCode, OpenCode Zen) | done over HTTP with the `public` key. `ocz/` does not need the genuine OpenCode binary that Glossarion's CLI route runs. |
| 54 | `authds/`, `authchatgpt/`, `authnan/`, `authgrok/`, `authgem-key/`, `authgem-vertex/`, `ocagy/`, `autharena`, `antigravity/`, `authza/` and `za/` | `authgem-vertex/`, `antigravity/`, `authza/`, `za/` and `ocagy/` are ported (numbered `antigravityN/`, `authzaN/`, `ocagyN/` routes included). `autharena` is registered but answers with a "not available yet" message (needs LMArenaBridge plus an in-app browser relay). The others in this row are not part of this change. |
| 55 | `search/gemini` (Google AI Mode) | ported (headless Chrome, shared AuthGem profile). Not ported: the second "send as HTML file" request and reading AI Mode's generated answer files. |
| 56 | Numbered accounts (`authgpt2/`, `authgem3/`, `authcd2/`, ...) | done for `authgpt`, `authcd` and `authnd`: "Add account" in Settings creates `authgpt2`, `authgpt3` ... with their own token file (`authgpt_tokens_2.json`), and any `authgptN/model` route resolves even if it was never added. `authgemN/` is not available because the `authgem` adapter shares one Chrome profile. |

No `TODO`, `todo!()`, `unimplemented!()` or `#[allow(dead_code)]` remain in the Rust or TypeScript sources. The gaps above are wired-up buttons and routes that do less than they say.

## 3. Prompt texts built into the engine

The owner's rule is that no fixed sentences get added to model requests. These are all the prompt texts in the engine's non-test code. "Setting" names the key that replaces the text. The first table lists texts a setting can replace; the second, texts no setting can change.

### Texts a setting can replace

| # | Where | Text (start) | Setting |
|---|---|---|---|
| 1 | `glossarion-core/src/profiles.rs:8` | "You are a literary translator. Translate the following HTML chapter ... into natural, fluent English ..." (the protected "Default" profile, English only) | `system_prompt` / pick another profile |
| 2 | `glossarion-translator/src/runner.rs:966` | "You are a professional literary novel translator. Translate faithfully into natural {lang} ..." (used when `system_prompt` is empty) | `system_prompt` |
| 3 | `profiles.rs:178-187` | Built-in refinement prompts for the 6 modes and a fallback | `refinement_system_prompt`, `refinement_full_with_raw_system_prompt`, `refinement_failed_system_prompt`, `refinement_partial_system_prompt`, `refinement_partial_b_system_prompt`, `refinement_partial_b2_system_prompt` |
| 4 | `profiles.rs:345-375` | Built-in glossary profiles (Default, Strict Proper Nouns, Xianxia, Japanese LN, Korean Webnovel) | Edit them or add your own profile (`glossary_prompt_profiles`) |
| 5 | `glossary_engine.rs:265` | "Extract key proper nouns ..." (used when no glossary profile is found) | Glossary profile |
| 6 | `glossary_engine.rs:599-621` | "You are refining an already extracted translation glossary. ..." | `glossary_refinement_system_prompt` |
| 7 | `glossary_engine.rs:1550` | "Refine the following glossary rows ..." | `glossary_refinement_user_prompt` |
| 8 | `runner.rs:2007` | "You are a literary translator. Translate the JSON fields `title`, `description`, and `subjects` ..." | `metadata_system_prompt` |
| 9 | `headers.rs:29-38` | "You are a professional translator specializing in novel chapter titles ..." and "Translate these chapter titles to {target_lang} ..." | `batch_header_system_prompt`, `batch_header_prompt` |
| 10 | `runner.rs:3233` | "You are a literary translator. Translate accurately into natural {lang}." (Direct Text) | `system_prompt`, or the prompt passed in |
| 11 | `runner.rs:3352` | "You are a literary translator. Preserve all HTML tags." (Async Batch) | `system_prompt` |

### Texts no setting can change (18)

| # | Where | Text (start) | Glossarion setting the engine ignores |
|---|---|---|---|
| 12 | `glossary_engine.rs:35-46` | "=== SINGLE-PASS GLOSSARY EXTRACTION === Before outputting the translated HTML, extract ..." (added to the translation prompt in single-pass mode) | `single_pass_glossary_header_prompt` |
| 13 | `glossary_engine.rs:269` | "Return ONLY a strict JSON array: ..." (added when the extraction prompt doesn't mention JSON) | - |
| 14 | `glossary_engine.rs:374` | "Existing Glossary (keep these translations consistent; only output new or updated terms):" | - |
| 15 | `glossarion-core/src/glossary.rs:1391` | "Glossary (use these exact translations strictly):" (glossary block header) | `append_glossary_prompt` |
| 16 | `postprocess.rs:435` | "=== CHARACTER GENDER & RELATIONS CONTEXT === Use consistent pronouns and relationship nuances for these characters:" | - |
| 17 | `runner.rs:1402` | "Story Summary So Far (for continuity):" | - |
| 18 | `runner.rs:1499` | "Previous chunk ending (for continuity only — do NOT re-translate): ... Translate the following chunk:" | `translation_chunk_prompt` |
| 19 | `runner.rs:1759` | "Summarize the key plot developments, character states, and important details from this chapter in 3-5 concise sentences ..." | `rolling_summary_system_prompt` |
| 20 | `runner.rs:1763-1765` | "Chapter: ..." / "Previous Summary: ... New Chapter (...):" | `rolling_summary_user_prompt` |
| 21 | `refinement.rs:185` | "Translate remaining untranslated foreign text naturally" (the issue text for each fragment in partial modes) | - |
| 22 | `refinement.rs:973` | `<!-- QA: ... -->` before each fragment in `partial.b` | - |
| 23 | `refinement.rs:1117`, `:1187` | "=== ORIGINAL SOURCE === ... === DRAFT TRANSLATION TO REFINE ===" (full_with_raw) | `refinement_full_with_raw_user_prompt` (all `refinement_*_user_prompt` are ignored) |
| 24 | `headers.rs:516` | "Glossary terms to keep consistent in titles:" | - |
| 25 | `manga.rs:135` | "You are an expert manga translator. Read every speech bubble ... natural English translation ..." | `manga_ocr_prompt`, `manga_full_page_context_prompt` |
| 26 | `manga.rs:554` | "Glossary:" | - |
| 27 | `manga.rs:571`, `:598`, `:626` | "Translate all dialogue and narration on this page into English." (user message) | `manga_settings.manual_edit.translate_prompt` |
| 28 | `runner.rs:3721` | "You are an expert RPG game translator. Translate every JSON string value into natural English. ..." | - |
| 29 | `providers/src/adapter_authnd.rs:561` | "System instructions:" (puts the system prompt in front of the first user message). The AuthGem (`adapter_authgem.rs:1147`, `[role]`) and Opera (`adapter_search_opera.rs:80-84`, `User:`/`Assistant:`) adapters add similar role labels. | - |

Other prompt settings the engine ignores: `glossary_translation_prompt`, `compress_glossary_prompt`, `book_title_prompt`, `book_title_system_prompt`, `metadata_batch_prompt`, `metadata_field_prompts`, `image_chunk_prompt`, `vision_ocr_*_prompt`, `qa_scanner_settings.ai_truncation_prompt`, `qa_scanner_settings.ai_image_review_prompt` and `custom_image_edit_*_prompt`. Their features are either missing or use the texts above.

## 4. Known limits

- **macOS build is unsigned.** The `.dmg` (universal) is neither signed nor notarized (`.github/workflows/build-rust.yml` has no signing step). Gatekeeper blocks the first launch: right-click the app and choose Open, or run `xattr -dr com.apple.quarantine "/Applications/Glossarion Rust (experimental).app"`.
- **Windows build is unsigned** and ships as a zip with a bare `.exe`, with no installer. SmartScreen may warn. It needs the WebView2 runtime, which Windows 11 already has.
- **Linux** is an AppImage for glibc 2.35 or newer (Ubuntu 22.04+).
- **Nothing is shared with Glossarion.** Glossarion Rust keeps its own data folder, `io.glossarion.rust` (`%APPDATA%`, `~/Library/Application Support` or `~/.local/share`). It never reads `~/.glossarion`. API keys, key pools, sign-in tokens (AuthGPT, AuthGem, AuthCD, AuthND, Opera), prompt profiles, glossaries and progress all start empty. Encrypted `ENC:` keys can't be imported (see #30). `GLOSSARION_DATA_DIR` (absolute path) moves the folder.
- **First-start import.** On first start, with an empty database, the engine imports a `config.json` it finds in its data folder or the current working folder (also `src/config.json`) (`glossarion-server/src/lib.rs:148-153`). Running from a repository checkout can therefore pick up a developer's Glossarion config.
- **The engine runs on `127.0.0.1`** on a random port, with a new bearer token each launch. The Remote panel can connect to another `glossarion-server` over plain HTTP. The token is sent unencrypted, so only use it on a trusted network.
- **Fixed request settings.** Several requests use built-in values: rolling summary (temperature 0.2, 400 tokens), metadata (temperature 0.2, 1,536 tokens), RPG Maker (temperature 0.2, 4,096 tokens), manga (2,048 tokens).
- **AuthND** needs Chrome, Chromium or Edge for its captcha step (`providers/src/auth/browser.rs:612`). `AUTHND_BROWSER`, `GLOSSARION_BROWSER` or `CHROME_PATH` can point to the browser.
- **Version** follows Glossarion's (`src/app_version.py`). The app's own updater only offers `R_Glossarion_Rust_v...` files, and Glossarion's updaters never offer them.
- **Checks run for this list:** in `rust/desktop`, `npm ci`, `npx tsc --noEmit` (clean) and `npx vitest run` (5 files, 27 tests pass). The Rust engine was not built or tested here.
