# -*- mode: python ; coding: utf-8 -*-
"""
Glossarion TurboLite - PyInstaller Specification File
Enhanced Translation Tool with QA Scanner, and AI Hunter
"""

import sys
import os

SPEC_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if SPEC_DIR not in sys.path:
    sys.path.insert(0, SPEC_DIR)
from app_version import get_spec_app_name
from windows_version_info import get_windows_version_info

# Fix DLL search path for WeasyPrint during build
# Check GTK_FOLDER env var first (set by CI), then fallback to common locations
gtk_folder = os.environ.get('GTK_FOLDER', '')
msys2_paths = [
    os.path.join(gtk_folder, 'bin') if gtk_folder else '',
    r'C:\msys64\mingw64\bin',
    r'D:\a\_temp\msys64\mingw64\bin',
]
for msys_path in msys2_paths:
    if msys_path and os.path.exists(msys_path):
        os.environ['PATH'] = msys_path + os.pathsep + os.environ.get('PATH', '')
        print(f"  Added {msys_path} to PATH for WeasyPrint")
        break

from PyInstaller.utils.hooks import collect_all, collect_submodules, collect_data_files

# ============================================================================
# CONFIGURATION
# ============================================================================

APP_NAME = get_spec_app_name("translator_TurboLite.spec")  # Turbo Lite: no EPUB reader / Chromium / PDF / Vertex
APP_ICON = 'Halgakos.ico'
ENABLE_CONSOLE = False  # No console in the exe: console_window opens one at runtime (Show CMD, manga runs)
ENABLE_UPX = False      # Compression (smaller file size but slower startup)
ONE_FILE = True         # Single executable vs folder distribution

# ============================================================================
# BLOCK CIPHER (for code obfuscation - optional)
# ============================================================================

block_cipher = None  # Set to pyi_crypto.PyiBlockCipher() if needed

# ============================================================================
# COLLECT DYNAMIC IMPORTS
# ============================================================================

# Collect all data files from specific packages
datas = []
binaries = []
hiddenimports = []

# Add custom DLL and CPP files
binaries.extend([])

# Add MSYS2 DLLs for WeasyPrint (PDF generation with formatting and images)
import glob

# Find MSYS2 bin directory - check env var first, then common locations
gtk_folder = os.environ.get('GTK_FOLDER', '')
msys2_bin_candidates = [
    os.path.join(gtk_folder, 'bin') if gtk_folder else '',
    r'C:\msys64\mingw64\bin',
    r'D:\a\_temp\msys64\mingw64\bin',
]

msys2_bin = None
for candidate in msys2_bin_candidates:
    if candidate and os.path.exists(candidate):
        msys2_bin = candidate
        break

print(f"  GTK_FOLDER env var: {gtk_folder}")
print(f"  Checking candidates: {msys2_bin_candidates}")
print(f"  Selected MSYS2 bin: {msys2_bin}")

# TurboLite: WeasyPrint (PDF) is excluded, so MSYS2 GTK DLLs are NOT collected.
if False and msys2_bin and os.path.exists(msys2_bin):  # Disabled in TurboLite
    dll_list = glob.glob(os.path.join(msys2_bin, '*.dll'))
    for dll in dll_list:
        binaries.append((dll, '.'))
print("  TurboLite: skipping MSYS2 DLL collection (WeasyPrint excluded)")

# Collect data files from packages that need them
for package in ['langdetect', 'certifi', 'tiktoken_ext', 'chardet', 'charset_normalizer']:
    try:
        data, bins, hidden = collect_all(package)
        datas.extend(data)
        binaries.extend(bins)
        hiddenimports.extend(hidden)
    except:
        pass

# ============================================================================
# APPLICATION FILES
# ============================================================================

# Main application files

# Main application files
app_files = [
    ('manga_ocr_io.py', '.'),
    ('gemini_policy.py', '.'),
    ('request_parameters.py', '.'),
    ('epub_package.py', '.'),
    ('epub_special_files.py', '.'),
    ('gender_tracking.py', '.'),
    ('relations_tracking.py', '.'),
    ('description_tracking.py', '.'),
    ('relations_diagram_dialog.py', '.'),
    ('title_tag_translation.py', '.'),
    ('chapter_chunk_progress.py', '.'),
    ('chapter_display_numbering.py', '.'),
    # Core GUI
    ('translator_gui.py', '.'),
    ('parallel_epub_glossary.py', '.'),
    ('metadata_translation_worker.py', '.'),
    ('language_options.py', '.'),
    ('metadata_progress.py', '.'),
    ('translation_artifacts.py', '.'),
    ('splash_utils.py', '.'),
    ('dpi_setup.py', '.'),
    ('other_settings.py', '.'),
    ('GlossaryManager.py', '.'),
    ('GlossaryManager_GUI.py', '.'),
    ('glossary_paths.py', '.'),
    ('Retranslation_GUI.py', '.'),
    ('QA_Scanner_GUI.py', '.'),
    ('Chapter_Extractor.py', '.'),
    ('image_reference_map.py', '.'),
    ('PatternManager.py', '.'),
    
    # Translation modules
    ('TransateKRtoEN.py', '.'),
    ('subtitle_processor.py', '.'),
    ('refinement_prompts.py', '.'),
    ('unified_api_client.py', '.'),
    ('ollamapull.py', '.'),
    ('koboldpull.py', '.'),
    ('chrome_for_testing.py', '.'),
    ('tts_reasoning.py', '.'),
    ('verified_download.py', '.'),
    ('ffmpeg_deps.py', '.'),
    ('video_media.py', '.'),
    ('whisper_on_device.py', '.'),
    ('transcription_core.py', '.'),
    ('subtitle_settings.py', '.'),
    ('subtitle_ocr.py', '.'),
    ('ppocr_engine.py', '.'),
    ('manga_models.py', '.'),
    ('subtitle_style.py', '.'),
    ('subtitle_style_dialog.py', '.'),
    ('video_subtitle_job.py', '.'),
    ('video_subtitle_dialogs.py', '.'),
    ('gguf_shards.py', '.'),
    ('google_free_translate.py', '.'),
    
    # File processors
    ('epub_converter.py', '.'),
    ('image_archive_epub.py', '.'),
    ('image_sort_core.py', '.'),
    ('image_order_dialog.py', '.'),
    ('html_archive_epub.py', '.'),
    ('html_tag_entities.py', '.'),
    ('emoticon_patterns.py', '.'),
    ('qa_scan_runtime.py', '.'),
    ('txt_processor.py', '.'),
    ('chapter_splitter.py', '.'),
    
    # Glossary extractors
    ('extract_glossary_from_epub.py', '.'),
    ('glossary_usage.py', '.'),
    ('glossary_name_check.py', '.'),
    ('ner_names.py', '.'),
    ('payload_summary.py', '.'),
    ('api_logistics.py', '.'),
    ('qt_widget_helpers.py', '.'),
    ('glossary_refinement.py', '.'),
    ('glossary_translation_gate.py', '.'),
    ('extract_glossary_from_txt.py', '.'),
    ('glossary_process_worker.py', '.'),  # Glossary subprocess worker
    ('chapter_extraction_worker.py', '.'),  # Chapter extraction subprocess worker
    ('sdlxliff_extraction_worker.py', '.'),
    ('sdlxliff_extraction_manager.py', '.'),
    ('sdlxliff_extractor.py', '.'),
    ('sdlxliff_converter.py', '.'),
    ('script_ranges.py', '.'),
    ('sdlxliff_sidecar_writer.py', '.'),
    ('md_txt_sidecar_writer.py', '.'),  # MD/TXT sidecar writer (html2text)
    ('_compress_worker.py', '.'),  # Lightweight image compression worker
    ('_empty_attr_fix.py', '.'),  # Shared LLM Token Fix (empty-attr) helper
    ('html_duplicate_cleanup.py', '.'),
    ('_pdf_worker.py', '.'),  # PDF generation subprocess worker
    ('pdf_generation_manager.py', '.'),  # PDF generation manager
    ('chapter_extraction_manager.py', '.'),  # Chapter extraction manager
    
    # Utilities
    ('scan_html_folder.py', '.'),
    ('history_manager.py', '.'),
    ('image_translator.py', '.'),
    ('check_epub_directory.py', '.'),
    ('direct_imports.py', '.'),
    ('api_key_encryption.py', '.'), 
    ('http_logger.py', '.'),
    ('shutdown_utils.py', '.'),
    ('console_window.py', '.'),
    
    # AI Hunter Enhanced
    ('ai_hunter_enhanced.py', '.'),
    
    # Dialog animations
    ('dialog_animations.py', '.'),
    
    # Spinning icon helper
    ('spinning.py', '.'),
    
    # Rotatable label widget for animations
    ('rotatable_label.py', '.'),
    
    # Update Manager
    ('update_manager.py', '.'),
	
	# Async Processing
    ('async_api_processor.py', '.'),
	
	# Metadata and header batch translation
    ('metadata_batch_translator.py', '.'),
    ('translate_headers_standalone.py', '.'),
    ('review_dialog.py', '.'),
    ('review_generator.py', '.'),
    
    # Resources
    ('Halgakos.ico', '.'),
	
	('enhanced_text_extractor.py', '.'),	
	('pdf_extractor.py', '.'),
	('_pdf_extraction_worker.py', '.'),
	('pdf_extraction_manager.py', '.'),
	('pdf_bookmarks.py', '.'),
	('output_workspace.py', '.'),
	('pdf_fast_extractor.py', '.'),
	('pdf_workspace_compiler.py', '.'),
	('workspace_reader.py', '.'),
	('reader_overlay.py', '.'),
	('pdf_output_naming.py', '.'),
	('installer_utils.py', '.'),
	
	('multi_api_key_manager.py', '.'),
	('key_contexts.py', '.'),
	('script_ban_core.py', '.'),
	('forced_truncation.py', '.'),
	('request_schedule.py', '.'),
	('ollama_settings_dialog.py', '.'),
	('hf_search_core.py', '.'),
	('hf_search_dialog.py', '.'),
	('welcome_model_page.py', '.'),
	('individual_endpoint_dialog.py', '.'),
	('model_options.py', '.'),
	('hyphen_textwrap.py', '.'),
	
	# Duplicate detection
	('duplicate_detection_config.py', '.'),

	# Environment variable size limit workaround
	('large_env.py', '.'),

	# AuthGPT - ChatGPT subscription OAuth
	('authgpt_auth.py', '.'),
    ('authnan_auth.py', '.'),  # NanoGPT subscription browser login
	('reasoning_compatibility.py', '.'),
	('temperature_compatibility.py', '.'),
	('authgrok_auth.py', '.'),  # xAI Grok subscription OAuth
	('authgem_auth.py', '.'),
	('authcd_auth.py', '.'),  # Claude subscription OAuth
	('glm_proxy.py', '.'),
	('gemini_free.py', '.'),  # Google Search/Gemini browser-backed route
	('opera_aria.py', '.'),  # Opera Ask AI (Aria) backend route
	('token_encryption.py', '.'),
	('proxy_token_storage.py', '.'),

	# Antigravity Cloud Code proxy
	('ocagy_cli.py', '.'),  # OpenCode + opencode-antigravity-auth
	('autharena_proxy.py', '.'),
	('autharena_browser.py', '.'),
	('antigravity_proxy.py', '.'),

	# gRPC Gemini client
	('grpc_gemini_client.py', '.'),

	# EPUB Library & Reader: EXCLUDED in TurboLite (saves ~152 MB — removes Chromium)
	# ('epub_library.py', '.'),
	# ('library_cloud_ui.py', '.'),  # Library settings / Share (Qt; with epub_library)
	# ('reader_tts_ui.py', '.'),  # read-aloud bar (with epub_library)

	# RPG Maker handler
	('rpgmaker_handler.py', '.'),

    # Added: src scripts that were missing from this spec
    ('app_version.py', '.'),
    ('authnd_auth.py', '.'),
    ('authds_auth.py', '.'),
    ('cdp_browser.py', '.'),  # Chrome/Edge DevTools helper for authds/ and authchatgpt/
    ('authchatgpt_auth.py', '.'),  # ChatGPT web chat
    ('config_backup.py', '.'),
    ('epub_metadata_utils.py', '.'),
    ('glossary_compressor.py', '.'),
    ('glossary_match_shadow.py', '.'),
    ('glossary_matching.py', '.'),
    ('glossary_translit.py', '.'),
    ('html_output_utils.py', '.'),
    ('unified_glossary.py', '.'),
    ('vision_ocr_source_epub.py', '.'),
    # Multi-instance translation: GUI-free file -> instance planning
    ('instance_plan.py', '.'),
    # ... the instance processes and the main window's side of a run (Qt)
    ('instance_worker.py', '.'),
    ('instance_runs.py', '.'),
    # Mobile rewrite U1: GUI-free shared core + runtime gates
    ('mobile_runtime.py', '.'),
    ('app_paths.py', '.'),
    ('config_store.py', '.'),
    ('prompt_defaults.py', '.'),
    ('metadata_defaults.py', '.'),
    ('ollama_settings.py', '.'),
    ('key_pools.py', '.'),
    ('output_naming.py', '.'),
    ('pdf_mupdf_html.py', '.'),
    # Mobile rewrite U2: owner state/env/persistence mixins, HeadlessOwner, settings schema
    ('owner_state.py', '.'),
    ('run_env.py', '.'),
    ('settings_persistence.py', '.'),
    ('headless_owner.py', '.'),
    ('settings_schema.py', '.'),
    ('settings_schema_data.py', '.'),
    # GUI-free Library registry + source-EPUB resolver (epub_library re-exports it)
    ('library_core.py', '.'),
    # Mobile rewrite U3: stop protocol, job scope, text/compile jobs, input preparation, the
    # translation/glossary pipelines and the Direct Text chat store + stream (translator_gui imports them)
    ('stop_control.py', '.'),
    ('job_runner.py', '.'),
    ('text_jobs.py', '.'),
    ('input_preparation.py', '.'),
    ('translation_pipeline.py', '.'),
    ('direct_text_store.py', '.'),
    ('direct_text_stream.py', '.'),
    # Mobile rewrite U4: settings rules, model catalog, prompt profiles, key pools and the shared
    # OAuth helpers (translator_gui, other_settings, the key manager and the auth modules import them)
    ('settings_rules.py', '.'),
    ('model_catalog_core.py', '.'),
    ('prompt_profiles.py', '.'),
    ('auto_redaction.py', '.'),
    ('key_pool_service.py', '.'),
    ('oauth_session.py', '.'),
    ('auth_sessions_tab.py', '.'),
    # Mobile rewrite U5: Library covers, the reader document + live stream and the Progress Manager /
    # Glossary Progress cores (epub_library, Retranslation_GUI and TransateKRtoEN import them)
    ('library_covers.py', '.'),
    ('reader_doc.py', '.'),
    ('live_stream.py', '.'),
    ('progress_core.py', '.'),
    ('source_update.py', '.'),
    ('update_epub_tab.py', '.'),
    ('progress_actions.py', '.'),
    ('glossary_progress_core.py', '.'),
    ('interactive_css_presets.py', '.'),
    ('interactive_images_core.py', '.'),
    ('interactive_images_media.py', '.'),
    ('tts_core.py', '.'),
    ('tts_voice_setup.py', '.'),
    ('runtime_packages.py', '.'),  # downloaded packages (manga, PyTorch...): loader, installer, self-test
    ('tts_playback.py', '.'),
    ('interactive_images_progress_core.py', '.'),
    ('qa_image_review_core.py', '.'),
    ('qa_scan_client.py', '.'),
    ('interactive_images_runner.py', '.'),
    ('interactive_images_gui.py', '.'),
    # Mobile rewrite U6: the Glossary Editor document, the main window's glossary file actions and the
    # Parallel EPUB pair core (GlossaryManager_GUI, translator_gui and parallel_epub_glossary import them)
    ('glossary_document.py', '.'),
    ('glossary_files.py', '.'),
    ('glossary_history.py', '.'),
    ('glossary_history_dialog.py', '.'),
    ('parallel_epub_core.py', '.'),
    # Mobile rewrite U7: the image / generative and RPG Maker runners (translation_pipeline), the async
    # batch core (async_api_processor), the output tools core (other_settings) and the SDLXLIFF reviewer
    # core (Retranslation_GUI, progress_actions import them)
    ('image_job.py', '.'),
    ('rpgmaker_job.py', '.'),
    ('async_batch_core.py', '.'),
    ('output_tools_core.py', '.'),
    ('sdlxliff_review_core.py', '.'),
    # Mobile rewrite U9: the browser-driver seam (authnd_auth / gemini_free; the mobile WebViewBridge
    # registers a driver) and the GUI-free release check update_manager inherits (update_core)
    ('browser_driver.py', '.'),
    ('update_core.py', '.'),
    ('custom_endpoint_discovery.py', '.'),
    # Library cloud (Google Drive sync + Share via link): GUI-free shared core, also used by
    # Glossarion Mobile; the compile hooks in the core desktop modules import it
    ('share_hosting.py', '.'),
    ('share_hosting_gofile.py', '.'),
    ('share_hosting_litterbox.py', '.'),
    ('share_hosting_pixeldrain.py', '.'),
    ('share_hosting_send.py', '.'),
    ('share_hosting_transferit.py', '.'),
    ('google_drive_core.py', '.'),
    ('drive_sync_core.py', '.'),
    ('library_cloud.py', '.'),
    ('safe_image.py', '.'),
    ('tor_proxy.py', '.'),
]
# Add application files to datas
datas.extend(app_files)
# Interactive Images' built-in art style reference pictures (interactive_images_core.STYLE_REFERENCE_BUILTINS)
datas.append((os.path.join('art_style_refs', 'halgakos_human.jpg'), 'art_style_refs'))
datas.append((os.path.join('art_style_refs', 'halgakos_features.jpg'), 'art_style_refs'))
datas.append((os.path.join('art_style_refs', 'lilith.jpg'), 'art_style_refs'))
for _ui_icon in ('model_info.png', 'qa_aggressive.png', 'qa_quick_scan.png', 'qa_custom.png', 'use_button.png', 'tts_reasoning.png'):
    datas.append((os.path.join('ui_icons', _ui_icon), 'ui_icons'))
datas.append(('memory_usage_reporter.py', '.'))
datas.append(('tqdm_safety.py', '.'))
datas.append(('debug_env_vars.py', '.'))
datas.append(('enable_debug_mode.py', '.'))

# ============================================================================
# HIDDEN IMPORTS (Organized by category)
# ============================================================================

# Application modules
app_modules = [
    'manga_ocr_io',
    'gemini_policy',
    'request_parameters',
    'epub_package',
    'epub_special_files',
    'gender_tracking',
    'relations_tracking',
    'description_tracking',
    'relations_diagram_dialog',
    'title_tag_translation',
    'chapter_chunk_progress',
    'chapter_display_numbering',
    'TransateKRtoEN',
    'metadata_translation_worker',
    'subtitle_processor',
    'language_options',
    'metadata_progress',
    'translation_artifacts',
    'refinement_prompts',
    'extract_glossary_from_epub',
    'parallel_epub_glossary',
    'glossary_usage',
    'glossary_name_check',
    'ner_names',
    'payload_summary',
    'api_logistics',
    'qt_widget_helpers',
    'glossary_refinement',
    'glossary_translation_gate',
    'extract_glossary_from_txt',
    'glossary_process_worker',  # Glossary subprocess worker
    'chapter_extraction_worker',  # Chapter extraction subprocess worker
    'sdlxliff_extraction_worker',
    'sdlxliff_extraction_manager',
    'sdlxliff_extractor',
    'sdlxliff_converter',
    'script_ranges',
    'sdlxliff_sidecar_writer',
    'md_txt_sidecar_writer',  # MD/TXT sidecar writer (html2text)
    '_compress_worker',  # Lightweight image compression worker
    '_empty_attr_fix',  # Shared LLM Token Fix (empty-attr) helper
    'html_duplicate_cleanup',
    '_pdf_worker',  # PDF generation subprocess worker
    'pdf_generation_manager',  # PDF generation manager
    'chapter_extraction_manager',  # Chapter extraction manager
    'GlossaryManager',
    'GlossaryManager_GUI',
    'glossary_paths',
    'Retranslation_GUI',
    'QA_Scanner_GUI',
    'Chapter_Extractor',
    'image_reference_map',
    'PatternManager',
    'epub_converter',
    'image_archive_epub',
    'image_sort_core',
    'image_order_dialog',
    'html_archive_epub',
    'html_tag_entities',
    'emoticon_patterns',
    'qa_scan_runtime',
    'txt_processor',
    'scan_html_folder',
    'unified_api_client',
    'ollamapull',
    'koboldpull',
    'chrome_for_testing',
    'tts_reasoning',
    'verified_download',
    'ffmpeg_deps',
    'video_media',
    'whisper_on_device',
    'transcription_core',
    'subtitle_settings',
    'subtitle_ocr',
    'ppocr_engine',
    'manga_models',
    'subtitle_style',
    'subtitle_style_dialog',
    'video_subtitle_job',
    'video_subtitle_dialogs',
    'gguf_shards',
    'google_free_translate',
    'chapter_splitter',
    'history_manager',
    'image_translator',
    'check_epub_directory',
    'direct_imports',
    'splash_utils',
    'dpi_setup',
    'other_settings',      # Other Settings module
    'ai_hunter_enhanced',  # AI Hunter Enhanced module
    'dialog_animations',   # Dialog fade animations
    'spinning',            # Spinning icon helper
    'rotatable_label',     # Rotatable label widget
    'update_manager',
    'api_key_encryption',
	'http_logger',
	'shutdown_utils',
	'console_window',
	'async_api_processor',
	'metadata_batch_translator',
	'translate_headers_standalone',
	'review_dialog',
	'review_generator',
	'enhanced_text_extractor.py',
	'pdf_extractor',
	'_pdf_extraction_worker',
	'pdf_extraction_manager',
	'pdf_bookmarks',
	'output_workspace',
	'pdf_fast_extractor',
	'pdf_workspace_compiler',
	'workspace_reader',
	'reader_overlay',
	'pdf_output_naming',
	'installer_utils',
	'multi_api_key_manager.py',
	'individual_endpoint_dialog.py',
	'model_options',
	'hyphen_textwrap',
	'duplicate_detection_config',
	'large_env',
	'authnan_auth',  # NanoGPT subscription browser login
	'authgpt_auth',  # ChatGPT subscription OAuth
	'reasoning_compatibility',
	'temperature_compatibility',
	'authgrok_auth',  # xAI Grok subscription OAuth
	'authgem_auth',  # Gemini subscription OAuth
	'authcd_auth',  # Claude subscription OAuth
	'glm_proxy',  # Z.AI Coding Plan login proxy
	'gemini_free',  # Google Search/Gemini browser-backed route
	'opera_aria',  # Opera Ask AI (Aria) backend route
	'token_encryption',  # Encrypted token storage
	'proxy_token_storage',  # Encrypted proxy token storage
	'ocagy_cli',  # OpenCode + opencode-antigravity-auth
	'autharena_proxy',
	'autharena_browser',
	'antigravity_proxy',  # Antigravity Cloud Code proxy
	'grpc_gemini_client',  # gRPC Gemini client
	# 'epub_library',  # EXCLUDED in TurboLite — removes Chromium WebEngine (152 MB)
	# 'library_cloud_ui',  # Library settings / Share (Qt; with epub_library)
	# 'reader_tts_ui',  # read-aloud bar (with epub_library)
	'rpgmaker_handler',  # RPG Maker game file handler

    # Added: src modules that were missing from this spec
    'app_version',
    'authnd_auth',
    'authds_auth',
    'cdp_browser',  # Chrome/Edge DevTools helper for authds/ and authchatgpt/
    'authchatgpt_auth',  # ChatGPT web chat
    'config_backup',
    'enhanced_text_extractor',
    'epub_metadata_utils',
    'glossary_compressor',
    'glossary_match_shadow',
    'glossary_matching',
    'glossary_translit',
    'html_output_utils',
    'individual_endpoint_dialog',
    'multi_api_key_manager',
    'key_contexts',
    'script_ban_core',
    'forced_truncation',
    'request_schedule',
    'ollama_settings_dialog',
    'hf_search_core',
    'hf_search_dialog',
    'welcome_model_page',
    'tqdm_safety',
    'unified_glossary',
    'vision_ocr_source_epub',
    # Multi-instance translation: GUI-free file -> instance planning
    'instance_plan',
    # ... the instance processes and the main window's side of a run (Qt)
    'instance_worker',
    'instance_runs',
    # Mobile rewrite U1: GUI-free shared core + runtime gates
    'mobile_runtime',
    'app_paths',
    'config_store',
    'prompt_defaults',
    'metadata_defaults',
    'ollama_settings',
    'key_pools',
    'output_naming',
    'pdf_mupdf_html',
    # Mobile rewrite U2: owner state/env/persistence mixins, HeadlessOwner, settings schema
    'owner_state',
    'run_env',
    'settings_persistence',
    'headless_owner',
    'settings_schema',
    'settings_schema_data',
    # GUI-free Library registry + source-EPUB resolver (epub_library re-exports it)
    'library_core',
    # Mobile rewrite U3: stop protocol, job scope, text/compile jobs, input preparation, the
    # translation/glossary pipelines and the Direct Text chat store + stream (translator_gui imports them)
    'stop_control',
    'job_runner',
    'text_jobs',
    'input_preparation',
    'translation_pipeline',
    'direct_text_store',
    'direct_text_stream',
    # Mobile rewrite U4: settings rules, model catalog, prompt profiles, key pools and the shared
    # OAuth helpers (translator_gui, other_settings, the key manager and the auth modules import them)
    'settings_rules',
    'model_catalog_core',
    'prompt_profiles',
    'auto_redaction',
    'key_pool_service',
    'oauth_session',
    'auth_sessions_tab',
    # Mobile rewrite U5: Library covers, the reader document + live stream and the Progress Manager /
    # Glossary Progress cores (epub_library, Retranslation_GUI and TransateKRtoEN import them)
    'library_covers',
    'reader_doc',
    'live_stream',
    'progress_core',
    'source_update',
    'update_epub_tab',
    'progress_actions',
    'glossary_progress_core',
    'interactive_css_presets',
    'interactive_images_core',
    'interactive_images_media',
    'tts_core',
    'tts_voice_setup',
    'runtime_packages',  # downloaded packages (manga, PyTorch...): loader, installer, self-test
    'tts_playback',
    'interactive_images_progress_core',
    'qa_image_review_core',
    'qa_scan_client',
    'interactive_images_runner',
    'interactive_images_gui',
    # Mobile rewrite U6: the Glossary Editor document, the main window's glossary file actions and the
    # Parallel EPUB pair core (GlossaryManager_GUI, translator_gui and parallel_epub_glossary import them)
    'glossary_document',
    'glossary_files',
    'glossary_history',
    'glossary_history_dialog',
    'parallel_epub_core',
    # Mobile rewrite U7: the image / generative and RPG Maker runners (translation_pipeline), the async
    # batch core (async_api_processor), the output tools core (other_settings) and the SDLXLIFF reviewer
    # core (Retranslation_GUI, progress_actions import them)
    'image_job',
    'rpgmaker_job',
    'async_batch_core',
    'output_tools_core',
    'sdlxliff_review_core',
    # Mobile rewrite U9: the browser-driver seam (authnd_auth / gemini_free; the mobile WebViewBridge
    # registers a driver) and the GUI-free release check update_manager inherits (update_core)
    'browser_driver',
    'update_core',
    'custom_endpoint_discovery',
    # Library cloud (Google Drive sync + Share via link): GUI-free shared core, also used by
    # Glossarion Mobile; the compile hooks in the core desktop modules import it
    'share_hosting',
    'share_hosting_gofile',
    'share_hosting_litterbox',
    'share_hosting_pixeldrain',
    'share_hosting_send',
    'share_hosting_transferit',
    'google_drive_core',
    'drive_sync_core',
    'library_cloud',
    'safe_image',
    'tor_proxy',
]
# GUI Framework
gui_modules = [
    # TTKBootstrap
    'ttkbootstrap',
    'ttkbootstrap.constants',
    'ttkbootstrap.themes',
    'ttkbootstrap.style',
    'ttkbootstrap.utility',
    'ttkbootstrap.widgets',
    'ttkbootstrap.dialogs',
    'ttkbootstrap.tooltip',
    'ttkbootstrap.validation',
    'ttkbootstrap.scrolled',
    'ttkbootstrap.icons',
    'ttkbootstrap.colorutils',
    'ttkbootstrap.themes.standard',
    'ttkbootstrap.themes.user',
]

# EPUB/HTML Processing
epub_modules = [
    # EbookLib
    'ebooklib',
    'ebooklib.epub',
    'ebooklib.utils',
    'ebooklib.plugins',
    
    # BeautifulSoup
    'bs4',
    'bs4.element',
    'bs4.builder',
    'bs4.builder._html5lib',
    'bs4.builder._htmlparser',
    'bs4.builder._lxml',
    'soupsieve',
    
    # LXML
    'lxml',
    'lxml.etree',
    'lxml._elementpath',
    'lxml.html',
    'lxml.html.clean',
    'lxml.builder',
    'lxml.cssselect',
    
    # HTML processing
    'html5lib',
    'html5lib.treebuilders',
    'html5lib.treewalkers',
    'html5lib.serializer',
    'html',
    'html.parser',
    'html.entities',
    'cgi',
    'xml',
    'xml.etree',
    'xml.etree.ElementTree',
    'xml.dom',
    'xml.dom.minidom',
    'xml.parsers',
    'xml.parsers.expat',
]

# Image Processing (Enhanced for Manga)
image_modules = [
    'PIL',
    'PIL.Image',
    'PIL.ImageTk',
    'PIL.ImageDraw',
    'PIL.ImageFont',
    'PIL.ImageEnhance',
    'PIL.ImageFilter',
    'PIL.ImageOps',
    'PIL.ImageChops',
    'PIL.ImageStat',
    'PIL.ImagePalette',
    'PIL.ImageSequence',
    'PIL.ImageGrab',
    'PIL.ImageMath',
    'PIL.ImageMode',
    'PIL.ImageShow',
    'PIL.ImageTransform',
    'PIL.ImageQt',
    'PIL.ImageCms',
    'PIL._binary',
    'PIL._imaging',
    'PIL._imagingft',
    'PIL._imagingmath',
    'PIL._imagingtk',
    'PIL._imagingcms',
    'PIL._webp',
    
    # Image format plugins
    'PIL.BmpImagePlugin',
    'PIL.GifImagePlugin',
    'PIL.JpegImagePlugin',
    'PIL.PngImagePlugin',
    'PIL.PpmImagePlugin',
    'PIL.TiffImagePlugin',
    'PIL.WebPImagePlugin',
    'PIL.IcoImagePlugin',
    'PIL.ImImagePlugin',
    'PIL.Jpeg2KImagePlugin',
    'PIL.MspImagePlugin',
    'PIL.PcxImagePlugin',
    'PIL.SgiImagePlugin',
    'PIL.TgaImagePlugin',
    'PIL.XbmImagePlugin',
    'PIL.XpmImagePlugin',
    'PIL.DdsImagePlugin',
    'PIL.BlpImagePlugin',
    'PIL.FtexImagePlugin',
    
    'olefile',
]

# AI/API Clients (Including Google Cloud Vision)
api_modules = [
    # Google AI
    'google',
	'google.genai',
	'google.genai.types',
	# Interactions (Gemini Omni, Lyria 3) are imported lazily by Client.interactions
	'google.genai.interactions',
	'google.genai._gaos',
	'google.genai._gaos.google_genai',
    'google.auth',
    'google.auth.transport',
    'google.auth.transport.requests',
    'google.auth.transport.grpc',
    'google.auth.crypt',
    'google.auth.exceptions',
    'google.oauth2',
    'google.oauth2.credentials',
    'google.api_core',
    'google.api_core.client_options',
    'google.api_core.exceptions',
    'google.api_core.gapic_v1',
    'google.api_core.operations_v1',
    'google.api_core.protobuf_helpers',
    'google.protobuf',
    'google.protobuf.message',
    'google.protobuf.descriptor',
    'google.protobuf.json_format',
    'google.protobuf.internal',
    'google.protobuf.reflection',
    'google.rpc',
    'google.type',
    
    # Azure (for Azure OpenAI endpoints - NOT Computer Vision)
    'azure',
    'azure.core',
    'azure.core.credentials',
    'azure.core.exceptions',
    'azure.core.pipeline',
    'azure.core.pipeline.transport',
    'azure.core.pipeline.policies',
    'azure.core.rest',
    'azure.core.tracing',
    'azure.core.utils',
    'azure.identity',
    'azure.common',
    
    # Additional Azure dependencies
    'isodate',  # Required by Azure
    'oauthlib',  # May be required for Azure auth
    'requests_oauthlib',  # May be required for Azure auth
	
	# Google Cloud Translate
	'google.cloud.translate',
	'google.cloud.translate_v2',
	'google.cloud.translate_v3',
	'google.cloud.translate_v3.types',
	'google.cloud.translate_v3.services',
	'google.cloud.translate_v3.services.translation_service',
	
	# DeepL
	'deepl',
	'deepl.deepl_client',
	'deepl.api_data',
	'deepl._base_client',
	'deepl._http_client',
	'deepl.exceptions',
	'deepl.util',
    
    'proto',
    'proto.message',
    'grpcio',
    'grpcio_status',
    'googleapis_common_protos',
	
    
    # OpenAI
    'openai',
    'openai.api_resources',
    'openai.error',
    'openai.util',
    'openai.version',
    'openai.api_requestor',
    'openai.openai_response',
    'openai._base_client',
    'openai._constants',
    'openai._models',
    'openai._response',
    'openai._legacy_response',
    'openai._streaming',
    'openai._exceptions',
    'openai.resources',
    'openai.resources.chat',
    'openai.resources.completions',
    'openai.types',
    'openai.types.chat',
    
    # Anthropic
    'anthropic',
    'anthropic._client',
    'anthropic._base_client',
    'anthropic._constants',
    'anthropic._models',
    'anthropic._response',
    'anthropic._streaming',
    'anthropic._exceptions',
    'anthropic.resources',
    'anthropic.resources.messages',
    'anthropic.types',
    'anthropic.types.message',
    'anthropic.types.content_block',
    'anthropic.types.usage',
    
    # HTTP clients
    'httpx',
    'httpx._client',
    'httpx._config',
    'httpx._models',
    'httpx._transports',
    'httpx._types',
    'httpcore',
    'httpcore._sync',
    'httpcore._async',
    'h11',
    'h11._connection',
    'h11._events',
    'h11._state',
    'h11._util',
    'h11._writers',
    'h2',
    'hyperframe',
    'hpack',
    'socksio',
    'sniffio',
    'anyio',
    'anyio._core',
    'anyio._core._eventloop',
    'anyio.streams',
    'anyio.streams.memory',
    # httpx2 stack: openai 3, anthropic 2, mistralai 3, google-genai 3
    'httpx2',
    'httpx2._client',
    'httpx2._config',
    'httpx2._transports',
    'httpx2._transports.default',
    'httpcore2',
    'truststore',
    'jiter',
    'distro',
    'docstring_parser',
    'opentelemetry',
    'opentelemetry.trace',
    'opentelemetry.context',
    'opentelemetry.context.contextvars_context',
]

# Text Processing & NLP
text_modules = [

    # Language detection
    'langdetect',
    'langdetect.detector',
    'langdetect.lang_detect_exception',
    'langdetect.language',
    'langdetect.detector_factory',
    'langdetect.utils',
	
	# Fuzzy string matching (ADD THIS SECTION)
    'rapidfuzz',
    'rapidfuzz.fuzz',
    'rapidfuzz.process',
    'rapidfuzz.distance',
    'rapidfuzz.utils',
    
    # Token counting
    'tiktoken',
    'tiktoken_ext',
    'tiktoken_ext.openai_public',
    'tiktoken.core',
    'tiktoken.registry',
    'tiktoken.load',
    'tiktoken.model',
	
	# Markdown2
	'markdown2',
    'markdown2.extras',

    # HTML to text conversion
    'html2text',
    'html2text.__init__',
    'html2text.config',
    'html2text.compat',
    'html2text.utils',
	
	# ilru cache
	'functools',
	'lru',
 
    # AI Hunter (Datasketch)
    'datasketch',
    'datasketch.minhash',
    'datasketch.lsh',
    'datasketch.lshensemble',
    'datasketch.weighted_minhash',
    'datasketch.hyperloglog',
    'datasketch.lshforest',
    'datasketch.lean_minhash',
    'datasketch.hashfunc',
    'datasketch.storage',
    'datasketch.experimental',
    'datasketch.version',
    
    # Regex
    'regex',
    'regex._regex',
    'regex._regex_core',
    're',
    '_sre',
    'sre_compile',
    'sre_parse',
    'sre_constants',
    
    # JSON processing
    'json',
    'json.decoder',
    'json.encoder',
    'json.scanner',
    '_json',
    'simplejson',  # fallback
]

# Network & System
network_modules = [
    'requests',
    'requests.models',
    'requests.sessions',
    'requests.auth',
    'requests.cookies',
    'requests.exceptions',
    'requests.packages',
    'requests.packages.urllib3',
    'requests.adapters',
    'requests.api',
    'requests.structures',
    'requests.utils',
    'urllib',
    'urllib.parse',
    'urllib.request',
    'urllib.error',
    'urllib.response',
    'urllib3',
    'urllib3.connection',
    'urllib3.connectionpool',
    'urllib3.poolmanager',
    'urllib3.response',
    'urllib3.util',
    'urllib3.util.ssl_',
    'urllib3.util.retry',
    'urllib3.contrib',
    'certifi',
    'certifi.core',
    'ssl',
    '_ssl',
    'socket',
    '_socket',
    'select',
    'selectors',
    'socketserver',
    'http',
    'http.client',
    'http.server',
    'http.cookies',
    'http.cookiejar',
    'email',
    'email.utils',
    'email.message',
    'email.header',
    'email.charset',
    'email.encoders',
    'email.errors',
    'email.generator',
    'email.iterators',
    'email.mime',
    'email.parser',
    'email.policy',
    'mimetypes',
    'base64',
    'binascii',
    'quopri',
    'uu',
]

# Data Processing
data_modules = [
    'csv',
    '_csv',
    'pickle',
    '_pickle',
    'cPickle',
    'cpickle',
    'shelve',
    'dbm',
    'sqlite3',
    '_sqlite3',
    'gzip',
    'zlib',
    'bz2',
    '_bz2',
    'lzma',
    '_lzma',
    'zipfile',
    'tarfile',
    'shutil',
    'glob',
    'fnmatch',
    'pathlib',
    'tempfile',
    'io',
    '_io',
    'StringIO',
    'BytesIO',
    'hashlib',
    '_hashlib',
    '_blake2',
    '_sha3',
    'hmac',
    'secrets',
    '_random',
    'bisect',
    '_bisect',
    'heapq',
    '_heapq',
    'array',
    'collections',
    'collections.abc',
    '_collections',
    '_collections_abc',
]

# System & OS
system_modules = [
    'os',
    'os.path',
    'ntpath',
    'posixpath',
    'genericpath',
    'stat',
    '_stat',
    'sys',
    'platform',
    'subprocess',
    '_subprocess',
    '_winapi',
    'msvcrt',
    '_msvcrt',
    'errno',
    'signal',
    '_signal',
    'atexit',
    'gc',
    '_gc',
    'multiprocessing',
    'multiprocessing.freeze_support',
    'multiprocessing.connection',
    'multiprocessing.pool',
    'multiprocessing.process',
    'threading',
    'queue',
    'concurrent',
    'concurrent.futures',
    'concurrent.futures._base',
    'asyncio',
    'asyncio.base_events',
    'asyncio.events',
    'asyncio.futures',
    'asyncio.tasks',
    'asyncio.protocols',
    'asyncio.streams',
    'asyncio.subprocess',
    'asyncio.queues',
    'ctypes',
    'ctypes.util',
    'ctypes.wintypes',
    'aiohttp',
    'aiofiles',
	'yarl',  # URL handling for aiohttp
    'multidict',  # Required by aiohttp
    'async_timeout',  # Required by aiohttp
    'attrs',  # Required by aiohttp
    'charset_normalizer',  # Encoding detection
]

# Date & Time
datetime_modules = [
    'datetime',
    'time',
    'calendar',
    'zoneinfo',
    '_zoneinfo',
    'tzdata',
    'pytz',
    'dateutil',
    'dateutil.parser',
    'dateutil.tz',
    'dateutil.relativedelta',
    'dateutil.rrule',
]

# Utilities & Helpers
utility_modules = [
    'tqdm',
    'tqdm.auto',
	'dataclasses',
    'tqdm.std',
    'tqdm.gui',
	'dataclasses',
    'tqdm.notebook',
	'concurrent.futures',
    'tqdm.utils',
    'tqdm.cli',
    'logging',
    'logging.handlers',
    'logging.config',
    'warnings',
    'traceback',
    'contextlib',
    'functools',
    'itertools',
    'operator',
    'copy',
    'weakref',
    'gc',
    'atexit',
    'signal',
    'locale',
    'gettext',
    'uuid',
    'random',
    'math',
    'decimal',
    'fractions',
    'numbers',
    'cmath',
    'statistics',
    'argparse',
    'getopt',
    'cmd',
    'shlex',
    'pprint',
    'reprlib',
    'dis',
    'inspect',
    'ast',
    'importlib',
    'importlib.util',
    'importlib.machinery',
    'importlib.metadata',
    'importlib.resources',
    'pkg_resources',
    'pkg_resources._vendor',
    'pkg_resources.extern',
    'setuptools',
    'distutils',
    'sysconfig',
    'site',
    'sitecustomize',
    'usercustomize',
    'dotenv',
    'python-dotenv',
    'os.environ',
    'dotenv.main',
    'dotenv.parser',
    'dataclasses',  # For manga TextRegion dataclass
    # ADDED: Version parsing for update manager
    'packaging',
    'packaging.version',
    'packaging.specifiers',
    'packaging.requirements',
	'cryptography',
    'cryptography.fernet',
    'cryptography.hazmat',
    'cryptography.hazmat.primitives',
    'cryptography.hazmat.primitives.kdf',
    'cryptography.hazmat.primitives.kdf.pbkdf2',
    'cryptography.hazmat.primitives.hashes',
    'cryptography.hazmat.backends',
    'cryptography.hazmat.backends.openssl',
	'numpy',
]

# Encoding support
encoding_modules = [
    'encodings',
    'encodings.utf_8',
    'encodings.ascii',
    'encodings.latin_1',
    'encodings.cp1252',
    'encodings.cp437',
    'encodings.utf_16',
    'encodings.utf_16_le',
    'encodings.utf_16_be',
    'encodings.utf_32',
    'encodings.utf_32_le',
    'encodings.utf_32_be',
    'encodings.unicode_escape',
    'encodings.raw_unicode_escape',
    'encodings.idna',
    'encodings.aliases',
    'codecs',
]

# Combine all hidden imports
hiddenimports.append('memory_usage_reporter')
hiddenimports.append('tqdm_safety')
hiddenimports.extend(app_modules)
hiddenimports.extend(gui_modules)
hiddenimports.extend(epub_modules)
hiddenimports.extend(image_modules)
hiddenimports.extend(api_modules)
hiddenimports.extend(text_modules)
hiddenimports.extend(network_modules)
hiddenimports.extend(data_modules)
hiddenimports.extend(system_modules)
hiddenimports.extend(datetime_modules)
hiddenimports.extend(utility_modules)
hiddenimports.extend(encoding_modules)

# Remove duplicates
hiddenimports = list(set(hiddenimports))

# ============================================================================
# EXCLUSIONS (Packages to exclude to reduce size)
# ============================================================================

# websocket-client: cdp_browser (authchatgpt, authds) and opera_aria import it inside functions
hiddenimports.append('websocket')

# SLIM (docs/lite_builds_bloat_report.md): hidden imports nothing in the app
# imports (no src module uses pytz, sqlite3 or lru; PyInstaller still collects
# any of them a shipped package really imports). setuptools/pkg_resources stay:
# cffi pulls them in anyway, and pyi_rth_pkgres needs pkg_resources.
_SLIM_UNUSED_HIDDEN = {'pytz', 'sqlite3', '_sqlite3', 'lru'}
hiddenimports = [h for h in hiddenimports if h not in _SLIM_UNUSED_HIDDEN]

excludes = [
    'av', 'av.*',  # PyAV: only the phone app uses it (desktop runs the ffmpeg program)
    # POE (no longer needed; imports guarded by try/except)
    'poe_api_wrapper', 'poe_api_wrapper.*',
    'ballyregan', 'ballyregan.*',

    # ============================================================================
    # MACHINE LEARNING & AI FRAMEWORKS (MAJOR SIZE REDUCTION)
    # ============================================================================
    
    # PyTorch ecosystem (~800MB)
    'torch', 'torch.*','torch-*',
    'torchvision', 'torchvision.*', 
    'torchaudio', 'torchaudio.*',
    'torch.nn', 'torch.nn.*',
    'torch.cuda', 'torch.cuda.*',
    'torch.jit', 'torch.onnx', 'torch.autograd',
    'torch.optim', 'torch.utils', 'torch.distributed',
    'torch.multiprocessing', 'torch.serialization',
    'torch.nn.modules.*',
    
    # HuggingFace ecosystem (~400MB)
    'transformers', 'transformers.*',
    'tokenizers', 'tokenizers.*',
    'huggingface_hub', 'huggingface_hub.*',
    'safetensors', 'safetensors.*',
    'accelerate', 'accelerate.*',
    
    # Computer Vision & YOLO (~200MB)
    'ultralytics', 'ultralytics.*',
    'ultralytics-thop',
    
    # ONNX Runtime (~300MB)
    'onnx', 'onnx.*',
    'onnxruntime', 'onnxruntime.*',
    'onnxruntime-gpu',
    'onnxruntime.capi', 'onnxruntime.capi.*',
    'onnxruntime.tools', 'onnxruntime.transformers',
    'onnxruntime.backend', 'onnxruntime.backend.*',
    'onnxruntime_extensions', 'onnxruntime_extensions.*',
    
    # OCR Libraries (~300MB) - MAJOR ADDITION
    'easyocr', 'easyocr.*',
    'manga-ocr', 'manga_ocr.*',
    'paddleocr', 'paddleocr.*',
    'paddlepaddle', 'paddlepaddle.*',
    'paddlex', 'paddlex.*',
    'python-doctr', 'python_doctr.*',
    
    # Multiple OpenCV versions (~150MB) - MAJOR ADDITION
    'opencv-contrib-python',
    'opencv-python',  # Keep opencv-python-headless only
	'cv2',
    'cv2.contrib',
    
    # Scientific Computing (Optional)
    'matplotlib', 'matplotlib.*',
    'pandas', 'pandas.*',
    'scikit-image', 'skimage', 'skimage.*',
    'sklearn', 'sklearn.*',
    
    # Silent truncation detection deps (optional, too heavy for lite build ~100MB)
    'sentence_transformers', 'sentence_transformers.*',
    'deep_translator', 'deep_translator.*',
    'scikit-learn',
    
	# Remove AVIF support if not needed (7MB)
    'PIL._avif',
    'pillow.libs',
    
    # Remove PDF support if not needed (5MB)
    'pypdfium2', 'pypdfium2.*',
    'pypdfium2_raw',
	
	# Scientific/Data formats (15MB savings)
    'h5py', 'h5py.*',
    'tables', 'tables.*',
    
    # Geographic/Geometry (2MB)
    'shapely', 'shapely.*',
    'Shapely', 'Shapely.*',
    
    # Audio processing (2MB)
    'soundfile', 'soundfile.*',
    '_soundfile_data',
    'librosa', 'librosa.*',
	
	# Fix numpy source directory issue
    'numpy.f2py',
    'numpy.f2py.*',
    'numpy.testing',
    'numpy.testing.*',
    'numpy.tests',
    'numpy.distutils',
    'numpy.distutils.*',
    'numpy.doc',
    'numpy.conftest',
    # ============================================================================
    # CUDA & GPU LIBRARIES
    # ============================================================================
    'nvidia', 'nvidia.*',
    'cuda', 'cudart', 'cublas', 'curand', 'cusparse', 'cufft',
    'cutlass', 'nccl', 'nvtx', 'cudnn',
    
    # ============================================================================
    # OTHER ML FRAMEWORKS
    # ============================================================================
    'tensorflow', 'tensorflow.*',
    'tensorflow_hub', 'tensorboard',
    'keras', 'keras.*',
    'jax', 'jax.*', 'flax', 'flax.*',
    'xformers', 'triton',
    
    # ============================================================================
    # DEVELOPMENT & TESTING TOOLS
    # ============================================================================
    'pytest', 'nose', 'unittest', 'doctest', 'test', 'tests',
    'IPython', 'jupyter', 'notebook', 'ipykernel', 'ipywidgets',
    'pylint', 'black', 'flake8', 'mypy', 'coverage',
    'sphinx', 'docutils',
    
    # ============================================================================
    # ALTERNATIVE GUI FRAMEWORKS
    # ============================================================================
    'PyQt5', 'PyQt6', 'PySide2',
    'wx', 'kivy', 'pygame',
    
    # ============================================================================
    # TKINTER (No longer used)
    # ============================================================================
    'tkinter', 'tkinter.*', '_tkinter',
    
    # ============================================================================
    # WEB FRAMEWORKS
    # ============================================================================
    'tornado', 'flask', 'django', 'fastapi', 'uvicorn',
    
    # ============================================================================
    # OPTIONAL/RARELY USED PACKAGES
    # ============================================================================
    'dask', 'dask.*',
    'cupy', 'sparse',
    'colorama',  # Unless you need colored console output
    'win32com', 'pythoncom',  # Unless you need Windows COM
    
    # ============================================================================
    # ADDITIONAL HEAVY PACKAGES FROM YOUR ENVIRONMENT
    # ============================================================================
    'modelscope', 'modelscope.*',
    # Argos Translate (exclude from lite)
    'argostranslate', 'argostranslate.*',
    'aistudio-sdk',
    'bce-python-sdk',
    'briefcase',
    'cookiecutter',
    'fugashi', 'unidic-lite', 'jaconv',  # Japanese text processing
    'python-bidi',  # BiDi text
	
		
	# MORE AGGRESSIVE EXCLUDES
	'bitsandbytes', 'bitsandbytes.*',
	'polars', 'polars.*',
	'pyarrow', 'pyarrow.*',
    'scipy', 'scipy.*',
    'scipy.libs',
	
	# Force exclude ALL torch variants
	'*torch*',
	'torch*',
	'_torch*',

    # ============================================================================
    # PLAYWRIGHT - 98 MB uncompressed bundled Node.js runtime
    # ============================================================================
    'playwright', 'playwright.*',

    # ============================================================================
    # QTWEBENGINE / CHROMIUM - excluded to save ~152 MB exe size.
    # epub_library.py is not bundled in TurboLite, so this is safe.
    # ============================================================================
    'PySide6.QtWebEngineWidgets', 'PySide6.QtWebEngineCore',
    'PySide6.QtWebEngineQuick',

    # ============================================================================
    # WEASYPRINT + GTK/Cairo/Pango stack - excluded in TurboLite.
    # PDF generation is not needed; this also drops the MSYS2 DLL payload.
    # ============================================================================
    'weasyprint', 'weasyprint.*',
    'cairocffi', 'cairocffi.*',
    'cairosvg', 'cairosvg.*',
    'tinycss2', 'tinycss2.*',
    'cssselect2', 'cssselect2.*',
    'pydyf', 'pydyf.*',
    'zopfli', 'zopfli.*',
    'brotli',

    # ============================================================================
    # PDF STACK — TurboLite has no PDF output or viewing
    # ============================================================================
    'pymupdf', 'pymupdf.*', 'fitz', 'fitz.*',
    'reportlab', 'reportlab.*',
    'fontTools', 'fontTools.*',
    'pypdf', 'pypdf.*',
    'pdfminer', 'pdfminer.*',
    'pyhanko', 'pyhanko.*',
    'pyhanko_certvalidator', 'pyhanko_certvalidator.*',
    'uritools',        # pyhanko dependency
    'qrcode', 'qrcode.*',
    'barcode', 'barcode.*',

    # ============================================================================
    # UNUSED PYTHON PACKAGES — TurboLite
    # ============================================================================
    'pygments', 'pygments.*',    # syntax highlighter (~3.6 MB)
    'redis', 'redis.*',          # Redis client (~1.3 MB)
    'rich', 'rich.*',            # terminal pretty-printer (~1 MB)
    'ttkbootstrap', 'ttkbootstrap.*',  # legacy tkinter theme, not used
    # NOTE: setuptools/pkg_resources/distutils are NOT in excludes because
    # PyInstaller's hook-distutils.py aliases them internally and crashes if
    # they are pre-excluded. They are stripped via a.pure filter instead.

    # ============================================================================
    # VERTEX AI / GOOGLE CLOUD AIPLATFORM - TurboLite: intentionally excluded
    # Most users use Gemini/OpenAI directly; the full dep chain is ~60 MB.
    # ============================================================================
    'google.cloud.aiplatform', 'google.cloud.aiplatform.*',
    'google.cloud.aiplatform_v1', 'google.cloud.aiplatform_v1.*',
    'google.cloud.resourcemanager', 'google.cloud.resourcemanager.*',
    'google.cloud.resourcemanager_v3', 'google.cloud.resourcemanager_v3.*',
    'google.cloud.bigquery', 'google.cloud.bigquery.*',
    'vertexai', 'vertexai.*',
    # ============================================================================
    # SLIM (docs/lite_builds_bloat_report.md): reached only through optional or
    # lazy imports this tier never runs
    # ============================================================================
    # Manga stack modules PyInstaller follows from try-guarded lazy imports in
    # stop_control, translator_gui and translation_pipeline (no manga in this tier)
    'manga_translator', 'ocr_manager', 'bubble_detector', 'local_inpainter',
    'ImageRenderer', 'manga_editor_core', 'manga_env', 'manga_runner',
    'manga_settings_dialog', 'doctr', 'doctr.*',
    # google.genai's optional MCP support (try-guarded); websockets' optional router
    'mcp', 'mcp.*', 'werkzeug', 'werkzeug.*',
    # xhtml2pdf fallback: reportlab is excluded above, so it can never run
    'xhtml2pdf', 'xhtml2pdf.*', 'svglib', 'svglib.*',
    'asn1crypto', 'asn1crypto.*', 'arabic_reshaper', 'arabic_reshaper.*',
]

# ============================================================================
# ANALYSIS
# ============================================================================

a = Analysis(
    ['translator_gui.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=['.'],  # Use custom hooks in current directory (bypasses PySide6.QtNetwork SSL check)
    hooksconfig={},
    runtime_hooks=['pyi_rth_win32_runtime.py'],  # Fix R6034 runtime conflicts
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

from spec_slim import exclude_windows_system_icu
exclude_windows_system_icu(a)

# Simple cleanup after Analysis + Fix R6034 runtime conflicts
a.binaries = [b for b in a.binaries if not any([
    b[0].endswith('opencv_videoio_ffmpeg490_64.dll'),
    'scipy.libs' in b[0],
    '_avif' in b[0],
    'pypdfium' in b[0],
    'metrics_cpp_avx2' in b[0],
    'hdf5.dll' in b[0],
    'libsndfile' in b[0],
    'geos-' in b[0],
    # Remove conflicting MSVC runtime DLLs (keep only system ones)
    b[0].lower() in ['msvcr90.dll', 'msvcp90.dll', 'msvcr100.dll', 'msvcp100.dll',
                     'msvcr110.dll', 'msvcp110.dll', 'msvcr120.dll', 'msvcp120.dll'],
    # Strip playwright binary driver (Node.js runtime, 85 MB uncompressed)
    b[0].startswith('playwright'),
    # Strip QtWebEngine Chromium binaries (~152 MB uncompressed)
    'Qt6WebEngineCore' in b[0],
    'QtWebEngineProcess' in b[0],
    b[0].startswith('PySide6\\Qt6WebEngine'),
    # Strip pymupdf — PDF rendering, not needed in TurboLite
    b[0].startswith('pymupdf\\'),
    b[0].startswith('pymupdf/'),
    'mupdfcpp' in b[0],
    '_mupdf' in b[0],
    # ---- TurboLite: unused PySide6 components ----
    # Software OpenGL fallback (~20 MB) — hardware-accelerated path is used
    b[0].lower() == 'pyside6\\opengl32sw.dll' or b[0].lower() == 'opengl32sw.dll',
    # FFmpeg codecs — no video playback in the app (~17 MB)
    'avcodec-' in b[0],
    'avformat-' in b[0],
    'avutil-' in b[0],
    'swresample-' in b[0],
    # Qt Quick / QML engine — not used (~11 MB)
    'Qt6Quick' in b[0],
    'Qt6Qml' in b[0],
    'Qt6QmlMeta' in b[0],
    'Qt6QmlModels' in b[0],
    'Qt6QmlWorker' in b[0],
    # Qt Pdf — no PDF viewer in TurboLite (~5 MB)
    b[0] == 'PySide6\\Qt6Pdf.dll' or b[0] == 'Qt6Pdf.dll',
    # Qt OpenGL module — only needed for OpenGL widgets, app uses software rendering
    b[0] == 'PySide6\\Qt6OpenGL.dll' or b[0] == 'Qt6OpenGL.dll',
    # Qt Multimedia — no audio/video playback (~1 MB)
    'Qt6Multimedia' in b[0],
    # Qt Quick Controls / Shapes / Templates
    'Qt6QuickControls' in b[0],
    'Qt6QuickShapes' in b[0],
    'Qt6QuickTemplates' in b[0],
    'Qt6QuickDialogs' in b[0],
    'Qt6VirtualKeyboard' in b[0],
    'Qt6Charts' in b[0],
    'Qt6DataVisualization' in b[0],
    'Qt6Location' in b[0],
    'Qt6Positioning' in b[0],
    'Qt6RemoteObjects' in b[0],
    'Qt6Sensors' in b[0],
    'Qt6SerialBus' in b[0],
    'Qt6SerialPort' in b[0],
    'Qt6Sql' in b[0],
    'Qt6Test' in b[0],
    'Qt6TextToSpeech' in b[0],
    'Qt6WebSockets' in b[0],
    'Qt6Xml' in b[0],
])]

# Remove torch, playwright data, QtWebEngine/WeasyPrint/PDF data files
a.datas = [d for d in a.datas if not any([
    'torch' in d[0].lower(),
    'torch-' in d[0],
    '.dist-info' in d[0] and 'torch' in d[0].lower(),
    # Playwright data
    d[0].startswith('playwright'),
    d[0].startswith('playwright\\'),
    # QtWebEngine resource files (icudtl.dat, *.pak devtools)
    'qtwebengine' in d[0].lower(),
    d[0].startswith('PySide6\\resources\\qtwebengine'),
    d[0] == 'PySide6\\resources\\icudtl.dat',
    # pymupdf data
    d[0].startswith('pymupdf'),
    # PySide6 translations (~6.6 MB) — UI locale files not needed
    d[0].startswith('PySide6\\translations'),
    d[0].startswith('PySide6/translations'),
    # PySide6 QML plugins — not needed without Qt Quick
    d[0].startswith('PySide6\\qml'),
    d[0].startswith('PySide6/qml'),
])]

a.pure = [p for p in a.pure if not any([
    'torch' in str(p).lower(),
    'pytorch' in str(p).lower(),
    '_torchcodec' in str(p),
    # Playwright Python modules
    str(p[0]).startswith('playwright'),
    # ---- TurboLite: strip entire Vertex AI / aiplatform stack (~60 MB) ----
    # Most users don't use Vertex Model Garden on TurboLite.
    str(p[0]).startswith('google.cloud.aiplatform'),
    str(p[0]).startswith('google.cloud.resourcemanager'),
    str(p[0]).startswith('google.cloud.bigquery'),
    str(p[0]).startswith('vertexai'),
    # ---- TurboLite: PDF stack (not used, WeasyPrint excluded) ----
    str(p[0]).startswith('pymupdf'),
    str(p[0]).startswith('fitz'),
    str(p[0]).startswith('reportlab'),
    str(p[0]).startswith('fontTools'),
    str(p[0]).startswith('pypdf'),
    str(p[0]).startswith('pdfminer'),
    str(p[0]).startswith('pyhanko'),
    str(p[0]).startswith('pyhanko_certvalidator'),
    str(p[0]).startswith('uritools'),          # pyhanko dep
    str(p[0]).startswith('barcode'),           # pyhanko dep
    str(p[0]).startswith('qrcode'),            # pyhanko dep
    # ---- TurboLite: unused Python packages ----
    str(p[0]).startswith('pygments'),          # syntax highlighter (~3.6 MB)
    str(p[0]).startswith('redis'),             # Redis client (~1.3 MB)
    str(p[0]).startswith('rich'),              # terminal pretty-printer (~1 MB)
    str(p[0]).startswith('ttkbootstrap'),      # old tkinter theme, not used (~0.8 MB)
    str(p[0]).startswith('tkinter'),           # tkinter itself
    str(p[0]).startswith('_tkinter'),
    # NOTE: setuptools / pkg_resources / distutils are intentionally NOT stripped
    # here. PyInstaller injects pyi_rth_pkgres.py as a runtime hook which imports
    # pkg_resources unconditionally before any user code runs → stripping it
    # causes "No module named 'pkg_resources'" and the exe won't launch.
])]

# ============================================================================
# SLIM (docs/lite_builds_bloat_report.md)
# ============================================================================
# QtMultimedia(Widgets) and QtWebSockets cannot load here: their Qt6 DLLs are
# filtered out above (the media player shows its "unavailable" label, autharena/
# refuses without WebEngine). Same for the FFmpeg scaler, the Qt Pdf image plugin
# and the virtual-keyboard input plugin.
from spec_slim import slim_analysis, pyside6_unused_bindings
slim_analysis(a, 'TURBOLITE', extra=pyside6_unused_bindings([
    'QtMultimedia.pyd', 'QtMultimediaWidgets.pyd', 'QtWebSockets.pyd', 'swscale-8.dll',
    'plugins/multimedia/', 'plugins/imageformats/qpdf.dll', 'plugins/platforminputcontexts/',
]))

# ============================================================================
# PYZ (Python Zip archive)
# ============================================================================

pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=block_cipher
)

# ============================================================================
# EXECUTABLE CONFIGURATION
# ============================================================================

if ONE_FILE:
    # Single file executable
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=ENABLE_UPX,
        upx_exclude=[
            'vcruntime140.dll',  # Don't compress Windows runtime
            'python*.dll',       # Don't compress Python DLLs
            'api-ms-win-*.dll',  # Don't compress Windows API DLLs
            'ucrtbase.dll',      # Don't compress Universal CRT
            'msvcp*.dll',        # Don't compress MSVC runtime
        ],
        runtime_tmpdir=None,
        console=ENABLE_CONSOLE,
        disable_windowed_traceback=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=APP_ICON,
        version=get_windows_version_info(APP_NAME),
    )
else:
    # Folder distribution
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=ENABLE_CONSOLE,
        disable_windowed_traceback=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=APP_ICON,
        version=get_windows_version_info(APP_NAME),
    )
    
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=ENABLE_UPX,
        upx_exclude=[
            'vcruntime140.dll',
            'python*.dll',
            'api-ms-win-*.dll',
            'ucrtbase.dll',
            'msvcp*.dll',
        ],
        name=APP_NAME.replace(' ', '_'),
    )

# ============================================================================
# NOTES
# ============================================================================

"""
Build Instructions:
1. Install PyInstaller: pip install pyinstaller
2. Install all dependencies: pip install -r requirements.txt
3. Run: pyinstaller translator.spec

Optimization Tips:
- Set ENABLE_UPX = True for smaller file size (but slower startup)
- Set ONE_FILE = False for faster startup but folder distribution
- Other Settings > Debug Controls > Show CMD opens a console at runtime (console_window)

This build includes:
- Datasketch for enhanced QA scanning performance
- AI Hunter Enhanced for improved duplicate detection
- Complete API client support (Google, OpenAI, Anthropic)
- DeepL and Google Translate for traditional translation APIs 
- Full text processing and analysis capabilities
- Manga text detection with Google Cloud Vision OCR support
- Manga text translation with API key
- OpenCV for advanced image processing
- Auto-update functionality with GitHub release checking

The executable will be ~160MB due to included ML libraries and OpenCV.

Windows version information:
Publisher and version metadata come from windows_version_info.py and app_version.py.
Sign the finished executable separately for a verified Windows publisher identity.

Note: Warnings about missing 'dask', 'torch', 'cupy', etc. are expected
and safe to ignore. These are optional scipy dependencies.

For manga translation:
- Google Cloud Vision API credentials required (JSON file)
- OpenCV (cv2) included for image processing
- Supports manga panel text detection and translation

For auto-update:
- Checks GitHub releases for new versions
- Downloads updates directly from GitHub
- Configurable auto-check on startup
"""
