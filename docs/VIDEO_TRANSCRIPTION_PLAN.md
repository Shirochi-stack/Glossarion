# Glossarion video subtitles (transcribe + translate anime): plan

Status: approved plan (2026-12-21), with the owner's answers to the open questions added 2026-12-22 (see Owner decisions at the end). Nothing is built yet. Earlier decisions: no burn-in, several output languages, styling, a Settings → Subtitles section, progress per chunk and language.

## What the user gets

1. Add a video (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.m4v`, `.ts`, ...) like any other file.
2. Click **Run translation**. Glossarion:
   - looks for subtitles already in the video or next to it, and if it finds some asks whether to use them or transcribe the audio;
   - asks whether to transcribe on this computer (free, the default) or with an API key;
   - asks what to output and into which languages.
3. The audio is transcribed into a timed `.srt`, which goes through the **existing subtitle translator**, once per output language.
4. Output, by default: a copy of the video with the translated subtitles added as tracks (no re-encode), the first chosen language set as the default track. Or, if the user picks it: subtitle files only.

All answers are remembered in a new **Settings → Subtitles** section, in all three GUIs.

## What exists today (research)

**Subtitle translator (Python, shared by PySide6 and Flet).** `src/subtitle_processor.py`.
- Formats `.srt .ass .ssa .vtt .sbv .lrc` (:26). Only the dialogue text is sent; timing, numbering, ASS headers and styles stay in the original text (:1-8, parsers :418-606). Inline tags are masked as placeholders and restored in order (:75-80, :369-410, :1130-1146).
- Cues are packed into "Subtitle Batch N" chapters by token budget (`_pack_batches` :693-717, budget :665-682). `BATCH_SIZE` is the number of concurrent requests, `SEND_INTERVAL_SECONDS` the delay (`TransateKRtoEN.py:1937, 2099-2100`).
- The built-in editable prompt profile "Subtitle Translation" already uses `{target_lang}` (`subtitle_processor.py:28-50`). Target language comes from `output_language` / `OUTPUT_LANGUAGE` (`run_env.py:1799, 3329`).
- Rebuild: `convert_subtitle` (:1164-1285) writes `<out_dir>/<stem><ext>`. A ZIP of subtitles becomes one bundle whose batches are interleaved (`interleave_bundle_batches` :720).
- Subtitle runs are exempt from the script ban, decided from the input path's extension (`unified_api_client.py:3781-3786`; Rust `script_ban.rs:922-929`).
- Routing: `translation_pipeline.py:4700-4839`. Video extensions currently go to `_process_image_file` (the video-model image job, :4701-4703, `image_job.py:522-591`); subtitles go to `text_jobs._process_text_file` (:4819-4836). Flet uses the same owner code (`job_kinds/translate.py:303-304`).

**Rust subtitle translator.** `glossarion-core/src/book_formats.rs`: fixed `CUES_PER_BATCH = 40` (:10), SRT/VTT via `srt.rs`, ASS/SSA/SBV/LRC via `subtitle_formats.rs`. Output `<stem>_translated.<ext>` (:60-103). Video books go to `run_media_book` (`runner.rs:919-923`).

**ffmpeg.**
- Rust already downloads a pinned static ffmpeg 6.1.1 at runtime (`glossarion-translator/src/ffmpeg_deps.rs:33-147`): staging folder, marker last, resume, cancel, cancellable `run()` (:325-357), `probe()` from `ffmpeg -i` output (:376-414). It is the "ffmpeg" row of the Optional downloads screen (`DependencyWelcome.tsx:156-161`). CI fails a bundle that carries ffmpeg (`build-rust.yml:24-25`).
- Python has no ffmpeg. `_probe_video_metadata` calls a system `ffprobe` if present (`unified_api_client.py:33201-33253`); Interactive Images uses OpenCV for frames (`interactive_images_media.py:1-6, 101-119`).

**Speech-to-text.** None anywhere. Only catalog names: `groq/whisper-large-v3(-turbo)` and `voxtral-mini-transcribe-*` (`model_options.py:143, 174`).

**Key pools.** Spec-driven: `key_pool_service.dedicated_pool_specs()` (:183-304; `tts` spec :290-303). UnifiedClient has per-pool set/clear/setup methods (TTS :4962-5029) and an isolated send per context (`text_to_speech` :11006-11083 uses context `"tts"`). One `MultiAPIKeyDialog` renders any dedicated pool (`multi_api_key_manager.py:11818-11979`, preview button :497-504). Flet: `router.KEY_POOLS` (:68-80), `keys.SLUG_TO_POOL` (:64-76). Rust: `POOL_DEFS` (`profiles.rs:909-994`), generic `KeyPoolsPanel.tsx`.
- "Auto-added entry" precedent: `tts_voice_setup.add_tts_pool_entry` (:214-228) moves/puts a local entry first and turns the pool on; Rust `tts.rs:431-460`; Flet HF search adds a `koboldpull/` voice (`hf_search.py:66-81`). Nothing seeds an empty pool automatically today.
- About 15 hand lists name every pool (`settings_rules.ENABLED_KEY_POOL_TOGGLES`, `api_key_encryption.multi_key_list_fields`, `instance_plan.POOLS`, `_IN_MEMORY_POOL_KEYS`, `key_pools.py`, `key_contexts.py`, owner_state, Flet lists, Rust `POOL_DEFS`/`POOL_ARRAY_KEYS`/`pyside6_defaults.json`/`taxonomy.json`). Flet host tests pin the pool count at 11 (`test_models_keys.py:541-555`).

**Local model servers.**
- `koboldpull/` (`src/koboldpull.py`): downloads KoboldCpp from GitHub, CUDA or nocuda build (:210-249), models from Hugging Face (:259-304) after one size prompt (:118-143), cancellable download (:159-195), start/stop with process-tree kill (:380-480). Kinds today: `tts` and `image` only (:487-488). Rust port: `local_models.rs` (`kobold_command` :2005, `kobold_ensure_ready` :2223). Phones use a PC's server via `KOBOLDPULL_BASE_URL` (:354-367).
- `ollamapull/` (`src/ollamapull.py`): installs Ollama, `serve`, `/api/pull` with progress and cancel.

**Packages.** `runtime_packages.CATALOG` (:146-170), with `delegate` packages for custom installers (local voice). Rust mirror `packages.rs`; Setup installer `glossarion-setup/src/catalog.json` (drift test `tests/test_setup_catalog.py`). GPU detection via `nvcuda.dll` (`tts_voice_setup.py:599-617`, Rust `compute.rs:87-122`).

**Progress manager.** Python `progress_core.py` (`ProgressViewMixin` :1399) reads `translation_progress.json` in the work folder (`TransateKRtoEN.py:3867`); subtitle batches are ordinary chapters there. Rust `glossarion-core/src/progress.rs` (SQL rows per `book_id`, `chapter_key`, with chunk fields :113-114, :229-243).

**Phones.** No subprocesses (`mobile_runtime.py:39-50`), no torch, no packages (`runtime_packages.py:79, 219-226`). So no ffmpeg and no local engine on the phone itself.

## Which local engine

Owner asked for `ollamapull/` or `koboldpull/`. Checked against upstream (2026-12):

| Route | Timestamps | Verdict |
|---|---|---|
| **KoboldCpp** `--transcribemodel <whisper .bin>` | `/v1/audio/transcriptions` with `verbose_json` (native Whisper model) gives segments with start/end; `response_format=srt` also exists; `suppress_non_speech`, `language` fields | **Use this.** App already downloads, starts, stops and kills it in Python and Rust; phones can use a PC's KoboldCpp. |
| Ollama `/v1/audio/transcriptions` | Only clip-sized segments; WAV only; only documented model is the multimodal `gemma4:e2b`; stock Ollama cannot run Whisper | Not good enough for subtitle timing. |
| faster-whisper (Python) | Best: segment + word times, Silero VAD | Python-only (Rust would need a second engine), new wheel package. Keep as a later option. |

Sources: docs.ollama.com/api/audio-transcriptions; github.com/LostRuins/koboldcpp (koboldpy `--transcribemodel`, `--transcribealigner`, `/api/extra/transcribe`). The KoboldCpp behaviour was read from the repo head; phase 2 checks it against the released exe.

**Default local model:** Whisper large-v3-turbo in whisper.cpp ggml form (`ggerganov/whisper.cpp` on Hugging Face, quantised file about 0.5-0.6 GB; exact file and size pinned in phase 2). Pool entry: `koboldpull/whisper-large-v3-turbo`.

**GPU, not PyTorch.** KoboldCpp does not use PyTorch: GPU means the CUDA build of KoboldCpp (`koboldcpp.exe`) instead of `koboldcpp-nocuda.exe`. So the owner's "install PyTorch CUDA" prompt becomes "download the GPU build of KoboldCpp" (owner approved, decision 1).

## User flow (exact dialogs)

Asked once per Run, for all videos in it. Each dialog opens pre-filled with the last answers from Settings → Subtitles and has **"Don't ask again (change it in Settings → Subtitles)"**.

**Dialog A: "Subtitles found"** (only when a video has usable subtitles; skipped otherwise).
> *"‹file› already has subtitles. What should Glossarion translate?"*
- One radio per usable track or file, e.g. `Track 3 · Japanese · ASS · "Dialogue" (default)`, `ep01.ja.srt (file next to the video)`.
- Picture-based tracks are listed but disabled: `Track 4 · Japanese · PGS (picture subtitles, can't be read as text)`.
- `Transcribe the audio instead`.
- With several videos: *"For the other videos: use the subtitle track in [language ▾] when there is one, otherwise transcribe."*

**Dialog B: "Video translation"** (always, unless "don't ask again").
1. *"How should the audio be transcribed?"* (hidden when subtitles from Dialog A are used)
   - `On this computer: free (KoboldCpp + Whisper)` (default)
   - `With an API key (Transcription Keys)`, showing the first enabled API entry, and a **🔑 Transcription Keys** button.
   - `Audio language: [Auto-detect ▾]`
2. *"What should Glossarion make?"*
   - `Video with translated subtitles added (no re-encode)` (default)
   - `Subtitle files only`
3. *"Translate into:"* a checklist of languages (pre-ticked: the main Output language plus the saved list), with drag to order; the first one is the default track.
4. `Style: ‹summary› [Change…]` (opens the same style editor as Settings).

**Dialog C: "Speed up transcription?"** (only for the local route, when an NVIDIA GPU is found and the CPU build is installed or nothing is installed yet).
> *"‹GPU name› found. The GPU build of KoboldCpp transcribes several times faster."*
- `Use GPU (download about ‹size›)`, `Continue on CPU`, `Use an API key instead`.
- With no NVIDIA GPU the dialog is not shown; CPU is used.

**Downloads** go through the existing yes/no prompts with sizes: ffmpeg (new package, below), KoboldCpp and the Whisper model (`koboldpull.set_confirm`). All are runtime downloads, never bundled.

## Architecture (Python core, shared by PySide6 and Flet)

New modules in `src/`:

| Module | Job |
|---|---|
| `video_media.py` | Find ffmpeg/ffprobe, probe streams (JSON), find sidecar files, extract a subtitle track, extract audio (16 kHz mono WAV), split at silences, mux. Every run is a cancellable subprocess (kill on Stop). |
| `transcription_core.py` | Turn audio parts into one timed `.srt`: send parts through `UnifiedClient.transcribe_audio`, add each part's offset, merge, split long cues. |
| `video_subtitle_job.py` | The job: detect → choose → transcribe or extract → per-language subtitle runs → output. Owns the progress records. |
| `subtitle_style.py` | Style model, ASS `[V4+ Styles]` read/write, SRT/VTT downgrades. |
| `subtitle_settings.py` | Defaults and helpers for the `video_subtitle_*` config keys, shared by the dialogs in each GUI. |

**Routing.** In `translation_pipeline.py:4700-4703`, every video or audio input goes to `video_subtitle_job`, decided by the file type alone. `ENABLE_VIDEO_OUTPUT_MODE` and image translation mode are not checked, so video inputs no longer reach today's `_process_image_file` path (decision 3). Audio files (`.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.aac`) take the same path as videos with no subtitle tracks: always transcribed, output as subtitle files, or as a copy of the audio file with tracks added where the container allows it (`.mka`, decision 7).

**Handoff to the subtitle translator.** The transcript (or extracted track) is written as `<work>/source/<stem>.<srclang>.srt|ass`, and for each language the job calls the existing `_process_text_file` with that file as the input path and `OUTPUT_LANGUAGE` set to the language. Because the input path is a subtitle file, `is_subtitle_file` (`TransateKRtoEN.py:25839`) and the script-ban exemption apply unchanged. Timestamps are never sent to the model, so they are kept exactly.

**Several languages.** One normal subtitle run per language, one after the other, each in its own work folder (`<out>/<stem>/<lang>/`). Each run uses the normal batch size (concurrent requests) and API call delay; the delay also applies between the last request of one language and the first of the next. One glossary is used for all languages (decision 5). Stop between languages leaves finished languages done.

**Transcription requests.** Audio is cut into parts at silences (`ffmpeg -af silencedetect`), each part under the provider's upload limit (OpenAI 25 MB; KoboldCpp and Gemini larger). Parts follow batch mode and batch size (concurrent parts) and the API call delay; local KoboldCpp queues them on its own. Each part's status is saved, so a restart re-sends only unfinished parts.

**Prompt text.** No fixed sentence is added to any model request. The transcription prompt (Whisper's `prompt` field, and the instruction Gemini needs to return timed lines) lives in a new built-in editable prompt profile **"Transcription"**, with placeholders such as `{source_lang}` and `{glossary_terms}`. Its exact wording is shown to the owner before it is added. Whisper-style endpoints work with the prompt empty.

**Stop.** Checked at every stage: ffmpeg/ffprobe (process killed), ffmpeg package download (resumable `.part`), KoboldCpp and model downloads (`koboldpull` `should_stop`), KoboldCpp start (killed, :433-435), transcription requests (UnifiedClient cancel, same as `ollamapull.cancel_stream`), subtitle translation (existing flags), mux (process killed, half-written file removed).

## Transcription key pool

A new dedicated pool built exactly like `tts`:

- id `transcription`, title "Transcription Keys", config `transcription_keys` / `use_transcription_keys`, env `USE_TRANSCRIPTION_KEYS` / `TRANSCRIPTION_API_KEYS`, context `"transcription"` (in `key_contexts.CONTEXT_LABELS` and `POOL_CONTEXTS`; excluded from fallback pools like tts is).
- UnifiedClient: `set_in_memory_transcription_keys`, `clear_in_memory_transcription_keys`, `setup_transcription_key_pool`, `_resolve_transcription_key_pool` (copy of the TTS ones, :4962-5029), and `transcribe_audio(path, language, prompt, offset)` which sets context `"transcription"` and uses `_send_with_isolated_dedicated_key`.
- Untestable with the chat test, like tts (`UNTESTABLE_POOLS` :965-970); added to all the hand lists above, and the Flet count goes from 11 to 12.
- Providers, all through one OpenAI-compatible `/audio/transcriptions` call with `verbose_json` and segment timestamps: OpenAI `whisper-1`, Groq Whisper, Mistral Voxtral Transcribe (prefixes already routed: `unified_api_client.py:3532, 3554, 3565`), and local `koboldpull/`. Gemini as a second route (audio or video input, timing from the prompt, marked "approximate timing" in the UI). OpenAI's `gpt-4o-transcribe` family returns no timestamps and is not offered; `whisper-1` shuts down 2027-02-26, so Groq is the suggested API default.

**Auto-update with the local entry.** `ensure_local_transcription_entry(config)` (pattern of `add_tts_pool_entry`) runs when the Subtitles settings or a video run loads: if no `koboldpull/` transcription entry exists, it adds `koboldpull/whisper-large-v3-turbo` (no key) and turns the pool on. It never removes or reorders the user's entries. The Local/API answer filters the pool for that run (local = keyless `koboldpull/` entries, API = the rest) instead of reordering it.

## Subtitle detection

- **Embedded:** `ffprobe -v error -show_streams -select_streams s -of json`. Text codecs (`subrip`, `ass`, `ssa`, `webvtt`, `mov_text`, `text`) can be extracted (`ffmpeg -map 0:s:N -c:s copy|srt`). Picture codecs (`hdmv_pgs_subtitle`, `dvd_subtitle`, `dvb_subtitle`) are offered two ways: "Transcribe the audio instead" or "Read with OCR" (see Subtitle OCR below, decision 4).
- **Sidecar:** files beside the video with the same stem, optionally with a language or title part: `ep01.srt`, `ep01.ja.ass`, `ep01.Japanese.vtt` (all `SUBTITLE_EXTENSIONS`).
- **Pre-selection:** the track whose language matches the source-language setting; then the default-flagged one; skip `forced` and tracks titled "Signs"/"Songs"; prefer ASS over SRT for the same language (keeps styling).
- Rust: ships only `ffmpeg`; phase 1 adds the matching pinned `ffprobe` from the same ffmpeg-static release, so both apps parse the same JSON (fallback: the existing `ffmpeg -i` parser).

## Subtitle OCR (picture subtitle tracks, decision 4)

PGS, VobSub and DVB tracks are pictures. When one is picked, the user chooses "Transcribe the audio instead" or "Read with OCR". OCR reads each subtitle picture (with its start and end time from the track) into a text cue. The result is a normal SRT that goes through translation like any extracted track.

**Vision Keys.** Picture OCR uses the pool the app already has for image OCR and image scans: "Vision Keys" (id `qa_scan`, config `qa_scan_keys` / `use_qa_scan_keys`; the Rust app calls it "QA Scan Pool"), with the request context `"subtitle_ocr"`. (Changed 2026-12-23: a separate pool was built first and removed before release, because it did the same job.) The pool still takes any model. Picture OCR skips entries whose model can't read images and says which and why. As for every image OCR: pool off = the main model or the main keys read, pool on without a usable entry = a clear error. `ollamapull/` vision models work without an API key.

**Models, from the owner's ocrrr project** (`ocrrr-models/registry.rs`, `ocrrr-cloud/catalog.rs`):
- **Local ONNX (default; offline, phones too):** PP-OCRv5 Korean, Chinese + Japanese + English (full and mobile), English, Latin, Cyrillic, Arabic, Greek, Thai, Devanagari, Tamil, Telugu; PP-OCRv4 Japanese; Qota-OCR (Korean + Chinese/Japanese/English); the PP-OCRv5 detector. Each is downloaded on first use. Custom Hugging Face ONNX CTC recognizers (`owner/name[/folder]`) work as in ocrrr. Glossarion's `ocr_models.py` and RapidOCR already run PP-OCR ONNX, so this reuses that code, not a copy of it.
- **`ollamapull/` vision defaults** (ocrrr's `ollama/` list): `llama3.2-vision`, `llava`, `minicpm-v`, `qwen2-vl`, `internvl2`, `granite3.2-vision`. Before the build, check which tags still exist in Ollama's library (for example `qwen2.5vl` may have replaced `qwen2-vl`), and list only those that do.
- **API vision models:** any vision model on the user's providers, in the Vision Keys pool.

**Settings copied from ocrrr** (Settings → Subtitles → OCR, saved in config.json):

| Key | Values (default) | ocrrr field |
|---|---|---|
| `video_ocr_model` | `auto` / local model key / `hf:owner/name` / pool entry (`auto`: local model chosen from the language) | `model` (`ModelChoice`) |
| `video_ocr_language` | Auto-detect, Korean, Japanese, Chinese (Simplified), Chinese (Traditional), English, Latin, Cyrillic, Arabic, Greek, Thai, Devanagari, Tamil, Telugu (Auto-detect) | `language` |
| `video_ocr_use_detector` | true | `use_detector` |
| `video_ocr_skip_pinyin_lines`, `video_ocr_skip_romanization_lines` | true | same names |
| `video_ocr_flatten_to_white` | true | `flatten_to_white_background` |
| `video_ocr_system_prompt`, `video_ocr_user_prompt` | ocrrr's default prompts, editable with Reset to default | `DEFAULT_VISION_OCR_PROMPT`, `DEFAULT_VISION_OCR_USER_PROMPT` |
| `video_ocr_workers`, `video_ocr_api_delay` | 4, 0.0 | `max_workers`, `api_call_delay_seconds` |

The two prompt defaults are the owner's ocrrr texts. They are used unchanged and shown in the editor; they need the owner's OK as built-in Glossarion prompts before they ship. Subtitle pictures are single lines, so ocrrr's page chunking, overlap and dedupe settings are not copied.

## Output

Default (b): copy of the input with tracks added, no re-encode.
```
ffmpeg -i in.mkv -i en.ass -i es.ass -map 0 -map 1 -map 2 -c copy \
  -metadata:s:s:0 language=eng -metadata:s:s:0 title="English (Glossarion)" \
  -disposition:s:0 default ... (existing subtitle tracks: default flag cleared, kept after the new ones)
```
- New tracks are placed before the original subtitle tracks, first chosen language = default.
- **MKV:** any text format, ASS styles kept, custom fonts attached (`-attach font.ttf`).
- **MP4/MOV/M4V:** only `mov_text` (`-c:s mov_text`), which drops ASS styling. **WebM:** WebVTT only. **AVI and others:** no soft subtitles, so the output is `.mkv`.
- **Container choice (decision 2):** Settings → Subtitles "Output container": `Same as input` / `MKV` (default `Same as input`). With `Same as input` on an MP4/MOV/M4V input, a warning shows next to the option and in the run log: "MP4 keeps plain text only: fonts, colours, outlines and positions from the style are ignored. Choose MKV to keep them."
- Name: `<out>/<stem>/<stem>.translated.mkv` (or the original extension when it is kept).

(a) Subtitle files only: `<out>/<stem>/<stem>.<lang>.<ext>`, e.g. `ep01.en.ass`, which players pick up automatically when placed next to the video. Format: same as the source subtitle, or Settings → Subtitles "Output format" (SRT, ASS, VTT) for transcripts.

The transcript itself is always kept as `<stem>.<srclang>.srt` in the output folder.

## Styling

- **ASS:** everything: font, size, primary/outline/shadow/back colours, bold, italic, outline width, shadow, alignment, margins. Applied as the `Default` style; existing ASS sources keep their own styles unless "Override styles" is on.
- **SRT:** only inline `<b> <i> <u> <font color>` (player support varies); no size, font or outline.
- **VTT:** a `STYLE ::cue {}` block (colour, background, font); size/outline support depends on the player.
- **mov_text:** basic only.
- So a style other than plain gives ASS output (inside MKV, or as `.ass` files). The style editor shows which parts apply to the chosen format.
- **Own style:** "Load ASS style…" imports a `.ass` file and lets the user pick one of its styles; the style is saved as an ASS Style line in config.

## Settings → Subtitles (all saved in config.json)

| Key | Values (default) |
|---|---|
| `video_subtitle_source` | `ask` / `existing` / `transcribe` (`ask`) |
| `video_subtitle_source_language` | `auto` |
| `video_transcribe_backend` | `ask` / `local` / `api` (`ask`, pre-selected `local`) |
| `video_output_mode` | `mux` / `files` (`mux`) |
| `video_output_container` | `same` / `mkv` (`same`; MP4 warning shown when it drops styling) |
| `video_output_languages` | list (`[output_language]`) |
| `video_subtitle_output_format` | `same` / `srt` / `ass` / `vtt` (`same`) |
| `video_subtitle_style_mode` | `keep` / `custom` (`keep`) |
| `video_subtitle_style` | ASS Style line |
| `video_subtitle_ask_again` | true |
| `transcription_keys`, `use_transcription_keys` | pool (local entry added automatically) |

Each dialog answer writes back here, so the Settings section always shows the last choice. New keys follow the settings rules: `settings_schema_data.py` regenerated with `schema_extract.py`, `tests/parity/approved_changes.py` entries (pattern of the Retry-After entry :7375-7388, `"values": {}`), the python-app CI test list, Rust `pyside6_defaults.json`/`taxonomy.json`.

## Progress manager (reuse, not a new one)

- Each language's work folder is a normal subtitle run, so its `translation_progress.json` already holds one row per "Subtitle Batch N" with the usual statuses, resume and retranslate.
- New: a `video_job.json` beside them, read by `progress_core`, listing the video's stages: source (`copied` when an existing track is used as-is, `extracted`, `transcribed`), each transcription part (`pending` / `done` / `failed`, with its time range), each language (`pending` / `in progress` / `done` / `failed`), and the output (`muxed` / `files written` / `failed`).
- The Progress manager, opened on a video, shows a language picker (like its existing grouping) and the transcription parts as rows. Actions: retranslate a batch (existing), retranslate a whole language, re-transcribe a part (rebuilds the transcript, then marks the batches covering that time range as needing retranslation), and re-run the output step.
- Rust: the same records as rows in `progress.rs` with `chapter_key` = `transcribe/<n>` and `<lang>/batch_<n>`, and a stage table for the video.

## Per-GUI work

| | PySide6 | Flet (desktop) | Rust |
|---|---|---|---|
| Input | add video extensions to `browse_files`/drop lists (`translator_gui.py:27472-27515, 11195`) | `services/files.py:90-93` (`mp4` is already there) | `platform.ts:84-100` |
| Dialogs A/B/C | Qt dialogs (house widget rules, 💾 Save) | sheets, compact density tokens | React modals |
| Settings → Subtitles | new section in Other Settings (`other_settings.py`, next to `_create_tts_reasoning_section` :14316) | new settings page `_settings_page("subtitles", ...)` (`router.py:140`) | new tab in `SettingsWorkspace.tsx` |
| Transcription Keys | `MultiAPIKeyDialog` preview pool `'transcription'` | `/settings/keys/transcription` | `POOL_DEFS` entry, generic `KeyPoolsPanel` |
| Engine | shared Python core | shared Python core | Rust: `ffmpeg_deps.rs` (+ffprobe), `local_models.rs` kind `stt`, new `transcription.rs` in providers, `video_job.rs` in translator, `book_formats` per-language runs |
| Packages | new `ffmpeg` package (`delegate: "ffmpeg"`, binary not wheels, pins shared with Rust) | same | existing Optional-downloads row |

The Setup installer lists "Video subtitles (ffmpeg)" as Optional (`catalog.json` regenerated). PyInstaller: the five new modules go in `app_files` and `app_modules` of all 14 specs (no heavy imports, so every tier), and in `backend_manifest.toml` for Flet. Output names become the same in all three apps (the Rust and Flet `_translated` suffix difference for plain subtitle files is left as it is).

## Phones (Flet Android/iOS)

Phones run the same Python core in-process, so they get the full feature: probing, extraction, transcription, OCR and muxing, all on the device (decision 6). They can't start subprocesses, so the work runs through native libraries built as our own mobile wheels. That's how the on-device llama.cpp engine already ships: `src/mobile/ci/wheels/recipes/llama-cpp-python` built by `mobile-wheels.yml` (Android arm64-v8a/x86_64, iOS).

- **Media: PyAV.** New recipe `recipes/av` builds FFmpeg (LGPL configuration: demuxers, muxers, audio decoders, subtitle codecs; no video encoders) and PyAV against it. `video_media.py` gets one interface with two back ends: the ffmpeg/ffprobe binaries on desktop and PyAV in-process on phones. Both run the same probe, extract, audio-cut and mux operations, and the tests cover both. pypi.flet.dev has no PyAV, whisper or ffmpeg wheel for phones; it does have `soundfile`, but that can't read video containers, so PyAV is needed.
- **Local transcription: whisper.cpp.** New recipe (`pywhispercpp`) is built with the same ggml settings as the llama-cpp-python recipe (CPU, GGML_NATIVE=OFF, 16 KB pages on Android). The models are the same GGML Whisper files KoboldCpp uses, downloaded through the model manager with its Yes/No size prompt. It appears as an on-device entry in the Transcription pool, like the on-device chat engine. API entries (Groq, OpenAI, Mistral, Gemini) and a PC's KoboldCpp at `KOBOLDPULL_BASE_URL` work as on desktop.
- **Local OCR:** onnxruntime and RapidOCR already ship on phones, so the ocrrr PP-OCR models (below) run there without new native code.
- **Proof:** an Android emulator run (`android_smoke.sh`) with a short MKV: transcribe on-device, translate, mux, then open the output and list its tracks. The iOS simulator gets the import self-test.

## Risks and unknowns

- KoboldCpp's transcription timestamps were read from source, not tested on a release; Whisper hallucinates on OP/ED music and silence (mitigation: `suppress_non_speech`, silence-based parts, drop repeated lines).
- Very long Whisper segments need splitting for readable subtitles; without word timestamps the split times are estimated.
- MP4 cannot keep ASS styling; writing `.mkv` instead may surprise users.
- The pool lists are many and hand-kept; missing one gives a silently disabled pool.
- The JSON contract appended by `_with_structured_batch_prompt` (`TransateKRtoEN.py:743-770`) is existing fixed prompt text; this plan adds none, but does not remove it either.
- `tts_voice_setup` downloads have no cancel; this feature uses `koboldpull` and the package installer, which do.

## Delivery (each PR covers all three GUIs, with a screenshot per GUI)

1. **Media core:** `video_media.py`, ffmpeg package (Python) + ffprobe pin (Rust), stream probe, sidecar matching, extraction, mux command builder. Tests only plus the Packages row.
2. **Transcription pool + engine:** pool in all lists and UIs, `UnifiedClient.transcribe_audio`, `koboldpull` kind `stt`, Rust `transcription.rs`, local entry auto-add, GPU dialog, "Transcription" prompt profile (owner approves wording).
3. **Video job:** routing, dialogs A/B, transcript → per-language subtitle runs, output modes, progress records and Progress manager view.
4. **Settings → Subtitles + styling** in all three GUIs, parity approvals, schema regeneration.
5. **Subtitle OCR:** the existing Vision Keys pool, ocrrr models and settings, picture-track OCR in all three GUIs.
6. **Phones:** PyAV and whisper.cpp mobile wheel recipes, the PyAV back end of `video_media.py`, on-device Whisper entry, emulator proof; then release notes and help page.

## Tests

- Unit (Python and Rust): ffprobe JSON → track list (fixtures for MKV with ASS + PGS, MP4 with mov_text), sidecar matching, track pre-selection, part offsets and merge into SRT, cue splitting, mux command per container, ASS style round trip, SRT/VTT downgrade, settings defaults, pool spec in every list.
- Integration with a tiny video made in the test (`ffmpeg -f lavfi` tone + a generated subtitle), no media files committed: detection, extraction, mux, Stop during each stage (process gone, no half file).
- Real local run: KoboldCpp + whisper tiny on a few seconds of generated speech, then translation with `qwen3.5:0.8b` (think false) into two languages, checking timestamps are byte-identical to the transcript.
- Rust e2e like `e2e_workflows.rs:1537` with a mock LLM and a mock `/audio/transcriptions` server.
- Flet host tests (pool count 12 with Transcription, settings page), Build Mobile on the branch, emulator smoke for the phone path.
- The python-app CI test list and `tests/parity`.

## Owner decisions (2026-12-22)

1. **GPU:** yes, the prompt offers the GPU (CUDA) build of KoboldCpp, not PyTorch CUDA.
2. **MP4:** an "Output container" option (Same as input / MKV). The app warns that MP4 ignores styling.
3. **Routing:** decided by the input file type alone. Every video goes to the subtitle job; output mode settings are not checked.
4. **Picture subtitles:** "Transcribe the audio" plus an OCR option. It uses the ocrrr models (`ollamapull/` vision defaults and local PP-OCR) and a separate vision-only key pool, with ocrrr's language and model settings.
5. **Glossary:** one glossary for all output languages.
6. **Phones:** the full feature, in-process through our own mobile wheels (PyAV + FFmpeg, whisper.cpp), built like the llama-cpp-python recipe.
7. **Audio files:** handled the same as video files.
