# Glossarion Setup installer + runtime packages: plan for the next release

Status: draft plan for the owner to review (2026-12-19). Nothing is built yet.

## What the user gets

One small file in the release, **`B_Glossarion_Setup_v<ver>.exe`** (the 22nd asset; until v9.15.35 it was named `S_Glossarion_Setup_v<ver>.exe`, now `B_` sorts it to the top of the release's files). It:

1. Lets the user pick a GUI (**PySide6**, **Flet** or **Rust**), with real screenshots of each side by side.
2. Lists packages in three groups, each with a plain-language "what it's for" line and its download size:
   - **Mandatory** (locked on): the chosen app itself.
   - **Recommended** (ticked by default): for example Manga support.
   - **Optional**: for example the offline translator, the QA truncation check.
3. Downloads and installs only what was ticked, then opens the app.

Later, the **Update Manager in Settings** gets a **Packages** tab with the same list, to add or remove packages. The **Manga panel** in PySide6 and Flet shows the same "download what's missing" screen Rust already has, instead of "Manga translation modules not found."

This replaces choosing between Heavy, Standard, NoCuda, Lite and TurboLite. I'd keep those files in the release for one or two versions so existing users aren't stranded.

## Why the apps change first

Today the editions differ only in what PyInstaller bakes into the exe:

| Package | Ships in | Needed for |
|---|---|---|
| torch (CUDA) | Heavy | GPU bubble detector and inpainter, GPU local voice |
| torch (CPU) | NoCuda | Bubble detector and inpainter (PyTorch models) |
| onnxruntime, cv2, rapidocr, ultralytics | Heavy, NoCuda | The whole manga stack, Hayai OCR, NER names |
| transformers, diffusers | Heavy, NoCuda | RT-DETR detector, Qwen-Image-Edit |
| sentence-transformers, sklearn, deep_translator | Heavy | QA silent-truncation check |
| argostranslate | Heavy | Offline fallback translator |
| QtWebEngine, WeasyPrint | Standard, Heavy, NoCuda | Web previews, PDF export (Lite and TurboLite drop them) |

So the installer only helps once a small base app can **load these packages from a folder after it is installed**. Two places already prove this works:

- **Local voice** (`src/tts_voice_setup.py`): downloads wheels from PyPI and the PyTorch index with sha256 checks, unpacks them outside the exe, and loads CUDA torch (~2.8 GB) in the frozen app.
- **Rust manga** (`manga_deps.rs`, `MangaDepsGate.tsx`): downloads ONNX Runtime and libtorch with pinned size and sha256, resumes after a dropped connection, and shows an itemised download screen.

## Phase 1: runtime packages inside the apps (no installer yet)

**1. Package catalog.**
- A `packages_manifest.json` release asset, generated in CI and checked like an update file (on GitHub its asset `digest`; GitHub releases carry no `.sha256.json` sidecars since v9.15.35).
- Each package has: id, title, "what it's for" text, group (mandatory, recommended or optional), the GUIs and platforms it applies to, and the exact wheel URLs with sha256 and sizes.
- Rust's ONNX and libtorch pins move into the same manifest, so one list drives all three GUIs and the installer.

**2. A PySide6 base build.** Owner decision 2026-12-20: the base is the standard Windows folder build (`src/translatoronefileoff.spec`, released as `Glossarion_v<ver>.zip`, about 366 MB), not a separate Lite-derived build. The Lite base (`translator_Base.spec`, now removed) left out the web previews (QtWebEngine) and PDF export (WeasyPrint), and no package could add them back. The standard build keeps both and gained what a downloaded package needs (below).
- **Folder build, not one exe.** Today the single exe unpacks itself to a new temp folder every launch, and Windows locks loaded files. A folder install under `%LOCALAPPDATA%\Glossarion` avoids both problems and lets packages sit beside the app.
- **Keep the standard-library pieces torch and scipy need.** The Lite specs strip `unittest`, `doctest` and `numpy.testing`, and those can't come from wheels later.
- **Bundle nothing a package also provides.** A bundled copy would win over the downloaded one, so either leave it out or pin the identical version (numpy, protobuf, typing_extensions).

**3. Package loader.**
- Runs at startup, before any feature check. Today the manga import and the QA truncation check each test once at startup whether their packages exist, so a package installed later wouldn't be noticed otherwise.
- Puts each installed package on the import path ahead of the frozen archive. The voice worker already does this with a `MetaPathFinder`.
- Registers each package's DLL folders with `os.add_dll_directory`. The app ignores PATH (`pyi_rth_win32_runtime.py`), so a CUDA toolkit installed on the system won't be found otherwise.
- Installs through a staging folder, writes the marker file last, and asks for a restart when a loaded package is replaced.

**4. Update Manager.**
- New **Packages** tab: install, remove, see sizes and what each package is for.
- The 60 MB minimum (`update_core.py:45`) is replaced by "the file must be listed in the release manifest, with its exact size and sha256". It's still just as strict, without the size floor.
- While I'm there, fix an existing bug: the updater has no Heavy (`H_`) branch, so a Heavy install is detected as "Standard".

**5. Manga download screen in PySide6 and Flet**, matching Rust's `MangaDepsGate`: an itemised list with sizes, Download, progress, Cancel and Resume. Manga Options stays reachable, so a user can switch to cloud OCR instead of downloading.

**6. Flet.**
- Flet's desktop build keeps its packages as plain files on disk, so the same loader works there.
- Its wheels must be built for Python 3.13 (Flet) instead of 3.12 (PySide6).

**7. CI test for every package.** Build the base app, install each package, and run a `--package-selftest` inside the frozen exe that imports the package and runs a tiny model. Most package bugs would show here (shadowed versions, missing DLLs, missing standard-library pieces).

## Phase 2: the installer

- **What it's built on:** a small Rust/Tauri app (about 10 MB, no Python) in `rust/installer/`, reusing the Rust desktop app's UI pieces and the Phase 1 manifest and download code.
- **Screens:**
  1. Welcome, with Halgakos.
  2. Pick your app: three cards with real screenshots, what each one is best for, and a Recommended badge.
  3. Packages, in three groups (mandatory, recommended, optional). PyTorch is one Recommended entry with the choice None / PyTorch (CPU) / PyTorch (GPU), CPU chosen by default (None: no PyTorch, unless a ticked package needs it); a detected NVIDIA card is named on its own line below the choice. A package already on the computer shows "Installed" instead of a size.
  4. Install folder and shortcuts. Next starts the install (no separate Install button).
  5. Download and install progress, with resume.
  6. Done, with a Launch button.
- **Art:** new Halgakos pictures for the installer, generated with Codex. The GUI previews are real screenshots taken with the existing screenshot recipes.
- **Release:** `B_Glossarion_Setup_v<ver>.exe` becomes the 22nd asset, built by its own GitHub workflow.

## Order of work and size

1. Manifest and loader, with the PySide6 base build and the CI package test. This is the risky part, so it goes first.
2. Update Manager Packages tab and the 60 MB rule change.
3. Manga download screen in PySide6 and Flet.
4. The installer app and its art.
5. Windows first. macOS (DMG) and Linux (AppImage) follow in a later release.

Each step is its own PR: tested, with screenshots for all three GUIs, merged into main.

## Owner decisions (2026-12-19)

1. **Old editions:** keep the Heavy, NoCuda, Lite and TurboLite files for **2 releases** after the installer ships, then drop them.
2. **Install location:** `%LOCALAPPDATA%\Glossarion`, so no admin rights are needed.
3. **Signing:** none. The installer is unsigned and Windows SmartScreen will warn. The installer page and the release notes should tell users to click "More info → Run anyway".
4. **Platforms:** Windows first. macOS and Linux come in a later release.

## Phase 2 status (release wiring and the Base update path)

Done on `feat/setup-installer` (Python side and CI only; the installer app itself is `rust/installer`, a separate part):

- **Release assets.** `.github/workflows/build-windows-base.yml` now has an `update-release` job. On a `v*` tag push, or when run by hand (or from another workflow) with `release_tag`, it builds `src/translatoronefileoff.spec` and attaches its zip `Glossarion_v<ver>.zip` (one top folder `Glossarion_v<ver>/` with the exe and `_internal`; `Glossarion_v<ver>_hotfixN.zip` with `rebuild` N; the zip CI made the manifest from and tested, so upload CI's) and `Glossarion_packages_manifest_cp312-win_amd64.json` (no `.sha256.json` sidecars: GitHub's asset `digest` is the published SHA-256) to the **existing** release of that tag (`.github/actions/update-tag-release`, `--clobber`, never creates a release; it only runs when the build and the package test passed). Pull requests and main pushes still only build and test. If the tag has no release yet when the job runs, it writes a notice; run the workflow again with `release_tag` once the release exists. With `release_tag` the run checks the tag is the version of the checked-out source.
- **Base update path.** An installed folder app (`Glossarion v<ver>.exe` beside its `_internal` folder, for example under `%LOCALAPPDATA%\Glossarion`; `update_core` tells it from the one-file exe of the same name by that folder) updates through the normal Update Manager: it is offered only `Glossarion_v<ver>.zip` (and no one-file build is offered that zip). After the SHA-256 check, `update_core._base_update_plan` unpacks the zip into a staging folder inside the app folder and writes the same hand-off batch the other builds use. When the app has exited the batch moves each top-level entry of the new build over the old one (`_internal` first, the exe last, an old entry is put back if its move fails), starts the new exe and removes the old exe, the zip and the staging folder. The `packages` folder, `config.json` and any other file in the app folder are never touched, so installed packages and settings stay.
- **Packages after an update.** The new build brings its own `Glossarion_packages_manifest_cp312-win_amd64.json` beside the exe; a manifest cached for the old version is ignored. A package whose wheels the new manifest changed shows as **Update** in the Packages tab (`runtime_packages` status `outdated`).
- **Tests.** `tests/test_update_base_install.py` (plan, refusals, a real hand-off run under cmd) and `tests/test_update_core.py` (which build is offered which file).
- **Release notes.** `docs/release_notes_setup_snippet.md`.

Open: the hand-off is not one atomic swap (a failed move puts back that entry only); a crash between the `_internal` move and the exe move would leave a mixed folder, so the old exe is removed only after every move worked. Flet Mini and Rust keep their own updaters; the installer is never offered as an update.