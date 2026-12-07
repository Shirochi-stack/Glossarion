"""Model manager › On-device: the built-in llama.cpp engine, its models and the editable presets.

The tab body of ``ModelManagerScreen`` (``tab == "local"``), over ``services.local_llm``:

* **Engine**: Not loaded / Loading… / Ready · <model> / Generating, Unload, the Context slider and field
  (``ContextControl``, also on the Welcome page) and the Threads default (Prefs ``local_llm_settings``) and
  the engine's system info after the first load. Choosing a model resets Context to that model's own
  (8,192 tokens, 4,096 for files of 4 GB and more); a job on it asks for half the context as output. Without
  llama-cpp-python (a desktop dev run) the card says the engine is unavailable; nothing crashes. Below
  the on-device sampling fields, "Block other scripts in translations (adaptive)" (on by default; ``script_ban``)
  and under it the Settings tile of "Allow emoticons and symbols from other scripts (kaomoji)" (config
  ``script_ban_allow_kaomoji``, off by default; the same value as in Settings and on the desktop).
  "Run on" (``_run_section``; the existing dropdown, built like the NPU power mode): Auto (default; it names what
  it runs, "Auto (NPU only)" / "Auto (CPU only)"), NPU only, NPU + GPU, NPU + GPU tensor split, CPU + GPU, GPU
  only, CPU only, each only where this phone has it (``service.run_mode_options``; hidden where only Auto and CPU
  only exist: x86_64, iOS 13 / 14), one line on the chosen mode, the GPU layers slider under CPU + GPU only. The
  card says what runs the model ("Runs on GPU: … (OpenCL)" / "Runs on CPU (…)") and, after a GPU failure, "GPU
  unavailable for <model>: <reason> — using CPU". With the GPU in use and a K-quant model on Android (OpenCL), a
  hint opens the Custom menu at that model's size with Q4_0 highlighted. Choosing a mode runs no native work: the
  next request loads the model that way.
* **Custom** (``presets.CUSTOM_FAMILIES``, owner 2026-10-31; the same rows on the Welcome page and in the model
  picker): Qwen 3.5, Llama, Gemma and LFM2, each with a Custom button. ``CustomModelSheet``: a parameter size,
  then a quant out of the real files of that repository (size and RAM hint; "No quant" is its unquantized
  file). The quant Android's GPU is fast for is marked with the uncropped Halgakos and "GPU-friendly". A chosen
  quant becomes an ordinary preset row through the one-tap flow (``OnDeviceFlow.get_custom``).
* **NPU** (only where the phone's NPU check passed: ``service.npu_offered``; nothing at all elsewhere): the NPU
  options of "Run on", the power mode and the NPU status line (``_npu_section``: that the NPU files
  download from llama.cpp's release at the first model load, why they did not, or the ready NPU). While the check,
  the files' download or the NPU's start runs, the section shows a progress bar and one line ("Checking the NPU…",
  "Getting NPU files · 12 / 26 MB", "Starting the NPU…"; the Welcome page and the picker show the same bar,
  ``npu_progress_row``); nothing here waits for them. There are no extra NPU
  rows: the default and Custom rows are "auto" and run on the NPU when their quant suits it; the Custom sheets and
  the Sigma quant sheet mark each file "NPU-friendly" / "Partly CPU on NPU" (and Qwen 3.5 9B is over the NPU's
  3.5 GB). The preset editor gains Backend (Auto / NPU / GPU / CPU) and NPU layers;
  a row says which backend runs its loaded model ("Runs on NPU · Hexagon v81") or why the NPU was not used, with
  "Try the NPU again" in its menu. On iOS (Apple Neural Engine) the section says so, has no power mode and no quant
  marks (every quant is requantised), its status line says each model's first NPU load prepares a copy, the bar
  shows "Preparing this model for the NPU · 3 / 14" while a model's compile pass runs, and one line reports the NPU
  copies of models iOS keeps (``service.npu_copies_line``; the app cannot remove them, so there is no button; the
  line stays when the NPU is no longer offered, alone in the section).
* **Presets** (data in Prefs, ``presets.PREF_KEY``; Qwen3.5 0.8B/2B/4B/9B defaults): ONE button per
  model. Download (one tap: Hugging Face file and, when the preset or repository has one, its vision
  projector ``mmproj-*.gguf``; download with progress, load, use as the model) / progress with Pause and
  Cancel / Resume / Use / In use / Retry; from a Use tap until the load ends (also when it fails) the row shows
  "Loading…" (or the NPU's line while its files download or it starts) over a bar (``OnDeviceFlow.loading_state``:
  the same state on the Welcome cells and in the model picker, also for a load started elsewhere). Rows of models
  that read images say so ("Reads images").
  The ⋮ menu edits, removes the preset, adds the image support to a text-only download or deletes the
  file; Add preset sits in the card's header, Restore defaults closes the card.
* **Delete** (one action for every row with something on the phone: a downloaded preset or Custom row's ⋮
  "Delete file", Delete on Other downloads, Delete on a failed download): one confirmation naming the model and
  the space freed (the model, its image support and unfinished parts: ``Registry.disk_bytes``); a row that is not
  one of the defaults may also remove its preset there. A model a running job uses, or one loading or answering,
  is refused with the reason under its row (``service.delete_blocker``); loaded and idle, it is unloaded first.
  The row then shows Download again (an Other downloads row goes); a selected model that is gone shows "not
  downloaded" like any missing file.
* **Add from Hugging Face**: "Search Hugging Face…" opens the search sheet (``hf_search.HfSearchSheet``,
  ``OnDeviceFlow.open_hf_search``: also on the Welcome page and in the model picker; a picked quant becomes a
  preset row like a Custom pick). The field takes any repo, repo:quant or huggingface.co link. A repo
  (or repo link) lists every GGUF file of the repository with its size (``FileChooser``, the usual quant preselected); a
  quant or file reference goes straight to the download question. Optionally saved as a preset. Once the
  download's row is on the page (Other downloads, below the card) the page scrolls to it, once; so does a
  Custom pick to its new preset row.
* **Downloaded models**: files no preset covers, paused downloads (Resume / Cancel) and failed ones whose part
  is still on the phone (Retry / Delete).

Models are ``local/<stem>`` (the GGUF file name), routed by the shared ``local/`` route to the in-app
endpoint, so the chosen model works for chat, translation, glossary and every other job (a vision model
also for the chat's Vision mode and image jobs).

``OnDeviceFlow`` is the one-tap logic without the tab's controls (presets, download incl. the projector,
RAM hint, load, use): ``LocalModelsPanel`` is built on it, and the Welcome page's "Run on this phone"
buttons use it as it is (``on_change`` re-renders them).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.services import platform_caps
from glossarion_mobile.services.local_llm import downloads as dl
from glossarion_mobile.services.local_llm import hf, presets
from glossarion_mobile.services.local_llm.service import DEFAULT_CONTEXT_SMALL
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import ConfirmDialog, close_dialog
from glossarion_mobile.ui.components.empty_state import HALGAKOS_ASSET
from glossarion_mobile.ui.components.keyboard_dismiss import dismiss_keyboard
from glossarion_mobile.ui.components.scroll_anchor import scroll_anchor
from glossarion_mobile.ui.components.section_card import SectionCard
from glossarion_mobile.ui.components.switch_row import switch_row
from glossarion_mobile.ui.components.sheet import (bottom_sheet, fits_compact, page_width, scroll_column, sheet_frame,
                                                   text_height)
from glossarion_mobile.ui.theme import HIT_TARGET, semantic, toggle

__all__ = ["CONTEXT_SLIDER", "ContextControl", "CustomModelSheet", "FileChooser", "LocalModelsPanel", "LocalPresetEditor",
           "OnDeviceFlow", "RAM_HINTS"]

log = logging.getLogger("glossarion.models")

HF_HINT = "unsloth/Qwen3.5-2B-GGUF · …/resolve/main/x.gguf"
STATE_TEXT = {"idle": "Not loaded", "loading": "Loading…", "ready": "Ready", "generating": "Generating…"}
VISION_TEXT = "Reads images"
#: ``service.preset_ram_check`` verdict -> (mark, words) of the RAM hint
RAM_HINTS = {"ok": ("✓", "fits this phone"), "confirm": ("⚠", "tight on free RAM"), "refuse": ("✕", "too big for this phone"),
             "unknown": ("", "")}
#: Context slider range and step (tokens); the field takes 512 up to ``presets.MAX_CTX``
CONTEXT_SLIDER = (2048, presets.MAX_CTX, 1024)
#: The Context slider's colour by RAM verdict (``ContextControl``); "ok" keeps the theme's.
CONTEXT_RAM_COLORS = {"confirm": ft.Colors.AMBER, "refuse": ft.Colors.ERROR}
#: The mark of a GPU-friendly quant in the Custom menu: the whole chibi (never the head crop), big enough to read
CUSTOM_GPU_ART = 40
GPU_FRIENDLY_TEXT = "GPU-friendly"
#: the NPU marks of the Custom and Sigma quants (where the NPU is offered): a weight type the NPU runs, and one
#: whose layers fall back to the CPU
NPU_FRIENDLY_TEXT = "NPU-friendly"
NPU_PARTLY_CPU_TEXT = "Partly CPU on NPU"
NPU_SECTION_TEXT = "NPU (Snapdragon): runs on the phone's AI chip."
NPU_SECTION_TEXT_ANE = "NPU (Apple Neural Engine): runs on the phone's AI chip."
#: the Apple Neural Engine takes GGUF files up to ``svc.NPU_ANE_MAX_FILE_BYTES`` in every NPU mode (Auto, NPU only)
NPU_SIZE_NOTE_ANE = "The NPU takes models up to 1.5 GB; larger ones use the CPU."
#: config.json key of "Allow emoticons and symbols from other scripts (kaomoji)", shown under the script ban
KAOMOJI_KEY = "script_ban_allow_kaomoji"
#: config.json key of "Whitelist source text", shown under it
WHITELIST_SOURCE_KEY = "script_ban_whitelist_source"
#: seconds the client gets to build a just-shown download row before the page scrolls to it (like SectionPage)
REVEAL_SETTLE = 0.05
#: the scroll animation to a just-started download's row (ms; the settings search uses the same)
REVEAL_MS = 300


def npu_mark(file: Any) -> tuple:
    """``(text, accepted)`` of a quant's NPU mark: "NPU-friendly" (``presets.npu_quant_kind`` best / ok) or
    "Partly CPU on NPU" (cpu)."""
    accepted = presets.npu_quant_kind(file) != "cpu"
    return (NPU_FRIENDLY_TEXT if accepted else NPU_PARTLY_CPU_TEXT), accepted


def usage_color(used: int, total: int) -> Any:
    """Strict thresholds: yellow above half, red above 90 percent."""
    return ft.Colors.ERROR if used * 10 > total * 9 else ft.Colors.AMBER if used * 2 > total else None


def _push(*controls: Any) -> None:
    for control in controls:
        if control is None:
            continue
        try:
            control.update()
        except Exception:
            pass


def tapped_page(e: Any) -> Any:
    """The page of a tap, else None: Flet raises for a control a re-render has replaced meanwhile."""
    try:
        return e.page
    except (AttributeError, RuntimeError):
        return None


def _small(text: str, **kwargs: Any) -> ft.Text:
    kwargs.setdefault("color", ft.Colors.ON_SURFACE_VARIANT)
    return ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL, **kwargs)


class ContextControl:
    """The on-device Context: a 2,048-262,144 slider and a field for exact values.

    ``on_change(tokens)`` runs for every valid value (slider steps of 1,024; the field 512 up to
    ``presets.MAX_CTX``); ``set_value`` shows another one (a newly chosen model's own context). ``ram_level(tokens)``
    ("ok", "confirm", "refuse": the RAM gate's verdict) colours the slider: yellow when tight, red over the RAM."""

    def __init__(self, value: int, on_change: Callable[[int], Any], *, key: str = "local-ctx",
                 label: str = "Context (tokens)", ram_level: Optional[Callable[[int], str]] = None) -> None:
        low, high, step = CONTEXT_SLIDER
        self.on_change = on_change
        self.ram_level = ram_level
        self.value = int(value)
        self.field = ft.TextField(label=label, value=str(self.value), dense=True, width=150,
                                  keyboard_type=ft.KeyboardType.NUMBER, key=key, on_change=self._from_field)
        self.slider = ft.Slider(min=low, max=high, divisions=(high - low) // step, value=self._clamp(self.value),
                                label="{value}", expand=True, key=f"{key}-slider", on_change=self._from_slider)
        self.control = ft.Row([self.slider, self.field], spacing=8, key=f"{key}-row",
                              vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self._paint()

    def _paint(self) -> None:
        """The slider's colour for the current value (the theme's while it fits, or nothing can be told)."""
        try:
            level = self.ram_level(self.value) if self.ram_level is not None else "ok"
        except Exception:
            level = "ok"
        color = CONTEXT_RAM_COLORS.get(level)
        self.slider.active_color = color
        self.slider.thumb_color = color

    @staticmethod
    def _clamp(value: int) -> int:
        low, high, _step = CONTEXT_SLIDER
        return max(low, min(high, int(value)))

    def _from_slider(self, e: Any) -> None:
        low, _high, step = CONTEXT_SLIDER
        value = max(low, int(round(float(e.control.value) / step)) * step)
        self.value = value
        self.field.value = str(value)
        self._paint()
        _push(self.field, self.slider)
        self.on_change(value)

    def _from_field(self, e: Any) -> None:
        text = str(e.control.value or "").strip()
        if not text.isdigit() or not 512 <= int(text) <= presets.MAX_CTX:
            return
        self.value = int(text)
        self.slider.value = self._clamp(self.value)
        self._paint()
        _push(self.slider)
        self.on_change(self.value)

    def set_value(self, value: int) -> None:
        self.value = int(value)
        self.field.value = str(self.value)
        self.slider.value = self._clamp(self.value)
        self._paint()
        _push(self.field, self.slider)


def _preset_ref(preset: dict) -> str:
    return f"{preset.get('repo')}/{preset['file']}" if preset.get("file") else (
        f"{preset.get('repo')}:{preset['quant']}" if preset.get("quant") else str(preset.get("repo") or ""))


class LocalPresetEditor:
    """Add / edit one preset (name · Hugging Face model · file · note · context; where the NPU check passed
    (``npu``) also Backend: Auto / NPU / GPU / CPU and NPU layers, empty for all)."""

    def __init__(self, *, preset: Optional[dict] = None, on_save: Callable[[dict], Optional[str]],
                 npu: bool = False) -> None:
        preset = dict(preset or {})
        self.on_save = on_save
        self.npu = bool(npu)
        self.saved = False
        self._page: Any = None
        repo = str(preset.get("repo", ""))
        if preset.get("quant") and not preset.get("file"):
            repo = f"{repo}:{preset['quant']}"
        self.name = ft.TextField(value=str(preset.get("name", "")), label="Name", hint_text="Light", dense=True,
                                 key="local-preset-name")
        self.repo = ft.TextField(value=repo, label="Hugging Face model (repo, repo:quant or URL)", hint_text=HF_HINT,
                                 dense=True, key="local-preset-repo")
        self.file = ft.TextField(value=str(preset.get("file", "")), label="File (optional)",
                                 hint_text="Qwen3.5-2B-Q4_K_M.gguf", dense=True, key="local-preset-file")
        self.note = ft.TextField(value=str(preset.get("note", "")), label="Note (optional)", dense=True,
                                 key="local-preset-note")
        self.n_ctx = ft.TextField(value=str(preset.get("n_ctx") or ""), label="Context (tokens, optional)",
                                  hint_text=str(DEFAULT_CONTEXT_SMALL), dense=True, keyboard_type=ft.KeyboardType.NUMBER,
                                  key="local-preset-ctx")
        self.backend = ft.Dropdown(label="Backend", value=presets.backend_of(preset), dense=True,
                                   options=[ft.DropdownOption(key=key, text=presets.BACKEND_LABELS[key])
                                            for key in presets.BACKENDS],
                                   visible=self.npu, key="local-preset-backend")
        self.npu_layers = ft.TextField(value=str(preset.get("npu_layers") or ""), label="NPU layers (optional)",
                                       hint_text="all", dense=True, keyboard_type=ft.KeyboardType.NUMBER,
                                       visible=self.npu, key="local-preset-npu-layers")
        self.backend_note = _small("Auto follows Run on in the engine card.",
                                   visible=self.npu, key="local-preset-backend-note")
        self.error = ft.Text("", color=ft.Colors.ERROR, visible=False, selectable=True)
        self.dialog = ft.BottomSheet(
            content=ft.Container(padding=ft.Padding.only(left=16, right=16, bottom=16), content=ft.Column([
                ft.Text("Edit preset" if preset else "New preset", theme_style=ft.TextThemeStyle.TITLE_LARGE,
                        weight=ft.FontWeight.W_600),
                self.name, self.repo, self.file, self.note, self.n_ctx,
                self.backend, self.backend_note, self.npu_layers, self.error,
                ft.Row([ft.TextButton(content="Cancel", on_click=lambda e: self.close()),
                        ft.FilledButton(content="Save", key="local-preset-save", on_click=lambda e: self.save())],
                       alignment=ft.MainAxisAlignment.END, wrap=True),
            ], tight=True, spacing=10)),
            show_drag_handle=True, scrollable=True, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
        )

    def row(self) -> dict:
        row = {"name": (self.name.value or "").strip(), "repo": (self.repo.value or "").strip(),
               "file": (self.file.value or "").strip(), "note": (self.note.value or "").strip(),
               "n_ctx": (self.n_ctx.value or "").strip()}
        if self.npu:  # hidden fields leave the row's own backend and layers as they are
            row["backend"] = str(self.backend.value or "auto")
            row["npu_layers"] = (self.npu_layers.value or "").strip()
        return row

    def save(self) -> Optional[str]:
        if self.saved:  # a second tap while the sheet closes
            return None
        error = self.on_save(self.row())
        if error:
            self.error.value = error
            self.error.visible = True
            _push(self.error)
            return error
        self.saved = True
        self.close()
        return None

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.dialog)

    def close(self) -> None:
        close_dialog(self._page, self.dialog)


class FileChooser:
    """Pick one GGUF file (quant) of a repository: one radio row per file (name and size; ``selected``,
    the automatic choice, is preselected and marked "Recommended"), Cancel / Next under the list (pinned
    when the list scrolls); ``future`` gets the HfFile or None. Sigma's quants also carry their NPU mark when
    ``npu`` (the phone's NPU check passed)."""

    def __init__(self, repo: str, files: list, selected: Optional[hf.HfFile] = None,
                 *, installed: Optional[set[str]] = None, npu: bool = False) -> None:
        self.future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._page: Any = None
        self.files = list(files)
        self.installed = set(installed or ())
        self.selected = selected if selected in self.files else None
        self.sigma = presets.is_sigma(repo)
        self.npu = bool(npu) and self.sigma
        self.recommended = next((f for f in self.files if f.path == presets.SIGMA_Q8_FILE), None) \
            if self.sigma else self.selected
        self.group = ft.RadioGroup(
            value=self.selected.path if self.selected else None, on_change=lambda e: self.select(self.group.value),
            content=ft.Column([self._row(i, f) for i, f in enumerate(self.files)], spacing=0, tight=True),
            key="local-file-group")
        self.next_button = ft.FilledButton(content="Next", disabled=self.selected is None, key="local-file-next",
                                           on_click=lambda e: self.pick(self.chosen()))
        self.title = ft.Text("Sigma · choose a quant" if self.sigma else f"Choose a file of {repo}", theme_style=ft.TextThemeStyle.TITLE_MEDIUM,
                             weight=ft.FontWeight.W_600, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS)
        self.actions = ft.Row([ft.TextButton(content="Cancel", on_click=lambda e: self.pick(None)), self.next_button],
                              alignment=ft.MainAxisAlignment.END, wrap=True, spacing=8)
        self.dialog = bottom_sheet(sheet_frame(self._body(compact=False)), key="local-file-sheet")
        self.dialog.on_dismiss = lambda e: self.pick(None)

    def _row(self, index: int, file: hf.HfFile) -> ft.ListTile:
        size = dl.format_bytes(file.size)
        labels = [size]
        if file.path in self.installed:
            labels.append("Installed")
        if file is self.recommended:
            labels.append("Recommended")
        if self.npu:
            labels.append(npu_mark(file.path)[0])
        return ft.ListTile(leading=ft.Radio(value=file.path, key=f"local-file-radio-{index}"),
                           title=ft.Text(presets.quant_label(file.path) if self.sigma or presets.is_no_quant(file.path)
                                         else file.name, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                           subtitle=ft.Text(" · ".join(labels)),
                           dense=True, key=f"local-file-{index}", on_click=lambda e, f=file: self.select(f.path))

    def _body(self, *, compact: bool) -> ft.Column:
        if compact:
            return scroll_column([self.title, self.group, self.actions], spacing=4, scroll=False)
        return scroll_column([self.title, self.group], footer=[self.actions], spacing=4)

    def select(self, path: Optional[str]) -> None:
        self.group.value = path
        self.next_button.disabled = self.chosen() is None
        _push(self.group, self.next_button)

    def chosen(self) -> Optional[hf.HfFile]:
        return next((f for f in self.files if f.path == self.group.value), None)

    def pick(self, file: Optional[hf.HfFile]) -> None:
        if not self.future.done():
            self.future.set_result(file)
        close_dialog(self._page, self.dialog)

    def show(self, page: Any) -> None:
        self._page = page
        # a short list keeps a compact sheet; a long one opens full height and scrolls under pinned buttons
        width = page_width(page) - 96
        estimate = 140 + sum(text_height(f.name, width) + text_height("0", width, 12) + 16 for f in self.files)
        if fits_compact(page, estimate):
            self.dialog.content = sheet_frame(self._body(compact=True))
        page.show_dialog(self.dialog)


class CustomModelSheet:
    """The menu of a Custom row (``OnDeviceFlow.open_custom``: Welcome page, model picker, Model manager): the
    family's parameter sizes, then the quants of the chosen size's repository, listed from Hugging Face when
    that size is tapped. A failed listing says why and waits for the user's "Try again". Choosing a quant closes
    the sheet and runs ``OnDeviceFlow.get_custom`` (the download question, download, load, use). Where the phone's
    NPU check passed, each quant also carries its NPU mark and a size over one NPU session says so; the list's
    order and the saved row stay the same (an "auto" row, which runs on the NPU when its quant suits it)."""

    def __init__(self, flow: "OnDeviceFlow", family: dict, *, size: Optional[dict] = None, highlight_gpu: bool = False,
                 on_used: Optional[Callable[[str], Any]] = None) -> None:
        self.flow = flow
        self.family = family
        self.size = size
        self.highlight_gpu = highlight_gpu
        # the quants' NPU marks (Hexagon only: the Apple Neural Engine takes every quant)
        marks = getattr(flow, "npu_quant_marks", None) or getattr(flow, "npu_offered", lambda: False)
        self.npu = bool(marks())
        self.on_used = on_used
        self.listings: dict = {}  # repo -> RepoFiles of this sheet (another size tapped and back: no new request)
        self.loading = False
        self.error = ""
        self.closed = False
        self._ticket = 0  # the newest listing asked for; an older answer is dropped
        self._page: Any = None
        self.size_row = ft.Row([], wrap=True, spacing=6, run_spacing=6, key="custom-sizes")
        self.quant_box = ft.Column([], spacing=6, tight=True, key="custom-quants")
        self.dialog = bottom_sheet(sheet_frame(scroll_column([
            ft.Text(f"Custom · {family['name']}", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                    max_lines=2, overflow=ft.TextOverflow.ELLIPSIS, key="custom-title"),
            ft.Text("Parameter size", weight=ft.FontWeight.W_600),
            self.size_row,
            ft.Text("Quant", weight=ft.FontWeight.W_600),
            self.quant_box,
        ], spacing=8)), key="custom-sheet")
        self.dialog.on_dismiss = lambda e: self._dismissed()
        self.render(push=False)

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.dialog)

    def close(self) -> None:
        self._dismissed()
        close_dialog(self._page, self.dialog)

    def _dismissed(self) -> None:
        self.closed = True
        self._ticket += 1

    def listing(self) -> Optional[hf.RepoFiles]:
        return self.listings.get(self.size["repo"]) if self.size else None

    def projectors(self) -> tuple:
        """The vision projectors of the chosen size: its repository's, or those of its ``mmproj_repo``."""
        if not self.size:
            return ()
        listing = self.listings.get(presets.projector_repo(self.size))
        return listing.projectors if listing else ()

    def select_size(self, size: dict) -> None:
        self.size = size
        self.error = ""
        if self.listing() is not None:
            self._ticket += 1  # a listing still under way is for another size now
            self.loading = False
            self.render()
            return
        self.loading = True  # shown at once: the task starts on the next turn of the loop
        self.render()
        self.flow.spawn(self.load())

    async def load(self) -> None:
        """List the chosen size's repository: its answer shows, or its failure with "Try again"."""
        size = self.size
        if size is None:
            return
        self._ticket += 1
        ticket = self._ticket
        self.loading, self.error = True, ""
        self.render()
        error = ""
        try:
            self.listings[size["repo"]] = await self.flow.service.resolve(hf.HfRef(size["repo"]))
        except hf.HfError as exc:
            error = str(exc)
        except Exception as exc:  # a spawned task: nothing else would end the "Looking up…" line
            log.warning("listing %s failed: %s", size["repo"], exc)
            error = f"Could not reach Hugging Face ({type(exc).__name__})"
        projector_repo = presets.projector_repo(size)
        if not error and projector_repo not in self.listings:
            try:  # the sibling repository of the projector ("Reads images"); without it the model still lists
                self.listings[projector_repo] = await self.flow.service.resolve(hf.HfRef(projector_repo))
            except Exception as exc:
                log.warning("listing the projectors of %s failed: %s", projector_repo, exc)
        if ticket != self._ticket:
            return
        self.loading, self.error = False, error
        self.render()

    def files(self) -> list:
        """``[(file, label)]`` of the listing, smallest first; split GGUF sets are left out as in the Add from
        Hugging Face chooser. A label two files share falls back to their file names."""
        return quant_files(self.listing())

    def pick(self, file: hf.HfFile) -> None:
        row = presets.custom_row(self.size, file, hf.pick_projector(self.projectors()))
        self.close()
        self.flow.spawn(self._use(row))

    async def _use(self, row: dict) -> Optional[str]:
        model = await self.flow.get_custom(row)
        if model and self.on_used is not None:
            self.on_used(model)
        return model

    # ---- controls -----------------------------------------------------------------------------------

    def render(self, push: bool = True) -> None:
        controls: list = []
        for group, sizes in size_groups(self.family):
            buttons = [self._size_button(i, size) for i, size in sizes]
            if not group:
                controls.extend(buttons)
                continue
            # a generation's sizes under its name (Gemma 3 / Gemma 4); the groups wrap like the buttons
            controls.append(ft.Column([
                ft.Text(group, theme_style=ft.TextThemeStyle.LABEL_MEDIUM, color=ft.Colors.ON_SURFACE_VARIANT),
                ft.Row(buttons, wrap=True, spacing=6, run_spacing=6),
            ], spacing=2, tight=True, key=f"custom-group-{sizes[0][0]}"))
        self.size_row.controls = controls
        self.quant_box.controls = self._quant_controls()
        if push and not self.closed:
            _push(self.size_row, self.quant_box)

    def _size_button(self, index: int, size: dict) -> ft.Control:
        kind = ft.FilledButton if size is self.size else ft.OutlinedButton
        return kind(content=size["label"], tooltip=size["name"], key=f"custom-size-{index}",
                    on_click=lambda e, s=size: self.select_size(s))

    def _retry(self) -> ft.Control:
        return ft.FilledTonalButton(content="Try again", icon=ft.Icons.REFRESH, key="custom-retry",
                                    on_click=lambda e: self.flow.spawn(self.load()))

    def _quant_controls(self) -> list:
        if self.size is None:
            return [_small("Choose a parameter size to see its quants.", key="custom-pick-size")]
        if self.loading:
            return [ft.Row([ft.ProgressRing(width=18, height=18, stroke_width=2),
                            ft.Container(content=_small("Looking up the files on Hugging Face…"), expand=True)],
                           spacing=8, key="custom-loading")]
        if self.error:
            return [ft.Text(f"Could not list the files of {self.size['name']}: {self.error}", color=ft.Colors.ERROR,
                            theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True, key="custom-error"), self._retry()]
        listing = self.listing()
        if listing is None:
            return [self._retry()]
        files = self.files()
        if not files:
            return [_small(f"{self.size['repo']} has no single-file GGUF model now.", key="custom-empty"), self._retry()]
        controls: list = []
        npu_note = presets.npu_size_note(self.size) if self.npu else ""
        if npu_note:
            controls.append(_small(f"{self.size['name']}: {npu_note}", color=semantic("warning"),
                                   key="custom-npu-size-note"))
        if hf.pick_projector(self.projectors()) is not None:
            controls.append(_vision_line("custom-vision"))
        controls.extend(self._quant_row(i, file, label) for i, (file, label) in enumerate(files))
        return controls

    def _quant_row(self, index: int, file: hf.HfFile, label: str) -> ft.Control:
        return quant_row(self.flow, index, file, label, repo=self.size["repo"], name=self.size["name"],
                         on_pick=self.pick, npu=self.npu, highlight_gpu=self.highlight_gpu)


def quant_files(listing: Optional[hf.RepoFiles]) -> list:
    """``[(file, label)]`` of a repository listing, smallest first; split GGUF sets are left out as in the Add
    from Hugging Face chooser. A label two files share falls back to their file names. (The Custom menu and
    the Hugging Face search.)"""
    runnable = sorted((f for f in (listing.files if listing else ()) if not f.split),
                      key=lambda f: (f.size or 0, f.name.lower()))
    labels = [presets.quant_label(f.name) for f in runnable]
    return [(f, label if labels.count(label) == 1 else f.name) for f, label in zip(runnable, labels)]


def quant_row(flow: "OnDeviceFlow", index: int, file: hf.HfFile, label: str, *, repo: str, name: str,
              on_pick: Callable[[hf.HfFile], Any], npu: bool = False, highlight_gpu: bool = False,
              key: str = "custom-quant", blocked: str = "") -> ft.Control:
    """One quant of a repository (the Custom menu, the Hugging Face search): its label, size and this phone's
    RAM hint (``flow.ram_hint``), "On this device", the GPU-friendly / NPU marks; a tap runs ``on_pick(file)``
    unless the RAM gate would refuse it or ``blocked`` (shown under it) says why not."""
    stem = flow.service.registry.find(repo, file.path)
    verdict, mark, _words = flow.ram_hint({"name": f"{name} · {label}", "size": file.size})
    ram = f"{mark} {platform_caps.desktop_words(RAM_HINTS[verdict][1])}".strip() if verdict in RAM_HINTS else ""
    too_big = verdict == "refuse" and not stem  # the RAM gate would refuse to load it after the download
    facts = _small(" · ".join(x for x in (dl.format_bytes(file.size), ram) if x), max_lines=2,
                   overflow=ft.TextOverflow.ELLIPSIS, key=f"{key}-facts-{index}")
    if too_big:
        facts.color = ft.Colors.ERROR
    lines: list = [ft.Text(label, weight=ft.FontWeight.W_600, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS), facts]
    if presets.is_no_quant(file.name):
        lines.append(_small("Not quantized: full precision, the largest file"))
    if stem:
        lines.append(_small("On this device", color=semantic("success"), key=f"{key}-here-{index}"))
    if blocked:
        lines.append(_small(blocked, color=semantic("warning"), key=f"{key}-blocked-{index}"))
    gpu = presets.is_gpu_quant(file.name) and flow._gpu_backend() == "OpenCL"
    row: list = []
    if gpu:  # Android's Adreno kernels; iOS (Metal) runs every quant alike
        lines.append(_small(GPU_FRIENDLY_TEXT, weight=ft.FontWeight.W_600, color=ft.Colors.PRIMARY,
                            key=f"{key}-gpu-{index}"))
        row.append(ft.Image(src=HALGAKOS_ASSET, width=CUSTOM_GPU_ART, height=CUSTOM_GPU_ART, fit=ft.BoxFit.CONTAIN,
                            semantics_label="Halgakos", key=f"{key}-art-{index}"))
    if npu:
        text, accepted = npu_mark(file.name)
        lines.append(_small(text, weight=ft.FontWeight.W_600 if accepted else None,
                            color=ft.Colors.PRIMARY if accepted else semantic("warning"),
                            key=f"{key}-npu-{index}"))
    row.append(ft.Column(lines, spacing=0, tight=True, expand=True))
    marked = highlight_gpu and gpu
    return ft.Container(
        content=ft.Row(row, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        padding=ft.Padding.symmetric(horizontal=12, vertical=8), border_radius=12,
        bgcolor=ft.Colors.SECONDARY_CONTAINER if marked else ft.Colors.SURFACE_CONTAINER,
        border=ft.Border.all(2, ft.Colors.PRIMARY) if marked else None,
        on_click=None if (too_big or blocked) else (lambda e, f=file: on_pick(f)), key=f"{key}-{index}",
    )


class OnDeviceFlow:
    """The one-tap on-device flow over ``service`` (the app's ``LocalEngineService``; downloads outlive any
    screen): presets, Hugging Face lookup, model + vision projector download, the RAM hint, load and use.

    ``confirm(title, body, label)`` and ``choose(repo, files)`` (tests) replace the dialogs; ``on_change()``
    runs after every state change a screen shows (``LocalModelsPanel`` re-renders itself instead)."""

    def __init__(self, *, service: Any, prefs: Any = None, page: Any = None,
                 use_model: Optional[Callable[[str], Any]] = None, add_model: Optional[Callable[[str], Any]] = None,
                 current_model: Optional[Callable[[], str]] = None, notify: Optional[Callable[..., Any]] = None,
                 spawn: Optional[Callable[[Any], Any]] = None,
                 confirm: Optional[Callable[..., Any]] = None, choose: Optional[Callable[..., Any]] = None,
                 on_change: Optional[Callable[[], Any]] = None) -> None:
        self.service = service
        self.prefs = prefs
        self.page = page
        self.use_model = use_model
        self.add_model = add_model
        self.current_model = current_model
        self.notify = notify
        self.spawn_fn = spawn
        self.confirm_fn = confirm
        self.choose_fn = choose
        self.downloads: dl.DownloadManager = service.downloads
        self._unsubs: list = []
        self.errors: dict = {}  # preset key -> last error (the row shows Retry)
        self.preset_stems: dict = {}  # preset key -> stem of its download (file-less presets)
        self.busy: set = set()  # preset keys whose one-tap flow runs
        self.loading_stems: set = set()  # stems whose load + use (``activate``) a tap started here runs
        self.on_change = on_change
        self.editor: Optional[LocalPresetEditor] = None
        self.last_dialog: Any = None
        self.control: Optional[ft.Control] = None
        self.custom_used: Optional[Callable[[str], Any]] = None  # a screen's own step after a Custom pick is in use
        self._retire_old_gpu_rows()

    def _retire_old_gpu_rows(self) -> None:
        """Rows of the former GPU presets stay while their model is on the phone or on its way; the others go."""
        if self.prefs is not None:
            presets.retire_old_gpu_rows(self.prefs, self._old_row_stays)

    def _old_row_stays(self, row: dict) -> bool:
        stem = self.stem_of_preset(row)
        return bool(stem and (self.service.registry.resolve(stem) or self.active_download(stem)))

    def render(self, push: bool = True) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:
                log.debug("on-device flow listener failed", exc_info=True)

    # ---- helpers ----------------------------------------------------------------------------------

    def say(self, message: str) -> None:
        if self.notify is not None:
            try:
                self.notify(message)
            except Exception:
                pass

    def spawn(self, coro: Any) -> Any:
        return self.spawn_fn(coro) if self.spawn_fn is not None else asyncio.ensure_future(coro)

    def presets(self) -> list:
        return presets.load_presets(self.prefs)

    @staticmethod
    def preset_key(preset: dict) -> str:
        return f"{str(preset.get('repo') or '').casefold()}|{preset.get('file') or preset.get('quant') or ''}"

    # pause / cancel / resume: the Model manager rows and the Welcome cells
    def pause(self, stem: str) -> bool:
        return self.downloads.pause(stem)

    def cancel(self, stem: str) -> bool:
        done = self.downloads.cancel(stem)
        self.render()
        return done

    async def resume(self, stem: str) -> Optional[str]:
        spec = self.downloads.pending_spec(stem)
        if spec is None:
            return None
        state = await self.service.download(spec)
        if state.error:
            self.say(f"Download failed: {state.error}")
        self.render()
        return stem if state.done else None

    def active_download(self, stem: Optional[str]) -> Optional[dl.DownloadState]:
        """The running or paused download of ``stem``: the model's, else its vision projector's."""
        if not stem:
            return None
        for key in (stem, self.service.registry.projector_key(stem)):
            state = self.downloads.states.get(key)
            if state is not None and (state.running or state.paused):
                return state
        return None

    def ram_hint(self, preset: dict) -> tuple:
        """``(verdict, mark, text)`` of ``preset`` on this phone (``service.preset_ram_check``: the engine's
        RAM gate for the model's size; "unknown" without a known size)."""
        try:
            verdict, message = self.service.preset_ram_check(preset)
        except Exception:
            verdict, message = "unknown", ""
        mark, words = RAM_HINTS.get(verdict, ("", ""))
        return verdict, mark, platform_caps.desktop_words(message or words)

    def is_vision_preset(self, preset: dict, stem: Optional[str] = None) -> bool:
        """The preset's model reads images: downloaded with its projector, or the preset names one (it
        downloads with the first image)."""
        stem = stem or self.stem_of_preset(preset)
        if stem and self.service.registry.resolve(stem) and self.service.is_vision(stem):
            return True
        return bool(preset.get("mmproj"))

    def stem_of_preset(self, preset: dict) -> Optional[str]:
        """The downloaded (or downloading) stem of ``preset``."""
        registry = self.service.registry
        if preset.get("file"):
            found = registry.find(preset["repo"], preset["file"])
            if found:
                return found
        stem = self.preset_stems.get(self.preset_key(preset))
        if stem:
            return stem
        if preset.get("file"):
            for stem, state in self.downloads.states.items():
                if state.repo.casefold() == str(preset["repo"]).casefold() and state.file == preset["file"]:
                    return stem
        else:
            quant = str(preset.get("quant") or "").lower()
            for stem, entry in registry.load().items():
                if str(entry.get("repo", "")).casefold() == str(preset["repo"]).casefold() and \
                        (not quant or quant in str(entry.get("file", "")).lower()):
                    return stem
        return None

    async def ask(self, title: str, body: str, label: str, cancel_label: str = "Cancel") -> bool:
        if self.confirm_fn is not None:
            result = self.confirm_fn(title, body, label)
            return bool(await result) if asyncio.iscoroutine(result) else bool(result)
        if self.page is None:
            return True
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        dialog = ConfirmDialog(title=title, body=body, confirm_label=label, cancel_label=cancel_label,
                               on_confirm=lambda: future.done() or future.set_result(True),
                               on_cancel=lambda: future.done() or future.set_result(False))
        self.last_dialog = dialog
        dialog.show(self.page)
        return bool(await future)

    async def choose(self, repo: str, files: list, selected: Optional[hf.HfFile] = None) -> Optional[hf.HfFile]:
        if self.choose_fn is not None:
            result = self.choose_fn(repo, files, selected)
            return await result if asyncio.iscoroutine(result) else result
        if self.page is None:
            return selected
        installed = {entry.get("file") for entry in self.service.registry.load().values()
                     if str(entry.get("repo", "")).casefold() == repo.casefold()}
        chooser = FileChooser(repo, files, selected, installed=installed, npu=self.npu_quant_marks())
        self.last_dialog = chooser
        chooser.show(self.page)
        return await chooser.future

    def selected_stem(self) -> Optional[str]:
        model = str(self.current_model() if self.current_model else "")
        return model[len("local/"):] if model.lower().startswith("local/") else self.service.loaded_stem

    # ---- the one-tap flow -------------------------------------------------------------------------

    async def fetch(self, ref: hf.HfRef, *, preset: Optional[dict] = None, choose: bool = False,
                    image_support: bool = False) -> Optional[str]:
        """Resolve ``ref`` on Hugging Face, ask for big files, download the model; the stem, or None
        (cancelled / failed: the row or status line says why).

        ``image_support`` (Add image support, an image sent to a text-only model): also its vision
        projector, when the preset or the repository has one. Owner 2026-10-29: image support is
        downloaded when an image needs it, not with every model (205-918 MB). A failed projector keeps
        the model (text only).

        ``choose`` (Add from Hugging Face): a ref naming no file and no quant lists every runnable file of
        the repository (smallest first; split GGUF sets are left out) with the automatic pick preselected;
        presets keep the one-tap automatic pick (the chooser then opens only when there is none)."""
        try:
            listing = await self.service.resolve(ref)
            choosing = choose and not (ref.file or ref.quant)
            file = None if choosing else hf.pick_file(listing.files, quant=ref.quant, file=ref.file)
            if file is None:
                runnable = sorted((f for f in listing.files if not f.split), key=lambda f: (f.size or 0, f.name.lower()))
                if not runnable:
                    raise hf.HfError("Split GGUF files are not supported yet" if listing.files
                                     else "This repository has no GGUF model files")
                default = hf.pick_file(runnable)
                if presets.is_sigma(ref.repo):
                    q8 = next((f for f in runnable if f.path == presets.SIGMA_Q8_FILE), None)
                    if q8 and self.service.preset_ram_check({**presets.SIGMA_PRESET, "size": q8.size})[0] == "ok":
                        default = q8
                    # A previous explicit choice takes precedence over the first-use RAM suggestion.
                    saved_file = (preset or {}).get("file")
                    if not saved_file:
                        saved_file = next((p.get("file") for p in self.presets()
                                           if presets.is_sigma(p.get("repo")) and p.get("name") == "Sigma"), None)
                    default = next((f for f in runnable if f.path == saved_file), default)
                file = default if len(runnable) == 1 else await self.choose(ref.repo, runnable, default)
                if file is None:
                    return None
        except hf.HfError as exc:
            raise _Failed(str(exc)) from exc
        projector, projector_repo, projector_commit = None, ref.repo, listing.commit
        if image_support:  # the projector is listed where the preset says it lives (``mmproj_repo``)
            projector_repo = presets.projector_repo(preset, ref.repo)
            projectors = listing.projectors
            if projector_repo.casefold() != ref.repo.casefold():
                try:
                    projector_listing = await self.service.resolve(hf.HfRef(projector_repo))
                except hf.HfError as exc:
                    raise _Failed(str(exc)) from exc
                projectors, projector_commit = projector_listing.projectors, projector_listing.commit
            projector = hf.pick_projector(projectors, (preset or {}).get("mmproj") or None)
        registry = self.service.registry
        existing = registry.find(ref.repo, file.path)
        stem = existing or self.service.spec_for(ref.repo, listing.commit, file).stem
        if preset is not None:
            self.preset_stems[self.preset_key(preset)] = stem
        if image_support and projector is None:
            self.say(f"{projector_repo} has no vision projector: this model reads text only")
        need_projector = image_support and projector is not None and not (existing and self.service.is_vision(existing))
        total = (0 if existing else int(file.size or 0)) + (int(projector.size or 0) if need_projector else 0)
        pending = self.downloads.pending_spec(stem) or self.downloads.pending_spec(registry.projector_key(stem))
        if total > 0 and not pending:
            # Every download is confirmed (a mis-tap on a preset must never start one); big ones also
            # warn about mobile data.
            names = ([] if existing else [file.name]) + ([f"{projector.name} (image support)"] if need_projector else [])
            label = str((preset or {}).get("name") or "").strip()
            title = "Download image support?" if existing else (f"Download {label}?" if label else "Download model?")
            body = f"Download {dl.format_bytes(total)} from Hugging Face?\n\n{ref.repo} · {' + '.join(names)}"
            if need_projector and projector_repo.casefold() != ref.repo.casefold():
                body += f"\nImage support from {projector_repo}"
            if total >= dl.CONFIRM_BYTES:
                body += "\n\nThis is a large download: use Wi-Fi unless your mobile data plan allows it."
            body += "\n\nYou can pause or cancel it while it downloads."
            if not await self.ask(title, body, "Download"):
                return None
        if not existing or need_projector:
            self.download_starting(stem)
        self.render()
        if not existing:
            state = await self.service.download(self.service.spec_for(ref.repo, listing.commit, file))
            if state.error:
                raise _Failed(state.error)
            if not state.done:
                return None
        if need_projector:
            state = await self.service.download(self.service.projector_spec_for(stem, projector_repo,
                                                                                projector_commit, projector))
            if state.error:
                self.say(f"Image support was not downloaded ({state.error}); the model still works for text")
            elif not state.done:
                return None
        if preset is not None and presets.is_sigma(preset.get("repo")) and preset.get("name") == "Sigma":
            rows = self.presets()
            for row in rows:
                if row["name"] == "Sigma" and presets.is_sigma(row["repo"]):
                    row.update(file=file.path, quant="", size=file.size, sha256=file.sha256 or "")
            presets.save_presets(self.prefs, rows)
        return stem

    async def activate(self, stem: str, label: str = "") -> bool:
        """Load ``stem`` and make ``local/<stem>`` the model. The saved Context stays (mobile hotfix 2: the
        owner's 16,384 was reset to the model's own here); without one the model's own (``context_for``),
        which the Context slider then shows. Tight on free RAM only says so (owner 2026-10-27: Use always
        loads, the warning is cosmetic). From the tap until the load ends (also when it fails) the model's rows
        show their loading state (``loading_state``), shown before the first await; a second tap meanwhile does
        nothing (False)."""
        if stem in self.loading_stems:
            return False
        self.loading_stems.add(stem)
        self.render()
        try:
            self.context_changed(stem)
            verdict, message = self.service.ram_check(stem)
            if verdict == "refuse":
                raise _Failed(message)
            if verdict == "confirm":
                self.say(message)
            available, reason = self.service.engine_status()
            if available:
                if self.service.load_must_wait():
                    self.say("Waiting for the current answer to end, then switching the model…")
                ok, error = await self.service.load(stem)
                if not ok:
                    raise _Failed(error or "Could not load the model")
        except BaseException:
            self.loading_stems.discard(stem)
            self.render()  # the loading state ends with the failure too
            raise
        self.loading_stems.discard(stem)
        model = f"local/{stem}"
        if self.add_model is not None:
            try:
                self.add_model(model)
            except Exception:
                pass
        if self.use_model is not None:
            try:
                self.use_model(model)
            except Exception as exc:
                raise _Failed(f"Could not switch the model: {exc}") from exc
        self.render()
        return True

    async def ensure_image_support(self, model: str) -> bool:
        """Before an image goes to ``model``: True when it can take it (not an on-device model, or one that
        reads images), else asks to download the on-device model's image support now (the confirm shows
        its size) - True once it is downloaded, False when declined or when the model has none."""
        if not str(model or "").lower().startswith("local/"):
            return True
        registry = self.service.registry
        stem = registry.resolve(model)
        if not stem:
            return True  # not downloaded: the request's own error says so
        if self.service.is_vision(stem):
            return True
        entry = registry.load().get(stem) or {}
        preset = next((p for p in self.presets() if self.stem_of_preset(p) == stem), None)
        try:
            await self.fetch(hf.HfRef(str(entry.get("repo") or ""), str(entry.get("file") or "") or None),
                             preset=preset, image_support=True)
        except _Failed as exc:
            self.say(str(exc))
            return False
        return bool(self.service.is_vision(stem))

    async def add_vision(self, index: int) -> bool:
        """Menu "Add image support": download the projector of a text-only download (the model reloads
        with it on the next request)."""
        rows = self.presets()
        if not 0 <= index < len(rows):
            return False
        preset = rows[index]
        stem = self.stem_of_preset(preset)
        if not stem or not self.service.registry.resolve(stem):
            return False
        key = self.preset_key(preset)
        self.busy.add(key)
        self.render()
        try:
            ref = hf.HfRef(preset["repo"], preset.get("file") or None, quant=preset.get("quant") or None)
            await self.fetch(ref, preset=preset, image_support=True)
            return bool(self.service.is_vision(stem))
        except _Failed as exc:
            self.say(str(exc))
            return False
        finally:
            self.busy.discard(key)
            self.render()

    def download_starting(self, stem: str) -> None:
        """``fetch`` is about to download ``stem`` (the model or its vision projector); a screen showing its
        progress row may bring it into view (``LocalModelsPanel``)."""

    def context_changed(self, stem: Optional[str]) -> None:
        """The Context default changed (a model was chosen); a screen showing a ``ContextControl`` updates it."""

    def current_context(self) -> int:
        """The Context the slider shows: the current ``local/`` model's (its preset's, the saved default or
        its own), else the saved default, else the small-model default (``DEFAULT_CONTEXT_SMALL``)."""
        model = str(self.current_model() if self.current_model is not None else "") or ""
        if model.lower().startswith("local/"):
            return self.service.context_for(model[len("local/"):])
        return self.service.settings()["n_ctx"] or DEFAULT_CONTEXT_SMALL

    def context_ram_level(self, tokens: int) -> str:
        """The RAM gate's verdict for the current ``local/`` model at ``tokens`` of context ("ok" without one)."""
        model = str(self.current_model() if self.current_model is not None else "") or ""
        if not model.lower().startswith("local/"):
            return "ok"
        return self.service.ram_check(model[len("local/"):], int(tokens))[0]

    async def get_preset(self, index: int) -> Optional[str]:
        """The one-tap action: download if needed, load, use. Returns the model id or None."""
        rows = self.presets()
        if not 0 <= index < len(rows):
            return None
        preset = rows[index]
        key = self.preset_key(preset)
        if key in self.busy:
            return None
        self.busy.add(key)
        self.errors.pop(key, None)
        self.render()
        try:
            sigma = presets.is_sigma(preset["repo"]) and preset["name"] == "Sigma"
            stem = self.stem_of_preset(preset)
            if sigma or not stem or self.service.registry.resolve(stem) is None:
                if stem and self.downloads.running(stem):
                    return None
                ref = hf.HfRef(preset["repo"], None if sigma else preset.get("file") or None,
                               quant=None if sigma else preset.get("quant") or None)
                stem = await self.fetch(ref, preset=preset, choose=sigma)
                if not stem:
                    return None
            if await self.activate(stem, preset["name"]):
                return f"local/{stem}"
            return None
        except _Failed as exc:
            self.errors[key] = str(exc)
            self.say(str(exc))
            return None
        finally:
            self.busy.discard(key)
            self.render()

    def open_custom(self, family_id: str, *, size: Optional[dict] = None, highlight_gpu: bool = False,
                    page: Any = None) -> Optional[CustomModelSheet]:
        """A Custom row's tap: its menu, at ``size`` (listing it at once) when the caller knows one."""
        family = presets.custom_family(family_id)
        if family is None:
            return None
        self.page = page or self.page  # the download question later needs it too
        sheet = CustomModelSheet(self, family, size=size, highlight_gpu=highlight_gpu, on_used=self.custom_used)
        self.last_dialog = sheet
        if self.page is not None:
            sheet.show(self.page)
        if size is not None:
            self.spawn(sheet.load())
        return sheet

    def open_hf_search(self, *, page: Any = None, query: str = "") -> Any:
        """"Search Hugging Face" (Welcome, Model manager › On-device, the model picker): the search sheet over
        this flow; a chosen quant runs ``get_custom`` like a Custom pick (``custom_used`` after it is in use).
        The first page of results loads at once."""
        from glossarion_mobile.ui.screens.hf_search import HfSearchSheet

        self.page = page or self.page  # the download question later needs it too
        sheet = HfSearchSheet(self, query=query, on_used=self.custom_used)
        self.last_dialog = sheet
        if self.page is not None:
            sheet.show(self.page)
        self.spawn(sheet.search())
        return sheet

    # ---- NPU ------------------------------------------------------------------------------------------

    def npu_offered(self) -> bool:
        """The phone's NPU check passed: the NPU settings and quant marks show (nothing at all on other phones)."""
        try:
            return bool(getattr(self.service, "npu_offered", lambda: False)())
        except Exception:
            return False

    def npu_is_ane(self) -> bool:
        """The phone's NPU is the Apple Neural Engine (saved state only)."""
        try:
            return bool(getattr(self.service, "npu_is_ane", lambda: False)())
        except Exception:
            return False

    def npu_quant_marks(self) -> bool:
        """The Custom and Sigma quants carry their NPU marks: where the NPU is offered and it is the Hexagon one (the
        Apple Neural Engine requantises every weight, so no quant is marked there)."""
        return self.npu_offered() and not self.npu_is_ane()

    def backend_line(self, stem: Optional[str]) -> Optional[tuple]:
        """``(text, warning)`` of a model row: which backend runs the loaded model ("Runs on NPU · Hexagon v81",
        "Runs on NPU + GPU", "Runs on GPU", "Runs on CPU"), else the NPU fallback with its reason; None without
        either."""
        service = self.service
        if not stem:
            return None
        note = getattr(service, "npu_note", None)
        fallback = getattr(service, "npu_fallback", None)
        if callable(fallback) and fallback(stem):
            return (note(stem) if callable(note) else None) or f"NPU unavailable: {fallback(stem)['reason']}", True
        files = getattr(service, "npu_files_note", None)
        files = files(stem) if callable(files) else None
        if files:  # the NPU files download failed: "Try the NPU again" downloads once more at once
            return files, True
        if service.loaded_stem != stem or not self.npu_offered():
            return None
        engine = getattr(service, "engine", None)
        device = str(getattr(engine, "device", "") or "")
        if getattr(engine, "on_npu", False):
            return f"Runs on NPU · {device.split(':', 1)[-1].strip().split(' (')[0]}", False
        if getattr(engine, "split", None):
            return "Runs on NPU + GPU", False
        if getattr(engine, "on_gpu", False):
            return "Runs on GPU", False
        return "Runs on CPU", False

    def retry_npu(self, stem: str) -> bool:
        """"Try the NPU again": the model's NPU fallback goes; the next load tries the NPU."""
        done = bool(getattr(self.service, "retry_npu", lambda s: False)(stem))
        self.render()
        return done

    async def get_custom(self, row: dict) -> Optional[str]:
        """A quant chosen in the Custom menu: it joins the presets as an ordinary row and runs the one-tap flow.
        A row this tap added goes again when nothing came of it (the download question declined, the download
        cancelled); a failed or paused download keeps it, with its Retry or Resume."""
        _rows, index, added = presets.add_row(self.prefs, row)
        if index < 0:
            self.say(f"Keep it to {presets.MAX_PRESETS} presets: remove one to add this model")
            return None
        model = await self.get_preset(index)
        if model is None and added:
            stem = self.stem_of_preset(row)
            kept = self.preset_key(row) in self.errors or self.active_download(stem) is not None or \
                bool(stem and self.service.registry.resolve(stem))
            if not kept and presets.remove_row(self.prefs, row):
                self.render()
        self._render_gpu_swap()
        return model

    async def get_unsaved(self, row: dict) -> Optional[str]:
        """A quant to run without a preset row (the Hugging Face search when the presets list is full): the same
        download question, download, load and use as Add from Hugging Face without "Save as a preset"."""
        try:
            stem = await self.fetch(hf.HfRef(row["repo"], row.get("file") or None))
            if stem and await self.activate(stem):
                return f"local/{stem}"
        except _Failed as exc:
            self.say(str(exc))
        return None

    def other_models(self, preset_rows: Optional[list] = None) -> tuple:
        """What no preset row shows: ``([(stem, registry entry)], [(key, running or paused DownloadState)])``
        (user-added Hugging Face files, and their downloads)."""
        listed: set = set()
        for preset in self.presets() if preset_rows is None else preset_rows:
            stem = self.stem_of_preset(preset)
            if stem:
                listed.add(stem)
                if self.row_state(preset, stem)[0] in ("downloading", "paused"):  # the row shows its projector too
                    listed.add(self.service.registry.projector_key(stem))
        downloaded: list = []
        for stem, entry in sorted(self.service.registry.load().items(), key=lambda kv: kv[0].casefold()):
            if stem not in listed:
                downloaded.append((stem, entry))
                listed.add(stem)
        pending = [(stem, state) for stem, state in list(self.downloads.states.items())
                   if stem not in listed and (state.running or state.paused or self.failed_part(stem))]
        return downloaded, pending

    def failed_part(self, key: str) -> bool:
        """``key``'s download failed and left its part on the phone (Retry resumes it, Delete frees it)."""
        state = self.downloads.states.get(key)
        return bool(state is not None and state.error and not state.running
                    and os.path.exists(self.service.registry.file_path(key) + dl.PART_SUFFIX))

    async def get_preset_resume(self, index: int) -> Optional[str]:
        """Resume the preset's paused download, then load and use it (the Resume button)."""
        rows = self.presets()
        if not 0 <= index < len(rows):
            return None
        stem = self.stem_of_preset(rows[index])
        paused = self.active_download(stem)
        if paused is not None and await self.resume(paused.stem):
            return await self.get_preset(index)
        return None

    async def _use_other(self, stem: str) -> bool:
        """Load and use a downloaded model no preset names (a user-added Hugging Face file)."""
        try:
            return await self.activate(stem)
        except _Failed as exc:
            self.say(str(exc))
            return False

    def loading_state(self, stem: Optional[str]) -> Optional[tuple]:
        """``(text, fraction)`` while ``stem`` loads: from a tap here (``activate``) until the load ends, or while
        the service loads it for anything else (``service.loading_model``). The text is the NPU's own line while
        the NPU check, its files' download (fraction: the bytes; the retry line while it waits to try again) or
        its start runs, else "Loading…" (fraction None: an indeterminate bar). None when it is not loading. Reads
        state only."""
        if not stem:
            return None
        try:
            loading = getattr(self.service, "loading_model", lambda: None)()
        except Exception:
            loading = None
        if stem not in self.loading_stems and loading != stem:
            return None
        progress = self.npu_progress()
        if progress is not None:
            return progress["text"], progress["fraction"]
        return STATE_TEXT["loading"], None

    def row_state(self, preset: dict, stem: Optional[str]) -> tuple:
        """(state, status text) of a preset row: download | downloading | paused | use | in_use | loading | error |
        busy."""
        key = self.preset_key(preset)
        state = self.active_download(stem)
        current = str(self.current_model() if self.current_model else "") or ""
        if state is not None and state.running:
            return "downloading", _download_status(state)
        if stem and self.service.registry.resolve(stem):
            loading = self.loading_state(stem)
            if loading is not None:
                return "loading", loading[0]
            loaded = self.service.loaded_stem == stem
            if current.lower() == f"local/{stem}".lower():
                return "in_use", "Loaded · in use" if loaded else "In use · loads on the first request"
            return "use", "Loaded" if loaded else "On this device"
        if state is not None and state.paused:
            return "paused", _download_status(state)
        if key in self.errors:
            return "error", f"Failed: {self.errors[key]}"
        if key in self.busy:
            return "busy", "Looking up the model on Hugging Face…"
        size = presets.download_size(preset)
        return "download", f"Not downloaded · {dl.format_bytes(size)}" if size else "Not downloaded"

    # ---- Run on, GPU -----------------------------------------------------------------------------------

    def _gpu_backend(self) -> Optional[str]:
        return getattr(self.service, "gpu_backend", None)

    def run_mode_options(self) -> list:
        """The "Run on" modes this phone has (``service.run_mode_options``, in its order); [] hides the dropdown
        (only Auto and CPU only would exist). Reads saved state only."""
        try:
            return list(getattr(self.service, "run_mode_options", lambda: [])())
        except Exception:
            return []

    def _run_section(self, key_prefix: str = "local") -> list:
        """"Run on" (the existing dropdown, built like the NPU power mode; hidden without choices), one line on the
        chosen mode, the GPU layers slider (shown under CPU + GPU only), the GPU fallback line ("GPU unavailable: …
        — using CPU") and the Q4_0 hint. Shared by the Model manager's engine card and the Welcome page ("Run on
        this phone"); *key_prefix* keeps their control keys apart."""
        self.run_mode = ft.Dropdown(label="Run on", value=None, dense=True, key=f"{key_prefix}-run-mode",
                                    options=[], visible=False, on_select=lambda e: self.save_run_mode())
        self.run_mode_note = _small("", key=f"{key_prefix}-run-mode-note", visible=False)
        self.gpu_layers_label = _small("")
        self.gpu_layers_slider = ft.Slider(min=0, max=1, divisions=1, value=0,
                                           key=f"{key_prefix}-gpu-layers", disabled=True,
                                           on_change=self._gpu_layers_changed,
                                           on_change_end=lambda e: self.save_gpu_layers())
        self.gpu_layers_note = _small("")
        self.gpu_layers_box = ft.Column([
            self.gpu_layers_label, self.gpu_layers_slider, self.gpu_layers_note],
            spacing=0, tight=True, visible=False, key=f"{key_prefix}-gpu-layers-box")
        self._gpu_limits_state = None
        self.gpu_status = ft.Text("", color=semantic("warning"), visible=False, key=f"{key_prefix}-gpu-status",
                                  theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True)
        # the current model is a K-quant the Adreno kernels run slowly: one tap opens its size's Custom menu
        self.gpu_swap_text = _small("", key=f"{key_prefix}-gpu-swap-text")
        self.gpu_swap_button = ft.TextButton(content="", icon=ft.Icons.SWAP_HORIZ, key=f"{key_prefix}-gpu-swap-button",
                                             on_click=lambda e: self.open_gpu_swap(tapped_page(e)))
        self.gpu_swap_box = ft.Column([self.gpu_swap_text, self.gpu_swap_button], spacing=0, tight=True,
                                      key=f"{key_prefix}-gpu-swap")
        self._render_run_mode(push=False)
        self._render_gpu_swap(push=False)
        return [self.run_mode, self.run_mode_note, self.gpu_layers_box, self.gpu_status, self.gpu_swap_box]

    def _render_run_mode(self, push: bool = True) -> None:
        """Re-read the dropdown's choices and value (the NPU check answering adds the NPU ones and changes what
        Auto names), its line and the slider's visibility. Reads saved state only."""
        dropdown = getattr(self, "run_mode", None)
        if dropdown is None:
            return
        service = self.service
        modes = self.run_mode_options()
        choices = [(mode, service.run_mode_label(mode)) for mode in modes]
        if choices != [(option.key, option.text) for option in dropdown.options]:
            dropdown.options = [ft.DropdownOption(key=mode, text=text) for mode, text in choices]
        shown = service.run_mode_shown() if modes else None
        dropdown.value = shown
        dropdown.visible = bool(modes)
        note = service.run_mode_note(shown) if modes else None
        self.run_mode_note.value = platform_caps.desktop_words(note or "")
        self.run_mode_note.visible = bool(note)
        self._refresh_gpu_limits()
        if push:
            _push(dropdown, self.run_mode_note)

    def save_run_mode(self) -> str:
        """The dropdown's choice: saved at once (the service refuses a mode this phone does not have). No native work
        here and no snackbar: the next request loads the model that way."""
        value = str(self.service.save_run_mode(self.run_mode.value))
        self._render_run_mode(push=False)
        self._render_gpu_swap(push=False)
        _push(self.run_mode, self.run_mode_note, self.gpu_layers_box, self.gpu_swap_box)
        return value

    def _npu_section(self, key_prefix: str = "local") -> list:
        """The power mode and the NPU status line: shown where the phone's NPU is offered, and with a progress bar
        while its check, its files' download or its start runs (``render_npu`` follows them; nothing here waits for
        them). The NPU modes themselves are options of "Run on" (``_run_section``)."""
        from glossarion_mobile.services.local_llm import engine as eng

        service = self.service
        self.npu_power = ft.Dropdown(label="NPU power mode", value=getattr(service, "npu_power", lambda: eng.NPU_DEFAULT_POWER)(),
                                     dense=True, key=f"{key_prefix}-npu-power",
                                     options=[ft.DropdownOption(key=mode, text=mode.replace("_", " "))
                                              for mode in eng.NPU_POWER_MODES],
                                     on_select=lambda e: self.save_npu_power())
        self.npu_power_note = _small("", key=f"{key_prefix}-npu-power-note")
        self.npu_status = ft.Text("", color=semantic("warning"), visible=False, key=f"{key_prefix}-npu-status",
                                  theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True)
        self.npu_bar = ft.ProgressBar(value=None, bar_height=3, border_radius=2, visible=False,
                                      key=f"{key_prefix}-npu-progress")
        self.npu_line = _small("", visible=False, key=f"{key_prefix}-npu-line", selectable=True)
        # iOS (Apple Neural Engine): which models the NPU takes, instead of the power mode it does not have
        self.npu_size_note = _small(NPU_SIZE_NOTE_ANE, visible=False, key=f"{key_prefix}-npu-size-note")
        self.npu_settings = [self.npu_power, self.npu_power_note]
        self.npu_section_note = _small(NPU_SECTION_TEXT, key=f"{key_prefix}-npu-note")
        # iOS: the NPU copies of models iOS keeps (the app cannot remove them: a line, no button)
        self.npu_copies_line = _small("", visible=False, key=f"{key_prefix}-npu-copies", selectable=True)
        self.npu_box = ft.Column([
            self.npu_section_note,
            self.npu_bar, self.npu_line,
            *self.npu_settings, self.npu_size_note, self.npu_copies_line, self.npu_status,
        ], spacing=4, tight=True, visible=False, key=f"{key_prefix}-npu-box")
        self.render_npu(push=False)
        return [self.npu_box]

    def npu_progress(self) -> Optional[dict]:
        """The service's ``npu_progress`` (``{"phase", "text", "fraction"}`` while the NPU check, its files' download
        or its start runs), None otherwise or without one. Reads state only: never waits for the NPU."""
        try:
            return getattr(self.service, "npu_progress", lambda: None)()
        except Exception:
            return None

    def npu_progress_row(self, key_prefix: str) -> Optional[ft.Control]:
        """A thin bar over one short line while the NPU check, its files' download or its start runs (the Welcome
        page and the model picker), else None."""
        progress = self.npu_progress()
        if progress is None:
            return None
        return ft.Column([ft.ProgressBar(value=progress["fraction"], bar_height=3, border_radius=2,
                                         key=f"{key_prefix}-npu-progress"),
                          _small(progress["text"], key=f"{key_prefix}-npu-line")],
                         spacing=2, tight=True, key=f"{key_prefix}-npu-busy")

    def render_npu(self, snap: Any = None, push: bool = True) -> None:
        box = getattr(self, "npu_box", None)
        if box is None:
            return
        service = self.service
        offered = self.npu_offered()
        progress = self.npu_progress()
        ane = self.npu_is_ane()
        # iOS: the copies stay on the phone (and their line on the card) when the NPU is no longer offered
        copies = getattr(service, "npu_copies_line", lambda: None)() if ane else None
        box.visible = offered or progress is not None or bool(copies)
        for control in self.npu_settings:
            # the Apple Neural Engine has no power mode
            control.visible = offered and not (ane and (control is self.npu_power or control is self.npu_power_note))
        self.npu_section_note.value = NPU_SECTION_TEXT_ANE if ane else NPU_SECTION_TEXT
        self.npu_section_note.visible = offered or progress is not None
        self.npu_size_note.visible = offered and ane
        self.npu_copies_line.value = copies or ""
        self.npu_copies_line.visible = bool(copies)
        self.npu_bar.visible = progress is not None
        self.npu_bar.value = progress["fraction"] if progress is not None else None
        line = progress["text"] if progress is not None else (
            getattr(service, "npu_status_line", lambda: None)() if offered else None)
        self.npu_line.value = line or ""
        self.npu_line.visible = bool(line)
        error = bool(progress is None and getattr(service, "npu_download_error", None))
        self.npu_line.color = semantic("warning") if error else None
        note = getattr(snap, "npu_note", None) if snap is not None else getattr(service, "npu_note", lambda: None)()
        self.npu_status.value = note or ""
        self.npu_status.visible = bool(note) and offered
        pending = bool(getattr(service, "npu_power_pending", lambda: False)())
        self.npu_power_note.value = ("Applies after restarting Glossarion." if pending else
                                     "Burst is the fastest and may slow down when the phone gets hot.")
        if push:
            _push(box)

    def save_npu_power(self) -> str:
        value = str(self.service.save_npu_power(self.npu_power.value))
        self.npu_power.value = value
        self.render_npu()
        return value

    def _refresh_gpu_limits(self) -> None:
        if not hasattr(self, "gpu_layers_slider"):
            return
        stem = self.selected_stem()
        total = self.service.gpu_layer_limit(stem)
        layers = self.service.gpu_layers(stem)
        # the slider is CPU + GPU's alone: shown only while the selected model runs that way ("Run on", or its preset
        # row's Backend "GPU")
        shown = bool(self.run_mode_options()) and bool(
            getattr(self.service, "gpu_layers_apply", lambda stem=None: False)(stem))
        state = (stem, total, layers, shown)
        if state == self._gpu_limits_state:
            return
        self._gpu_limits_state = state
        self._gpu_total = total
        self.gpu_layers_box.visible = shown
        self.gpu_layers_slider.max = total or 1
        self.gpu_layers_slider.divisions = total or 1
        self.gpu_layers_slider.value = (total if layers == -1 else min(layers, total)) if total else 0
        self.gpu_layers_slider.disabled = not total
        self.gpu_layers_note.value = (
            "Includes the output layer. 0 uses CPU; the far right offloads all layers. "
            "Lower this if the phone feels sluggish. Changes apply to the next model load."
            if total else "Select a downloaded model to detect its GPU layer limit.")
        self._gpu_layers_changed()
        _push(self.gpu_layers_box)

    def _gpu_layers_changed(self, e: Any = None) -> None:
        value = int(round(float(self.gpu_layers_slider.value or 0)))
        total = self._gpu_total
        self.gpu_layers_label.value = f"GPU layers: {value} / {total}" if total else "GPU layers: not detected"
        color = usage_color(value, total) if total else None
        self.gpu_layers_slider.active_color = color
        self.gpu_layers_slider.thumb_color = color
        self.gpu_layers_label.color = color or ft.Colors.ON_SURFACE_VARIANT
        _push(self.gpu_layers_label, self.gpu_layers_slider)

    def save_gpu_layers(self) -> int:
        if not self._gpu_total:
            return self.service.gpu_layers(self.selected_stem())
        value = max(0, min(self._gpu_total, int(round(float(self.gpu_layers_slider.value or 0)))))
        saved = self.service.save_gpu_layers(-1 if value == self._gpu_total else value, self.selected_stem())
        self._refresh_gpu_limits()
        return saved

    def gpu_swap(self) -> Optional[tuple]:
        """Android GPU in use (the current ``local/`` model's run mode, "Run on" or its preset row's Backend, puts
        layers on it) and that model is not a Q4_0 file while its repository is in the Custom table (each has a Q4_0
        file): ``(stem, label, quant, family, size)``, else None. The model still runs (on the GPU, maybe slower than
        the CPU); only a failure falls back to the CPU."""
        if self._gpu_backend() != "OpenCL":
            return None
        model = str(self.current_model() if self.current_model is not None else "") or ""
        if not model.lower().startswith("local/"):
            return None
        stem = model[len("local/"):]
        if not self.service.use_gpu(stem):
            return None
        entry = self.service.registry.load().get(stem) or {}
        file = entry.get("file")
        if not file or presets.is_gpu_quant(file):
            return None
        custom = presets.custom_size_for(entry.get("repo"))
        if custom is None:
            return None
        label = str((self.service.preset_for(stem) or {}).get("name") or stem)
        return (stem, label, presets.file_quant(file) or "not Q4_0", *custom)

    def _render_gpu_swap(self, push: bool = True) -> None:
        box = getattr(self, "gpu_swap_box", None)
        if box is None:
            return
        swap = self.gpu_swap()
        box.visible = swap is not None
        if swap is not None:
            _stem, label, quant, _family, size = swap
            self.gpu_swap_text.value = (f"{label} is {quant}, which can be slow on this GPU: its fast kernels "
                                        "are for Q4_0.")
            self.gpu_swap_button.content = f"Choose Q4_0 · {size['name']}"
        if push:
            _push(box)

    def open_gpu_swap(self, page: Any = None) -> Optional[CustomModelSheet]:
        """The hint's tap: the Custom menu at the model's family and size, Q4_0 highlighted. The current model
        keeps working until another one is in use."""
        swap = self.gpu_swap()
        if swap is None:
            return None
        return self.open_custom(swap[3]["id"], size=swap[4], highlight_gpu=True, page=page)


class LocalModelsPanel(OnDeviceFlow):
    """The On-device tab. ``build()`` returns its control; nothing runs until ``did_show()``."""

    #: the Settings context of the shared config tiles (None: the app's, ``sheet_env().ctx``)
    settings_ctx: Any = None
    #: the progress row of a download this panel starts may be off-screen: an Add from Hugging Face download
    #: lands in Other downloads below the card, a Custom pick appends a preset row. ``_reveal_wanted`` is set
    #: for the length of such a tap's flow, ``_reveal`` names the stem ``fetch`` started, and the first render
    #: that shows its row scrolls the page to it, once (later progress ticks never scroll; owner 2026-11-18:
    #: "Download doesn't scroll to the bottom"). A Download / Retry tapped on a preset row needs none: its
    #: progress shows in the row that was just tapped.
    _reveal_wanted: bool = False
    _reveal: Optional[str] = None
    #: download stem (model or projector) -> scroll anchor key of the row showing its progress (last render)
    _anchors: Optional[dict] = None
    _hf_focused: bool = False
    _delete_notes: Optional[dict] = None
    #: the "Also remove the preset" checkbox of the last Delete confirmation (None: not offered)
    delete_dialog_option: Any = None

    # ---- build ------------------------------------------------------------------------------------

    def build(self) -> ft.Control:
        available, reason = self.service.engine_status()
        self.engine_state = ft.Text("Not loaded", weight=ft.FontWeight.W_600, key="local-engine-state",
                                    selectable=True)
        self.engine_detail = _small("", key="local-engine-detail", selectable=True, visible=False)
        self.unavailable_text = ft.Text(reason or "", color=ft.Colors.ERROR, visible=not available,
                                        theme_style=ft.TextThemeStyle.BODY_SMALL, key="local-engine-unavailable",
                                        selectable=True)
        self.unload_button = ft.TextButton(content="Unload", icon=ft.Icons.EJECT, key="local-unload",
                                           on_click=lambda e: self.spawn(self.unload()))
        settings = self.service.settings()
        self.context = ContextControl(self.current_context(), self.save_context, ram_level=self.context_ram_level)
        self.ctx_field = self.context.field
        self.threads_field = ft.TextField(value=str(settings["n_threads"] or ""), label="Threads", hint_text="auto",
                                          dense=True, expand=True, keyboard_type=ft.KeyboardType.NUMBER,
                                          key="local-threads", on_change=self._threads_changed)
        self._threads_changed()
        self.settings_error = ft.Text("", color=ft.Colors.ERROR, visible=False, theme_style=ft.TextThemeStyle.BODY_SMALL)
        self.parallel_switch = toggle(label="Allow parallel requests", value=self.service.parallel_requests(),
                                      key="local-parallel-requests",
                                      on_change=lambda e: self.service.save_parallel_requests(self.parallel_switch.value))
        engine_card = SectionCard(title="🧠 On-device engine", key="local-engine", children=[
            _small("Models run inside Glossarion with llama.cpp: no server, no account. They show up as "
                   "local/<name> for chat, translation and glossaries."),
            self.unavailable_text,
            ft.Row([ft.Container(content=self.engine_state, expand=True), self.unload_button],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=4),
            self.engine_detail,
            self.context.control,
            _small("The default context is 24,576 tokens. Saved lower values and per-model limits are kept. "
                   "The output budget starts at half the context and can be changed.", key="local-ctx-note"),
            ft.Row([self.threads_field,
                    ft.TextButton(content="Save", key="local-settings-save", on_click=lambda e: self.save_settings())],
                   spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.settings_error,
            *self._run_section(),
            *self._npu_section(),
            self.parallel_switch,
            _small("Off by default. When enabled, up to two requests can run at once, using extra memory. "
                   "Batch and extraction-worker settings control how many requests a job submits. "
                   "Turning this off lets current answers finish before returning to one request at a time."),
            *self._sampling_section(),
        ])
        self.preset_column = ft.Column([], spacing=6, tight=True, key="local-presets")
        self.add_preset_button = ft.TextButton(content="Add preset", icon=ft.Icons.ADD, key="local-add-preset",
                                               on_click=lambda e: self.open_editor(None))
        presets_card = SectionCard(title="Models", key="local-presets-card", trailing=self.add_preset_button,
                                   subtitle="One tap downloads a model from Hugging Face and uses it.", children=[
            self.preset_column,
            ft.Row([ft.TextButton(content="Restore defaults", icon=ft.Icons.RESTART_ALT, key="local-restore",
                                  on_click=lambda e: self.confirm_restore())], wrap=True, spacing=6),
        ])
        self.hf_field = ft.TextField(label="Hugging Face model or link", hint_text=HF_HINT, dense=True,
                                     key="local-download-field", border_radius=tokens.RADII["field"],
                                     on_submit=lambda e: self.spawn(self.download_typed()),
                                     on_focus=lambda e: self._hf_focus(True), on_blur=lambda e: self._hf_focus(False))
        self.save_as_preset = ft.Checkbox(label="Save as a preset", value=True, key="local-save-preset")
        self.hf_status = _small("", visible=False, key="local-hf-status", selectable=True)
        hf_card = SectionCard(title="Add from Hugging Face", key="local-hf", children=[
            ft.FilledButton(content="Search Hugging Face…", icon=ft.Icons.SEARCH, key="local-hf-search",
                            on_click=lambda e: self.search_hf(tapped_page(e))),
            self.hf_field,
            ft.Row([ft.FilledTonalButton(content="Download", icon=ft.Icons.DOWNLOAD, key="local-download-button",
                                         on_click=lambda e: self.spawn(self.download_typed())),
                    self.save_as_preset], wrap=True, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.hf_status,
        ])
        self.other_column = ft.Column([], spacing=6, tight=True, key="local-other")
        self.other_card = SectionCard(title="Other downloads", key="local-downloaded",
                                      subtitle="Models no preset names, and paused downloads", children=[self.other_column])
        # every card built (not on demand): scroll_to(scroll_key=) only reaches built rows, and Other downloads
        # sits below the fold when a download starts from Add from Hugging Face
        self.control = ft.ListView(controls=[engine_card, presets_card, hf_card, self.other_card], expand=True,
                                   spacing=tokens.SPACING["sm"], key="local-panel", build_controls_on_demand=False,
                                   padding=ft.Padding.symmetric(horizontal=tokens.SPACING["md"],
                                                                vertical=tokens.SPACING["sm"]))
        self._subscribe()
        self.render_engine(self.service.snapshot(), push=False)
        self.render(push=False)
        return self.control

    def _subscribe(self) -> None:
        if not self._unsubs:
            self._unsubs = [self.downloads.subscribe(self._on_download), self.service.subscribe(self._on_engine)]

    def did_show(self) -> None:
        self._subscribe()
        self.downloads.scan()
        self.render()
        self.render_engine(self.service.snapshot())

    def dispose(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs = []
        self._drop_kaomoji_observer()

    def _drop_kaomoji_observer(self) -> None:
        unsub, self._kaomoji_unsub = getattr(self, "_kaomoji_unsub", None), None
        if callable(unsub):
            unsub()

    # ---- engine card --------------------------------------------------------------------------------

    def _on_engine(self, snap: Any) -> None:
        if self.control is None:
            return
        self.render_engine(snap)
        self.render()

    def render_engine(self, snap: Any, push: bool = True) -> None:
        if self.control is None:
            return
        text = STATE_TEXT.get(snap.state, snap.state)
        if snap.model and snap.state != "idle":
            text = f"{text} · {snap.model}"
            if getattr(snap, "vision", False):
                text += " · reads images"
            if snap.state == "loading" and getattr(snap, "phase", None):
                text += f" · {snap.phase}"  # "Getting NPU files · 12 / 26 MB" / "Starting the NPU…" before the model
        if snap.queue:
            text += f" · {snap.queue} waiting"
        self.engine_state.value = text
        self.engine_state.color = semantic("success") if snap.state in ("ready", "generating") else None
        details = []
        if snap.load_seconds is not None and snap.model:
            details.append(f"Loaded in {snap.load_seconds:.1f} s")
        device = getattr(snap, "device", None)
        if device and snap.model and snap.state != "idle":
            details.append(f"Runs on {device}")
        if snap.system_info:
            details.append(snap.system_info)
        if snap.error:
            details.append(snap.error)
        self.engine_detail.value = "\n".join(details)
        self.engine_detail.visible = bool(details)
        self.unload_button.disabled = snap.state not in ("ready",)
        self.unavailable_text.visible = not snap.available
        self.unavailable_text.value = snap.unavailable_reason or ""
        note = getattr(snap, "gpu_note", None)
        self.gpu_status.value = note or ""
        self.gpu_status.visible = bool(note)
        self._render_gpu_swap(push=False)  # a model was loaded / switched
        self.render_npu(snap, push=push)  # the NPU check may have finished since the card was built
        self._render_run_mode(push=push)  # ... and added the NPU modes to "Run on" (also the slider)
        self._threads_changed()
        normal = self.service.uses_normal_settings(self.selected_stem())
        if getattr(self, "_sampling_profile", None) != normal:
            values = self.service.sampling(self.selected_stem())
            for key, field in self.sampling_fields.items():
                field.value = f"{values[key]:g}"
            self._sampling_profile = normal
        for field in self.sampling_fields.values():
            field.disabled = False
        self.sampling_actions.disabled = False
        self.sampling_reset.content = "Model defaults" if normal else "Qwen defaults"
        self.sampling_note.value = ("Sigma Q8_0 starts with the engine's normal sampling defaults, without Qwen's "
                                    "penalties or DRY. These values are editable and saved separately. Temperature "
                                    "uses your normal translation settings. Script blocking and truncation start off." if normal
                                   else self._small_model_sampling_note)
        self.block_cjk_switch.disabled = False
        self.block_cjk_switch.value = self.service.block_cjk(self.selected_stem())
        self.forced_truncation_switch.value = self.service.forced_truncation(self.selected_stem())
        self.mark_glossary_complete_switch.value = self.service.mark_glossary_complete(self.selected_stem())
        if push:
            _push(*self.sampling_fields.values(), self.sampling_actions, self.sampling_note,
                  self.block_cjk_switch, self.forced_truncation_switch, self.mark_glossary_complete_switch)
            _push(self.engine_state, self.engine_detail, self.unload_button, self.unavailable_text, self.gpu_status,
                  self.gpu_swap_box)

    def context_changed(self, stem: Optional[str]) -> None:
        if getattr(self, "context", None) is not None:
            self.context.set_value(self.service.context_for(stem) if stem else self.current_context())

    def save_context(self, tokens: int) -> Optional[str]:
        """The Context slider or field: saved at once; a loaded model reloads with it on its next request."""
        _values, error = self.service.save_context(tokens)
        self.settings_error.value = error or ""
        self.settings_error.visible = bool(error)
        _push(self.settings_error)
        return error

    def _sampling_section(self) -> list:
        """On-device sampling (Qwen's recommendation by default): replaces the global Temperature and
        anti-duplicate values for on-device models only."""
        from glossarion_mobile.services.local_llm.service import SAMPLING_LABELS

        values = self.service.sampling(self.selected_stem())
        self.sampling_fields = {
            key: ft.TextField(value=f"{values[key]:g}", label=label, dense=True, width=118,
                              keyboard_type=ft.KeyboardType.NUMBER, key=f"local-sampling-{key}")
            for key, label in SAMPLING_LABELS.items()
        }
        self.sampling_error = ft.Text("", color=ft.Colors.ERROR, visible=False,
                                      theme_style=ft.TextThemeStyle.BODY_SMALL)
        self.forced_truncation_switch = toggle(value=self.service.forced_truncation(self.selected_stem()), key="local-forced-truncation",
                                                  on_change=lambda e: self.save_forced_truncation())
        self.forced_truncation_seconds = ft.TextField(value=str(self.service.forced_truncation_seconds()), dense=True,
                                                      label="Seconds", width=118, key="local-forced-truncation-seconds",
                                                      keyboard_type=ft.KeyboardType.NUMBER,
                                                      on_blur=lambda e: self.save_forced_truncation(),
                                                      on_submit=lambda e: self.save_forced_truncation())
        self.mark_glossary_complete_switch = toggle(
            value=self.service.mark_glossary_complete(self.selected_stem()), key="local-mark-glossary-complete",
            on_change=lambda e: self.service.save_mark_glossary_complete(
                self.mark_glossary_complete_switch.value, stem=self.selected_stem()))
        self.block_cjk_switch = toggle(value=self.service.block_cjk(self.selected_stem()),
                                          key="local-block-cjk", on_change=lambda e: self.save_block_cjk())
        self._small_model_sampling_note = ("Qwen's recommended values and the DRY sampler reduce repetition loops. "
                                          "These replace the anti-duplicate settings for small on-device models.")
        self.sampling_note = _small(self._small_model_sampling_note)
        self.sampling_reset = ft.TextButton(content="Model defaults", key="local-sampling-reset",
                                             on_click=lambda e: self.reset_sampling())
        self.sampling_actions = ft.Row([
            ft.TextButton(content="Save", key="local-sampling-save", on_click=lambda e: self.save_sampling()),
            self.sampling_reset], spacing=4)
        return [
            ft.Text("Sampling (on-device models only)", weight=ft.FontWeight.W_600, key="local-sampling-title"),
            self.sampling_note,
            ft.Row(list(self.sampling_fields.values()), wrap=True, spacing=8, run_spacing=8, key="local-sampling"),
            self.sampling_actions,
            self.sampling_error,
            switch_row(self.forced_truncation_switch, "Forced Truncation"),
            self.forced_truncation_seconds,
            _small("When the model keeps repeating the same text for this many seconds, the answer stops and the "
                   "chapter is marked truncated, so the run moves on. Text the source itself repeats is left alone."),
            switch_row(self.mark_glossary_complete_switch, "Mark glossary forced truncation as complete"),
            _small("A glossary request stopped this way counts as finished, with the entries it has."),
            switch_row(self.block_cjk_switch, "Block other scripts in translations (adaptive)"),
            _small("Stops small models from slipping into another writing system (Chinese, Japanese, Korean, "
                   "Hindi, Thai, Arabic, Cyrillic ...) while translating: only the target language's own "
                   "script, Latin letters, numbers and punctuation can be written. Glossary requests and the "
                   "single-pass auto glossary are never blocked.", key="local-block-cjk-note"),
            *self._kaomoji_rows(),
        ]

    def _kaomoji_rows(self) -> list:
        """"Allow emoticons and symbols from other scripts (kaomoji)" and "Whitelist source text": the Settings tiles of the shared config
        keys (``KAOMOJI_KEY``, ``WHITELIST_SOURCE_KEY``; also Settings › Anti-Duplicate Parameters › Logit Bias and the desktop), so
        both places edit one value. Nothing without the Settings context (a screen built in a test)."""
        self.kaomoji_tile = self.whitelist_tile = None
        ctx = self.settings_ctx
        if ctx is None:
            from glossarion_mobile.ui.sheets.model_sheet import sheet_env

            ctx = sheet_env().ctx
        if ctx is None:
            return []
        rows: list = []
        observers: list = []
        observe = getattr(ctx.store, "observe", None)
        for key, attribute in ((KAOMOJI_KEY, "kaomoji_tile"), (WHITELIST_SOURCE_KEY, "whitelist_tile")):
            try:
                spec = ctx.schema.spec(key)
                if spec is None:
                    continue
                from glossarion_mobile.ui.settings.tiles import make_tile

                # The on-device engine has its own script-ban switch.
                tile = make_tile(spec, ctx, include_dependencies=False)
            except Exception:
                log.exception("building the %s tile failed", key)
                continue
            setattr(self, attribute, tile)
            rows.append(tile.control)
            if callable(observe):  # changed in Settings: the tile here follows
                observers.append(observe(key, lambda _key, _value, t=tile: t.refresh()))
        if observers:
            # kept apart from ``_unsubs``: did_show subscribes to downloads / the engine only while that list
            # is empty, so a build-time entry there left the On-device tab without progress updates
            self._drop_kaomoji_observer()  # a rebuilt section replaces its tiles
            self._kaomoji_unsub = lambda: [unsub() for unsub in observers if callable(unsub)]
        return rows

    def save_forced_truncation(self) -> tuple:
        enabled, seconds = self.service.save_forced_truncation(self.forced_truncation_switch.value,
                                                               self.forced_truncation_seconds.value, stem=self.selected_stem())
        self.forced_truncation_seconds.value = str(seconds)
        return enabled, seconds

    def save_block_cjk(self) -> bool:
        value = self.service.save_block_cjk(self.block_cjk_switch.value, stem=self.selected_stem())
        return value

    def save_sampling(self) -> Optional[str]:
        values, error = self.service.save_sampling({k: f.value for k, f in self.sampling_fields.items()},
                                                  stem=self.selected_stem())
        self.sampling_error.value = error or ""
        self.sampling_error.visible = bool(error)
        _push(self.sampling_error)
        if not error:
            for key, field in self.sampling_fields.items():
                field.value = f"{values[key]:g}"
            _push(*self.sampling_fields.values())
        return error

    def reset_sampling(self) -> Optional[str]:
        for field in self.sampling_fields.values():
            field.value = ""
        return self.save_sampling()

    def _threads_changed(self, e: Any = None) -> None:
        from glossarion_mobile.services.local_llm.engine import default_threads
        field = self.threads_field
        total = self.service.thread_limit()
        field.label = f"Threads (1-{total})"
        field.hint_text = f"Auto: {default_threads()}"
        field.helper_text = f"{total} CPU cores available; blank = auto"
        try:
            used = int(str(field.value or "").strip() or "0") or default_threads()
        except ValueError:
            used = 0
        color = usage_color(used, total)
        field.border_color = field.focused_border_color = field.color = color
        _push(field)

    def save_settings(self) -> Optional[str]:
        values, error = self.service.save_settings(self.ctx_field.value, self.threads_field.value)
        self.settings_error.value = error or ""
        self.settings_error.visible = bool(error)
        _push(self.settings_error)
        return error

    async def unload(self) -> bool:
        done = await self.service._io(lambda: self.service.unload())
        if not done:
            self.say("The model is busy; it unloads when the answer is done")
        return bool(done)

    # ---- downloads ----------------------------------------------------------------------------------

    def _on_download(self, state: dl.DownloadState) -> None:
        if self.control is None:
            return
        self.render()

    def _hf_focus(self, focused: bool) -> None:
        self._hf_focused = focused

    def _start_reveal(self) -> None:
        self._reveal_wanted, self._reveal = True, None

    def _end_reveal(self) -> None:
        self._reveal_wanted, self._reveal = False, None

    def download_starting(self, stem: str) -> None:
        if self._reveal_wanted:
            self._reveal = stem

    async def _scroll_to_progress(self, key: str) -> None:
        """Bring the row of anchor ``key`` into view, once the client has built it."""
        await asyncio.sleep(REVEAL_SETTLE)
        if self.control is None:
            return
        try:
            await self.control.scroll_to(scroll_key=ft.ScrollKey(key), duration=REVEAL_MS)
        except Exception as exc:  # not mounted (tests) / client gone
            log.debug("scroll_to(%s) failed: %s", key, exc)

    async def get_custom(self, row: dict) -> Optional[str]:
        """A Custom pick: its preset row is appended to the list, maybe below the fold; the page scrolls to
        its progress once the download starts."""
        self._start_reveal()
        try:
            return await super().get_custom(row)
        finally:
            self._end_reveal()

    def search_hf(self, page: Any = None) -> Any:
        """"Search Hugging Face…": the search sheet, searching for the field's words when they are not a
        repository or link (those still go through Download)."""
        text = (self.hf_field.value or "").strip()
        try:
            hf.parse_ref(text)
            text = ""
        except hf.HfError:
            pass
        return self.open_hf_search(page=page, query=text)

    async def download_typed(self) -> Optional[str]:
        if self._hf_focused:  # the progress row must not end up behind the keyboard
            dismiss_keyboard()
            self._hf_focused = False
        self._start_reveal()
        try:
            return await self._download_typed()
        finally:
            self._end_reveal()

    async def _download_typed(self) -> Optional[str]:
        text = (self.hf_field.value or "").strip()
        try:
            ref = hf.parse_ref(text)
        except hf.HfError as exc:
            self.hf_field.error = str(exc)
            _push(self.hf_field)
            return None
        self.hf_field.error = None
        self._status("Looking up the model on Hugging Face…")
        try:
            stem = await self.fetch(ref, choose=True)
        except _Failed as exc:
            self._status(str(exc), error=True)
            return None
        if not stem:
            self._status("")
            return None
        entry = self.service.registry.load().get(stem) or {}
        if self.save_as_preset.value:
            rows = self.presets()
            if not any(r.get("repo", "").casefold() == ref.repo.casefold() and r.get("file") == entry.get("file")
                       for r in rows) and len(rows) < presets.MAX_PRESETS:
                name = stem
                taken = {str(r.get("name", "")).casefold() for r in rows}
                number = 2
                while name.casefold() in taken:
                    name = f"{stem} {number}"
                    number += 1
                rows.append({"name": name[:60], "repo": ref.repo, "file": entry.get("file", ""), "quant": "",
                             "note": f"{ref.repo}", "n_ctx": 0, "size": entry.get("size"), "sha256": entry.get("sha256")})
                presets.save_presets(self.prefs, rows)
        self._status(f"Downloaded local/{stem} ✓")
        try:
            await self.activate(stem)
        except _Failed as exc:
            self._status(str(exc), error=True)
        self.render()
        return stem

    def _status(self, text: str, *, error: bool = False) -> None:
        self.hf_status.value = text
        self.hf_status.visible = bool(text)
        self.hf_status.color = ft.Colors.ERROR if error else ft.Colors.ON_SURFACE_VARIANT
        _push(self.hf_status, self.hf_field)

    # ---- delete -------------------------------------------------------------------------------------

    @property
    def delete_notes(self) -> dict:
        """stem -> why its Delete was refused (shown under its row while that reason holds)."""
        if self._delete_notes is None:
            self._delete_notes = {}
        return self._delete_notes

    def deletable(self, key: Optional[str]) -> bool:
        """Something of ``key`` is on the phone and no download of it is running (Cancel stops that one)."""
        if not key or self.downloads.running(key):
            return False
        registry = self.service.registry
        if key.endswith(dl.PROJECTOR_SUFFIX):
            return os.path.exists(registry.file_path(key) + dl.PART_SUFFIX)
        if self.downloads.running(registry.projector_key(key)):
            return False
        return bool(registry.resolve(key) or registry.disk_bytes(key))

    def _refused(self, stem: str) -> bool:
        reason = self.service.delete_blocker(_owner(stem))
        if reason:
            self.delete_notes[_owner(stem)] = reason
            self.render()
            return True
        return False

    def delete_file(self, stem: str, preset: Optional[dict] = None) -> bool:
        """Delete ``stem`` (a model: ``service.delete``; a projector's download key: its unfinished part) and,
        with ``preset``, that preset row too. Refused with the reason under the row (``delete_notes``)."""
        if self._refused(stem):
            return False
        if stem.endswith(dl.PROJECTOR_SUFFIX):
            removed = self.downloads.cancel(stem)
        else:
            removed = self.service.delete(stem)
            if self.deletable(stem):  # the unload did not get the engine
                self.delete_notes[stem] = f"local/{stem} is busy: delete it when the current answer is done"
                self.render()
                return False
            for row in self.presets():
                if self.stem_of_preset(row) == stem or self.preset_stems.get(self.preset_key(row)) == stem:
                    self.errors.pop(self.preset_key(row), None)
                    self.preset_stems.pop(self.preset_key(row), None)
        self.delete_notes.pop(_owner(stem), None)
        if preset is not None:
            presets.remove_row(self.prefs, preset)
        self.render()
        self._render_gpu_swap()
        return bool(removed)

    def confirm_delete(self, stem: str, index: Optional[int] = None) -> Optional[ConfirmDialog]:
        """The one confirmation of a Delete: the model (its preset's name when ``index`` names the row), the
        space freed and what goes; a row that is not one of the defaults may remove its preset as well. None
        (no dialog) when the delete is refused: the reason shows under the row."""
        if self._refused(stem):
            return None
        if self.delete_notes.pop(_owner(stem), None):  # an earlier refusal's reason is gone
            self.render()
        registry = self.service.registry
        rows = self.presets()
        preset = rows[index] if index is not None and 0 <= index < len(rows) else None
        if stem.endswith(dl.PROJECTOR_SUFFIX):
            part = registry.file_path(stem) + dl.PART_SUFFIX
            freed = os.path.getsize(part) if os.path.exists(part) else 0
            label, items = f"the image support of local/{_owner(stem)}", ["Unfinished image support download"]
        else:
            freed = registry.disk_bytes(stem)
            label = f"{preset['name']} (local/{stem})" if preset else f"local/{stem}"
            items = [text for key, text in ((stem, "Model file"), (registry.projector_key(stem), "Image support"))
                     if os.path.exists(registry.file_path(key))]
            items += [f"Unfinished {text.lower()} download" for key, text in
                      ((stem, "Model"), (registry.projector_key(stem), "Image support"))
                      if os.path.exists(registry.file_path(key) + dl.PART_SUFFIX)]
        also = None
        if preset is not None and not _is_default_preset(preset):
            also = ft.Checkbox(label=f"Also remove the preset “{preset['name']}”", value=False, key="local-delete-preset")
        dialog = ConfirmDialog(title="Delete model", body=f"Delete {label} from {platform_caps.this_device()}? This frees "
                                                          f"{dl.format_bytes(freed)}.",
                               items=items, extras=[also] if also is not None else None, confirm_label="Delete",
                               destructive=True,
                               on_confirm=lambda: self.delete_file(stem, preset if also is not None and also.value
                                                                   else None))
        self.delete_dialog_option = also
        self.last_dialog = dialog
        if self.page is not None:
            dialog.show(self.page)
        return dialog

    # ---- rows ---------------------------------------------------------------------------------------

    def render(self, push: bool = True) -> None:
        if self.control is None:
            return
        if self._sampling_profile != self.service.uses_normal_settings(self.selected_stem()):
            self.render_engine(self.service.snapshot(), push=push)
        self._anchors = {}
        if self._delete_notes:  # a refusal shows while its reason holds (the job ended, the answer is done)
            self._delete_notes = {s: r for s, r in self._delete_notes.items() if self.service.delete_blocker(s)}
        rows: list = []
        preset_rows = self.presets()
        if not preset_rows:
            rows.append(_small("No presets. Add one, or restore the defaults.", key="local-presets-empty"))
        for index, preset in enumerate(preset_rows):
            rows.append(self._preset_row(index, preset, self.stem_of_preset(preset)))
        rows.extend(self._custom_row(family) for family in presets.CUSTOM_FAMILIES)
        self.preset_column.controls = rows
        downloaded, pending = self.other_models(preset_rows)
        others: list = [self._other_row(stem, entry) for stem, entry in downloaded]
        others.extend(self._download_row(stem, state) for stem, state in pending)
        self.other_column.controls = others
        self.other_card.visible = bool(others)
        if push:
            _push(self.preset_column, self.other_card)
            self._reveal_progress()

    def _reveal_progress(self) -> None:
        """The download a tap of this panel started is on the page now: scroll to its row, once."""
        anchor = self._anchors.get(self._reveal) if self._reveal else None
        if anchor is None:
            return
        self._reveal_wanted, self._reveal = False, None
        self.spawn(self._scroll_to_progress(anchor))

    def _progress_anchor(self, key: str, *stems: Optional[str]) -> ft.Control:
        """The zero-size ``scroll_anchor`` at the top of a row that shows the progress of ``stems``."""
        if self._anchors is None:
            self._anchors = {}
        for stem in stems:
            if stem:
                self._anchors.setdefault(stem, key)
        return scroll_anchor(key)

    def _preset_row(self, index: int, preset: dict, stem: Optional[str]) -> ft.Control:
        state, status = self.row_state(preset, stem)
        download = self.active_download(stem)
        progress = state in ("downloading", "paused") and download is not None
        if state == "download":
            _verdict, mark, words = self.ram_hint(preset)
            if mark:
                status += f" · {mark} {platform_caps.desktop_words(RAM_HINTS[_verdict][1])}"
        lines: list = [
            # the scroll target while the row shows a download (in the spacing-0 column: no gap)
            *([self._progress_anchor(f"local-preset-anchor-{index}", stem, download.stem)] if progress else []),
            ft.Text(preset["name"], weight=ft.FontWeight.W_600, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
            ft.Text(_preset_ref(preset), theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=1,
                    overflow=ft.TextOverflow.ELLIPSIS),
        ]
        if preset.get("note"):
            lines.append(_small(preset["note"], max_lines=2, overflow=ft.TextOverflow.ELLIPSIS))
        if self.is_vision_preset(preset, stem):
            lines.append(_vision_line(f"local-preset-vision-{index}"))
        status_text = _small(status, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS, key=f"local-preset-status-{index}")
        if state == "error":
            status_text.color = ft.Colors.ERROR
        elif state in ("use", "in_use"):
            status_text.color = semantic("success")
        lines.append(status_text)
        backend_line = self.backend_line(stem)
        if backend_line is not None:
            text, warning = backend_line
            lines.append(_small(text, max_lines=3, overflow=ft.TextOverflow.ELLIPSIS, selectable=True,
                                color=semantic("warning") if warning else None, key=f"local-preset-backend-{index}"))
        note = self.delete_notes.get(stem) if stem else None
        if note:
            lines.append(_delete_note(note, f"local-preset-delete-note-{index}"))
        body: list = [ft.Row([ft.Column(lines, spacing=0, tight=True, expand=True)], spacing=0)]
        if progress:
            body.append(ft.ProgressBar(value=download.fraction, border_radius=4, key=f"local-preset-progress-{index}"))
        elif state == "loading":
            body.append(_loading_bar(self.loading_state(stem), f"local-preset-progress-{index}"))
        target = download.stem if download else stem
        trailing: list = [self._action(index, state, stem, target)]
        if state == "downloading" and stem:
            trailing.append(ft.TextButton(content="Pause", icon=ft.Icons.PAUSE, key=f"local-preset-pause-{index}",
                                          on_click=lambda e, s=target: self.pause(s)))
        if state == "paused" and stem:
            trailing.append(ft.TextButton(content="Cancel", icon=ft.Icons.CLOSE, key=f"local-preset-cancel-{index}",
                                          on_click=lambda e, s=target: self.cancel(s)))
        items = [
            ft.PopupMenuItem(content="Edit / rename", icon=ft.Icons.EDIT_OUTLINED,
                             on_click=lambda e, i=index: self.open_editor(i)),
            ft.PopupMenuItem(content="Remove preset", icon=ft.Icons.PLAYLIST_REMOVE,
                             on_click=lambda e, i=index: self.confirm_remove(i)),
        ]
        if backend_line is not None and backend_line[1] and stem:
            items.append(ft.PopupMenuItem(content="Try the NPU again", icon=ft.Icons.MEMORY,
                                          on_click=lambda e, s=stem: self.retry_npu(s)))
        if state in ("use", "in_use") and stem and not self.service.is_vision(stem):
            items.append(ft.PopupMenuItem(content="Add image support", icon=ft.Icons.IMAGE_OUTLINED,
                                          on_click=lambda e, i=index: self.spawn(self.add_vision(i))))
        if state not in ("downloading", "busy", "loading") and self.deletable(stem):  # downloaded, paused or failed
            items.append(ft.PopupMenuItem(content="Delete file", icon=ft.Icons.DELETE_OUTLINE,
                                          on_click=lambda e, s=stem, i=index: self.confirm_delete(s, i)))
        trailing.append(ft.PopupMenuButton(icon=ft.Icons.MORE_VERT, tooltip="More", key=f"local-preset-menu-{index}",
                                           items=items))
        return ft.Container(
            key=f"local-preset-{index}", border_radius=12, bgcolor=ft.Colors.SURFACE_CONTAINER,
            padding=ft.Padding.only(left=12, top=6, bottom=6, right=0),
            content=ft.Column([*body, ft.Row(trailing, spacing=0, wrap=True, alignment=ft.MainAxisAlignment.END)],
                              spacing=2, tight=True),
        )

    def _custom_row(self, family: dict) -> ft.Control:
        """A Custom row: looks like a preset's, its one button opens the family's menu."""
        family_id = family["id"]
        open_menu = lambda e, f=family_id: self.open_custom(f, page=tapped_page(e))  # noqa: E731
        return ft.Container(
            key=f"local-custom-{family_id}", border_radius=12, bgcolor=ft.Colors.SURFACE_CONTAINER,
            padding=ft.Padding.only(left=12, top=6, bottom=6, right=0),
            content=ft.Column([
                ft.Text(f"Custom · {family['name']}", weight=ft.FontWeight.W_600, max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS),
                _small(custom_note(family), max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                ft.Row([ft.FilledTonalButton(content="Custom", icon=ft.Icons.TUNE, key=f"local-custom-action-{family_id}",
                                             on_click=open_menu)],
                       spacing=0, wrap=True, alignment=ft.MainAxisAlignment.END),
            ], spacing=2, tight=True),
        )

    def _action(self, index: int, state: str, stem: Optional[str], target: Optional[str] = None) -> ft.Control:
        key = f"local-preset-action-{index}"
        rows = self.presets()
        if (state in ("download", "use", "in_use") and 0 <= index < len(rows)
                and presets.is_sigma(rows[index].get("repo")) and rows[index].get("name") == "Sigma"):
            return ft.FilledTonalButton(content="Choose quant", icon=ft.Icons.TUNE, key=key,
                                        on_click=lambda e, i=index: self.spawn(self.get_preset(i)))
        if state == "downloading" and stem:
            # the main button while it downloads: an undo right where "Download" was tapped
            return ft.FilledTonalButton(content="Cancel download", icon=ft.Icons.CLOSE, key=key,
                                        on_click=lambda e, s=(target or stem): self.cancel(s))
        if state == "download":
            return ft.FilledTonalButton(content="Download", icon=ft.Icons.DOWNLOAD, key=key,
                                        on_click=lambda e, i=index: self.spawn(self.get_preset(i)))
        if state == "error":
            return ft.FilledTonalButton(content="Retry", icon=ft.Icons.REFRESH, key=key,
                                        on_click=lambda e, i=index: self.spawn(self.get_preset(i)))
        if state == "paused":
            return ft.FilledTonalButton(content="Resume", icon=ft.Icons.PLAY_ARROW, key=key,
                                        on_click=lambda e, i=index: self.spawn(self.get_preset_resume(i)))
        if state == "use":
            return ft.FilledButton(content="Use", icon=ft.Icons.CHECK, key=key,
                                   on_click=lambda e, i=index: self.spawn(self.get_preset(i)))
        if state == "in_use":
            return ft.FilledTonalButton(content="In use", icon=ft.Icons.CHECK_CIRCLE, key=key, disabled=True)
        label = {"downloading": "Downloading…", "loading": STATE_TEXT["loading"]}.get(state, "Working…")
        return ft.FilledTonalButton(content=label, key=key, disabled=True)

    def _other_row(self, stem: str, entry: dict) -> ft.Control:
        loaded = self.service.loaded_stem == stem
        current = str(self.current_model() if self.current_model else "") or ""
        in_use = current.lower() == f"local/{stem}".lower()
        status = ("Loaded · " if loaded else "") + ("in use · " if in_use else "") + dl.format_bytes(entry.get("size"))
        vision = [_vision_line(f"local-other-vision-{stem}")] if entry.get("mmproj") else []
        note = self.delete_notes.get(stem)
        loading = self.loading_state(stem)
        use_label = STATE_TEXT["loading"] if loading is not None else ("In use" if in_use else "Use")
        return ft.Container(
            key=f"local-other-{stem}", border_radius=12, bgcolor=ft.Colors.SURFACE_CONTAINER,
            padding=ft.Padding.only(left=12, top=6, bottom=6, right=0),
            content=ft.Column([
                ft.Text(f"local/{stem}", weight=ft.FontWeight.W_600, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                _small(f"{entry.get('repo', '')} · {status}", max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                *vision,
                *([_small(loading[0], max_lines=2, overflow=ft.TextOverflow.ELLIPSIS, key=f"local-other-status-{stem}"),
                   _loading_bar(loading, f"local-other-progress-{stem}")] if loading is not None else []),
                *([_delete_note(note, f"local-other-delete-note-{stem}")] if note else []),
                ft.Row([
                    ft.TextButton(content=use_label, disabled=in_use or loading is not None,
                                  key=f"local-other-use-{stem}",
                                  on_click=lambda e, s=stem: self.spawn(self._use_other(s))),
                    ft.TextButton(content="Delete", icon=ft.Icons.DELETE_OUTLINE, key=f"local-other-delete-{stem}",
                                  disabled=loading is not None, on_click=lambda e, s=stem: self.confirm_delete(s)),
                ], spacing=0, wrap=True, alignment=ft.MainAxisAlignment.END),
            ], spacing=2, tight=True),
        )

    def _download_row(self, stem: str, state: dl.DownloadState) -> ft.Control:
        buttons: list = []
        failed = not state.running and not state.paused and bool(state.error)
        if state.running:
            buttons.append(ft.TextButton(content="Pause", icon=ft.Icons.PAUSE, key=f"local-dl-pause-{stem}",
                                         on_click=lambda e, s=stem: self.pause(s)))
        else:
            buttons.append(ft.TextButton(content="Retry" if failed else "Resume",
                                         icon=ft.Icons.REFRESH if failed else ft.Icons.PLAY_ARROW,
                                         key=f"local-dl-resume-{stem}", on_click=lambda e, s=stem: self.spawn(self.resume(s))))
        if failed:  # its part stays on the phone until it is retried or deleted
            buttons.append(ft.TextButton(content="Delete", icon=ft.Icons.DELETE_OUTLINE, key=f"local-dl-delete-{stem}",
                                         on_click=lambda e, s=stem: self.confirm_delete(s)))
        else:
            buttons.append(ft.TextButton(content="Cancel", icon=ft.Icons.CLOSE, key=f"local-dl-cancel-{stem}",
                                         on_click=lambda e, s=stem: self.cancel(s)))
        note = self.delete_notes.get(_owner(stem))
        return ft.Container(
            key=f"local-dl-{stem}", border_radius=12, bgcolor=ft.Colors.SURFACE_CONTAINER,
            padding=ft.Padding.only(left=12, top=6, bottom=6, right=0),
            content=ft.Column([
                ft.Column([self._progress_anchor(f"local-dl-anchor-{stem}", stem, _owner(stem)),
                           ft.Text(f"local/{_owner(stem)}", weight=ft.FontWeight.W_600, max_lines=2,
                                   overflow=ft.TextOverflow.ELLIPSIS)], spacing=0, tight=True),
                _small(_download_status(state), max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                ft.ProgressBar(value=state.fraction, border_radius=4),
                *([_delete_note(note, f"local-dl-delete-note-{stem}")] if note else []),
                ft.Row(buttons, spacing=0, wrap=True, alignment=ft.MainAxisAlignment.END),
            ], spacing=2, tight=True),
        )

    # ---- presets ------------------------------------------------------------------------------------

    def open_editor(self, index: Optional[int]) -> LocalPresetEditor:
        rows = self.presets()
        current = rows[index] if index is not None and 0 <= index < len(rows) else None
        editor = LocalPresetEditor(preset=current, on_save=lambda row: self.save_preset(index, row),
                                   npu=self.npu_offered())
        self.editor = editor
        if self.page is not None:
            editor.show(self.page)
        return editor

    def save_preset(self, index: Optional[int], row: dict) -> Optional[str]:
        rows = self.presets()
        editing = index if index is not None and 0 <= index < len(rows) else None
        clean, error = presets.validate_preset(row, rows, editing)
        if error:
            return error
        if editing is not None:
            rows[editing] = clean
        else:
            if len(rows) >= presets.MAX_PRESETS:
                return f"Keep it to {presets.MAX_PRESETS} presets"
            rows.append(clean)
        presets.save_presets(self.prefs, rows)
        self.render()
        return None

    def remove_preset(self, index: int) -> bool:
        rows = self.presets()
        if not 0 <= index < len(rows):
            return False
        rows.pop(index)
        presets.save_presets(self.prefs, rows)
        self.render()
        return True

    def confirm_remove(self, index: int) -> ConfirmDialog:
        rows = self.presets()
        name = rows[index]["name"] if 0 <= index < len(rows) else ""
        dialog = ConfirmDialog(title="Remove preset", body=f"Remove the preset “{name}”? A downloaded file stays "
                                                             "on this device (Other downloads).",
                               confirm_label="Remove", destructive=True, on_confirm=lambda: self.remove_preset(index))
        self.last_dialog = dialog
        if self.page is not None:
            dialog.show(self.page)
        return dialog

    def confirm_restore(self) -> ConfirmDialog:
        def restore() -> None:
            presets.restore_defaults(self.prefs)
            self.render()

        defaults = ", ".join(f"{p['name']} ({p['file']})" for p in presets.DEFAULT_PRESETS)
        dialog = ConfirmDialog(title="Restore default presets",
                               body=f"Replace your presets with the defaults: {defaults}?", confirm_label="Restore",
                               destructive=True, on_confirm=restore)
        self.last_dialog = dialog
        if self.page is not None:
            dialog.show(self.page)
        return dialog


class _Failed(Exception):
    """A step of the one-tap flow that failed (the message is shown)."""


def _owner(key: str) -> str:
    """The model stem of a download key (``<stem>.mmproj`` is its vision projector)."""
    return key[: -len(dl.PROJECTOR_SUFFIX)] if key.endswith(dl.PROJECTOR_SUFFIX) else key


def _download_status(state: dl.DownloadState) -> str:
    return f"Image support · {state.status}" if state.stem.endswith(dl.PROJECTOR_SUFFIX) else state.status


def _loading_bar(loading: Optional[tuple], key: Optional[str] = None) -> ft.ProgressBar:
    """The thin bar of a loading model (``OnDeviceFlow.loading_state``): the NPU files' fraction while they
    download, else indeterminate (the cells' 3 px download bar)."""
    return ft.ProgressBar(value=loading[1] if loading else None, bar_height=3, border_radius=2, key=key)


def size_groups(family: dict) -> list:
    """``[(group, [(index, size)])]`` of a Custom family in table order: the sizes under their ``group``
    (Gemma 3 / Gemma 4); a family without groups is one group named ''."""
    groups: list = []
    for index, size in enumerate(family["sizes"]):
        group = str(size.get("group") or "")
        if not groups or groups[-1][0] != group:
            groups.append((group, []))
        groups[-1][1].append((index, size))
    return groups


def custom_note(family: dict) -> str:
    """The text of a Custom row: what its menu offers ("Gemma 3 270M · 1B · 4B · Gemma 4 E2B · E4B")."""
    parts = [" · ".join((f"{group} " if group and i == 0 else "") + size["label"] for i, (_n, size) in enumerate(sizes))
             for group, sizes in size_groups(family)]
    return "Choose a size and a quant: " + " · ".join(parts)


def _is_default_preset(row: dict) -> bool:
    """One of the stock rows (``presets.DEFAULT_PRESETS``: same name and repository); every other row is the
    user's own (Add preset, Add from Hugging Face, a Custom pick), which a Delete may remove too."""
    return any(d["name"] == row.get("name") and d["repo"].casefold() == str(row.get("repo") or "").casefold()
               for d in presets.DEFAULT_PRESETS)


def _delete_note(text: str, key: str) -> ft.Control:
    """Why a Delete was refused, under the row it was tapped on."""
    return _small(text, color=ft.Colors.ERROR, max_lines=3, overflow=ft.TextOverflow.ELLIPSIS, key=key, selectable=True)


def _vision_line(key: str) -> ft.Control:
    """The "Reads images" mark of a vision model's row."""
    return ft.Row([ft.Icon(ft.Icons.IMAGE_OUTLINED, size=14, color=semantic("success")),
                   _small(VISION_TEXT, color=semantic("success"), max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)],
                  spacing=4, tight=True, key=key)
