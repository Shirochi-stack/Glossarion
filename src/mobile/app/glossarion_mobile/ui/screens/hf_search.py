"""Search Hugging Face: find a GGUF model on the phone and download it (``OnDeviceFlow.open_hf_search``).

Opens from the Welcome page ("Run on this phone"), Model manager › On-device (Add from Hugging Face) and the
model picker (the On-device tab and the Local group). One sheet over the shared search core
(``hf_search_core`` through ``local_llm.hf``; no sign-in, no token):

* **Results**: a search field, the sort (Most downloads / Trending / Most likes / Recently updated) and one row
  per public GGUF repository (downloads, likes, last update, the size range once its files were listed, a lock
  for gated ones); "Load more" fetches the next page (``SearchPage.next_url``).
* **Repository**: its runnable GGUF files, smallest first (``quant_files``), each with its size and this phone's
  RAM hint (``quant_row``, the Custom menu's row: the engine's RAM gate, "On this device", GPU / NPU marks).
  Gated repositories list their files but cannot be downloaded without a Hugging Face sign-in, which the app
  does not have.

Tapping a quant closes the sheet and hands the file to the existing on-device flow as a preset row
(``presets.search_row`` -> ``OnDeviceFlow.get_custom``): the usual download question with its size, the
download with its progress on the preset rows, load and use. Nothing here downloads by itself.

Voice and image generation repositories (``hf.koboldcpp_runs``: the on-device engine and Ollama run neither) list
their files with "Use with KoboldCpp" instead, like the desktop dialog: the file becomes the ``koboldpull/``
model ``koboldpull/hf.co/<repo>/<file>``. A voice joins the Audio / TTS key pool (read-aloud uses it); an image
model becomes the model. KoboldCpp and the file download on first use, after ``koboldpull``'s own question
(``services.kobold_confirm``); a phone uses the KoboldCpp of the user's PC (Settings › Local AI).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.services.local_llm import downloads as dl, hf, presets
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.sheet import bottom_sheet, scroll_column, sheet_frame
from glossarion_mobile.ui.screens.local_models_panel import _push, _small, _vision_line, quant_files, quant_row
from glossarion_mobile.ui.theme import HIT_TARGET, semantic

__all__ = ["GATED_TEXT", "HfSearchSheet", "KOBOLD_GATED_TEXT", "KOBOLD_NOTE", "KOBOLD_USE", "SEARCH_TITLE",
           "kobold_model_for"]

log = logging.getLogger("glossarion.models")

SEARCH_TITLE = "Search Hugging Face"
SEARCH_HINT = "qwen 2b, gemma, llama…"
GATED_TEXT = "Gated: Hugging Face asks for a sign-in to download it"
KOBOLD_USE = "Use with KoboldCpp"
KOBOLD_GATED_TEXT = "Gated repository: KoboldCpp cannot download it without a Hugging Face sign-in"
KOBOLD_NOTE = "KoboldCpp runs it: Glossarion asks before downloading KoboldCpp and the model on first use"
KOBOLD_PHONE_NOTE = "On a phone, KoboldCpp runs on your PC: set its address in Settings › Local AI"
#: pipeline tags of voice models (the others ``hf.koboldcpp_runs`` accepts are image generation)
VOICE_TAGS = ("text-to-speech", "text-to-audio")


def kobold_model_for(repo: str, path: str) -> str:
    """``koboldpull/hf.co/<user>/<repo>/<file>``, checked by the route's own name rules."""
    import koboldpull

    model = koboldpull.model_name(repo, path)
    koboldpull.parse_model(model)
    return model


def _add_tts_voice(model: str) -> bool:
    """Put the ``koboldpull/`` voice first in the Audio / TTS key pool (no API key: it runs on KoboldCpp), like the
    reader's "choose a voice" does; False when the app's config store is not reachable."""
    from glossarion_mobile.ui.sheets.model_sheet import sheet_env

    store = sheet_env().store
    if store is None:
        return False
    import tts_voice_setup
    from key_pool_service import new_key_entry

    config = {"tts_keys": list(store.get("tts_keys", []) or []), "use_tts_keys": bool(store.get("use_tts_keys", False))}
    keys, _index = tts_voice_setup.add_tts_pool_entry(config, new_key_entry("", model))
    store.set("tts_keys", keys)
    store.set("use_tts_keys", True)
    return True


def _phone() -> bool:
    try:
        import koboldpull

        return bool(koboldpull._phone())
    except Exception:
        return False


class HfSearchSheet:
    """The search sheet over ``flow`` (an ``OnDeviceFlow``). ``search()`` loads a page of results,
    ``open_repo(model)`` lists one repository, ``pick(file)`` hands a quant to ``flow.get_custom``;
    ``on_used(model)`` runs once the picked model is in use."""

    def __init__(self, flow: Any, *, query: str = "", on_used: Optional[Callable[[str], Any]] = None,
                 add_voice: Optional[Callable[[str], bool]] = None) -> None:
        self.flow = flow
        self.on_used = on_used
        self.add_voice = add_voice or _add_tts_voice  # a koboldpull/ voice -> the Audio / TTS key pool
        self.results: list = []
        self.next_url: Optional[str] = None
        self.searching = False
        self.error = ""
        self.repo: Optional[hf.HfModel] = None  # the repository shown, else the results
        self.listings: dict = {}  # repo -> RepoFiles (back to the results and in again: no new request)
        self.listing_loading = False
        self.listing_error = ""
        self.closed = False
        self._search_ticket = 0  # the newest search asked for; an older answer is dropped
        self._list_ticket = 0
        self._cancel = threading.Event()  # set when the sheet closes: a running request stops before the next one
        self._page: Any = None
        self.npu = bool(getattr(flow, "npu_offered", lambda: False)())
        self.field = ft.TextField(value=query, label="Search GGUF models", hint_text=SEARCH_HINT, dense=True,
                                  expand=True, key="hf-search-field", border_radius=tokens.RADII["field"],
                                  on_submit=lambda e: self.flow.spawn(self.search()))
        self.sort = ft.Dropdown(label="Sort", value=hf.SORTS[0][0], dense=True, key="hf-search-sort",
                                options=[ft.DropdownOption(key=key, text=label) for key, label, _api in hf.SORTS],
                                on_select=lambda e: self.flow.spawn(self.search()))
        self.search_row = ft.Row([self.field, ft.IconButton(icon=ft.Icons.SEARCH, tooltip="Search", key="hf-search-go",
                                                            size_constraints=HIT_TARGET,
                                                            on_click=lambda e: self.flow.spawn(self.search()))],
                                 spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.controls_box = ft.Column([self.search_row, self.sort], spacing=8, tight=True, key="hf-search-controls")
        # STRETCH: the body is as wide as the sheet allows, so the (loosely constrained) sheet keeps its width when
        # a repository shows only a line or two (it shrank to the text and jumped sideways); buttons sit in Rows
        self.body = ft.Column([], spacing=6, tight=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                              key="hf-search-body")
        self.dialog = bottom_sheet(sheet_frame(scroll_column([
            ft.Text(SEARCH_TITLE, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                    key="hf-search-title"),
            self.controls_box,
            self.body,
        ], spacing=8)), key="hf-search-sheet")
        self.dialog.on_dismiss = lambda e: self._dismissed()
        self.render(push=False)

    # ---- open / close ---------------------------------------------------------------------------------

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.dialog)

    def close(self) -> None:
        self._dismissed()
        close_dialog(self._page, self.dialog)

    def _dismissed(self) -> None:
        self.closed = True
        self._search_ticket += 1
        self._list_ticket += 1
        self._cancel.set()

    # ---- search ---------------------------------------------------------------------------------------

    def query(self) -> str:
        return " ".join(str(self.field.value or "").split())

    async def search(self, more: bool = False) -> None:
        """The first page for the field and sort (``more``: the page after the shown ones). A failure says
        why under the field, with "Try again"."""
        if self.closed or (more and not self.next_url):
            return
        self._search_ticket += 1
        ticket = self._search_ticket
        if not more:
            self.repo = None  # a new search shows its results
        self.searching, self.error = True, ""
        self.render()
        error = ""
        page = None
        try:
            page = await self.flow.service.search(self.query(), sort=str(self.sort.value or "downloads"),
                                                  next_url=self.next_url if more else None, cancel=self._cancel)
        except hf.HfCancelled:
            return
        except hf.HfError as exc:
            error = str(exc)
        except Exception as exc:  # a spawned task: nothing else would end the "Searching…" line
            log.warning("Hugging Face search failed: %s", exc)
            error = f"Could not reach Hugging Face ({type(exc).__name__})"
        if ticket != self._search_ticket or self.closed:
            return
        self.searching, self.error = False, error
        if page is not None:
            seen = {m.repo for m in self.results} if more else set()
            fresh = [m for m in page.results if m.repo not in seen]
            self.results = (self.results + fresh) if more else fresh
            self.next_url = page.next_url
        self.render()

    # ---- one repository -------------------------------------------------------------------------------

    def open_repo(self, model: hf.HfModel) -> None:
        self.repo = model
        self.listing_error = ""
        if model.repo in self.listings:
            self._list_ticket += 1
            self.listing_loading = False
            self.render()
            return
        self.listing_loading = True  # shown at once: the task starts on the next turn of the loop
        self.render()
        self.flow.spawn(self.load_repo())

    def back(self) -> None:
        self.repo = None
        self._list_ticket += 1
        self.listing_loading = False
        self.render()

    async def load_repo(self) -> None:
        model = self.repo
        if model is None or self.closed:
            return
        self._list_ticket += 1
        ticket = self._list_ticket
        self.listing_loading, self.listing_error = True, ""
        self.render()
        error = ""
        try:
            self.listings[model.repo] = await self.flow.service.resolve(hf.HfRef(model.repo))
        except hf.HfError as exc:
            error = str(exc)
        except Exception as exc:
            log.warning("listing %s failed: %s", model.repo, exc)
            error = f"Could not reach Hugging Face ({type(exc).__name__})"
        if ticket != self._list_ticket or self.closed:
            return
        self.listing_loading, self.listing_error = False, error
        self.render()

    def listing(self) -> Optional[hf.RepoFiles]:
        return self.listings.get(self.repo.repo) if self.repo is not None else None

    def files(self) -> list:
        return quant_files(self.listing())

    def pick(self, file: hf.HfFile) -> None:
        """A quant tapped: the sheet closes and the on-device flow asks, downloads, loads and uses it."""
        listing = self.listing()
        if self.repo is None or listing is None:
            return
        row = presets.search_row(self.repo.repo, file, hf.pick_projector(listing.projectors))
        self.close()
        self.flow.spawn(self._use(row))

    def kobold(self) -> bool:
        """The repository shown is a voice / image model: it runs on KoboldCpp (``koboldpull/``)."""
        return self.repo is not None and hf.koboldcpp_runs(self.repo.pipeline_tag)

    def kobold_files(self) -> list:
        """Every model file of the repository shown (a split GGUF once, by its first part)."""
        listing = self.listing()
        return [f for f in (listing.files if listing is not None else ()) if not f.split or f.shards]

    def use_kobold(self, file: hf.HfFile) -> Optional[str]:
        """"Use with KoboldCpp": a voice joins the Audio / TTS key pool, an image model becomes the model. The
        sheet closes; nothing downloads before ``koboldpull`` asks (on first use)."""
        model_info = self.repo
        if model_info is None or model_info.gated or model_info.private:
            return None
        try:
            model = kobold_model_for(model_info.repo, file.path)
        except Exception as exc:
            self.flow.say(f"{file.name} cannot run on KoboldCpp: {exc}")
            return None
        self.close()
        voice = str(model_info.pipeline_tag or "").strip().lower() in VOICE_TAGS
        added = False
        if voice:
            try:
                added = bool(self.add_voice(model))
            except Exception as exc:
                log.warning("adding the KoboldCpp voice %s failed: %s", model, exc)
        if added:
            self.flow.say(f"Voice {model} added to the Audio / TTS key pool: read-aloud uses it "
                          "(KoboldCpp downloads it on first use)")
            return model
        use = getattr(self.flow, "use_model", None)
        if use is not None:
            try:
                use(model)
            except Exception as exc:
                self.flow.say(f"Could not switch the model: {exc}")
                return None
        self.flow.say(f"Model set to {model} (KoboldCpp downloads it on first use)")
        if self.on_used is not None:
            self.on_used(model)
        return model

    async def _use(self, row: dict) -> Optional[str]:
        rows = self.flow.presets()
        if len(rows) >= presets.MAX_PRESETS and not any(
                str(r.get("repo") or "").casefold() == row["repo"].casefold() and r.get("file") == row.get("file")
                for r in rows):
            # a full presets list: used without a preset row, like the paste field without "Save as a preset"
            self.flow.say(f"{presets.MAX_PRESETS} presets already: this model is not saved as one")
            model = await self.flow.get_unsaved(row)
        else:
            model = await self.flow.get_custom(row)
        if model and self.on_used is not None:
            self.on_used(model)
        return model

    # ---- controls -------------------------------------------------------------------------------------

    def render(self, push: bool = True) -> None:
        self.controls_box.visible = self.repo is None
        self.body.controls = self._repo_controls() if self.repo is not None else self._result_controls()
        if push and not self.closed:
            _push(self.controls_box, self.body)

    def _busy(self, text: str, key: str) -> ft.Control:
        return ft.Row([ft.ProgressRing(width=18, height=18, stroke_width=2),
                       ft.Container(content=_small(text), expand=True)], spacing=8, key=key)

    def _error(self, text: str, key: str, retry: Callable[[], Any]) -> list:
        return [ft.Text(text, color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True, key=key),
                ft.Row([ft.FilledTonalButton(content="Try again", icon=ft.Icons.REFRESH, key=f"{key}-retry",
                                             on_click=lambda e: self.flow.spawn(retry()))])]

    def _result_controls(self) -> list:
        controls: list = [self._result_row(i, m) for i, m in enumerate(self.results)]
        if self.error:
            controls.extend(self._error(self.error, "hf-search-error", lambda: self.search(bool(self.results))))
        elif self.searching:
            controls.append(self._busy("Searching Hugging Face…", "hf-search-busy"))
        elif not self.results:
            controls.append(_small(f"No GGUF models match “{self.query()}”." if self.query() else "No GGUF models found.",
                                   key="hf-search-empty"))
        elif self.next_url:
            controls.append(ft.Row([ft.TextButton(content="Load more", icon=ft.Icons.EXPAND_MORE, key="hf-search-more",
                                                  on_click=lambda e: self.flow.spawn(self.search(more=True)))]))
        return controls

    def _facts(self, model: hf.HfModel) -> str:
        facts = [f"⬇ {hf.count_text(model.downloads)}", f"♥ {hf.count_text(model.likes)}"]
        if model.updated:
            facts.append(model.updated)
        listing = self.listings.get(model.repo)
        if listing is not None:
            # the quant rows' own units (decimal MB/GB, downloads.format_bytes), not the desktop's
            facts.append(hf.size_range((f for f in listing.files if not f.split), dl.format_bytes))
        return " · ".join(facts)

    def _result_row(self, index: int, model: hf.HfModel) -> ft.Control:
        lines: list = [
            ft.Text(model.name, weight=ft.FontWeight.W_600, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
            _small(model.author, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
            _small(self._facts(model), max_lines=2, overflow=ft.TextOverflow.ELLIPSIS, key=f"hf-result-facts-{index}"),
        ]
        if model.gated:
            lines.append(_small("🔒 Gated", color=semantic("warning"), key=f"hf-result-gated-{index}"))
        if hf.koboldcpp_runs(model.pipeline_tag):
            kind = "Voice" if str(model.pipeline_tag or "").strip().lower() in VOICE_TAGS else "Image"
            lines.append(_small(f"{kind} model · runs on KoboldCpp", key=f"hf-result-kobold-{index}"))
        return ft.Container(
            content=ft.Row([ft.Column(lines, spacing=0, tight=True, expand=True),
                            ft.Icon(ft.Icons.CHEVRON_RIGHT, color=ft.Colors.ON_SURFACE_VARIANT)],
                           spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            padding=ft.Padding.symmetric(horizontal=12, vertical=8), border_radius=12,
            bgcolor=ft.Colors.SURFACE_CONTAINER, on_click=lambda e, m=model: self.open_repo(m),
            key=f"hf-result-{index}",
        )

    def _repo_controls(self) -> list:
        model = self.repo
        controls: list = [
            ft.Row([ft.TextButton(content="Results", icon=ft.Icons.ARROW_BACK, key="hf-repo-back",
                                  on_click=lambda e: self.back())]),
            ft.Text(model.repo, weight=ft.FontWeight.W_600, selectable=True, key="hf-repo-name"),
            _small(self._facts(model), key="hf-repo-facts"),
        ]
        if model.gated:
            controls.append(_small(f"🔒 {GATED_TEXT}", color=semantic("warning"), key="hf-repo-gated"))
        if self.listing_loading:
            controls.append(self._busy("Looking up the files on Hugging Face…", "hf-repo-loading"))
            return controls
        if self.listing_error:
            controls.extend(self._error(f"Could not list the files of {model.repo}: {self.listing_error}",
                                        "hf-repo-error", self.load_repo))
            return controls
        listing = self.listing()
        if listing is None:
            return controls
        if self.kobold():
            return controls + self._kobold_controls(model)
        files = self.files()
        if not files:
            controls.append(_small("Split GGUF files are not supported yet" if listing.files
                                   else "This repository has no GGUF model files", key="hf-repo-empty"))
            return controls
        if hf.pick_projector(listing.projectors) is not None:
            controls.append(_vision_line("hf-repo-vision"))
        controls.append(_small("Tap a quant to download it. Smaller files load faster and need less memory.",
                               key="hf-repo-hint"))
        blocked = GATED_TEXT if model.gated else ""
        controls.extend(quant_row(self.flow, i, file, label, repo=model.repo, name=model.name, on_pick=self.pick,
                                  npu=self.npu, key="hf-quant", blocked=blocked)
                        for i, (file, label) in enumerate(files))
        return controls

    def _kobold_controls(self, model: hf.HfModel) -> list:
        """A voice / image repository: its files, each with "Use with KoboldCpp" (the desktop dialog's button)."""
        files = sorted(self.kobold_files(), key=lambda f: f.model_size)
        if not files:
            return [_small("This repository has no GGUF model files", key="hf-repo-empty")]
        blocked = KOBOLD_GATED_TEXT if (model.gated or model.private) else ""
        note = blocked or (f"{KOBOLD_NOTE}. {KOBOLD_PHONE_NOTE}" if _phone() else KOBOLD_NOTE)
        controls: list = [_small(note, key="hf-kobold-note", **({"color": semantic("warning")} if blocked else {}))]
        for i, file in enumerate(files):
            controls.append(ft.Container(
                content=ft.Row([
                    ft.Column([ft.Text(file.name, weight=ft.FontWeight.W_600, max_lines=2,
                                       overflow=ft.TextOverflow.ELLIPSIS),
                               _small(dl.format_bytes(file.model_size), key=f"hf-kobold-size-{i}")],
                              spacing=0, tight=True, expand=True),
                    ft.FilledTonalButton(content=KOBOLD_USE, disabled=bool(blocked), key=f"hf-kobold-use-{i}",
                                         tooltip=blocked or None,
                                         on_click=lambda e, f=file: self.use_kobold(f)),
                ], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                padding=ft.Padding.symmetric(horizontal=12, vertical=6), border_radius=12,
                bgcolor=ft.Colors.SURFACE_CONTAINER, key=f"hf-kobold-{i}"))
        return controls
