"""Job detail (``/jobs/<jid>``, UI_SPEC §1.8; also the target of ``/job/<jid>`` notification links).

* Header: title, origin link, state chip (and "Instance N" for a job of a multi-instance
  translation; its on-device row is ``JobService.device_row`` of this job), progress bar (determinate once
  ``ProgressWatcher`` knows the chapter total), "Ch 12/80 · 3 in flight ·
  12:41", elapsed and ETA (UI-only moving average of chapter completions),
  the error for failed jobs and the pending question ("Waiting for your
  glossary decision", answered on the chat's approval card).
* Buttons: Stop (graceful, then force; same state words as Send) · Resume /
  Retry · Files (output folder in the file browser) · Progress (the output folder in the
  Progress manager, U9) · Library (hotfix 3 issue 2: the Library Book page of the job's book,
  see ``JobDetailScreen.resolve_library``) · Open origin; a finished translation with failed /
  QA-failed chapters shows the chip "N QA failed" (Book › Chapters filtered on failures for a
  Library book, else the Progress manager over the job's workspace).
* Requests (N): request cards from the shared ``direct_text_stream`` request
  model fed by the job log (``JobService.request_segments``), in its order
  (spine order for attachments). A placeholder line until the build has it.
  Cards that fit ``JOB_REQUESTS_BOX_HEIGHT`` are a plain Column at their natural height; more sit in a box of
  that height that follows its newest card itself, so from then on the page never grows above the Log card
  (v9.15.7 batch and owner 2026-10-31, see ``JobDetailScreen._show_requests``).
* Log: ``LogConsole`` over the job's ``LogBuffer`` (live), or the tail of
  ``<logs>/jobs/<id>.log`` for older jobs; Copy and Share log. Beside its title, while an on-device request
  runs, the notification's on-device row with the thread count, read every ``DEVICE_STATUS_SECONDS``
  (hotfix 4: it replaces the progress lines the engine wrote into the log).
* Outputs: one chip per output file -> Share / Save to… / Save to Downloads /
  Show in Files (``FileBridge``).

The screen only binds to ``JobService`` snapshots; it never derives a status.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import deque
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.services.dispatcher import LogBuffer
from glossarion_mobile.services.jobs import (
    JobService,
    JobSnapshot,
    JobState,
    format_duration,
    instance_label,
    issue_label,
    job_target,
    kind_icon,
    on_device_row,
    progress_line,
    progress_view,
    status_key,
)
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.chat.stream_bridge import request_label_text
from glossarion_mobile.ui.components.action_sheet import ActionItem, ActionSheet
from glossarion_mobile.ui.components.empty_state import EmptyState
from glossarion_mobile.ui.components.log_console import LAYOUT_ALL_EXTENT, LogConsole
from glossarion_mobile.ui.components.reason_chip import ReasonChip
from glossarion_mobile.ui.components.section_card import SectionCard
from glossarion_mobile.ui.components.status import StatusChip
from glossarion_mobile.ui.router import RouteMatch
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.theme import HIT_TARGET, icon_data

__all__ = ["EtaEstimator", "JobDetailScreen", "NOT_IN_LIBRARY", "RequestCardData", "origin_route", "request_card_data"]

log = logging.getLogger("glossarion.jobs")

MAX_REQUEST_CARDS = 60
PREVIEW_CHARS = 280
REQUEST_REFRESH_S = 1.0
#: seconds between two reads of the on-device status beside the Log title (the notification's rate)
DEVICE_STATUS_SECONDS = 1.0
#: height (dp) of the box the request cards scroll in once they would not fit it (``_show_requests``,
#: measured with ``request_card_height``)
JOB_REQUESTS_BOX_HEIGHT = 320
REQUEST_CARDS_SPACING = 6
#: roughly how many characters fit one line of a card's label / preview on a phone
LABEL_LINE_CHARS = 32
PREVIEW_LINE_CHARS = 45
#: Library button (hotfix 3 issue 2): a finished chat book that did not reach the Library (``ChatFeature.
#: library_translate``'s wording; a name clash waits for "Merge into Library…").
NOT_IN_LIBRARY = "This book is not in the Library yet"


class EtaEstimator:
    """Moving-average ETA from (time, completed) samples; None until two samples moved."""

    def __init__(self, window: int = 8) -> None:
        self.samples: deque = deque(maxlen=max(2, window))

    def update(self, completed: int, total: Optional[int], now: Optional[float] = None) -> Optional[float]:
        now = time.time() if now is None else now
        if not self.samples or self.samples[-1][1] != completed:
            self.samples.append((now, completed))
        if not total or len(self.samples) < 2:
            return None
        (t0, c0), (t1, c1) = self.samples[0], self.samples[-1]
        if c1 <= c0 or t1 <= t0:
            return None
        rate = (c1 - c0) / (t1 - t0)
        remaining = max(0, total - completed)
        return remaining / rate if rate > 0 else None


def origin_route(snap: JobSnapshot) -> Optional[tuple]:
    """(route name, params, label) for the job's origin, when it has one."""
    origin = snap.spec.origin or {}
    kind = origin.get("type")
    label = str(origin.get("label") or "")
    if kind == "chat" and origin.get("cid") is not None:
        cid = str(origin["cid"])
        return ("home", None, label or "Chat") if cid == "1" else ("chat", {"cid": cid}, label or "Chat")
    if kind == "library" and origin.get("bid"):
        return ("library.book", {"bid": str(origin["bid"])}, label or "Library")
    return None


class RequestCardData:
    """What one request card shows, read tolerantly from a ``direct_text_stream`` segment."""

    __slots__ = ("label", "phase", "tokens", "preview", "key")

    def __init__(self, label: str, phase: str, tokens_text: str, preview: str, key: str) -> None:
        self.label = label
        self.phase = phase
        self.tokens = tokens_text
        self.preview = preview
        self.key = key


def _field(segment: Any, *names: str) -> Any:
    for name in names:
        value = segment.get(name) if isinstance(segment, Mapping) else getattr(segment, name, None)
        if callable(value) and not isinstance(value, (str, bytes)):
            try:
                value = value()
            except TypeError:
                continue
        if value not in (None, ""):
            return value
    return None


def request_card_data(segment: Any, index: int) -> RequestCardData:
    label = request_label_text(_field(segment, "label", "title", "request_label", "name")) or f"Request {index + 1}"
    phase = _field(segment, "phase", "status", "state") or ""
    text = _field(segment, "preview", "text", "content", "output") or ""
    text = str(text)
    preview = text[-PREVIEW_CHARS:] if len(text) > PREVIEW_CHARS else text
    parts = []
    for name, suffix in (("thinking_tokens", " thinking"), ("text_tokens", " text"), ("tokens", " tokens")):
        value = _field(segment, name)
        if isinstance(value, (int, float)) and value:
            parts.append(f"{int(value):,}{suffix}")
    key = str(_field(segment, "id", "key", "request_id") or index)
    return RequestCardData(str(label), str(phase), " · ".join(parts), preview, key)


def request_card_height(card: RequestCardData) -> int:
    """About how tall ``JobDetailScreen._request_card`` lays ``card`` out (dp): its padding, the label line(s)
    or the phase chip next to them, the token line and up to 3 preview lines."""
    label_lines = 2 if len(card.label) > LABEL_LINE_CHARS else 1
    height = 20 + max(40 if card.phase else 0, 20 * label_lines)
    if card.tokens:
        height += 20
    if card.preview:
        height += 4 + 16 * min(3, 1 + (len(card.preview) - 1) // PREVIEW_LINE_CHARS)
    return height


class JobDetailScreen(Screen):
    title = "Job"

    def __init__(
        self,
        match: Optional[RouteMatch],
        *,
        service: JobService,
        files: Any = None,
        dispatcher: Any = None,
        page: Any = None,
        navigate: Optional[Callable[..., Any]] = None,
        notify: Optional[Callable[..., Any]] = None,
        copy_handler: Optional[Callable[[str], Any]] = None,
        file_ref: Optional[Callable[[str], str]] = None,
        tablet: bool = False,
        dark: bool = False,
        open_progress: Optional[Callable[[str], Any]] = None,
        roots: Optional[Callable[[], Mapping[str, str]]] = None,
        chat_workspace: Optional[Callable[[Any], str]] = None,
        library_book: Optional[Callable[[str], Awaitable[Optional[str]]]] = None,
        library_source: Optional[Callable[[str], Awaitable[Optional[str]]]] = None,
        run_io: Optional[Callable[..., Awaitable[Any]]] = None,
        review_names: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        super().__init__(match)
        self.open_progress = open_progress  # (output folder) -> the Progress manager over it
        self.roots = roots  # () -> the file browser roots (JobsFeature.file_roots)
        self.chat_workspace = chat_workspace  # (snapshot) -> a chat job's persisted Attachments/<stem> folder
        # Library button (hotfix 3 issue 2): async (workspace folder) -> the Library id of the book whose
        # workspace it is (``ChatFeature.library_book``), async (raw file) -> the Library book that file is the
        # raw of (``chat_view.library_book_for_file``), and the io pool for the blocking chat workspace lookup
        self.library_book = library_book
        self.library_source = library_source
        self.run_io = run_io
        self.review_names = review_names
        self._files_key: Any = None
        self._files_target: Optional[tuple] = None
        self._library_key: Any = None  # the job state the Library lookup ran for (``_apply_library``)
        self._library_found: Optional[str] = None  # the Library id it found (None: none, or still looking)
        self._library_task: Any = None  # the running / last lookup (the job state's own, or a tap's)
        self._chat_book: Optional[tuple] = None  # (job id, whether it is a chat book job): ``chat_book``
        self.service = service
        self.files = files
        self.dispatcher = dispatcher
        self.page = page
        self.navigate = navigate
        self.notify = notify
        self.copy_handler = copy_handler
        self.file_ref = file_ref
        self.tablet = tablet
        self.dark = dark
        self.job_id = (match.params.get("jid") if match is not None else None) or ""
        self.snap: Optional[JobSnapshot] = None
        self.eta = EtaEstimator()
        self._unsubs: list[Callable[[], None]] = []
        self._last_requests = 0.0
        self._log_buffer: Optional[LogBuffer] = None
        self._lines_unsub: Optional[Callable[[], None]] = None  # ``_on_lines`` on the shown buffer (``did_show``)
        self._device_task: Any = None  # the on-device status loop (``_follow_device_status``)
        # the run that already carried this job on when the page was opened: a page opened by id on such an entry
        # shows that entry; only a run that takes over later is followed (``_follow_newer_run``)
        carried_into = getattr(service, "carried_into", None)
        self._bound_carrier: Optional[str] = carried_into(self.job_id) if callable(carried_into) and self.job_id \
            else None
        known = service.snapshot(self.job_id) if self.job_id else None
        self.title = (known.title if known is not None else "") or "Job"  # the app bar is built first

    # ---- body -----------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        self.snap = self.service.snapshot(self.job_id)
        if self.snap is None:
            return EmptyState(icon="WORK_HISTORY", title="Job not found",
                              body="It may have been cleared from the finished list.", key="job-missing")
        self.title = self.snap.title or "Job"
        self.kind_icon = ft.Icon(icon_data(kind_icon(self.snap.kind)), color=ft.Colors.PRIMARY)
        self.title_text = ft.Text(self.snap.title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM,
                                  weight=ft.FontWeight.W_600, selectable=True)
        self.origin_button = ft.TextButton(content="", on_click=self._open_origin, visible=False, key="job-origin")
        self.state_chip = StatusChip(status=status_key(self.snap), text=self.snap.state_label, dark=self.dark)
        self.progress_bar = ft.ProgressBar(value=None, visible=False, border_radius=4)
        self.progress_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL)
        self.time_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
        self.error_text = ft.Text("", color=ft.Colors.ERROR, selectable=True, visible=False)
        self.question_text = ft.Text("", visible=False)
        self.stop_button = ft.FilledTonalButton(content="Stop", icon=ft.Icons.STOP_CIRCLE, on_click=self._on_stop,
                                                key="job-stop")
        self.resume_button = ft.FilledButton(content="Resume", icon=ft.Icons.PLAY_ARROW, on_click=self._on_resume,
                                             key="job-resume")
        self.files_button = ft.OutlinedButton(content="Files", icon=ft.Icons.FOLDER_OPEN, on_click=self._on_files,
                                              key="job-files")
        self.progress_button = ft.OutlinedButton(content="Progress", icon=ft.Icons.TIMELINE, key="job-progress",
                                                 on_click=lambda e: self._on_progress(), visible=False)
        # hotfix 3 issue 2: the job's book on the Library shelf (its Book page); while a chat book is still being
        # translated in the chat's Attachments folder it waits, disabled with the chat card's reason
        from glossarion_mobile.ui.chat.cards import LIBRARY_WAIT_REASON

        self.library_button = ft.OutlinedButton(content="Library", icon=ft.Icons.LOCAL_LIBRARY, key="job-library",
                                                on_click=self._on_library, visible=False)
        self.library_reason = ReasonChip(reason=LIBRARY_WAIT_REASON, key="job-library-reason", visible=False)
        # U9: a book job's glossary review (the Library review gate) can be answered here too
        self.review_button = ft.FilledTonalButton(content="Review glossary", icon=ft.Icons.RATE_REVIEW,
                                                  on_click=lambda e: self.open_review(), visible=False,
                                                  key="job-review")
        self.review_sheet: Any = None
        self.names_button = ft.FilledTonalButton("Review mismatches", icon=ft.Icons.FIND_IN_PAGE, visible=False,
                                                on_click=lambda e: self.review_names(self.snap),
                                                key="job-review-names")
        self.issue_chip = ft.Chip(label=ft.Text(""), leading=ft.Icon(ft.Icons.HOURGLASS_TOP, size=16), visible=False,
                                  key="job-issue")
        self.qa_chip = ft.Chip(label=ft.Text(""), leading=ft.Icon(ft.Icons.ERROR_OUTLINE, color=ft.Colors.ERROR, size=16),
                               on_click=lambda e: self._on_progress(failed=True), visible=False, key="job-qa-failed")
        # a job of a multi-instance translation names its instance (its own keys, log and watchdog); after
        # Files, which stays beside the state
        from glossarion_mobile.ui.screens.jobs import is_instance_job

        self.instance_chip = ft.Chip(label=ft.Text(instance_label(self.snap)), leading=ft.Icon(ft.Icons.NUMBERS, size=16),
                                     visible=is_instance_job(self.snap), key="job-instance")
        self.state_row = ft.Row([self.state_chip, self.files_button, self.instance_chip, self.origin_button], wrap=True,
                                spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER, key="job-state-row")
        actions = [self.review_button, self.names_button, self.stop_button, self.resume_button]
        book_actions = [self.progress_button, self.library_button, self.library_reason]
        action_row = ft.Row(actions if self.snap.kind == "glossary_names" else actions + book_actions,
                            wrap=True, spacing=8, run_spacing=8, alignment=ft.MainAxisAlignment.CENTER,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER, key="job-actions")
        header = SectionCard(
            title="Job",
            icon=kind_icon(self.snap.kind),
            children=[
                ft.Row([self.title_text], wrap=True),
                self.state_row,
                self.progress_bar,
                self.progress_text,
                self.time_text,
                self.question_text,
                self.error_text,
                self.issue_chip,
                self.qa_chip,
                action_row,
                *([ft.Row(book_actions, wrap=True, spacing=8, alignment=ft.MainAxisAlignment.CENTER,
                          key="job-book-actions")] if self.snap.kind == "glossary_names" else []),
            ],
            key="job-header",
        )
        self.requests_title = ft.Text("Requests", theme_style=ft.TextThemeStyle.TITLE_SMALL)
        # the chat card's Requests pattern (U12 item 3): a list in a box of fixed height that follows its newest
        # card (auto_scroll set once, every card laid out: v9.15.7 hotfix 1), or a plain Column at its natural
        # height; ``requests_column`` is the shown one (_show_requests)
        self.requests_short = ft.Column([], spacing=REQUEST_CARDS_SPACING, tight=True, key="job-requests-short")
        self.requests_list = ft.ListView([], spacing=REQUEST_CARDS_SPACING, auto_scroll=True,
                                         auto_scroll_animation=ft.Animation(0, ft.AnimationCurve.LINEAR),
                                         cache_extent=LAYOUT_ALL_EXTENT, key="job-requests-list")
        self.requests_column: Any = self.requests_short
        self.requests_box = ft.Container(content=self.requests_short, height=None, key="job-requests-box")
        self.requests_tile = ft.ExpansionTile(
            title=self.requests_title,
            controls=[self.requests_box],
            expanded=False,  # owner 2026-11-02: a summary until opened, like the chat card's
            controls_padding=ft.Padding.only(left=8, right=8, bottom=8),
            on_change=self._on_requests_toggle,
            key="job-requests",
        )
        # hidden until the first request card (owner 2026-10-29: an empty Requests box only took space)
        self.requests_card = ft.Container(content=self.requests_tile, bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
                                          border_radius=tokens.RADII["card"], visible=False,
                                          key="job-requests-card")
        self.outputs_row = ft.Row([], wrap=True, spacing=8, run_spacing=8)
        self.outputs_card = SectionCard(title="Outputs", icon="FOLDER", children=[self.outputs_row],
                                        key="job-outputs")
        self.console = LogConsole(
            buffer=self._buffer(),
            dispatcher=self.dispatcher,
            copy_handler=self.copy_handler,
            list_height=360,
            backlog=2000,
            header_follow=True,
        )
        # hotfix 4: the on-device request's status beside the title (``_follow_device_status``)
        self.device_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=2,
                                   overflow=ft.TextOverflow.ELLIPSIS, key="job-device-text")
        self.device_status = ft.Container(content=self.device_text, expand=True, visible=False,
                                          padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                                          bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                          border_radius=tokens.RADII["field"], key="job-device-status")
        log_card = SectionCard(
            title="Log",
            icon="TERMINAL",
            title_extra=self.device_status,
            # auto-scroll on/off next to Share (owner 2026-10-18), so the filter row keeps its width
            trailing=ft.Row([self.console.follow_button,
                             ft.IconButton(icon=ft.Icons.SHARE, tooltip="Share log", on_click=self._on_share_log,
                                           size_constraints=HIT_TARGET, key="log-share")],
                            spacing=0, tight=True),
            children=[self.console],
            key="job-log",
        )
        self._apply(self.snap)
        self._refresh_requests(force=True)
        self.page_list = ft.ListView(
            controls=[header, self.outputs_card, self.requests_card, log_card],
            spacing=tokens.SPACING["md"],
            padding=ft.Padding.all(tokens.SPACING["md"]),
            expand=True,
            on_scroll=self._on_page_scroll,
            # pinned to its end on the client while the reader is there (_on_page_scroll)
            auto_scroll=False,
            auto_scroll_animation=ft.Animation(0, self._PIN_CURVES[0]),
            # all four cards stay laid out (v9.15.7 hotfix 1): the page's end is measured, and the Log card is
            # not dropped off-screen and rebuilt from the top of its log when it scrolls back into view
            cache_extent=LAYOUT_ALL_EXTENT,
        )
        return self.page_list

    #: how close to the page's end (dp) still counts as "at the end" (Flet's auto_scroll re-pins within 40 px)
    PAGE_END_SLACK = 40.0
    #: two zero-length pin animations (a jump never uses its curve); _repin_page_end flips between them
    _PIN_CURVES = (ft.AnimationCurve.LINEAR, ft.AnimationCurve.EASE)

    def _on_page_scroll(self, e: Any) -> None:
        """A reader at the page's end stays there while the job adds content above the Log card (owner
        2026-10-21: the page crept up off its bottom; hotfix 2: it "keeps nudging our page scroll up ...
        briefly hover over logs"). Flutter keeps a list's offset when content above grows (Requests cards,
        header lines), so the Log card slid down under the reader, and chasing the end with
        ``scroll_to(offset=-1)`` ran on the client before the new content was laid out (against the previous
        end), leaving the page off its end until the next batch of log lines. Instead the page's ListView has
        Flet's ``auto_scroll`` on once the reader has reached its end: the client pins it after layout,
        suspends the pin as soon as the reader scrolls up and resumes it back at the end. Anywhere else on
        the page nothing moves.

        It is turned on once and never off (v9.15.7 hotfix 1): Flet 1.0.3 builds a new Flutter Scrollable,
        starting at offset 0, whenever ``auto_scroll`` changes, so turning it off on a scroll up threw the
        page to its top (emulator: 300 dp up from the end) and turning it on again flashed the top before the
        pin. It stays off until the reader first reaches the end, so the page still opens at its top."""
        pixels, maximum = getattr(e, "pixels", None), getattr(e, "max_scroll_extent", None)
        if pixels is None or maximum is None:
            return
        try:
            at_end = float(pixels) >= float(maximum) - self.PAGE_END_SLACK
        except (TypeError, ValueError):
            return
        self._page_at_end = at_end
        page_list = getattr(self, "page_list", None)
        if page_list is None or page_list.auto_scroll or not at_end:
            return
        page_list.auto_scroll = True
        try:
            page_list.update()
        except Exception:
            pass

    def _repin_page_end(self) -> None:
        """Before a page refresh while the reader is at its end: change the ListView itself, so the client
        rebuilds its ScrollableControl in the frame that lays out the new content and re-pins in that frame's
        post-frame callback (Flet 1.0.3 ``ScrollableControl.build``) instead of a frame or more later (its
        ``ScrollMetricsNotification`` pin waits for the next frame)."""
        page_list = getattr(self, "page_list", None)
        if page_list is None or not page_list.auto_scroll:
            return
        current = getattr(page_list.auto_scroll_animation, "curve", None)
        curve = self._PIN_CURVES[1] if current == self._PIN_CURVES[0] else self._PIN_CURVES[0]
        page_list.auto_scroll_animation = ft.Animation(0, curve)

    def _buffer(self) -> LogBuffer:
        buffer = self.service.log_buffer(self.job_id)
        if buffer is None:
            buffer = LogBuffer(5000, name=f"job-file:{self.job_id}")
            buffer.extend(self.service.read_log_tail(self.job_id))
        self._log_buffer = buffer
        return buffer

    # ---- state ------------------------------------------------------------------------------

    def _apply(self, snap: JobSnapshot) -> None:
        self.snap = snap
        if getattr(self, "title_text", None) is not None and snap.title and self.title_text.value != snap.title:
            self.title_text.value = snap.title  # renamed after its metadata translation (hotfix 7)
        self.state_chip.status = status_key(snap)
        self.state_chip.text = snap.state_label
        origin = origin_route(snap)
        self.origin_button.visible = origin is not None
        if origin is not None:
            self.origin_button.content = f"Open {origin[2]}"
        fraction = snap.progress.fraction
        self.progress_bar.visible = snap.is_active or fraction is not None
        self.progress_bar.value = fraction if (fraction is not None or not snap.is_active) else None
        line = progress_line(snap, verb=True)
        if not line and snap.progress.total:
            line = f"Ch {snap.progress.completed}/{snap.progress.total}"
        self.progress_text.value = line
        self.progress_text.visible = bool(line)
        elapsed = snap.elapsed()
        times = []
        if elapsed is not None:
            times.append(f"Elapsed {format_duration(elapsed)}")
        if snap.is_active:
            eta = self.eta.update(snap.progress.completed, snap.progress.total)
            if eta is not None:
                times.append(f"ETA {max(1, int(round(eta / 60)))} min")
        self.time_text.value = " · ".join(times)
        self.time_text.visible = bool(times)
        self.error_text.value = snap.error or ""
        self.error_text.visible = bool(snap.error) and snap.state is JobState.FAILED
        from glossarion_mobile.services.notifications import chat_of
        from glossarion_mobile.ui.chat.cards import glossary_question

        reviewable = glossary_question(snap) is not None and chat_of(snap) is None
        self.review_button.visible = reviewable
        # a stopped name check has its findings so far (the review says it stopped early)
        self.names_button.visible = (self.review_names is not None and snap.state in (JobState.DONE, JobState.CANCELLED)
                                     and bool((snap.result or {}).get("glossary_name_reviews")))
        self.question_text.value = ("Waiting for your glossary decision — review it to continue" if reviewable else
                                    "Waiting for your glossary decision — answer it in the chat") if snap.question else ""
        self.question_text.color = ft.Colors.TERTIARY
        self.question_text.visible = bool(snap.question)
        active = snap.is_active
        self.stop_button.visible = active or snap.state is JobState.QUEUED
        if snap.state is JobState.QUEUED:
            self.stop_button.content, self.stop_button.icon = "Cancel", ft.Icons.CLOSE
        elif snap.state is JobState.STOPPING:
            self.stop_button.content, self.stop_button.icon = "Force stop", ft.Icons.HOURGLASS_BOTTOM
        else:
            self.stop_button.content, self.stop_button.icon = "Stop", ft.Icons.STOP_CIRCLE
        self.stop_button.disabled = snap.state is JobState.FORCE_STOPPING
        can_resume = snap.spec.resumable and snap.state in (JobState.INTERRUPTED, JobState.CANCELLED, JobState.FAILED) \
            and snap.started is not None and snap.resolution is None
        self.resume_button.visible = can_resume
        self.resume_button.content = "Retry" if snap.state is JobState.FAILED else "Resume"
        self.files_button.visible = (self.navigate is not None and self.file_ref is not None
                                     and self.files_target(snap) is not None)
        self._apply_library(snap)
        self._apply_progress_actions(snap)
        active_issue = snap.active_issue() if hasattr(snap, "active_issue") else None
        label = issue_label(active_issue) if active_issue else ""
        self.issue_chip.label = ft.Text(label)
        self.issue_chip.visible = bool(label)
        self.outputs_row.controls = [
            ft.Chip(label=ft.Text(os.path.basename(path)), leading=ft.Icon(ft.Icons.INSERT_DRIVE_FILE, size=16),
                    on_click=lambda e, p=path: self._on_output(p), key=f"job-output-{i}")
            for i, path in enumerate(snap.outputs)
        ]
        self.outputs_card.visible = bool(snap.outputs)

    def _refresh_requests(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_requests < REQUEST_REFRESH_S:
            return
        self._last_requests = now
        segments = self.service.request_segments(self.job_id)
        self.requests_card.visible = bool(segments)
        if not segments:
            text = ("Request cards appear as API requests start." if self.service.has_request_stream(self.job_id)
                    else "Request cards appear here when the shared request classifier is in this build; "
                         "the log below shows every request.")
            self._show_requests([ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                         color=ft.Colors.ON_SURFACE_VARIANT)], cards=[])
            self.requests_title.value = "Requests"
            return
        cards = [request_card_data(seg, i) for i, seg in enumerate(segments)][-MAX_REQUEST_CARDS:]
        self.requests_title.value = f"Requests ({len(segments)})"
        self._show_requests([self._request_card(card) for card in cards], cards=cards)

    def _show_requests(self, rows: list, *, cards: Sequence[RequestCardData]) -> None:
        """The rows in the box of ``JOB_REQUESTS_BOX_HEIGHT`` once their cards would not fit it, else in the
        plain Column at its natural height (owner 2026-10-31: the box left an empty area under fewer cards;
        Flet 1.0.3 has no maximum height, so which of the two shows is decided here, from
        ``request_card_height``). The switch happens about when the Column has reached the box's height, so
        the card hardly changes size then.

        v9.15.7 batch (owner: the log "scrolls past the bottom making it look like I'm passing scroll down";
        emulator: one frame with the Log card 100-300 dp lower each time a request started): a card added
        or grown above the Log grew the page, Flutter keeps the offset at layout and Flet's auto_scroll pin
        is a post-frame jump, so that frame was painted with the Log card pushed down (a shrink: past the
        page's end) before the pin. In the box only the box's own list moves; the page keeps its height, so
        a running job's box stays a box while its list does not get shorter. The few cards before the box
        fills can still move the Log card that way."""
        snap = self.snap
        running = snap is not None and not snap.is_terminal
        height = sum(request_card_height(card) for card in cards) + REQUEST_CARDS_SPACING * max(0, len(cards) - 1)
        stays_boxed = running and self.requests_box.height is not None and len(cards) >= len(self.requests_list.controls)
        boxed = height > JOB_REQUESTS_BOX_HEIGHT or stays_boxed
        shown = self.requests_list if boxed else self.requests_short
        (self.requests_short if boxed else self.requests_list).controls = []
        shown.controls = rows
        self.requests_column = shown
        self.requests_box.content = shown
        self.requests_box.height = JOB_REQUESTS_BOX_HEIGHT if boxed else None

    def _request_card(self, card: RequestCardData) -> ft.Control:
        header = [ft.Text(card.label, theme_style=ft.TextThemeStyle.LABEL_LARGE, expand=True, max_lines=2)]
        if card.phase:
            header.append(ft.Chip(label=ft.Text(str(card.phase).title()), visual_density=ft.VisualDensity.COMPACT))
        parts: list[ft.Control] = [ft.Row(header, spacing=6)]
        if card.tokens:
            parts.append(ft.Text(card.tokens, theme_style=ft.TextThemeStyle.LABEL_SMALL,
                                 color=ft.Colors.ON_SURFACE_VARIANT))
        if card.preview:
            parts.append(ft.Text(card.preview, max_lines=3, overflow=ft.TextOverflow.ELLIPSIS,
                                 theme_style=ft.TextThemeStyle.BODY_SMALL))
        return ft.Container(content=ft.Column(parts, spacing=4, tight=True), padding=10,
                            bgcolor=ft.Colors.SURFACE_CONTAINER, border_radius=tokens.RADII["field"],
                            key=f"request-{card.key}")

    # ---- lifecycle -----------------------------------------------------------------------------

    def did_show(self) -> None:
        refresh = getattr(self.service, "refresh_finished_progress", None)
        self._follow_newer_run()  # a run that took over while the page was not listening
        if callable(refresh) and self.snap is not None and self.snap.is_terminal:
            self._spawn(self._io(refresh, self.job_id))  # marks changed since it ended: "N QA failed" follows
        if self._unsubs or self.snap is None:
            return
        self._unsubs.append(self.service.subscribe(self._on_view))
        self._subscribe_lines()
        if not self.snap.is_terminal:
            self._device_task = self._spawn(self._follow_device_status(), remember=False)

    def _subscribe_lines(self) -> None:
        """``_on_lines`` on the shown log buffer (its requests refresh with every new line)."""
        if self.dispatcher is not None and self._log_buffer is not None and hasattr(self.dispatcher, "subscribe_log"):
            self._lines_unsub = self.dispatcher.subscribe_log(self._log_buffer, self._on_lines)

    def _follow_newer_run(self) -> bool:
        """Owner: after Stop and a new run of the same book, Back to this page still showed the stopped run (its
        log ending in "Stopped", its requests) while the job bar showed the new one. The page of a run that did not
        finish (stopped, failed, interrupted) that is open when a newer run takes this job over
        (``JobService.carried_into``: a run of the book that does its work, or its Resume, followed to the newest)
        shows that run from then on: its snapshot, title, requests, ETA and live log. A page opened by id on an
        entry that was carried on already shows that entry. True when it moved to another run (already applied)."""
        carried_into = getattr(self.service, "carried_into", None)
        if not callable(carried_into) or not self.job_id or getattr(self, "state_chip", None) is None:
            return False
        if self.snap is not None and self.snap.state is JobState.DONE:
            return False  # a finished run's page stays on it (its "N QA failed" follows the new run's work)
        newer = carried_into(self.job_id)
        if not newer or newer == self.job_id or newer == self._bound_carrier:
            return False
        snap = self.service.snapshot(newer)
        if snap is None:
            return False
        log.info("job page %s follows job %s, which carries it on", self.job_id, newer)
        self.job_id = newer
        self._bound_carrier = carried_into(newer)
        # what was kept per job
        self.eta = EtaEstimator()
        self._files_key = self._files_target = None
        self._library_key = self._library_found = self._library_task = None
        self._chat_book = None
        self._last_requests = 0.0
        # the header
        self.title = snap.title or "Job"
        self.title_text.value = snap.title
        from glossarion_mobile.ui.screens.jobs import is_instance_job

        self.instance_chip.label = ft.Text(instance_label(snap))
        self.instance_chip.visible = is_instance_job(snap)
        if self.app_bar_title is not None:
            self.app_bar_title.value = self.title
            self._update_control(self.app_bar_title)
        # the live log: the new run's buffer only (the console drops the old lines and subscriptions)
        self._show_buffer(self._buffer())
        self._apply(snap)
        self.requests_box.height = None  # the new run's cards decide whether they need the box
        self._refresh_requests(force=True)
        task = self._device_task
        if self._unsubs and not snap.is_terminal and (task is None or task.done()):
            self._device_task = self._spawn(self._follow_device_status(), remember=False)
        self._mark_dirty()
        return True

    def _show_buffer(self, buffer: LogBuffer) -> None:
        """The console and ``_on_lines`` on ``buffer`` instead of the shown one."""
        self._log_buffer = buffer
        lines_unsub, self._lines_unsub = self._lines_unsub, None
        if lines_unsub is not None:
            lines_unsub()
        self.console.set_buffer(buffer)
        if lines_unsub is not None:
            self._subscribe_lines()

    def _follow_live_buffer(self) -> None:
        """A queued job has no log buffer yet (the page showed its empty log file): its own once it starts."""
        live = self.service.log_buffer(self.job_id)
        if live is not None and live is not self._log_buffer and getattr(self, "console", None) is not None:
            self._show_buffer(live)

    def dispose(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs = []
        lines_unsub, self._lines_unsub = self._lines_unsub, None
        if lines_unsub is not None:
            lines_unsub()
        task, self._device_task = self._device_task, None
        if task is not None:
            task.cancel()

    def device_row(self) -> str:
        """The status beside the Log title: the on-device row while this job runs a request ('' otherwise)."""
        snap = self.snap
        if snap is None or snap.question or not snap.is_active:
            return ""
        # per job: '' for another instance's job that does not run on local/
        row = getattr(getattr(self, "service", None), "device_row", None)
        return str(row(snap.id, threads=True) or "") if callable(row) else on_device_row(threads=True)

    def apply_device_status(self) -> bool:
        """Show ``device_row`` beside the Log title; True when it changed."""
        row = self.device_row()
        if row == self.device_text.value:
            return False
        self.device_text.value = row
        self.device_status.visible = bool(row)
        return True

    async def _follow_device_status(self) -> None:
        """Read the on-device row every ``DEVICE_STATUS_SECONDS`` while the screen is shown and the job has not
        ended (the job notification's rate; the engine's row has no change events)."""
        while self._unsubs and self.snap is not None and not self.snap.is_terminal:
            if self.apply_device_status():
                self._update_device_status()
            await asyncio.sleep(DEVICE_STATUS_SECONDS)
        if self.apply_device_status():
            self._update_device_status()

    def _update_device_status(self) -> None:
        """Send only the status (not the page: a whole-page refresh every second would re-pin its end)."""
        self._update_control(self.device_status)

    def _update_control(self, control: Any) -> None:
        """Send ``control`` alone (batched on the loop when the dispatcher is bound)."""
        dispatcher = self.dispatcher
        try:
            if dispatcher is not None and getattr(dispatcher, "bound", False) and hasattr(dispatcher, "mark_dirty"):
                dispatcher.mark_dirty(control)
            elif getattr(control, "page", None) is not None:
                control.update()
        except Exception:
            pass

    def _on_view(self, view: Any) -> None:
        if self._follow_newer_run():  # also while hidden under another page: Back shows the new run
            return
        snap = view.find(self.job_id)
        if snap is None:
            return
        self._follow_live_buffer()
        self._apply(snap)
        self._refresh_requests(force=snap.is_terminal)
        self._mark_dirty()

    def _on_requests_toggle(self, e: Any) -> None:
        from glossarion_mobile.ui.chat.cards import tile_opened

        value = tile_opened(e)
        if value is not None:
            self.requests_tile.expanded = value  # open, its cards repaint with every new log line (_on_lines)
            if value:
                self._refresh_requests(force=True)
                self._mark_dirty()

    def _on_lines(self, lines: Any, gap: int) -> None:
        before = self.requests_title.value
        self._refresh_requests()
        if self.requests_title.value != before or self.requests_tile.expanded:
            self._mark_dirty()

    def _mark_dirty(self) -> None:
        body = self.body
        if body is None:
            return
        self._repin_page_end()
        dispatcher = self.dispatcher
        try:
            if dispatcher is not None and dispatcher.on_loop_thread() and getattr(dispatcher, "bound", False):
                dispatcher.mark_dirty(body)
            elif getattr(body, "page", None) is not None:
                body.update()
        except Exception:
            pass

    # ---- actions --------------------------------------------------------------------------------

    def _notify(self, text: str) -> None:
        if self.notify is not None:
            self.notify(text)

    def _on_stop(self, e: Any = None) -> None:
        snap = self.snap
        if snap is None:
            return
        if snap.state is JobState.QUEUED:
            self.service.cancel_queued(snap.id)
            return
        self.service.request_stop(snap.id)

    def open_review(self) -> Any:
        """Review glossary: the approval sheet (✏️ Edit · ✓ Yes · ■ No) for the job's pending question."""
        from glossarion_mobile.ui.chat.cards import GlossaryReviewSheet, glossary_preview, glossary_question

        snap = self.service.snapshot(self.job_id) or self.snap
        question = glossary_question(snap)
        if question is None:
            self._notify("The job is not waiting for a glossary decision")
            return None
        path = str((question.get("data") or {}).get("path") or "")
        question_id = str(question.get("id") or "")

        def answer(accepted: bool) -> None:  # a refusal stops the job: its state line shows it (no pop-up)
            self.service.answer(question_id, bool(accepted))

        def edit(file_path: str) -> None:
            if self.review_sheet is not None:
                self.review_sheet.close()
            if self.navigate is not None and self.file_ref is not None:
                from glossarion_mobile.ui.tools.text_editor import request_open

                fid = self.file_ref(file_path)
                request_open(fid)
                self.navigate("tools.text", {"fid": fid})

        try:
            info = glossary_preview(path)
        except Exception:
            info = None
        self.review_sheet = GlossaryReviewSheet(path=path, info=info, on_answer=answer,
                                                on_edit=edit if self.file_ref is not None else None,
                                                title=f"{snap.title} · glossary ready")
        return self.review_sheet.show(self.page)

    def _on_resume(self, e: Any = None) -> None:
        snap = self.snap
        if snap is None:
            return
        new_id = self.service.resume(snap.id)
        if new_id is None:
            self._notify("This job can no longer be resumed")
            return
        if self.navigate is not None:
            self.navigate("jobs.detail", {"jid": new_id})

    def files_target(self, snap: Optional[JobSnapshot]) -> Optional[tuple]:
        """``(root, folder)`` the Files button opens: a chat job's persisted ``Direct Text/<chat>/Attachments/
        <stem>`` workspace (its pipeline folder lives in the run root under the data folder, outside the
        file browser's roots, and a finished run's root is deleted), else the job's output folder when a
        root contains it; None hides the button."""
        if snap is None:
            return None
        folder = snap.output_dir or next(iter(snap.output_dirs.values()), None)
        key = (snap.id, folder, str(snap.state))
        if key == self._files_key:
            return self._files_target
        target: Optional[tuple] = None
        roots = None
        if self.roots is not None:
            try:
                roots = dict(self.roots() or {})
            except Exception:
                roots = {}
        from glossarion_mobile.ui.screens.files import root_for

        origin = snap.spec.origin or {}
        if origin.get("type") == "chat" and self.chat_workspace is not None:
            try:
                workspace = self.chat_workspace(snap) or ""
            except Exception:
                log.debug("chat workspace lookup failed", exc_info=True)
                workspace = ""
            if workspace:
                root = root_for(workspace, roots, ("chats", "output")) if roots is not None else "chats"
                if root:
                    target = (root, workspace)
        if target is None and folder:
            root = root_for(str(folder), roots) if roots is not None else "output"
            if root:
                target = (root, str(folder))
        self._files_key, self._files_target = key, target
        return target

    def _on_files(self, e: Any = None) -> None:
        snap = self.snap
        if snap is None or self.navigate is None or self.file_ref is None:
            return
        target = self.files_target(snap)
        if target is not None:
            self.navigate("tools.files.folder", {"root": target[0], "fid": self.file_ref(target[1])})

    @staticmethod
    def _library_bid(snap: JobSnapshot) -> Optional[str]:
        origin = snap.spec.origin or {}
        return str(origin["bid"]) if origin.get("type") == "library" and origin.get("bid") else None

    @staticmethod
    def _progress_folder(snap: JobSnapshot) -> Optional[str]:
        folder = snap.output_dir or next(iter(snap.output_dirs.values()), None)
        if not folder and snap.kind == "qa_scan":
            from glossarion_mobile.job_kinds.qa import normalize_targets

            targets = normalize_targets(snap.spec.params or {}, snap.spec.inputs, with_flags=True)
            folder = next((path for path, _source, direct in targets if not direct), None)
        if not folder and snap.kind == "glossary_names" and len(snap.spec.inputs) == 1:
            folder = snap.spec.inputs[0]
        return folder

    def _apply_progress_actions(self, snap: JobSnapshot) -> None:
        has_book = bool(self._library_bid(snap) or self._library_found)
        has_folder = bool(self._progress_folder(snap))
        self.progress_button.visible = (has_book and self.navigate is not None
                                        or has_folder and self.open_progress is not None)
        failed = int(getattr(snap.progress, "failed", 0) or 0)
        self.qa_chip.visible = failed > 0 and not snap.is_active and (has_book or has_folder)
        self.qa_chip.label = ft.Text(f"{failed} QA failed")

    def _on_progress(self, failed: bool = False) -> Any:
        """Progress / "N QA failed": a Library book opens Book › Chapters (filtered on failures for the
        chip, QA report's link), any other workspace the Progress manager over the output folder; a
        glossary job, or a job still in its glossary stage, its Glossary Progress (``progress_view``)."""
        snap = self.snap
        if snap is None:
            return None
        bid = self._library_bid(snap) or getattr(self, "_library_found", None)
        glossary = not failed and progress_view(snap) == "glossary"
        if bid is not None and self.navigate is not None:
            query = {"tab": "chapters", "filter": "failed"} if failed else {"tab": "glossary" if glossary else "chapters"}
            try:
                return self.navigate("library.book", {"bid": bid}, query)
            except TypeError:
                return self.navigate("library.book", {"bid": bid})
        folder = self._progress_folder(snap)
        if folder and self.open_progress is not None:
            return self.open_progress(str(folder), glossary=True) if glossary else self.open_progress(str(folder))
        self._notify("No output folder for this job")
        return None

    # ---- Library (hotfix 3 issue 2) ----------------------------------------------------------------

    @staticmethod
    def _origin_book(snap: JobSnapshot) -> Optional[str]:
        """The Library book a job was started for: ``origin['bid']`` (a Library, Book page, Reader or Tools job
        of one book; a chat's "Save to: Library" run of an attached Library book)."""
        origin = snap.spec.origin or {}
        return str(origin["bid"]) if origin.get("bid") else None

    @staticmethod
    def library_sources(snap: JobSnapshot) -> list:
        """The book files a job works on (``services.jobs.job_target``: a chat attachment send's attached file,
        a translation's or glossary run's input, never a typed-text chat's temporary input) that the Library keeps
        as a book's raw (``chat_view.is_book_file``)."""
        target = job_target(snap.spec)
        if target is None:
            return []
        from glossarion_mobile.ui.chat.chat_view import is_book_file

        paths = sorted({str(key).split("::", 1)[0] for key in target.keys})  # a chapter job: <book>::<chapter>
        return [path for path in paths if is_book_file(path)]

    def chat_book(self, snap: JobSnapshot) -> bool:
        """A chat's own run over a book attachment (``direct_text``): translated in the chat's Attachments
        folder, it moves into the Library by itself once the translation finished (``ChatFeature.auto_migrate``),
        so until then its Library button waits. Not a chat's "Save to: Library" run (a ``translate`` job whose
        workspace is on the Library's In progress shelf from the start) nor a glossary job started from a chat:
        their workspace is looked up like any other job's. Kept per job (its spec never changes; every progress
        update repaints the button)."""
        cached = self._chat_book
        if cached is not None and cached[0] == snap.id:
            return cached[1]
        origin = snap.spec.origin or {}
        result = origin.get("type") == "chat" and snap.kind == "direct_text" and bool(self.library_sources(snap))
        self._chat_book = (snap.id, result)
        return result

    def library_folders(self, snap: JobSnapshot) -> list:
        """Blocking: the workspace folders the job's Library book is looked up by: a chat job's persisted
        workspace (``chat_workspace``: its ``Attachments/<stem>`` folder, or the Library folder it moved to), then
        the job's output folders (not a chat run's own: its run root, deleted when the run ends)."""
        folders: list = []
        origin = snap.spec.origin or {}
        if origin.get("type") == "chat" and self.chat_workspace is not None:
            try:
                folders.append(str(self.chat_workspace(snap) or ""))
            except Exception:
                log.debug("chat workspace lookup failed", exc_info=True)
        if snap.kind != "direct_text":
            folders.append(str(snap.output_dir or ""))
            folders.extend(str(folder or "") for folder in (snap.output_dirs or {}).values())
        if snap.kind == "glossary_names" and len(snap.spec.inputs) == 1:
            folders.append(snap.spec.inputs[0])
        out: list = []
        seen: set = set()
        for folder in folders:
            key = os.path.normcase(os.path.abspath(folder)) if folder else ""
            if key and key not in seen:
                seen.add(key)
                out.append(folder)
        return out

    async def find_library_book(self, snap: JobSnapshot) -> Optional[str]:
        """The Library id of the job's book (None: it is not on the Library shelf): its origin book; else the
        Library book whose workspace is the job's (``library_folders`` through ``library_book``: a chat book
        once the chat moved it into the Library, a Tools job over a Library book's workspace); else the book
        whose raw file the job works on (``library_sources`` through ``library_source``: a chat attachment
        that is a Library book). A chat book still being translated (``chat_book``) is only looked up by its
        file: its workspace is in the chat's Attachments folder until the run ends."""
        bid = self._origin_book(snap)
        if bid:
            return bid
        waiting = self.chat_book(snap) and not snap.is_terminal
        if self.library_book is not None and not waiting:
            for folder in await self._io(self.library_folders, snap):
                try:
                    bid = await self.library_book(folder)
                except Exception:
                    log.debug("the Library lookup of %s failed", folder, exc_info=True)
                    bid = None
                if bid:
                    return str(bid)
        if self.library_source is not None:
            for source in self.library_sources(snap):
                try:
                    bid = await self.library_source(source)
                except Exception:
                    log.debug("the Library lookup of %s failed", source, exc_info=True)
                    bid = None
                if bid:
                    return str(bid)
        return None

    @staticmethod
    def _library_state_key(snap: JobSnapshot) -> tuple:
        dirs = tuple(sorted(str(folder or "") for folder in (snap.output_dirs or {}).values()))
        return snap.id, str(getattr(snap.state, "value", snap.state)), str(snap.output_dir or ""), dirs

    def _apply_library(self, snap: JobSnapshot) -> None:
        """The Library button: shown once the job's book is known (its origin book, or what the lookup found);
        a chat book shows it from the start, enabled also while it is translated or not compiled yet (hotfix 5,
        owner: "should still jump to the library overview of the attachment regardless of the attachment being
        compiled or not, since it exists for in progress attachments"): a tap looks the book up again (its raw
        file is on the Library's shelf from the run's start). Hidden for every other job (a typed-text chat, a
        Tools job without a Library book). A new job state starts a new lookup (``resolve_library``)."""
        key = self._library_state_key(snap)
        if key != self._library_key:
            self._library_key = key
            self._library_found = self._origin_book(snap)
            if self._library_found is None:
                self._spawn(self.resolve_library(snap, key))
        chat_book = self.chat_book(snap)
        self.library_button.visible = self.navigate is not None and (self._library_found is not None or chat_book)
        self.library_button.disabled = False
        self.library_reason.visible = False

    async def resolve_library(self, snap: Optional[JobSnapshot] = None, key: Any = None) -> Optional[str]:
        """Look the job's Library book up (``find_library_book``) and show the answer, unless the job moved on
        to another state meanwhile (that state's own lookup decides). One lookup at a time: a tap waits for
        the running one (``_on_library``)."""
        snap = snap if snap is not None else self.snap
        if snap is None:
            return None
        key = key if key is not None else self._library_state_key(snap)
        try:
            bid = await self.find_library_book(snap)
        except Exception:
            log.debug("the Library lookup of job %s failed", snap.id, exc_info=True)
            bid = None
        if key != self._library_key:
            return bid
        self._library_found = bid
        if self.snap is not None and getattr(self, "library_button", None) is not None:
            self._apply_library(self.snap)
            self._apply_progress_actions(self.snap)
            self._mark_dirty()
        return bid

    async def _on_library(self, e: Any = None) -> Optional[str]:
        """Library: the Book page of the job's book, pushed over this page (Back returns here). A book that was
        not found before is looked up again now, while it is translated too (hotfix 5; a finished chat book
        moves into the Library after its run ended). One lookup at a time (``ChatFeature.library_book`` does not
        wait for a Library scan that is already running, it answers from the stale shelf): the tap first waits
        for the running lookup (the job state's own, or a first tap's) and looks again only when that found
        nothing."""
        snap = self.snap
        if snap is None or self.navigate is None:
            return None
        bid = self._library_found
        if bid is None:
            task = self._library_task
            if task is not None and not task.done():
                await asyncio.wait({task})
                bid = self._library_found
            if bid is None:
                task = self._spawn(self.resolve_library(snap))
                bid = (await task) if task is not None else None
        if not bid:
            from glossarion_mobile.ui.chat.cards import LIBRARY_WAIT_REASON

            self._notify(NOT_IN_LIBRARY if snap.state is JobState.DONE else LIBRARY_WAIT_REASON)
            return None
        self.navigate("library.book", {"bid": bid})
        return bid

    async def _io(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self.run_io is not None:
            return await self.run_io(fn, *args)
        return await asyncio.to_thread(fn, *args)

    def _spawn(self, coro: Any, remember: bool = True) -> Any:
        """Run ``coro`` on the UI loop (the dispatcher keeps a reference); closed when there is no loop (a
        screen built outside the app). ``remember``: it is the Library lookup (``_library_task``)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return None
        dispatcher = self.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False) and hasattr(dispatcher, "spawn"):
            task = dispatcher.spawn(coro)
        else:
            task = asyncio.ensure_future(coro)
        if remember:
            self._library_task = task
        return task

    def _open_origin(self, e: Any = None) -> None:
        if self.snap is None or self.navigate is None:
            return
        origin = origin_route(self.snap)
        if origin is not None:
            self.navigate(origin[0], origin[1])

    def _on_output(self, path: str) -> Optional[ActionSheet]:
        if self.files is None or self.page is None:
            return None
        sheet = export_sheet(self.files, path, page=self.page, notify=self.notify, tablet=self.tablet)
        sheet.show(self.page)
        return sheet

    async def _on_share_log(self, e: Any = None) -> None:
        if self.files is None:
            return
        path = self.service.job_log_path(self.job_id)
        if not os.path.isfile(path) or not await self.files.share([path], title=f"{self.title} log"):
            self._notify("No log file to share")


def export_sheet(files: Any, path: str, *, page: Any, notify: Optional[Callable[..., Any]] = None,
                 tablet: bool = False, extra: Sequence[ActionItem] = ()) -> ActionSheet:
    """ExportSheet (UI_SPEC §5.5): Share · Save to… · Save to Downloads · Show in Files."""

    def say(text: str) -> None:
        if notify is not None:
            notify(text)

    async def run(option_id: str, confirmed: bool = False) -> None:
        result = await files.export(option_id, path, confirmed=confirmed)
        if option_id == "save":
            if getattr(result, "needs_confirm", False):
                from glossarion_mobile.ui.components.dialogs import ConfirmDialog

                size_mb = getattr(result, "size", 0) / (1024 * 1024)
                ConfirmDialog(title="Save a large file?", body=f"{os.path.basename(path)} is {size_mb:.0f} MB.",
                              confirm_label="Save", on_confirm=lambda: run("save", True)).show(page)
                return
            if getattr(result, "error", None):
                say(f"Save failed: {result.error}")
        elif option_id == "downloads" and not result:
            say("Saving to Downloads failed")
        elif option_id == "files" and not result:
            say("Could not open the Files app")

    items = [
        ActionItem(option.label, (lambda oid=option.id: run(oid)), icon=option.icon,
                   disabled_reason=option.disabled_reason, key=f"export-{option.id}")
        for option in files.export_options(path)
    ]
    items.extend(extra)
    return ActionSheet(items, title=os.path.basename(path), tablet=tablet)
