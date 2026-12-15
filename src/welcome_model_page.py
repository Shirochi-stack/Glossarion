"""The desktop welcome dialog's model page: a compact Sign in · API key · Local choice.

Modelled on the mobile welcome's first page (sign-ins, your own key, a model on your PC), without on-device
models. ``WelcomeModelPage(owner)`` is the page widget ``TranslatorGUI._show_glossary_mode_welcome`` adds;
everything it does goes through the main window's own controls, so nothing here is a second implementation:

* **Sign in** - the main window's sign-in buttons' handlers (``_authgpt_login_clicked`` ...; Arena's shared
  login controls): a row sets a model of that route from the user's model list first (the route's login
  needs it), then starts that sign-in; the cell mirrors the main window button's state.
* **API key** - a provider (``model_options.catalog_provider_for_model`` over the model list), a model and
  the key, saved into the main window's Model field and API Key field and written with ``save_config``
  (the key is never logged). "Multiple keys…" opens the Multi API Key Manager.
* **Local** - Ollama: the system check (``ollamapull.get_status`` and the Ollama dialog's
  ``_hardware_status``), a short list of suggested ``ollamapull/`` models from
  ``model_options.LOCAL_CHAT_MODEL_TAGS`` with a fit hint (``hf_search_core.fit_hint``), the route's own
  🦙 Load Ollama / Ollama Settings button (``OllamaRouteButtonController``) and "Search Hugging Face…"
  (``hf_search_dialog``).

The long provider-prefix card list is gone: one line says that any model can be typed with a provider
prefix and that Model Manager lists them.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any, Optional

from PySide6.QtCore import QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)


class CurrentPageStack(QStackedWidget):
    """A stack as tall as the page it shows: QStackedWidget sizes to its tallest page (its minimum too), so the short
    Sign in tab, and the welcome dialog's short model page, were left with a block of empty space under them."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.currentChanged.connect(lambda _i: self.updateGeometry())

    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        if current is None:
            return super().sizeHint()
        return current.sizeHint().expandedTo(current.minimumSize())

    def minimumSizeHint(self) -> QSize:
        current = self.currentWidget()
        if current is None:
            return super().minimumSizeHint()
        return current.minimumSizeHint().expandedTo(current.minimumSize())

    # QStackedLayout's height-for-width is the largest over EVERY page, and the parent layout asks the stack's layout
    # directly (QWidgetItem skips an overridden heightForWidth), so a word-wrapped tall page kept the window tall on a
    # short page even with the size hints above. Without height-for-width the parent sizes from the hints instead.
    def hasHeightForWidth(self) -> bool:
        return False

def use_icon_path() -> str:
    """The green-haired Halgakos of the Use buttons (ui_icons/use_button.png; the app icon when it is missing)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_icons", "use_button.png")
    if not os.path.isfile(path):
        from multi_api_key_manager import _halgakos_icon_path

        path = _halgakos_icon_path()
    return path


def _use_button() -> QPushButton:
    """A Use button: "Use" with the green-haired Halgakos (:func:`use_icon_path`) as its icon."""
    button = QPushButton("Use")
    try:
        from PySide6.QtGui import QIcon

        button.setIcon(QIcon(use_icon_path()))
    except Exception:
        pass
    return button


#: (key, label, model route prefix, main-window button attribute, its click handler; None: click the button)
SIGN_INS = (
    ("authgpt", "ChatGPT", "authgpt/", "authgpt_login_btn", "_authgpt_login_clicked"),
    ("authcd", "Claude", "authcd/", "authcd_login_btn", "_authcd_login_clicked"),
    ("google", "Gemini", "authgem/", "search_gemini_login_btn", "_search_gemini_login_clicked"),
    ("authgem", "Vertex (pay as you go)", "authgem-vertex/", "authgem_login_btn", "_authgem_login_clicked"),
    ("authgrok", "Grok", "authgrok/", "authgrok_login_btn", "_authgrok_login_clicked"),
    ("authnan", "NanoGPT", "authnan/", "authnan_login_btn", "_authnan_login_clicked"),
    ("authds", "DeepSeek", "authds/", "authds_login_btn", "_authds_login_clicked"),
    ("autharena", "Arena", "autharena/", "autharena_login_btn", None),
    ("ocagy", "OCAGY", "ocagy/", "ocagy_login_btn", "_ocagy_login_clicked"),
    ("antigravity", "Antigravity", "antigravity/", "antigravity_login_btn", "_antigravity_login_clicked"),
)
#: routes that work without an account: (label, model route prefix, the SIGN_INS login they reuse when signed in;
#: None: the route has no login at all)
KEYLESS = (("ChatGPT web chat", "authchatgpt/", "authgpt"), ("Google AI Mode", "search/gemini", "google"),
           ("NVIDIA free models", "authnd/", None))
#: sign-ins whose login button only adds accounts: Log out runs this main-window handler instead
LOG_OUT_HANDLERS = {"ocagy": "_ocagy_logout_clicked", "antigravity": "_antigravity_logout_clicked"}
#: Connect keys whose Signed-In Sessions provider has another name (the rest share theirs)
SESSION_KEYS = {"google": "search_gemini"}
#: how often the saved sign-ins are read again while the page shows (Signed-In Sessions polls as often)
STORED_POLL_MS = 3000
#: the main window's login-status refreshers run when the page opens (cheap token-store reads)
STATUS_REFRESHERS = ("_update_authgpt_login_status", "_update_authcd_login_status", "_update_authgrok_login_status",
                     "_update_authnan_login_status", "_update_authds_login_status",
                     "_update_search_gemini_login_status", "_update_ocagy_login_status",
                     "_update_authgem_login_status", "_update_antigravity_login_status")
#: API-key providers (``model_options`` catalog provider -> label), in the order the picker lists them
API_KEY_PROVIDERS = (
    ("openai", "OpenAI"), ("anthropic", "Anthropic"), ("gemini", "Google Gemini"), ("deepseek", "DeepSeek"),
    ("xai", "xAI Grok"), ("mistral", "Mistral"), ("openrouter", "OpenRouter (or/)"),
    ("literouter", "LiteRouter (lr/)"), ("electronhub", "ElectronHub (eh/)"), ("nanogpt", "NanoGPT (nan/)"),
    ("groq", "Groq (groq/)"), ("chutes", "Chutes (chutes/)"), ("nvidia", "NVIDIA (nd/)"),
    ("moonshot", "Moonshot / Kimi"), ("zhipu", "Zhipu GLM"), ("together", "Together (together/)"),
    ("fireworks", "Fireworks (fireworks/)"), ("sambanova", "SambaNova (sam/)"), ("cohere", "Cohere"),
)
#: model families of the curated Ollama tags the Local section suggests (translation-capable chat models)
SUGGESTED_FAMILIES = ("qwen3.5", "gemma4", "translategemma", "qwen3", "llama3.2", "mistral-nemo")
#: rough GGUF size of an Ollama default (Q4_K_M) tag per billion parameters, for the fit hint
_GB_PER_BILLION = 0.62
#: the suggestion while the PC's memory is not known yet (a 4B model runs on most PCs)
UNKNOWN_MEMORY_BILLIONS = 4
PREFIX_NOTE = ("💡 Any model can be typed in the Model field with a provider prefix (lr/, or/, eh/, nan/, ollama/ …); "
               "⚙ Model Manager lists the prefixes and lets you add your own.")

PAGE_STYLE = """
    QWidget#welcomeModelPage, QStackedWidget#welcomeModelStack, QWidget#welcomeModelTab { background: transparent; }
    QLabel { color: #e0e6f0; background: transparent; }
    QLabel[role="section"] { color: #80b8ff; font-weight: bold; font-size: 10pt; }
    QLabel[role="note"] { color: #9ca3af; font-size: 9pt; }
    QPushButton { background-color: #2d3748; color: white; border: 1px solid #5a6a80; border-radius: 4px;
                  padding: 4px 10px; font-size: 9pt; font-weight: bold; }
    QPushButton:hover { background-color: #4a5a70; border-color: #8090a8; }
    QPushButton:pressed { background-color: #1a202c; }
    QPushButton:disabled { background-color: #1a1a2a; color: #666; border-color: #333; }
    QPushButton[role="tab"] { padding: 6px 12px; font-size: 10pt; background-color: #1c2334; }
    QPushButton[role="tab"]:checked { background-color: #2f5f8f; border-color: #80b8ff; }
    QPushButton[signed="true"] { background-color: #1f5f3a; border-color: #4caf7a; }
    QPushButton[picked="true"] { border: 2px solid #80b8ff; }
    QLineEdit { background-color: #1c2334; color: white; border: 1px solid #4a5568; border-radius: 3px;
                padding: 3px 6px; }
    QLineEdit:focus { border-color: #5b9df6; }
    QComboBox { background-color: #1c2334; color: white; border: 1px solid #4a5568; border-radius: 3px;
                padding: 2px 6px; }
    QComboBox QAbstractItemView { background-color: #1c2334; color: #f0f0f0; selection-background-color: #2f5f8f; }
    QFrame[role="panel"] { background-color: rgba(17, 21, 32, 170); border: 1px solid rgba(255, 255, 255, 30);
                           border-radius: 6px; }
"""


def wrap_tip(text: str) -> str:
    """A tooltip that wraps at a readable width (Qt shows plain-text tooltips on one line)."""
    import html

    text = str(text or "")
    if not text or text.lstrip().startswith("<qt>"):
        return text
    return f"<qt><p style='white-space: normal; max-width: 36em; margin: 0;'>{html.escape(text)}</p></qt>"


def owner_text_signed_in(text: Any) -> bool:
    """A main-window login button's text says signed in: "✅ ChatGPT", or "➕ OCAGY (2)" (accounts it adds to)."""
    text = str(text or "")
    if text.startswith("✅"):
        return True
    match = re.match(r"➕.*\((\d+)\)\s*$", text)
    return bool(match and int(match.group(1)))


def read_stored_sign_ins(keys) -> dict:
    """Blocking: per sign-in key, the signed-in rows of every saved account of its route, read the way Signed-In
    Sessions reads them (``auth_sessions_tab.read_provider``). A route counts as signed in when any account is,
    also one the Model field does not use now (Arena's restored accounts, a Vertex slot) or before a click."""
    from auth_sessions_tab import read_provider

    result = {}
    for key in keys:
        rows = read_provider(SESSION_KEYS.get(key, key))
        # An account whose Google sign-in expired (antigravity/) needs a new sign-in.
        result[key] = [row for row in rows
                       if row.get("signed_in") and not row.get("error") and not row.get("expired")]
    return result


def _label(text: str, role: Optional[str] = None, wrap: bool = False) -> QLabel:
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    label.setWordWrap(wrap)
    return label


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)


def tag_billions(tag: str) -> Optional[float]:
    """Parameters (billions) an Ollama tag names: ``qwen3.5:9b`` -> 9, ``gemma4:e4b`` -> 4, ``qwen3:0.6b`` -> 0.6."""
    match = re.search(r":e?(\d+(?:\.\d+)?)b\b", str(tag or "").lower())
    return float(match.group(1)) if match else None


def suggested_tags(tags) -> list:
    """The curated tags of ``SUGGESTED_FAMILIES``, in the families' order then the catalog's."""
    out = []
    for family in SUGGESTED_FAMILIES:
        out.extend(t for t in tags if t.split(":", 1)[0] == family)
    return out


def pick_suggestion(tags, ram: Any = None, vram: Any = None) -> Optional[str]:
    """The largest suggested tag of the first family that fits the GPU, else system memory; else the smallest.
    Memory unknown: the family's tag nearest ``UNKNOWN_MEMORY_BILLIONS``."""
    import hf_search_core as hf

    if not tags:
        return None
    family = tags[0].split(":", 1)[0]
    pool = [t for t in tags if t.split(":", 1)[0] == family and tag_billions(t)]
    if pool and not (hf.count_int(ram) or hf.count_int(vram)):
        return min(pool, key=lambda t: abs(tag_billions(t) - UNKNOWN_MEMORY_BILLIONS))
    for wanted in ("gpu", "ram"):
        fitting = [t for t in pool if hf.fit_hint(tag_billions(t) * _GB_PER_BILLION * 1024 ** 3, ram, vram)[0] == wanted]
        if fitting:
            return max(fitting, key=tag_billions)
    return min(pool, key=tag_billions) if pool else tags[0]


def _job(operation, function):
    from ollama_settings_dialog import _OllamaJob

    return _OllamaJob(operation, function)


class WelcomeModelPage(QWidget):
    """Sign in · API key · Local, three compact tabs over one panel (see the module docstring)."""

    TABS = (("signin", "🔐 Sign in"), ("apikey", "🔑 API key"), ("local", "🦙 Local"))
    #: the page's height changed (another tab): the welcome dialog fits itself to it again
    size_changed = Signal()
    #: :func:`read_stored_sign_ins` finished in its thread
    stored_sign_ins_ready = Signal(object)

    def __init__(self, owner: Any, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.owner = owner
        # the Multi API Key Manager's model-field helpers (poll checks, auto-poll, 🌐 refresh) read the main
        # window as ``translator_gui``; the main window refreshes ``_model_field_pages`` after every catalog poll
        self.translator_gui = owner
        self._model_search_combos: list = []
        try:
            import weakref

            pages = getattr(owner, "_model_field_pages", None)
            if pages is None:
                pages = weakref.WeakSet()
                owner._model_field_pages = pages
            pages.add(self)
        except Exception:
            pass
        self.setObjectName("welcomeModelPage")
        self.setStyleSheet(PAGE_STYLE)
        self._jobs: dict = {}
        self._hardware: dict = {}
        self._ollama_status: Optional[dict] = None
        self.sign_in_buttons: dict = {}
        self.keyless_buttons: dict = {}
        self._sign_in_route: Optional[str] = None
        #: per field ("signin" / "key"), the provider whose models are polled before one is picked
        self._pending: dict = {}
        #: (field, route or provider) whose poll found no model: its unpolled first model is used, no new poll
        self._poll_fell_back: set = set()
        self.tab_buttons: dict = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 0)
        layout.setSpacing(6)
        layout.addWidget(_label("Pick how Glossarion reaches an AI model. You can change it any time in the "
                                "Model field.", "note", wrap=True))

        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.stack = CurrentPageStack()
        self.stack.setObjectName("welcomeModelStack")
        for index, (key, text) in enumerate(self.TABS):
            button = QPushButton(text)
            button.setProperty("role", "tab")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.tab_group.addButton(button, index)
            self.tab_buttons[key] = button
            tabs.addWidget(button)
        layout.addLayout(tabs)
        self.stack.addWidget(self._panel(self._build_sign_in()))
        self.stack.addWidget(self._panel(self._build_api_key()))
        self.stack.addWidget(self._panel(self._build_local()))
        layout.addWidget(self.stack)
        self.tab_group.idClicked.connect(self.show_tab)

        self.current_label = _label("", "note")
        self.current_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.current_label)
        layout.addWidget(_label(PREFIX_NOTE, "note", wrap=True))
        layout.addStretch(1)

        combo = getattr(owner, "model_combo", None)
        if combo is not None:
            combo.currentTextChanged.connect(self._show_current_model)
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(700)
        self._status_timer.timeout.connect(self._mirror_sign_ins)
        self._stored_signed: dict = {}
        self._stored_loading = False
        self.stored_sign_ins_ready.connect(self._receive_stored_sign_ins)
        self._stored_timer = QTimer(self)
        self._stored_timer.setInterval(STORED_POLL_MS)
        self._stored_timer.timeout.connect(self._load_stored_sign_ins)
        self._refresh_sign_in_status()
        self._show_current_model()
        self.show_tab(self._initial_tab())

    # ---- frame ---------------------------------------------------------------------------------

    @staticmethod
    def _panel(content: QWidget) -> QFrame:
        # the main window's sheet paints every QWidget #1e1e1e; the welcome gradient shows through instead
        content.setObjectName("welcomeModelTab")
        frame = QFrame()
        frame.setProperty("role", "panel")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.addWidget(content)
        lay.addStretch(1)  # the shorter tabs keep their rows at the top
        return frame

    def _initial_tab(self) -> int:
        model = self._model().lower()
        if model.startswith(("ollamapull/", "ollama/", "lmstudio/")):
            return 2
        if any(model.startswith(route) for _k, _l, route, _b, _h in SIGN_INS):
            return 0
        if model and self._api_key():
            return 1
        return 0

    def show_tab(self, index: int) -> None:
        index = max(0, min(int(index), self.stack.count() - 1))
        self.stack.setCurrentIndex(index)
        button = self.tab_group.button(index)
        if button is not None and not button.isChecked():
            button.setChecked(True)
        self.stack.updateGeometry()
        self.updateGeometry()
        self.size_changed.emit()
        if index == 2 and not self._jobs and self._ollama_status is None:
            self.refresh_local()

    def _model(self) -> str:
        combo = getattr(self.owner, "model_combo", None)
        if combo is not None:
            return str(combo.currentText() or "").strip()
        return str(getattr(self.owner, "model_var", "") or "").strip()

    def _set_model(self, model: str) -> None:
        combo = getattr(self.owner, "model_combo", None)
        if combo is not None and model:
            combo.setCurrentText(model)
        self._show_current_model()

    def _api_key(self) -> str:
        entry = getattr(self.owner, "api_key_entry", None)
        return str(entry.text() if entry is not None else "").strip()

    def _models(self) -> list:
        values = getattr(self.owner, "_model_all_values", None)
        if values:
            return [str(v) for v in values]
        combo = getattr(self.owner, "model_combo", None)
        return [combo.itemText(i) for i in range(combo.count())] if combo is not None else []

    def first_model(self, route: str) -> Optional[str]:
        """The current model when it is on ``route``, else the first model of the route in the model list, else
        in ``model_options``' catalog (the user's list may have none of the route); None when neither has one."""
        current = self._model()
        if current.lower().startswith(route):
            return current

        def first(models) -> Optional[str]:
            # a bare "authnan/" prefix entry names no model
            return next((m for m in models if m.lower().startswith(route)
                         and not (route.endswith("/") and m.lower() == route)), None)

        found = first(self._models())
        if found is None:
            try:
                from model_options import get_model_options

                found = first(get_model_options())
            except Exception:
                found = None
        return found

    def _no_model_note(self, route: str) -> None:
        self.current_label.setText(f"No {route} model found: type one in the Model field")

    def _show_current_model(self, *_args) -> None:
        model = self._model()
        text = f"Model now: {model}" if model else "No model selected yet"
        notes = [p["note"] for p in self._pending.values() if p.get("note")]
        self.current_label.setText(" · ".join([text] + notes))
        if hasattr(self, "provider_combo"):
            self._sync_key_model()
        if hasattr(self, "sign_in_model_combo"):
            self._sync_sign_in_model()

    # ---- Sign in -------------------------------------------------------------------------------

    def _build_sign_in(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)
        lay.addWidget(_label("Sign in with an AI subscription · no API key needed", "section"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)
        for index, (key, label, route, _attr, _handler) in enumerate(SIGN_INS):
            button = QPushButton(label)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(wrap_tip(f"Use a {route} model and sign in through your browser"))
            button.clicked.connect(lambda _c=False, k=key: self.sign_in(k))
            button.setContextMenuPolicy(Qt.CustomContextMenu)
            button.customContextMenuRequested.connect(lambda pos, k=key: self._sign_in_menu(k, pos))
            self.sign_in_buttons[key] = button
            grid.addWidget(button, index // 4, index % 4)
        for column in range(4):
            grid.setColumnStretch(column, 1)
        lay.addLayout(grid)
        lay.addWidget(_label("No account needed · sign-in optional", "section"))
        keyless = QHBoxLayout()
        keyless.setSpacing(6)
        for label, route, login in KEYLESS:
            button = QPushButton(label)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(wrap_tip(self._keyless_tip(route, login, False)))
            button.clicked.connect(lambda _c=False, r=route: self.use_keyless(r))
            button.setContextMenuPolicy(Qt.CustomContextMenu)
            button.customContextMenuRequested.connect(lambda pos, r=route, k=login: self._keyless_menu(r, k, pos))
            self.keyless_buttons[route] = button
            keyless.addWidget(button, 1)
        keyless.addStretch(2)
        lay.addLayout(keyless)
        from qt_widget_helpers import style_combo
        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        self.sign_in_model_label = _label("Model:", "note")
        model_row.addWidget(self.sign_in_model_label)
        self.sign_in_model_combo = QComboBox()
        self.sign_in_model_combo.setEditable(True)
        self.sign_in_model_combo.setInsertPolicy(QComboBox.NoInsert)
        style_combo(self.sign_in_model_combo)
        self.sign_in_model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        model_row.addWidget(self.sign_in_model_combo, 1)
        self.sign_in_use_button = _use_button()
        self.sign_in_use_button.setToolTip(wrap_tip("Put this model in the main window's Model field"))
        self.sign_in_use_button.clicked.connect(self.use_sign_in_model)
        model_row.addWidget(self.sign_in_use_button)
        self.sign_in_poll_button = QPushButton("🌐 Poll")
        self.sign_in_poll_button.setToolTip(wrap_tip("Refresh this provider's online model list now (✓ marks "
                                                     "models a poll confirmed within 7 days)"))
        self.sign_in_poll_button.clicked.connect(self.poll_sign_in_provider)
        model_row.addWidget(self.sign_in_poll_button)
        lay.addLayout(model_row)
        self._attach_model_field(self.sign_in_model_combo)
        lay.addWidget(_label("The browser opens the provider's own sign-in page; Glossarion never sees your password. "
                             "Signed in already? Pick the provider to choose its model; right-click it to log out.", "note", wrap=True))
        return page

    def route_models(self, route: str) -> list:
        """The route's models in the user's model list (``model_options``' catalog when the list has none)."""
        def of(models) -> list:
            return [m for m in models if m.lower().startswith(route) and not (route.endswith("/") and m.lower() == route)]

        found = of(self._models())
        if not found:
            try:
                from model_options import get_model_options

                found = of(get_model_options())
            except Exception:
                found = []
        return list(dict.fromkeys(found))

    def _routes(self) -> list:
        return [r for _k, _l, r, _a, _h in SIGN_INS] + [r for _l, r, _k in KEYLESS]

    def select_route(self, route: Optional[str], text: Optional[str] = None) -> None:
        """Show the route's models (only those: the box and its search) in the Model box and mark its button;
        ``text`` is the model the box shows (default: the Model field's when it is of the route, else the route's
        first ✓ model, else none while its poll runs)."""
        self._sign_in_route = route
        models = self.route_models(route) if route else []
        if text is None:
            current = self._model()
            if route and current.lower().startswith(route):
                text = current
            else:
                polled = self._polled(models)
                waiting = self._pending.get("signin", {}).get("route") == route
                text = polled[0] if polled else ("" if waiting or not models else models[0])
        self._set_field_models(self.sign_in_model_combo, models, text)
        enabled = route is not None
        for widget in (self.sign_in_model_label, self.sign_in_model_combo, self.sign_in_use_button,
                       self.sign_in_poll_button):
            widget.setEnabled(enabled)
        buttons = {r: self.sign_in_buttons[k] for k, _l, r, _a, _h in SIGN_INS}
        buttons.update(self.keyless_buttons)
        for button_route, button in buttons.items():
            picked = "true" if button_route == route else "false"
            if button.property("picked") != picked:
                button.setProperty("picked", picked)
                _repolish(button)

    def _sync_sign_in_model(self) -> None:
        """Follow the Model field: its route's button is picked and the Model box shows it."""
        current = self._model().lower()
        route = next((r for r in sorted(self._routes(), key=len, reverse=True) if current.startswith(r)), None)
        if route is not None and route != self._sign_in_route:
            self.select_route(route)
        elif route is not None and self.sign_in_model_combo.currentText() != self._model():
            self.sign_in_model_combo.setCurrentText(self._model())
        elif self._sign_in_route is None:
            self.select_route(None)

    def use_sign_in_model(self) -> Optional[str]:
        model = self.sign_in_model_combo.currentText().strip()
        if not model:
            return None
        self._set_model(model)
        from qt_widget_helpers import flash_saved
        flash_saved(self.sign_in_use_button, "✅ Set")
        return model

    def is_signed_in(self, key: str) -> bool:
        """The main window's button says signed in, or a saved account of the route is (:func:`read_stored_sign_ins`)."""
        return self._owner_signed_in(key) or bool(self._stored_signed.get(key))

    def _owner_signed_in(self, key: str) -> bool:
        owner_button = self._owner_button(key)
        return owner_text_signed_in(owner_button.text() if owner_button is not None else "")

    def _load_stored_sign_ins(self) -> None:
        """Read every route's saved sign-ins off the UI thread (decrypts the token stores)."""
        if self._stored_loading:
            return
        self._stored_loading = True
        keys = [row[0] for row in SIGN_INS]

        def work():
            try:
                result = read_stored_sign_ins(keys)
            except Exception:
                result = None
            try:
                self.stored_sign_ins_ready.emit(result)
            except RuntimeError:  # the page was closed meanwhile
                pass

        threading.Thread(target=work, daemon=True, name="Connect saved sign-ins").start()

    def _receive_stored_sign_ins(self, result) -> None:
        self._stored_loading = False
        if result is not None:
            self._stored_signed = result
            self._mirror_sign_ins()

    def _owner_button(self, key: str) -> Optional[QPushButton]:
        attr = next(a for k, _l, _r, a, _h in SIGN_INS if k == key)
        return getattr(self.owner, attr, None)

    def sign_in(self, key: str) -> bool:
        """Use a model of the route and show its models; start the main window's own sign-in for it unless it is
        signed in already (that button would sign out; Signed-In Sessions does that)."""
        _k, label, route, _attr, handler = next(row for row in SIGN_INS if row[0] == key)
        picked = self.choose_route_model(route, label, login=key)
        if self.is_signed_in(key):
            if picked:
                self._auto_poll(self.sign_in_model_combo)
            return True
        return self._run_owner_login(key)

    def choose_route_model(self, route: str, label: str, login: Optional[str] = None) -> Optional[str]:
        """Put the route's model in the Model field: the Model field's own when a poll confirmed it (✓), else the
        route's first ✓ model. None confirmed yet: poll the route first ("Polling…"; a sign-in route waits for its
        login, ``login`` None needs none) and pick after it; only a poll that confirms none falls back to an
        unpolled model (owner 2026-12-15). Returns the model picked now (None while the poll is pending)."""
        self._pending.pop("signin", None)
        models = self.route_models(route)
        polled = self._polled(models)
        current = self._model()
        if current.lower().startswith(route) and (current in polled or ("signin", route) in self._poll_fell_back):
            pick = current
        elif polled:
            pick = polled[0]
        elif ("signin", route) in self._poll_fell_back:
            pick = models[0] if models else None
        else:
            self._pending["signin"] = {"route": route, "label": label, "login": login, "model": route,
                                       "started": False, "note": ""}
            self.select_route(route, "")
            self._advance_pending()
            if "signin" in self._pending:  # polling, or waiting for the sign-in
                return None
            # no catalog to poll: picked at once (the fallback)
            current = self._model()
            return current if current.lower().startswith(route) else None
        if pick:
            self._set_model(pick)
        else:
            self._no_model_note(route)
        self.select_route(route)
        return pick

    def _run_owner_login(self, key: str) -> bool:
        """The main window's own login button for ``key``: it signs in, or (signed in) logs out after asking."""
        _k, label, _route, _attr, handler = next(row for row in SIGN_INS if row[0] == key)
        try:
            if handler is not None:
                getattr(self.owner, handler)()
            else:
                button = self._owner_button(key)
                if button is None:
                    return False
                button.click()
        except Exception as exc:  # the route's module is missing in this build
            self.sign_in_buttons[key].setToolTip(wrap_tip(f"{label} sign-in is unavailable: {exc}"))
            return False
        self._mirror_sign_ins()
        return True

    def log_out(self, key: str) -> bool:
        """Right-click > Log out on a signed-in provider (the main window's handler asks first)."""
        if not self.is_signed_in(key):
            return False
        handler = LOG_OUT_HANDLERS.get(key)
        if handler is not None:
            getattr(self.owner, handler)()
            self._mirror_sign_ins()
            return True
        if not self._owner_signed_in(key) and self._log_out_saved_account(key):
            return True
        return self._run_owner_login(key)

    def _log_out_saved_account(self, key: str) -> bool:
        """Log out a signed-in account the main window's button does not show (its slot is not the selected
        one): the same per-slot handlers Signed-In Sessions runs, which ask first."""
        rows = self._stored_signed.get(key) or []
        slot = rows[0].get("slot") if rows else None
        if slot is None:
            return False
        if key == "autharena":
            controls = getattr(self.owner, "autharena_controls", None)
            if controls is None:
                return False
            if not controls.accounts_ready:
                controls.saved_accounts = [row["account"] for row in rows if row.get("account")]
            controls.toggle(slot, prompt_parent=self.window())
        elif callable(getattr(self.owner, "_sign_in_session_slot", None)):
            self.owner._sign_in_session_slot(SESSION_KEYS.get(key, key), slot)
        else:
            return False
        self._mirror_sign_ins()
        return True

    def _sign_in_menu(self, key: str, pos, button: Optional[QPushButton] = None, on_sign_in=None) -> None:
        from PySide6.QtWidgets import QMenu

        button = button or self.sign_in_buttons[key]
        menu = QMenu(button)
        signed = self.is_signed_in(key)
        log_out = menu.addAction("🚪 Log out")
        log_out.setEnabled(signed)
        sign_in = menu.addAction("🔐 Sign in")
        sign_in.setEnabled(not signed)
        chosen = menu.exec(button.mapToGlobal(pos))
        if chosen is log_out:
            self.log_out(key)
        elif chosen is sign_in:
            (on_sign_in or self.sign_in)(key)

    def _keyless_tip(self, route: str, login: Optional[str], signed: bool) -> str:
        if login is None:
            return f"Use a {route} model. No account or API key: NVIDIA Build's free models."
        reused = next(f"{lab} ({r})" for k, lab, r, _a, _h in SIGN_INS if k == login)
        if signed:
            return (f"Use a {route} model. Signed in: it uses your {reused} login. Right-click to log out.")
        return (f"Use a {route} model. Works without signing in; sign in to {reused} and it uses that login. "
                "Right-click to sign in.")

    def _keyless_menu(self, route: str, login: str, pos) -> None:
        """Right-click on a keyless route: log out of / sign in to the login it reuses (the model stays)."""
        if login is None:  # nothing to sign in to
            return
        self._sign_in_menu(login, pos, self.keyless_buttons[route], on_sign_in=self._run_owner_login)

    def use_keyless(self, route: str) -> Optional[str]:
        label = next(lab for lab, r, _k in KEYLESS if r == route)
        model = self.choose_route_model(route, label)  # no sign-in needed: polls at once when no model is ✓
        if model:
            self._auto_poll(self.sign_in_model_combo)
        return model

    def _refresh_sign_in_status(self) -> None:
        for name in STATUS_REFRESHERS:
            refresher = getattr(self.owner, name, None)
            if callable(refresher):
                try:
                    refresher()
                except Exception:
                    pass
        self._mirror_sign_ins()

    def _mirror_sign_ins(self) -> None:
        """Each cell shows the main window button's state: ✓ when signed in, ⏳ while signing in."""
        for key, label, route, _attr, _handler in SIGN_INS:
            button = self.sign_in_buttons[key]
            owner_button = self._owner_button(key)
            text = str(owner_button.text() if owner_button is not None else "")
            signed = self.is_signed_in(key)
            waiting = text.startswith("⏳")
            button.setText(("✓ " if signed else "⏳ " if waiting else "") + label)
            if owner_button is not None and owner_button.toolTip():
                tip = owner_button.toolTip()
                if signed and "log out" not in tip.lower():
                    if tip.rstrip().endswith("</p></qt>"):  # a wrapped tip: inside its paragraph
                        tip = tip.rstrip()[:-len("</p></qt>")] + " Right-click to log out.</p></qt>"
                    else:
                        tip += " Right-click to log out."
                tip = wrap_tip(tip)
                if button.toolTip() != tip:
                    button.setToolTip(tip)
            if signed and not owner_text_signed_in(text):  # signed in through a saved account the button omits
                names = ", ".join(row.get("detail") or (f"#{row['slot']}" if row.get("slot") is not None else "")
                                  for row in self._stored_signed.get(key, []))
                tip = wrap_tip(f"Signed in{': ' + names if names.strip(', ') else ''}. Pick it to choose a {route} "
                               "model; right-click to log out.")
                if button.toolTip() != tip:
                    button.setToolTip(tip)
            if (button.property("signed") == "true") != signed:
                button.setProperty("signed", "true" if signed else "false")
                _repolish(button)
        for label, route, login in KEYLESS:  # their routes reuse a sign-in: shown signed in when it is
            button = self.keyless_buttons[route]
            signed = login is not None and self.is_signed_in(login)
            button.setText(("✓ " if signed else "") + label)
            tip = wrap_tip(self._keyless_tip(route, login, signed))
            if button.toolTip() != tip:
                button.setToolTip(tip)
            if (button.property("signed") == "true") != signed:
                button.setProperty("signed", "true" if signed else "false")
                _repolish(button)
        pending = self._pending.get("signin")
        if pending and not pending["started"] and pending["login"] and self.is_signed_in(pending["login"]):
            self._advance_pending()  # the sign-in it waited for finished: poll now

    # ---- API key -------------------------------------------------------------------------------

    def _build_api_key(self) -> QWidget:
        from qt_widget_helpers import style_combo

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)
        lay.addWidget(_label("Use your own API key", "section"))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.provider_combo = QComboBox()
        style_combo(self.provider_combo)
        self.provider_combo.setMinimumWidth(170)
        row.addWidget(self.provider_combo)
        self.key_model_combo = QComboBox()
        self.key_model_combo.setEditable(True)
        self.key_model_combo.setInsertPolicy(QComboBox.NoInsert)
        style_combo(self.key_model_combo)
        row.addWidget(self.key_model_combo, 1)
        lay.addLayout(row)
        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self.key_edit = QLineEdit(self._api_key())
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("Paste your API key")
        key_row.addWidget(self.key_edit, 1)
        self.show_key_button = QPushButton("Show")
        self.show_key_button.setCheckable(True)
        self.show_key_button.toggled.connect(lambda on: (
            self.key_edit.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password),
            self.show_key_button.setText("Hide" if on else "Show")))
        key_row.addWidget(self.show_key_button)
        self.save_key_button = QPushButton("💾 Save")
        self.save_key_button.clicked.connect(self.save_api_key)
        key_row.addWidget(self.save_key_button)
        self.multi_keys_button = QPushButton("🔑 Multiple keys…")
        self.multi_keys_button.setToolTip(wrap_tip("Open the Multi API Key Manager (key pools and rotation)"))
        self.multi_keys_button.clicked.connect(self.open_multi_keys)
        key_row.addWidget(self.multi_keys_button)
        lay.addLayout(key_row)
        lay.addWidget(_label("Saved into the main window's Model and API Key fields.", "note", wrap=True))
        self._fill_providers()
        self.provider_combo.currentIndexChanged.connect(lambda _i: self._fill_key_models(user=True))
        self.key_model_combo._catalog_key_entry = self.key_edit  # its auto-poll uses the key typed here
        self._attach_model_field(self.key_model_combo)
        self._fill_key_models()  # again: the search now lists only the provider's models
        # a provider waiting for its key polls once the key is typed
        self._key_typed_timer = QTimer(self)
        self._key_typed_timer.setSingleShot(True)
        self._key_typed_timer.setInterval(800)
        self._key_typed_timer.timeout.connect(self._advance_pending)
        self.key_edit.textEdited.connect(self._key_typed)
        return page

    # ---- model fields: the main Model field's checks and polls ---------------------------------

    def _attach_model_field(self, combo: QComboBox) -> None:
        """The main Model field's search, ✓ poll checks and catalog auto-poll on ``combo``."""
        try:
            from multi_api_key_manager import MultiAPIKeyDialog

            MultiAPIKeyDialog._attach_model_autofill(self, combo, model_values=self._models())
        except Exception:
            pass

    def _mark_polled(self, combo: QComboBox) -> None:
        """✓ marks on the box and its search popup. "Hide unpolled models" hides the unpolled ones, except in a box
        with no polled model at all: it lists them rather than open empty (owner 2026-12-16, OpenAI's dropdown was
        empty with no OpenAI model polled)."""
        if combo not in self._model_search_combos:
            return
        try:
            from multi_api_key_manager import MultiAPIKeyDialog

            keys, icon, hide = MultiAPIKeyDialog._current_model_poll_state(self)
        except Exception:
            return
        if hide and not self._polled([combo.itemText(i) for i in range(combo.count())]):
            hide = False
        update = getattr(getattr(combo, "_model_completer_proxy", None), "set_polled_state", None)
        if callable(update):
            update(keys, icon, hide)
        try:
            MultiAPIKeyDialog._apply_model_combo_poll_rows(combo, keys, icon, hide)
        except Exception as exc:
            logging.getLogger(__name__).debug("poll marks on a Connect model box: %s", exc)

    def _refresh_model_poll_markers(self) -> None:
        """Called by the main window after a catalog poll."""
        live = []
        for combo in list(self._model_search_combos):
            try:
                combo.count()
            except RuntimeError:  # deleted
                continue
            live.append(combo)
        self._model_search_combos = live
        for combo in live:
            self._mark_polled(combo)

    def _set_all_model_poll_borders_active(self, active: bool) -> None:
        """Called by the main window when a catalog poll ends (also one that failed)."""
        from multi_api_key_manager import MultiAPIKeyDialog

        MultiAPIKeyDialog._set_all_model_poll_borders_active(self, active)
        if not active and self._pending:
            # after the main window has passed on the new model list (same event)
            QTimer.singleShot(0, self, lambda: self._resolve_pending(finished=True))

    def _refresh_model_catalog_choices(self) -> None:
        """Called by the main window after a catalog poll: the new models, each box keeping only its provider's
        (the key manager's version would put the whole list in them)."""
        if self._sign_in_route:
            self._set_field_models(self.sign_in_model_combo, self.route_models(self._sign_in_route),
                                   self.sign_in_model_combo.currentText())
        self._provider_models = self.provider_models()
        self._set_field_models(self.key_model_combo, self._provider_models.get(self.provider_combo.currentData(), []),
                               self.key_model_combo.currentText())
        try:
            self._refresh_model_poll_markers()  # ✓ marks in the search popups too
        except Exception:
            pass
        self._resolve_pending()

    def _set_field_models(self, combo: QComboBox, models: list, text: str) -> None:
        """``models`` in the box and in its search popup (only those), showing ``text``."""
        blocked = combo.blockSignals(True)
        try:
            if [combo.itemText(i) for i in range(combo.count())] != list(models):
                combo.clear()
                combo.addItems(models)
            index = combo.findText(text) if text else -1
            if index >= 0:
                combo.setCurrentIndex(index)
            else:
                combo.setEditText(text or "")
        finally:
            combo.blockSignals(blocked)
        proxy = getattr(combo, "_model_completer_proxy", None)
        update = getattr(proxy, "set_model_values", None)
        if callable(update):
            update(list(models), "")
        self._mark_polled(combo)

    def _polled(self, models) -> list:
        """The models a catalog poll confirmed (✓), in order."""
        try:
            from multi_api_key_manager import MultiAPIKeyDialog
            from model_options import PolledModelKeys, model_has_polled_marker

            keys = PolledModelKeys(MultiAPIKeyDialog._current_model_poll_state(self)[0])
        except Exception:
            return []
        return [m for m in models if model_has_polled_marker(m, keys)]

    def _field_combo(self, field: str) -> QComboBox:
        return self.sign_in_model_combo if field == "signin" else self.key_model_combo

    def _set_pending_note(self, field: str, note: str, placeholder: str) -> None:
        pending = self._pending.get(field)
        changed = pending is None or pending.get("note") != note
        if pending is not None:
            pending["note"] = note
        editor = self._field_combo(field).lineEdit()
        if editor is not None:
            editor.setPlaceholderText(placeholder)
        if changed and hasattr(self, "current_label"):  # only the note line: _show_current_model would sync the boxes again
            model = self._model()
            notes = [p["note"] for p in self._pending.values() if p.get("note")]
            self.current_label.setText(" · ".join([f"Model now: {model}" if model else "No model selected yet"]
                                                  + notes))

    def _key_typed(self, _text: str = "") -> None:
        pending = self._pending.get("key")
        if pending is not None:
            pending["user"] = True  # the key typed here is for this provider
        self._key_typed_timer.start()

    def _advance_pending(self) -> None:
        """Start the poll each waiting field needs once it can run: a sign-in route after its login, an API-key
        provider once a key is typed, ``authnd/`` and the other no-account routes at once."""
        for field in ("signin", "key"):
            pending = self._pending.get(field)
            if not pending or pending["started"]:
                continue
            name = pending["label"]
            if field == "signin":
                if pending["login"] and not self.is_signed_in(pending["login"]):
                    self._set_pending_note(field, f"⏳ Sign in to {name}: its models are polled before one is picked",
                                           "Waiting for sign-in…")
                    continue
                api_key = ""
            else:
                api_key = self.key_edit.text().strip()
                if not pending["user"]:  # shown on its own (page opened): the key there may be another provider's
                    self._set_pending_note(field, "", f"Pick a {name} model, or type your key to poll its models")
                    continue
                if not api_key:
                    self._set_pending_note(field, f"Enter your {name} API key to poll its models",
                                           "Enter your API key to poll models")
                    continue
            try:
                from model_options import catalog_provider_for_model

                provider = catalog_provider_for_model(pending["model"])
            except Exception:
                provider = None
            start = getattr(self.owner, "_start_provider_model_catalog_refresh", None)
            if not provider or not callable(start):  # a route without an online catalog: nothing to wait for
                self._finish_pending(field, None)
                continue
            combo = self._field_combo(field)
            try:
                from multi_api_key_manager import MultiAPIKeyDialog

                started = start(only_provider=provider, automatic=True, active_model=pending["model"],
                                active_api_key=api_key,
                                poll_border=lambda on, c=combo: MultiAPIKeyDialog._set_combo_model_poll_border_active(c, on))
            except Exception:
                started = False
            if started is False:
                self._set_pending_note(field, f"⏳ {name}: waiting for the current model poll to finish", "Polling…")
                QTimer.singleShot(1500, self, self._advance_pending)
                continue
            pending["started"] = True
            self._set_pending_note(field, f"⏳ Polling {name}…", "Polling…")

    def _resolve_pending(self, finished: bool = False) -> None:
        """Pick each waiting field's model: its first ✓ model, or (its poll ended with none) the first model."""
        for field, pending in list(self._pending.items()):
            if field == "signin":
                models = self.route_models(pending["route"])
            else:
                models = self._provider_models.get(pending["provider"], [])
            polled = self._polled(models)
            if polled:
                self._finish_pending(field, polled[0])
            elif finished and pending["started"]:
                self._finish_pending(field, None)

    def _finish_pending(self, field: str, pick: Optional[str]) -> None:
        """``pick``: a ✓ model; None: fall back to the first (unpolled) model and say so."""
        pending = self._pending.pop(field, None)
        if pending is None:
            return
        target = pending["route"] if field == "signin" else pending["provider"]
        fallback = pick is None
        if field == "signin":
            models = self.route_models(target)
        else:
            models = self._provider_models.get(target, [])
        if fallback:
            self._poll_fell_back.add((field, target))
            pick = models[0] if models else None
        editor = self._field_combo(field).lineEdit()
        if editor is not None:
            editor.setPlaceholderText("")
        if field == "signin":
            if pick:
                self._set_model(pick)
            self.select_route(target, pick or "")  # the route picked stays shown (also a Model field it misses)
        elif self.provider_combo.currentData() == target:
            self._set_field_models(self.key_model_combo, models, pick or "")
        # the note line only: _show_current_model would point the API key panel back at the Model field's provider
        self._set_pending_note(field, "", "")
        if field == "signin" and not pick:
            self._no_model_note(target)
        elif fallback and pick:
            self.current_label.setText(f"{self.current_label.text()} · {pending['label']}: no polled model, "
                                       f"using {pick}")

    def _auto_poll(self, combo: QComboBox) -> None:
        """The main Model field's 24-hour per-provider auto-poll, for this field's provider."""
        if combo not in self._model_search_combos:
            return
        try:
            from multi_api_key_manager import MultiAPIKeyDialog

            MultiAPIKeyDialog._schedule_model_field_catalog_poll(self, combo, 250)
        except Exception:
            pass

    def poll_sign_in_provider(self) -> bool:
        """🌐 Poll: refresh the picked provider's online models now (that provider only, then the full sweep)."""
        try:
            from multi_api_key_manager import MultiAPIKeyDialog

            return bool(MultiAPIKeyDialog._refresh_model_field_catalog(self, self.sign_in_model_combo))
        except Exception:
            return False

    def provider_models(self) -> dict:
        """API-key provider -> its models in the user's model list (``catalog_provider_for_model``)."""
        try:
            from model_options import catalog_provider_for_model
        except Exception:
            return {}
        wanted = {key for key, _label in API_KEY_PROVIDERS}
        grouped: dict = {}
        for model in self._models():
            try:
                provider = catalog_provider_for_model(model)
            except Exception:
                provider = None
            if provider in wanted:
                grouped.setdefault(provider, []).append(model)
        return grouped

    def key_model_match(self) -> tuple:
        """(provider, model) of the Model field's model in the API-key lists: the model itself, or a routed model's
        bare name (authgpt/gpt-6-luna -> OpenAI's gpt-6-luna); (None, None) when no API-key provider has it."""
        current = self._model()
        candidates = [current] + ([current.split("/", 1)[1]] if "/" in current else [])
        for candidate in candidates:
            for provider, models in self._provider_models.items():
                if candidate and candidate in models:
                    return provider, candidate
        return None, None

    def _fill_providers(self) -> None:
        self._provider_models = self.provider_models()
        blocked = self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for key, label in API_KEY_PROVIDERS:
            if key in self._provider_models:
                self.provider_combo.addItem(label, key)
        self.provider_combo.blockSignals(blocked)
        self._sync_key_model()

    def _sync_key_model(self) -> None:
        """Point the provider and model boxes at the Model field's model (the provider's first model otherwise)."""
        provider, _model = self.key_model_match()
        if provider is None:
            try:
                from model_options import catalog_provider_for_model
                provider = catalog_provider_for_model(self._model())
            except Exception:
                provider = None
        index = self.provider_combo.findData(provider)
        if index < 0:
            index = max(0, self.provider_combo.currentIndex())
        blocked = self.provider_combo.blockSignals(True)
        self.provider_combo.setCurrentIndex(index)
        self.provider_combo.blockSignals(blocked)
        self._fill_key_models()

    def _fill_key_models(self, user: bool = False) -> None:
        """The provider's models only (box and search). Shown: the Model field's model when it is the provider's,
        else its first ✓ model; none confirmed yet: its models are polled first (once a key is typed) and one is
        picked after (owner 2026-12-15). ``user``: the provider was picked by hand (polls with the key shown)."""
        provider = self.provider_combo.currentData()
        models = self._provider_models.get(provider, [])
        match_provider, match = self.key_model_match()
        pending = self._pending.get("key")
        if pending and pending["provider"] != provider:
            self._pending.pop("key")
            pending = None
        if match_provider == provider and match:
            self._pending.pop("key", None)
            text = match
        else:
            polled = self._polled(models)
            if polled or ("key", provider) in self._poll_fell_back or not models:
                self._pending.pop("key", None)
                text = polled[0] if polled else (models[0] if models else "")
            else:
                text = ""
                label = self.provider_combo.currentText() or str(provider)
                if pending is None:
                    pending = self._pending["key"] = {"provider": provider, "label": label, "model": models[0],
                                                      "started": False, "note": "", "user": False}
                pending["user"] = pending["user"] or user
        self._set_field_models(self.key_model_combo, models, text)
        editor = self.key_model_combo.lineEdit()
        if editor is not None and "key" not in self._pending:
            editor.setPlaceholderText("")
        if self._pending.get("key"):
            self._advance_pending()

    def save_api_key(self) -> bool:
        """Put the model and key into the main window's fields and save the config (the key is never logged)."""
        model = self.key_model_combo.currentText().strip()
        key = self.key_edit.text().strip()
        if model:
            self._set_model(model)
        entry = getattr(self.owner, "api_key_entry", None)
        if entry is not None:
            entry.setText(key)
        saved = True
        save = getattr(self.owner, "save_config", None)
        if callable(save):
            try:
                saved = save(show_message=False) is not False
            except Exception:
                saved = False
        if saved:
            from qt_widget_helpers import flash_saved
            flash_saved(self.save_key_button)
        return saved

    def open_multi_keys(self) -> None:
        try:
            from multi_api_key_manager import MultiAPIKeyDialog
            # Windows keeps an owned window above its owner: in Manage Models (a normal window) the main window
            # owns the key manager, so clicking Manage Models brings it back to the front; only the modal welcome
            # dialog owns it, since a modal dialog blocks every window it doesn't own
            launcher = self.window()
            owner = launcher if launcher.isModal() or not isinstance(self.owner, QWidget) else self.owner
            MultiAPIKeyDialog.show_dialog(owner, self.owner)
        except Exception as exc:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Error", f"Failed to open key pool manager: {exc}")

    # ---- Local ---------------------------------------------------------------------------------

    def _build_local(self) -> QWidget:
        from qt_widget_helpers import style_combo

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)
        head = QHBoxLayout()
        head.addWidget(_label("Run a model on this PC with Ollama · free, private, no account", "section"), 1)
        self.recheck_button = QPushButton("🔄")
        self.recheck_button.setFixedWidth(34)
        self.recheck_button.setToolTip(wrap_tip("Check Ollama, RAM and GPU memory again"))
        self.recheck_button.clicked.connect(self.refresh_local)
        head.addWidget(self.recheck_button)
        lay.addLayout(head)

        checks = QGridLayout()
        checks.setHorizontalSpacing(10)
        checks.setVerticalSpacing(2)
        self.check_labels = {}
        for index, (key, title) in enumerate((("ollama", "Ollama"), ("ram", "System RAM"),
                                              ("gpu", "GPU"), ("vram", "GPU memory"))):
            checks.addWidget(_label(title + ":", "note"), index // 2, (index % 2) * 2)
            value = _label("Checking…")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.check_labels[key] = value
            checks.addWidget(value, index // 2, (index % 2) * 2 + 1)
        checks.setColumnStretch(1, 1)
        checks.setColumnStretch(3, 1)
        lay.addLayout(checks)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(_label("Suggested:", "note"))
        self.local_combo = QComboBox()
        style_combo(self.local_combo)
        self.local_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row.addWidget(self.local_combo, 1)
        self.use_local_button = _use_button()
        self.use_local_button.setToolTip(wrap_tip("Set this ollamapull/ model; Ollama downloads it the first time it runs"))
        self.use_local_button.clicked.connect(self.use_local)
        row.addWidget(self.use_local_button)
        self.ollama_button = QPushButton("🦙 Load Ollama")
        self.ollama_button.setToolTip(wrap_tip("Install Ollama or configure its local settings"))
        row.addWidget(self.ollama_button)
        lay.addLayout(row)
        self._ollama_controller = None
        try:
            from ollama_settings_dialog import OllamaRouteButtonController
            # its windows belong to the main window, like its own 🦙 button's (the welcome sheet stays out);
            # only the non-modal install progress goes over the (modal) welcome dialog, so Cancel works
            self._ollama_controller = OllamaRouteButtonController(
                self.ollama_button, self.owner, self.local_model, self.owner)
        except Exception:
            self.ollama_button.setEnabled(False)

        hf_row = QHBoxLayout()
        hf_row.setSpacing(6)
        self.hf_button = QPushButton("🔍 Search Hugging Face…")
        self.hf_button.setToolTip(wrap_tip("Find any GGUF model on Hugging Face and run it with Ollama"))
        self.hf_button.clicked.connect(self.open_hf_search)
        hf_row.addWidget(self.hf_button)
        hf_row.addWidget(_label("Any GGUF model, with a size and fit check for this PC.", "note"), 1)
        lay.addLayout(hf_row)
        lay.addWidget(_label("Own server? ollama/<model> uses localhost:11434 and lmstudio/<model> localhost:1234.",
                             "note", wrap=True))
        self._fill_local_models()
        self.local_combo.currentIndexChanged.connect(lambda _i: self._local_changed())
        return page

    def local_model(self) -> str:
        tag = self.local_combo.currentData() if hasattr(self, "local_combo") else None
        return f"ollamapull/{tag}" if tag else "ollamapull/"

    def _local_changed(self) -> None:
        if self._ollama_controller is not None:
            self._ollama_controller.update_model()
            self.ollama_button.setVisible(True)

    def _fill_local_models(self) -> None:
        import hf_search_core as hf
        try:
            from model_options import LOCAL_CHAT_MODEL_TAGS
        except Exception:
            LOCAL_CHAT_MODEL_TAGS = ()
        tags = suggested_tags(LOCAL_CHAT_MODEL_TAGS)
        ram, vram = self._hardware.get("ram_total_bytes"), self._hardware.get("vram_total_bytes")
        previous = self.local_combo.currentData()
        blocked = self.local_combo.blockSignals(True)
        self.local_combo.clear()
        for tag in tags:
            billions = tag_billions(tag)
            text = tag
            if billions:
                size = billions * _GB_PER_BILLION * 1024 ** 3
                _level, hint = hf.fit_hint(size, ram, vram)
                text += f"  ·  ~{hf.size_text(size)}" + (f"  ·  {hint}" if hint else "")
            self.local_combo.addItem(text, tag)
        current = self._model().lower()
        chosen = current[len("ollamapull/"):] if current.startswith("ollamapull/") else None
        if chosen not in tags:
            chosen = previous if previous in tags and not self._hardware else pick_suggestion(tags, ram, vram)
        index = self.local_combo.findData(chosen)
        self.local_combo.setCurrentIndex(index if index >= 0 else 0)
        self.local_combo.blockSignals(blocked)
        self._local_changed()

    def use_local(self) -> str:
        model = self.local_model()
        self._set_model(model)
        from qt_widget_helpers import flash_saved
        flash_saved(self.use_local_button, "✅ Set")
        return model

    def open_hf_search(self) -> Any:
        """The Hugging Face search window; its "Use with Ollama" sets the Model field, which this page follows."""
        from hf_search_dialog import open_hf_search

        return open_hf_search(self.owner)

    def refresh_local(self) -> None:
        """The system check: Ollama installed / running, RAM, GPU and its memory (background jobs)."""
        self.recheck_button.setEnabled(False)
        for label in self.check_labels.values():
            label.setText("Checking…")

        def status(_progress):
            import ollamapull
            return ollamapull.get_status("")

        def hardware(_progress):
            from ollama_settings_dialog import _hardware_status
            return _hardware_status()

        for operation, function in (("ollama", status), ("hardware", hardware)):
            job = _job(operation, function)
            self._jobs[id(job)] = job
            job.signals.finished.connect(self._local_job_finished)
            QThreadPool.globalInstance().start(job)

    def _local_job_finished(self, payload) -> None:
        job_id, operation, result, error = payload
        self._jobs.pop(job_id, None)
        if not self._jobs:
            self.recheck_button.setEnabled(True)
        if operation == "ollama":
            self._ollama_status = result or {}
            self.show_ollama_status(result if not error else None, error)
        elif operation == "hardware":
            self._hardware = (result or {}) if not error else {}
            self.show_hardware(self._hardware)
            self._fill_local_models()

    def show_ollama_status(self, status: Optional[dict], error: Any = None) -> None:
        if error or status is None:
            text, color = f"Could not check ({error})" if error else "Unknown", "#f0a050"
        elif not status.get("installed"):
            text, color = "Not installed · 🦙 Load Ollama installs it", "#f0a050"
        else:
            version = status.get("installed_version") or status.get("version") or ""
            running = "running" if status.get("server_running") else "installed, starts when needed"
            text, color = "✓ " + " · ".join(p for p in (str(version), running) if p), "#6ee7a8"
        label = self.check_labels["ollama"]
        label.setText(text)
        label.setStyleSheet(f"color: {color};")

    def show_hardware(self, hardware: dict) -> None:
        import hf_search_core as hf

        ram = hardware.get("ram_total_bytes")
        vram = hardware.get("vram_total_bytes")
        self.check_labels["ram"].setText(hf.size_text(ram) if ram else str(hardware.get("ram") or "Unknown"))
        gpu = str(hardware.get("gpu") or "Unavailable")
        self.check_labels["gpu"].setText(gpu)
        self.check_labels["gpu"].setToolTip(wrap_tip(str(hardware.get("cpu") or "")))
        self.check_labels["vram"].setText(hf.size_text(vram) if vram else "Unknown (CPU / shared memory)")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._refresh_sign_in_status()
        self._status_timer.start()  # mirrors the main window's sign-in buttons while the page shows
        self._load_stored_sign_ins()
        self._stored_timer.start()

    def hideEvent(self, event) -> None:
        self._status_timer.stop()
        self._stored_timer.stop()
        super().hideEvent(event)
