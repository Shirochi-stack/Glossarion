"""Manage Models > Signed-In Sessions: every sign-in route of the desktop app with its accounts.

Each card lists one sign-in route (ChatGPT, Claude, Grok, ...) with its account slots, whether
each is signed in and which one the selected model uses. Its buttons run the main window's own
login handlers (``TranslatorGUI._<key>_login_clicked`` through ``_sign_in_session_slot``), so a
sign-in here is the same browser login, token store and log lines as the login button beside the
model field; nothing here talks to a provider itself. Status is read off the UI thread and never
shows a token, only the account's email or plan.
"""

import importlib
import re
import threading
from dataclasses import dataclass
from types import SimpleNamespace

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)


@dataclass(frozen=True)
class SessionProvider:
    key: str       # TranslatorGUI._<key>_login_clicked runs its login
    label: str
    prefixes: str
    kind: str      # 'slots': numbered accounts | 'session': one browser session | 'pool': accounts a proxy keeps
    route: str     # regex on the selected model; the first group that matched is the slot number


SESSION_PROVIDERS = (
    SessionProvider('authgpt', 'ChatGPT', 'authgpt/, authgptN/, authgpt0/ (every slot), authchatgpt/',
                    'slots', r'^(?:authgpt(\d{0,4})|authchatgpt())(?:/|$)'),
    SessionProvider('authcd', 'Claude', 'authcd/, authcdN/', 'slots', r'^authcd(\d{0,4})(?:/|$)'),
    SessionProvider('authgrok', 'Grok', 'authgrok/, authgrokN/, authgrok0/ (every slot)',
                    'slots', r'^authgrok(\d{0,4})(?:/|$)'),
    SessionProvider('authgem', 'Gemini (Vertex AI)', 'authgem-vertex/, authgem-vertexN/, authgemN/, '
                    'authgem-vertex0/ (every slot)', 'slots', r'^authgem(?:-vertex(\d{0,4})|(\d{1,4}))(?:/|$)'),
    SessionProvider('authnan', 'NanoGPT', 'authnan/, authnanN/, authnan0/ (every slot)',
                    'slots', r'^authnan(\d{0,4})(?:/|$)'),
    SessionProvider('authza', 'Z.AI', 'authza/, authzaN/', 'slots', r'^authza(\d{0,4})(?:/|$)'),
    SessionProvider('autharena', 'Arena', 'autharena/, autharenaN/, autharena0/ (every slot)',
                    'slots', r'^autharena(\d{0,4})(?:/|$)'),
    SessionProvider('search_gemini', 'Google (Gemini app)', 'authgem/, search/gemini',
                    'session', r'^(?:authgem|search/gemini)(?:/|$)'),
    SessionProvider('authds', 'DeepSeek', 'authds/', 'session', r'^authds(?:/|$)'),
    SessionProvider('antigravity', 'Antigravity', 'antigravity/', 'pool', r'^antigravity'),
    SessionProvider('ocagy', 'OpenCode Antigravity', 'ocagy/', 'pool', r'^ocagy'),
)
_TOKEN_STORE_KEYS = ('authgpt', 'authcd', 'authgrok', 'authgem', 'authnan')
_POOL_ROUTE_KEYS = ('authgpt', 'authgrok', 'authgem', 'authnan', 'autharena')  # <prefix>0/ uses every slot
POLL_MS = 3000


def route_slot(provider, model):
    """``(matched, slot)`` of *model* for *provider*: slot None for one-session routes, 'pool' for
    ``<prefix>0/`` (every signed-in slot in turn), else the account number."""
    match = re.match(provider.route, str(model or '').strip(), re.I)
    if not match:
        return False, None
    if provider.kind != 'slots':
        return True, None
    digits = next((g for g in match.groups() if g is not None), '') or ''
    if digits and int(digits) == 0 and provider.key in _POOL_ROUTE_KEYS:
        return True, 'pool'
    return True, int(digits or 0)


def _account_detail(info):
    info = info if isinstance(info, dict) else {}
    parts = [str(info.get('email') or info.get('name') or ''), str(info.get('plan_type') or info.get('plan') or '')]
    return ' · '.join(p for p in parts if p)


def account_slots(key, model='', config=None, pending=()):
    """Blocking (lists token folders): the slots a card shows, sorted: slot 0, every saved slot,
    the slots the model and enabled key pools name, and slots an Add account just reserved."""
    ids = {0, *(int(i) for i in pending)}
    if key in _TOKEN_STORE_KEYS:
        import oauth_session
        ids.update(oauth_session.saved_account_ids(key))
        try:
            import settings_rules
            ids.update(int(i) for i in settings_rules.model_account_ids(model, config).get(key, ()))
        except Exception:
            pass
    elif key == 'authza':
        import glm_proxy
        ids.update(glm_proxy.saved_account_ids())
        configured = glm_proxy.account_id_from_model(model)
        if configured is not None:
            ids.add(configured)
    elif key == 'autharena':
        import autharena_proxy
        ids.update(int(a['slot']) for a in autharena_proxy.list_accounts())
    return sorted(ids)


def read_provider(key, model='', config=None, pending=()):
    """Blocking: ``[{'slot', 'signed_in', 'detail', 'status'}]`` rows of one card. ``status`` is the
    ``SimpleNamespace(has_tokens, account_info)`` the main window caches for its login buttons."""
    rows = []
    try:
        if key in _TOKEN_STORE_KEYS:
            module = importlib.import_module(key + '_auth')
            for slot in account_slots(key, model, config, pending):
                store = module.get_store(slot)
                info = dict(store.account_info) if store.has_tokens else {}
                status = SimpleNamespace(has_tokens=bool(store.has_tokens), account_info=info)
                rows.append({'slot': slot, 'signed_in': status.has_tokens,
                             'detail': _account_detail(info), 'status': status})
        elif key == 'authza':
            import glm_proxy
            for slot in account_slots(key, model, config, pending):
                rows.append({'slot': slot, 'signed_in': glm_proxy.has_credentials(slot), 'detail': ''})
        elif key == 'autharena':
            import autharena_proxy
            accounts = {int(a['slot']): a for a in autharena_proxy.list_accounts()}
            for slot in sorted({0, *accounts, *(int(i) for i in pending)}):
                account = accounts.get(slot)
                rows.append({'slot': slot, 'signed_in': account is not None,
                             'detail': (account or {}).get('email', ''), 'account': account})
        elif key == 'search_gemini':
            import gemini_free
            rows.append({'slot': None, 'signed_in': bool(gemini_free.has_session()), 'detail': ''})
        elif key == 'authds':
            import authds_auth
            rows.append({'slot': None, 'signed_in': bool(authds_auth.has_session()), 'detail': ''})
        elif key == 'antigravity':
            import antigravity_proxy
            accounts = antigravity_proxy.get_stored_account_summary().get('accounts') or []
            rows = [{'slot': None, 'signed_in': True, 'detail': str(a.get('email') or f'Account {i + 1}'),
                     'expired': bool(a.get('auth_expired'))}
                    for i, a in enumerate(accounts)]
        elif key == 'ocagy':
            import ocagy_cli
            summary = ocagy_cli.get_account_summary()
            emails = list(summary.get('emails') or [])
            count = int(summary.get('account_count', 0) or 0)
            emails += [f'Account {i + 1}' for i in range(len(emails), count)]
            rows = [{'slot': None, 'signed_in': True, 'detail': e} for e in emails]
    except Exception as exc:
        return [{'slot': None, 'signed_in': False, 'detail': '', 'error': str(exc)}]
    return rows


_CARD_SHEET = ("QFrame#sessionCard { background-color: #252a33; border: 1px solid #3a4250; border-radius: 6px; }"
               "QFrame#sessionCard QLabel, QWidget#sessionRow { background: transparent; border: none; }")
_BTN = "color: white; font-weight: bold; padding: 4px 12px; border-radius: 4px;"
SIGN_IN_STYLE = "background-color: #17a2b8; " + _BTN
SIGN_OUT_STYLE = "background-color: #6c757d; " + _BTN
ADD_STYLE = "background-color: #28a745; " + _BTN


class SignedInSessionsTab(QWidget):
    """The Signed-In Sessions tab; *main* is the TranslatorGUI whose login handlers it runs."""

    statuses_ready = Signal(object)

    def __init__(self, main, parent=None, providers=SESSION_PROVIDERS):
        super().__init__(parent)
        self.main = main
        self.providers = tuple(providers)
        self._rows = {}
        self._shown = None
        self._loading = False
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        intro = QLabel("Sign in to web and subscription accounts. Each route keeps its own accounts; "
                       "sign-ins and sign-outs apply at once:")
        intro.setWordWrap(True)
        intro.setStyleSheet("font-weight: bold;")
        top.addWidget(intro, 1)
        self.refresh_btn = QPushButton("🔄 Refresh")
        self.refresh_btn.setStyleSheet(SIGN_OUT_STYLE)
        self.refresh_btn.clicked.connect(self.refresh)
        top.addWidget(self.refresh_btn)
        layout.addLayout(top)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        self.cards_layout = QVBoxLayout(body)
        self.cards_layout.setContentsMargins(0, 0, 6, 0)
        self.cards_layout.setSpacing(8)
        self.cards = {}
        for provider in self.providers:
            card = self._make_card(provider)
            self.cards[provider.key] = card
            self.cards_layout.addWidget(card)
        self.cards_layout.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        self.statuses_ready.connect(self._apply_statuses)
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.refresh)

    # ---- polling only while the tab is on screen ------------------------------------------
    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _model(self):
        main = self.main
        return str(getattr(main, 'model_var', '') or getattr(main, 'config', {}).get('model', '') or '').strip()

    def refresh(self):
        if self._loading:
            return
        self._loading = True
        model, config = self._model(), getattr(self.main, 'config', None)
        pending = {p.key: set(getattr(self.main, f'_{p.key}_pending_account_ids', None) or ())
                   for p in self.providers}

        def load():
            result = {p.key: read_provider(p.key, model, config, pending[p.key]) for p in self.providers}
            try:
                self.statuses_ready.emit(result)
            except RuntimeError:
                pass
        threading.Thread(target=load, daemon=True, name='Signed-in sessions').start()

    def _apply_statuses(self, result):
        self._loading = False
        cache = None
        for key, rows in result.items():
            for row in rows:
                if row.get('status') is not None:
                    if cache is None:
                        cache = self.main.__dict__.setdefault('_auth_status_cache', {})
                        self.main.__dict__.setdefault('_auth_status_pending', set())
                    cache[(key, row['slot'])] = row['status']
        shown = (self._model(), {k: [(r['slot'], r['signed_in'], r['detail'], r.get('error'), r.get('expired'))
                                     for r in rows] for k, rows in result.items()})
        if shown == self._shown:
            return
        self._shown = shown
        self._rows = result
        for provider in self.providers:
            self._fill_card(provider, result.get(provider.key, []))

    # ---- cards ----------------------------------------------------------------------------
    def _make_card(self, provider):
        card = QFrame()
        card.setObjectName('sessionCard')
        card.setStyleSheet(_CARD_SHEET)
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 8, 12, 8)
        head = QHBoxLayout()
        title = QLabel(f"<b>{provider.label}</b>&nbsp;&nbsp;<span style='color:#9aa4b2;'>{provider.prefixes}</span>")
        title.setWordWrap(True)
        head.addWidget(title, 1)
        if provider.kind in ('slots', 'pool'):
            add = QPushButton("➕ Add account")
            add.setStyleSheet(ADD_STYLE)
            add.clicked.connect(lambda _=False, p=provider: self.add_account(p))
            head.addWidget(add)
            card.add_button = add
        if provider.kind == 'pool' and hasattr(self.main, f'_{provider.key}_logout_clicked'):
            out = QPushButton("Sign out")
            out.setStyleSheet(SIGN_OUT_STYLE)
            out.setToolTip("Log out of every account of this route (asks first)")
            out.clicked.connect(lambda _=False, k=provider.key: self.sign_out_all(k))
            out.hide()
            head.addWidget(out)
            card.sign_out_button = out
        box.addLayout(head)
        card.rows_box = QVBoxLayout()
        card.rows_box.setSpacing(4)
        box.addLayout(card.rows_box)
        loading = QLabel("Checking…")
        loading.setStyleSheet("color: #9aa4b2;")
        card.rows_box.addWidget(loading)
        return card

    def _fill_card(self, provider, rows):
        card = self.cards[provider.key]
        while card.rows_box.count():
            item = card.rows_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        matched, route = route_slot(provider, self._model())
        active = self._active_slot(provider) if matched and isinstance(route, int) else route
        if provider.kind == 'pool' and not rows:
            rows = [{'slot': None, 'signed_in': False, 'detail': ''}]
        if getattr(card, 'sign_out_button', None) is not None:
            card.sign_out_button.setVisible(any(r['signed_in'] and not r.get('error') for r in rows))
        for row in rows:
            card.rows_box.addWidget(self._make_row(provider, row, matched, active))

    def _active_slot(self, provider):
        getter = {'authza': '_selected_authza_account_id'}.get(provider.key, f'_get_{provider.key}_account_id')
        try:
            return int(getattr(self.main, getter)())
        except Exception:
            return route_slot(provider, self._model())[1]

    def _make_row(self, provider, row, matched, active):
        line = QWidget()
        line.setObjectName('sessionRow')
        h = QHBoxLayout(line)
        h.setContentsMargins(0, 0, 0, 0)
        slot, signed = row['slot'], row['signed_in']
        if row.get('error'):
            text = f"<span style='color:#e0a800;'>⚠ Could not read: {row['error']}</span>"
        else:
            name = f"<b>#{slot}</b>&nbsp;&nbsp;" if slot is not None else ''
            state = ("<span style='color:#dc3545;'>⚠ Sign-in expired</span>" if row.get('expired')
                     else "<span style='color:#28a745;'>✓ Signed in</span>" if signed
                     else "<span style='color:#9aa4b2;'>Not signed in</span>")
            detail = f"&nbsp;&nbsp;<span style='color:#c8d0da;'>{row['detail']}</span>" if row.get('detail') else ''
            use = ''
            if matched and (active == 'pool' and signed or (slot is not None and slot == active)
                            or (provider.kind != 'slots' and signed and not row.get('expired'))):
                badge = 'In pool' if active == 'pool' else 'Active'
                use = f"&nbsp;&nbsp;<span style='color:#4fc3f7;'>● {badge}</span>"
            text = name + state + detail + use
        label = QLabel(text)
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        h.addWidget(label, 1)
        if provider.kind == 'pool':
            if row.get('expired'):
                # Google ended this sign-in: its own login adds the same account back.
                again = QPushButton("Sign in again")
                again.setStyleSheet(SIGN_IN_STYLE)
                again.setToolTip("Google ended this account's sign-in (expired or revoked). "
                                 "Log in with the same Google account.")
                again.clicked.connect(lambda _=False, p=provider: self.add_account(p))
                h.addWidget(again)
                line.action_button = again
            if hasattr(self.main, f'_{provider.key}_status_clicked'):
                status = QPushButton("Status…")
                status.setStyleSheet(SIGN_OUT_STYLE)
                status.clicked.connect(lambda _=False, k=provider.key: getattr(self.main, f'_{k}_status_clicked')())
                h.addWidget(status)
                line.status_button = status
            return line
        button = QPushButton("Sign out" if signed else "Sign in")
        button.setStyleSheet(SIGN_OUT_STYLE if signed else SIGN_IN_STYLE)
        button.clicked.connect(lambda _=False, p=provider, r=row: self.toggle(p, r))
        h.addWidget(button)
        line.action_button = button
        return line

    # ---- actions: the main window's own login handlers ------------------------------------
    def toggle(self, provider, row):
        """Sign the row's account in, or out (the handler asks before it logs out)."""
        if provider.key == 'autharena':
            controls = getattr(self.main, 'autharena_controls', None)
            if controls is None:
                return
            if not controls.accounts_ready:
                controls.saved_accounts = [r['account'] for r in self._rows.get('autharena', []) if r.get('account')]
            controls.toggle(row['slot'], prompt_parent=self.window())
        elif provider.kind == 'slots':
            self.main._sign_in_session_slot(provider.key, row['slot'])
        else:
            getattr(self.main, f'_{provider.key}_login_clicked')()
        QTimer.singleShot(500, self.refresh)

    def sign_out_all(self, key):
        """A pool route's own log-out handler (TranslatorGUI._<key>_logout_clicked asks first)."""
        getattr(self.main, f'_{key}_logout_clicked')()
        self._shown = None
        QTimer.singleShot(500, self.refresh)

    def add_account(self, provider):
        """Reserve the next free slot and open its login (a pool route adds through its own login)."""
        if provider.kind == 'pool':
            getattr(self.main, f'_{provider.key}_login_clicked')()
        elif provider.key == 'autharena':
            controls = getattr(self.main, 'autharena_controls', None)
            if controls is not None:
                controls.start(None, False)
        else:
            from PySide6.QtWidgets import QMessageBox
            known = [r['slot'] for r in self._rows.get(provider.key, []) if r.get('slot') is not None]
            try:
                slot = self.main._reserve_auth_account_slot(provider.key, known)
            except Exception as exc:
                QMessageBox.warning(self.window(), f"{provider.label} Accounts",
                                    f"Could not allocate another {provider.label} account slot:\n{exc}")
                return
            if slot is None:
                QMessageBox.warning(self.window(), f"{provider.label} Accounts",
                                    f"All {provider.label} account slots are in use.")
                return
            self.main._sign_in_session_slot(provider.key, slot)
        self._shown = None
        QTimer.singleShot(300, self.refresh)
