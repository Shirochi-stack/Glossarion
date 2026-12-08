"""Manage Models > Signed-In Sessions (src/auth_sessions_tab.py) and the TranslatorGUI hooks it uses."""
import ast
import ast as _ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).parents[1] / 'src'


@pytest.fixture(scope='module')
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def gui_methods():
    tree = ast.parse((SRC / 'translator_gui.py').read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TranslatorGUI')
    names = {'_reserve_auth_account_slot', '_sign_in_session_slot', '_get_authgpt_account_id',
             '_authgpt_pool_route_requested', '_get_authgrok_account_id', '_auth_prompt_parent'}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {m.name for m in methods} == names
    ns = {}
    exec(compile(ast.Module(body=methods, type_ignores=[]), '<gui methods>', 'exec'), ns)
    return ns


@pytest.mark.parametrize('key,model,expected', [
    ('authgpt', 'authgpt/gpt-6-luna', (True, 0)), ('authgpt', 'authgpt3/m', (True, 3)),
    ('authgpt', 'authgpt0/m', (True, 'pool')), ('authgpt', 'authchatgpt/auto', (True, 0)),
    ('authgem', 'authgem/gemini', (False, None)), ('authgem', 'authgem-vertex2/m', (True, 2)),
    ('authgem', 'authgem-vertex0/m', (True, 'pool')), ('authgem', 'authgem4/m', (True, 4)),
    ('search_gemini', 'authgem/gemini', (True, None)), ('search_gemini', 'authgem-vertex/m', (False, None)),
    ('authcd', 'authcd0/m', (True, 0)), ('authza', 'authza2/glm', (True, 2)),
    ('authds', 'authds/flash', (True, None)), ('authgrok', 'oc/qwen3.8-flash', (False, None)),
])
def test_route_slot(key, model, expected):
    from auth_sessions_tab import SESSION_PROVIDERS, route_slot
    provider = next(p for p in SESSION_PROVIDERS if p.key == key)
    assert route_slot(provider, model) == expected


def test_every_desktop_login_button_has_a_card():
    """Every login handler beside the model field is reachable from the tab."""
    from auth_sessions_tab import SESSION_PROVIDERS
    source = (SRC / 'translator_gui.py').read_text(encoding='utf-8-sig')
    keys = {p.key for p in SESSION_PROVIDERS}
    for key in keys - {'autharena'}:
        assert f'def _{key}_login_clicked(self' in source, key
    for key in ('authgpt', 'authcd', 'authgrok', 'authgem', 'authnan', 'authds', 'search_gemini',
                'authza', 'autharena', 'antigravity', 'ocagy'):
        assert key in keys
    assert 'tabs.addTab(dialog._sessions_tab, "Signed-In Sessions")' in source


def test_saved_slots_come_from_token_files(tmp_path, monkeypatch):
    import oauth_session
    from auth_sessions_tab import account_slots
    for name in ('authgpt_tokens.json', 'authgpt_tokens_2.json', 'authgpt_tokens_5.json',
                 'authgrok_tokens_3.json', 'authgpt_tokens_x.json'):
        (tmp_path / name).write_text('{}')
    monkeypatch.setenv('GLOSSARION_TOKEN_DIR', str(tmp_path))
    assert oauth_session.saved_account_ids('authgpt') == [2, 5]
    assert account_slots('authgpt', 'authgpt7/m', {}, pending={9}) == [0, 2, 5, 7, 9]


def test_read_provider_never_returns_tokens(monkeypatch):
    import authgpt_auth
    from auth_sessions_tab import read_provider

    class Store:
        def __init__(self, slot):
            self.has_tokens = slot == 1
            self.account_info = {'email': 'a@example.com', 'plan_type': 'plus'} if self.has_tokens else {}
            self.access_token = 'secret'
    monkeypatch.setattr(authgpt_auth, 'get_store', Store)
    monkeypatch.setattr('auth_sessions_tab.account_slots', lambda *a, **k: [0, 1])
    rows = read_provider('authgpt')
    assert [(r['slot'], r['signed_in'], r['detail']) for r in rows] == [
        (0, False, ''), (1, True, 'a@example.com · plus')]
    assert 'secret' not in repr(rows)


class _Main:
    """The part of TranslatorGUI the tab drives."""
    def __init__(self, model):
        self.model_var, self.config, self.calls = model, {}, []

    def _get_authgpt_account_id(self):
        return 1

    def _sign_in_session_slot(self, key, slot):
        self.calls.append(('slot', key, slot))

    def _reserve_auth_account_slot(self, key, known):
        self.calls.append(('reserve', key, sorted(known)))
        return 4

    def _authds_login_clicked(self):
        self.calls.append(('authds',))


def _rows():
    status = SimpleNamespace(has_tokens=True, account_info={'email': 'a@example.com'})
    return {
        'authgpt': [{'slot': 0, 'signed_in': False, 'detail': '', 'status': SimpleNamespace(has_tokens=False, account_info={})},
                    {'slot': 1, 'signed_in': True, 'detail': 'a@example.com', 'status': status}],
        'authds': [{'slot': None, 'signed_in': False, 'detail': ''}],
    }


def _tab(model):
    from auth_sessions_tab import SESSION_PROVIDERS, SignedInSessionsTab
    main = _Main(model)
    providers = [p for p in SESSION_PROVIDERS if p.key in ('authgpt', 'authds')]
    tab = SignedInSessionsTab(main, providers=providers)
    tab.refresh = lambda: None
    tab._loading = True
    tab._apply_statuses(_rows())
    return main, tab


def _labels(card):
    from PySide6.QtWidgets import QLabel
    return [w.text() for w in card.findChildren(QLabel)]


def test_tab_lists_accounts_marks_active_and_seeds_status_cache(qapp):
    main, tab = _tab('authgpt1/gpt-6-luna')
    try:
        qapp.processEvents()
        rows = [tab.cards['authgpt'].rows_box.itemAt(i).widget() for i in range(2)]
        assert [r.action_button.text() for r in rows] == ['Sign in', 'Sign out']
        text = ' '.join(_labels(tab.cards['authgpt']))
        assert 'a@example.com' in text and '● Active' in text and text.count('● Active') == 1
        assert main._auth_status_cache[('authgpt', 1)].has_tokens is True
        rows[0].action_button.click()
        tab.cards['authds'].rows_box.itemAt(0).widget().action_button.click()
        tab.cards['authgpt'].add_button.click()
        assert main.calls == [('slot', 'authgpt', 0), ('authds',), ('reserve', 'authgpt', [0, 1]),
                              ('slot', 'authgpt', 4)]
    finally:
        tab.deleteLater()
        qapp.processEvents()


def test_pool_route_marks_every_signed_in_slot(qapp):
    _main, tab = _tab('authgpt0/gpt-6-luna')
    try:
        text = ' '.join(_labels(tab.cards['authgpt']))
        assert text.count('● In pool') == 1 and '● Active' not in text
    finally:
        tab.deleteLater()
        qapp.processEvents()


def test_sign_in_session_slot_runs_the_handler_for_that_slot(gui_methods):
    seen = []
    gui = SimpleNamespace(model_var='other/model', config={}, _auth_account_ids={}, _auth_account_idx={},
                          _multi_key_manager_authgpt_pool_hint=False, _iter_enabled_key_pool_models=lambda: iter([]))
    gui._authgpt_pool_route_requested = lambda model=None: gui_methods['_authgpt_pool_route_requested'](gui, model)
    gui._authgpt_login_clicked = lambda: seen.append(gui_methods['_get_authgpt_account_id'](gui))
    gui_methods['_sign_in_session_slot'](gui, 'authgpt', 6)
    assert seen == [6]
    assert gui_methods['_get_authgpt_account_id'](gui) == 0  # the override ends with the click


def test_reserve_slot_skips_saved_and_pending(gui_methods):
    gui = SimpleNamespace(_auth_account_ids={'authgpt': [0, 1]}, _auth_account_idx={})
    assert gui_methods['_reserve_auth_account_slot'](gui, 'authgpt', [0, 1, 3]) == 4
    assert gui_methods['_reserve_auth_account_slot'](gui, 'authgpt', [0, 1, 3]) == 5
    assert gui._authgpt_pending_account_ids == {4, 5}
    gui = SimpleNamespace(_auth_account_ids={'authnan': [0, 1]}, _auth_account_idx={})
    assert gui_methods['_reserve_auth_account_slot'](gui, 'authnan', [3]) == 2
    assert gui._auth_status_cache[('authnan', 2)].has_tokens is False


def test_prompts_go_over_the_open_manage_models_dialog(gui_methods):
    dialog = SimpleNamespace(isVisible=lambda: True, windowOpacity=lambda: 1.0, _model_manager_draft_active=True)
    gui = SimpleNamespace(_model_manager_dialog=dialog)
    assert gui_methods['_auth_prompt_parent'](gui) is dialog
    dialog._model_manager_draft_active = False  # pre-built off screen, never opened
    assert gui_methods['_auth_prompt_parent'](gui) is gui
    assert gui_methods['_auth_prompt_parent'](SimpleNamespace(_model_manager_dialog=None)).__class__ is SimpleNamespace


def test_glm_saved_account_ids(tmp_path, monkeypatch):
    import glm_proxy
    monkeypatch.setenv('GLM_PROXY_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(glm_proxy, 'has_credentials', lambda account: account != 3)
    for name in ('default', '2', '3', 'junk'):
        (tmp_path / 'accounts' / name).mkdir(parents=True)
    assert glm_proxy.saved_account_ids() == [0, 2]


def test_new_module_is_in_every_spec():
    for spec in SRC.glob('*.spec'):
        tree = _ast.parse(spec.read_text(encoding='utf-8'))
        lists = {}
        for node in tree.body:
            if isinstance(node, _ast.Assign) and isinstance(node.targets[0], _ast.Name) \
                    and node.targets[0].id in ('app_files', 'app_modules'):
                lists[node.targets[0].id] = _ast.literal_eval(node.value)
        assert ('auth_sessions_tab.py', '.') in lists['app_files'], spec.name
        assert 'auth_sessions_tab' in lists['app_modules'], spec.name


# ---- ocagy/ (owner 2026-12-08: "ocagy/ is missing from the sign in sessions here. add it. same for welcome screen")

def test_owner_button_text_signed_in():
    from welcome_model_page import owner_text_signed_in
    assert owner_text_signed_in('✅ ChatGPT #1')
    assert owner_text_signed_in('➕ OCAGY (2)')
    assert not owner_text_signed_in('➕ OCAGY (0)')
    assert not owner_text_signed_in('🔐 OCAGY Login')
    assert not owner_text_signed_in('⏳ Opening OpenCode…')


def test_connect_grid_signs_in_and_out_of_ocagy(qapp):
    from PySide6.QtWidgets import QComboBox, QPushButton
    from welcome_model_page import SIGN_INS, WelcomeModelPage
    assert ('ocagy', 'OCAGY', 'ocagy/', 'ocagy_login_btn', '_ocagy_login_clicked') in SIGN_INS
    combo = QComboBox()
    combo.setEditable(True)
    calls = []
    owner_button = QPushButton('🔐 OCAGY Login')
    owner = SimpleNamespace(config={}, model_combo=combo, _model_all_values=['ocagy/gemini-3-flash-high'],
                            ocagy_login_btn=owner_button,
                            _ocagy_login_clicked=lambda: calls.append('login'),
                            _ocagy_logout_clicked=lambda: calls.append('logout'))
    page = WelcomeModelPage(owner)
    try:
        page.sign_in('ocagy')
        assert calls == ['login'] and combo.currentText() == 'ocagy/gemini-3-flash-high'
        assert not page.log_out('ocagy')  # not signed in: nothing to log out of
        owner_button.setText('➕ OCAGY (2)')
        page._mirror_sign_ins()
        assert page.sign_in_buttons['ocagy'].text() == '✓ OCAGY'
        page.sign_in('ocagy')  # signed in: picks the route, does not open another login
        assert calls == ['login']
        assert page.log_out('ocagy') and calls == ['login', 'logout']
    finally:
        page._status_timer.stop()
        page.deleteLater()
        combo.deleteLater()
        owner_button.deleteLater()
        qapp.processEvents()


def test_sessions_tab_ocagy_card_signs_out(qapp):
    from auth_sessions_tab import SESSION_PROVIDERS, SignedInSessionsTab
    calls = []
    main = SimpleNamespace(model_var='ocagy/gemini-3-flash-high', config={},
                           _ocagy_login_clicked=lambda: calls.append('login'),
                           _ocagy_logout_clicked=lambda: calls.append('logout'))
    tab = SignedInSessionsTab(main, providers=[p for p in SESSION_PROVIDERS if p.key == 'ocagy'])
    tab.refresh = lambda: None
    try:
        card = tab.cards['ocagy']
        tab._loading = True
        tab._apply_statuses({'ocagy': []})
        assert card.sign_out_button.isHidden()
        tab._apply_statuses({'ocagy': [{'slot': None, 'signed_in': True, 'detail': 'a@example.com'}]})
        assert not card.sign_out_button.isHidden()
        assert '● Active' in ' '.join(_labels(card))
        card.add_button.click()
        card.sign_out_button.click()
        assert calls == ['login', 'logout']
    finally:
        tab.deleteLater()
        qapp.processEvents()


def test_ocagy_logout_empties_the_plugin_account_store(monkeypatch, tmp_path):
    import ocagy_cli
    store = {'version': 3, 'accounts': [{'email': 'a@example.com'}, {'email': 'b@example.com'}],
             'activeIndex': 1, 'activeIndexByFamily': {'gemini': 1}}
    written = []
    monkeypatch.setattr(ocagy_cli, '_load_account_store', lambda: (tmp_path / 'antigravity-accounts.json', store))
    monkeypatch.setattr(ocagy_cli, '_write_private_json', lambda path, payload: written.append(payload))
    assert ocagy_cli.logout() == 2
    assert written == [{'version': 3, 'accounts': [], 'activeIndex': 0, 'activeIndexByFamily': {}}]
    monkeypatch.setattr(ocagy_cli, '_load_account_store', lambda: (tmp_path / 'x.json', {}))
    assert ocagy_cli.logout() == 0 and len(written) == 1


def test_main_window_has_the_ocagy_logout_handler():
    source = (SRC / 'translator_gui.py').read_text(encoding='utf-8-sig')
    assert 'def _ocagy_logout_clicked(self):' in source and 'def _ocagy_logout_finished(self):' in source


def test_ocagy_tooltips_wrap_and_connect_keeps_the_log_out_hint(qapp):
    # owner 2026-12-08: "also this needs text wrapping" (the OCAGY (1) tooltip was one long line)
    source = (SRC / 'translator_gui.py').read_text(encoding='utf-8-sig')
    for start in ('self.ocagy_login_btn.setToolTip(wrap_tip(\n                "OpenCode and opencode-antigravity-auth are ready.',
                  'self.ocagy_login_btn.setToolTip(wrap_tip(\n            "Uses the OpenCode terminal CLI',
                  'self.ocagy_status_btn.setToolTip(wrap_tip('):
        assert start in source.replace('\r\n', '\n')
    from PySide6.QtWidgets import QComboBox, QPushButton
    from welcome_model_page import WelcomeModelPage, wrap_tip
    combo = QComboBox()
    owner_button = QPushButton('➕ OCAGY (1)')
    owner_button.setToolTip(wrap_tip('OpenCode and opencode-antigravity-auth are ready.'))
    page = WelcomeModelPage(SimpleNamespace(config={}, model_combo=combo, _model_all_values=[],
                                            ocagy_login_btn=owner_button))
    try:
        page._mirror_sign_ins()
        tip = page.sign_in_buttons['ocagy'].toolTip()
        assert tip.endswith('are ready. Right-click to log out.</p></qt>') and tip.count('<qt>') == 1
    finally:
        page._status_timer.stop()
        page.deleteLater()
        combo.deleteLater()
        owner_button.deleteLater()
        qapp.processEvents()


# ---- owner 2026-12-08: "why are vertex and arena unchecked after clicked on? they stay unchecked after a restart"
# and "antigravity/ is also missing here, ensure it is present in the welcome screen as well"

def _connect_page(owner_buttons, **extra):
    from PySide6.QtWidgets import QComboBox, QPushButton
    from welcome_model_page import WelcomeModelPage
    combo = QComboBox()
    combo.setEditable(True)
    buttons = {attr: QPushButton(text) for attr, text in owner_buttons.items()}
    owner = SimpleNamespace(config={}, model_combo=combo, _model_all_values=[], **buttons, **extra)
    return WelcomeModelPage(owner), [combo, *buttons.values()]


def _close(page, widgets, qapp):
    page._status_timer.stop()
    page._stored_timer.stop()
    page.deleteLater()
    for widget in widgets:
        widget.deleteLater()
    qapp.processEvents()


def test_saved_vertex_and_arena_accounts_show_signed_in_without_a_click(qapp):
    from welcome_model_page import STATUS_REFRESHERS
    assert '_update_authgem_login_status' in STATUS_REFRESHERS  # the Vertex button is read at once too
    page, widgets = _connect_page({'authgem_login_btn': '⏳ Gemini', 'autharena_login_btn': 'Arena Login'})
    try:
        page._mirror_sign_ins()
        assert page.sign_in_buttons['authgem'].text() == '⏳ Vertex (pay as you go)'
        assert page.sign_in_buttons['autharena'].text() == 'Arena'
        page._receive_stored_sign_ins({
            'authgem': [{'slot': 2, 'signed_in': True, 'detail': 'a@example.com'}],
            'autharena': [{'slot': 1, 'signed_in': True, 'detail': 'b@example.com', 'account': {'slot': 1}}]})
        assert page.sign_in_buttons['authgem'].text() == '✓ Vertex (pay as you go)'
        assert page.sign_in_buttons['autharena'].text() == '✓ Arena'
        assert page.sign_in_buttons['autharena'].property('signed') == 'true'
        assert 'b@example.com' in page.sign_in_buttons['autharena'].toolTip()
    finally:
        _close(page, widgets, qapp)


def test_saved_sign_ins_are_read_off_the_ui_thread_with_the_sessions_reader(qapp, monkeypatch):
    import auth_sessions_tab
    import welcome_model_page
    seen = []
    monkeypatch.setattr(auth_sessions_tab, 'read_provider', lambda key, *a, **k: seen.append(key) or (
        [{'slot': None, 'signed_in': True, 'detail': ''}] if key == 'search_gemini' else
        [{'slot': 0, 'signed_in': False, 'detail': ''}, {'slot': None, 'signed_in': False, 'error': 'x', 'detail': ''}]))
    assert welcome_model_page.read_stored_sign_ins(['google', 'authgem']) == {
        'google': [{'slot': None, 'signed_in': True, 'detail': ''}], 'authgem': []}
    assert seen == ['search_gemini', 'authgem']
    page, widgets = _connect_page({'autharena_login_btn': 'Arena Login'})
    monkeypatch.setattr(welcome_model_page, 'read_stored_sign_ins',
                        lambda keys: {'autharena': [{'slot': 3, 'signed_in': True, 'detail': ''}]})
    try:
        page._load_stored_sign_ins()
        import time
        end = time.time() + 5
        while page._stored_loading and time.time() < end:
            qapp.processEvents()
        assert page.sign_in_buttons['autharena'].text() == '✓ Arena'
    finally:
        _close(page, widgets, qapp)


def test_log_out_of_a_saved_slot_the_button_does_not_show(qapp):
    calls = []
    controls = SimpleNamespace(accounts_ready=False, saved_accounts=[],
                               toggle=lambda slot, prompt_parent=None: calls.append(('arena', slot)))
    page, widgets = _connect_page({'authgem_login_btn': '🔐 Gemini Login', 'autharena_login_btn': 'Arena Login'},
                                  autharena_controls=controls,
                                  _sign_in_session_slot=lambda key, slot: calls.append((key, slot)))
    try:
        page._receive_stored_sign_ins({
            'authgem': [{'slot': 2, 'signed_in': True, 'detail': ''}],
            'autharena': [{'slot': 1, 'signed_in': True, 'detail': '', 'account': {'slot': 1, 'email': 'b@example.com'}}]})
        assert page.log_out('authgem') and page.log_out('autharena')
        assert calls == [('authgem', 2), ('arena', 1)]
        assert controls.saved_accounts == [{'slot': 1, 'email': 'b@example.com'}]
    finally:
        _close(page, widgets, qapp)


def test_antigravity_is_a_sign_in_with_its_own_log_out(qapp):
    from welcome_model_page import LOG_OUT_HANDLERS, SIGN_INS
    assert ('antigravity', 'Antigravity', 'antigravity/', 'antigravity_login_btn',
            '_antigravity_login_clicked') in SIGN_INS
    assert LOG_OUT_HANDLERS['antigravity'] == '_antigravity_logout_clicked'
    calls = []
    page, widgets = _connect_page({'antigravity_login_btn': '➕ Antigravity (2)'},
                                  _antigravity_login_clicked=lambda: calls.append('login'),
                                  _antigravity_logout_clicked=lambda: calls.append('logout'))
    try:
        page._mirror_sign_ins()
        assert page.sign_in_buttons['antigravity'].text() == '✓ Antigravity'
        assert page.log_out('antigravity') and calls == ['logout']
    finally:
        _close(page, widgets, qapp)
    source = (SRC / 'translator_gui.py').read_text(encoding='utf-8-sig')
    assert 'def _antigravity_logout_clicked(self):' in source and 'def _antigravity_logout_finished(self):' in source


def test_antigravity_logout_deletes_each_account_through_the_proxy(monkeypatch):
    import antigravity_proxy
    deleted = []
    monkeypatch.setattr(antigravity_proxy, '_load_stored_accounts', lambda: [
        {'email': 'a@example.com'}, {'email': 'b+x@example.com'}, {'email': 'a@example.com'}])
    monkeypatch.setattr(antigravity_proxy, 'ensure_proxy_running', lambda log_fn=None: {'running': True})
    monkeypatch.setattr(antigravity_proxy, 'get_proxy_url', lambda: 'http://127.0.0.1:3000')
    monkeypatch.setattr(antigravity_proxy.requests, 'delete',
                        lambda url, timeout: deleted.append(url) or SimpleNamespace(status_code=200, text='OK'))
    assert antigravity_proxy.logout() == 2
    assert deleted == ['http://127.0.0.1:3000/api/accounts/a@example.com',
                       'http://127.0.0.1:3000/api/accounts/b%2Bx@example.com']
    monkeypatch.setattr(antigravity_proxy, '_load_stored_accounts', lambda: [])
    assert antigravity_proxy.logout() == 0 and len(deleted) == 2
