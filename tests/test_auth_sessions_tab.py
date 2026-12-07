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
