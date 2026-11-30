"""Gemini thinking levels from the model catalog poll: Google's models list has no levels, its thinking docs do; the
poll reads that table in the background, saves it next to model_catalog_cache.json, and the lookup prefers it over
the built-in copy (family rules last). Never fetched during a request."""
import json
import sys
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gemini_policy as gp  # noqa: E402

DOC = """# Thinking

Some text | with a pipe.

## Controlling thinking  {% id="thinking-levels" %}

Gemini models engage in dynamic thinking by default.

| Model | Default Thinking | Levels Supported |
| --- | --- | --- |
| gemini-4-neon | On (high) | low, medium, high, xhigh |
| gemini-3-pro-preview | On (high) | low, high |
| `gemini-5-krypton` | On (medium) | minimal, medium, high |
| gemini-2.5-flash | On | low, medium, high |

### Understanding thinking levels

| Level | Description |
| --- | --- |
| minimal | not a model row |

## Thought signatures
"""


@pytest.fixture(autouse=True)
def fresh_polled_table(monkeypatch):
    monkeypatch.setattr(gp, '_POLLED_THINKING_LEVELS', {})
    monkeypatch.setattr(gp, '_POLLED_THINKING_AT', 0.0)
    monkeypatch.setattr(gp, '_POLLED_THINKING_PATH', None)
    yield


def test_the_doc_table_is_read_from_the_controlling_thinking_section_only():
    assert gp.parse_thinking_levels_doc(DOC) == {
        'gemini-4-neon': ('low', 'medium', 'high', 'xhigh'),
        'gemini-3-pro-preview': ('low', 'high'),
        'gemini-5-krypton': ('minimal', 'medium', 'high'),
        'gemini-2.5-flash': ('low', 'medium', 'high'),
    }
    assert gp.parse_thinking_levels_doc("## Controlling thinking\nno table here\n") == {}
    assert gp.parse_thinking_levels_doc('') == {}


def test_a_poll_saves_the_table_and_the_lookup_prefers_it(tmp_path):
    path = str(tmp_path / gp.GEMINI_THINKING_CACHE_FILENAME)
    fetched = []
    count = gp.poll_gemini_thinking_levels(path, fetch=lambda url, t: fetched.append(url) or DOC)
    assert count == 4 and fetched == [gp.GEMINI_THINKING_DOC_URLS[0]]
    saved = json.loads(Path(path).read_text(encoding='utf-8'))
    assert saved['models']['gemini-5-krypton'] == ['minimal', 'medium', 'high']
    # a model only the poll knows: its documented levels, not the family rule
    assert gp.gemini_supported_thinking_levels('gemini-5-krypton') == ('minimal', 'medium', 'high')
    assert gp.gemini_thinking_level('gemini-5-krypton', 'low') == 'minimal'
    # built-in rows the poll did not list stay
    assert gp.gemini_supported_thinking_levels('gemini-3.8-flash') == ('low', 'medium', 'high')


def test_a_new_session_reads_the_saved_table(tmp_path):
    path = str(tmp_path / gp.GEMINI_THINKING_CACHE_FILENAME)
    Path(path).write_text(json.dumps({'fetched_at': time.time(), 'models': {'gemini-5-krypton': ['low', 'high']}}),
                          encoding='utf-8')
    assert gp.use_polled_thinking_levels(path) == {'gemini-5-krypton': ('low', 'high')}
    assert gp.gemini_supported_thinking_levels('gemini-5-krypton-preview') == ('low', 'high')


def test_a_fresh_table_is_not_fetched_again_unless_forced(tmp_path):
    path = str(tmp_path / gp.GEMINI_THINKING_CACHE_FILENAME)
    gp.poll_gemini_thinking_levels(path, fetch=lambda url, t: DOC)
    calls = []
    assert gp.poll_gemini_thinking_levels(path, fetch=lambda url, t: calls.append(url) or DOC) == 0 and not calls
    assert gp.poll_gemini_thinking_levels(path, force=True, fetch=lambda url, t: calls.append(url) or DOC) == 4
    assert calls


def test_a_failed_or_changed_page_keeps_the_saved_and_built_in_tables(tmp_path):
    path = str(tmp_path / gp.GEMINI_THINKING_CACHE_FILENAME)

    def broken(url, timeout):
        if url == gp.GEMINI_THINKING_DOC_URLS[0]:
            raise OSError('offline')
        return "## Controlling thinking\nThe table moved somewhere else.\n"

    assert gp.poll_gemini_thinking_levels(path, force=True, fetch=broken) == 0
    assert not Path(path).exists()
    assert gp.gemini_supported_thinking_levels('gemini-3-pro-preview') == ('low', 'high')       # built-in
    assert gp.gemini_supported_thinking_levels('gemini-4-boron') == ('low', 'medium', 'high')    # family rule


def test_the_catalog_poll_refreshes_the_levels_only_when_a_gemini_catalog_came_back(tmp_path, monkeypatch):
    import model_options

    from test_model_options_catalog import _isolated_cache
    _isolated_cache(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(model_options, '_poll_gemini_thinking_levels', lambda force: calls.append(force))
    ok = {'models': [{'name': 'models/gemini-4-argon', 'supportedGenerationMethods': ['generateContent']}]}
    monkeypatch.setattr(model_options, '_http_get_json', lambda url, headers, timeout: ok)
    result = model_options.refresh_provider_model_catalogs(
        active_model='gemini-3.8-flash', active_api_key='good-gemini-key', only_provider='gemini', timeout=0.1)
    assert result.statuses['gemini'].startswith('online') and calls == [False]      # a provider poll: daily TTL

    def offline(url, headers, timeout):
        raise OSError('offline')

    monkeypatch.setattr(model_options, '_http_get_json', offline)
    model_options.refresh_provider_model_catalogs(
        active_model='gemini-3.8-flash', active_api_key='good-gemini-key', only_provider='gemini', timeout=0.1)
    assert calls == [False]                                                       # no Gemini catalog: no poll
    assert model_options.gemini_thinking_cache_path() == str(tmp_path / gp.GEMINI_THINKING_CACHE_FILENAME)


def test_the_background_poll_can_be_turned_off(monkeypatch):
    import model_options

    started = []
    monkeypatch.setenv('GLOSSARION_DISABLE_THINKING_DOC_FETCH', '1')
    monkeypatch.setattr(model_options.threading, 'Thread', lambda *a, **k: started.append(1))
    model_options._poll_gemini_thinking_levels(force=True)
    assert not started
