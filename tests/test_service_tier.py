import os
from types import SimpleNamespace

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import unified_api_client as api
from multi_api_key_manager import APIKeyEntry
from request_parameters import (
    display_parameter_value, normalize_request_parameters, parse_parameter_value,
)
from unified_api_client import UnifiedClient


@pytest.fixture(autouse=True)
def _fake_sdk_replies_are_not_streams(monkeypatch):
    """These fakes answer with one reply; tests/test_nanogpt_quiet_stream.py covers the stream itself."""
    monkeypatch.setattr(UnifiedClient, "_must_stream_to_stay_connected", lambda self, provider: False)


@pytest.mark.parametrize('choice,openai,gemini,nanogpt,openrouter', [
    ('off', None, None, None, None),
    ('standard', 'default', 'standard', 'default', 'default'),
    ('flex', 'flex', 'flex', 'flex', 'flex'),
    ('fast', 'priority', 'priority', 'fast', 'priority'),
    ('priority', 'priority', 'priority', 'priority', 'priority'),
])
def test_service_tier_provider_mapping(monkeypatch, choice, openai, gemini, nanogpt, openrouter):
    monkeypatch.setenv('GEMINI_SERVICE_TIER', choice)
    assert UnifiedClient._selected_service_tier('openai') == openai
    assert UnifiedClient._selected_service_tier('gemini-native') == gemini
    assert UnifiedClient._selected_service_tier('nanogpt') == nanogpt
    assert UnifiedClient._selected_service_tier('openrouter') == openrouter


def test_removed_gemini_flex_flag_no_longer_pins_openrouter(monkeypatch):
    monkeypatch.setenv('OPENROUTER_GEMINI_FLEX', '1')
    monkeypatch.setenv('OPENROUTER_PREFERRED_PROVIDER', 'Auto')
    assert UnifiedClient._openrouter_provider_routing(
        UnifiedClient.__new__(UnifiedClient), 'google/gemini-2.5-flash'
    ) is None


def test_or_prefix_uses_openrouter_transport(monkeypatch, tmp_path):
    client = UnifiedClient('test-key', 'or/google/gemini-2.5-flash', str(tmp_path))
    monkeypatch.setattr(client, '_apply_individual_key_endpoint_if_needed', lambda: None)
    monkeypatch.setattr(client, '_send_openai_compatible', lambda **kwargs: kwargs)
    request = client._send_openai_provider_router(
        [{'role': 'user', 'content': 'Hello'}], 0.5, 100, response_name='route-test'
    )
    assert request['provider'] == 'openrouter'
    assert request['base_url'] == 'https://openrouter.ai/api/v1'


@pytest.mark.parametrize('provider,model,base_url,choice,expected', [
    ('openai', 'gpt-4o', 'https://api.openai.com/v1', 'off', None),
    ('openai', 'gpt-4o', 'https://api.openai.com/v1', 'standard', 'default'),
    ('openai', 'gpt-4o', 'https://api.openai.com/v1', 'fast', 'priority'),
    ('nanogpt', 'nan/openai/gpt-5.5', 'https://nano-gpt.com/api/v1', 'off', None),
    ('nanogpt', 'nan/openai/gpt-5.5', 'https://nano-gpt.com/api/v1', 'standard', 'default'),
    ('nanogpt', 'nan/openai/gpt-5.5', 'https://nano-gpt.com/api/v1', 'flex', 'flex'),
    ('nanogpt', 'nan/google/gemini-flash-latest', 'https://nano-gpt.com/api/v1', 'flex', 'flex'),
    ('nanogpt', 'nan/anthropic/claude-opus-latest', 'https://nano-gpt.com/api/v1', 'flex', None),
    ('nanogpt', 'nan/deepseek/deepseek-v4-pro', 'https://nano-gpt.com/api/v1', 'standard', None),
    ('nanogpt', 'nan/qwen-3.6-plus', 'https://nano-gpt.com/api/v1', 'priority', None),
    ('openrouter', 'or/google/gemini-2.5-flash', 'https://openrouter.ai/api/v1', 'off', None),
    ('openrouter', 'or/google/gemini-2.5-flash', 'https://openrouter.ai/api/v1', 'standard', 'default'),
    ('openrouter', 'or/google/gemini-2.5-flash', 'https://openrouter.ai/api/v1', 'flex', 'flex'),
    ('openrouter', 'or/openai/gpt-5.5', 'https://openrouter.ai/api/v1', 'flex', 'flex'),
    ('openrouter', 'or/~openai/gpt-latest', 'https://openrouter.ai/api/v1', 'fast', 'priority'),
    ('openrouter', 'or/anthropic/claude-opus-latest', 'https://openrouter.ai/api/v1', 'priority', None),
    ('openrouter', 'or/deepseek/deepseek-v4-pro', 'https://openrouter.ai/api/v1', 'flex', None),
    ('openrouter', 'or/google/gemma-3-27b-it', 'https://openrouter.ai/api/v1', 'standard', None),
    ('openrouter', 'or/x-ai/grok-4', 'https://openrouter.ai/api/v1', 'flex', None),
])
@pytest.mark.parametrize('use_sdk', [True, False])
def test_service_tier_reaches_request_payload(
    monkeypatch, use_sdk, provider, model, base_url, choice, expected
):
    calls = []
    logs = []
    monkeypatch.setenv('GEMINI_SERVICE_TIER', choice)
    monkeypatch.setenv('USE_CUSTOM_OPENAI_ENDPOINT', '0')
    monkeypatch.setenv('ENABLE_STREAMING', '0')
    monkeypatch.setenv('OPENROUTER_PREFERRED_PROVIDER', 'Auto')
    budget_mode = (
        provider == 'openrouter' and model == 'or/google/gemini-2.5-flash' and choice == 'flex'
    )
    if provider == 'openrouter':
        monkeypatch.setenv('ENABLE_GPT_THINKING', '1')
        monkeypatch.setenv('GPT_REASONING_TOKENS', '2000')
        monkeypatch.setenv('GPT_EFFORT', 'high')
        monkeypatch.setenv('OPENROUTER_USE_REASONING_TOKENS', '1' if budget_mode else '0')
        monkeypatch.setattr(api, 'print', lambda *args, **_kwargs: logs.append(' '.join(map(str, args))))
    request_model = model.removeprefix('nan/').removeprefix('or/')
    if provider == 'nanogpt':
        monkeypatch.setattr(api.requests, 'get', lambda *_args, **_kwargs:
                            pytest.fail('Tier selection must not require model discovery'))
    if use_sdk:
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='OK'), finish_reason='stop')],
                usage=None,
            )
        fake_sdk = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: None,
        )
        monkeypatch.setattr(api.openai, 'OpenAI', lambda **kwargs: fake_sdk)
        monkeypatch.setattr(api, 'httpx', None)
    client = UnifiedClient('test-key', model, os.getcwd())
    if provider == 'openai':
        monkeypatch.setattr(client, '_debug_log', logs.append)
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: False)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    monkeypatch.setattr(client, '_save_response', lambda *args, **kwargs: None)
    monkeypatch.setattr(client, '_should_show_api_lifecycle_logs', lambda: False)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)
        monkeypatch.setattr(client, '_http_request_with_retries', lambda **kwargs: (
            calls.append(kwargs['json']) or SimpleNamespace(
                headers={'content-type': 'application/json'},
                json=lambda: {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]},
            )
        ))
    result = client._send_openai_compatible(
        [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
        base_url, 'tier-test', provider=provider, model_override=request_model,
    )
    assert result.content == 'OK'
    if expected is None:
        assert 'service_tier' not in calls[0]
    else:
        assert calls[0]['service_tier'] == expected
    if provider == 'openai':
        request_logs = [line for line in logs if '[openai] service_tier=' in line]
        if expected is None:
            assert request_logs == []
        else:
            assert request_logs == [f'⚙️ [openai] service_tier={expected} (model={request_model})']
    if provider == 'openrouter':
        log = '\n'.join(logs)
        request_logs = [line for line in logs if '🧠 [openrouter] Thinking' in line]
        assert request_logs
        reasoning = calls[0].get('reasoning', calls[0].get('extra_body', {}).get('reasoning'))
        if budget_mode:
            assert reasoning['max_tokens'] == 2000
            assert 'effort' not in reasoning
            assert f'Thinking enabled for {request_model}: max_tokens=2,000' in log
        else:
            assert reasoning['effort'] == 'high'
            assert 'max_tokens' not in reasoning
            assert f'Thinking enabled for {request_model}: effort=high' in log
        if expected is None:
            assert all('service_tier=' not in line for line in request_logs)
        else:
            assert any(f'service_tier={expected}' in line for line in request_logs)


@pytest.mark.parametrize('use_sdk', [True, False])
@pytest.mark.parametrize('choice,key_tier,expected_tier', [
    ('off', None, None),
    ('flex', None, 'flex'),
    ('standard', 'flex', 'flex'),
])
def test_official_openai_log_matches_sent_service_tier(
    monkeypatch, use_sdk, choice, key_tier, expected_tier
):
    calls = []
    logs = []
    monkeypatch.setenv('GEMINI_SERVICE_TIER', choice)
    monkeypatch.setenv('ENABLE_GPT_THINKING', '1')
    monkeypatch.setenv('GPT_EFFORT', 'medium')
    monkeypatch.setenv('ENABLE_STREAMING', '0')
    monkeypatch.setenv('USE_CUSTOM_OPENAI_ENDPOINT', '0')
    response_body = {'status': 'completed', 'output': [{'type': 'message', 'content': [
        {'type': 'output_text', 'text': 'OK'},
    ]}]}
    if use_sdk:
        def create(**kwargs):
            calls.append(kwargs)
            return response_body
        fake_sdk = SimpleNamespace(
            responses=SimpleNamespace(create=create), close=lambda: None,
        )
        monkeypatch.setattr(api.openai, 'OpenAI', lambda **_kwargs: fake_sdk)
        monkeypatch.setattr(api, 'httpx', None)

    client = UnifiedClient('test-key', 'gpt-6-luna', os.getcwd())
    if key_tier:
        client._apply_key_runtime_overrides(key_entry=APIKeyEntry(
            'test-key', 'gpt-6-luna', request_parameters={'service_tier': key_tier},
        ))
    monkeypatch.setattr(client, '_debug_log', logs.append)
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: False)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    monkeypatch.setattr(client, '_save_response', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(client, '_should_show_api_lifecycle_logs', lambda: False)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)
        monkeypatch.setattr(client, '_http_request_with_retries', lambda **kwargs: (
            calls.append(kwargs['json']) or SimpleNamespace(
                headers={'content-type': 'application/json'}, json=lambda: response_body,
            )
        ))

    result = client._send_openai_compatible(
        [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
        'https://api.openai.com/v1', 'openai-log-test', provider='openai',
    )

    assert result.content == 'OK'
    assert calls[0].get('service_tier') == expected_tier
    request_logs = [line for line in logs if '🧠 [openai] reasoning_effort=' in line]
    assert request_logs == [
        f'🧠 [openai] reasoning_effort=medium'
        + (f', service_tier={expected_tier}' if expected_tier else '')
        + ' (model=gpt-6-luna)'
    ]


def test_openrouter_sdk_parse_fallback_preserves_tier_and_logs_http_request(monkeypatch):
    calls = []
    logs = []
    model = 'openai/gpt-6-luna'
    monkeypatch.setenv('GEMINI_SERVICE_TIER', 'flex')
    monkeypatch.setenv('ENABLE_GPT_THINKING', '1')
    monkeypatch.setenv('GPT_REASONING_TOKENS', '2000')
    monkeypatch.setenv('GPT_EFFORT', 'high')
    monkeypatch.setenv('OPENROUTER_USE_REASONING_TOKENS', '0')
    monkeypatch.setenv('ENABLE_STREAMING', '0')
    monkeypatch.setattr(api, 'print', lambda *args, **_kwargs: logs.append(' '.join(map(str, args))))

    def sdk_create(**_kwargs):
        raise ValueError('Expecting value')

    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=sdk_create)),
        close=lambda: None,
    )
    monkeypatch.setattr(api.openai, 'OpenAI', lambda **_kwargs: fake_sdk)
    monkeypatch.setattr(api, 'httpx', None)

    client = UnifiedClient('test-key', f'or/{model}', os.getcwd())
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: False)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    monkeypatch.setattr(client, '_save_response', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(client, '_http_request_with_retries', lambda **kwargs: (
        calls.append(kwargs['json']) or SimpleNamespace(
            headers={'content-type': 'application/json'},
            json=lambda: {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]},
        )
    ))

    result = client._send_openai_compatible(
        [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
        'https://openrouter.ai/api/v1', 'fallback-tier-test',
        provider='openrouter', model_override=model,
    )

    assert result.content == 'OK'
    assert calls[0]['service_tier'] == 'flex'
    assert calls[0]['reasoning']['effort'] == 'high'
    assert 'max_tokens' not in calls[0]['reasoning']
    assert sum('Thinking enabled for openai/gpt-6-luna: effort=high, service_tier=flex' in line
               for line in logs) == 2


@pytest.mark.parametrize('use_sdk', [True, False])
@pytest.mark.parametrize('provider,model', [
    ('nanogpt', 'anthropic/claude-opus-latest'),
    ('openrouter', 'deepseek/deepseek-v4-pro'),
    ('custom_openai', 'unknown-model'),
])
def test_force_service_tier_on_unknown_compatible_routes(monkeypatch, use_sdk, provider, model):
    calls = []
    monkeypatch.setenv('GEMINI_SERVICE_TIER', 'flex')
    monkeypatch.setenv('FORCE_SERVICE_TIER_UNKNOWN_ROUTES', '1')
    monkeypatch.setenv('ENABLE_GPT_THINKING', '0')
    monkeypatch.setenv('ENABLE_STREAMING', '0')
    monkeypatch.setattr(api.requests, 'get', lambda *_args, **_kwargs: (
        pytest.fail('Unknown NanoGPT routes must not run the known-model tier preflight')
    ))
    if use_sdk:
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='OK'), finish_reason='stop')],
                usage=None,
            )
        fake_sdk = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: None,
        )
        monkeypatch.setattr(api.openai, 'OpenAI', lambda **_kwargs: fake_sdk)
        monkeypatch.setattr(api, 'httpx', None)

    client_model = (f'nan/{model}' if provider == 'nanogpt' else
                    'gpt-4o' if provider == 'custom_openai' else f'or/{model}')
    client = UnifiedClient('test-key', client_model, os.getcwd())
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: False)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    monkeypatch.setattr(client, '_save_response', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(client, '_should_show_api_lifecycle_logs', lambda: False)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)
        monkeypatch.setattr(client, '_http_request_with_retries', lambda **kwargs: (
            calls.append(kwargs['json']) or SimpleNamespace(
                headers={'content-type': 'application/json'},
                json=lambda: {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]},
            )
        ))

    result = client._send_openai_compatible(
        [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
        'https://example.test/v1', 'forced-tier-test', provider=provider, model_override=model,
    )

    assert result.content == 'OK'
    assert calls[0]['service_tier'] == 'flex'


@pytest.mark.parametrize('use_sdk', [True, False])
@pytest.mark.parametrize('tier', ['off', 'flex'])
def test_nanogpt_logs_sent_effort_and_tier_without_budget_tokens(
    monkeypatch, use_sdk, tier,
):
    calls = []
    logs = []
    model = 'openai/gpt-6-luna'
    monkeypatch.setattr(api, 'print', lambda *args, **_kwargs: logs.append(' '.join(map(str, args))))
    monkeypatch.setenv('ENABLE_GPT_THINKING', '1')
    monkeypatch.setenv('GPT_REASONING_TOKENS', '2000')
    monkeypatch.setenv('GPT_EFFORT', 'medium')
    monkeypatch.setenv('GEMINI_SERVICE_TIER', tier)
    monkeypatch.setenv('ENABLE_STREAMING', '0')
    monkeypatch.setenv('USE_CUSTOM_OPENAI_ENDPOINT', '0')
    monkeypatch.setattr(api.requests, 'get', lambda *_args, **_kwargs:
                        pytest.fail('Tier selection must not require model discovery'))
    if use_sdk:
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='OK'), finish_reason='stop')],
                usage=None,
            )
        fake_sdk = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: None,
        )
        monkeypatch.setattr(api.openai, 'OpenAI', lambda **_kwargs: fake_sdk)
        monkeypatch.setattr(api, 'httpx', None)

    client = UnifiedClient('test-key', f'nan/{model}', os.getcwd())
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: False)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    monkeypatch.setattr(client, '_save_response', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(client, '_should_show_api_lifecycle_logs', lambda: False)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)
        monkeypatch.setattr(client, '_http_request_with_retries', lambda **kwargs: (
            calls.append(kwargs['json']) or SimpleNamespace(
                headers={'content-type': 'application/json'},
                json=lambda: {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]},
            )
        ))

    result = client._send_openai_compatible(
        [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
        'https://nano-gpt.com/api/v1', 'nano-options-test',
        provider='nanogpt', model_override=model,
    )

    assert result.content == 'OK'
    payload = calls[0]
    reasoning = payload.get('extra_body', payload) if use_sdk else payload
    assert reasoning['reasoning_effort'] == 'medium'
    assert 'thinking' not in reasoning
    assert 'budget_tokens' not in str(payload)
    assert payload.get('service_tier') == (None if tier == 'off' else 'flex')
    log = '\n'.join(logs)
    assert f'Thinking enabled for {model}: effort=medium' in log
    assert 'budget_tokens' not in log
    assert ('service_tier=flex' in log) == (tier == 'flex')


def test_custom_request_parameter_values_and_key_serialization():
    parameters = {
        'service_tier': 'flex', 'top_p': 0.7,
        'metadata': {'source': 'test'}, 'model': 'blocked',
    }
    key = APIKeyEntry('key', 'nan/openai/gpt-5.5', request_parameters=parameters)
    assert key.request_parameters == {
        'service_tier': 'flex', 'top_p': 0.7, 'metadata': {'source': 'test'},
    }
    assert APIKeyEntry.from_dict(key.to_dict()).request_parameters == key.request_parameters
    assert parse_parameter_value(display_parameter_value('123')) == '123'
    assert parse_parameter_value(display_parameter_value({'enabled': True})) == {'enabled': True}
    assert normalize_request_parameters({'messages': [], 'x': float('nan')}) == {}


def test_custom_request_parameter_double_click_suggestion():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel
    from individual_endpoint_dialog import RequestParametersEditor

    app = QApplication.instance() or QApplication([])
    editor = RequestParametersEditor()
    suggestion = next(label for label in editor.findChildren(QLabel)
                      if 'double-click to add' in label.text())
    QTest.mouseDClick(suggestion, Qt.LeftButton)
    editor.add_row('unused', '')
    editor.add_row('', '')
    assert editor.parameters() == {'service_tier': 'flex'}
    editor.set_parameter('explicit_empty', '""')
    assert editor.parameters()['explicit_empty'] == ''
    editor.close()
    assert app is not None


def test_custom_request_parameters_save_without_endpoint():
    from PySide6.QtWidgets import QApplication
    from individual_endpoint_dialog import IndividualEndpointDialog

    app = QApplication.instance() or QApplication([])
    key = APIKeyEntry('key', 'nan/openai/gpt-5.5')
    config = {'multi_api_keys': [key.to_dict()]}
    gui = SimpleNamespace(config=config, save_config=lambda **kwargs: None)
    dialog = IndividualEndpointDialog(None, gui, key, lambda: None, lambda message: None)
    dialog.request_parameters_editor.set_parameter('service_tier', 'flex')
    dialog._on_save()
    assert key.request_parameters == {'service_tier': 'flex'}
    assert config['multi_api_keys'][0]['request_parameters'] == {'service_tier': 'flex'}
    assert not key.use_individual_endpoint
    dialog.close()
    assert app is not None


@pytest.mark.parametrize('use_sdk', [True, False])
def test_custom_request_parameters_reach_selected_nanogpt_key(monkeypatch, use_sdk):
    calls = []
    monkeypatch.setenv('GEMINI_SERVICE_TIER', 'standard')
    monkeypatch.setenv('FORCE_SERVICE_TIER_UNKNOWN_ROUTES', '1')
    monkeypatch.setenv('USE_CUSTOM_OPENAI_ENDPOINT', '0')
    monkeypatch.setenv('ENABLE_STREAMING', '0')
    monkeypatch.setenv('SAVE_PAYLOAD', '0')
    if use_sdk:
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='OK'), finish_reason='stop')],
                usage=None,
            )
        fake_sdk = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: None,
        )
        monkeypatch.setattr(api.openai, 'OpenAI', lambda **kwargs: fake_sdk)
        monkeypatch.setattr(api, 'httpx', None)

    client = UnifiedClient('test-key', 'nan/openai/gpt-5.5', '.')
    key = APIKeyEntry('test-key', 'nan/openai/gpt-5.5', request_parameters={
        'service_tier': 'flex', 'top_p': 0.7,
    })
    client._apply_key_runtime_overrides(key_entry=key)
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: False)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    monkeypatch.setattr(client, '_save_response', lambda *args, **kwargs: None)
    monkeypatch.setattr(client, '_should_show_api_lifecycle_logs', lambda: False)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)
        monkeypatch.setattr(client, '_http_request_with_retries', lambda **kwargs: (
            calls.append(kwargs['json']) or SimpleNamespace(
                headers={'content-type': 'application/json'},
                json=lambda: {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]},
            )
        ))

    result = client._send_openai_compatible(
        [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
        'https://nano-gpt.com/api/v1', 'parameter-test',
        provider='nanogpt', model_override='openai/gpt-5.5',
    )
    assert result.content == 'OK'
    assert calls[0]['service_tier'] == 'flex'
    assert (calls[0]['extra_body']['top_p'] if use_sdk else calls[0]['top_p']) == 0.7

    client._apply_key_runtime_overrides(key_entry=APIKeyEntry('other', 'nan/openai/gpt-5.5'))
    assert client._active_request_parameters() == {}


@pytest.mark.parametrize('use_sdk,streaming', [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize('model', ['google/gemini-3.1-flash-lite', 'openai/gpt-6-luna'])
def test_nanogpt_flex_sent_without_catalog_metadata(monkeypatch, tmp_path, use_sdk, streaming, model):
    """Exercise the actual transports when model discovery has no tier metadata."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    requests_received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, body):
            encoded = json.dumps(body).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            requests_received.append(('GET', self.path, None))
            self.respond({'data': [{'id': model}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests_received.append(('POST', self.path, payload))
            if payload.get('stream'):
                chunk = {
                    'id': 'tier-check', 'object': 'chat.completion.chunk', 'created': 0,
                    'model': model,
                    'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'OK'},
                                 'finish_reason': 'stop'}],
                }
                encoded = ('data: ' + json.dumps(chunk) + '\n\ndata: [DONE]\n\n').encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            else:
                self.respond({
                    'id': 'tier-check', 'object': 'chat.completion', 'created': 0,
                    'model': model,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'},
                                 'finish_reason': 'stop'}],
                })

    for name, value in {
        'GEMINI_SERVICE_TIER': 'flex', 'FORCE_SERVICE_TIER_UNKNOWN_ROUTES': '0',
        'USE_CUSTOM_OPENAI_ENDPOINT': '0', 'ENABLE_STREAMING': '1' if streaming else '0',
        'SEND_INTERVAL_SECONDS': '0', 'MAX_RETRIES': '1',
        'ENABLE_GPT_THINKING': '1', 'GPT_EFFORT': 'medium', 'NO_PROXY': '127.0.0.1,localhost',
    }.items():
        monkeypatch.setenv(name, value)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = UnifiedClient('local-test-key', f'nan/{model}', str(tmp_path))
        response = client._send_openai_compatible(
            [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
            f'http://127.0.0.1:{server.server_port}/v1', 'tier-check',
            provider='nanogpt', model_override=model,
        )
        assert response.content == 'OK'
        assert len(requests_received) == 1
        method, path, payload = requests_received[0]
        assert (method, path) == ('POST', '/v1/chat/completions')
        assert payload['model'] == model
        assert payload['service_tier'] == 'flex'
        assert payload['reasoning_effort'] == 'medium'
        assert bool(payload.get('stream')) == streaming
        assert 'provider' not in payload
        assert 'thinking' not in payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def flex_refusing_server(monkeypatch):
    """An OpenAI-style server whose model refuses flex, as api.openai.com does for GPT-6.3 Astra."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    tiers = []
    answer = {'status': 400, 'code': None, 'refuses': ['flex'], 'message': (
        'This model does not support service_tier=flex. Use background=true with '
        'background_options.completion_window instead.')}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            tiers.append(body.get('service_tier'))
            status, kind = 200, 'application/json'
            if body.get('service_tier') in answer['refuses']:
                status = answer['status']
                reply = json.dumps({'error': {'message': answer['message'], 'type': 'invalid_request_error',
                                              'param': 'service_tier', 'code': answer['code']}})
            elif body.get('stream'):
                kind = 'text/event-stream'
                chunk = {'id': 'x', 'object': 'chat.completion.chunk', 'created': 1, 'model': body['model'],
                         'choices': [{'index': 0, 'delta': {'content': 'OK'}, 'finish_reason': 'stop'}]}
                reply = f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'
            else:
                reply = json.dumps({'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': body['model'],
                                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'},
                                                 'finish_reason': 'stop'}]})
            data = reply.encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(UnifiedClient, '_flex_refused_models', {})
    yield SimpleNamespace(url=f'http://127.0.0.1:{server.server_port}/v1', tiers=tiers, answer=answer)
    server.shutdown()
    server.server_close()


def _flex_client(monkeypatch, tmp_path, streaming, use_sdk, key_tier=None):
    monkeypatch.setenv('GEMINI_SERVICE_TIER', 'off' if key_tier else 'flex')
    monkeypatch.setenv('USE_CUSTOM_OPENAI_ENDPOINT', '0')
    client = UnifiedClient('test-key', 'gpt-6.3-astra', str(tmp_path))
    if key_tier:
        client._apply_key_runtime_overrides(key_entry=APIKeyEntry(
            'test-key', 'gpt-6.3-astra', request_parameters={'service_tier': key_tier},
        ))
    monkeypatch.setattr(client, '_get_max_retries', lambda: 1)
    monkeypatch.setattr(client, '_get_send_interval', lambda: 0)
    monkeypatch.setattr(client, '_streaming_enabled', lambda: streaming)
    monkeypatch.setattr(client, '_is_stop_requested', lambda: False)
    if not use_sdk:
        monkeypatch.setattr(api, 'openai', None)
    return client


@pytest.mark.parametrize('use_sdk,streaming,key_tier', [
    (True, False, None), (True, True, None), (True, False, 'flex'), (False, False, None), (False, False, 'flex'),
])
def test_a_model_that_refuses_flex_is_sent_at_the_normal_tier(
    monkeypatch, tmp_path, flex_refusing_server, use_sdk, streaming, key_tier
):
    logs = []
    monkeypatch.setattr(api, 'print', lambda *args, **_kwargs: logs.append(' '.join(map(str, args))))
    client = _flex_client(monkeypatch, tmp_path, streaming, use_sdk, key_tier)
    for _ in range(2):
        result = client._send_openai_compatible(
            [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
            flex_refusing_server.url, 'flex-test', provider='openai',
        )
        assert result.content == 'OK'
    # refused once, repeated at the normal tier, and the next request does not ask for flex again
    assert flex_refusing_server.tiers == ['flex', 'default', 'default']
    assert sum('does not support the flex tier' in line for line in logs) == 1


def test_flex_without_capacity_is_not_a_refusal(monkeypatch, tmp_path, flex_refusing_server):
    flex_refusing_server.answer.update(status=429, code='flex_unavailable', message='Flex is unavailable.')
    client = _flex_client(monkeypatch, tmp_path, False, False)
    with pytest.raises(api.UnifiedClientError):
        client._send_openai_compatible(
            [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
            flex_refusing_server.url, 'flex-test', provider='openai',
        )
    assert set(flex_refusing_server.tiers) == {'flex'}
    assert not UnifiedClient._flex_refused_models


def test_only_a_flex_refusal_changes_the_tier(monkeypatch):
    monkeypatch.setattr(UnifiedClient, '_flex_refused_models', {})
    repair = UnifiedClient._repair_refused_flex
    assert not repair({'model': 'm', 'service_tier': 'flex'}, 'openai', 400, 'Invalid image')
    assert not repair({'model': 'm', 'service_tier': 'default'}, 'openai', 400, 'service_tier is not supported')
    assert not repair({'model': 'm', 'service_tier': 'priority'}, 'openai', 400, 'service_tier is not supported')
    payload = {'model': 'm', 'service_tier': 'flex'}
    assert repair(payload, 'openai', 400, 'Flex is not available for this model.')
    assert payload == {'model': 'm', 'service_tier': 'default'}
    other = {'model': 'm', 'service_tier': 'flex'}
    assert repair(other, 'deepseek', 400, 'unknown field service_tier') and 'service_tier' not in other


@pytest.mark.parametrize('use_sdk', [True, False])
def test_a_refusal_that_comes_back_sends_no_tier(monkeypatch, tmp_path, flex_refusing_server, use_sdk):
    flex_refusing_server.answer['refuses'] = ['flex', 'default']
    client = _flex_client(monkeypatch, tmp_path, False, use_sdk)
    for _ in range(2):
        assert client._send_openai_compatible(
            [{'role': 'user', 'content': 'Reply OK.'}], 0.5, 100,
            flex_refusing_server.url, 'flex-test', provider='openai',
        ).content == 'OK'
    assert flex_refusing_server.tiers == ['flex', 'default', None, None]


@pytest.mark.parametrize('batch', ['0', '1'])
def test_flex_refusal_through_send_with_batch_mode_off_and_on(
    monkeypatch, tmp_path, flex_refusing_server, batch
):
    """The app's own entry point; batch mode sends from several threads, each with its own client."""
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.chdir(tmp_path)
    for name, value in {
        'BATCH_TRANSLATION': batch, 'BATCH_SIZE': '4', 'GEMINI_SERVICE_TIER': 'flex', 'ENABLE_STREAMING': '1',
        'SEND_INTERVAL_SECONDS': '0', 'USE_CUSTOM_OPENAI_ENDPOINT': '1', 'USE_MULTI_API_KEYS': '0',
        'OPENAI_CUSTOM_BASE_URL': flex_refusing_server.url, 'MAX_RETRIES': '1',
    }.items():
        monkeypatch.setenv(name, value)
    logs = []
    monkeypatch.setattr(api, 'print', lambda *args, **_kwargs: logs.append(' '.join(map(str, args))))

    def one(number):
        client = UnifiedClient('test-key', 'gpt-6.3-astra', str(tmp_path))
        return client.send([{'role': 'user', 'content': f'Reply OK {number}.'}], 0.5, 100, context='translation')[0]

    with ThreadPoolExecutor(4 if batch == '1' else 1) as pool:
        assert list(pool.map(one, range(4))) == ['OK'] * 4
    tiers = flex_refusing_server.tiers
    assert tiers.count('default') == 4 and set(tiers) == {'flex', 'default'}
    if batch == '0':
        assert tiers.count('flex') == 1
    assert sum('does not support the flex tier' in line for line in logs) == 1
