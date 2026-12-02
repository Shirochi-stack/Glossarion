"""The QA Scanner's AI truncation checker client: its key priority, key pool, QA scan keys and endpoint.

GUI-free. Shared by the AI truncation detection step of ``scan_html_folder`` and the AI image review step
(``qa_image_review_core``) so both build their client the same way.
"""

import json
import os


class AiTruncationClient:
    """The built client plus what is needed to build more like it (the truncation checker's per-worker
    clients when its dedicated key pool is on)."""

    def __init__(self, client, config, api_key, model, output_dir, client_config, context, force_stopped,
                 live_config=None):
        self.client = client
        self.config = config  # the live config with the dedicated endpoint applied when one is set
        self.live_config = live_config  # the live config as loaded (no dedicated endpoint)
        self.api_key = api_key
        self.model = model
        self.output_dir = output_dir
        self.client_config = client_config
        self.context = context
        self.force_stopped = force_stopped

    def new_client(self):
        """Another client with the same key, model, endpoint and stop wiring."""
        return _create(self.api_key, self.model, self.output_dir, self.client_config, self.context,
                       self.force_stopped)


def _create(api_key, model, output_dir, client_config, context, force_stopped):
    from extract_glossary_from_epub import create_client_with_multi_key_support

    client = create_client_with_multi_key_support(api_key, model, output_dir, client_config)
    client.context = context
    # Wire QA scanner's force stop into the client so in-flight API calls
    # abort immediately on it. A graceful stop lets them finish.
    client._stop_callback = force_stopped
    return client


def build_ai_truncation_client(qa_settings, folder_path, log, force_stopped=None, config_path=None,
                               context='qa_truncation'):
    """Build the client of the AI Truncation Detection settings: its dedicated key / model / endpoint, else the
    live main GUI key and model; its key pool or the QA scan keys when on. Sets the key-pool and QA scan key
    environment variables. ``config_path``: the config.json read when no live config was injected. Raises when
    the key pool is on but has no usable key. Returns an :class:`AiTruncationClient`."""
    from unified_api_client import UnifiedClient

    # Use the live decrypted config injected by QA_Scanner_GUI
    # (config.json on disk is encrypted, so we MUST use the injected values)
    _ai_config = qa_settings.get('_live_config', {})
    if not _ai_config:
        # Fallback: try to load and decrypt config from file
        if config_path and os.path.exists(config_path):
            try:
                from api_key_encryption import decrypt_config
                with open(config_path, 'r', encoding='utf-8') as _cf:
                    _ai_config = decrypt_config(json.load(_cf))
            except Exception:
                _ai_config = {}
    _live_config = _ai_config

    # Dedicated AI truncation API settings (from QA Scanner settings dialog)
    _dedicated_key = qa_settings.get('ai_truncation_api_key', '').strip()
    _dedicated_model = qa_settings.get('ai_truncation_model', '').strip()
    _dedicated_url = qa_settings.get('ai_truncation_endpoint_url', '').strip()

    _ai_pool_enabled = bool(_ai_config.get('use_ai_truncation_detection_keys', False))
    _ai_pool_keys = _ai_config.get('ai_truncation_detection_keys', [])
    if not isinstance(_ai_pool_keys, list):
        _ai_pool_keys = []
    # Multi-instance: only the scanning instance's keys; with none of them the pool is off
    # for it (its Translation keys do the work)
    from instance_plan import scope_keys
    _ai_pool_scoped = scope_keys(_ai_pool_keys)
    if _ai_pool_scoped is not _ai_pool_keys:
        _ai_pool_keys = _ai_pool_scoped
        _ai_pool_enabled = _ai_pool_enabled and any(
            isinstance(key, dict) and key.get('enabled', True) and key.get('model')
            for key in _ai_pool_keys
        )
    _ai_pool_usable_keys = [
        key for key in _ai_pool_keys
        if isinstance(key, dict)
        and key.get('enabled', True)
        and key.get('model')
    ]
    if _ai_pool_enabled:
        if not _ai_pool_usable_keys:
            raise RuntimeError(
                "AI truncation detection key pool is enabled but has no usable enabled keys; refusing to use the main GUI key"
            )
        log(
            f"   🔑 AI truncation detection key pool enabled "
            f"({len(_ai_pool_usable_keys)} usable key(s)); main GUI key will not be used"
        )

    # Priority: dedicated key > live main key > config key > env
    _api_key = _dedicated_key or qa_settings.get('_live_api_key', '') or _ai_config.get('api_key', '') or os.getenv('API_KEY', os.getenv('GEMINI_API_KEY', ''))
    _model = _dedicated_model or qa_settings.get('_live_model', '') or _ai_config.get('model', '') or os.getenv('MODEL', 'gemini-2.0-flash')
    if _ai_pool_enabled:
        _seed_key = _ai_pool_usable_keys[0]
        _api_key = _seed_key.get('api_key') or 'dummy-key-for-dedicated-endpoint'
        _model = _seed_key.get('model') or _model

    os.environ['USE_AI_TRUNCATION_DETECTION_KEYS'] = '1' if _ai_pool_enabled else '0'
    os.environ['AI_TRUNCATION_DETECTION_API_KEYS'] = json.dumps(_ai_pool_keys)

    # Apply QA scan key environment variables if enabled in config
    if _ai_config.get('use_qa_scan_keys', False):
        os.environ['USE_QA_SCAN_KEYS'] = '1'
        qa_keys = _ai_config.get('qa_scan_keys', [])
        if qa_keys:
            os.environ['QA_SCAN_API_KEYS'] = json.dumps(qa_keys)
            UnifiedClient.set_in_memory_qa_scan_keys(
                qa_keys,
                force_rotation=_ai_config.get('force_key_rotation', True),
                rotation_frequency=_ai_config.get('rotation_frequency', 1)
            )
    else:
        os.environ['USE_QA_SCAN_KEYS'] = '0'

    # Apply custom endpoint URL override for local LLM support
    if _dedicated_url:
        _ai_config = dict(_ai_config)  # Don't mutate the original
        _ai_config['use_custom_openai_endpoint'] = True
        _ai_config['openai_base_url'] = _dedicated_url
        log(f"   🔗 Using custom endpoint: {_dedicated_url}")

    _client_config = dict(_ai_config)
    if _ai_pool_enabled:
        _client_config['use_multi_api_keys'] = False
        _client_config['multi_api_keys'] = []

    client = _create(_api_key, _model, folder_path, _client_config, context, force_stopped)
    return AiTruncationClient(client, _ai_config, _api_key, _model, folder_path, _client_config, context,
                              force_stopped, live_config=_live_config)


def ai_truncation_send_params(qa_settings, config):
    """``(temperature, max_tokens)`` of the AI truncation checker's settings: its dedicated values, or -1 = the
    global ones from ``config``."""
    # Read temperature: dedicated setting (-1 = global, else use value)
    _dedicated_temp = float(qa_settings.get('ai_truncation_temperature', 0.0))
    if _dedicated_temp < 0:
        # -1 means use global temperature
        try:
            _ai_temperature = float(config.get('translation_temperature', 0.3))
        except (ValueError, TypeError):
            _ai_temperature = 0.3
    else:
        _ai_temperature = _dedicated_temp

    # Read max_tokens: dedicated setting (-1 = global, else use value)
    _dedicated_tokens = int(qa_settings.get('ai_truncation_max_tokens', 2000))
    if _dedicated_tokens < 0:
        # -1 means use global output token limit
        try:
            _ai_max_tokens = int(config.get('max_output_tokens', 128000))
        except (ValueError, TypeError):
            _ai_max_tokens = 128000
    else:
        _ai_max_tokens = _dedicated_tokens if _dedicated_tokens > 0 else 2000
    return _ai_temperature, _ai_max_tokens
