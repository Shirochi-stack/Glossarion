"""Hugging Face references for on-device models: this module is the shared backend ``hf_search_core``
(src/hf_search_core.py), so the desktop's Hugging Face search and the phone's on-device downloads run one
implementation. Importing it replaces this module in ``sys.modules`` with ``hf_search_core`` itself:
``hf.HF_ENDPOINT``, ``hf.list_repo``, ``hf.parse_ref``... are that module's own names (tests and mirrors
that set ``hf.HF_ENDPOINT`` change the endpoint every function uses).
"""

from __future__ import annotations

import sys

import hf_search_core

sys.modules[__name__] = hf_search_core
