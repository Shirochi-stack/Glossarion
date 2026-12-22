# model_options.py
"""
Centralized model catalog for Glossarion UIs.
Returned list should mirror the main GUI model dropdown.
Updated: 2026-03-10
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import platform
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# Curated, small-to-medium chat model tags from the Ollama library (2026-09-27):
# https://ollama.com/library?sort=popular. These are
# editable suggestions, not claims that the models are installed. LM Studio may
# assign different IDs; its live /v1/models catalog adds those exact IDs.
LOCAL_CHAT_MODEL_TAGS: Tuple[str, ...] = (
    "qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b",
    "qwen3:0.6b", "qwen3:1.7b", "qwen3:4b", "qwen3:8b", "qwen3:14b",
    "qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen2.5:14b",
    "qwen2.5-coder:0.5b", "qwen2.5-coder:1.5b", "qwen2.5-coder:3b",
    "qwen2.5-coder:7b", "qwen2.5-coder:14b",
    "gemma4:e2b", "gemma4:e4b", "gemma4:12b",
    "gemma3:1b", "gemma3:4b", "gemma3:12b",
    "gemma3n:e2b", "gemma3n:e4b",
    "llama3.2:1b", "llama3.2:3b", "llama3.1:8b",
    "mistral:7b", "mistral-nemo:12b",
    "phi4-mini:3.8b", "phi4:14b", "phi3:3.8b",
    "deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:8b", "deepseek-r1:14b",
    "granite4.2:3b", "granite4.2:8b",
    "ministral-3:3b", "ministral-3:8b", "ministral-3:14b",
    "translategemma:4b", "translategemma:12b",
    "cogito:3b", "cogito:8b", "olmo-3:7b", "dolphin3:8b",
)
#: Ollama's vision models (2026-12-22): what Vision OCR Keys can use without an API key.
LOCAL_VISION_MODEL_TAGS: Tuple[str, ...] = (
    "qwen2.5vl", "llama3.2-vision", "minicpm-v", "llava", "granite3.2-vision",
)


def _get_static_model_options() -> List[str]:
    return [
        # OpenAI Models (as of March 2026)
        # - GPT-4o/4o-mini/4-turbo/4.1/3.5-turbo retired from ChatGPT Feb 13 2026; 4o still on API but legacy
        # - GPT-5.1 retiring March 11 2026, removed
        # - GPT-5.4 released March 5 2026, GPT-5.3 Instant released March 3 2026
        "gpt-6-luna","gpt-6-sol","gpt-6-astra","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-5.5","gpt-5.4", "gpt-5.4-pro",
        "gpt-5.3-codex", "gpt-5.3-codex-spark",
        "gpt-5.2", "gpt-5.2-pro", "gpt-5.2-chat-latest",
        "gpt-5-mini","gpt-5","gpt-5-nano", "gpt-5-chat-latest", "gpt-5-codex", "gpt-5-pro", "gpt-5-pro-2025-10-06",
        "gpt-4.1-nano",
        "gpt-4o-mini",  # Still on API, legacy
        "o3", "chatgpt-image-latest",
        
        # Google Gemini Models (as of March 2026)
        # - gemini-3-pro-preview shut down March 9 2026, removed
        # - gemini-pro / gemini-pro-vision are legacy 1.0 models, removed
        # - gemini-2.0-flash/lite scheduled shutdown June 1 2026, still available
        "gemini-4-argon",
        "gemini-3.8-flash","gemini-3.7-flash","gemini-3.6-flash","gemini-3.5-flash","gemini-3-flash-preview",
        "gemini-3.1-pro-preview","gemini-3.5-flash-lite","gemini-3.1-flash-lite",
        "gemini-3.1-flash-image-preview",
        "gemini-3-pro-image-preview",
        "gemini-omni-flash-preview",
        "veo-3.1-generate-preview", "veo-3.1-fast-generate-preview",
        "veo-3.1-lite-generate-preview",
        "lyria-3-clip-preview", "lyria-3-pro-preview",
        "lyria-realtime-exp",
        "gemini-2.5-flash","gemini-2.5-flash-lite", "gemini-2.5-pro",
        "gemini-2.0-flash","gemini-2.0-flash-lite",
        # Gemma models (served via the Gemini API endpoint)
        "gemma-4-31b-it", "gemma-3-27b-it", "gemma-3-12b-it",
        "gemma-3-4b-it", "gemma-3-1b-it", "gemma-3n-e4b-it", "gemma-3n-e2b-it",
        "gemma-2-27b-it", "gemma-2-9b-it", "gemma-2-2b-it",
        
        # Anthropic Claude Models
        "claude-fable-5","claude-opus-4-8","claude-opus-4-7","claude-opus-4-6", "claude-opus-4-5-20251101", "claude-opus-4-1-20250805", "claude-opus-4-20250514", "claude-sonnet-4-6", 
        "claude-sonnet-5","claude-sonnet-4-5", "claude-sonnet-4-20250514", "claude-haiku-4-5-20251001",
        "claude-3-haiku-20240307",       
        
        # Grok Models
        "grok-4.5","grok-4.3","grok-4.20-beta-0309-reasoning","grok-4.20-beta-0309-non-reasoning", "grok-4.20-multi-agent-beta-0309",
        "grok-4.20-multi-agent-experimental-beta-0304","grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning","grok-4-0709", "grok-4-fast",
        "grok-4-fast-reasoning", "grok-4-fast-non-reasoning",  "grok-4-fast-reasoning-latest", "grok-3", "grok-3-mini",        
        
        # Alternative format with vertex_ai prefix
        "vertex/claude-3-7-sonnet@20250219",
        "vertex/claude-3-5-sonnet@20240620",
        "vertex/claude-3-opus@20240229",
        "vertex/claude-4-opus@20250514",
        "vertex/claude-4-sonnet@20250514",
        "vertex/gemini-2.0-flash",
        "vertex/gemini-2.5-pro",
        "vertex/gemini-2.5-flash",
        "vertex/gemini-2.5-flash-lite",
        "vertex/gemini-3.1-pro-preview",
        "vertex/gemini-3.1-flash-lite",
        "vertex/gemini-3-flash-preview",
        "vertex/gemini-3.1-flash-image-preview",
        "vertex/gemini-3-pro-image-preview",

        # Chute AI
        "chutes/openai/gpt-oss-120b",
        "chutes/deepseek-ai/DeepSeek-V3.2",
        "chutes/deepseek-ai/DeepSeek-V3.2-TEE",
        "chutes/deepseek-ai/DeepSeek-V3.1",
        "chutes/deepseek-ai/DeepSeek-V3-0324",
        "chutes/deepseek-ai/DeepSeek-V3",
        "chutes/deepseek-ai/DeepSeek-R1-0528",
        "chutes/moonshotai/Kimi-K2-Thinking",
        "chutes/zai-org/GLM-4.6-TEE", "chutes/zai-org/GLM-4.7-TEE",
        "chutes/moonshotai/Kimi-K2.6-TEE",
        
        # DeepSeek Models (api.deepseek.com)
        "deepseek-v4-flash", "deepseek-v4-pro",
        "deepseek-chat","deepseek-reasoner", "deepseek-coder", "deepseek-coder-33b-instruct",
        
        # Mistral Models
        "codestral-2508", "codestral-embed",
        "devstral-2512", "devstral-medium-2507", "devstral-small-2507",
        "labs-leanstral-2603",
        "magistral-medium-2509", "magistral-small-2509",
        "ministral-14b-2512", "ministral-3b-2512", "ministral-8b-2512",
        "mistral-embed-2312",
        "mistral-large-2411", "mistral-large-2512",
        "mistral-medium-2505", "mistral-medium-2508", "mistral-medium-3-5",
        "mistral-moderation-2411", "mistral-moderation-2603",
        "mistral-ocr-latest",
        "mistral-ocr-2505", "mistral-ocr-2512",
        "mistral-small-2506", "mistral-small-2603",
        "open-mistral-nemo",
        "pixtral-large-2411",
        "voxtral-mini-2507", "voxtral-mini-2602",
        "voxtral-mini-transcribe-2507", "voxtral-mini-transcribe-realtime-2602",
        "voxtral-mini-tts-2603", "voxtral-small-2507",
        
        # Meta Llama Models (via Together/other providers)
        "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat",
        "llama-3-8b-instruct", "llama-3-70b-instruct", "codellama-34b-instruct",
        
        # Yi Models
        "yi-34b-chat", "yi-34b-chat-200k", "yi-6b-chat",
        
        # Qwen Models
        "qwen-72b-chat", "qwen-14b-chat", "qwen-7b-chat", "qwen-plus", "qwen-turbo",
        
        # Cohere Models
        "command", "command-light", "command-nightly", "command-r", "command-r-plus",
        
        # AI21 Models
        "j2-ultra", "j2-mid", "j2-light", "jamba-instruct",
        
        # Perplexity Models
        "perplexity-70b-online", "perplexity-7b-online", "pplx-70b-online", "pplx-7b-online",
        
        # Groq Models
        "groq/llama-3.1-8b-instant", "groq/llama-3.3-70b-versatile",
        "groq/meta-llama/llama-4-maverick-17b-128e-instruct", "groq/meta-llama/llama-4-scout-17b-16e-instruct",
        "groq/meta-llama/llama-prompt-guard-2-22m", "groq/meta-llama/llama-prompt-guard-2-86m",
        "groq/meta-llama/llama-guard-4-12b",
        "groq/moonshotai/kimi-k2-instruct-0905",
        "groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b", "groq/openai/gpt-oss-safeguard-20b",
        "groq/qwen/qwen3-32b",
        "groq/playai-tts", "groq/playai-tts-arabic",
        "groq/whisper-large-v3", "groq/whisper-large-v3-turbo",
        "groq/groq/compound", "groq/groq/compound-mini",
        
        # Chinese Models
        "chatglm-6b", "chatglm2-6b", "chatglm3-6b",
        "baichuan-13b-chat", "baichuan2-13b-chat",
        "moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k",
        
        # GLM Models
        # Text / Reasoning
        "GLM-5.1", "GLM-5", "GLM-4.7",
        "GLM-4.7-Flash", "GLM-4.6", "GLM-4.5", "GLM-4.5-Flash",

        # Vision / Multimodal
        "GLM-5V-Turbo",
        "GLM-4.6V", "GLM-4.6V-Flash", "GLM-4.6V-FlashX",
        "GLM-4.5V",

        # Specialized Variants
        "GLM-4.1V-Thinking", "GLM-4-Voice", "GLM-4-Plus",
        "glm-4", "glm-3-turbo", 

        # Text / Reasoning (za prefix)
        "za/GLM-5.1", "za/GLM-5", "za/GLM-4.7",
        "za/GLM-4.7-Flash", "za/GLM-4.6", "za/GLM-4.5", "za/GLM-4.5-Flash",

        # Vision / Multimodal (za prefix)
        "za/GLM-5V-Turbo",
        "za/GLM-4.6V", "za/GLM-4.6V-Flash", "za/GLM-4.6V-FlashX",
        "za/GLM-4.5V",

        # Specialized Variants (za prefix)
        "za/GLM-4.1V-Thinking", "za/GLM-4-Voice", "za/GLM-4-Plus",
        "za/glm-4", "za/glm-3-turbo", 

        # Z.AI Coding Plan via the auto-managed GLM login proxy
        "authza/glm-5.3", "authza/glm-5.3-flash", "authza/glm-5.2", "authza/glm-5.1",
        "authza/glm-5", "authza/glm-5-turbo", "authza/glm-5v-turbo",
        "authza/glm-4.7", "authza/glm-4.7-flash", "authza/glm-4.7-flashx",
        "authza/glm-4.6v", "authza/glm-4.6", "authza/glm-4.5",
        "authza/glm-4.5-air", "authza/glm-4.5-flash",
        
        # Other Models
        "falcon-40b-instruct", "falcon-7b-instruct",
        "phi-2", "phi-3-mini", "phi-3-small", "phi-3-medium",
        "orca-2-13b", "orca-2-7b",
        "vicuna-13b", "vicuna-7b",
        "alpaca-7b",
        "wizardlm-70b", "wizardlm-13b",
        "openchat-3.5",

        # LiteRouter (lr/ prefix)
        "lr/deepseek-v3.2:free", "lr/deepseek-chat", "lr/deepseek-r1",
        "lr/deepseek-r1-0528", "lr/deepseek-reasoner", "lr/deepseek-reasoner-official",
        "lr/deepseek-v3", "lr/deepseek-v3-0324", "lr/deepseek-v3-0324-fp8",
        "lr/deepseek-v3-fp8", "lr/deepseek-v3.1", "lr/deepseek-v3.1-fp8",
        "lr/deepseek-v3.1-nex-n1", "lr/deepseek-v3.1-terminus",
        "lr/deepseek-v3.1-terminus-fp8", "lr/deepseek-v3.2",
        "lr/deepseek-v3.2-exp", "lr/deepseek-v3.2-fp8", "lr/deepseek-v3.2-official",
        "lr/deepseek-v4-flash", "lr/deepseek-v4-flash-official",
        "lr/deepseek-v4-flash-thinking", "lr/deepseek-v4-flash-thinking-official",
        "lr/devstral-small-2507:free",
        "lr/gemini-2.0-flash-lite-001:free", "lr/gemini-2.5-flash",
        "lr/gemini-2.5-flash-lite", "lr/gemini-2.5-flash-thinking",
        "lr/gemini-3-flash-preview", "lr/gemini-3-flash-preview-thinking",
        "lr/gemini-3.1-flash-lite-preview", "lr/gemini-3.1-flash-lite-preview-thinking",
        "lr/gemma-3-27b-it:free", "lr/gemma-3-27b-it",
        "lr/gemma-4-26b-a4b", "lr/gemma-4-31b", "lr/gemma-4-31b-non-reasoning",
        "lr/glm-4-32b:free", "lr/gpt-3.5-turbo", "lr/gpt-4.1",
        "lr/gpt-4.1-mini", "lr/gpt-4.1-nano", "lr/gpt-4o-mini",
        "lr/gpt-4o-mini-search-preview", "lr/gpt-5-mini", "lr/gpt-5-nano",
        "lr/gpt-5.4-mini", "lr/gpt-5.4-nano", "lr/gpt-oss-120b:free",
        "lr/gpt-oss-120b", "lr/gpt-oss-20b:free", "lr/gpt-oss-20b",
        "lr/grok-4.1-fast-reasoning:free", "lr/kimi-k2.6",
        "lr/l3-8b-lunaris:free", "lr/llama-3-8b-instruct:free",
        "lr/llama-3.1-8b-instruct-turbo:free", "lr/llama-3.1-8b-instruct:free",
        "lr/llama-3.2-3b-instruct:free", "lr/llama-3.3-70b-instruct-turbo:free",
        "lr/mimo-v2-flash:free", "lr/ministral-3b-2512:free",
        "lr/mistral-large-3", "lr/mistral-nemo-instruct-2407:free",
        "lr/mistral-small-24b-instruct-2501:free",
        "lr/mythomax-l2-13b:free", "lr/nemotron-nano-9b-v2:free",
        "lr/openrouter:free:full-context", "lr/owl-alpha:free:full-context",
        "lr/pixtral-large-2411", "lr/pixtral-large-latest",
        "lr/qwen3-4b-fp8:free", "lr/trinity-large-thinking", "lr/trinity-mini:free",

        # OpenCode (oc/ prefix) - polls the Zen endpoint which has the full catalog
        "oc/claude-fable-5-1", "oc/claude-fable-5",
        "oc/claude-opus-5-5", "oc/claude-sonnet-5", "oc/claude-sonnet-4.5",
        "oc/gpt-5.4", "oc/gpt-5.4-mini", "oc/gpt-5.4-nano",
        "oc/gemini-2.5-pro", "oc/gemini-2.5-flash",
        "oc/grok-4", "oc/grok-3-mini",
        "oc/deepseek-v4-pro", "oc/deepseek-v4-flash",
        "oc/glm-5.1", "oc/glm-5",
        "oc/kimi-k2.6", "oc/kimi-k2.5",
        "oc/mimo-v2.5-pro", "oc/mimo-v2.5",
        "oc/qwen3.8-flash",

        # OpenCode free tier (ocz/ prefix) - same Zen endpoint, filtered to
        # *-free models only. These require the genuine OpenCode binary.
        "ocz/deepseek-v4-flash-free",
        "ocz/mimo-v2.6-flash-free", "ocz/mimo-v2.5-free",
        "ocz/nemotron-3-ultra-free", "ocz/nemotron-3.5-lightning-free",
        "ocz/ling-3.0-flash-fin-free", "ocz/jev-1.13-free",
        "ocz/muse-spark-1.3-contributor-free", "ocz/muse-spark-1.2-contributor-free",

        # For OR, prefix with 'or/'
        "or/openrouter/free",
        "or/anthropic/claude-sonnet-4.6","or/anthropic/claude-sonnet-4.5", "or/anthropic/claude-sonnet-4",
        "or/google/gemini-3.1-flash-lite-preview", "or/google/gemini-3-flash-preview", "or/google/gemini-3.1-pro-preview",
        "or/openai/gpt-5.4","or/openai/gpt-5.4-mini", "or/openai/gpt-5.4-nano",
        "or/google/gemini-2.5-pro",
        "or/google/gemini-2.5-flash",
        "or/google/gemini-2.5-flash-preview-09-2025",
        "or/google/gemini-2.5-flash-lite",
        "or/openai/gpt-oss-20b:free","or/openai/gpt-5",
        "or/openai/gpt-5-mini",
        "or/openai/gpt-5-nano",
        "or/openai/chatgpt-4o-latest", "or/deepseek/deepseek-chat-v3-0324:free",
        "or/deepseek/deepseek-v4-flash","or/deepseek/deepseek-v4-pro",
        "or/deepseek/deepseek-r1-distill-llama-70b:free", "or/deepseek/deepseek-v3.2", "or/deepseek/deepseek-v3.2-speciale",
        "or/deepseek/deepseek-chat-v3.1", "or/deepseek/deepseek-r1-0528", "or/deepseek/deepseek-r1", "or/deepseek/deepseek-chat",
        "or/deepseek/deepseek-r1:free","or/deepseek/deepseek-r1-0528:free", "or/deepseek/deepseek-chat-v3.1:free", "or/deepseek/deepseek-r1-0528-qwen3-8b:free",
        "or/tngtech/deepseek-r1t2-chimera:free","or/tngtech/deepseek-r1t-chimera:free", "or/deepseek/deepseek-v4-flash-0731",
        "or/google/gemma-3-27b-it:free", "or/google/gemma-3-27b-it",
        "or/qwen/qwen3-235b-a22b", "or/qwen/qwen3-235b-a22b-thinking-2507", 
        
        # For ElectronHub, prefix with 'eh/'
        "eh/claude-sonnet-4-6","eh/claude-sonnet-4-6-thinking","eh/claude-opus-4-6","eh/claude-opus-4-6-thinking",
        "eh/claude-sonnet-4-5-20250929", "eh/claude-sonnet-4-5-20250929-thinking",        
        "eh/claude-sonnet-4-20250514:aws-bedrock", "eh/claude-sonnet-4-20250514-thinking:aws-bedrock",
        "eh/claude-sonnet-4-20250514", "eh/claude-sonnet-4-20250514-thinking",       
        "eh/claude-opus-4-1-20250805-thinking","eh/claude-opus-4-1-20250805:aws-bedrock",
        "eh/claude-opus-4-1-20250805", "eh/claude-opus-4-20250514:aws-bedrock",
        "eh/gpt-5-chat-latest:free","eh/gpt-5-high","eh/gpt-5-low","eh/gpt-5-chat-latest","eh/gpt-5-minimal", 
        "eh/gpt-5-mini:free","eh/gpt-5-mini-minimal","eh/gpt-5-nano:free","eh/gpt-4o",
        "eh/gpt-4", "eh/gpt-3.5-turbo", "eh/claude-3-opus", "eh/claude-3-sonnet",
        "eh/gemini-2.5-flash","eh/gemini-2.5-flash-thinking", "eh/gemini-2.5-flash-preview-05-20",
        "eh/gemini-2.5-flash-preview-05-20-thinking","eh/gemini-2.5-flash-preview-09-2025",
        "eh/gemini-2.5-flash-lite", "eh/gemini-2.5-pro","eh/gemini-2.5-pro-thinking",
        "eh/gemini-2.5-pro-preview-06-05","eh/gemini-2.5-pro-preview-05-06", "eh/gemini-2.5-pro-preview-03-25",
        "eh/gemini-3.1-pro-preview", "eh/gemini-3.1-pro-preview-medium", "eh/gemini-3.1-pro-preview-low",
        "eh/gemini-2.0-flash-001","eh/gemini-2.0-flash-exp","eh/gemini-2.0-flash-thinking-exp", "eh/grok-4-fast",
        "eh/grok-4-0709", "eh/grok-3", "eh/grok-3-mini-fast", "eh/grok-3-mini", "eh/grok-3-fast",
        "eh/grok-code-fast-1","eh/llama-2-70b-chat", "eh/yi-34b-chat-200k", "eh/mistral-large", "eh/deepseek-v3-0324:free",
        "eh/deepseek-v3.1:free", "eh/deepseek-v3.1", "eh/deepseek-v3.2-exp:free", "eh/deepseek-v3.2-exp" , "eh/deepseek-v3.2-exp-thinking" ,
        "eh/gemini-pro", "eh/deepseek-coder-33b", "eh/gemma-3-27b-it", "eh/glm-4.6", "eh/glm-4.7",

        # AuthGPT – ChatGPT subscription via OAuth (Codex Responses endpoint)
        # Only models supported by /backend-api/codex/responses are listed.
        # GPT-5.1 retiring March 11 2026, removed. GPT-5.4 released March 5 2026.
        "authgpt/gpt-6.1-sol","authgpt/gpt-6-luna","authgpt/gpt-6-sol","authgpt/gpt-6-astra","authgpt/gpt-5.6-luna",
        "authgpt/gpt-5.6-sol","authgpt/gpt-5.6-terra","authgpt/gpt-5.5","authgpt/gpt-5.4", "authgpt/gpt-5.4-pro",
        "authgpt/gpt-5.3-codex", "authgpt/gpt-5.3-codex-spark",
        "authgpt/gpt-5.2", "authgpt/gpt-5.2-codex",

        # AuthArena – Arena browser-session proxy (names verified against the polled catalog)
        "autharena/gpt-6-astra-low",
        "autharena/gpt-6-astra-medium",
        "autharena/gpt-6-astra-high",
        "autharena/gpt-6-astra-max",
        "autharena/gpt-5.6-luna-low",
        "autharena/gpt-5.6-luna-medium",
        "autharena/gpt-5.6-luna-xhigh",
        "autharena/gpt-5.6-luna-max",
        "autharena/gpt-5.6-sol-low",
        "autharena/gpt-5.6-sol-medium",
        "autharena/gpt-5.6-sol-xhigh",
        "autharena/gpt-5.6-sol-max",
        "autharena/gpt-5.6-sol-search-xhigh",
        "autharena/gpt-5.6-terra-low",
        "autharena/gpt-5.6-terra-medium",
        "autharena/gpt-5.6-terra-xhigh",
        "autharena/gpt-5.6-terra-max",
        "autharena/claude-sonnet-4-6",
        "autharena/claude-sonnet-5",
        "autharena/claude-opus-4-7",
        "autharena/claude-opus-4-7-thinking",
        "autharena/deepseek-v4-pro",
        "autharena/deepseek-v4-pro-low",
        "autharena/deepseek-v4-pro-high",
        "autharena/deepseek-v4-pro-max",
        "autharena/deepseek-v4-flash",
        "autharena/deepseek-v4-flash-max",
        "autharena/gemini-3.1-pro-preview",
        "autharena/gemini-3.5-flash",
        "autharena/gemini-3.7-flash",
        "autharena/gemini-3.8-flash-high",
        "autharena/kimi-k3",
        "autharena/kimi-k2.7-code",
        "autharena/kimi-k2.6",
        "autharena/kimi-k2-thinking-turbo",
        "autharena/glm-5.2",

        # AuthGrok – xAI account via OAuth (catalog is account-specific)
        "authgrok/grok-4.5", "authgrok/grok-4.3", "authgrok/grok-build",
        "authgrok/grok-composer-2.5-fast",
        "authgrok/grok-4.20-0309-reasoning",
        "authgrok/grok-4.20-0309-non-reasoning",
        "authgrok/grok-4.20-multi-agent-0309",

        # AuthCD – Claude subscription via OAuth (Anthropic Messages API)
        "authcd/claude-sonnet-5", "authcd/claude-fable-5", "authcd/claude-sonnet-4-6", "authcd/claude-sonnet-4-5", "authcd/claude-opus-4-8",
        "authcd/claude-opus-4-7", "authcd/claude-opus-4-6", "authcd/claude-haiku-4-5",

        # nano-gpt provider models
        # Pick this route, sign in, then poll the current subscription catalog.
        "authnan/",
        "nan/deepseek/deepseek-v4-flash", "nan/deepseek/deepseek-v4-flash:thinking", "nan/deepseek/deepseek-v4-pro",
        "nan/deepseek/deepseek-v4-pro:thinking", "nan/TEE/kimi-k2.6", "nan/TEE/glm-5.1", "nan/TEE/glm-5.1-thinking",
        "nan/moonshotai/kimi-k2.6:thinking","nan/moonshotai/kimi-k2.6","nan/anthropic/claude-opus-4.7", "nan/anthropic/claude-opus-4.7:thinking",
        "nan/qwen-3.6-plus", "nan/google/gemini-pro-latest","nan/google/gemini-flash-latest", "nan/google/gemini-flash-lite-latest", "nan/anthropic/claude-haiku-latest",
        "nan/anthropic/claude-opus-latest", "nan/openai/gpt-latest", "nan/gpt-image-2","nan/step-image-edit-2","nan/kling-v3-4k","nan/bytedance-seedance-2-0", "nan/wan-2.6-image-edit","nan/wan-2.7-video", "nan/veo3-1-lite-video", "nan/grok-imagine-video-extend", "nan/grok-imagine-video-edit",
        
        # SambaNova Cloud (api.sambanova.ai)
        "sam/DeepSeek-R1-Distill-Llama-70B", "sam/DeepSeek-V3.1-cb", "sam/DeepSeek-V3.1", "sam/DeepSeek-V3.2",
        "sam/gemma-3-12b-it", "sam/gpt-oss-120b",
        "sam/Llama-4-Maverick-17B-128E-Instruct", "sam/Meta-Llama-3.3-70B-Instruct",
        "sam/MiniMax-M2.5",

        # AuthGem – the Gemini app (gemini.google.com) with the Google Login's session cookies
        "authgem/auto", "authgem/gemini-4-hydrogen", "authgem/gemini-4-neon", "authgem/gemini-4-carbon",

        # AuthGem – Gemini-cli via Google OAuth (Uses Vertex AI)
        "authgem-vertex/gemini-2.5-flash", "authgem-vertex/gemini-2.5-flash-lite",
        "authgem-vertex/gemini-2.5-pro",
        "authgem-vertex/gemini-2.0-flash", "authgem-vertex/gemini-2.0-flash-lite",
        "authgem-vertex/gemini-3.1-pro-preview", "authgem-vertex/gemini-3.1-flash-lite", "authgem-vertex/gemini-3-flash-preview",

        # OpenCode + opencode-antigravity-auth (OAuth; no API key needed)
        "ocagy/gemini-3.1-pro-high",
        "ocagy/gemini-3.1-pro-low",
        "ocagy/gemini-3-pro-high",
        "ocagy/gemini-3-pro-low",
        "ocagy/gemini-3-flash-minimal",
        "ocagy/gemini-3-flash-low",
        "ocagy/gemini-3-flash-medium",
        "ocagy/gemini-3-flash-high",
        "ocagy/gemini-3.8-flash-low",
        "ocagy/gemini-3.8-flash-medium",
        "ocagy/gemini-3.8-flash-high",
        "ocagy/claude-sonnet-4-6",
        "ocagy/claude-opus-4-6-thinking-low",
        "ocagy/claude-opus-4-6-thinking-max",

        # Antigravity Cloud Code proxy (Shirochi-stack/antigravity-proxy catalog)
        "antigravity/gemini-4-argon",
        "antigravity/gemini-4-argon-low",
        "antigravity/gemini-4-argon-medium",
        "antigravity/gemini-4-argon-high",
        "antigravity/gemini-3-flash",
        "antigravity/gemini-3-flash-agent",
        "antigravity/gemini-3.1-flash-image",
        "antigravity/gemini-3.1-flash-lite",
        "antigravity/gemini-3.6-flash-low",
        "antigravity/gemini-3.6-flash-medium",
        "antigravity/gemini-3.6-flash-high",
        "antigravity/gemini-3.7-flash-low",
        "antigravity/gemini-3.7-flash-medium",
        "antigravity/gemini-3.7-flash-high",
        "antigravity/gemini-3.8-flash-low",
        "antigravity/gemini-3.8-flash-medium",
        "antigravity/gemini-3.8-flash-high",
        "antigravity/gemini-3.5-flash-extra-low",
        "antigravity/gemini-3.5-flash-low",
        "antigravity/gemini-3.5-flash-medium",
        "antigravity/gemini-3.5-flash-high",
        "antigravity/gemini-3.1-pro-high",
        "antigravity/gemini-3.1-pro-low",
        "antigravity/gemini-pro-agent",
        "antigravity/gemini-2.5-flash",
        "antigravity/gemini-2.5-flash-lite",
        "antigravity/gemini-2.5-flash-thinking",
        "antigravity/gemini-2.5-pro",
        "antigravity/claude-sonnet-5-5-low",
        "antigravity/claude-sonnet-5-5-medium",
        "antigravity/claude-sonnet-5-5-high",
        "antigravity/claude-opus-5-5-low",
        "antigravity/claude-opus-5-5-medium",
        "antigravity/claude-opus-5-5-high",
        "antigravity/gpt-oss-120b-medium",

        # google.com AI Mode in a browser page (no API key needed). search/gemini is AI Mode's
        # own choice ("Auto"); the others are entries of its model menu, offered to a signed-in
        # Google account (Google Login button). Polling reads the menu itself.
        "search/gemini",
        "search/gemini-3.8-flash",
        "search/gemini-4-hydrogen",
        "search/gemini-4-carbon",

        # Opera "Ask AI" (Aria) backend route (no API key; auto-mints token via installed Opera)
        "search/opera",
        "search/opera-think",  # same route with Opera's think-harder reasoning enabled

        # NVIDIA Build browser-backed route (no API key needed) - chat-tagged catalog models
        "authds/flash",
        "authds/pro",
        "authds/flash-thinking",
        "authds/pro-thinking",
        # ChatGPT web chat (chatgpt.com; no API key, login optional - reuses the authgpt/ login).
        # Named like chatgpt.com's picker: <version>-<thinking effort>; Poll providers lists the
        # account's own picker (logged out: auto and gpt-6-instant).
        "authchatgpt/auto",
        "authchatgpt/gpt-6-instant",
        "authchatgpt/gpt-6-medium",
        "authchatgpt/gpt-6-high",
        "authchatgpt/gpt-6-extra-high",
        "authchatgpt/gpt-6-pro",
        "authchatgpt/gpt-5.6-sol-instant",
        "authchatgpt/gpt-5.6-sol-medium",
        "authchatgpt/gpt-5.6-sol-high",
        "authchatgpt/gpt-5.6-sol-extra-high",
        "authchatgpt/gpt-5.6-sol-pro",
        "authchatgpt/gpt-5.5-instant",
        "authchatgpt/gpt-5.5-medium",
        "authchatgpt/gpt-5.5-high",
        "authchatgpt/gpt-5.5-extra-high",
        "authchatgpt/gpt-5.5-pro",
        "authnd/nvidia/nemotron-3-ultra-550b-a55b",
        "authnd/mistralai/mistral-medium-3.5-128b",
        "authnd/deepseek-ai/deepseek-v4-flash",
        "authnd/deepseek-ai/deepseek-v4-pro",
        "authnd/minimaxai/minimax-m2.7",
        "authnd/google/gemma-4-31b-it",
        "authnd/minimaxai/minimax-m2.5",
        "authnd/qwen/qwen3-coder-480b-a35b-instruct",
        "authnd/sarvamai/sarvam-m",
        "authnd/mistralai/magistral-small-2506",
        "authnd/moonshotai/kimi-k2.6",
        "authnd/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "authnd/mistralai/mistral-small-4-119b-2603",
        "authnd/nvidia/nemotron-3-super-120b-a12b",
        "authnd/qwen/qwen3.5-122b-a10b",
        "authnd/qwen/qwen3.5-397b-a17b",
        "authnd/stepfun-ai/step-3.5-flash",
        "authnd/nvidia/nemotron-3-nano-30b-a3b",
        "authnd/mistralai/mistral-large-3-675b-instruct-2512",
        "authnd/mistralai/ministral-14b-instruct-2512",
        "authnd/nvidia/nemotron-nano-12b-v2-vl",
        "authnd/qwen/qwen3-next-80b-a3b-instruct",
        "authnd/qwen/qwen3-next-80b-a3b-thinking",
        "authnd/bytedance/seed-oss-36b-instruct",
        "authnd/nvidia/nvidia-nemotron-nano-9b-v2",
        "authnd/openai/gpt-oss-120b",
        "authnd/nvidia/llama-3.3-nemotron-super-49b-v1.5",
        "authnd/google/gemma-3n-e4b-it",
        "authnd/google/gemma-3n-e2b-it",
        "authnd/mistralai/mistral-nemotron",
        "authnd/nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
        "authnd/mistralai/mistral-medium-3-instruct",
        "authnd/meta/llama-4-maverick-17b-128e-instruct",
        "authnd/nvidia/llama-3.3-nemotron-super-49b-v1",
        "authnd/nvidia/llama-3.1-nemotron-nano-8b-v1",
        "authnd/microsoft/phi-4-mini-instruct",
        "authnd/qwen/qwen2.5-coder-32b-instruct",
        "authnd/meta/llama-3.2-3b-instruct",
        "authnd/meta/llama-3.2-11b-vision-instruct",
        "authnd/meta/llama-3.2-90b-vision-instruct",
        "authnd/meta/llama-3.2-1b-instruct",
        "authnd/abacusai/dracarys-llama-3.1-70b-instruct",
        "authnd/nvidia/nemotron-mini-4b-instruct",
        "authnd/google/gemma-2-2b-it",
        "authnd/meta/llama-3.1-70b-instruct",
        "authnd/meta/llama-3.1-8b-instruct",
        "authnd/mistralai/mistral-7b-instruct-v0.3",
        "authnd/mistralai/mixtral-8x22b-instruct-v0.1",
        "authnd/mistralai/mixtral-8x7b-instruct-v0.1",
        "authnd/z-ai/glm-5.2",

        # NVIDIA Integrate (OpenAI-compatible) — models from UI dropdown
        "nd/mistralai/mistral-medium-3.5-128b",
        "nd/deepseek-ai/deepseek-v4-flash",
        "nd/deepseek-ai/deepseek-v4-pro",
        "nd/z-ai/glm-5.2",
        "nd/minimaxai/minimax-m2.7",
        "nd/google/gemma-4-31b-it",
        "nd/minimaxai/minimax-m2.5",
        "nd/qwen/qwen3-coder-480b-a35b-instruct",
        "nd/sarvamai/sarvam-m",
        "nd/mistralai/magistral-small-2506",
        "nd/moonshotai/kimi-k2.6",
        "nd/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nd/mistralai/mistral-small-4-119b-2603",
        "nd/nvidia/nemotron-3-super-120b-a12b",
        "nd/qwen/qwen3.5-122b-a10b",
        "nd/qwen/qwen3.5-397b-a17b",
        "nd/stepfun-ai/step-3.5-flash",
        "nd/nvidia/nemotron-3-nano-30b-a3b",
        "nd/mistralai/mistral-large-3-675b-instruct-2512",
        "nd/mistralai/ministral-14b-instruct-2512",
        "nd/nvidia/nemotron-nano-12b-v2-vl",
        "nd/qwen/qwen3-next-80b-a3b-instruct",
        "nd/qwen/qwen3-next-80b-a3b-thinking",
        "nd/bytedance/seed-oss-36b-instruct",
        "nd/nvidia/nvidia-nemotron-nano-9b-v2",
        "nd/openai/gpt-oss-120b",
        "nd/nvidia/llama-3.3-nemotron-super-49b-v1.5",
        "nd/google/gemma-3n-e4b-it",
        "nd/google/gemma-3n-e2b-it",
        "nd/mistralai/mistral-nemotron",
        "nd/nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
        "nd/mistralai/mistral-medium-3-instruct",
        "nd/meta/llama-4-maverick-17b-128e-instruct",
        "nd/nvidia/llama-3.3-nemotron-super-49b-v1",
        "nd/nvidia/llama-3.1-nemotron-nano-8b-v1",
        "nd/microsoft/phi-4-mini-instruct",
        "nd/qwen/qwen2.5-coder-32b-instruct",
        "nd/meta/llama-3.2-3b-instruct",
        "nd/meta/llama-3.2-11b-vision-instruct",
        "nd/meta/llama-3.2-90b-vision-instruct",
        "nd/meta/llama-3.2-1b-instruct",
        "nd/abacusai/dracarys-llama-3.1-70b-instruct",
        "nd/nvidia/nemotron-mini-4b-instruct",
        "nd/google/gemma-2-2b-it",
        "nd/meta/llama-3.1-70b-instruct",
        "nd/meta/llama-3.1-8b-instruct",
        "nd/mistralai/mistral-7b-instruct-v0.3",
        "nd/mistralai/mixtral-8x22b-instruct-v0.1",
        "nd/mistralai/mixtral-8x7b-instruct-v0.1",
        "nd/deepseek-ai/deepseek-v3.2",
        "nd/deepseek-ai/deepseek-v3.1",
        "nd/deepseek-ai/deepseek-v3.1-terminus",
        "nd/moonshotai/kimi-k2-thinking",
        "nd/meta/llama-4-scout-17b-16e-instruct",
        "nd/meta/llama-3.3-70b-instruct",

        # Local route suggestions. The live catalog adds actual installed IDs;
        # selecting an ollamapull/ entry can download it when needed.
        *(
            f"{prefix}{tag}"
            for prefix in ("ollamapull/", "ollama/", "lmstudio/")
            for tag in LOCAL_CHAT_MODEL_TAGS
        ),
        *(f"ollamapull/{tag}" for tag in LOCAL_VISION_MODEL_TAGS),
        
        # Last Resort
        "deepl",  # Will use DeepL API
        "google-translate-free",  # Uses free web endpoint (no key)
        "google-translate",  # Will use Google Cloud Translate
    ]


@dataclass(frozen=True)
class ProviderCatalogSpec:
    """Description of a provider's read-only model catalog endpoint."""

    name: str
    prefix: str
    models_url: str
    api_key_envs: Tuple[str, ...] = ()
    public: bool = False
    auth_style: str = "bearer"
    base_url_env: str = ""
    models_path: str = "/models"
    response_keys: Tuple[str, ...] = ("data", "models")
    id_fields: Tuple[str, ...] = ("id", "model", "name", "slug")
    allowed_types: Tuple[str, ...] = ()
    fallback_urls: Tuple[str, ...] = ()  # custom routes: other catalog URLs tried when models_url is a 404 / unreachable / not JSON


@dataclass(frozen=True)
class ModelCatalogRefreshResult:
    """Result returned by a provider-catalog refresh."""

    models: List[str]
    provider_models: Dict[str, List[str]]
    statuses: Dict[str, str]
    requested_provider: Optional[str] = None
    restore_removed_models: bool = False
    #: Gemini thinking levels this poll found for the first time ({level: [models]}; logged by the poll's caller)
    new_thinking_levels: Dict[str, List[str]] = field(default_factory=dict)


_MODEL_CATALOG_CACHE_VERSION = 3
_MODEL_CATALOG_CACHE_TTL_SECONDS = 24 * 60 * 60
_MODEL_POLL_MARKER_TTL_SECONDS = 7 * 24 * 60 * 60
_OLLAMAPULL_OFFLINE_RETRY_SECONDS = 60
_MODEL_CATALOG_LOCK = threading.RLock()
_MODEL_CATALOG_MEMORY_CACHE: Optional[dict] = None


# These routes expose a model-list operation compatible with the current
# Glossarion transport. AuthGrok and OcAgy are handled separately because their
# OAuth sessions use provider-specific catalog mechanisms.
PROVIDER_CATALOG_SPECS: Tuple[ProviderCatalogSpec, ...] = (
    ProviderCatalogSpec(
        "openrouter", "or/", "https://openrouter.ai/api/v1/models?output_modalities=text",
        ("OPENROUTER_API_KEY",), True,
    ),
    ProviderCatalogSpec(
        "openai", "", "https://api.openai.com/v1/models", ("OPENAI_API_KEY",),
        base_url_env="OPENAI_API_BASE",
    ),
    ProviderCatalogSpec(
        "anthropic", "", "https://api.anthropic.com/v1/models?limit=1000", ("ANTHROPIC_API_KEY",),
        auth_style="anthropic", base_url_env="ANTHROPIC_BASE_URL", models_path="/v1/models",
    ),
    ProviderCatalogSpec(
        "gemini", "", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"), auth_style="query",
    ),
    ProviderCatalogSpec(
        "mistral", "", "https://api.mistral.ai/v1/models", ("MISTRAL_API_KEY",),
    ),
    ProviderCatalogSpec(
        "deepseek", "", "https://api.deepseek.com/models", ("DEEPSEEK_API_KEY",),
        base_url_env="DEEPSEEK_API_URL",
    ),
    ProviderCatalogSpec(
        "xai", "", "https://api.x.ai/v1/models", ("XAI_API_KEY",),
        base_url_env="XAI_API_URL",
    ),
    ProviderCatalogSpec(
        "groq", "groq/", "https://api.groq.com/openai/v1/models", ("GROQ_API_KEY",),
        base_url_env="GROQ_API_URL",
    ),
    ProviderCatalogSpec(
        "chutes", "chutes/", "https://llm.chutes.ai/v1/models", ("CHUTES_API_KEY",),
        base_url_env="CHUTES_API_URL",
    ),
    ProviderCatalogSpec(
        "nvidia", "nd/", "https://integrate.api.nvidia.com/v1/models", ("NVIDIA_API_KEY",),
        base_url_env="NVIDIA_API_URL",
    ),
    ProviderCatalogSpec(
        "literouter", "lr/", "https://api.literouter.com/v1/models", ("LITEROUTER_API_KEY",),
        base_url_env="LITEROUTER_API_URL",
    ),
    ProviderCatalogSpec(
        "opencode", "oc/", "https://opencode.ai/zen/go/v1/models", ("OPENCODE_API_KEY",),
        public=True, base_url_env="OPENCODE_API_URL",
    ),
    ProviderCatalogSpec(
        "opencode-zen", "ocz/", "https://opencode.ai/zen/v1/models", ("OPENCODE_API_KEY",),
        public=True, base_url_env="OPENCODE_ZEN_API_URL",
    ),
    ProviderCatalogSpec(
        "electronhub", "eh/", "https://api.electronhub.ai/v1/models", ("ELECTRONHUB_API_KEY",),
        base_url_env="ELECTRONHUB_API_URL",
    ),
    ProviderCatalogSpec(
        "nanogpt", "nan/", "https://nano-gpt.com/api/v1/models", ("NANOGPT_API_KEY",),
        base_url_env="NANOGPT_API_URL", models_path="/api/v1/models",
    ),
    ProviderCatalogSpec(
        "sambanova", "sam/", "https://api.sambanova.ai/v1/models", ("SAMBANOVA_API_KEY",),
        base_url_env="SAMBANOVA_API_URL",
    ),
    ProviderCatalogSpec(
        "together", "together/", "https://api.together.xyz/v1/models", ("TOGETHER_API_KEY",),
        base_url_env="TOGETHER_API_URL", allowed_types=("chat",),
    ),
    ProviderCatalogSpec(
        "zai", "za/", "https://api.z.ai/api/paas/v4/models", ("ZAI_API_KEY", "ZA_API_KEY"),
        base_url_env="ZA_API_URL",
    ),
    ProviderCatalogSpec(
        "zhipu", "", "https://open.bigmodel.cn/api/paas/v4/models", ("ZHIPU_API_KEY",),
        base_url_env="ZHIPU_API_URL",
    ),
    ProviderCatalogSpec(
        "fireworks", "fireworks/", "https://api.fireworks.ai/inference/v1/models",
        ("FIREWORKS_API_KEY",), base_url_env="FIREWORKS_API_URL",
    ),
    ProviderCatalogSpec(
        "cohere", "cohere/", "https://api.cohere.com/v1/models?page_size=1000", ("COHERE_API_KEY",),
        response_keys=("models", "data"),
    ),
    ProviderCatalogSpec(
        "moonshot", "", "https://api.moonshot.cn/v1/models", ("MOONSHOT_API_KEY",),
        base_url_env="MOONSHOT_API_URL",
    ),
    # Poll only the already running local server. Model discovery must never
    # install or launch Ollama; those actions belong to the inference route.
    ProviderCatalogSpec(
        "ollamapull", "ollamapull/", "http://127.0.0.1:11434/api/tags",
        public=True, response_keys=("models",), id_fields=("name", "model"),
    ),
    # These routes use the OpenAI-compatible model lists of already running
    # local servers. Discovery never starts or installs either application.
    ProviderCatalogSpec(
        "ollama", "ollama/", "http://localhost:11434/v1/models", public=True,
    ),
    ProviderCatalogSpec(
        "lmstudio", "lmstudio/", "http://localhost:1234/v1/models", public=True,
    ),
    # local/: a llama.cpp-style server (llama-server on the desktop; Glossarion Mobile's built-in
    # on-device engine sets GLOSSARION_LOCAL_LLM_URL to its loopback address).
    ProviderCatalogSpec(
        "local", "local/", "http://127.0.0.1:8080/v1/models", public=True,
        base_url_env="GLOSSARION_LOCAL_LLM_URL",
    ),
    # The local proxy is queried only if it is already running. Catalog
    # discovery must never start the proxy or open an OAuth browser window.
    ProviderCatalogSpec("autharena", "autharena/", "http://127.0.0.1/v1/models", public=True),
    # chatgpt.com's picker, read in the authchatgpt/ browser page (Cloudflare blocks plain HTTP).
    ProviderCatalogSpec("authchatgpt", "authchatgpt/", "https://chatgpt.com/backend-api/models", public=True),
    # google.com AI Mode's model menu, read in the search/gemini browser page.
    ProviderCatalogSpec("search-gemini", "search/gemini", "https://www.google.com/search", public=True),
    ProviderCatalogSpec(
        "antigravity", "antigravity/", "http://localhost:3000/v1/models",
        public=True, base_url_env="ANTIGRAVITY_PROXY_URL", models_path="/v1/models",
    ),
)


STATIC_ONLY_PROVIDER_PREFIXES: Mapping[str, str] = {
    "vertex/": "Vertex catalogs are project and region specific",
    "search/opera": "Opera Aria is a fixed service rather than a model catalog",
    "perplexity/": "The provider catalog currently lists Agent API models, not this chat route",
}


_PREFIX_PROVIDER_MAP: Tuple[Tuple[str, str], ...] = (
    ("ollamapull/", "ollamapull"),
    ("ollama/", "ollama"),
    ("lmstudio/", "lmstudio"),
    ("local/", "local"),
    ("autharena/", "autharena"),
    ("authchatgpt/", "authchatgpt"),
    ("authgrok/", "authgrok"),
    ("authgem-key/", "static"),
    ("ocagy/", "ocagy"),
    ("antigravity/", "antigravity"),
    ("vertex/", "static"),
    ("search/gemini", "search-gemini"),
    ("search/", "static"),
    ("chutes/", "chutes"),
    ("groq/", "groq"),
    ("fireworks/", "fireworks"),
    ("or/", "openrouter"),
    ("openrouter/", "openrouter"),
    ("lr/", "literouter"),
    ("ocz/", "opencode-zen"),
    ("oc/", "opencode"),
    ("opencode/", "opencode"),
    ("opencode-go/", "opencode"),
    ("eh/", "electronhub"),
    ("electronhub/", "electronhub"),
    ("electron/", "electronhub"),
    ("nan/", "nanogpt"),
    ("sam/", "sambanova"),
    ("nd/", "nvidia"),
    ("za/", "zai"),
    ("together/", "together"),
    ("cohere/", "cohere"),
)


_BARE_PROVIDER_PREFIXES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("openai", ("gpt-", "chatgpt-", "o1", "o3", "o4")),
    ("anthropic", ("claude-",)),
    ("gemini", ("gemini-", "gemma-", "veo-", "lyria-")),
    ("xai", ("grok-",)),
    ("deepseek", ("deepseek-",)),
    ("mistral", (
        "mistral-", "open-mistral-", "mixtral-", "codestral-", "devstral-", "pixtral-",
        "voxtral-", "magistral-", "ministral-", "labs-leanstral-",
    )),
    ("cohere", ("command", "aya-")),
    ("moonshot", ("moonshot-", "kimi-")),
    ("zhipu", ("glm-", "chatglm")),
    ("together", (
        "llama-", "llama2", "llama3", "llama4", "codellama-", "alpaca-",
        "vicuna-", "wizardlm-",
    )),
)


_NUMBERED_MODEL_COMPLETION_RE = re.compile(
    r"^(autharena|authgem-vertex|antigravity|authgpt|authnan|authgrok|authcd|authgem|authnd|authza|ocagy)"
    r"(\d{1,4})(?=/|$)",
    re.IGNORECASE,
)


def numbered_model_completion_values(
    model_values: List[str],
    typed_text: str,
) -> List[str]:
    """Render canonical catalog entries with the numbered prefix being typed.

    Catalogs intentionally store one canonical route such as ``authgrok/``
    rather than up to 10,000 account aliases.  Qt's contains completer compares
    the literal editor text, though, so ``authgrok12/grok-4`` cannot match
    ``authgrok/grok-4.5``.  This creates only the aliases needed for the active
    edit and leaves the underlying catalog untouched.
    """
    values = list(model_values)
    match = _NUMBERED_MODEL_COMPLETION_RE.match(str(typed_text or '').strip())
    if not match:
        return values

    canonical_prefix = f"{match.group(1).lower()}/"
    numbered_prefix = f"{match.group(1)}{match.group(2)}/"
    rendered: List[str] = []
    seen = set()
    for value in values:
        text = str(value)
        if text.lower().startswith(canonical_prefix):
            text = numbered_prefix + text[len(canonical_prefix):]
        dedupe_key = text.casefold()
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            rendered.append(text)
    return rendered


class PolledModelKeys(frozenset):
    """Normalize a catalog once, not once per painted/filtered model row."""
    def __new__(cls, values=()):
        if isinstance(values, cls):
            return values
        return super().__new__(cls, (
            str(value).strip().casefold() for value in (values or ())
            if str(value).strip()
        ))


def model_has_polled_marker(model: str, polled_model_keys: Iterable[str]) -> bool:
    """Match a displayed model, including a rendered numbered route, to poll state."""
    value = str(model or "").strip().casefold()
    if not value:
        return False
    keys = PolledModelKeys(polled_model_keys)
    if value in keys:
        return True

    # Completers render canonical entries such as authgpt/model as the account
    # prefix currently being typed (authgpt4/model). A successful canonical
    # catalog poll should keep its marker on that temporary display alias.
    numbered = _NUMBERED_MODEL_COMPLETION_RE.match(value)
    if not numbered:
        return False
    suffix = value[numbered.end():].lstrip("/")
    canonical = f"{numbered.group(1).casefold()}/{suffix}"
    return canonical in keys


def merge_saved_model_options(
    saved_models: Optional[Iterable[str]],
    discovered_models: Iterable[str],
    removed_models: Iterable[str] = (),
) -> List[str]:
    """Merge new catalog entries without resurrecting explicitly removed models."""
    removed_keys = {
        str(model).strip().casefold()
        for model in (removed_models or ())
        if str(model).strip()
    }
    combined = list(saved_models or ())
    seen = {
        str(model).strip().casefold()
        for model in combined
        if str(model).strip()
    }
    for model in discovered_models or ():
        value = str(model).strip()
        key = value.casefold()
        if not value or key in seen or key in removed_keys:
            continue
        combined.append(value)
        seen.add(key)
    return combined


def _catalog_provider_for_model(model: str) -> Optional[str]:
    """Resolve a dropdown model to the catalog that owns its namespace."""
    value = str(model or "").strip().lower()
    authenticated_target = _authenticated_catalog_target(value)
    if authenticated_target is not None:
        return authenticated_target[0]
    if re.match(r"^autharena\d{0,4}(?:/|$)", value):
        return "autharena"
    if re.match(r"^ocagy\d{0,4}(?:/|$)", value):
        return "ocagy"
    authgrok_match = re.match(r"^authgrok(\d{1,4})/", value)
    if authgrok_match:
        return f"authgrok:{int(authgrok_match.group(1))}"
    for prefix, provider in _PREFIX_PROVIDER_MAP:
        if value.startswith(prefix):
            return provider
    for provider, prefixes in _BARE_PROVIDER_PREFIXES:
        if value.startswith(prefixes):
            return provider
        # the bare stem typed to look a provider up ("gemini", "claude") polls it too
        if value in {prefix[:-1] for prefix in prefixes if prefix.endswith("-")}:
            return provider
    return None


def _authenticated_catalog_target(
    active_model: str,
) -> Optional[Tuple[str, str, int, str]]:
    """Return (cache name, dropdown prefix, account id, route) for auth routes."""
    value = str(active_model or "").strip().lower()
    match = re.match(r"^(authgpt|authnan|authcd|authgem-vertex|authgem|authnd|authza)(\d{0,4})/", value)
    if not match:
        return None
    route = match.group(1)
    account_id = int(match.group(2) or 0)
    provider_name = route if not account_id else f"{route}:{account_id}"
    prefix = f"{route}{account_id if account_id else ''}/"
    if route == 'authnan' and match.group(2) and account_id == 0:
        provider_name, prefix = 'authnan:pool', 'authnan0/'
    return provider_name, prefix, account_id, route


def _model_catalog_cache_path() -> str:
    override = str(os.getenv("GLOSSARION_MODEL_CATALOG_CACHE", "") or "").strip()
    if override:
        return os.path.abspath(override)
    if platform.system() == "Windows":
        root = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA") or tempfile.gettempdir()
    elif platform.system() == "Darwin":
        root = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        root = os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "Glossarion", "model_catalog_cache.json")


def gemini_thinking_cache_path() -> str:
    """The Gemini thinking-levels table the catalog poll saves, next to model_catalog_cache.json."""
    from gemini_policy import GEMINI_THINKING_CACHE_FILENAME
    return os.path.join(os.path.dirname(_model_catalog_cache_path()), GEMINI_THINKING_CACHE_FILENAME)


#: catalogs that serve Gemini models: polling one of them also refreshes the Gemini thinking-levels table
_GEMINI_CATALOG_PREFIXES = ("gemini", "authgem", "search-gemini", "vertex")


def _poll_gemini_thinking_levels(force: bool) -> Dict[str, List[str]]:
    """Refresh the Gemini thinking-levels table from Google's docs as part of the catalog poll (which already runs on
    its own worker thread; never during a request; a failure keeps the saved / built-in table). Returns the level
    names seen for the first time ({level: [models]}). ``GLOSSARION_DISABLE_THINKING_DOC_FETCH=1`` turns it off."""
    if os.getenv("GLOSSARION_DISABLE_THINKING_DOC_FETCH", "0") == "1":
        return {}
    try:
        from gemini_policy import poll_gemini_thinking_levels
        return dict(poll_gemini_thinking_levels(gemini_thinking_cache_path(), force=force).new_levels)
    except Exception:
        return {}


def _empty_model_catalog_cache() -> dict:
    return {
        "version": _MODEL_CATALOG_CACHE_VERSION,
        "providers": {},
        "last_successful": {},
        "attempts": {},
        "attempt_variants": {},
        # provider -> {"at", "ok", "variant"} of its last AUTOMATIC poll: the 24-hour auto-poll wait
        # counts from these only, so a manual poll never uses it up (owner 2026-12-15)
        "auto_polls": {},
    }


def _load_model_catalog_cache(*, force_disk: bool = False) -> dict:
    global _MODEL_CATALOG_MEMORY_CACHE
    with _MODEL_CATALOG_LOCK:
        if _MODEL_CATALOG_MEMORY_CACHE is not None and not force_disk:
            return json.loads(json.dumps(_MODEL_CATALOG_MEMORY_CACHE))
        path = _model_catalog_cache_path()
        try:
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if not isinstance(loaded, dict) or loaded.get("version") != _MODEL_CATALOG_CACHE_VERSION:
                loaded = _empty_model_catalog_cache()
            if not isinstance(loaded.get("providers"), dict):
                loaded["providers"] = {}
            if not isinstance(loaded.get("last_successful"), dict):
                loaded["last_successful"] = {}
            # Migrate successful records written before persistent marker state
            # was introduced. Unlike the active 24-hour cache, these records
            # are retained across later failed refresh attempts.
            for name, record in loaded["providers"].items():
                if isinstance(record, dict) and isinstance(record.get("models"), list):
                    loaded["last_successful"].setdefault(name, record)
            if not isinstance(loaded.get("attempts"), dict):
                loaded["attempts"] = {}
            if not isinstance(loaded.get("attempt_variants"), dict):
                loaded["attempt_variants"] = {}
            if not isinstance(loaded.get("rejected_keys"), dict):
                loaded["rejected_keys"] = {}
            if not isinstance(loaded.get("auto_polls"), dict):
                loaded["auto_polls"] = {}
        except (OSError, ValueError, TypeError):
            loaded = _empty_model_catalog_cache()
        _MODEL_CATALOG_MEMORY_CACHE = loaded
        return json.loads(json.dumps(loaded))


def _write_model_catalog_cache(cache: dict) -> None:
    global _MODEL_CATALOG_MEMORY_CACHE
    # Keep successful polls usable for this session even if persistence fails.
    with _MODEL_CATALOG_LOCK:
        _MODEL_CATALOG_MEMORY_CACHE = json.loads(json.dumps(cache))
    path = _model_catalog_cache_path()
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix="model_catalog_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
    with _MODEL_CATALOG_LOCK:
        _MODEL_CATALOG_MEMORY_CACHE = json.loads(json.dumps(cache))


def _provider_catalog_variant(provider: str) -> Optional[str]:
    """Return the endpoint/credential variant that owns a provider cache."""
    if str(provider or '') == 'opencode-zen':
        # HTTP Zen catalogs can advertise IDs absent from the installed CLI.
        return 'opencode_cli_free_v1'
    if str(provider or "").split(":", 1)[0] == "nanogpt":
        # Older NanoGPT cache entries only contain text models.
        return "text_image_video_v1"
    if str(provider or "").split(":", 1)[0] == "authnan":
        return "subscription_text_image_video_v1"
    if str(provider or "").split(":", 1)[0] == "authgpt":
        # Replace catalogs fetched from Codex with client_version=0.0.0.
        return "account_models_v1"
    if str(provider or "").split(":", 1)[0] != "authza":
        return None
    try:
        import glm_proxy

        uses_general_api = getattr(glm_proxy, "uses_general_api", None)
        if callable(uses_general_api) and uses_general_api():
            return "general_api"
    except Exception:
        pass
    return "login_plan"


def _catalog_record_matches_variant(provider: str, record: object) -> bool:
    expected = _provider_catalog_variant(provider)
    if expected is None:
        return True
    return isinstance(record, dict) and record.get("variant") == expected


def _cached_provider_models(*, max_age: int = _MODEL_CATALOG_CACHE_TTL_SECONDS) -> Dict[str, List[str]]:
    now = time.time()
    providers = _load_model_catalog_cache().get("providers", {})
    result: Dict[str, List[str]] = {}
    for name, record in providers.items():
        # authgem-key is intentionally no longer polled. Ignore any catalog
        # left in an older cache so it cannot affect dropdowns after upgrade.
        if str(name) == "authgem_key":
            continue
        if not isinstance(record, dict):
            continue
        if not _catalog_record_matches_variant(str(name), record):
            continue
        try:
            age = now - float(record.get("fetched_at", 0))
        except (TypeError, ValueError):
            continue
        models = record.get("models")
        if age <= max_age and isinstance(models, list):
            cleaned = [str(model) for model in models if isinstance(model, str) and model.strip()]
            if cleaned:
                result[str(name)] = cleaned
    return result


def get_last_successful_provider_models(*, max_age: Optional[int] = None) -> Dict[str, List[str]]:
    """Return each provider's last success, optionally limited by its age."""
    now = time.time()
    records = _load_model_catalog_cache().get("last_successful", {})
    result: Dict[str, List[str]] = {}
    for name, record in records.items():
        if str(name) == "authgem_key":
            continue
        if not isinstance(record, dict):
            continue
        if not _catalog_record_matches_variant(str(name), record):
            continue
        if max_age is not None:
            try:
                if now - float(record.get("fetched_at", 0)) >= max_age:
                    continue
            except (TypeError, ValueError):
                continue
        models = record.get("models")
        if not isinstance(models, list):
            continue
        cleaned = [
            str(model) for model in models
            if isinstance(model, str) and model.strip()
        ]
        if cleaned:
            result[str(name)] = cleaned
    return result


def get_current_polled_provider_models() -> Dict[str, List[str]]:
    """Return models confirmed within seven days, surviving temporary failures."""
    return get_last_successful_provider_models(max_age=_MODEL_POLL_MARKER_TTL_SECONDS)


def _deduplicate_models(models: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for model in models:
        value = str(model or "").strip()
        key = value.casefold()
        if not value or key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


_PROVIDER_CATALOG_COMPATIBILITY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "antigravity": (
        "antigravity/gemini-3.7-flash-low",
        "antigravity/gemini-3.7-flash-medium",
        "antigravity/gemini-3.7-flash-high",
        "antigravity/gemini-3.5-flash-medium",
        "antigravity/gemini-3.5-flash-high",
        "antigravity/gemini-3.1-pro-high",
    ),
    # Z.AI documents these free General API models, but its account-scoped
    # /models response currently omits them. Keep them as unconfirmed manual
    # choices; they intentionally do not receive the live-poll check marker.
    "authza": (
        "authza/glm-4.7-flash",
        "authza/glm-4.5-flash",
    ),
}


def _merge_dynamic_model_options(
    static_models: Sequence[str],
    provider_models: Mapping[str, Sequence[str]],
) -> List[str]:
    """Replace fetched provider sections while retaining local compatibility aliases."""
    replacements = {
        str(provider): _deduplicate_models(
            [*models, *_PROVIDER_CATALOG_COMPATIBILITY_ALIASES.get(str(provider), ())]
        )
        for provider, models in provider_models.items()
        if models
    }
    # Local suggestions remain useful after polling: ollamapull can download a
    # selected tag, while Ollama and LM Studio users can still edit a suggested
    # ID. Append the server's exact installed IDs, which alone get poll markers.
    for provider in ("ollamapull", "ollama", "lmstudio"):
        if provider in replacements:
            suggestions = [
                model for model in static_models
                if str(model).casefold().startswith(f"{provider}/")
            ]
            replacements[provider] = _deduplicate_models(
                [*suggestions, *replacements[provider]]
            )
    if not replacements:
        return _deduplicate_models(static_models)

    merged: List[str] = []
    emitted = set()
    for model in static_models:
        provider = _catalog_provider_for_model(model)
        if provider in replacements:
            if provider not in emitted:
                merged.extend(replacements[provider])
                emitted.add(provider)
            continue
        merged.append(model)
    for provider, models in replacements.items():
        if provider not in emitted:
            merged.extend(models)
    return _deduplicate_models(merged)


def get_model_options() -> List[str]:
    """Return cached live provider catalogs with the built-in list as fallback."""
    static_models = _get_static_model_options()
    dynamic = _cached_provider_models()
    return _merge_dynamic_model_options(static_models, dynamic)


def _provider_models_url(spec: ProviderCatalogSpec) -> str:
    base = str(os.getenv(spec.base_url_env, "") or "").strip() if spec.base_url_env else ""
    if not base:
        return spec.models_url
    base = base.rstrip("/")
    if base.lower().endswith("/models"):
        return base
    if spec.name == "anthropic":
        for suffix in ("/v1/messages", "/v1/chat/completions", "/v1", "/chat/completions"):
            if base.lower().endswith(suffix):
                base = base[:-len(suffix)]
                break
        return f"{base}/v1/models?limit=1000"
    # NanoGPT's configured root normally omits /api/v1, while the other
    # configured provider roots already include their API version.
    return f"{base}{spec.models_path}"


def _append_query_parameter(url: str, name: str, value: str) -> str:
    parts = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    query.append((name, value))
    return urllib.parse.urlunsplit((
        parts.scheme, parts.netloc, parts.path,
        urllib.parse.urlencode(query), parts.fragment,
    ))


def _http_get_json(url: str, headers: Mapping[str, str], timeout: float) -> object:
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    return json.loads(payload.decode("utf-8"))


def _catalog_error_status(error: BaseException) -> str:
    """Return a useful, bounded catalog error without exposing request secrets."""
    if isinstance(error, urllib.error.HTTPError):
        code = int(getattr(error, "code", 0) or 0)
        reason = str(getattr(error, "reason", "") or "").strip()
        detail = ""
        try:
            raw_body = error.read(4096)
            body = raw_body.decode("utf-8", errors="replace").strip()
            if body:
                try:
                    payload = json.loads(body)
                    candidate = payload.get("error", payload) if isinstance(payload, dict) else payload
                    if isinstance(candidate, dict):
                        detail = str(
                            candidate.get("message")
                            or candidate.get("detail")
                            or candidate.get("error")
                            or ""
                        ).strip()
                    elif isinstance(candidate, str):
                        detail = candidate.strip()
                except (TypeError, ValueError):
                    detail = body
        except (OSError, ValueError):
            pass

        # Keep provider responses readable in the GUI log and avoid reflecting
        # long HTML error pages. The URL is intentionally excluded because a
        # Gemini catalog URL can contain its key as a query parameter.
        reason_detail = re.sub(r"\s+", " ", detail or reason).strip()[:240]
        suffix = f" — {reason_detail}" if reason_detail else ""
        return f"static fallback (HTTP {code}{suffix})"

    reason = re.sub(r"\s+", " ", str(error or "")).strip()[:160]
    suffix = f" — {reason}" if reason else ""
    return f"static fallback ({type(error).__name__}{suffix})"


def _extract_catalog_entries(payload: object, spec: ProviderCatalogSpec) -> List[object]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in spec.response_keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def _normalize_catalog_model_id(spec: ProviderCatalogSpec, model_id: object) -> Optional[str]:
    value = str(model_id or "").strip()
    if (spec.name == "gemini" or spec.name.startswith("custom:")) and value.startswith("models/"):
        value = value[len("models/"):]
    if not value or len(value) > 300 or any(ch.isspace() for ch in value):
        return None
    if value.lower().startswith(("http://", "https://")):
        return None
    if spec.name == "antigravity" and value.casefold().endswith("-disabled"):
        # Google's placeholder for an untiered model (gemini-4-argon-disabled) is not servable.
        return None
    if spec.prefix and not value.casefold().startswith(spec.prefix.casefold()):
        value = f"{spec.prefix}{value}"
    return value


def _get_custom_catalog_payload(
    spec: ProviderCatalogSpec,
    url: str,
    api_key: str,
    headers: Mapping[str, str],
    timeout: float,
) -> object:
    """Poll a custom route's own catalog URL, then its fallback URLs, until one returns models.

    Only a 404/405, an unreachable host or a non-JSON answer from the route's own URL moves on to the
    fallbacks (the same candidate bases custom_endpoint_discovery tries); any other HTTP status
    (a rejected key, a server error) is raised as it is. The first error is raised when none works.
    """
    urls = [url]
    for fallback in spec.fallback_urls:
        if api_key and spec.auth_style == "query":
            fallback = _append_query_parameter(fallback, "key", api_key)
        urls.append(fallback)
    first_error: Optional[BaseException] = None
    first_payload: object = None
    for index, candidate in enumerate(urls):
        try:
            payload = _http_get_json(candidate, headers, timeout)
        except urllib.error.HTTPError as error:
            if index == 0 and error.code not in (404, 405):
                raise
            first_error = first_error or error
            continue
        except (OSError, ValueError) as error:  # unreachable host, timeout, not JSON
            first_error = first_error or error
            continue
        if _extract_catalog_entries(payload, spec):
            return payload
        first_payload = payload if first_payload is None else first_payload
    if first_error is not None:
        raise first_error
    return first_payload


def _fetch_provider_catalog(
    spec: ProviderCatalogSpec,
    api_key: str = "",
    timeout: float = 8.0,
) -> List[str]:
    if spec.name == "opencode-zen":
        from ocagy_cli import poll_zen_models
        return poll_zen_models(timeout=timeout)
    if spec.name == "autharena":
        from autharena_proxy import list_models
        return ["autharena/" + m["id"] for m in list_models(timeout=max(timeout, 120))]
    if spec.name == "authchatgpt":
        from authchatgpt_auth import list_models
        return list_models(timeout=max(timeout, 90), log_fn=lambda _message: None)
    if spec.name == "search-gemini":
        from gemini_free import list_models
        return list_models(timeout=max(timeout, 90), log_fn=lambda _message: None)
    url = _provider_models_url(spec)
    headers = {
        "Accept": "application/json",
        "User-Agent": "Glossarion/ModelCatalog",
    }
    if spec.name in ("opencode", "opencode-zen"):
        headers["User-Agent"] = "opencode/1.18.31"
        import time as _time, random as _rand, string as _string
        ts_hex = f'{int(_time.time() * 1000):012x}'[-12:]
        b62 = _string.digits + _string.ascii_lowercase + _string.ascii_uppercase
        headers["x-opencode-session"] = f'ses_{ts_hex}{"".join(_rand.choice(b62) for _ in range(14))}'
    if api_key:
        if spec.auth_style == "query":
            url = _append_query_parameter(url, "key", api_key)
        elif spec.auth_style == "anthropic":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    elif spec.name in ("opencode", "opencode-zen"):
        headers["Authorization"] = "Bearer public"

    if spec.fallback_urls:
        payload = _get_custom_catalog_payload(spec, url, api_key, headers, timeout)
    else:
        payload = _http_get_json(url, headers, timeout)
    if spec.name == "ollamapull" and (
        not isinstance(payload, dict) or not isinstance(payload.get("models"), list)
    ):
        raise ValueError("Ollama returned an invalid model list")
    entries = _extract_catalog_entries(payload, spec)
    if spec.name == "nanogpt":
        # /api/v1/models lists text models only. NanoGPT publishes image and
        # video models on separate catalogs, but all use the same nan/ route.
        catalog_root = url.rsplit("/", 1)[0]
        for catalog in ("image-models", "video-models"):
            media_payload = _http_get_json(
                f"{catalog_root}/{catalog}", headers, timeout
            )
            media_entries = _extract_catalog_entries(media_payload, spec)
            if not media_entries:
                raise ValueError(f"NanoGPT returned no {catalog} entries")
            entries.extend(media_entries)
    models: List[str] = []
    for entry in entries:
        if isinstance(entry, str):
            model_id = entry
        elif isinstance(entry, dict):
            if entry.get("active") is False or entry.get("archived") is True:
                continue
            if spec.allowed_types:
                model_type = str(entry.get("type", "") or "").strip().casefold()
                if model_type and model_type not in spec.allowed_types:
                    continue
            if spec.name == "gemini":
                actions = entry.get("supportedGenerationMethods", entry.get("supported_actions", []))
                if isinstance(actions, list) and actions:
                    normalized_actions = {str(action).strip().casefold() for action in actions}
                    # Veo advertises predictLongRunning instead of generateContent.
                    # Gemini Omni is served by the Interactions API and some
                    # catalog revisions do not expose that API in this field.
                    compatible_actions = {
                        "generatecontent",
                        "predictlongrunning",
                        "predict",
                        "interactions",
                        "createinteraction",
                        "interactionsonly",
                    }
                    candidate_id = str(
                        next((entry.get(field) for field in spec.id_fields if entry.get(field)), "")
                        or ""
                    ).removeprefix("models/").casefold()
                    if (
                        not normalized_actions.intersection(compatible_actions)
                        and not candidate_id.startswith(("gemini-omni-", "lyria-"))
                    ):
                        continue
            if spec.name == "cohere":
                endpoints = entry.get("endpoints", [])
                if isinstance(endpoints, list) and endpoints and not {"chat", "generate"}.intersection(endpoints):
                    continue
            model_id = next((entry.get(field) for field in spec.id_fields if entry.get(field)), None)
            if spec.name == "anthropic" and model_id:
                # The Models API reports which thinking types each model accepts;
                # cache adaptive-only models so budget thinking is never sent to them.
                try:
                    thinking_types = entry["capabilities"]["thinking"]["types"]
                    if (not thinking_types["enabled"]["supported"]
                            and thinking_types["adaptive"]["supported"]):
                        from temperature_compatibility import remember_adaptive_required
                        remember_adaptive_required(model_id)
                except Exception:
                    pass
        else:
            model_id = None
        normalized = _normalize_catalog_model_id(spec, model_id)
        if normalized:
            models.append(normalized)
    if spec.name == "opencode-zen":
        models = [m for m in models if m.split("/", 1)[-1].endswith("-free")]
    return _deduplicate_models(models)


def _authgrok_catalog_target(active_model: str) -> Optional[Tuple[str, str, int]]:
    """Return (cache name, dropdown prefix, account id) for an AuthGrok route."""
    value = str(active_model or "").strip().lower()
    match = re.match(r"^authgrok(\d{0,4})/", value)
    if not match:
        return None
    raw_account_id = match.group(1)
    account_id = int(raw_account_id or 0)
    if raw_account_id == "0":
        return "authgrok", "authgrok0/", 0
    if account_id:
        return f"authgrok:{account_id}", f"authgrok{account_id}/", account_id
    return "authgrok", "authgrok/", 0


def _fetch_authgrok_catalog(active_model: str, timeout: float) -> Optional[Tuple[str, List[str]]]:
    """Use AuthGrok's existing account catalog without initiating login."""
    target = _authgrok_catalog_target(active_model)
    if target is None:
        return None
    provider_name, prefix, account_id = target
    import authgrok_auth

    if prefix == "authgrok0/":
        account_pool = authgrok_auth.get_account_pool()
        if not account_pool:
            raise RuntimeError("AuthGrok account pool is empty")
        _slot_id, store = account_pool[0]
    else:
        store = authgrok_auth.get_store(account_id)
    access_token = store.get_valid_access_token(auto_login=False)
    raw_models = authgrok_auth.fetch_available_models(
        access_token,
        timeout=max(1, int(round(timeout))),
    )
    models = _deduplicate_models(
        model if str(model).casefold().startswith(prefix.casefold()) else f"{prefix}{model}"
        for model in raw_models
    )
    if not models:
        raise ValueError("AuthGrok returned no usable model IDs")
    return provider_name, models


def _authenticated_catalog_has_session(active_model: str) -> bool:
    """Check an auth route's local session without refreshing or opening login."""
    target = _authenticated_catalog_target(active_model)
    if target is None:
        return False
    _provider_name, _prefix, account_id, route = target
    if route == "authnd":
        # NVIDIA's advertised model list is public; WebEngine/hCaptcha is only
        # needed when the user actually sends a request.
        return True
    if route == "authgem":
        # The Gemini app's own picker, read with the Google Login's cookies.
        import authgem_auth
        return authgem_auth.has_web_session()
    module_name = {
        "authnan": "authnan_auth",
        "authgpt": "authgpt_auth",
        "authcd": "authcd_auth",
        "authgem": "authgem_auth",
        "authgem-vertex": "authgem_auth",
        "authza": "glm_proxy",
    }[route]
    module = __import__(module_name)
    if route == "authnan" and re.match(r'^authnan0{1,4}/', str(active_model).strip(), re.I):
        return bool(module.get_account_pool())
    if route == "authza":
        if module.has_credentials(account_id):
            return True
        can_provision = getattr(module, "can_auto_provision_general_api_key", None)
        return bool(callable(can_provision) and can_provision(account_id))
    store = module.get_store(account_id)
    has_tokens = getattr(store, "has_tokens", False)
    return bool(has_tokens() if callable(has_tokens) else has_tokens)


def _fetch_authenticated_catalog(
    active_model: str,
    timeout: float,
) -> Optional[Tuple[str, List[str]]]:
    """Poll the selected auth account without initiating an interactive login."""
    target = _authenticated_catalog_target(active_model)
    if target is None:
        return None
    provider_name, prefix, account_id, route = target

    if route == "authnd":
        import authnd_auth

        # The AuthND helper reads NVIDIA Build's public endpoint metadata and
        # returns only models explicitly labeled as free chat playgrounds. Do
        # not intersect this live result with the curated fallback: doing so
        # hides newly released models and models omitted by /v1/models.
        raw_models = authnd_auth.fetch_available_models(
            timeout=max(1, int(round(timeout)))
        )
    elif route == "authza":
        import glm_proxy

        raw_models = glm_proxy.fetch_available_models(
            account_id=account_id,
            timeout=max(1, int(round(timeout))),
        )
    elif route == "authgem":
        import authgem_auth

        raw_models = authgem_auth.fetch_web_models(timeout=max(1, int(round(timeout))))
    else:
        module_name = {
            "authnan": "authnan_auth",
            "authgpt": "authgpt_auth",
            "authcd": "authcd_auth",
            "authgem-vertex": "authgem_auth",
        }[route]
        module = __import__(module_name)
        store = module.get_store(account_id)
        if route == "authnan" and re.match(r'^authnan0{1,4}/', str(active_model).strip(), re.I):
            pool = module.get_account_pool()
            if not pool:
                raise ValueError('No saved NanoGPT accounts')
            store = pool[0][1]
        access_token = store.get_valid_access_token(auto_login=False)
        kwargs = {"timeout": max(1, int(round(timeout)))}
        if route == "authgem-vertex":
            kwargs["account_id"] = account_id
        fetch_models = module.fetch_vertex_models if route == "authgem-vertex" else module.fetch_available_models
        raw_models = fetch_models(access_token, **kwargs)

    models = _deduplicate_models(
        model if str(model).casefold().startswith(prefix.casefold()) else f"{prefix}{model}"
        for model in raw_models
    )
    if not models:
        raise ValueError(f"{route} returned no usable model IDs")
    return provider_name, models


def _module_bundled(name: str) -> bool:
    """Whether a helper module ships in this build (Glossarion Mobile leaves the desktop-only route
    helpers such as ``ocagy_cli`` out); looked up without importing it."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _ocagy_has_account() -> bool:
    """Check OcAgy's local OAuth store without exposing or refreshing tokens."""
    import ocagy_cli

    summary = ocagy_cli.get_account_summary()
    if int(summary.get("account_count", 0) or 0):
        return True
    # Other providers signed in through OCAGY Login are polled too.
    return any(name != "google" for name in ocagy_cli._signed_in_providers())


def _fetch_ocagy_catalog(timeout: float) -> List[str]:
    """Poll plugin-backed models through OpenCode's existing OAuth session."""
    import ocagy_cli

    models = _deduplicate_models(ocagy_cli.poll_models(timeout=timeout))
    if not models:
        raise ValueError("OcAgy returned no usable model IDs")
    return models


def _provider_key(
    spec: ProviderCatalogSpec,
    active_provider: Optional[str],
    active_api_key: str,
    provider_keys: Mapping[str, str],
) -> str:
    if spec.public:
        return ""
    explicit = str(provider_keys.get(spec.name, "") or "").strip()
    if explicit:
        return explicit
    # The key the user entered for the selected model wins over an environment
    # variable, which may be a stale or unrelated key (a run exports GEMINI_API_KEY).
    if active_provider == spec.name and str(active_api_key or "").strip():
        return str(active_api_key).strip()
    for env_name in spec.api_key_envs:
        value = str(os.getenv(env_name, "") or "").strip()
        if value:
            return value
    return ""


def _custom_endpoint_type(endpoint_type: object) -> str:
    """The route's endpoint path (legacy names such as ``openai_chat`` resolved) via run_env."""
    try:
        from run_env import RunEnvMixin
        return RunEnvMixin._normalize_custom_prefix_endpoint_type(endpoint_type)
    except Exception:
        raw = str(endpoint_type or "").strip()
        return raw if raw.startswith("/") else "/chat/completions"


def _custom_models_url(base: str, endpoint_type: str) -> Optional[str]:
    """The catalog URL of a custom route base for its endpoint type; None when it has no catalog.

    OpenAI style (``/chat/completions``, ``/images/generations``): ``<base>/models``. Versioned
    endpoint paths (``/v1/messages`` Anthropic style, ``/v1/ocr`` Mistral): ``<base>/v1/models``, the
    version added only when the base does not end with one. ``/{model_id}`` (fal) has none.
    """
    if "{" in endpoint_type:
        return None
    base = base.rstrip("/")
    if endpoint_type.startswith("/v1/") and not re.search(r"/v\d+$", base, re.IGNORECASE):
        base += "/v1"
    url = f"{base}/models"
    if endpoint_type == "/v1/messages":
        url += "?limit=1000"
    return url


def _custom_catalog_auth_style(routing: str, endpoint_type: str) -> str:
    if endpoint_type == "/v1/messages":
        return "anthropic"
    if urllib.parse.urlsplit(routing).hostname == "generativelanguage.googleapis.com":
        return "query"
    return "bearer"


def _custom_catalog_specs(custom_routes: object, active_model: str) -> List[ProviderCatalogSpec]:
    if not isinstance(custom_routes, list):
        return []
    model_value = str(active_model or "").strip().casefold()
    result: List[ProviderCatalogSpec] = []
    for entry in custom_routes:
        if not isinstance(entry, dict):
            continue
        prefix = str(entry.get("prefix", "") or "").strip().replace("\\", "/").lstrip("/")
        routing = str(entry.get("routing", entry.get("base_url", "")) or "").strip().rstrip("/")
        endpoint_type = _custom_endpoint_type(entry.get("endpoint_type", "/chat/completions"))
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        if (
            not prefix or not routing.startswith(("http://", "https://"))
            or not model_value.startswith(prefix.casefold())
        ):
            continue
        models_url = _custom_models_url(routing, endpoint_type)
        if models_url is None:
            continue
        fallbacks: List[str] = []
        if endpoint_type.startswith("/v1/") and f"{routing}/models" != models_url.split("?", 1)[0]:
            fallbacks.append(f"{routing}/models")  # a versioned-type route whose server lists models unversioned
        try:
            from custom_endpoint_discovery import candidate_bases
            for candidate in candidate_bases(routing, endpoint_type):
                fallback = _custom_models_url(candidate, endpoint_type)
                if fallback and fallback != models_url and fallback not in fallbacks:
                    fallbacks.append(fallback)
        except Exception:
            fallbacks = []
        result.append(ProviderCatalogSpec(
            name=f"custom:{prefix.casefold()}",
            prefix=prefix,
            models_url=models_url,
            auth_style=_custom_catalog_auth_style(routing, endpoint_type),
            fallback_urls=tuple(fallbacks),
        ))
    return result


def catalog_provider_for_model(model: str, custom_routes: object = None) -> Optional[str]:
    """Return the pollable catalog owner for a model ID, including custom routes."""
    provider = _catalog_provider_for_model(model)
    if provider is not None:
        return None if provider == "static" else provider
    custom_specs = _custom_catalog_specs(custom_routes, model)
    return custom_specs[0].name if custom_specs else None


def provider_model_catalog_supports_anonymous_poll(
    model: str,
    custom_routes: object = None,
) -> bool:
    """Return whether the selected route exposes a public model catalog."""
    provider = catalog_provider_for_model(model, custom_routes)
    if not provider:
        return False
    specs = list(PROVIDER_CATALOG_SPECS)
    specs.extend(_custom_catalog_specs(custom_routes, model))
    spec = next((item for item in specs if item.name == provider), None)
    return bool(spec is not None and spec.public)


def _catalog_key_fingerprint(key: str) -> str:
    """A short one-way fingerprint of a catalog key (the cache never holds the key)."""
    return hashlib.sha256(str(key or "").strip().encode("utf-8")).hexdigest()[:16]


def _catalog_key_changed_since_rejection(
    provider: str,
    active_model: str,
    active_api_key: str,
    custom_routes: object = None,
) -> bool:
    """Whether the provider's last poll was refused for its key and another key is entered now:
    a corrected key polls at once instead of waiting out the 24-hour TTL."""
    rejected = (_load_model_catalog_cache().get("rejected_keys") or {}).get(provider)
    if not rejected:
        return False
    specs = list(PROVIDER_CATALOG_SPECS)
    specs.extend(_custom_catalog_specs(custom_routes, active_model))
    spec = next((item for item in specs if item.name == provider), None)
    if spec is None:
        return False
    key = _provider_key(spec, provider, active_api_key, {})
    return bool(key) and _catalog_key_fingerprint(key) != rejected


def provider_model_catalog_refresh_due(
    provider: str,
    *,
    max_age: int = _MODEL_CATALOG_CACHE_TTL_SECONDS,
    successful_only: bool = False,
) -> bool:
    """Return whether an automatic provider poll is due under the persisted TTL.

    Only automatic polls count (``auto_polls``): a manual Refresh / Poll never uses up the
    24-hour wait (owner 2026-12-15: "manual poll shouldn't consume the auto poll cache").

    ``successful_only`` is used when a previously unavailable local service has
    just become ready. In that case, an earlier failed attempt must not suppress
    the first usable poll, while a successful automatic poll from the last 24 hours
    should still be reused. Failed local-server polls have a shorter retry window.
    """
    provider = str(provider or "").strip()
    if not provider:
        return False
    cache = _load_model_catalog_cache()
    record = (cache.get("auto_polls", {}) or {}).get(provider) or {}
    try:
        if not isinstance(record, dict) or not _catalog_record_matches_variant(provider, record):
            return True
        polled_at = float(record.get("at", 0) or 0)
        ok = bool(record.get("ok"))
    except (AttributeError, TypeError, ValueError):
        return True
    if successful_only and not ok:
        return True
    window = max(0, int(max_age))
    if not ok and provider in {"ollamapull", "ollama", "lmstudio", "local"}:
        window = min(window, _OLLAMAPULL_OFFLINE_RETRY_SECONDS)
    return (time.time() - polled_at) >= window


def ollamapull_installed() -> bool:
    """Check for a local Ollama executable without network or process calls."""
    try:
        from ollamapull import _ollama_executable
        return bool(_ollama_executable())
    except (ImportError, OSError):
        return False


def local_catalog_available(provider: str) -> bool:
    """Check a local model server without making an HTTP request or starting it.

    This is used on the GUI thread only for automatic catalog polling. Explicit
    refreshes still reach the worker and report the server's actual response.
    """
    ports = {"ollama": 11434, "lmstudio": 1234, "local": 8080}
    provider_name = str(provider or "").strip().casefold()
    port = ports.get(provider_name)
    if port is None:
        return False
    host = "localhost"
    if provider_name == "local":
        override = str(os.getenv("GLOSSARION_LOCAL_LLM_URL", "") or "").strip()
        if override:
            try:
                parts = urllib.parse.urlsplit(override)
                host = parts.hostname or host
                port = parts.port or (443 if parts.scheme == "https" else 80)
            except ValueError:
                return False
    try:
        with socket.create_connection((host, port), timeout=0.1):
            return True
    except OSError:
        return False


def due_provider_catalog_for_model(
    active_model: str,
    active_api_key: str = "",
    custom_routes: object = None,
    *,
    max_age: int = _MODEL_CATALOG_CACHE_TTL_SECONDS,
    starts_antigravity_proxy: bool = False,
) -> Optional[str]:
    """Return the selected provider when it is credentialed and due for auto-polling.

    ``starts_antigravity_proxy``: the caller starts or checks the local
    Antigravity proxy before polling (the desktop app), so ``antigravity`` is
    returned when it is due.
    """
    provider = catalog_provider_for_model(active_model, custom_routes)
    # The Antigravity catalog lives behind a local proxy. Typing/selecting its
    # prefix must not spend the 24-hour attempt TTL while that proxy is offline,
    # so only a successful poll counts here; the caller starts the proxy first
    # and polls through its proxy-start hook once the service is healthy.
    if provider == "autharena":
        try:
            from autharena_proxy import list_accounts
        except ImportError:  # not bundled: Glossarion Mobile excludes the autharena/ route
            return None
        # The background catalog worker checks health; avoid HTTP on the Qt thread.
        if not list_accounts():
            return None
    if provider == "antigravity":
        if not starts_antigravity_proxy:
            return None
        due = provider_model_catalog_refresh_due(provider, max_age=max_age, successful_only=True)
        return provider if due else None
    if not provider:
        return None
    if (not provider_model_catalog_refresh_due(provider, max_age=max_age)
            and not _catalog_key_changed_since_rejection(provider, active_model, active_api_key,
                                                         custom_routes)):
        return None

    if provider == "ollamapull":
        # This runs while the model field is edited on the GUI thread. Reuse
        # the route's fast executable lookup; do not probe the server, check
        # for releases, or install Ollama just to decide whether to auto-poll.
        if not ollamapull_installed():
            return None
    elif provider in {"ollama", "lmstudio", "local"} and not local_catalog_available(provider):
        return None

    # AuthGrok uses its existing account session and checks it without opening
    # a login window. The actual session validation remains in the worker.
    if provider == "authgrok" or provider.startswith("authgrok:"):
        return provider
    if provider == "authnan" or provider.startswith("authnan:"):
        return provider if _module_bundled('authnan_auth') else None

    authenticated_target = _authenticated_catalog_target(active_model)
    if authenticated_target is not None and authenticated_target[0] == provider:
        try:
            return provider if _authenticated_catalog_has_session(active_model) else None
        except Exception:
            return None

    if provider == "ocagy":
        try:
            return provider if _ocagy_has_account() else None
        except Exception:
            return None

    specs = list(PROVIDER_CATALOG_SPECS)
    specs.extend(_custom_catalog_specs(custom_routes, active_model))
    spec = next((item for item in specs if item.name == provider), None)
    if spec is None:
        return None
    key = _provider_key(spec, provider, active_api_key, {})
    return provider if spec.public or bool(key) else None


def refresh_provider_model_catalogs(
    *,
    active_model: str = "",
    active_api_key: str = "",
    provider_keys: Optional[Mapping[str, str]] = None,
    custom_routes: object = None,
    timeout: float = 8.0,
    max_workers: int = 6,
    only_provider: Optional[str] = None,
    automatic: bool = False,
) -> ModelCatalogRefreshResult:
    """Fetch eligible provider catalogs and atomically update the local cache.

    The generic active key is sent only to the provider resolved from
    ``active_model``. Other providers are queried only when they are public or
    have a provider-specific credential. ``automatic``: an auto-poll, the only kind
    that starts the 24-hour auto-poll wait (``auto_polls``).
    """
    active_provider = catalog_provider_for_model(active_model, custom_routes)
    only_provider = str(only_provider or "").strip() or None
    provider_keys = dict(provider_keys or {})
    specs = list(PROVIDER_CATALOG_SPECS)
    custom_specs = _custom_catalog_specs(custom_routes, active_model)
    specs.extend(custom_specs)
    if only_provider:
        specs = [spec for spec in specs if spec.name == only_provider]

    statuses: Dict[str, str] = {}
    eligible: List[Tuple[ProviderCatalogSpec, str]] = []
    for spec in specs:
        if spec.name == "opencode-zen" and not _module_bundled("ocagy_cli"):
            # not bundled: Glossarion Mobile excludes the ocz/ route (its catalog poll needs ocagy_cli)
            statuses[spec.name] = "unavailable in this build"
            continue
        if spec.name == "autharena":
            try:
                from autharena_proxy import list_accounts
            except ImportError:  # not bundled: Glossarion Mobile excludes the autharena/ route
                statuses[spec.name] = "unavailable in this build"
                continue
            if not list_accounts():
                statuses[spec.name] = "waiting for Arena Login"
                continue
        if spec.name == "authchatgpt" and only_provider != "authchatgpt" and active_provider != "authchatgpt":
            # its poll opens a browser page: only when asked for, or when an authchatgpt/ model is selected
            statuses[spec.name] = "polled when an authchatgpt/ model is selected"
            continue
        if spec.name == "search-gemini" and only_provider != "search-gemini" and active_provider != "search-gemini":
            # the same: AI Mode's model menu is read in a browser page
            statuses[spec.name] = "polled when a search/gemini model is selected"
            continue
        key = _provider_key(spec, active_provider, active_api_key, provider_keys)
        if spec.name.startswith("custom:") and active_api_key:
            key = str(active_api_key).strip()
        if not spec.public and not key:
            statuses[spec.name] = "static fallback (no provider credential)"
            continue
        eligible.append((spec, key))

    successful: Dict[str, List[str]] = {}
    failed = set()
    attempted = {spec.name for spec, _key in eligible}
    # Providers that rejected the key (HTTP 400/401/403), with the key they rejected:
    # the 24-hour wait then holds only while that same key is entered.
    keys_by_name = {spec.name: key for spec, key in eligible}
    rejected_key: Dict[str, str] = {}

    authgrok_target = _authgrok_catalog_target(active_model)
    if (
        authgrok_target is not None
        and (only_provider is None or authgrok_target[0] == only_provider)
    ):
        authgrok_name = authgrok_target[0]
        attempted.add(authgrok_name)
        try:
            authgrok_result = _fetch_authgrok_catalog(active_model, timeout)
            if authgrok_result is not None:
                name, models = authgrok_result
                successful[name] = models
                statuses[name] = f"online ({len(models)} models)"
        except Exception as error:
            failed.add(authgrok_name)
            statuses[authgrok_name] = _catalog_error_status(error)

    authenticated_target = _authenticated_catalog_target(active_model)
    if (
        authenticated_target is not None
        and (only_provider is None or authenticated_target[0] == only_provider)
    ):
        authenticated_name = authenticated_target[0]
        try:
            authenticated = _authenticated_catalog_has_session(active_model)
        except Exception as error:
            authenticated = False
            statuses[authenticated_name] = _catalog_error_status(error)
        if authenticated:
            attempted.add(authenticated_name)
            try:
                authenticated_result = _fetch_authenticated_catalog(active_model, timeout)
                if authenticated_result is not None:
                    name, models = authenticated_result
                    successful[name] = models
                    statuses[name] = f"online ({len(models)} models)"
            except Exception as error:
                failed.add(authenticated_name)
                statuses[authenticated_name] = _catalog_error_status(error)
        elif authenticated_name not in statuses:
            statuses[authenticated_name] = "static fallback (no provider credential)"

    if (only_provider is None or only_provider == "ocagy") and not _module_bundled("ocagy_cli"):
        statuses["ocagy"] = "unavailable in this build"  # not bundled: Glossarion Mobile excludes ocagy/
    elif only_provider is None or only_provider == "ocagy":
        try:
            ocagy_authenticated = _ocagy_has_account()
        except Exception as error:
            ocagy_authenticated = False
            statuses["ocagy"] = _catalog_error_status(error)
        if ocagy_authenticated:
            attempted.add("ocagy")
            try:
                ocagy_models = _fetch_ocagy_catalog(timeout)
                successful["ocagy"] = ocagy_models
                statuses["ocagy"] = f"online ({len(ocagy_models)} models)"
            except Exception as error:
                failed.add("ocagy")
                statuses["ocagy"] = _catalog_error_status(error)
        elif "ocagy" not in statuses:
            statuses["ocagy"] = "static fallback (no provider credential)"

    def fetch(item: Tuple[ProviderCatalogSpec, str]):
        spec, key = item
        return spec, _fetch_provider_catalog(spec, key, timeout)

    if eligible:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(int(max_workers), len(eligible))),
            thread_name_prefix="model-catalog",
        ) as executor:
            futures = {executor.submit(fetch, item): item[0] for item in eligible}
            for future in concurrent.futures.as_completed(futures):
                spec = futures[future]
                try:
                    models = future.result()[1]
                    if not models and spec.name != "ollamapull":
                        raise ValueError("provider returned no usable model IDs")
                    successful[spec.name] = models
                    statuses[spec.name] = f"online ({len(models)} models)"
                except Exception as error:
                    failed.add(spec.name)
                    statuses[spec.name] = _catalog_error_status(error)
                    if (isinstance(error, urllib.error.HTTPError) and error.code in (400, 401, 403)
                            and keys_by_name.get(spec.name)):
                        rejected_key[spec.name] = keys_by_name[spec.name]

    try:
        cache = _load_model_catalog_cache(force_disk=True)
        providers = cache.setdefault("providers", {})
        last_successful = cache.setdefault("last_successful", {})
        attempts = cache.setdefault("attempts", {})
        attempt_variants = cache.setdefault("attempt_variants", {})
        now = time.time()
        built_in_names = {spec.name for spec in PROVIDER_CATALOG_SPECS}
        built_in_names.add("ocagy")
        built_in_names.update(spec.name for spec in custom_specs)
        built_in_names.update(name for name in successful if name.startswith("authgrok"))
        built_in_names.update(name for name in failed if name.startswith("authgrok"))
        built_in_names.update(
            name for name in successful
            if name.split(":", 1)[0] in {"authgpt", "authnan", "authcd", "authgem", "authgem-vertex", "authnd", "authza"}
        )
        built_in_names.update(
            name for name in failed
            if name.split(":", 1)[0] in {"authgpt", "authnan", "authcd", "authgem", "authgem-vertex", "authnd", "authza"}
        )
        for name in failed:
            if name in built_in_names:
                providers.pop(name, None)
        for name, models in successful.items():
            if name in built_in_names:
                record = {"fetched_at": now, "models": models}
                variant = _provider_catalog_variant(name)
                if variant is not None:
                    record["variant"] = variant
                providers[name] = record
                last_successful[name] = record
        rejected_keys = cache.setdefault("rejected_keys", {})
        for name in attempted:
            if name in rejected_key:
                rejected_keys[name] = _catalog_key_fingerprint(rejected_key[name])
            else:
                rejected_keys.pop(name, None)
        for name in attempted:
            attempts[name] = now
            variant = _provider_catalog_variant(name)
            if variant is not None:
                attempt_variants[name] = variant
        if automatic:
            auto_polls = cache.setdefault("auto_polls", {})
            for name in attempted:
                auto_record = {"at": now, "ok": name in successful}
                variant = _provider_catalog_variant(name)
                if variant is not None:
                    auto_record["variant"] = variant
                auto_polls[name] = auto_record
        cache["version"] = _MODEL_CATALOG_CACHE_VERSION
        cache["updated_at"] = now
        _write_model_catalog_cache(cache)
    except OSError as error:
        # A read-only or unavailable cache directory must not discard a
        # catalog that was fetched successfully for the current session.
        statuses["cache"] = f"memory only ({type(error).__name__})"

    # A Gemini catalog came back: refresh the thinking levels per model too (Google's models list does not carry
    # them; its thinking docs do). A full refresh fetches them again; a provider poll only once a day.
    new_thinking_levels: Dict[str, List[str]] = {}
    if any(name.startswith(_GEMINI_CATALOG_PREFIXES) for name in successful):
        new_thinking_levels = _poll_gemini_thinking_levels(force=only_provider is None)

    # A full refresh uses only catalogs fetched successfully in this run. A
    # provider-scoped automatic refresh preserves other still-fresh cached
    # catalogs while replacing (or clearing) the selected provider.
    if only_provider:
        runtime_models = _cached_provider_models()
        runtime_models.pop(only_provider, None)
        runtime_models.update(successful)
    else:
        runtime_models = dict(successful)
    options = _merge_dynamic_model_options(_get_static_model_options(), runtime_models)
    return ModelCatalogRefreshResult(options, successful, statuses, only_provider,
                                     new_thinking_levels=new_thinking_levels)


def refresh_ollamapull_model_catalog(*, timeout: float = 8.0) -> ModelCatalogRefreshResult:
    """Refresh locally installed Ollama models after a pull or settings action.

    This is a read-only catalog request; it never starts or installs Ollama.
    The provider-scoped refresh preserves other cached provider models.
    """
    return refresh_provider_model_catalogs(
        active_model="ollamapull/",
        only_provider="ollamapull",
        timeout=timeout,
        automatic=True,  # the app's own refresh, not a user's Poll
    )


def start_provider_model_catalog_refresh(
    callback: Optional[Callable[[ModelCatalogRefreshResult], None]] = None,
    **kwargs,
) -> threading.Thread:
    """Start a daemon refresh thread and optionally receive its result."""
    def worker() -> None:
        try:
            result = refresh_provider_model_catalogs(**kwargs)
        except Exception as error:
            result = ModelCatalogRefreshResult(
                get_model_options(),
                {},
                {"catalog": f"static fallback ({type(error).__name__})"},
            )
        if callback is not None:
            try:
                callback(result)
            except Exception:
                # The GUI may have closed while this daemon worker was active.
                pass

    thread = threading.Thread(target=worker, name="provider-model-catalog", daemon=True)
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# Model Provider Information (moved verbatim from TranslatorGUI._show_model_info_dialog in U9;
# the desktop dialog shows it as rich text, Glossarion Mobile's ModelSheet ⓘ as Markdown)
# ---------------------------------------------------------------------------
PROVIDER_INFO_HTML = """<h3>API Provider Shortcuts</h3>
        <p>You can use prefixes to access models from different API providers:</p>
        
        <h4>OpenRouter (or/)</h4>
        <p>Access models through OpenRouter API</p>
        <ul>
            <li><b>or/google/gemini-2.5-flash</b> - Gemini 2.5 Flash via OpenRouter</li>
            <li><b>or/openai/gpt-5</b> - GPT-5 via OpenRouter</li>
            <li><b>or/deepseek/deepseek-chat-v3.1:free</b> - DeepSeek Chat (free tier)</li>
        </ul>

        <h4>LiteRouter (lr/)</h4>
        <p>Access free and full-context routes through LiteRouter API</p>
        <ul>
            <li><b>lr/deepseek-v3.2:free</b> - DeepSeek V3.2 free route</li>
            <li><b>lr/gpt-oss-120b:free</b> - GPT OSS 120B free route</li>
            <li><b>lr/openrouter:free:full-context</b> - OpenRouter full-context route</li>
        </ul>
        
        <h4>ElectronHub (eh/)</h4>
        <p>Access models through ElectronHub API</p>
        <ul>
            <li><b>eh/claude-sonnet-4-5-20250929</b> - Claude Sonnet 4.5</li>
            <li><b>eh/gemini-2.5-flash</b> - Gemini 2.5 Flash</li>
            <li><b>eh/gpt-5-chat-latest</b> - Latest GPT-5 Chat</li>
        </ul>
        
        <h4>Chute AI (chutes/)</h4>
        <p>Access models through Chute AI platform</p>
        <ul>
            <li><b>chutes/deepseek-ai/DeepSeek-V3.1</b> - DeepSeek V3.1</li>
            <li><b>chutes/openai/gpt-oss-120b</b> - GPT OSS 120B</li>
        </ul>
        
        <h4>Vertex AI (vertex/ or @)</h4>
        <p>Access Google Vertex AI models (requires Google Cloud credentials)</p>
        <ul>
            <li><b>vertex/gemini-2.5-flash</b> - Gemini via Vertex AI</li>
            <li><b>vertex/claude-4-sonnet@20250514</b> - Claude via Vertex AI</li>
            <li><b>claude-3-7-sonnet@20250219</b> - Models with @ use Vertex AI</li>
        </ul>
        
        <h4>Groq (groq/)</h4>
        <p>Access fast inference models through Groq API</p>
        <ul>
            <li><b>groq/llama-3.1-8b-instant</b> - Llama 3.1 8B (fast inference)</li>
            <li><b>groq/llama-3.3-70b-versatile</b> - Llama 3.3 70B</li>
            <li><b>groq/openai/gpt-oss-120b</b> - GPT OSS 120B via Groq</li>
        </ul>
        
        <h4>NanoGPT (nan/)</h4>
        <p>Access high-quality models and generative AI through NanoGPT</p>
        <ul>
            <li><b>nan/gpt-image-2</b> - GPT Image Generative Model</li>
            <li><b>nan/deepseek/deepseek-v4-flash</b> - DeepSeek V4 Flash via NanoGPT</li>
            <li><b>nan/openai/gpt-latest</b> - GPT Latest via NanoGPT</li>
        </ul>
        
        <h4>SambaNova Cloud (sam/)</h4>
        <p>Access models through SambaNova Cloud API (OpenAI-compatible)</p>
        <ul>
            <li><b>sam/DeepSeek-V3.2</b> - DeepSeek V3.2 via SambaNova</li>
            <li><b>sam/Meta-Llama-3.3-70B-Instruct</b> - Llama 3.3 70B</li>
            <li><b>sam/Llama-4-Maverick-17B-128E-Instruct</b> - Llama 4 Maverick</li>
            <li><b>sam/gpt-oss-120b</b> - GPT OSS 120B via SambaNova</li>
        </ul>

        <h4>DeepSeek web chat (authds/)</h4>
        <p>Select <code>authds/flash</code> or <code>authds/pro</code>, then click DeepSeek Login.
        Sign in on DeepSeek's website, using Google if preferred. No API key is needed.
        Add <code>-thinking</code> to either model name for DeepThink mode.
        Requires desktop Chrome or Edge; web-chat account limits apply.</p>

        <h4>ChatGPT web chat (authchatgpt/)</h4>
        <p>Select <code>authchatgpt/auto</code> and translate: no API key and no login are needed. Models are
        named like ChatGPT's own picker, version then thinking effort: <code>authchatgpt/gpt-6-instant</code>,
        <code>-medium</code>, <code>-high</code>, <code>-extra-high</code>, <code>-pro</code>, and the same for
        <code>gpt-5.6-sol</code> and <code>gpt-5.5</code>; Poll providers lists your own picker. Logging in is optional:
        click ChatGPT Login (the same login as <code>authgpt/</code>) for your plan's models and limits; those chats are
        temporary. Logged out, ChatGPT offers <code>auto</code> and <code>gpt-6-instant</code> with guest limits.
        Runs in Chrome or Edge on desktop and in the in-app browser on mobile.</p>

        <h4>Local models (ollamapull/, ollama/, lmstudio/, local/)</h4>
        <p>Use models running on your computer without an API key or custom endpoint toggle.</p>
        <ul>
            <li><b>ollamapull/llama3.2</b> - Install Ollama and download the model as needed</li>
            <li><b>ollama/llama3.2</b> - Connect to Ollama at <code>http://localhost:11434/v1</code></li>
            <li><b>lmstudio/model-id</b> - Connect to LM Studio at <code>http://localhost:1234/v1</code></li>
            <li><b>local/model-id</b> - Connect to llama.cpp's llama-server at <code>http://127.0.0.1:8080/v1</code>
            (Glossarion Mobile: the on-device models of Model manager › On-device)</li>
        </ul>
        <p>Start the local server and load the model first when using <code>ollama/</code> or <code>lmstudio/</code>.
           The <b>🦙 Download Ollama</b> button is available for <code>ollamapull/</code>.</p>
        
        <h4>NanoGPT Subscription (authnan/)</h4>
        <p>Select <code>authnan/</code>, click <b>NanoGPT Login</b>, approve access in your browser,
        then poll models to select a subscription model. Leave the API key blank.</p>
        <p><code>authnan/model</code> uses the default account; <code>authnanN/model</code> pins slot
        1–9999. <code>authnan0/model</code> rotates saved accounts and shows a selector with
        <b>+ N</b> to add a different account in a fresh signed-out browser window.
        Rotation never opens login during a request.</p>
        <p>Chat uses <code>/api/subscription/v1/chat/completions</code> throughout retries.
        Images and video use separate NanoGPT endpoints. Your NanoGPT account and key settings
        govern paid overage and extras; explicit provider selection always uses pay-as-you-go
        balance and bypasses subscription coverage.</p>

        <h4>ChatGPT Subscription (authgpt/)</h4>
        <p>Use your ChatGPT Plus/Pro subscription directly — no API key needed</p>
        <ul>
            <li><b>authgpt/gpt-5.4</b> - GPT-5.4 via ChatGPT subscription</li>
            <li><b>authgpt/gpt-5.2-pro</b> - GPT-5.2 Pro (Pro subscribers)</li>
            <li><b>authgpt/gpt-5.2-codex</b> - Codex via ChatGPT subscription</li>
        </ul>
        <p style="color: #17a2b8; padding: 4px; font-size: 11px;">
            <b>ℹ️ Tip:</b> Click the <b>🔐 ChatGPT Login</b> button next to the model dropdown to authenticate.
        </p>

        <h4>Arena Proxy (autharena/)</h4>
        <p>Use your Arena account — no API key needed. Supports real-time streaming and parallel batch requests.</p>
        <ul>
            <li><b>autharena/deepseek-v4-pro-low</b> - DeepSeek V4 Pro (low reasoning)</li>
            <li><b>autharena/kimi-k3</b> - Kimi K3</li>
            <li><b>autharena/gpt-5.6-sol-medium</b> - GPT-5.6 Sol (medium reasoning)</li>
        </ul>
        <p><code>autharena/</code> selects account #0; <code>autharena0/</code> rotates all saved accounts.
            Numbered prefixes such as <code>autharena1/</code> select the matching account number (#1).</p>
        <p style="color: #34d399; padding: 4px; font-size: 11px;">
            <b>ℹ️ Tip:</b> Click <b>Arena Login</b> next to the model dropdown or in the multi API key manager.
            Setup is automatic; complete sign-in in the browser. Saved sessions are encrypted.
        </p>

        <h4>Grok Account (authgrok/)</h4>
        <p>Use Grok through an xAI account OAuth session — no API key needed</p>
        <ul>
            <li><b>authgrok0/grok-4.5</b> - Rotate the pool of saved Grok accounts</li>
            <li><b>authgrok/grok-4.5</b> - Current flagship and offline fallback</li>
            <li><b>authgrok1/grok-4.5</b> - Pin numbered account slot #1</li>
            <li><b>authgrok/grok-4.3</b> - OAuth-compatible route when entitled</li>
            <li><b>authgrok/grok-build</b> - Coding model when available to the account</li>
        </ul>
        <p style="color: #9ca3af; padding: 4px; font-size: 11px;">
            <b>ℹ️ Tip:</b> Click <b>🔐 Grok Login</b>; xAI's login page lets you choose Google sign-in.
            Numbered routes request a fresh login so you can select a different email. The exact model catalog depends on the signed-in account.
        </p>

        <h4>Claude Subscription (authcd/)</h4>
        <p>Use your Claude Pro/Max subscription directly — no API key needed</p>
        <ul>
            <li><b>authcd/claude-sonnet-4-6</b> - Claude Sonnet 4.6 via subscription</li>
            <li><b>authcd/claude-haiku-4-5-20251001</b> - Claude Haiku 4.5</li>
            <li><b>authcd/claude-4-opus</b> - Claude 4 Opus (Max subscribers)</li>
        </ul>
        <p style="color: #d97706; padding: 4px; font-size: 11px;">
            <b>ℹ️ Tip:</b> Click the <b>🔐 Claude Login</b> button to authenticate.
            Requires Claude Code CLI (<code>npm install -g @anthropic-ai/claude-code</code>).
        </p>

        <h4>Gemini Vertex AI (authgem-vertex/)</h4>
        <p>Use Gemini via Vertex AI — requires GCP project with billing</p>
        <ul>
            <li><b>authgem-vertex/gemini-2.5-flash</b> - Vertex AI endpoint</li>
            <li><b>authgem-vertex/gemini-2.5-pro</b> - Vertex AI endpoint</li>
        </ul>
        <p style="color: #4385f4; padding: 2px; font-size: 11px;">
            <b>ℹ️</b> Click the <b>🔐 Gemini Login</b> button to authenticate.
            Select a GCP project with billing enabled from the dropdown.
        </p>

        <h4>Antigravity Proxy (antigravity/)</h4>
        <p>Free access to Claude &amp; Gemini via Google Cloud Code — no API key needed</p>
        <ul>
            <li><b>antigravity/gemini-3-flash</b> - Gemini 3 Flash (fastest)</li>
            <li><b>antigravity/gemini-3.1-pro-low</b> - Gemini 3.1 Pro (low quota)</li>
        </ul>
        <p style="color: #d9534f; padding: 4px; font-size: 11px;">
            <b>⚠️ Warning:</b> This feature uses a proxy to access Google Cloud Code.
            Using it may violate Google's Terms of Service. Use at your own risk.
        </p>
          <p style="color: #17a2b8; padding: 4px; font-size: 11px;">
             <b>ℹ️ Tip:</b> Requires the Antigravity proxy running on localhost:3000.
              Glossarion will auto-update and launch it when Node/npm or Bun is available.
          </p>

        <h4>OpenCode Paid (oc/)</h4>
        <p>Access the full OpenCode model catalog with a subscription API key</p>
        <ul>
            <li><b>oc/gpt-6-luna</b> - GPT-6 Luna</li>
            <li><b>oc/kimi-k3</b> - Kimi K3</li>
            <li><b>oc/deepseek-v4-pro</b> - DeepSeek V4 Pro</li>
            <li><b>oc/qwen3.8-flash</b> - Qwen 3.8 Flash</li>
        </ul>
        <p style="color: #38bdf8; padding: 4px; font-size: 11px;">
            <b>ℹ️ Tip:</b> Set <b>OPENCODE_API_KEY</b> in the multi API key manager.
            The catalog is auto-polled from OpenCode's Go endpoint.
        </p>

        <h4>OpenCode Free (ocz/)</h4>
        <p>Free-tier models — requires the genuine OpenCode desktop app</p>
        <ul>
            <li><b>ocz/deepseek-v4-flash-free</b> - DeepSeek V4 Flash (free)</li>
            <li><b>ocz/mimo-v2.6-flash-free</b> - MiMo V2.6 Flash (free)</li>
            <li><b>ocz/nemotron-3-ultra-free</b> - Nemotron 3 Ultra (free)</li>
        </ul>
        <p style="color: #f59e0b; padding: 4px; font-size: 11px;">
            <b>⚠️ Note:</b> Free-tier models can only be used from the official OpenCode app.
            For third-party access, use <code>oc/</code> with an API key instead.
        </p>

        <h4>Zhipu AI International (za/)</h4>
        <p>Route to the GLM international endpoint (https://api.z.ai/api/paas/v4) instead of the Chinese endpoint</p>
        <ul>
            <li><b>za/glm-4-plus</b> - GLM-4 Plus via international endpoint</li>
            <li><b>za/glm-4</b> - GLM-4 via international endpoint</li>
        </ul>
        <p style="color: #17a2b8; padding: 4px; font-size: 11px;">
            <b>&#x2139;&#xfe0f; Tip:</b> Without the za/ prefix, GLM models route to the Chinese endpoint.
            Use za/ to access the international API. Requires a Zhipu API key.
        </p>

        <h4>NVIDIA (nd/ and authnd/)</h4>
        <p>Access models through NVIDIA Integrate API with <code>nd/</code>, or through NVIDIA Build browser-backed routing with <code>authnd/</code>.</p>
        <ul>
            <li><b>nd/meta/llama-4-maverick-17b-128e-instruct</b></li>
            <li><b>nd/deepseek-ai/deep-r1</b></li>
            <li><b>authnd/deepseek-ai/deepseek-v4-flash</b></li>
            <li><b>authnd/openai/gpt-oss-120b</b></li>
        </ul>

        <h4>Custom Prefix Routes</h4>
        <p>User-defined prefixes can route models to custom OpenAI-compatible endpoints from Model Manager.</p>
        
        <p style="margin-top: 15px;"><i>Note: Each provider may have different pricing, rate limits, and model availability.</i></p>
        """


def provider_info_html() -> str:
    """The desktop \"Model Provider Information\" rich text (API provider shortcuts per prefix)."""
    return PROVIDER_INFO_HTML

