# ocr_manager.py
"""
OCR Manager for handling multiple OCR providers
Handles installation, model downloading, and OCR processing
Updated with HuggingFace donut model and proper bubble detection integration
"""
import os
import sys
import cv2
import json
import subprocess
import threading
import traceback
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
from dataclasses import dataclass
from PIL import Image
import logging
import time
import random
import base64
import io
import requests

# Lazy import flags - don't import torch dependencies at module level
# This prevents PyInstaller from loading torch DLLs before proper initialization
HAS_GPTQ = None
HAS_OPTIMUM = None
HAS_ACCELERATE = None

def _check_accelerate():
    """Lazy check for accelerate availability"""
    global HAS_ACCELERATE
    if HAS_ACCELERATE is None:
        try:
            import accelerate
            HAS_ACCELERATE = True
        except ImportError:
            HAS_ACCELERATE = False
    return HAS_ACCELERATE

def _check_gptq():
    """Lazy check for GPTQ availability"""
    global HAS_GPTQ
    if HAS_GPTQ is None:
        try:
            import gptqmodel
            HAS_GPTQ = True
        except ImportError:
            try:
                import auto_gptq
                HAS_GPTQ = True
            except ImportError:
                HAS_GPTQ = False
    return HAS_GPTQ

def _check_optimum():
    """Lazy check for optimum availability"""
    global HAS_OPTIMUM
    if HAS_OPTIMUM is None:
        try:
            import optimum
            HAS_OPTIMUM = True
        except ImportError:
            HAS_OPTIMUM = False
    return HAS_OPTIMUM

logger = logging.getLogger(__name__)

@dataclass
class OCRResult:
    """Unified OCR result format with built-in sanitization to prevent data corruption."""
    text: str
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    vertices: Optional[List[Tuple[int, int]]] = None

    def __post_init__(self):
        """
        This special method is called automatically after the object is created.
        It acts as a final safeguard to ensure the 'text' attribute is ALWAYS a clean string.
        """
        # --- THIS IS THE DEFINITIVE FIX ---
        # If the text we received is a tuple, we extract the first element.
        # This makes it impossible for a tuple to exist in a finished object.
        if isinstance(self.text, tuple):
            # Log that we are fixing a critical data error.
            print(f"CRITICAL WARNING: Corrupted tuple detected in OCRResult. Sanitizing '{self.text}' to '{self.text[0]}'.")
            self.text = self.text[0]
        
        # Ensure the final result is always a stripped string.
        self.text = str(self.text).strip()
    
class OCRProvider:
    """Base class for OCR providers"""
    
    def __init__(self, log_callback=None):
        # Set thread limits early if environment indicates single-threaded mode
        try:
            if os.environ.get('OMP_NUM_THREADS') == '1':
                # Already in single-threaded mode, ensure it's applied to this process
                try:
                    import sys
                    if 'torch' in sys.modules:
                        import torch
                        torch.set_num_threads(1)
                except (ImportError, RuntimeError, AttributeError):
                    pass
                try:
                    import cv2
                    cv2.setNumThreads(1)
                except (ImportError, AttributeError):
                    pass
        except Exception:
            pass
        
        self.log_callback = log_callback
        self.is_installed = False
        self.is_loaded = False
        self.model = None
        self.stop_flag = None
        self._stopped = False
        self.last_error = None
        
    def _log(self, message: str, level: str = "info"):
        """Forward OCR messages even when cancellation is pending."""
        if self.log_callback:
            self.log_callback(message, level)
        else:
            try:
                print(f"[{level.upper()}] {message}")
            except UnicodeEncodeError:
                encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
                safe_message = str(message).encode(encoding, errors='replace').decode(encoding, errors='replace')
                print(f"[{level.upper()}] {safe_message}")
    
    def set_stop_flag(self, stop_flag):
        """Set the stop flag for checking interruptions"""
        self.stop_flag = stop_flag
        self._stopped = False
    
    def _check_stop(self) -> bool:
        """Check if stop has been requested"""
        if self._stopped:
            return True
        if self.stop_flag and self.stop_flag.is_set():
            self._stopped = True
            return True
        # Check global manga translator cancellation
        try:
            from manga_translator import MangaTranslator
            if MangaTranslator.is_globally_cancelled():
                self._stopped = True
                return True
        except Exception:
            pass
        return False
    
    def reset_stop_flags(self):
        """Reset stop flags when starting new processing"""
        self._stopped = False
    
    def check_installation(self) -> bool:
        """Check if provider is installed"""
        raise NotImplementedError
    
    def install(self, progress_callback=None) -> bool:
        """Install the provider"""
        raise NotImplementedError
    
    def load_model(self, **kwargs) -> bool:
        """Load the OCR model"""
        raise NotImplementedError
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text in image"""
        raise NotImplementedError

class CustomAPIProvider(OCRProvider):
    """Custom API OCR provider that uses existing GUI variables"""
    
    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        
        # Use EXISTING environment variables from TranslatorGUI
        self.api_url = os.environ.get('OPENAI_CUSTOM_BASE_URL', '')
        self.api_key = os.environ.get('API_KEY', '') or os.environ.get('OPENAI_API_KEY', '')
        self.model_name = os.environ.get('MODEL', 'gpt-4o-mini')
        
        # OCR prompt - use system prompt or a dedicated OCR prompt variable
        self.ocr_prompt = os.environ.get('OCR_SYSTEM_PROMPT', 
            os.environ.get('SYSTEM_PROMPT', 
            "YOU ARE A TEXT EXTRACTION MACHINE. EXTRACT EXACTLY WHAT YOU SEE.\n\n"
            "The image was selected by an automatic text detector. Detection can be wrong, so verify the image itself.\n\n"
            "ABSOLUTE RULES:\n"
            "1. OUTPUT ONLY THE VISIBLE TEXT/SYMBOLS - NOTHING ELSE\n"
            "2. NEVER TRANSLATE OR MODIFY\n"
            "3. NEVER EXPLAIN, DESCRIBE, OR COMMENT\n"
            "4. NEVER SAY \"I can't\" or \"I cannot\" or \"no text\" or \"blank image\"\n"
            "5. IF YOU SEE DOTS, OUTPUT THE DOTS: .\n"
            "6. IF YOU SEE PUNCTUATION, OUTPUT THE PUNCTUATION\n"
            "7. IF YOU SEE A SINGLE CHARACTER, OUTPUT THAT CHARACTER\n"
            "8. IF THERE ARE NO VISIBLE / illegible CHARACTERS, PUNCTUATION, OR SYMBOLS TO TRANSCRIBE, OUTPUT EXACTLY [AI RESPONSE UNAVAILABLE]\n\n"
            "LANGUAGE PRESERVATION:\n"
            "- Korean text → Output in Korean\n"
            "- Japanese text → Output in Japanese\n"
            "- Chinese text → Output in Chinese\n"
            "- English text → Output in English\n"
            "- CJK quotation marks (「」『』【】《》〈〉) → Preserve exactly as shown\n\n"
            "FORMATTING:\n"
            "- OUTPUT ALL TEXT ON A SINGLE LINE WITH NO LINE BREAKS\n"
            "- NEVER use \\n or line breaks in your output\n\n"
            "FORBIDDEN RESPONSES:\n"
            "- \"I can see this appears to be...\"\n"
            "- \"I cannot make out any clear text...\"\n"
            "- \"This appears to be blank...\"\n"
            "- \"If there is text present...\"\n"
            "- ANY explanatory text\n\n"
            "YOUR ONLY OUTPUT: The exact visible text. Nothing more. Nothing less.\n"
            "If image has a dot → Output: .\n"
            "If image has two dots → Output: . .\n"
            "If image has text → Output: [that text]\n"
            "If image has no visible / illegible text or symbols → Output: [AI RESPONSE UNAVAILABLE]"
            ))
        
        # Use existing temperature and token settings  
        self.temperature = float(os.environ.get('TRANSLATION_TEMPERATURE', '0.01'))
        # NOTE: max_tokens is NOT cached here - it's read fresh from environment in detect_text()
        # to ensure we always get the latest value from the GUI
        
        # Image settings from existing compression variables
        self.image_format = 'jpeg' if os.environ.get('IMAGE_COMPRESSION_FORMAT', 'auto') != 'png' else 'png'
        self.image_quality = int(os.environ.get('JPEG_QUALITY', '100'))
        
        # Simple defaults
        self.api_format = 'openai'  # Most custom endpoints are OpenAI-compatible
        self.timeout = int(os.environ.get('CHUNK_TIMEOUT', '30'))
        self.api_headers = {}  # Additional custom headers
        
        # Retry configuration for Custom API OCR calls
        self.max_retries = int(os.environ.get('CUSTOM_OCR_MAX_RETRIES', '3'))
        self.retry_initial_delay = float(os.environ.get('CUSTOM_OCR_RETRY_INITIAL_DELAY', '0.8'))
        self.retry_backoff = float(os.environ.get('CUSTOM_OCR_RETRY_BACKOFF', '1.8'))
        self.retry_jitter = float(os.environ.get('CUSTOM_OCR_RETRY_JITTER', '0.4'))
        self.retry_on_empty = os.environ.get('CUSTOM_OCR_RETRY_ON_EMPTY', '1') == '1'

    def _get_vision_key_seed(self, unified_client_cls=None) -> Optional[Dict[str, Any]]:
        """Return an enabled Vision-key entry to seed manga OCR clients.

        The real request still uses UnifiedClient's context-specific Vision pool
        rotation. This seed only prevents the OCR provider from initializing the
        main GUI model before the manga_ocr override has a chance to run.
        """
        use_vision_keys = (
            os.environ.get('USE_VISION_KEYS', '0') == '1'
            or os.environ.get('USE_QA_SCAN_KEYS', '0') == '1'
        )
        if not use_vision_keys:
            return None

        try:
            pool = getattr(unified_client_cls, '_qa_scan_key_pool', None) if unified_client_cls else None
            for key_entry in list(getattr(pool, 'keys', []) or []):
                if not getattr(key_entry, 'enabled', True):
                    continue
                return {
                    'api_key': getattr(key_entry, 'api_key', '') or '',
                    'model': getattr(key_entry, 'model', '') or '',
                    'use_individual_endpoint': bool(getattr(key_entry, 'use_individual_endpoint', False)),
                    'azure_endpoint': getattr(key_entry, 'azure_endpoint', '') or '',
                }
        except Exception:
            pass

        for env_name in ('VISION_API_KEYS', 'QA_SCAN_API_KEYS'):
            raw_keys = os.environ.get(env_name, '')
            if not raw_keys or raw_keys in ('[]', 'null', 'None'):
                continue
            try:
                keys_list = json.loads(raw_keys)
            except Exception:
                continue
            for key_data in keys_list:
                if not isinstance(key_data, dict) or not key_data.get('enabled', True):
                    continue
                return key_data
        return None

    def _uses_nanogpt_model(self) -> bool:
        for value in (
            getattr(getattr(self, 'client', None), 'model', None),
            getattr(self, 'model_name', None),
            os.environ.get('MODEL', ''),
        ):
            if str(value or '').strip().lower().startswith('nan/'):
                return True
        return False

    def _uses_local_individual_endpoint_seed(self) -> bool:
        seed = getattr(self, '_request_vision_seed', None) or {}
        try:
            if not bool(seed.get('use_individual_endpoint')):
                return False
            endpoint = str(seed.get('azure_endpoint') or '').strip().lower()
            return endpoint.startswith('http://localhost') or endpoint.startswith('http://127.0.0.1')
        except Exception:
            return False

    def _get_request_image_format(self) -> str:
        manga_ocr_context = str(getattr(self, 'request_context', '') or '').strip().lower() == 'manga_ocr'
        manga_quality_enabled = manga_ocr_context and os.environ.get('MANGA_IMAGE_REQUEST_QUALITY_ENABLED', '0') == '1'
        local_individual_endpoint = self._uses_local_individual_endpoint_seed()
        if self._uses_nanogpt_model() and manga_quality_enabled:
            return 'jpeg' if local_individual_endpoint else 'webp'
        fmt = str(
            os.environ.get('MANGA_IMAGE_REQUEST_FORMAT' if manga_quality_enabled else 'IMAGE_COMPRESSION_FORMAT', 'auto')
            or 'auto'
        ).strip().lower()
        if local_individual_endpoint and fmt == 'webp':
            return 'jpeg'
        if fmt == 'png':
            return 'png'
        if fmt == 'webp':
            return 'webp'
        return 'jpeg'

    def _get_request_jpeg_quality(self) -> int:
        manga_ocr_context = str(getattr(self, 'request_context', '') or '').strip().lower() == 'manga_ocr'
        key = 'MANGA_IMAGE_REQUEST_JPEG_QUALITY' if manga_ocr_context and os.environ.get('MANGA_IMAGE_REQUEST_QUALITY_ENABLED', '0') == '1' else 'JPEG_QUALITY'
        try:
            return max(1, min(95, int(os.environ.get(key, self.image_quality) or self.image_quality)))
        except Exception:
            return max(1, min(95, int(getattr(self, 'image_quality', 85) or 85)))

    def _get_request_webp_quality(self) -> int:
        manga_ocr_context = str(getattr(self, 'request_context', '') or '').strip().lower() == 'manga_ocr'
        key = 'MANGA_IMAGE_REQUEST_WEBP_QUALITY' if manga_ocr_context and os.environ.get('MANGA_IMAGE_REQUEST_QUALITY_ENABLED', '0') == '1' else 'WEBP_QUALITY'
        try:
            return max(1, min(100, int(os.environ.get(key, os.environ.get('JPEG_QUALITY', '85')) or '85')))
        except Exception:
            return 85
        
    def check_installation(self) -> bool:
        """Always installed - uses UnifiedClient"""
        self.is_installed = True
        return True
    
    def install(self, progress_callback=None) -> bool:
        """No installation needed for API-based provider"""
        return self.check_installation()
    
    def load_model(self, **kwargs) -> bool:
        """Initialize UnifiedClient with current settings"""
        try:
            from unified_api_client import UnifiedClient
            context = str(kwargs.get('context') or '').strip().lower()
            vision_seed = self._get_vision_key_seed(UnifiedClient) if context == 'manga_ocr' else None
            self.request_context = context
            self._request_vision_seed = vision_seed
            
            # Support passing API key from GUI if available
            if vision_seed is not None:
                api_key = vision_seed.get('api_key', '') or ''
            elif 'api_key' in kwargs:
                api_key = kwargs['api_key']
            else:
                api_key = os.environ.get('API_KEY', '') or os.environ.get('OPENAI_API_KEY', '')
            
            if vision_seed is not None and vision_seed.get('model'):
                model = vision_seed.get('model')
            elif 'model' in kwargs:
                model = kwargs['model']
            else:
                model = os.environ.get('MODEL', 'gpt-4o-mini')
            
            keyless_individual_seed = False
            if vision_seed is not None:
                try:
                    endpoint = str(vision_seed.get('azure_endpoint') or '').strip()
                    keyless_individual_seed = (
                        bool(vision_seed.get('use_individual_endpoint'))
                        and bool(endpoint)
                    )
                except Exception:
                    keyless_individual_seed = False

            # Check if model uses own auth (no API key needed) — delegate to UnifiedClient
            if not UnifiedClient._model_needs_api_key(model):
                if not api_key:
                    api_key = 'own-auth'  # placeholder — actual auth handled by provider/local endpoint
            elif keyless_individual_seed and not api_key:
                api_key = 'dummy-key-for-individual-endpoint'
            elif not api_key:
                api_key = 'dummy-key-for-custom-api-ocr'
        
            # Create UnifiedClient just like translations do
            self.client = UnifiedClient(model=model, api_key=api_key)
            if context:
                self.client.context = context
            
            #self._log(f"✅ Using {model} for OCR via UnifiedClient")
            self.is_loaded = True
            return True
            
        except Exception as e:
            self._log(f"❌ Failed to initialize UnifiedClient: {str(e)}", "error")
            return False
    
    def _test_connection(self) -> bool:
        """Test API connection with a simple request"""
        try:
            # Create a small test image
            test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
            cv2.putText(test_image, "TEST", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            # Encode image
            image_base64 = self._encode_image(test_image)
            
            # Prepare test request based on API format
            if self.api_format == 'openai':
                test_payload = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What text do you see?"},
                                {"type": "image_url", "image_url": {"url": f"data:image/{self.image_format};base64,{image_base64}"}}
                            ]
                        }
                    ],
                    "max_tokens": 50
                }
            else:
                # For other formats, just try a basic health check
                return True
            
            headers = self._prepare_headers()
            response = requests.post(
                self.api_url,
                headers=headers,
                json=test_payload,
                timeout=10
            )
            
            return response.status_code == 200
            
        except Exception:
            return False
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode numpy array to base64 string"""
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb)
        
        # Save to bytes buffer
        buffer = io.BytesIO()
        image_format = self._get_request_image_format()
        if image_format == 'png':
            pil_image.save(buffer, format='PNG')
        elif image_format == 'webp':
            quality = self._get_request_webp_quality()
            pil_image.save(buffer, format='WEBP', quality=quality, method=6)
        else:
            pil_image.save(buffer, format='JPEG', quality=self._get_request_jpeg_quality())
        
        # Encode to base64
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        
        return image_base64
    
    def _prepare_headers(self) -> dict:
        """Prepare request headers"""
        headers = {
            "Content-Type": "application/json"
        }
        
        # Add API key if configured
        if self.api_key:
            if self.api_format == 'anthropic':
                headers["x-api-key"] = self.api_key
            else:
                headers["Authorization"] = f"Bearer {self.api_key}"
        
        # Add any custom headers
        headers.update(self.api_headers)
        
        return headers

    def _apply_manga_ocr_thinking_override(self) -> Optional[Dict[str, Optional[str]]]:
        """Temporarily match the QA scanner's skip-thinking override for manga OCR."""
        if str(os.environ.get('MANGA_OCR_DISABLE_THINKING', '1')).strip().lower() not in ('1', 'true', 'yes', 'on'):
            return None
        if os.environ.get('MANGA_OCR_THINKING_OVERRIDE_ACTIVE') == '1':
            return None

        keys = (
            'ENABLE_ANTHROPIC_THINKING',
            'ENABLE_GEMINI_THINKING',
            'ENABLE_DEEPSEEK_THINKING',
            'GEMINI_THINKING_LEVEL',
            'THINKING_BUDGET',
        )
        original = {key: os.environ.get(key) for key in keys}
        os.environ['ENABLE_ANTHROPIC_THINKING'] = '0'
        os.environ['ENABLE_GEMINI_THINKING'] = '0'
        os.environ['ENABLE_DEEPSEEK_THINKING'] = '0'
        os.environ['GEMINI_THINKING_LEVEL'] = 'minimal'
        os.environ.pop('THINKING_BUDGET', None)
        return original

    def _restore_thinking_override(self, original: Optional[Dict[str, Optional[str]]]) -> None:
        if original is None:
            return
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    
    def _prepare_request_payload(self, image_base64: str) -> dict:
        """Prepare request payload based on API format"""
        image_format = self._get_request_image_format()
        if self.api_format == 'openai':
            return {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.ocr_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/{image_format};base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature
            }
        
        elif self.api_format == 'anthropic':
            return {
                "model": self.model_name,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": self.ocr_prompt
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": f"image/{image_format}",
                                    "data": image_base64
                                }
                            }
                        ]
                    }
                ]
            }
        
        else:
            # Custom format - use environment variable for template
            template = os.environ.get('CUSTOM_OCR_REQUEST_TEMPLATE', '{}')
            payload = json.loads(template)
            
            # Replace placeholders
            payload_str = json.dumps(payload)
            payload_str = payload_str.replace('{{IMAGE_BASE64}}', image_base64)
            payload_str = payload_str.replace('{{PROMPT}}', self.ocr_prompt)
            payload_str = payload_str.replace('{{MODEL}}', self.model_name)
            payload_str = payload_str.replace('{{MAX_TOKENS}}', str(self.max_tokens))
            payload_str = payload_str.replace('{{TEMPERATURE}}', str(self.temperature))
            
            return json.loads(payload_str)
    
    def _extract_text_from_response(self, response_data: dict) -> str:
        """Extract text from API response based on format"""
        try:
            if self.api_format == 'openai':
                # OpenAI format: response.choices[0].message.content
                return response_data.get('choices', [{}])[0].get('message', {}).get('content', '')
            
            elif self.api_format == 'anthropic':
                # Anthropic format: response.content[0].text
                content = response_data.get('content', [])
                if content and isinstance(content, list):
                    return content[0].get('text', '')
                return ''
            
            else:
                # Custom format - use environment variable for path
                response_path = os.environ.get('CUSTOM_OCR_RESPONSE_PATH', 'text')
                
                # Navigate through the response using the path
                result = response_data
                for key in response_path.split('.'):
                    if isinstance(result, dict):
                        result = result.get(key, '')
                    elif isinstance(result, list) and key.isdigit():
                        idx = int(key)
                        result = result[idx] if idx < len(result) else ''
                    else:
                        result = ''
                        break
                
                return str(result)
                
        except Exception as e:
            self._log(f"Failed to extract text from response: {e}", "error")
            return ''
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Process image using UnifiedClient.send_image()"""
        results = []
        
        try:
            # CRITICAL: Reload OCR prompt from environment before each detection
            # This ensures we use the latest prompt set by manga_integration.py
            self.ocr_prompt = os.environ.get('OCR_SYSTEM_PROMPT', self.ocr_prompt)
            
            # Get fresh max_tokens from environment - GUI will have set this
            max_tokens = int(os.environ.get('MAX_OUTPUT_TOKENS', '8192'))
            if not self.is_loaded:
                if not self.load_model():
                    return results
            
            import cv2
            from PIL import Image
            import base64
            import io
            
            # Validate and resize image if too small (consistent with Google/Azure logic)
            h, w = image.shape[:2]
            MIN_SIZE = 50  # Minimum dimension for good OCR quality
            MIN_AREA = 2500  # Minimum area (50x50)
            
            # Skip completely invalid/corrupted images (0 or negative dimensions)
            if h <= 0 or w <= 0:
                self._log(f"⚠️ Invalid image dimensions ({w}x{h}px), skipping", "warning")
                return results
            
            if h < MIN_SIZE or w < MIN_SIZE or h * w < MIN_AREA:
                # Image too small - resize it
                scale_w = MIN_SIZE / w if w < MIN_SIZE else 1.0
                scale_h = MIN_SIZE / h if h < MIN_SIZE else 1.0
                scale = max(scale_w, scale_h)
                
                if scale > 1.0:
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                    self._log(f"🔍 Image resized from {w}x{h}px to {new_w}x{new_h}px for Custom API OCR", "debug")
                    h, w = new_h, new_w
            
            # Convert numpy array to PIL Image
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            
            # Convert PIL Image to base64 string
            buffer = io.BytesIO()
            
            image_format = self._get_request_image_format()
            if image_format == 'png':
                pil_image.save(buffer, format='PNG')
            elif image_format == 'webp':
                quality = self._get_request_webp_quality()
                pil_image.save(buffer, format='WEBP', quality=quality, method=6)
            else:
                pil_image.save(buffer, format='JPEG', quality=self._get_request_jpeg_quality())
            
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            
            # For OpenAI vision models, we need BOTH:
            # 1. System prompt with instructions
            # 2. User message that includes the image
            messages = [
                {
                    "role": "system",
                    "content": self.ocr_prompt  # The OCR instruction as system prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Image:"  # Minimal text, just to have something
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{image_format};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ]
            
            # Now send this properly formatted message
            # The UnifiedClient should handle this correctly
            # But we're NOT using send_image, we're using regular send

            # Retry-aware call
            from unified_api_client import UnifiedClient, UnifiedClientError  # local import to avoid hard dependency at module import time
            max_attempts = max(1, self.max_retries)
            attempt = 0
            last_error = None

            # Common refusal/error phrases that indicate a non-OCR response (expanded list)
            refusal_phrases = [
                "I can't extract", "I cannot extract",
                "I'm sorry", "I am sorry",
                "I'm unable", "I am unable",
                "I'm afraid I cannot help with that",
                "designed to ensure appropriate use",
                "cannot process images",
                "I can't help with that",
                "cannot view images",
                "no text in the image",
                "I can see this appears",
                "I cannot make out",
                "appears to be blank",
                "appears to be a mostly blank",
                "mostly blank or white image",
                "If there is text present",
                "too small, faint, or unclear",
                "cannot accurately extract",
                "may be too",
                "However, I cannot",
                "I don't see any",
                "no clear text",
                "no visible text",
                "does not contain",
                "doesn't contain",
                "I do not see"
            ]

            while attempt < max_attempts:
                # Check for stop before each attempt
                if self._check_stop():
                    self._log("⏹️ OCR processing stopped by user", "warning")
                    return results
                
                try:
                    original_thinking_env = self._apply_manga_ocr_thinking_override()
                    try:
                        response = self.client.send(
                            messages=messages,
                            temperature=self.temperature,
                            max_tokens=max_tokens,
                            context='manga_ocr'
                        )
                    finally:
                        self._restore_thinking_override(original_thinking_env)

                    # Extract content from response object
                    content, finish_reason = response

                    # Validate content
                    has_content = bool(content and str(content).strip())
                    if (has_content
                            and str(content).strip().upper() == '[AI RESPONSE UNAVAILABLE]'
                            and not UnifiedClient._is_failed_finish_reason(finish_reason)):
                        self._log("No text in detector-selected image; skipping OCR result")
                        break
                    refused = False
                    if has_content:
                        # Filter out explicit failure markers
                        if UnifiedClient._is_failed_finish_reason(finish_reason) or UnifiedClient._is_api_error_placeholder(content):
                            refused = True
                        elif "[" in content and "FAILED]" in content:
                            refused = True
                        elif any(phrase.lower() in content.lower() for phrase in refusal_phrases):
                            refused = True

                    # Decide success or retry
                    if has_content and not refused:
                        text = str(content).strip()
                        results.append(OCRResult(
                            text=text,
                            bbox=(0, 0, w, h),
                            confidence=kwargs.get('confidence', 0.85),
                            vertices=[(0, 0), (w, 0), (w, h), (0, h)]
                        ))
                        self._log(f"✅ Detected: {text[:50]}...")
                        break  # success
                    else:
                        reason = "empty result" if not has_content else "refusal/non-OCR response"
                        last_error = f"{reason} (finish_reason: {finish_reason})"
                        # Check if we should retry on empty or refusal
                        should_retry = (not has_content and self.retry_on_empty) or refused
                        attempt += 1
                        if attempt >= max_attempts or not should_retry:
                            # No more retries or shouldn't retry
                            if not has_content:
                                self._log(f"⚠️ No text detected (finish_reason: {finish_reason})")
                            else:
                                self._log(f"❌ Model returned non-OCR response: {str(content)[:120]}", "warning")
                            break
                        # Backoff before retrying
                        delay = self.retry_initial_delay * (self.retry_backoff ** (attempt - 1)) + random.uniform(0, self.retry_jitter)
                        self._log(f"🔄 Retry {attempt}/{max_attempts - 1} after {delay:.1f}s due to {reason}...", "warning")
                        time.sleep(delay)
                        time.sleep(0.1)  # Brief pause for stability
                        self._log("💤 OCR retry pausing briefly for stability", "debug")
                        continue

                except UnifiedClientError as ue:
                    msg = str(ue)
                    last_error = msg
                    # Do not retry on explicit user cancellation
                    if 'cancelled' in msg.lower() or 'stopped by user' in msg.lower():
                        self._log(f"❌ OCR cancelled: {msg}", "error")
                        break
                    attempt += 1
                    if attempt >= max_attempts:
                        self._log(f"❌ OCR failed after {attempt} attempts: {msg}", "error")
                        break
                    delay = self.retry_initial_delay * (self.retry_backoff ** (attempt - 1)) + random.uniform(0, self.retry_jitter)
                    self._log(f"🔄 API error, retry {attempt}/{max_attempts - 1} after {delay:.1f}s: {msg}", "warning")
                    time.sleep(delay)
                    time.sleep(0.1)  # Brief pause for stability
                    self._log("💤 OCR API error retry pausing briefly for stability", "debug")
                    continue
                except Exception as e_inner:
                    last_error = str(e_inner)
                    attempt += 1
                    if attempt >= max_attempts:
                        self._log(f"❌ OCR exception after {attempt} attempts: {last_error}", "error")
                        break
                    delay = self.retry_initial_delay * (self.retry_backoff ** (attempt - 1)) + random.uniform(0, self.retry_jitter)
                    self._log(f"🔄 Exception, retry {attempt}/{max_attempts - 1} after {delay:.1f}s: {last_error}", "warning")
                    time.sleep(delay)
                    time.sleep(0.1)  # Brief pause for stability
                    self._log("💤 OCR exception retry pausing briefly for stability", "debug")
                    continue
        
        except Exception as e:
            self._log(f"❌ Error: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
        
        return results

class MangaOCRProvider(OCRProvider):
    """Manga OCR provider using HuggingFace model directly"""
    
    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        self.processor = None
        self.model = None
        self.tokenizer = None
        
    def check_installation(self) -> bool:
        """Check if transformers is installed"""
        try:
            import transformers
            import torch
            self.is_installed = True
            return True
        except ImportError:
            return False 
    
    def install(self, progress_callback=None) -> bool:
        """Install transformers and torch"""
        pass
    
    def _is_valid_local_model_dir(self, path: str) -> bool:
        """Check that a local HF model directory has required files."""
        try:
            if not path or not os.path.isdir(path):
                return False
            incomplete_suffixes = ('.part', '.incomplete', '.tmp')
            for dirpath, _, filenames in os.walk(path):
                for filename in filenames:
                    lower_name = filename.lower()
                    if lower_name.endswith(incomplete_suffixes):
                        self._log(f"   Local manga-ocr model has incomplete download file: {filename}", "warning")
                        return False
            needed_any_weights = any(
                os.path.exists(os.path.join(path, name)) and os.path.getsize(os.path.join(path, name)) > 0
                for name in (
                    'pytorch_model.bin',
                    'model.safetensors'
                )
            )
            has_config = os.path.exists(os.path.join(path, 'config.json'))
            has_processor = (
                os.path.exists(os.path.join(path, 'preprocessor_config.json')) or
                os.path.exists(os.path.join(path, 'processor_config.json'))
            )
            has_tokenizer = (
                os.path.exists(os.path.join(path, 'tokenizer.json')) or
                (
                    os.path.exists(os.path.join(path, 'tokenizer_config.json')) and
                    os.path.exists(os.path.join(path, 'vocab.txt')) and
                    os.path.getsize(os.path.join(path, 'vocab.txt')) > 0
                )
            )
            return has_config and needed_any_weights and has_processor and has_tokenizer
        except Exception:
            return False

    def _get_persistent_model_dir(self) -> str:
        """Return an exe-safe persistent model directory for manga-ocr."""
        if getattr(sys, 'frozen', False):
            app_data_root = (
                os.environ.get('LOCALAPPDATA')
                or os.environ.get('APPDATA')
                or os.path.expanduser('~')
            )
            return os.path.join(app_data_root, 'Glossarion', 'models', 'manga-ocr-base')
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        return os.path.join(root_dir, 'models', 'manga-ocr-base')

    def _load_tokenizer(self, source: str, local_flag: bool):
        """Load manga-ocr tokenizer with an exe-safe local vocab fallback."""
        vocab_file = os.path.join(source, 'vocab.txt') if os.path.isdir(source) else None
        if vocab_file and os.path.exists(vocab_file) and os.path.getsize(vocab_file) > 0:
            self._log(f"   Loading tokenizer from local vocab.txt ({os.path.getsize(vocab_file)} bytes)")
            try:
                from transformers.models.bert_japanese import BertJapaneseTokenizer
                # The OCR path only decodes model output IDs. Using the basic word
                # tokenizer avoids packaged-exe failures when MeCab/unidic data is
                # unavailable, while preserving the character vocabulary mapping.
                return BertJapaneseTokenizer(
                    vocab_file=vocab_file,
                    do_lower_case=False,
                    word_tokenizer_type='basic',
                    subword_tokenizer_type='character',
                    unk_token='[UNK]',
                    sep_token='[SEP]',
                    pad_token='[PAD]',
                    cls_token='[CLS]',
                    mask_token='[MASK]',
                )
            except Exception as direct_err:
                self._log(f"   Direct local tokenizer load failed: {direct_err}", "warning")

        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(
            source,
            local_files_only=local_flag,
            use_fast=False,
        )
    
    def load_model(self, **kwargs) -> bool:
        """Load the manga-ocr model, preferring a local directory to avoid re-downloading"""
        print("\n>>> MangaOCRProvider.load_model() called")
        self.last_error = None
        try:
            if not self.is_installed and not self.check_installation():
                print("ERROR: Transformers not installed")
                self._log("❌ Transformers not installed", "error")
                return False

            # Always disable progress bars to avoid tqdm issues in some environments
            import os
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

            from transformers import VisionEncoderDecoderModel, AutoImageProcessor
            import torch

            # Prefer a local model directory if present to avoid any Hub access
            candidates = []
            env_local = os.environ.get("MANGA_OCR_LOCAL_DIR")
            if env_local:
                candidates.append(env_local)

            # Project root one level up from this file
            root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            persistent_dir = self._get_persistent_model_dir()
            if persistent_dir not in candidates:
                candidates.append(persistent_dir)
            candidates.append(os.path.join(root_dir, 'models', 'manga-ocr-base'))
            candidates.append(os.path.join(root_dir, 'models', 'kha-white', 'manga-ocr-base'))

            model_source = None
            local_only = False
            # Find a valid local dir
            for cand in candidates:
                if self._is_valid_local_model_dir(cand):
                    model_source = cand
                    local_only = True
                    break

            # If no valid local dir exists, only try the local Hugging Face cache.
            # The GUI Download Model button owns downloads so Load Model cannot freeze
            # the interface by silently pulling a large model from the Hub.
            if not model_source:
                model_source = "kha-white/manga-ocr-base"
                local_only = True
                self._log("Loading manga-ocr model from local Hugging Face cache")
                self._log(f"   Repo: {model_source}")
                self._log("   If this fails, use the manga-ocr Download Model button first.", "warning")
            else:
                # Only set offline when local dir is fully valid
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                self._log("🔥 Loading manga-ocr model from local directory")
                self._log(f"   Local path: {model_source}")

            # Decide target device once; we will move after full CPU load to avoid meta tensors
            use_cuda = torch.cuda.is_available()

            # Try loading components, falling back to Hub if local-only fails
            def _load_components(source: str, local_flag: bool):
                self._log("   Loading tokenizer...")
                tok = self._load_tokenizer(source, local_flag)

                self._log("   Loading image processor...")
                try:
                    from transformers import AutoProcessor
                except Exception:
                    AutoProcessor = None
                try:
                    proc = AutoImageProcessor.from_pretrained(source, local_files_only=local_flag)
                except Exception as e_proc:
                    if AutoProcessor is not None:
                        self._log(f"   ⚠️ AutoImageProcessor failed: {e_proc}. Trying AutoProcessor...", "warning")
                        proc = AutoProcessor.from_pretrained(source, local_files_only=local_flag)
                    else:
                        raise

                self._log("   Loading model...")
                # Prevent meta tensors by forcing full materialization on CPU at load time
                os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
                mdl = VisionEncoderDecoderModel.from_pretrained(
                    source,
                    local_files_only=local_flag,
                    low_cpu_mem_usage=False,
                    device_map=None,
                    torch_dtype=torch.float32  # Use torch_dtype instead of dtype
                )
                return tok, proc, mdl

            try:
                self.tokenizer, self.processor, self.model = _load_components(model_source, local_only)
            except Exception as e_local:
                self.last_error = str(e_local)
                if local_only:
                    if model_source == "kha-white/manga-ocr-base":
                        self._log(f"   Manga-ocr is not available in the local Hugging Face cache: {e_local}", "error")
                        self._log("   Click Download Model, then Load Model again.", "warning")
                        return False
                    self._log(f"   Local manga-ocr model load failed: {e_local}", "error")
                    self._log("   Use Download Model to repair the local model files, then Load Model again.", "warning")
                    return False
                    # Fallback to Hub once if local fails
                    self._log(f"   ⚠️ Local model load failed: {e_local}", "warning")
                    try:
                        if os.environ.get("HF_HUB_OFFLINE") == "1":
                            del os.environ["HF_HUB_OFFLINE"]
                    except Exception:
                        pass
                    model_source = "kha-white/manga-ocr-base"
                    local_only = False
                    self._log("   Retrying from Hugging Face Hub...")
                    self.tokenizer, self.processor, self.model = _load_components(model_source, local_only)
                else:
                    raise

            # Move to CUDA only after full CPU materialization
            target_device = 'cpu'
            if use_cuda:
                try:
                    self.model = self.model.to('cuda')
                    target_device = 'cuda'
                except Exception as move_err:
                    self._log(f"   ⚠️ Could not move model to CUDA: {move_err}", "warning")
                    target_device = 'cpu'

            # Finalize eval mode
            self.model.eval()

            # Sanity-check: ensure no parameter remains on 'meta' device
            try:
                for n, p in self.model.named_parameters():
                    dev = getattr(p, 'device', None)
                    if dev is not None and getattr(dev, 'type', '') == 'meta':
                        raise RuntimeError(f"Parameter {n} is on 'meta' after load")
            except Exception as sanity_err:
                self._log(f"❌ Manga-OCR model load sanity check failed: {sanity_err}", "error")
                return False

            print(f"SUCCESS: Model loaded on {target_device.upper()}")
            self._log(f"   ✅ Model loaded on {target_device.upper()}")
            self.is_loaded = True
            self._log("✅ Manga OCR model ready")
            print(">>> Returning True from load_model()")
            return True

        except Exception as e:
            self.last_error = str(e)
            print(f"\nEXCEPTION in load_model: {e}")
            import traceback
            print(traceback.format_exc())
            self._log(f"❌ Failed to load manga-ocr model: {str(e)}", "error")
            self._log(traceback.format_exc(), "error")
            try:
                if 'local_only' in locals() and local_only:
                    self._log("Hint: Local load failed. Ensure your models/manga-ocr-base contains required files (config.json, preprocessor_config.json, tokenizer.json or tokenizer_config.json, and model weights).", "warning")
            except Exception:
                pass
            return False
    
    def _run_ocr(self, pil_image):
        """Run OCR on a PIL image using the HuggingFace model"""
        import torch
        
        # Process image (keyword arg for broader compatibility across transformers versions)
        inputs = self.processor(images=pil_image, return_tensors="pt")
        pixel_values = inputs["pixel_values"]
        
        # Move to same device as model
        try:
            model_device = next(self.model.parameters()).device
        except StopIteration:
            model_device = torch.device('cpu')
        pixel_values = pixel_values.to(model_device)
        
        # Generate text
        with torch.no_grad():
            generated_ids = self.model.generate(pixel_values)
        
        # Decode
        generated_text = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return generated_text
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """
        Process the image region passed to it.
        This could be a bubble region or the full image.
        """
        results = []
        
        # Check for stop at start
        if self._check_stop():
            self._log("⏹️ Manga-OCR processing stopped by user", "warning")
            return results
        
        try:
            if not self.is_loaded:
                if not self.load_model():
                    return results
            
            import cv2
            from PIL import Image
            
            # Get confidence from kwargs
            confidence = kwargs.get('confidence', 0.7)
            
            # Convert numpy array to PIL
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            h, w = image.shape[:2]
            
            self._log("🔍 Processing region with manga-ocr...")
            
            # Check for stop before inference
            if self._check_stop():
                self._log("⏹️ Manga-OCR inference stopped by user", "warning")
                return results
            
            # Run OCR on the image region
            text = self._run_ocr(pil_image)
            
            if text and text.strip():
                # Return result for this region with its actual bbox
                results.append(OCRResult(
                    text=text.strip(),
                    bbox=(0, 0, w, h),  # Relative to the region passed in
                    confidence=confidence,
                    vertices=[(0, 0), (w, 0), (w, h), (0, h)]
                ))
                self._log(f"✅ Detected text: {text[:50]}...")
            
        except Exception as e:
            self._log(f"❌ Error in manga-ocr: {str(e)}", "error")

        return results

class HayaiOCRProvider(OCRProvider):
    """Hayai OCR v2.5 Nova: reads one bubble / text-region crop (Japanese horizontal and vertical,
    Chinese, Korean, English) on onnxruntime only (hayai_ocr; no PyTorch, so it also runs on
    Glossarion Mobile). Crop-based like manga-ocr: the pipeline feeds it RT-DETR regions.
    The model files come from the manga_models registry and are downloaded on first load."""

    PROVIDER = 'hayai-ocr'
    #: A read the model is less sure of than this (geometric mean token probability) may be
    #: upside down: the crop is read once more turned 180 degrees.
    LOW_CONFIDENCE = 0.5
    #: The turned read replaces the first one only when it is sure and this much surer.
    ROTATED_MARGIN = 0.2

    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        self.model = None

    def check_installation(self) -> bool:
        """onnxruntime + the hayai_ocr module (the model files download on load)."""
        try:
            import onnxruntime  # noqa: F401
            import hayai_ocr  # noqa: F401
            import manga_models  # noqa: F401
        except ImportError:
            return False
        self.is_installed = True
        return True

    def install(self, progress_callback=None) -> bool:
        return self.check_installation()

    def model_specs(self):
        import manga_models
        return manga_models.specs_for_ocr_provider(self.PROVIDER)

    def models_downloaded(self) -> bool:
        try:
            import manga_models
            specs = self.model_specs()
            return bool(specs) and all(manga_models.is_installed(spec) for spec in specs)
        except Exception:
            return False

    def load_model(self, **kwargs) -> bool:
        """Download the missing model files (pinned, resumable, sha256-verified), then open the
        onnxruntime sessions. ``progress_callback(percent, downloaded_mb, total_mb, speed_mb)``."""
        if self.is_loaded and self.model is not None:
            return True
        try:
            import hayai_ocr
            import manga_models

            paths = {}
            for spec in self.model_specs():
                if not manga_models.is_installed(spec):
                    self._log(f"📥 Downloading {spec.title} ({manga_models.format_size(spec.size)})...")
                paths[spec.key] = manga_models.download(
                    spec, cancel=self._check_stop,
                    progress=manga_models.legacy_progress(kwargs.get('progress_callback')))
            self._log("🔄 Loading Hayai OCR (onnxruntime)...")
            self.model = hayai_ocr.shared(paths['hayai_ocr_vision'], paths['hayai_ocr_decoder'],
                                          paths['hayai_ocr_tokenizer'])
            self.is_loaded = True
            self._log("✅ Hayai OCR loaded")
            return True
        except Exception as e:
            self.last_error = str(e)
            self._log(f"❌ Failed to load Hayai OCR: {str(e)}", "error")
            return False

    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """The text of the region passed in (a bubble crop, or the whole image), one result."""
        results = []
        if self._check_stop():
            self._log("⏹️ Hayai OCR processing stopped by user", "warning")
            return results
        try:
            if not self.is_loaded or self.model is None:
                if not self.load_model():
                    return results
            if image is None or image.size == 0:
                return results
            if image.ndim == 2:
                rgb = np.stack([image] * 3, axis=-1)
            else:
                rgb = image[:, :, 2::-1] if image.shape[2] >= 3 else np.repeat(image[:, :, :1], 3, axis=2)
            h, w = image.shape[:2]
            rgb = np.ascontiguousarray(rgb)
            scored = getattr(self.model, 'recognize_scored', None)
            if callable(scored):
                text, confidence = scored(rgb, stop=self._check_stop)
                if confidence < self.LOW_CONFIDENCE and not self._check_stop():
                    # Upside-down text (a fallen sign, a flipped bubble) reads as noise: one
                    # read of the crop turned 180 degrees, kept only when it is clearly surer
                    turned, turned_confidence = scored(np.ascontiguousarray(rgb[::-1, ::-1]),
                                                       stop=self._check_stop)
                    if (turned and turned_confidence >= self.LOW_CONFIDENCE
                            and turned_confidence >= confidence + self.ROTATED_MARGIN):
                        self._log(f"🔄 Read the region upside down ({confidence:.2f} -> "
                                  f"{turned_confidence:.2f}): {turned[:50]}")
                        text, confidence = turned, turned_confidence
            else:  # an engine without scores (tests): the caller's confidence as before
                text = self.model.recognize(rgb, stop=self._check_stop)
                confidence, scored = kwargs.get('confidence', 0.7), None
            if text:
                result = OCRResult(
                    text=text,
                    bbox=(0, 0, w, h),
                    confidence=float(confidence),
                    vertices=[(0, 0), (w, 0), (w, h), (0, h)]
                )
                # The confidence is the model's own score, not the caller's threshold
                result.confidence_scored = callable(scored)
                results.append(result)
                self._log(f"✅ Detected text: {text[:50]}...")
        except Exception as e:
            self._log(f"❌ Error in Hayai OCR: {str(e)}", "error")
        return results

class Qwen2VL(OCRProvider):
    """OCR using Qwen2-VL - Vision Language Model that can read Korean text"""
    
    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        self.processor = None
        self.model = None
        self.tokenizer = None
        self.model_id = None
        self.qwen2vl_model_size = '1'  # Default to 2B
        # Get OCR prompt from environment or use default (UPDATED: Improved prompt)
        self.ocr_prompt = os.environ.get('OCR_SYSTEM_PROMPT', 
            "YOU ARE A TEXT EXTRACTION MACHINE. EXTRACT EXACTLY WHAT YOU SEE.\n\n"
            "The image was selected by an automatic text detector. Detection can be wrong, so verify the image itself.\n\n"
            "ABSOLUTE RULES:\n"
            "1. OUTPUT ONLY THE VISIBLE TEXT/SYMBOLS - NOTHING ELSE\n"
            "2. NEVER TRANSLATE OR MODIFY\n"
            "3. NEVER EXPLAIN, DESCRIBE, OR COMMENT\n"
            "4. NEVER SAY \"I can't\" or \"I cannot\" or \"no text\" or \"blank image\"\n"
            "5. IF YOU SEE DOTS, OUTPUT THE DOTS: .\n"
            "6. IF YOU SEE PUNCTUATION, OUTPUT THE PUNCTUATION\n"
            "7. IF YOU SEE A SINGLE CHARACTER, OUTPUT THAT CHARACTER\n"
            "8. IF THERE ARE NO VISIBLE / illegible CHARACTERS, PUNCTUATION, OR SYMBOLS TO TRANSCRIBE, OUTPUT EXACTLY [AI RESPONSE UNAVAILABLE]\n\n"
            "LANGUAGE PRESERVATION:\n"
            "- Korean text → Output in Korean\n"
            "- Japanese text → Output in Japanese\n"
            "- Chinese text → Output in Chinese\n"
            "- English text → Output in English\n"
            "- CJK quotation marks (「」『』【】《》〈〉) → Preserve exactly as shown\n\n"
            "FORMATTING:\n"
            "- OUTPUT ALL TEXT ON A SINGLE LINE WITH NO LINE BREAKS\n"
            "- NEVER use \\n or line breaks in your output\n\n"
            "FORBIDDEN RESPONSES:\n"
            "- \"I can see this appears to be...\"\n"
            "- \"I cannot make out any clear text...\"\n"
            "- \"This appears to be blank...\"\n"
            "- \"If there is text present...\"\n"
            "- ANY explanatory text\n\n"
            "YOUR ONLY OUTPUT: The exact visible text. Nothing more. Nothing less.\n"
            "If image has a dot → Output: .\n"
            "If image has two dots → Output: . .\n"
            "If image has text → Output: [that text]\n"
            "If image has no visible / illegible text or symbols → Output: [AI RESPONSE UNAVAILABLE]"
        )
    
    def set_ocr_prompt(self, prompt: str):
        """Allow setting the OCR prompt dynamically"""
        self.ocr_prompt = prompt
        
    def check_installation(self) -> bool:
        """Check if required packages are installed"""
        try:
            import transformers
            import torch
            self.is_installed = True
            return True
        except ImportError:
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Install requirements for Qwen2-VL"""
        pass
    
    def load_model(self, **kwargs) -> bool:
        """Load Qwen2-VL model with size selection"""
        # Use either passed size or saved size
        model_size = kwargs.get('model_size', self.qwen2vl_model_size)
        self._log(f"DEBUG: load_model called with model_size={model_size}")
        
        # Map model size to model ID
        model_options = {
            "1": "Qwen/Qwen2-VL-2B-Instruct",
            "2": "Qwen/Qwen2-VL-7B-Instruct",
            "3": "Qwen/Qwen2-VL-72B-Instruct"
        }
        
        if str(model_size).startswith("custom:"):
            model_id = str(model_size).replace("custom:", "")
        else:
            model_id = model_options.get(str(model_size), model_options["1"])
        
        self._log(f"Using model: {model_id}")

        try:
            if not self.is_installed and not self.check_installation():
                self._log("❌ Not installed", "error")
                return False
            
            self._log("🔥 Loading Qwen2-VL for Advanced OCR...")
            
            from transformers import AutoProcessor, AutoTokenizer, AutoModelForVision2Seq
            import torch
            
            # Clear, sequential initialization like in the dialog
            self._log("Downloading processor...")
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self._log("✓ Processor downloaded")
            
            self._log("Downloading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._log("✓ Tokenizer downloaded")
            
            self._log("Downloading model weights (this may take several minutes)...")


            
            from transformers import AutoProcessor, AutoTokenizer
            import torch
            
            # Model options
            model_options = {
                "1": "Qwen/Qwen2-VL-2B-Instruct",
                "2": "Qwen/Qwen2-VL-7B-Instruct",
                "3": "Qwen/Qwen2-VL-72B-Instruct",
                "4": "custom"
            }
            # CHANGE: Default to 7B instead of 2B
            # Check for saved preference first
            if model_size is None:
                # Try to get from environment or config
                import os
                model_size = os.environ.get('QWEN2VL_MODEL_SIZE', '1')
            
            # Determine which model to load
            if model_size and str(model_size).startswith("custom:"):
                # Custom model passed with ID
                model_id = str(model_size).replace("custom:", "")
                self.loaded_model_size = "Custom"
                self.model_id = model_id
                self._log(f"Loading custom model: {model_id}")
            elif model_size == "4":
                # Custom option selected but no ID - shouldn't happen
                self._log("❌ Custom model selected but no ID provided", "error")
                return False
            elif model_size and str(model_size) in model_options:
                # Standard model option
                option = model_options[str(model_size)]
                if option == "custom":
                    self._log("❌ Custom model needs an ID", "error")
                    return False
                model_id = option
                # Set loaded_model_size for status display
                if model_size == "1":
                    self.loaded_model_size = "2B"
                elif model_size == "2":
                    self.loaded_model_size = "7B"
                elif model_size == "3":
                    self.loaded_model_size = "72B"
            else:
                # CHANGE: Default to 7B (option "2") instead of 2B
                model_id = model_options["1"]  # Changed from "1" to "2"
                self.loaded_model_size = "2B"   # Changed from "2B" to "7B"
                self._log("No model size specified, defaulting to 2B")  # Changed message
            
            self._log(f"Loading model: {model_id}")
            
            # Load processor and tokenizer
            self._log("📥 Loading processor...")
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self._log("📥 Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._log("✅ Processor and tokenizer loaded successfully")
            
            # Load the model - let it figure out the class dynamically
            if torch.cuda.is_available():
                self._log(f"Using GPU: {torch.cuda.get_device_name(0)}")
                self.model = AutoModelForVision2Seq.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True
                )
                self._log("✅ Model loaded on GPU")
            else:
                self._log("No GPU detected, will load on CPU")
                self.model = AutoModelForVision2Seq.from_pretrained(
                    model_id,
                    torch_dtype=torch.float32,
                    trust_remote_code=True
                )
                self._log("✅ Model loaded on CPU")
            
            self.model.eval()
            self.is_loaded = True
            self._log("✅ Qwen2-VL ready for Advanced OCR!")
            return True
            
        except Exception as e:
            self._log(f"❌ Failed to load: {str(e)}", "error")
            import traceback
            full_error = traceback.format_exc()
            self._log("Full error trace:")
            for line in full_error.split('\n'):
                self._log(f"    {line}")
            return False

    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Process image with Qwen2-VL for Korean text extraction"""
        results = []
        if hasattr(self, 'model_id'):
            self._log(f"DEBUG: Using model: {self.model_id}", "debug")
            
        # Check if OCR prompt was passed in kwargs (for dynamic updates)
        if 'ocr_prompt' in kwargs:
            self.ocr_prompt = kwargs['ocr_prompt']
        
        try:
            if not self.is_loaded:
                if not self.load_model():
                    return results
            
            import cv2
            from PIL import Image
            import torch
            
            # Convert to PIL
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            h, w = image.shape[:2]
            
            self._log(f"🔍 Processing with Qwen2-VL ({w}x{h} pixels)...")
            
            # Use the configurable OCR prompt
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": pil_image,
                        },
                        {
                            "type": "text", 
                            "text": self.ocr_prompt  # Use the configurable prompt
                        }
                    ]
                }
            ]
            
            # Alternative simpler prompt if the above still causes issues:
            # "text": "OCR: Extract text as-is"
            
            # Process with Qwen2-VL
            text = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )

            inputs = self.processor(
                text=[text],
                images=[pil_image],
                padding=True,
                return_tensors="pt"
            )

            # Get the device and dtype the model is currently on
            model_device = next(self.model.parameters()).device
            model_dtype = next(self.model.parameters()).dtype

            # Move inputs to the same device as the model and cast float tensors to model dtype
            try:
                # Move first
                inputs = inputs.to(model_device)
                # Then align dtypes only for floating tensors (e.g., pixel_values)
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor) and torch.is_floating_point(v):
                        inputs[k] = v.to(model_dtype)
            except Exception:
                # Fallback: ensure at least pixel_values is correct if present
                try:
                    if isinstance(inputs, dict) and "pixel_values" in inputs:
                        pv = inputs["pixel_values"].to(model_device)
                        if torch.is_floating_point(pv):
                            inputs["pixel_values"] = pv.to(model_dtype)
                except Exception:
                    pass

            # Ensure pixel_values explicitly matches model dtype if present
            try:
                if isinstance(inputs, dict) and "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(device=model_device, dtype=model_dtype)
            except Exception:
                pass

            # Generate text with stricter parameters to avoid creative responses
            use_amp = (hasattr(torch, 'cuda') and model_device.type == 'cuda' and model_dtype in (torch.float16, torch.bfloat16))
            autocast_dev = 'cuda' if model_device.type == 'cuda' else 'cpu'
            autocast_dtype = model_dtype if model_dtype in (torch.float16, torch.bfloat16) else None

            with torch.no_grad():
                if use_amp and autocast_dtype is not None:
                    with torch.autocast(autocast_dev, dtype=autocast_dtype):
                        generated_ids = self.model.generate(
                            **inputs,
                            max_new_tokens=128,      # Reduced from 512 - manga bubbles are typically short
                            do_sample=False,        # Keep deterministic
                            temperature=0.01,       # Keep your very low temperature
                            top_p=1.0,             # Keep no nucleus sampling
                            repetition_penalty=1.0, # Keep no repetition penalty
                            num_beams=1,           # Ensure greedy decoding (faster than beam search)
                            use_cache=True,        # Enable KV cache for speed
                            early_stopping=True,   # Stop at EOS token
                            pad_token_id=self.tokenizer.pad_token_id,      # Proper padding
                            eos_token_id=self.tokenizer.eos_token_id,      # Proper stopping
                        )
                else:
                    generated_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=128,      # Reduced from 512 - manga bubbles are typically short
                        do_sample=False,        # Keep deterministic
                        temperature=0.01,       # Keep your very low temperature
                        top_p=1.0,             # Keep no nucleus sampling
                        repetition_penalty=1.0, # Keep no repetition penalty
                        num_beams=1,           # Ensure greedy decoding (faster than beam search)
                        use_cache=True,        # Enable KV cache for speed
                        early_stopping=True,   # Stop at EOS token
                        pad_token_id=self.tokenizer.pad_token_id,      # Proper padding
                        eos_token_id=self.tokenizer.eos_token_id,      # Proper stopping
                    )
            
            # Decode the output
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0]
            
            if output_text and output_text.strip():
                text = output_text.strip()
                
                # ADDED: Filter out any response that looks like an explanation or apology
                # Common patterns that indicate the model is being "helpful" instead of just extracting
                unwanted_patterns = [
                    "죄송합니다",  # "I apologize"
                    "sorry",
                    "apologize",
                    "이미지에는",  # "in this image"
                    "텍스트가 없습니다",  # "there is no text"
                    "I cannot",
                    "I don't see",
                    "There is no",
                    "질문이 있으시면",  # "if you have questions"
                ]
                
                # Check if response contains unwanted patterns
                text_lower = text.lower()
                is_explanation = any(pattern.lower() in text_lower for pattern in unwanted_patterns)
                
                # Also check if the response is suspiciously long for a bubble
                # Most manga bubbles are short, if we get 50+ chars it might be an explanation
                is_too_long = len(text) > 100 and ('.' in text or ',' in text or '!' in text)
                
                if is_explanation or is_too_long:
                    self._log(f"⚠️ Model returned explanation instead of text, ignoring", "warning")
                    # Return empty result or just skip this region
                    return results
                
                # Check language
                has_korean = any('\uAC00' <= c <= '\uD7AF' for c in text)
                has_japanese = any('\u3040' <= c <= '\u309F' or '\u30A0' <= c <= '\u30FF' for c in text)
                has_chinese = any('\u4E00' <= c <= '\u9FFF' for c in text)
                
                if has_korean:
                    self._log(f"✅ Korean detected: {text[:50]}...")
                elif has_japanese:
                    self._log(f"✅ Japanese detected: {text[:50]}...")
                elif has_chinese:
                    self._log(f"✅ Chinese detected: {text[:50]}...")
                else:
                    self._log(f"✅ Text: {text[:50]}...")
                
                results.append(OCRResult(
                    text=text,
                    bbox=(0, 0, w, h),
                    confidence=0.9,
                    vertices=[(0, 0), (w, 0), (w, h), (0, h)]
                ))
            else:
                self._log("⚠️ No text detected", "warning")
        
        except Exception as e:
            self._log(f"❌ Error: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
        
        return results
    
class EasyOCRProvider(OCRProvider):
    """EasyOCR provider for multiple languages"""
    
    def __init__(self, log_callback=None, languages=None):
        super().__init__(log_callback)
        # Default to safe language combination
        self.languages = languages or ['ja', 'en']  # Safe default
        self._validate_language_combination()

    def _validate_language_combination(self):
        """Validate and fix EasyOCR language combinations"""
        # EasyOCR language compatibility rules
        incompatible_pairs = [
            (['ja', 'ko'], 'Japanese and Korean cannot be used together'),
            (['ja', 'zh'], 'Japanese and Chinese cannot be used together'),
            (['ko', 'zh'], 'Korean and Chinese cannot be used together')
        ]
        
        for incompatible, reason in incompatible_pairs:
            if all(lang in self.languages for lang in incompatible):
                self._log(f"⚠️ EasyOCR: {reason}", "warning")
                # Keep first language + English
                self.languages = [self.languages[0], 'en']
                self._log(f"🔧 Auto-adjusted to: {self.languages}", "info")
                break
    
    def check_installation(self) -> bool:
        """Check if easyocr is installed"""
        try:
            import easyocr
            self.is_installed = True
            return True
        except ImportError:
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Install easyocr"""
        pass
    
    def load_model(self, **kwargs) -> bool:
        """Load easyocr model"""
        try:
            if not self.is_installed and not self.check_installation():
                self._log("❌ easyocr not installed", "error")
                return False
            
            self._log(f"🔥 Loading easyocr model for languages: {self.languages}...")
            import easyocr
            
            # This will download models on first run
            self.model = easyocr.Reader(self.languages, gpu=True)
            self.is_loaded = True
            
            self._log("✅ easyocr model loaded successfully")
            return True
            
        except Exception as e:
            self._log(f"❌ Failed to load easyocr: {str(e)}", "error")
            # Try CPU mode if GPU fails
            try:
                import easyocr
                self.model = easyocr.Reader(self.languages, gpu=False)
                self.is_loaded = True
                self._log("✅ easyocr loaded in CPU mode")
                return True
            except:
                return False
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text using easyocr"""
        results = []
        
        try:
            if not self.is_loaded:
                if not self.load_model():
                    return results
            
            # EasyOCR can work directly with numpy arrays
            ocr_results = self.model.readtext(image, detail=1)
            
            # Parse results
            for (bbox, text, confidence) in ocr_results:
                # bbox is a list of 4 points
                xs = [point[0] for point in bbox]
                ys = [point[1] for point in bbox]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                
                results.append(OCRResult(
                    text=text,
                    bbox=(int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)),
                    confidence=confidence,
                    vertices=[(int(p[0]), int(p[1])) for p in bbox]
                ))
            
            self._log(f"✅ Detected {len(results)} text regions")
            
        except Exception as e:
            self._log(f"❌ Error in easyocr detection: {str(e)}", "error")
        
        return results


class PaddleOCRProvider(OCRProvider):
    """PaddleOCR provider with memory safety measures"""
    
    def check_installation(self) -> bool:
        """Check if paddleocr is installed"""
        try:
            from paddleocr import PaddleOCR
            self.is_installed = True
            return True
        except ImportError:
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Install paddleocr"""
        pass
    
    def load_model(self, **kwargs) -> bool:
        """Load paddleocr model with memory-safe configurations"""
        try:
            if not self.is_installed and not self.check_installation():
                self._log("❌ paddleocr not installed", "error")
                return False
            
            self._log("🔥 Loading PaddleOCR model...")
            
            # Set memory-safe environment variables BEFORE importing
            import os
            os.environ['OMP_NUM_THREADS'] = '1'  # Prevent OpenMP conflicts
            os.environ['MKL_NUM_THREADS'] = '1'  # Prevent MKL conflicts
            os.environ['OPENBLAS_NUM_THREADS'] = '1'  # Prevent OpenBLAS conflicts
            os.environ['FLAGS_use_mkldnn'] = '0'  # Disable MKL-DNN
            
            from paddleocr import PaddleOCR
            
            # Try memory-safe configurations
            configs_to_try = [
                # Config 1: Most memory-safe configuration
                {
                    'use_angle_cls': False,  # Disable angle to save memory
                    'lang': 'ch',
                    'rec_batch_num': 1,  # Process one at a time
                    'max_text_length': 100,  # Limit text length
                    'drop_score': 0.5,  # Higher threshold to reduce detections
                    'cpu_threads': 1,  # Single thread to avoid conflicts
                },
                # Config 2: Minimal memory footprint
                {
                    'lang': 'ch',
                    'rec_batch_num': 1,
                    'cpu_threads': 1,
                },
                # Config 3: Absolute minimal
                {
                    'lang': 'ch'
                },
                # Config 4: Empty config
                {}
            ]
            
            for i, config in enumerate(configs_to_try):
                try:
                    self._log(f"   Trying configuration {i+1}/{len(configs_to_try)}: {config}")
                    
                    # Force garbage collection before loading
                    import gc
                    gc.collect()
                    
                    self.model = PaddleOCR(**config)
                    self.is_loaded = True
                    self.current_config = config
                    self._log(f"✅ PaddleOCR loaded successfully with config: {config}")
                    return True
                except Exception as e:
                    error_str = str(e)
                    self._log(f"   Config {i+1} failed: {error_str}", "debug")
                    
                    # Clean up on failure
                    if hasattr(self, 'model'):
                        del self.model
                    gc.collect()
                    continue
            
            self._log(f"❌ PaddleOCR failed to load with any configuration", "error")
            return False
            
        except Exception as e:
            self._log(f"❌ Failed to load paddleocr: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
            return False
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text with memory safety measures"""
        results = []
        
        try:
            if not self.is_loaded:
                if not self.load_model():
                    return results
            
            import cv2
            import numpy as np
            import gc
            
            # Memory safety: Ensure image isn't too large
            h, w = image.shape[:2] if len(image.shape) >= 2 else (0, 0)
            
            # Limit image size to prevent memory issues
            MAX_DIMENSION = 1500
            if h > MAX_DIMENSION or w > MAX_DIMENSION:
                scale = min(MAX_DIMENSION/h, MAX_DIMENSION/w)
                new_h, new_w = int(h*scale), int(w*scale)
                self._log(f"⚠️ Resizing large image from {w}x{h} to {new_w}x{new_h} for memory safety", "warning")
                image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                scale_factor = 1/scale
            else:
                scale_factor = 1.0
            
            # Ensure correct format
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif len(image.shape) == 4:  # Batch
                image = image[0]
            
            # Ensure uint8 type
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            # Make a copy to avoid memory corruption
            image_copy = image.copy()
            
            # Force garbage collection before OCR
            gc.collect()
            
            # Process with timeout protection
            import signal
            import threading
            
            ocr_results = None
            ocr_error = None
            
            def run_ocr():
                nonlocal ocr_results, ocr_error
                try:
                    ocr_results = self.model.ocr(image_copy)
                except Exception as e:
                    ocr_error = e
            
            # Run OCR in a separate thread with timeout
            ocr_thread = threading.Thread(target=run_ocr)
            ocr_thread.daemon = True
            ocr_thread.start()
            ocr_thread.join(timeout=30)  # 30 second timeout
            
            if ocr_thread.is_alive():
                self._log("❌ PaddleOCR timeout - taking too long", "error")
                return results
            
            if ocr_error:
                raise ocr_error
            
            # Parse results
            results = self._parse_ocr_results(ocr_results)
            
            # Scale coordinates back if image was resized
            if scale_factor != 1.0 and results:
                for r in results:
                    x, y, width, height = r.bbox
                    r.bbox = (int(x*scale_factor), int(y*scale_factor), 
                            int(width*scale_factor), int(height*scale_factor))
                    r.vertices = [(int(v[0]*scale_factor), int(v[1]*scale_factor)) 
                                for v in r.vertices]
            
            if results:
                self._log(f"✅ Detected {len(results)} text regions", "info")
            else:
                self._log("No text regions found", "debug")
            
            # Clean up
            del image_copy
            gc.collect()
            
        except Exception as e:
            error_msg = str(e) if str(e) else type(e).__name__
            
            if "memory" in error_msg.lower() or "0x" in error_msg:
                self._log("❌ Memory access violation in PaddleOCR", "error")
                self._log("   This is a known Windows issue with PaddleOCR", "info")
                self._log("   Please switch to EasyOCR or manga-ocr instead", "warning")
            elif "trace_order.size()" in error_msg:
                self._log("❌ PaddleOCR internal error", "error")
                self._log("   Please switch to EasyOCR or manga-ocr", "warning")
            else:
                self._log(f"❌ Error in paddleocr detection: {error_msg}", "error")
            
            import traceback
            self._log(traceback.format_exc(), "debug")
        
        return results
    
    def _parse_ocr_results(self, ocr_results) -> List[OCRResult]:
        """Parse OCR results safely"""
        results = []
        
        if isinstance(ocr_results, bool) and ocr_results == False:
            return results
        
        if ocr_results is None or not isinstance(ocr_results, list):
            return results
        
        if len(ocr_results) == 0:
            return results
        
        # Handle batch format
        if isinstance(ocr_results[0], list) and len(ocr_results[0]) > 0:
            first_item = ocr_results[0][0]
            if isinstance(first_item, list) and len(first_item) > 0:
                if isinstance(first_item[0], (list, tuple)) and len(first_item[0]) == 2:
                    ocr_results = ocr_results[0]
        
        # Parse detections
        for detection in ocr_results:
            if not detection or isinstance(detection, bool):
                continue
            
            if not isinstance(detection, (list, tuple)) or len(detection) < 2:
                continue
            
            try:
                bbox_points = detection[0]
                text_data = detection[1]
                
                if not isinstance(bbox_points, (list, tuple)) or len(bbox_points) != 4:
                    continue
                
                if not isinstance(text_data, (tuple, list)) or len(text_data) < 2:
                    continue
                
                text = str(text_data[0]).strip()
                confidence = float(text_data[1])
                
                if not text or confidence < 0.3:
                    continue
                
                xs = [float(p[0]) for p in bbox_points]
                ys = [float(p[1]) for p in bbox_points]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                
                if (x_max - x_min) < 5 or (y_max - y_min) < 5:
                    continue
                
                results.append(OCRResult(
                    text=text,
                    bbox=(int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)),
                    confidence=confidence,
                    vertices=[(int(p[0]), int(p[1])) for p in bbox_points]
                ))
                
            except Exception:
                continue
        
        return results

class DocTROCRProvider(OCRProvider):
    """DocTR OCR provider"""
    
    def check_installation(self) -> bool:
        """Check if doctr is installed"""
        try:
            from doctr.models import ocr_predictor
            self.is_installed = True
            return True
        except ImportError:
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Install doctr"""
        pass
    
    def load_model(self, **kwargs) -> bool:
        """Load doctr model"""
        try:
            if not self.is_installed and not self.check_installation():
                self._log("❌ doctr not installed", "error")
                return False
            
            self._log("🔥 Loading DocTR model...")
            from doctr.models import ocr_predictor
            
            # Load pretrained model
            self.model = ocr_predictor(pretrained=True)
            self.is_loaded = True
            
            self._log("✅ DocTR model loaded successfully")
            return True
            
        except Exception as e:
            self._log(f"❌ Failed to load doctr: {str(e)}", "error")
            return False
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text using doctr"""
        results = []
        
        try:
            if not self.is_loaded:
                if not self.load_model():
                    return results
            
            from doctr.io import DocumentFile
            
            # DocTR expects document format
            # Convert numpy array to PIL and save temporarily
            import tempfile
            import cv2
            
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, image)
                doc = DocumentFile.from_images(tmp.name)
            
            # Run OCR
            result = self.model(doc)
            
            # Parse results
            h, w = image.shape[:2]
            for page in result.pages:
                for block in page.blocks:
                    for line in block.lines:
                        for word in line.words:
                            # Handle different geometry formats
                            geometry = word.geometry
                            
                            if len(geometry) == 4:
                                # Standard format: (x1, y1, x2, y2)
                                x1, y1, x2, y2 = geometry
                            elif len(geometry) == 2:
                                # Alternative format: ((x1, y1), (x2, y2))
                                (x1, y1), (x2, y2) = geometry
                            else:
                                self._log(f"Unexpected geometry format: {geometry}", "warning")
                                continue
                            
                            # Convert relative coordinates to absolute
                            x1, x2 = int(x1 * w), int(x2 * w)
                            y1, y2 = int(y1 * h), int(y2 * h)
                            
                            results.append(OCRResult(
                                text=word.value,
                                bbox=(x1, y1, x2 - x1, y2 - y1),
                                confidence=word.confidence,
                                vertices=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                            ))
            
            # Clean up temp file
            try:
                os.unlink(tmp.name)
            except:
                pass
            
            self._log(f"DocTR detected {len(results)} text regions")
            
        except Exception as e:
            self._log(f"Error in doctr detection: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "error")
        
        return results


# RapidOCR with PP-OCR models it does not ship (manga_models.RAPIDOCR_MODELS, picked by
# rapidocr_language): the PP-OCRv6_manga detector with its Japanese/Chinese reader or the
# PP-OCRv5 Korean reader. rapidocr_onnxruntime 1.2.x (the phone build) takes a detector path
# through its kwargs but no character dict for the recognizer (only 1.4.x reads
# rec_keys_path), so the engine is built with the new detector and its own recognizer is then
# pointed at the new model and dict: the package's detection, cropping, batching and CTC
# decoding stay in use. Detection settings are the PP-OCRv6_manga model card's.
_PPOCR_ENGINE_KWARGS = {
    'det_limit_side_len': 960, 'det_limit_type': 'max',
    'det_thresh': 0.15, 'det_box_thresh': 0.25, 'det_unclip_ratio': 1.4, 'det_use_dilation': False,
    # ImageNet normalisation: 1.4.x reads these (its own v4 detector uses 0.5); 1.2.x always uses them
    'det_mean': [0.485, 0.456, 0.406], 'det_std': [0.229, 0.224, 0.225],
    'text_score': 0.0,  # the provider keeps or drops lines itself (_RAPIDOCR_MIN_SCORE)
    'use_angle_cls': False, 'use_cls': False,  # 1.2.x / 1.4.x: no 180° classifier (rotated columns are read as is)
}
_RAPIDOCR_MIN_SCORE = 0.5  # rapidocr's own text_score default
# "auto" with both readers: a line the first reader reads below this score is read again
# with the other one, and the higher score wins.
_RAPIDOCR_REREAD_SCORE = 0.9


def _rapidocr_characters(path: str) -> List[str]:
    """A recognizer's characters: a dict file (one per line), PaddleX's inference.yml
    (PostProcess.character_dict) or a preprocessor_config.json (character_list)."""
    if path.lower().endswith(('.yml', '.yaml')):
        import yaml  # a rapidocr_onnxruntime dependency
        with open(path, 'r', encoding='utf-8') as fh:
            data = yaml.safe_load(fh)
        return [str(c) for c in data['PostProcess']['character_dict']]
    if path.lower().endswith('.json'):  # a transformers preprocessor_config.json (Qota-OCR)
        import json
        with open(path, 'r', encoding='utf-8') as fh:
            characters = [str(c) for c in json.load(fh)['character_list']]
        # entry 0 is the CTC blank and the last the space: the recognizer adds both itself
        return characters[1:-1] if characters and characters[-1] == ' ' else characters[1:]
    with open(path, 'r', encoding='utf-8') as fh:
        return [line.rstrip('\r\n') for line in fh]


def _rapidocr_recognizer(engine):
    """The engine's TextRecognizer (``text_rec`` in rapidocr_onnxruntime 1.4.x, ``text_recognizer`` in 1.2.x)."""
    rec = getattr(engine, 'text_rec', None)
    return rec if rec is not None else getattr(engine, 'text_recognizer')


def _rapidocr_scores(engine, lines) -> None:
    """``[box, text, score]`` / ``[text, score]`` lines with the mean character probability as
    the score, in place: rapidocr_onnxruntime 1.2.x averages one extra 1e-50 into it (a 1-character
    line scores below 0.5, a 9-character one at most 0.9); 1.4.x does not."""
    if not hasattr(_rapidocr_recognizer(engine).postprocess_op, 'character_str'):  # 1.4.x
        return
    for line in lines:
        n = len(str(line[-2]))
        if n:
            line[-1] = float(line[-1]) * (n + 1) / n


def build_ppocr_engine(det_path: str, rec_path: str, characters: List[str]):
    """A rapidocr_onnxruntime RapidOCR engine reading with a PP-OCR detector / recognizer pair
    (ONNX, input ``x`` [N,3,48,W], softmax CTC output over blank + ``characters`` + space)."""
    import copy
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR(det_model_path=det_path, **_PPOCR_ENGINE_KWARGS)
    rec = _rapidocr_recognizer(engine)
    swapped = copy.copy(rec)
    swapped.session = type(rec.session)({'model_path': rec_path, 'use_cuda': False, 'use_dml': False,
                                         'intra_op_num_threads': -1, 'inter_op_num_threads': -1})
    swapped.postprocess_op = type(rec.postprocess_op)(list(characters))  # adds blank + space like Paddle
    setattr(engine, 'text_rec' if getattr(engine, 'text_rec', None) is not None else 'text_recognizer', swapped)
    return engine


class RapidOCRProvider(OCRProvider):
    """RapidOCR provider for fast local OCR"""

    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        self._engines = {}  # 'builtin' / 'manga' / 'korean' -> RapidOCR engine
        self._engine_lock = threading.RLock()

    @staticmethod
    def _expected_package_model_files() -> List[str]:
        return [
            os.path.join('models', 'ch_PP-OCRv4_det_infer.onnx'),
            os.path.join('models', 'ch_PP-OCRv4_rec_infer.onnx'),
            os.path.join('models', 'ch_ppocr_mobile_v2.0_cls_infer.onnx'),
            'config.yaml',
        ]

    def _prepare_packaged_runtime(self, package_dir: str) -> bool:
        """Validate RapidOCR package data in frozen builds before creating the model."""
        if not getattr(sys, 'frozen', False):
            return True

        missing = [
            rel for rel in self._expected_package_model_files()
            if not os.path.exists(os.path.join(package_dir, rel))
        ]
        if missing:
            self.last_error = (
                "RapidOCR package data is missing from the exe: "
                f"{', '.join(missing)}. Rebuild with rapidocr_onnxruntime data files "
                "and the CPU onnxruntime package included."
            )
            self._log(self.last_error, "error")
            return False

        # Some libraries use cache/config locations even when model files are bundled.
        # In an exe, keep that path persistent instead of under PyInstaller's temp dir.
        local_appdata = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        cache_root = os.path.join(local_appdata, 'Glossarion', 'rapidocr')
        os.makedirs(cache_root, exist_ok=True)
        os.environ.setdefault('RAPIDOCR_HOME', cache_root)
        os.environ.setdefault('XDG_CACHE_HOME', cache_root)
        return True
    
    def check_installation(self) -> bool:
        """Check if rapidocr is installed"""
        try:
            import rapidocr_onnxruntime
            self.is_installed = True
            return True
        except ImportError:
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Install rapidocr (requires manual pip install)"""
        # RapidOCR requires manual installation
        if progress_callback:
            progress_callback("RapidOCR requires manual pip installation")
        self._log("Run: pip install rapidocr-onnxruntime", "info")
        return False  # Always return False since we can't auto-install
    
    @staticmethod
    def _model_sets(kwargs) -> List[str]:
        """The manga_models.RAPIDOCR_MODELS sets for ``language`` (rapidocr_language; the
        run's MANGA_RAPIDOCR_LANGUAGE when not passed) and ``language_hints``; [] = the
        package's own models."""
        import manga_models
        language = kwargs.get('language') or os.environ.get('MANGA_RAPIDOCR_LANGUAGE') or 'auto'
        return manga_models.rapidocr_model_sets(language, kwargs.get('language_hints'))

    def _engine(self, name: str):
        """The RapidOCR engine of a model set ('builtin': the package's models), built once;
        a set's models are downloaded first when missing (manga_models: pinned, verified)."""
        with self._engine_lock:
            engine = self._engines.get(name)
            if engine is not None:
                return engine
            if name == 'builtin':
                from rapidocr_onnxruntime import RapidOCR
                engine = RapidOCR()
            else:
                import manga_models
                det_key, rec_key = manga_models.RAPIDOCR_MODELS[name]
                for key in (det_key, rec_key):
                    if not manga_models.is_installed(key):
                        spec = manga_models.get_spec(key)
                        self._log(f"📥 Downloading {spec.title} ({manga_models.format_size(spec.size)}) for RapidOCR")
                        manga_models.download(key, cancel=self._check_stop)
                rec_spec = manga_models.get_spec(rec_key)
                characters = _rapidocr_characters(manga_models.model_path(rec_spec.companions[0]))
                engine = build_ppocr_engine(manga_models.model_path(det_key), manga_models.model_path(rec_key),
                                            characters)
                self._log(f"RapidOCR reads with {rec_spec.title}")
            self._engines[name] = engine
            return engine

    def load_model(self, **kwargs) -> bool:
        """Load RapidOCR model (the models of ``language`` / ``language_hints``, see _model_sets)"""
        try:
            self.last_error = None
            if not self.is_installed and not self.check_installation():
                self.last_error = "RapidOCR not installed"
                self._log(self.last_error, "error")
                return False

            self._log("Loading RapidOCR...")
            import rapidocr_onnxruntime

            package_dir = os.path.dirname(getattr(rapidocr_onnxruntime, '__file__', '') or '')
            if package_dir and not self._prepare_packaged_runtime(package_dir):
                return False

            if self.model is None:  # OCRManager.shutdown() released the provider
                self._engines.clear()
            # the first set's engine; detect_text builds a second one (auto) when it needs it
            self.model = self._engine((self._model_sets(kwargs) or ['builtin'])[0])
            self.is_loaded = True

            self._log("RapidOCR model loaded successfully")
            return True

        except Exception as e:
            self.last_error = str(e)
            self._log(f"Failed to load RapidOCR: {str(e)}", "error")
            self._log(traceback.format_exc(), "debug")
            return False

    def _read(self, image: np.ndarray, kwargs) -> list:
        """RapidOCR's ``[box, text, score]`` lines for the image with the configured models."""
        names = self._model_sets(kwargs)
        if not names:  # the package's own models, read as before
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
            ocr_results, _ = self._engine('builtin')(image_rgb)
            return list(ocr_results or [])
        # PP-OCR models take the BGR image (the PaddleOCR convention they were trained with)
        engine = self._engine(names[0])
        lines = [list(line) for line in (engine(image)[0] or [])]
        _rapidocr_scores(engine, lines)
        if len(names) > 1:  # auto: Japanese/Chinese reader first, Korean for the lines it reads better
            low = [line for line in lines if float(line[2]) < _RAPIDOCR_REREAD_SCORE]
            rest = [line for line in lines if float(line[2]) >= _RAPIDOCR_REREAD_SCORE]
            # a Korean page: the first reader is sure of some Korean lines too ("一一" at 0.95)
            if low and self._reread(image, low, engine, self._engine(names[1])) and rest:
                self._reread(image, rest, engine, self._engine(names[1]))
        return [line for line in lines if float(line[2]) >= _RAPIDOCR_MIN_SCORE]

    @staticmethod
    def _reread(image: np.ndarray, lines: list, engine, korean) -> int:
        """Read ``lines`` again with the ``korean`` engine's recognizer; a reading in Hangul with a
        higher score replaces the first one (in place). Returns how many were replaced. (The
        Korean reader reads Japanese/Chinese lines as a lone "?" with a high score, so the score
        alone does not decide.)"""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        crops = engine.get_crop_img_list(image, [np.array(line[0], dtype=np.float32) for line in lines])
        reread = [list(result) for result in _rapidocr_recognizer(korean)(crops)[0]]
        _rapidocr_scores(korean, reread)
        replaced = 0
        for line, result in zip(lines, reread):
            text = str(result[0])
            hangul = sum(1 for c in text if '가' <= c <= '힣' or 'ᄀ' <= c <= 'ᇿ'
                         or '㄰' <= c <= '㆏')
            letters = sum(1 for c in text if c.isalnum())
            if hangul and hangul * 2 >= letters and float(result[1]) > float(line[2]):
                line[1], line[2] = text, result[1]
                replaced += 1
        return replaced

    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text using RapidOCR"""
        if not self.is_loaded and not self.load_model(**kwargs):
            self._log("RapidOCR model not loaded", "error")
            return []

        results = []

        try:
            ocr_results = self._read(image, kwargs)

            if ocr_results:
                for result in ocr_results:
                    # RapidOCR returns [bbox, text, confidence]
                    bbox_points = result[0]  # 4 corner points
                    text = result[1]
                    confidence = float(result[2])
                    
                    if not text or not text.strip():
                        continue
                    
                    # Convert 4-point bbox to x,y,w,h format
                    xs = [point[0] for point in bbox_points]
                    ys = [point[1] for point in bbox_points]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    
                    results.append(OCRResult(
                        text=text.strip(),
                        bbox=(int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)),
                        confidence=confidence,
                        vertices=[(int(p[0]), int(p[1])) for p in bbox_points]
                    ))
            
            self._log(f"Detected {len(results)} text regions")
            
        except Exception as e:
            self._log(f"Error in RapidOCR detection: {str(e)}", "error")
        return results


def _joins_with_space(before: str, after: str) -> bool:
    """Two lines of one bubble join with a space when either side is a Latin letter, a digit or
    a Hangul syllable (Korean and English separate words); Japanese / Chinese lines join directly."""
    def spaced(ch: str) -> bool:
        return (ch.isascii() and ch.isalnum()) or '가' <= ch <= '힣'
    return bool(before) and bool(after) and (spaced(before[-1]) or spaced(after[0]))


def _reading_rows(kept):
    """Horizontal lines in reading order: boxes that overlap vertically by at least half the shorter
    one's height share a row (a detector can split one line into boxes a few pixels apart); rows top
    to bottom, boxes left to right inside a row."""
    rows = []
    for item in sorted(kept, key=lambda k: k[1]):
        for row in rows:
            overlap = min(row[1], item[3]) - max(row[0], item[1])
            if overlap >= 0.5 * min(row[1] - row[0], item[3] - item[1]):
                row[0], row[1] = min(row[0], item[1]), max(row[1], item[3])
                row[2].append(item)
                break
        else:
            rows.append([item[1], item[3], [item]])
    return [item for row in rows for item in sorted(row[2], key=lambda k: k[0])]


def join_crop_lines(lines, min_score: float = _RAPIDOCR_MIN_SCORE):
    """One text for a bubble crop from its RapidOCR ``[box, text, score]`` lines: lines below
    ``min_score`` dropped; vertical text (most boxes at least 1.5x as tall as wide) read right to
    left, other text top to bottom then left to right; joined by ``_joins_with_space``. Returns
    (text, mean score), ('', 0.0) when nothing is left. The Rust engine joins the same way."""
    kept = []
    for line in lines or ():
        text = str(line[1] or '').strip()
        if not text or float(line[2]) < min_score:
            continue
        xs = [float(p[0]) for p in line[0]]
        ys = [float(p[1]) for p in line[0]]
        kept.append((min(xs), min(ys), max(xs), max(ys), text, float(line[2])))
    if not kept:
        return '', 0.0
    tall = sum(1 for x0, y0, x1, y1, _t, _s in kept if (y1 - y0) >= 1.5 * (x1 - x0))
    if tall * 2 > len(kept):
        kept.sort(key=lambda k: -k[2])
    else:
        kept = _reading_rows(kept)
    text = kept[0][4]
    for item in kept[1:]:
        text += (' ' if _joins_with_space(text, item[4]) else '') + item[4]
    return text, sum(k[5] for k in kept) / len(kept)


class _RegistryModelsMixin:
    """Model files from the manga_models registry (``specs_for_ocr_provider(PROVIDER)``):
    pinned, resumable, sha256-verified, downloaded on first load."""

    PROVIDER = ''

    def model_specs(self):
        import manga_models
        return manga_models.specs_for_ocr_provider(self.PROVIDER)

    def models_downloaded(self) -> bool:
        try:
            import manga_models
            specs = self.model_specs()
            return bool(specs) and all(manga_models.is_installed(spec) for spec in specs)
        except Exception:
            return False

    def _download_models(self, kwargs) -> dict:
        """registry key -> path of every model file, the missing ones downloaded first
        (``progress_callback(percent, downloaded_mb, total_mb, speed_mb)``)."""
        import manga_models
        paths = {}
        for spec in self.model_specs():
            if not manga_models.is_installed(spec):
                self._log(f"📥 Downloading {spec.title} ({manga_models.format_size(spec.size)})...")
            paths[spec.key] = manga_models.download(
                spec, cancel=self._check_stop,
                progress=manga_models.legacy_progress(kwargs.get('progress_callback')))
        return paths


class LineOCRProvider(_RegistryModelsMixin, RapidOCRProvider):
    """Qota-OCR ('qota-ocr') or PP-OCRv5 Korean ('ppocrv5-korean'): a PP-OCR line recognizer
    behind the PP-OCRv6 manga text detector, on RapidOCR's engine (build_ppocr_engine). Crop-based
    like Hayai OCR: each bubble crop's lines are found, read and joined into one text
    (join_crop_lines). The same models the kpage novel OCR offers; downloaded on first load."""

    def __init__(self, provider: str, log_callback=None):
        super().__init__(log_callback)
        import manga_models
        self.PROVIDER = provider
        self._model_set = manga_models.LINE_OCR_PROVIDERS[provider]

    def _model_sets(self, kwargs) -> List[str]:  # always this provider's detector + recognizer
        return [self._model_set]

    def load_model(self, **kwargs) -> bool:
        if self.is_loaded and self.model is not None:
            return True
        if not self.is_installed and not self.check_installation():
            self.last_error = "RapidOCR not installed"
            self._log(self.last_error, "error")
            return False
        try:
            self._download_models(kwargs)
        except Exception as e:
            self.last_error = str(e)
            self._log(f"❌ Failed to download the {self.PROVIDER} model: {e}", "error")
            return False
        return super().load_model(**kwargs)

    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """The text of the region passed in (a bubble crop, or the whole image), one result."""
        results = []
        if self._check_stop():
            return results
        try:
            if (not self.is_loaded or self.model is None) and not self.load_model(**kwargs):
                return results
            if image is None or image.size == 0:
                return results
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            engine = self._engine(self._model_set)
            # a margin around tight detector boxes: the line detector misses glyphs touching the edge
            h, w = image.shape[:2]
            pad = max(8, round(0.15 * min(h, w)))
            padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            lines = [list(line) for line in (engine(padded)[0] or [])]  # PP-OCR models take BGR
            _rapidocr_scores(engine, lines)
            text, confidence = join_crop_lines(lines)
            if text:
                result = OCRResult(text=text, bbox=(0, 0, w, h), confidence=float(confidence),
                                   vertices=[(0, 0), (w, 0), (w, h), (0, h)])
                result.confidence_scored = True  # the model's own score, not the caller's threshold
                results.append(result)
                self._log(f"✅ Detected text: {text[:50]}...")
        except Exception as e:
            self._log(f"❌ Error in {self.PROVIDER}: {str(e)}", "error")
        return results


class PaddleOCRVLProvider(_RegistryModelsMixin, OCRProvider):
    """PaddleOCR-VL 1.8 ('paddleocr-vl'): a vision-language OCR model (GGUF) served by a local
    llama.cpp server (paddleocr_vl). Reads each bubble crop whole. Desktop machines with a llama.cpp
    CPU build only; model files (about 1.8 GB) and llama.cpp download on first load."""

    PROVIDER = 'paddleocr-vl'

    def check_installation(self) -> bool:
        try:
            import requests  # noqa: F401
            import paddleocr_vl
        except ImportError:
            return False
        reason = paddleocr_vl.available()
        if reason:
            self.last_error = reason
            return False
        self.is_installed = True
        return True

    def install(self, progress_callback=None) -> bool:
        return self.check_installation()

    def load_model(self, **kwargs) -> bool:
        if self.is_loaded and self.model is not None and self.model.alive():
            return True
        if not self.check_installation():
            self._log(f"❌ {self.last_error or 'PaddleOCR-VL is not available'}", "error")
            return False
        try:
            import paddleocr_vl
            paths = self._download_models(kwargs)
            self.model = paddleocr_vl.shared(paths, log=self._log, stop=self._check_stop)
            self.is_loaded = True
            self._log("✅ PaddleOCR-VL loaded")
            return True
        except Exception as e:
            self.last_error = str(e)
            self._log(f"❌ Failed to load PaddleOCR-VL: {str(e)}", "error")
            return False

    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """The text of the region passed in (a bubble crop, or the whole image), one result."""
        results = []
        if self._check_stop():
            return results
        try:
            if (not self.is_loaded or self.model is None or not self.model.alive()) and not self.load_model(**kwargs):
                return results
            if image is None or image.size == 0:
                return results
            ok, png = cv2.imencode('.png', image)
            if not ok:
                return results
            text = self.model.read_png(png.tobytes())
            if text:
                h, w = image.shape[:2]
                results.append(OCRResult(text=text, bbox=(0, 0, w, h), confidence=1.0,
                                         vertices=[(0, 0), (w, 0), (w, h), (0, h)]))
                self._log(f"✅ Detected text: {text[:50]}...")
        except Exception as e:
            self._log(f"❌ Error in PaddleOCR-VL: {str(e)}", "error")
        return results


class AzureComputerVisionProvider(OCRProvider):
    """Azure Computer Vision OCR provider (the original Azure OCR service)"""
    
    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        self.client = None
        self.endpoint = None
        self.key = None
        
    def check_installation(self) -> bool:
        """Check if Azure Computer Vision SDK is installed"""
        try:
            from azure.ai.vision.imageanalysis import ImageAnalysisClient
            from azure.core.credentials import AzureKeyCredential
            self.is_installed = True
            return True
        except ImportError:
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Provide installation instructions"""
        if progress_callback:
            progress_callback("Azure Computer Vision requires manual installation")
        self._log("Run: pip install azure-ai-vision-imageanalysis", "info")
        return False
    
    def load_model(self, **kwargs) -> bool:
        """Initialize Azure Computer Vision client"""
        try:
            if not self.is_installed and not self.check_installation():
                self._log("❌ Azure Computer Vision SDK not installed", "error")
                self._log("   Install with: pip install azure-ai-vision-imageanalysis", "info")
                return False
            
            from azure.ai.vision.imageanalysis import ImageAnalysisClient
            from azure.core.credentials import AzureKeyCredential
            
            # Get credentials from kwargs (passed from manga integration)
            self.endpoint = kwargs.get('azure_endpoint')
            self.key = kwargs.get('azure_key')
            
            print(f"[DEBUG] Azure Computer Vision endpoint: {self.endpoint}")
            print(f"[DEBUG] Azure Computer Vision key exists: {bool(self.key)}")
            
            if not self.endpoint or not self.key:
                self._log("❌ Azure Computer Vision credentials not configured", "error")
                self._log("   Please configure Azure Key and Endpoint in the GUI", "info")
                return False
            
            # Create client
            self.client = ImageAnalysisClient(
                endpoint=self.endpoint,
                credential=AzureKeyCredential(self.key)
            )
            
            self.is_loaded = True
            self._log("✅ Azure Computer Vision client initialized")
            return True
            
        except Exception as e:
            self._log(f"❌ Failed to initialize Azure Computer Vision: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
            return False
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text using Azure Computer Vision"""
        results = []
        
        try:
            if not self.is_loaded:
                if not self.load_model(**kwargs):
                    return results
            
            from azure.ai.vision.imageanalysis.models import VisualFeatures
            import cv2
            
            # Convert numpy array to bytes
            _, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            image_bytes = encoded.tobytes()
            
            print(f"[DEBUG] Azure Computer Vision: Processing image of size {image.shape}")
            
            # Call Azure Computer Vision API
            analysis_result = self.client.analyze(
                image_data=image_bytes,
                visual_features=[VisualFeatures.READ]
            )
            
            # Extract text from result
            if analysis_result and getattr(analysis_result, 'read', None):
                for block in analysis_result.read.blocks or []:
                    for line in block.lines or []:
                        text = (getattr(line, 'text', '') or '').strip()
                        if not text:
                            continue
                        
                        # Get bounding polygon points
                        if getattr(line, 'bounding_polygon', None):
                            vertices = [(int(point.x), int(point.y)) for point in line.bounding_polygon]
                            
                            # Calculate bounding box
                            xs = [v[0] for v in vertices]
                            ys = [v[1] for v in vertices]
                            x_min, x_max = min(xs), max(xs)
                            y_min, y_max = min(ys), max(ys)
                            
                            results.append(OCRResult(
                                text=text,
                                bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                                confidence=0.9,  # Azure doesn't provide confidence scores in this API
                                vertices=vertices
                            ))
                            
                            print(f"[DEBUG] Azure Computer Vision: Found text '{text}' at ({x_min},{y_min})")
            else:
                print("[DEBUG] Azure Computer Vision: No 'read' content in analysis_result")
            
            print(f"[DEBUG] Azure Computer Vision: Detected {len(results)} text regions")
            
            if results:
                self._log(f"✅ Detected {len(results)} text regions")
            else:
                self._log("⚠️ No text detected", "warning")
            
        except Exception as e:
            self._log(f"❌ Error in Azure Computer Vision detection: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
        
        return results


def _azure_doc_intel_rest_allowed():
    """U8: on Glossarion Mobile the REST client (azure_document_intelligence_rest) stands in
    for the azure-ai-formrecognizer SDK, which the app does not ship. Desktop keeps its
    "SDK not installed" path unchanged."""
    try:
        import mobile_runtime
        return mobile_runtime.is_mobile()
    except Exception:
        return False


class AzureDocumentIntelligenceProvider(OCRProvider):
    """Azure Document Intelligence OCR provider (successor to Azure AI Vision)
    
    Azure Document Intelligence offers superior OCR capabilities with:
    - Better text extraction accuracy
    - Layout analysis
    - Language detection
    - Reading order detection
    """
    
    def __init__(self, log_callback=None):
        super().__init__(log_callback)
        self.client = None
        self.endpoint = None
        self.key = None
        
    def check_installation(self) -> bool:
        """Check if Azure Document Intelligence SDK is installed"""
        try:
            from azure.ai.formrecognizer import DocumentAnalysisClient
            from azure.core.credentials import AzureKeyCredential
            self.is_installed = True
            return True
        except ImportError:
            if _azure_doc_intel_rest_allowed():
                self.is_installed = True  # U8 (mobile): REST client
                return True
            return False
    
    def install(self, progress_callback=None) -> bool:
        """Provide installation instructions"""
        if progress_callback:
            progress_callback("Azure Document Intelligence requires manual installation")
        self._log("Run: pip install azure-ai-formrecognizer", "info")
        return False
    
    def load_model(self, **kwargs) -> bool:
        """Initialize Azure Document Intelligence client"""
        try:
            if not self.is_installed and not self.check_installation():
                self._log("❌ Azure Document Intelligence SDK not installed", "error")
                self._log("   Install with: pip install azure-ai-formrecognizer", "info")
                return False
            
            try:
                from azure.ai.formrecognizer import DocumentAnalysisClient
                from azure.core.credentials import AzureKeyCredential
            except ImportError:
                if not _azure_doc_intel_rest_allowed():
                    raise
                DocumentAnalysisClient = None  # U8 (mobile): REST client below
            
            # Get credentials from multiple sources (kwargs, environment, or fall back to azure_vision_* config)
            # Priority: explicit kwargs > specific env vars > azure_vision config (GUI uses this)
            print(f"[DEBUG] Azure Document Intelligence kwargs: {kwargs}")
            
            self.endpoint = (
                kwargs.get('endpoint') or 
                kwargs.get('azure_endpoint') or
                os.environ.get('AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT') or
                os.environ.get('AZURE_ENDPOINT')
            )
            
            self.key = (
                kwargs.get('key') or 
                kwargs.get('azure_key') or
                os.environ.get('AZURE_DOCUMENT_INTELLIGENCE_KEY') or
                os.environ.get('AZURE_KEY')
            )
            
            print(f"[DEBUG] Azure endpoint: {self.endpoint}")
            print(f"[DEBUG] Azure key exists: {bool(self.key)}")
            
            if not self.endpoint or not self.key:
                self._log("❌ Azure Document Intelligence credentials not configured", "error")
                self._log("   Please configure Azure Key and Endpoint in the GUI", "info")
                return False
            
            # Create client
            if DocumentAnalysisClient is None:
                from azure_document_intelligence_rest import DocumentAnalysisRestClient
                self.client = DocumentAnalysisRestClient(self.endpoint, self.key, stop_check=self._check_stop)
                self._log("Using the Azure Document Intelligence REST API (SDK not bundled)")
            else:
                self.client = DocumentAnalysisClient(
                    endpoint=self.endpoint,
                    credential=AzureKeyCredential(self.key)
                )
            
            self.is_loaded = True
            self._log("✅ Azure Document Intelligence client initialized")
            return True
            
        except Exception as e:
            self._log(f"❌ Failed to initialize Azure Document Intelligence: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
            return False
    
    def detect_text(self, image: np.ndarray, **kwargs) -> List[OCRResult]:
        """Detect text using Azure Document Intelligence"""
        results = []
        
        try:
            if not self.is_loaded:
                if not self.load_model(**kwargs):
                    return results
            
            # Convert numpy array to bytes
            import cv2
            from io import BytesIO
            
            # Encode image to JPEG
            _, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            image_bytes = encoded.tobytes()
            
            # Get language hint from kwargs if provided
            language_hint = kwargs.get('language_hint', None)
            locale = None
            
            if language_hint:
                # Map common language codes to Azure Document Intelligence locale codes
                locale_map = {
                    'ja': 'ja',      # Japanese
                    'ko': 'ko',      # Korean
                    'zh': 'zh-Hans', # Simplified Chinese
                    'zh-Hans': 'zh-Hans',
                    'zh-Hant': 'zh-Hant', # Traditional Chinese
                    'zh-TW': 'zh-Hant',
                    'en': 'en',      # English
                    'ar': 'ar',      # Arabic
                    'he': 'he'       # Hebrew
                }
                locale = locale_map.get(language_hint, language_hint)
                self._log(f"🌍 Using language hint: {locale}")
            
            self._log("🔍 Analyzing image with Azure Document Intelligence...")
            
            # Call Document Intelligence API with read model
            # Pass locale if provided (helps with language-specific OCR)
            if locale:
                poller = self.client.begin_analyze_document(
                    "prebuilt-read",  # Use the read model for OCR
                    document=image_bytes,
                    locale=locale
                )
            else:
                poller = self.client.begin_analyze_document(
                    "prebuilt-read",  # Use the read model for OCR
                    document=image_bytes
                )
            
            # Wait for result
            result = poller.result()
            
            # Extract text from result
            if result.pages:
                for page in result.pages:
                    # Process lines (better structure than words)
                    if hasattr(page, 'lines') and page.lines:
                        for line in page.lines:
                            # Extract text
                            text = line.content.strip()
                            if not text:
                                continue
                            
                            # Get bounding polygon
                            if hasattr(line, 'polygon') and line.polygon:
                                # Convert polygon to vertices
                                vertices = [(int(point.x), int(point.y)) for point in line.polygon]
                                
                                # Calculate bounding box
                                xs = [v[0] for v in vertices]
                                ys = [v[1] for v in vertices]
                                x_min, x_max = min(xs), max(xs)
                                y_min, y_max = min(ys), max(ys)
                                
                                # Get confidence (if available)
                                confidence = getattr(line, 'confidence', 0.9)
                                
                                results.append(OCRResult(
                                    text=text,
                                    bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                                    confidence=confidence,
                                    vertices=vertices
                                ))
                            else:
                                # Fallback: use bounding regions if polygon not available
                                if hasattr(line, 'bounding_regions') and line.bounding_regions:
                                    for region in line.bounding_regions:
                                        if hasattr(region, 'polygon') and region.polygon:
                                            vertices = [(int(point.x), int(point.y)) for point in region.polygon]
                                            xs = [v[0] for v in vertices]
                                            ys = [v[1] for v in vertices]
                                            x_min, x_max = min(xs), max(xs)
                                            y_min, y_max = min(ys), max(ys)
                                            
                                            confidence = getattr(line, 'confidence', 0.9)
                                            
                                            results.append(OCRResult(
                                                text=text,
                                                bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                                                confidence=confidence,
                                                vertices=vertices
                                            ))
                                            break  # Use first region only
            
            if results:
                self._log(f"✅ Detected {len(results)} text regions")
            else:
                self._log("⚠️ No text detected", "warning")
            
        except Exception as e:
            self._log(f"❌ Error in Azure Document Intelligence detection: {str(e)}", "error")
            import traceback
            self._log(traceback.format_exc(), "debug")
        
        return results


class OCRManager:
    """Manager for multiple OCR providers"""
    
    def __init__(self, log_callback=None):
        self.log_callback = log_callback
        self.providers = {
            'custom-api': CustomAPIProvider(log_callback) ,
            'manga-ocr': MangaOCRProvider(log_callback),
            'hayai-ocr': HayaiOCRProvider(log_callback),
            'easyocr': EasyOCRProvider(log_callback),
            'paddleocr': PaddleOCRProvider(log_callback),
            'doctr': DocTROCRProvider(log_callback),
            'rapidocr': RapidOCRProvider(log_callback),
            'qota-ocr': LineOCRProvider('qota-ocr', log_callback),
            'ppocrv5-korean': LineOCRProvider('ppocrv5-korean', log_callback),
            'paddleocr-vl': PaddleOCRVLProvider(log_callback),
            'Qwen2-VL': Qwen2VL(log_callback),
            'azure': AzureComputerVisionProvider(log_callback),
            'azure-document-intelligence': AzureDocumentIntelligenceProvider(log_callback)
        }
        self.current_provider = None
        self.stop_flag = None
        
    def get_provider(self, name: str) -> Optional[OCRProvider]:
        """Get OCR provider by name"""
        return self.providers.get(name)
    
    def set_current_provider(self, name: str):
        """Set current active provider"""
        if name in self.providers:
            self.current_provider = name
            return True
        return False
    
    def check_provider_status(self, name: str) -> Dict[str, bool]:
        """Check installation and loading status of provider"""
        provider = self.providers.get(name)
        if not provider:
            return {'installed': False, 'loaded': False}
        
        result = {
            'installed': provider.check_installation(),
            'loaded': provider.is_loaded
        }
        if self.log_callback:
            self.log_callback(f"DEBUG: check_provider_status({name}) returning loaded={result['loaded']}", "debug")
        return result
    
    def install_provider(self, name: str, progress_callback=None) -> bool:
        """Install a provider"""
        provider = self.providers.get(name)
        if not provider:
            return False
        
        return provider.install(progress_callback)
    
    def load_provider(self, name: str, **kwargs) -> bool:
        """Load a provider's model with optional parameters"""
        provider = self.providers.get(name)
        if not provider:
            return False
        try:
            provider.last_error = None
        except Exception:
            pass
        result = provider.load_model(**kwargs)  # <-- Passes model_size and any other kwargs
        if not result and self.log_callback:
            try:
                last_error = getattr(provider, 'last_error', None)
                if last_error:
                    self.log_callback(f"DEBUG: {name} provider last_error={last_error}", "debug")
            except Exception:
                pass
        return result
    
    def shutdown(self):
        """Release models/processors/tokenizers for all providers and clear caches."""
        try:
            import gc
            for name, provider in list(self.providers.items()):
                try:
                    if hasattr(provider, 'model'):
                        provider.model = None
                    if hasattr(provider, 'processor'):
                        provider.processor = None
                    if hasattr(provider, 'tokenizer'):
                        provider.tokenizer = None
                    if hasattr(provider, 'reader'):
                        provider.reader = None
                    if hasattr(provider, 'is_loaded'):
                        provider.is_loaded = False
                except Exception:
                    pass
            vl = sys.modules.get('paddleocr_vl')  # its llama.cpp server runs per process
            if vl is not None:
                vl.release()
            hayai = sys.modules.get('hayai_ocr')  # its sessions are cached per process
            if hayai is not None:
                hayai.release()
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        except Exception:
            pass

    def detect_text(self, image: np.ndarray, provider_name: str = None, **kwargs) -> List[OCRResult]:
        """Detect text using specified or current provider"""
        provider_name = provider_name or self.current_provider
        if not provider_name:
            return []
        
        provider = self.providers.get(provider_name)
        if not provider:
            print(f"[DEBUG] Provider '{provider_name}' not found")
            print(f"[DEBUG] Available providers: {list(self.providers.keys())}")
            return []
        
        print(f"[DEBUG] Using provider: {provider_name}")
        results = provider.detect_text(image, **kwargs)
        if not isinstance(results, list):
            return results
        return [
            result for result in results
            if str(getattr(result, 'text', '') or '').strip().upper() != '[AI RESPONSE UNAVAILABLE]'
        ]
    
    def set_stop_flag(self, stop_flag):
        """Set stop flag for all providers"""
        self.stop_flag = stop_flag
        for provider in self.providers.values():
            if hasattr(provider, 'set_stop_flag'):
                provider.set_stop_flag(stop_flag)
    
    def reset_stop_flags(self):
        """Reset stop flags for all providers"""
        for provider in self.providers.values():
            if hasattr(provider, 'reset_stop_flags'):
                provider.reset_stop_flags()
