"""Picture subtitles (PGS, VobSub, DVB) read into text: which model reads, its settings, its answer cleaned up.

GUI-free, shared by PySide6 and Flet; Rust has the same in ``glossarion-translator/src/subtitle_ocr.rs``, checked by the
same cases (``tests/fixtures/subtitle_ocr_cases.json``). ``video_media.extract_pictures`` takes the pictures out of the
file and ``video_subtitle_job`` runs the reading.

* **On this computer (default).** The PP-OCR and Qota-OCR models of the owner's ocrrr project
  (``manga_models.KIND_SUBTITLE_OCR``), read by the RapidOCR code the manga pages use (:mod:`ppocr_engine`), or a
  recognizer of the user's own from Hugging Face. Each is downloaded on first use.
* **Vision Keys.** The pool every image OCR uses (``qa_scan_keys`` / ``use_qa_scan_keys``); the main model while it is
  off. Its entries whose model can't read pictures (:func:`vision_refusal`) are skipped. The two prompts are the user's
  editable ones and nothing is added to them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import video_media

KEYS = "qa_scan_keys"
TOGGLE = "use_qa_scan_keys"
CONTEXT = "subtitle_ocr"
POOL = "pool"
CUSTOM_PREFIX = "hf:"

#: The two prompts sent with a picture to a vision model, from ocrrr (``DEFAULT_VISION_OCR_PROMPT`` /
#: ``DEFAULT_VISION_OCR_USER_PROMPT``), unchanged. Editable in every GUI.
DEFAULT_SYSTEM_PROMPT = (
    "Extract only the readable text that is physically present in the image, in natural reading order. The "
    "output language and script must match the visible source text exactly. If the visible text is Chinese, "
    "output Chinese only except for short visible terms such as HP, LV, names, numbers, symbols, or UI labels. "
    "Return only the base source text. Preserve paragraph breaks and intentional textual layout when they affect "
    "meaning, but do not reproduce every visual wrap from the image; merge wrapped lines that belong to the same "
    "sentence or paragraph. Preserve visible textual styling and marks when possible, including brackets, "
    "parentheses, quote marks, emphasis, strikethrough/deleted text, symbols, and emotes/emoticons. For "
    "Chinese/Japanese/Korean text with small pronunciation guides above or beside the main characters, OCR only "
    "the main/base characters and ignore the pronunciation guides. For pinyin-over-Chinese images, output the "
    "Chinese characters only; do not output the pinyin unless the pinyin is standalone text with no matching "
    "Chinese base text. Do not translate, summarize, explain, annotate, transliterate, romanize, or add "
    "pronunciation guides. Do not output duplicate reading lines such as pinyin, romaji, furigana, Jyutping, or "
    "Latin readings when they are attached to the same base text. Never invent filler, examples, schedules, "
    "notices, continuation text, or unrelated content that is not visible in the image."
)
DEFAULT_USER_PROMPT = (
    "OCR this image/chunk. Return only the main/base source text. Keep the original visible language/script. "
    "Ignore pinyin/romaji/furigana/Jyutping pronunciation guides attached to base characters. Do not translate "
    "or add any unrelated text."
)

# ---- Settings > Subtitles -------------------------------------------------------------------------------------------

GROUP_TITLE = "Picture subtitles (OCR)"
GROUP_ABOUT = "Subtitle tracks that are pictures (PGS, VobSub, DVB) are read into text before they are translated."
MODEL_LABEL = "Read with:"
MODEL_TIP = ("The models on this list run on this computer, offline, and are downloaded on first use. Automatic picks one "
             "for the language of the subtitles. Vision Keys sends each picture to a vision model: the entries of that key "
             "pool, or the main model while the pool is off.")
LANGUAGE_LABEL = "Subtitle language:"
LANGUAGE_TIP = "For the automatic model. Auto-detect uses the language the track says, or finds it in the pictures."
DETECTOR_LABEL = "Find the text lines first"
DETECTOR_TIP = ("A small detector (5 MB) finds the lines in each picture. Off: the picture is cut into lines at its empty "
                "rows. Used by the models that run on this computer.")
PINYIN_LABEL = "Leave out pinyin lines"
ROMANIZATION_LABEL = "Leave out romanization lines"
READINGS_TIP = "Only in pictures that also have Chinese, Japanese or Korean text, so subtitles in other languages stay whole."
FLATTEN_LABEL = "Dark text on white"
FLATTEN_TIP = "Subtitles are mostly white letters on nothing; OCR reads dark letters on white better."
PROMPTS_LABEL = "OCR prompts"
PROMPTS_BUTTON = "📝 Prompts"
SYSTEM_PROMPT_LABEL = "System prompt:"
USER_PROMPT_LABEL = "User prompt:"
PROMPTS_TIP = ("The system prompt and the user prompt sent with each picture, exactly as they are written here. For Vision Keys: "
               "the models that run on this computer read without a prompt.")
WORKERS_LABEL = "Pictures at once:"
WORKERS_TIP = "How many pictures are sent at the same time. For Vision Keys."
DELAY_LABEL = "Delay between requests (s):"
DELAY_TIP = "The wait between two pictures. For Vision Keys."
CUSTOM_LABEL = "Model from Hugging Face…"
CUSTOM_HINT = "owner/name or owner/name/folder (a PP-OCR text recognizer as ONNX)"
KEYS_BUTTON = "🔑 Vision Keys"
RESET_BUTTON = "Reset to default"

AUTO_LABEL = "Automatic (by language, on this computer)"
POOL_LABEL = "Vision Keys (every entry)"

#: ``video_ocr_language``
LANGUAGES = (("auto", "Auto-detect"), ("korean", "Korean"), ("japanese", "Japanese"),
             ("chinese-simplified", "Chinese (Simplified)"), ("chinese-traditional", "Chinese (Traditional)"),
             ("english", "English"), ("latin", "Latin: French, German, Spanish..."),
             ("cyrillic", "Cyrillic: Russian, Ukrainian..."), ("arabic", "Arabic"), ("greek", "Greek"),
             ("thai", "Thai"), ("devanagari", "Devanagari: Hindi, Marathi..."), ("tamil", "Tamil"),
             ("telugu", "Telugu"))
#: The model the automatic choice uses (ocrrr's ``auto_model_key``).
AUTO_MODELS = {"korean": "qota", "japanese": "qota", "chinese-simplified": "ppocrv5-chinese",
               "chinese-traditional": "ppocrv5-chinese", "english": "ppocrv5-english", "latin": "ppocrv5-latin",
               "cyrillic": "ppocrv5-cyrillic", "arabic": "ppocrv5-arabic", "greek": "ppocrv5-greek",
               "thai": "ppocrv5-thai", "devanagari": "ppocrv5-devanagari", "tamil": "ppocrv5-tamil",
               "telugu": "ppocrv5-telugu"}
#: A track's language -> the language above. Left out: languages without a model (Hebrew, Bengali...) and those with
#: letters their script's model doesn't know (Vietnamese, Romanian, Serbian, Kazakh...).
_BY_TRACK = {"ko": "korean", "ja": "japanese", "zh": "chinese-simplified", "en": "english", "el": "greek", "th": "thai",
             "ta": "tamil", "te": "telugu",
             **dict.fromkeys(("ru", "uk", "bg"), "cyrillic"),
             **dict.fromkeys(("ar", "fa", "ur"), "arabic"), **dict.fromkeys(("hi", "mr", "ne"), "devanagari"),
             **dict.fromkeys(("es", "fr", "de", "it", "pt", "tr", "uz", "id", "ms", "fil", "nl", "pl", "sv", "cs",
                              "ca", "hr", "sk", "sl", "hu", "da", "fi", "no", "sw", "af", "zu", "is", "et", "lt", "sq",
                              "bs", "ga", "cy", "eu", "gl", "la"), "latin")}
#: ... and back, for the finished subtitle's language when the pictures told it.
_TO_TRACK = {"korean": "ko", "japanese": "ja", "chinese-simplified": "zh", "chinese-traditional": "zh", "english": "en",
             "arabic": "ar", "greek": "el", "thai": "th", "tamil": "ta", "telugu": "te"}

ERR_RUNTIME = ("Reading picture subtitles on this computer needs \"Manga translation\" under Packages in Settings. "
               "Install it, or choose Vision Keys under Settings > Subtitles.")
ERR_LANGUAGE = ("No model on this computer reads {language} well. Under Settings > Subtitles choose Vision Keys, or a "
                "subtitle language to try anyway.")
ERR_MODEL = "{model} is not a subtitle OCR model. Choose one under Settings > Subtitles."
ERR_CUSTOM_ID = "A model from Hugging Face is written owner/name or owner/name/folder."
ERR_CUSTOM_FILES = ("{repo} has no PP-OCR text recognizer: an .onnx file with a dict .txt, an inference.yml or a "
                    "preprocessor_config.json beside it.")
ERR_NOT_VISION = ("{model} can't read pictures. Picture subtitles need a vision model, for example gemini-2.5-flash, gpt-4o "
                  "or ollamapull/qwen2.5vl.")
ERR_NO_KEYS = ("Vision Keys is on but has no enabled entry that can read pictures. Add a vision model (for example "
               "ollamapull/qwen2.5vl), or turn Vision Keys off to read them with the main model.")
ERR_NO_KEY_FOR = "Vision Keys has no enabled entry with the model {model}."
ERR_KEYS_OFF = ("Vision Keys is off. Turn it on to read picture subtitles with {model}, or choose something else under "
                "Settings > Subtitles.")
SKIPPED = "⏭️ Vision Keys: {model} is skipped for picture subtitles, it can't read pictures"
KEYS_READ = "👁️ Vision Keys: {count} entries read the pictures"
MAIN_MODEL_READS = "👁️ Vision Keys is off: the main model reads the pictures ({model})"
MAIN_KEYS_READ = "👁️ Vision Keys is off: the main API keys read the pictures"


class OcrError(ValueError):
    """A picture could not be read, or nothing here can read it; the text says what to do."""


class Unfinished(OcrError):
    """A model saw the picture and did not finish: cut off, or refused."""


# ---- the settings ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OcrSettings:
    """``model``: ``auto`` | a value of :func:`local_models` | ``hf:owner/name[/folder]`` | ``pool`` (every entry of
    Vision Keys) | ``pool:<model>`` (the entries with that model)."""

    model: str = "auto"
    language: str = "auto"
    use_detector: bool = True
    skip_pinyin: bool = True
    skip_romanization: bool = True
    flatten: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    user_prompt: str = DEFAULT_USER_PROMPT
    workers: int = 4
    api_delay: float = 0.0

    @property
    def uses_keys(self) -> bool:
        return self.model == POOL or self.model.startswith(POOL + ":")

    @property
    def key_model(self) -> str:
        """The model of ``pool:<model>``; "" for every entry."""
        return self.model[len(POOL) + 1:] if self.uses_keys else ""

    def fingerprint(self, asked_language: str = "auto") -> str:
        """What decides the text that comes out: pictures read with other settings are read again. ``asked_language``:
        the video's language in the settings, for a track that doesn't say its own."""
        text = [self.model, self.flatten, self.skip_pinyin, self.skip_romanization]
        text += [self.system_prompt, self.user_prompt] if self.uses_keys else \
            [self.language, self.use_detector, asked_language]
        return hashlib.sha256(json.dumps(text, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load(config: dict) -> OcrSettings:
    language = str(config.get('video_ocr_language', 'auto') or "").strip().lower()
    system = config.get('video_ocr_system_prompt', DEFAULT_SYSTEM_PROMPT)
    user = config.get('video_ocr_user_prompt', DEFAULT_USER_PROMPT)
    return OcrSettings(
        model=str(config.get('video_ocr_model', 'auto') or "").strip() or "auto",
        language=language if language in dict(LANGUAGES) else "auto",
        use_detector=bool(config.get('video_ocr_use_detector', True)),
        skip_pinyin=bool(config.get('video_ocr_skip_pinyin_lines', True)),
        skip_romanization=bool(config.get('video_ocr_skip_romanization_lines', True)),
        flatten=bool(config.get('video_ocr_flatten_to_white', True)),
        system_prompt=DEFAULT_SYSTEM_PROMPT if system is None else str(system),
        user_prompt=DEFAULT_USER_PROMPT if user is None else str(user),
        workers=max(1, min(64, int(_number(config.get('video_ocr_workers', 4), 4)))),
        api_delay=max(0.0, _number(config.get('video_ocr_api_delay', 0.0), 0.0)))


def local_models() -> List[Tuple[str, str]]:
    """``(video_ocr_model value, title with its size)`` of the built-in models, in their order."""
    import manga_models
    return [(spec.selector, f"{spec.title} ({spec.size / 1e6:.0f} MB)")
            for spec in manga_models.specs(manga_models.KIND_SUBTITLE_OCR)
            if spec.key != manga_models.SUBTITLE_OCR_DETECTOR]


def _here(text: str) -> str:
    """"this computer" reads "this device" on a phone, like in Transcription Keys."""
    import transcription_core
    return transcription_core.here(text)


def model_choices(config: dict) -> List[Tuple[str, str]]:
    """``(video_ocr_model value, label)`` for Settings: automatic, the local models, Vision Keys and each of its vision
    models, and the user's own choice when it is none of them."""
    rows = [("auto", _here(AUTO_LABEL))] + local_models() + [(POOL, POOL_LABEL)]
    for entry in config.get('qa_scan_keys', []) or ():
        name = str((entry or {}).get("model") or "").strip() if isinstance(entry, dict) else ""
        if name and not vision_refusal(name) and all(value != f"{POOL}:{name}" for value, _label in rows):
            rows.append((f"{POOL}:{name}", f"Vision Keys: {name}"))
    chosen = load(config).model
    if all(value != chosen for value, _label in rows):
        rows.append((chosen, f"Hugging Face: {chosen[len(CUSTOM_PREFIX):]}" if chosen.startswith(CUSTOM_PREFIX) else
                     f"Vision Keys: {chosen[len(POOL) + 1:]} (no entry)" if chosen.startswith(POOL + ":") else chosen))
    return rows


def custom_choice(text: str) -> str:
    """The ``video_ocr_model`` value for a Hugging Face model the user typed; OcrError when it isn't one."""
    repo, folder = parse_custom(text)
    return CUSTOM_PREFIX + repo + (f"/{folder}" if folder else "")


# ---- models that can read pictures --------------------------------------------------------------------------------

_VISION = re.compile(r"vision|(?<![a-z])vl|vl(?![a-z])|\dv(?![a-z])|llava|ocr|pixtral|omni|multimodal|janus|moondream")
#: Model families that take text only. A model that isn't known here is allowed: its service answers for itself.
_TEXT_ONLY = re.compile(
    r"^(?:(?:open-?)?(?:mixtral|mistral-7b|mistral-nemo|codestral|devstral)|deepseek|gpt-3|gpt-oss|gpt-4(?:-32k|-0314|-0613)?$"
    r"|o1-(?:mini|preview)|o3-mini|davinci|babbage|claude-(?:2|instant)|(?:meta-)?llama-?(?:2|3(?:[.-][123])?)(?![\d.])"
    r"|qwen-?(?:1\.5|2|2\.5|3)(?![\d.])|qwq|codeqwen|gemma-?(?:2|7b|2b|:|$)|gemma-?3[:-](?:270m|1b)|codegemma|codellama"
    r"|phi-?[1-4]|glm-[45]|chatglm|kimi-k2(?![.\d])|minimax-(?:m|text)|command|c4ai|aya(?!-vision)|granite|sakura|nllb|madlad"
    r"|yi-|vicuna|tinyllama|falcon|grok-(?:3|code)|grok-2)"
    r"|whisper|voxtral|transcribe|(?:^|-)tts|embed|rerank|^dall-e|^deepl|google-translate")


def vision_refusal(model: Any) -> str:
    """Why this model can't read picture subtitles; "" when it can (or isn't known)."""
    name = str(model or "").strip()
    if not name:
        return ""
    last = name.lower().rstrip("/").split("/")[-1]
    if _VISION.search(last):
        return ""
    return ERR_NOT_VISION.format(model=name) if _TEXT_ONLY.search(last) else ""


def vision_entries(keys: Any, model: str = "") -> List[dict]:
    """The entries that read pictures: vision models, and with ``model`` only the entries of that one."""
    keys = [key for key in keys or () if isinstance(key, dict)]
    left_out = unusable_entries(keys, model)
    return [key for number, key in enumerate(keys) if number not in left_out]


def unusable_entries(keys: Sequence[Any], model: str = "") -> set:
    """The places of the entries (of the settings, or of a pool) that :func:`vision_entries` leaves out."""
    names = [str((key.get("model") if isinstance(key, dict) else getattr(key, "model", "")) or "").strip() for key in keys]
    return {number for number, name in enumerate(names) if vision_refusal(name) or (model and name != model)}


def no_entry_message(model: str = "") -> str:
    return ERR_NO_KEY_FOR.format(model=model) if model else ERR_NO_KEYS


def configure_key_pool(config: dict, settings: OcrSettings, log: Callable[[str], Any] = print, model: str = "") -> None:
    """Get Vision Keys ready for a run and say who reads the pictures. As for every image OCR: on without an entry that
    can read is an OcrError, off leaves the pictures to the main ``model`` (or the main keys). An entry chosen by name
    needs the pool on. The run's environment has the same keys (``run_env``)."""
    from key_contexts import key_enabled_for_context
    from unified_api_client import UnifiedClient
    keys = [key for key in config.get(KEYS) or () if isinstance(key, dict)]
    if not config.get(TOGGLE):
        if settings.key_model:
            raise OcrError(ERR_KEYS_OFF.format(model=settings.key_model))
        UnifiedClient.clear_in_memory_vision_keys()
        log(MAIN_KEYS_READ if config.get('use_multi_api_keys') and config.get('multi_api_keys')
            else MAIN_MODEL_READS.format(model=model))
        return
    enabled = [key for key in keys if key_enabled_for_context(key, CONTEXT, include_schedule=False)]
    if not settings.key_model:
        for name in dict.fromkeys(str(key.get("model") or "").strip() for key in enabled):
            if vision_refusal(name):
                log(SKIPPED.format(model=name))
    readers = vision_entries(enabled, settings.key_model)
    if not readers:
        raise OcrError(no_entry_message(settings.key_model))
    UnifiedClient.set_in_memory_vision_keys(
        keys, force_rotation=config.get("force_key_rotation", True), rotation_frequency=config.get("rotation_frequency", 1))
    log(KEYS_READ.format(count=len(readers)))


def finished(reason: Any) -> bool:
    """The model says that it ended by itself. An empty answer is then "no text in this picture" (a logo, a note)."""
    return str(reason or "").strip().lower() in ("stop", "end_turn", "stop_sequence", "completed", "complete", "eos")


def answer(result: Any) -> str:
    """The text of a client's ``(content, finish_reason)``, "" for a picture without text; OcrError when the model did
    not read the whole picture."""
    content, given = result
    text, reason = str(content or "").strip(), str(given or "stop").lower()
    if reason in ("length", "incomplete", "max_tokens"):
        raise Unfinished("the answer was cut off")
    if any(word in reason for word in ("filter", "safety", "prohibited", "refusal")):
        raise Unfinished("the service refused the picture")
    if reason in ("error", "other_error", "cancelled", "timeout") or not (text or finished(given)):
        raise OcrError("the model sent no text")
    return text


def messages(system_prompt: str, user_prompt: str) -> List[dict]:
    """What is sent with a picture: the two prompts as they are. An empty system prompt is left out."""
    rows = [{"role": "system", "content": system_prompt}] if system_prompt.strip() else []
    return rows + [{"role": "user", "content": user_prompt}]


# ---- the answer -----------------------------------------------------------------------------------------------------

_CJK = r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3\uf900-\ufaff"
_TONES = "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüĀÁǍÀĒÉĚÈĪÍǏÌŌÓǑÒŪÚǓÙǕǗǙǛÜ"
_READING = re.compile(f"[{_CJK}\\d]")
_PUNCTUATION = re.compile(r"""[\s,.;:'"!?()\[\]{}<>/\\|_~`^+\-]+""")
_PINYIN = frozenset("""
    a ai an ang ao ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu ca cai can cang cao ce cen
    ceng cha chai chan chang chao che chen cheng chi chong chou chu chuai chuan chuang chui chun chuo ci cong
    cou cu cuan cui cun cuo da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou du duan
    dui dun duo e ei en eng er fa fan fang fei fen feng fo fou fu ga gai gan gang gao ge gei gen geng gong gou
    gu gua guai guan guang gui gun guo ha hai han hang hao he hei hen heng hong hou hu hua huai huan huang hui
    hun huo ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun ka kai kan kang kao ke ken keng kong
    kou ku kua kuai kuan kuang kui kun kuo la lai lan lang lao le lei leng li lia lian liang liao lie lin ling
    liu lo long lou lu luan lue lun luo lv lü ma mai man mang mao me mei men meng mi mian miao mie min ming miu
    mo mou mu na nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nue nuo
    nv nü o ou pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu qi qia qian qiang qiao qie
    qin qing qiong qiu qu quan que qun ran rang rao re ren reng ri rong rou ru ruan rui run ruo sa sai san sang
    sao se sen seng sha shai shan shang shao she shen sheng shi shou shu shua shuai shuan shuang shui shun shuo
    si song sou su suan sui sun suo ta tai tan tang tao te teng ti tian tiao tie ting tong tou tu tuan tui tun
    tuo wa wai wan wang wei wen weng wo wu xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun ya yan
    yang yao ye yi yin ying yo yong you yu yuan yue yun za zai zan zang zao ze zei zen zeng zha zhai zhan zhang
    zhao zhe zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui zun
    zuo
""".split())


def is_pinyin_line(line: str) -> bool:
    """A pinyin reading: no Chinese and no digits, with tone marks or mostly valid syllables."""
    if _READING.search(line):
        return False
    tokens = re.findall("[a-zü]+", line.lower().replace("u:", "ü").replace("v", "ü"))
    if not tokens:
        return False
    return bool(re.search(f"[{_TONES}]", line)) or sum(t in _PINYIN for t in tokens) / len(tokens) >= 0.75


def is_romanization_line(line: str) -> bool:
    """A Latin reading (romaji...): two or more words of mostly plain letters."""
    letters = len(re.findall("[A-Za-z]", line))
    if _READING.search(line) or letters < 3:
        return False
    meaningful = _PUNCTUATION.sub("", line)
    return letters / max(1, len(meaningful)) >= 0.75 and len(re.findall(f"[A-Za-z{_TONES}]+", line)) >= 2


def clean_text(text: Any, skip_pinyin: bool = True, skip_romanization: bool = True) -> str:
    """The subtitle's lines without empty ones, code fences and, beside Chinese, Japanese or Korean text, its readings.
    A bare "no" (a vision model's word for a picture without text) is nothing."""
    lines = [" ".join(line.split()) for line in str(text or "").splitlines()]
    lines = [line for line in lines if line and not line.startswith("```")]
    if len(lines) == 1 and lines[0].lower() == "no":
        return ""
    if any(re.search(f"[{_CJK}]", line) for line in lines):
        lines = [line for line in lines if not (skip_pinyin and is_pinyin_line(line))
                 and not (skip_romanization and is_romanization_line(line))]
    return "\n".join(lines)


# ---- the picture ----------------------------------------------------------------------------------------------------

_MARGIN = 24


def load_picture(path: str, flatten: bool = True) -> Any:
    """The picture as a Pillow image a model can read: dark text on white, or (``flatten`` off) on black as a player
    shows it."""
    from PIL import Image, ImageChops, ImageFilter, ImageOps, ImageStat
    with Image.open(path) as source:
        image = ImageOps.expand(source.convert("RGBA"), _MARGIN, (0, 0, 0, 0))
    alpha = image.getchannel("A")
    if not flatten:
        black = Image.new("RGB", image.size)
        black.paste(image.convert("RGB"), mask=alpha)
        return black
    light = image.convert("RGB").convert("L")
    opaque = alpha.point(lambda value: 255 if value >= 128 else 0)
    counts = light.histogram(opaque)
    share = sum(counts[128:]) / max(1, sum(counts))
    edge = ImageChops.subtract(opaque, opaque.filter(ImageFilter.MinFilter(3)))
    # the letters' outline: it must disappear into the background, or the letters look hollow
    dark_edge = ImageStat.Stat(light, edge).mean[0] < 128 if edge.getbbox() else True
    if share > 0.95 or (share >= 0.05 and dark_edge):   # light letters: on black, then turned around
        return ImageOps.invert(ImageChops.multiply(light, alpha))
    return ImageOps.invert(ImageChops.multiply(ImageOps.invert(light), alpha))


def picture_bytes(path: str, flatten: bool = True) -> bytes:
    """The PNG sent to a vision model (``flatten`` off: the picture as it is in the video)."""
    if not flatten:
        with open(path, "rb") as source:
            return source.read()
    out = io.BytesIO()
    load_picture(path).save(out, "PNG")
    return out.getvalue()


# ---- reading on this computer ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def tall(self) -> bool:
        return self.bottom - self.top > 1.5 * (self.right - self.left)


#: Lines read with a lower mean character score are not text (RapidOCR's own limit).
MIN_SCORE = 0.5


def line_boxes(boxes: Iterable[Box]) -> List[Box]:
    """The boxes to read, in reading order, from the detector's: those side by side are one line (a recognizer reads a
    whole line better than its words), except across a wide gap. Columns of vertical text go from the right to the
    left."""
    boxes = list(boxes)
    if sum(box.tall for box in boxes) * 2 > len(boxes) and max(b.bottom - b.top for b in boxes) >= 60:
        return sorted(boxes, key=lambda box: -box.right)
    rows: List[List[Box]] = []
    for box in sorted(boxes, key=lambda b: b.top + b.bottom):
        row = rows[-1] if rows else []
        top, bottom = (min(b.top for b in row), max(b.bottom for b in row)) if row else (0.0, 0.0)
        if row and min(bottom, box.bottom) - max(top, box.top) >= 0.5 * min(bottom - top, box.bottom - box.top):
            row.append(box)
        else:
            rows.append([box])
    lines = []
    for row in rows:
        row.sort(key=lambda b: b.left)
        height = max(b.bottom for b in row) - min(b.top for b in row)
        joined = row[:1]
        for box in row[1:]:
            last = joined[-1]
            if box.left - last.right <= 2 * height:
                joined[-1] = Box(last.left, min(last.top, box.top), max(last.right, box.right),
                                 max(last.bottom, box.bottom))
            else:
                joined.append(box)
        lines += joined
    return lines


def text_bands(ink: Sequence[int]) -> List[Tuple[int, int]]:
    """``(top, bottom)`` of the text lines from the number of dark pixels in each row; a thin band (dots, accents,
    furigana) belongs to its nearest line."""
    bands, start = [], None
    for number, count in enumerate([*ink, 0]):
        if count and start is None:
            start = number
        elif not count and start is not None:
            bands.append((start, number))
            start = None
    while len(bands) > 1:
        tallest = max(bottom - top for top, bottom in bands)
        thin = next((n for n, (top, bottom) in enumerate(bands) if bottom - top < 0.45 * tallest), None)
        if thin is None:
            break
        above = bands[thin][0] - bands[thin - 1][1] if thin else None
        below = bands[thin + 1][0] - bands[thin][1] if thin + 1 < len(bands) else None
        other = thin - 1 if below is None or (above is not None and above < below) else thin
        bands[other:other + 2] = [(bands[other][0], bands[other + 1][1])]
    return bands


def runtime_missing() -> str:
    """:data:`ERR_RUNTIME` when the libraries that run the models are not here, else ""."""
    try:
        found = all(importlib.util.find_spec(name) for name in ("numpy", "cv2", "onnxruntime", "rapidocr_onnxruntime"))
    except (ImportError, ValueError):
        found = False
    return "" if found else _here(ERR_RUNTIME)


#: The detector overlooked something (a short word) when more than this share of the ink is outside its boxes.
MISSED = 0.03


class LocalReader:
    """One PP-OCR recognizer with the detector. Without it, and where it overlooked a part, the picture is cut into lines
    at its empty rows."""

    def __init__(self, model_path: str, characters_path: str, detector_path: str, use_detector: bool = True,
                 flatten: bool = True):
        import ppocr_engine
        self._engine = ppocr_engine.build_ppocr_engine(detector_path, model_path,
                                                       ppocr_engine.characters(characters_path))
        self._use_detector, self._flatten = use_detector, flatten
        self._lock = threading.Lock()

    def _boxes(self, picture: Any) -> List[Box]:
        import numpy
        import ppocr_engine
        level = picture.max(axis=2)
        dark = level < 160 if self._flatten else level > 95
        if self._use_detector:
            found = [Box(min(x for x, _y in box), min(y for _x, y in box), max(x for x, _y in box),
                         max(y for _x, y in box)) for box in ppocr_engine.detect(self._engine, picture)]
            left = dark.copy()
            for box in found:
                left[max(0, int(box.top) - 6):int(box.bottom) + 7, max(0, int(box.left) - 6):int(box.right) + 7] = False
            if found and left.sum() <= MISSED * dark.sum():
                return line_boxes(found)
        boxes = []
        for top, bottom in text_bands(dark.sum(axis=1).tolist()):
            columns = numpy.flatnonzero(dark[top:bottom].any(axis=0))
            boxes.append(Box(int(columns[0]) - 8, top - 4, int(columns[-1]) + 9, bottom + 4))
        return boxes

    def lines(self, path: str) -> List[Tuple[str, float]]:
        """``(text, mean character score)`` of every line."""
        import numpy
        import ppocr_engine
        picture = numpy.array(load_picture(path, self._flatten).convert("RGB"))[:, :, ::-1].copy()
        with self._lock:
            crops = []
            for box in self._boxes(picture):
                crop = picture[max(0, int(box.top)):int(box.bottom) + 1, max(0, int(box.left)):int(box.right) + 1]
                crops.append(numpy.rot90(crop).copy() if box.tall and box.bottom - box.top >= 60 else crop)
            if not crops:
                return []
            rows = [list(row)[:2] for row in ppocr_engine.recognizer(self._engine)(crops)[0]]
            ppocr_engine.scores(self._engine, rows)
        return [(str(text).strip(), float(score)) for text, score in rows]

    def read(self, path: str) -> str:
        return "\n".join(text for text, score in self.lines(path) if text and score >= MIN_SCORE)


# ---- which model reads ----------------------------------------------------------------------------------------------

def track_language(language: Any) -> str:
    """The value of :data:`LANGUAGES` for a track's language: "auto" when it doesn't say; OcrError when no local model
    reads it."""
    code = video_media.language_code(language)
    if not code:
        return "auto"
    if code not in _BY_TRACK:
        name = next((row[2] for row in video_media.LANGUAGES if row[0] == code), str(language))
        raise OcrError(_here(ERR_LANGUAGE).format(language=name))
    return _BY_TRACK[code]


def language_of(value: str) -> str:
    """The subtitle language (``ja``) of a value of :data:`LANGUAGES`; "" when it stands for several."""
    return _TO_TRACK.get(value, "")


#: A probe that reads with this mean score or a higher one knows the script.
_CONFIDENT = 0.9
_SCRIPTS = (("korean", "\uac00-\ud7a3"), ("japanese", "\u3040-\u30ff"), ("chinese-simplified", "\u3400-\u9fff"),
            ("cyrillic", "\u0400-\u04ff"), ("arabic", "\u0600-\u06ff"), ("greek", "\u0370-\u03ff"),
            ("thai", "\u0e00-\u0e7f"), ("devanagari", "\u0900-\u097f"), ("tamil", "\u0b80-\u0bff"),
            ("telugu", "\u0c00-\u0c7f"))


def script_language(text: str) -> str:
    """The language of :data:`LANGUAGES` a text's letters belong to; "" without letters. Latin letters are English until
    one has an accent; a tenth of kana among Chinese characters is Japanese. One Chinese, Japanese or Korean character
    counts as three letters: a line of those often has a Latin name in it."""
    counts = {name: len(re.findall(f"[{letters}]", text)) for name, letters in _SCRIPTS}
    latin = len(re.findall("[A-Za-z\u00c0-\u024f\u1e00-\u1eff]", text))
    if counts["japanese"] and counts["japanese"] * 9 >= counts["chinese-simplified"]:
        counts["japanese"] += counts.pop("chinese-simplified")
    for name in ("korean", "japanese", "chinese-simplified"):
        counts[name] = 3 * counts.get(name, 0)
    best = max(counts, key=lambda name: counts[name])
    if latin > counts[best]:
        return "latin" if re.search("[\u00c0-\u024f\u1e00-\u1eff]", text) else "english"
    return best if counts[best] else ""


def detect_language(read: Callable[[str], List[Tuple[str, float]]]) -> str:
    """The language of the sampled pictures. ``read(model value) -> lines`` reads them all with one model. Qota-OCR
    (Korean, Japanese, Chinese, English) and the Latin model are tried first. They also "read" Russian and Greek as
    look-alike Latin letters, so those two have a say in Latin text; the other scripts only when nothing is certain."""
    def probe(model: str) -> Tuple[float, str]:
        lines = [(text, score) for text, score in read(model) if text.strip()]
        weight = sum(len(text) for text, _score in lines)
        return (sum(score * len(text) for text, score in lines) / weight if weight else 0.0,
                "\n".join(text for text, _score in lines))

    score, text = max((probe(model) for model in ("qota", "ppocrv5-latin")), key=lambda row: row[0])
    language = script_language(text)
    if language in ("", "english", "latin"):
        others = ("arabic", "thai", "devanagari", "tamil", "telugu") if score < _CONFIDENT else ()
        for name in ("cyrillic", "greek", *others):
            found, words = probe(AUTO_MODELS[name])
            if found > score and script_language(words) == name:
                score, language = found, name
    return language or "english"


def sample(paths: Sequence[str], count: int = 6) -> List[str]:
    """``count`` pictures spread evenly over the video."""
    if len(paths) <= count:
        return list(paths)
    return [paths[int((n + 0.5) * len(paths) / count)] for n in range(count)]


# ---- a recognizer from Hugging Face -----------------------------------------------------------------------------------

def parse_custom(text: Any) -> Tuple[str, str]:
    """``(owner/name, folder)`` of an id or a huggingface.co address; OcrError for anything else."""
    text = re.sub(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/", "", str(text or "").strip())
    text = (text[len(CUSTOM_PREFIX):] if text.startswith(CUSTOM_PREFIX) else text).strip("/")
    parts = text.split("/")
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        del parts[2:4]
    if len(parts) < 2 or any(part in ("", ".", "..") for part in parts) \
            or not all(re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in parts[:2]) or "\\" in text:
        raise OcrError(ERR_CUSTOM_ID)
    return "/".join(parts[:2]), "/".join(parts[2:])


def pick_custom_files(names: Sequence[str], folder: str = "") -> Tuple[str, str]:
    """``(recognizer, characters)`` among a repository's files: the .onnx in ``folder`` whose name says "rec" (never a
    detector or classifier), then the shortest path; the characters nearest to it. ("", "") when there is none."""
    inside = [name for name in names if not folder or name == folder or name.startswith(folder + "/")]
    models = [name for name in inside if name.lower().endswith(".onnx")
              and not re.search(r"(?:^|[/_.-])(?:det|cls)(?:[/_.-]|$)", name.lower())]

    def is_characters(name: str) -> bool:
        base = name.rsplit("/", 1)[-1].lower()
        return base in ("preprocessor_config.json", "inference.yml", "inference.yaml") \
            or (base.endswith(".txt") and ("dict" in base or "keys" in base or "char" in base))

    for model in sorted(models, key=lambda n: ("rec" not in n.lower(), n.count("/"), len(n), n)):
        at = model.rpartition("/")[0]
        while True:
            near = sorted((n for n in names if n.rpartition("/")[0] == at and is_characters(n)),
                          key=lambda n: (not n.lower().endswith(".txt"), len(n), n))
            if near:
                return model, near[0]
            if not at:
                break
            at = at.rpartition("/")[0]
    return "", ""


def _custom_folder(repo: str, folder: str) -> str:
    import manga_models
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{repo}/{folder}".strip("/"))
    return os.path.join(manga_models.cache_dir("ONNX_CACHE_DIR"), "subtitle_ocr", f"custom-{name}")


def _download_custom(repo: str, folder: str, log: Callable[[str], Any], cancel: Any) -> Tuple[str, str]:
    """The files of a recognizer from Hugging Face: checked against the listing (SHA-256 of the model, Git's hash of a
    small file) and kept; no network when they are here."""
    import manga_models
    import verified_download
    place = _custom_folder(repo, folder)
    listed = os.path.join(place, "files.json")
    try:
        with open(listed, "r", encoding="utf-8") as source:
            paths = [os.path.join(place, os.path.basename(name)) for name in json.load(source)]
        if len(paths) == 2 and all(os.path.isfile(path) for path in paths):
            return paths[0], paths[1]
    except (OSError, ValueError, TypeError):
        pass
    endpoint = (os.environ.get("HF_ENDPOINT", "").strip() or manga_models.HF_ENDPOINT_DEFAULT).rstrip("/")

    def fetch(url: str, limit: int) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": manga_models.USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as answer:
            data = answer.read(limit + 1)
        if len(data) > limit:
            raise OcrError(ERR_CUSTOM_FILES.format(repo=repo))
        return data

    try:
        info = json.loads(fetch(f"{endpoint}/api/models/{repo}?blobs=true", 20_000_000))
        files = {str(row.get("rfilename") or ""): row for row in info.get("siblings") or ()}
        model, characters = pick_custom_files(list(files), folder)
        if not model:
            raise OcrError(ERR_CUSTOM_FILES.format(repo=repo))
        revision, os_name = str(info.get("sha") or "main"), {model: "rec.onnx", characters: os.path.basename(characters)}
        os.makedirs(place, exist_ok=True)
        for name in (characters, model):
            row, target = files[name], os.path.join(place, os_name[name])
            url = f"{endpoint}/{repo}/resolve/{urllib.parse.quote(revision)}/{urllib.parse.quote(name)}"
            sha256 = (row.get("lfs") or {}).get("sha256")
            size = int(row.get("size") or 0)
            if sha256:
                log(f"📥 Downloading {repo}/{name} ({size / 1e6:.0f} MB)...")
                verified_download.download_file(os.path.basename(name), name, size, sha256, target, url, cancel=cancel)
                continue
            data = fetch(url, 5_000_000)
            if row.get("blobId") and hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != row["blobId"]:
                raise OcrError(f"{repo}/{name} did not arrive whole. Try again.")
            with open(target + ".partial", "wb") as out:
                out.write(data)
            os.replace(target + ".partial", target)
        with open(listed, "w", encoding="utf-8") as out:
            json.dump([os_name[model], os_name[characters]], out)
        return os.path.join(place, os_name[model]), os.path.join(place, os_name[characters])
    except (OSError, ValueError) as exc:
        if isinstance(exc, OcrError):
            raise
        raise OcrError(f"{repo} could not be downloaded from Hugging Face: {exc}") from exc


# ---- a reader for a run -----------------------------------------------------------------------------------------------

def _model_files(value: str, log: Callable[[str], Any], cancel: Any) -> Tuple[str, str]:
    """``(recognizer, characters)`` of a local model, downloaded when they are not here yet."""
    import manga_models
    if value.startswith(CUSTOM_PREFIX):
        return _download_custom(*parse_custom(value), log, cancel)
    spec = manga_models.subtitle_ocr_spec(value)
    if spec is None:
        raise OcrError(ERR_MODEL.format(model=value))
    return _registered(spec, log, cancel), manga_models.model_path(spec.companions[0])


def _registered(spec: Any, log: Callable[[str], Any], cancel: Any) -> str:
    import manga_models
    if not manga_models.is_installed(spec):
        log(f"📥 Downloading {spec.title} ({spec.size / 1e6:.0f} MB)...")
        try:
            manga_models.ensure([spec], cancel=cancel)
        except manga_models.DownloadCancelled as exc:
            raise video_media.MediaCancelled(video_media.ERR_STOPPED) from exc
        except manga_models.ModelDownloadError as exc:
            raise OcrError(f"{spec.title} could not be downloaded: {exc}") from exc
    return manga_models.model_path(spec)


def open_local(settings: OcrSettings, language: Any, pictures: Sequence[str], log: Callable[[str], Any] = print,
               cancel: Any = None) -> Tuple[LocalReader, str]:
    """``(reader, the subtitles' language)`` for a run that reads on this computer. ``language``: what the track says;
    ``pictures``: the files, for finding it out."""
    import manga_models
    missing = runtime_missing()
    if missing:
        raise OcrError(missing)
    value, found = settings.model, video_media.language_code(language)
    detector = _registered(manga_models.get_spec(manga_models.SUBTITLE_OCR_DETECTOR), log, cancel)
    readers: Dict[str, LocalReader] = {}

    def reader(model: str) -> LocalReader:
        if model not in readers:
            files = _model_files(model, log, cancel)
            readers[model] = LocalReader(*files, detector, settings.use_detector, settings.flatten)
        return readers[model]

    if value == "auto":
        chosen = settings.language if settings.language != "auto" else track_language(language)
        if chosen == "auto":
            some = sample(pictures)

            def read(model: str) -> List[Tuple[str, float]]:
                lines: List[Tuple[str, float]] = []
                for path in some:
                    if video_media.cancelled(cancel):
                        raise video_media.MediaCancelled(video_media.ERR_STOPPED)
                    lines += reader(model).lines(path)
                return lines

            log("🔎 The track doesn't say its language; looking at a few pictures...")
            chosen = detect_language(read)
            log(f"🔎 Language of the pictures: {dict(LANGUAGES)[chosen]}")
        value = AUTO_MODELS[chosen]
        found = found or language_of(chosen)
    return reader(value), found
