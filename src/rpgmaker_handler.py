
from safe_image import open_image
# rpgmaker_handler.py - GTool: RPG Maker Translation Engine
# Detects RPG Maker version, extracts translatable text, sends through
# Glossarion's translation pipeline, and patches translations back.
import os
# Multi-instance: an instance >= 2 keeps its payload folders under Payloads/Instance N
from instance_plan import instance_payloads_dir
import sys
import json
import re
import shutil
import time
import hashlib
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
import base64
import glob
import fnmatch

# RPG Maker MV/MZ event command codes that contain translatable text
_DIALOG_CODES = {401, 405}  # Show Text, Show Scrolling Text
_CHOICE_CODE = 102           # Show Choices
_COND_CODE = 111             # Conditional Branch
_NAME_CODE = 320             # Change Name (rare)
_NICKNAME_CODE = 324         # Change Nickname
_PROFILE_CODE = 325          # Change Profile
_PLUGIN_MV_CODE = 356        # Plugin Command (MV): one "Command arg arg" line
_PLUGIN_MZ_CODE = 357        # Plugin Command (MZ): [plugin, command, label, args]
_SCRIPT_CODES = {111, 122, 355, 655}  # Conditional Branch, Control Variables, Script: may hold script code

# Data files that contain translatable fields
_DB_FILES = [
    "Actors.json", "Armors.json", "Classes.json", "CommonEvents.json",
    "Enemies.json", "Items.json", "Skills.json", "States.json",
    "System.json", "Weapons.json",
]

# Fields to extract from database entries
_TRANSLATABLE_FIELDS = ["name", "description", "message1", "message2",
                        "message3", "message4", "nickname", "profile"]

# System.json specific translatable paths
_SYSTEM_FIELDS = ["gameTitle"]
# Name lists of System.json the engine itself shows (Equip screen, skill command names)
_SYSTEM_NAME_LISTS = ["equipTypes", "skillTypes"]
_SYSTEM_TERMS_FIELDS = [
    "basic", "commands", "params", "messages"
]


class RPGMakerVersion:
    MV = "mv"
    MZ = "mz"
    VX_ACE = "vxace"
    VX = "vx"
    XP = "xp"
    RM2K3 = "rm2k3"
    UNKNOWN = "unknown"


def detect_version(game_dir: str) -> Tuple[str, str]:
    """Detect RPG Maker version and return (version, data_dir_path).

    Checks for signature files/folders near the game executable.
    """
    # MV: www/data/ or www/js/
    www_data = os.path.join(game_dir, "www", "data")
    if os.path.isdir(www_data):
        # Check for MZ vs MV - MZ has effekseer or rmmz in js
        js_dir = os.path.join(game_dir, "www", "js")
        if os.path.isdir(js_dir):
            for f in os.listdir(js_dir):
                if "rmmz" in f.lower():
                    return RPGMakerVersion.MZ, www_data
        return RPGMakerVersion.MV, www_data

    # MZ (newer layout): data/ directly alongside exe
    direct_data = os.path.join(game_dir, "data")
    if os.path.isdir(direct_data):
        # Verify it has RPG Maker JSON files
        for f in os.listdir(direct_data):
            if f.endswith(".json") and f in _DB_FILES + ["Map001.json"]:
                # Check for MZ indicators
                js_dir = os.path.join(game_dir, "js")
                if os.path.isdir(js_dir):
                    for jf in os.listdir(js_dir):
                        if "rmmz" in jf.lower():
                            return RPGMakerVersion.MZ, direct_data
                return RPGMakerVersion.MV, direct_data

    # VX Ace / VX / XP: Data/*.rvdata2 or *.rvdata or *.rxdata
    vxa_data = os.path.join(game_dir, "Data")
    if os.path.isdir(vxa_data):
        files = os.listdir(vxa_data)
        for f in files:
            if f.endswith(".rvdata2"):
                return RPGMakerVersion.VX_ACE, vxa_data
        for f in files:
            if f.endswith(".rvdata"):
                return RPGMakerVersion.VX, vxa_data
        for f in files:
            if f.endswith(".rxdata"):
                return RPGMakerVersion.XP, vxa_data

    # RPG Maker 2000/2003: root dir contains RPG_RT.ldb
    for f in os.listdir(game_dir):
        if f.lower() == "rpg_rt.ldb":
            return RPGMakerVersion.RM2K3, game_dir

    return RPGMakerVersion.UNKNOWN, ""


def _is_translatable(text: str) -> bool:
    """Check if a string is worth translating (non-empty, has real text)."""
    if not text or not text.strip():
        return False
    # Skip pure numbers, control codes, filenames
    stripped = text.strip()
    if stripped.isdigit():
        return False
    if re.match(r'^[A-Za-z0-9_./\\]+\.(png|ogg|mp3|wav|m4a)$', stripped):
        return False
    # Skip very short strings that are just punctuation
    if len(stripped) <= 1 and not stripped.isalpha():
        return False
    # Skip strings that are ONLY plugin/meta tags (e.g. <srpgReactionSkill:1>)
    # These are machine-readable and must not be translated.
    tag_stripped = re.sub(r'<[^>]+>', '', stripped).strip()
    if not tag_stripped:
        return False
    # Skip strings that are ONLY RPG Maker escape codes (no real text)
    # Covers: \c[N], \n[N], \V[N], \N[N], \C[N], \I[N], \G, \{, \}, etc.
    # Also catches bare escape codes without brackets: \c, \n, \G, etc.
    code_stripped = re.sub(r'\\+[a-zA-Z]\[\d+\]|\\+[a-zA-Z](?![a-zA-Z])|\\+[{}GS$.|!><^]', '', stripped)
    if not code_stripped.strip():
        return False
    return True


# ------------------------------------------------------------
# Which plugin text is shown to the player
# ------------------------------------------------------------
# Plugin command arguments (codes 356 / 357) and plugin parameters mix display text with file
# names, scenario ids, switch names and script code. Translating one of those breaks the game,
# so a string is only taken when its parameter name or the string itself says it is text.

# Chinese / Japanese / Korean letters
_HAS_CJK = re.compile(
    r'[\u1100-\u11FF\u3040-\u30FF\u3130-\u318F\u3400-\u9FFF\uAC00-\uD7AF\uFF66-\uFF9F]')

# Words of a parameter name ("messageText", "Help_Text"). The last one decides: "eventText" is
# text, "textFile" a file.
_DISPLAY_WORDS = frozenset(
    "text message msg title caption description desc help hint tooltip dialogue dialog sentence "
    "speech subtitle vocab content notice speaker choice line".split())
_TECHNICAL_WORDS = frozenset(
    "id key file filename image img picture pic icon font face sprite sound se bgm bgs me voice "
    "audio music movie video switch variable var script code eval js func function class symbol "
    "scene color colour path folder dir directory event scenario map tag note meta regex pattern "
    "plugin type mode animation motion command url align position layer target condition formula "
    "sort category group parameter param arg arrayfunc arrayeval".split())
_DISPLAY_WORDS_CJK = ("テキスト", "メッセージ", "文章", "文言", "説明", "説明文", "表示名", "タイトル",
                      "文字列", "ヘルプ", "セリフ", "台詞", "텍스트", "메시지", "설명", "文本", "说明", "描述", "标题")
_TECHNICAL_WORDS_CJK = ("ファイル", "画像", "ピクチャ", "スイッチ", "変数", "スクリプト", "フォント", "番号",
                        "識別子", "色", "カラー", "キー", "イベント", "タグ", "フォルダ", "シーン", "パス", "ID",
                        "파일", "이미지", "스위치", "변수", "文件", "图片", "开关", "变量", "脚本")

# A sentence, or text with an escape code: nobody names a switch or a file like that
_SENTENCE = re.compile(r'[。！？!?…「」『』\n]|\\[A-Za-z]+\[\d+\]')
_SCRIPT_CODE = re.compile(
    r'\$(?:game|data|plugin)|\bfunction\s*\(|=>|\bthis\.|\breturn\b[^\n]*;|\b(?:var|let|const)\s+\w+\s*=|'
    r'[=!]==?|&&|\|\||\b\w+\.\w+\(|^\s*//')
_FILE_NAME = re.compile(
    r'^\S*\.(?:png|jpe?g|webp|gif|bmp|svg|ogg|mp3|wav|m4a|mp4|webm|avi|json|js|txt|csv|css|html?|'
    r'ttf|otf|woff2?|rpgmvp|rpgmvo|rpgmvm|png_|ogg_|m4a_|efkefc)$|^(?:www/)?(?:img|audio|movies|fonts|data|js)/',
    re.IGNORECASE)


# The type some plugins (VisuStella MZ) add to a parameter name: "Text:str", "Help:json",
# "List:arraystruct". ":func" and ":eval" stay on the name: they mean script code.
_PARAM_TYPE = re.compile(r':(?:array)?(?:str|json|num|struct)$', re.IGNORECASE)


def _name_words(name: str) -> List[str]:
    """The words of ``messageText``, ``Help_Text``, ``MEVolume``, lower case."""
    return [w.lower() for w in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+', name)]


def _param_kind(name: str) -> str:
    """'display', 'technical' or 'neutral': what a plugin parameter's name says about its value."""
    name = _PARAM_TYPE.sub('', str(name or "").strip())
    if _HAS_CJK.search(name):
        bare = re.sub(r'[\s\d_:：()（）-]+$', '', name)
        for words, kind in ((_DISPLAY_WORDS_CJK, "display"), (_TECHNICAL_WORDS_CJK, "technical")):
            if bare.endswith(words):
                return kind
        return "technical" if any(w in bare for w in _TECHNICAL_WORDS_CJK) else "neutral"
    words = _name_words(name)

    def known(word, group):
        return word in group or (word.endswith("s") and word[:-1] in group)

    if words[-2:] == ["display", "name"]:
        return "display"
    if words and known(words[-1], _DISPLAY_WORDS):
        return "display"
    if any(known(w, _TECHNICAL_WORDS) for w in words):
        return "technical"
    return "neutral"


def _is_display_text(name: str, text: str, refs: "GameReferences" = None) -> bool:
    """Is *text*, the value of the plugin parameter *name*, shown to the player?

    * never: numbers, file names and paths, script code, anything under a technical name
      (id, file, switch, variable, script, image, se, ...);
    * a display name (text, message, title, description, help, ...): yes when it holds CJK letters
      or at least two words, and is not a scenario name;
    * any other name: only a CJK sentence (or text with an escape code) that is not the name of
      something in the game (a scenario, switch, variable, event, map or file).
    """
    if not _is_translatable(text):
        return False
    stripped = text.strip()
    if _FILE_NAME.search(stripped) or _SCRIPT_CODE.search(stripped):
        return False
    kind = _param_kind(name)
    if kind == "technical":
        return False
    has_cjk = bool(_HAS_CJK.search(stripped))
    if kind == "display":
        return ((has_cjk or bool(re.search(r'[A-Za-z]{2,}\s+[A-Za-z]', stripped)))
                and not (refs and refs.is_scenario(stripped)))
    is_sentence = bool(_SENTENCE.search(stripped)) or len(stripped.split()) >= 3
    return has_cjk and is_sentence and not (refs and refs.is_reference(stripped))


_NOT_JSON = object()


def _embedded_json(text: str):
    """The value of a string that holds JSON itself (MZ struct / list / note arguments), or _NOT_JSON."""
    if text[:1] not in '{["':
        return _NOT_JSON
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return _NOT_JSON
    return value if isinstance(value, (dict, list, str)) else _NOT_JSON


def _escape_pointer(part) -> str:
    return str(part).replace("~", "~0").replace("/", "~1").replace("#", "~2")


def _split_pointer(pointer: str) -> List[str]:
    """Parts of a JSON pointer made with _escape_pointer ("~j", the step into embedded JSON, stays)."""
    return [p if p == "~j" else p.replace("~2", "#").replace("~1", "/").replace("~0", "~")
            for p in pointer.split("/")[1:]]


def _iter_param_texts(value, name: str, pointer: str):
    """(innermost parameter name, pointer, text) of every string in a plugin parameter value."""
    if isinstance(value, str):
        inner = _embedded_json(value)
        if inner is _NOT_JSON:
            yield name, pointer, value
        else:
            yield from _iter_param_texts(inner, name, pointer + "/~j")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _iter_param_texts(item, name, f"{pointer}/{i}")
    elif isinstance(value, dict):
        for k, item in value.items():
            yield from _iter_param_texts(item, k, f"{pointer}/{_escape_pointer(k)}")


def _extract_event_strings(commands: list, refs: "GameReferences" = None) -> List[Tuple[str, str]]:
    """Extract translatable strings from RPG Maker event command list.

    Groups consecutive code-401 lines into single message blocks so the AI
    translates each dialog box as one unit instead of line-by-line.
    Script code (355/655), comments (108/408) and the editor's copy of a plugin
    command's arguments (657) are never read. *refs* names what plugin command
    arguments must not touch (see _is_display_text).
    Returns list of (key_suffix, text) tuples.
    """
    results = []
    if not commands:
        return results

    i = 0
    while i < len(commands):
        cmd = commands[i]
        if not isinstance(cmd, dict):
            i += 1
            continue
        code = cmd.get("code", 0)
        params = cmd.get("parameters", [])

        if code in _DIALOG_CODES:
            # Collect ALL consecutive lines of this dialog block
            block_start = i
            lines = []
            while i < len(commands):
                c = commands[i]
                if not isinstance(c, dict) or c.get("code", 0) != code:
                    break
                p = c.get("parameters", [])
                line = p[0] if p and isinstance(p[0], str) else ""
                lines.append(line)
                i += 1
            # Join lines with newline — translate as a single message
            full_text = "\n".join(lines)
            if _is_translatable(full_text):
                # Key encodes the range: cmd_{start}_{end}
                key = f"msg_{block_start}_{block_start + len(lines) - 1}"
                results.append((key, full_text))
            continue

        elif code == 101 and len(params) > 4:
            # MZ Show Text header — params[4] is the speaker name box
            speaker = params[4]
            if isinstance(speaker, str) and _is_translatable(speaker):
                results.append((f"speaker_{i}", speaker))

        elif code == _CHOICE_CODE and params:
            choices = params[0] if isinstance(params[0], list) else []
            for ci, choice in enumerate(choices):
                if isinstance(choice, str) and _is_translatable(choice):
                    results.append((f"choice_{i}_{ci}", choice))

        elif code == _NAME_CODE and len(params) >= 2:
            # Change Name — params = [actor_id, new_name]
            name = params[1]
            if isinstance(name, str) and _is_translatable(name):
                results.append((f"chname_{i}", name))

        elif code == _NICKNAME_CODE and len(params) >= 2:
            # Change Nickname — params = [actor_id, new_nickname]
            nick = params[1]
            if isinstance(nick, str) and _is_translatable(nick):
                results.append((f"chnick_{i}", nick))

        elif code == _PROFILE_CODE and len(params) >= 2:
            # Change Profile — params = [actor_id, new_profile]
            profile = params[1]
            if isinstance(profile, str) and _is_translatable(profile):
                results.append((f"chprofile_{i}", profile))

        elif code == _PLUGIN_MZ_CODE and len(params) >= 4:
            # MZ plugin command — only the arguments, never the plugin / command names
            for name, ptr, text in _iter_param_texts(params[3], "", "/3"):
                if _is_display_text(name, text, refs):
                    results.append((f"plugarg_{i}{ptr}", text))

        elif code == _PLUGIN_MV_CODE and params and isinstance(params[0], str):
            # MV plugin command — "Command arg arg"; the command says what its words are
            tokens = params[0].split(" ")
            for ti, token in enumerate(tokens[1:], 1):
                if _HAS_CJK.search(token) and _is_display_text(tokens[0], token, refs):
                    results.append((f"plugtok_{i}_{ti}", token))

        elif code == _COND_CODE and len(params) >= 4 and params[0] == 4:
            # Conditional Branch subtype 4: Actor name check
            # params = [4, actor_id, condition_type, name_string]
            # condition_type 1 = "Name is" comparison
            if params[2] == 1 and isinstance(params[3], str) and _is_translatable(params[3]):
                results.append((f"cond_{i}", params[3]))

        i += 1

    return results


def extract_map_strings(data_dir: str, log: Callable = print,
                        refs: "GameReferences" = None) -> Dict[str, Dict[str, str]]:
    """Extract all translatable strings from Map*.json files.

    Returns {filename: {key: original_text}} where key encodes location.
    """
    all_strings = {}
    map_files = sorted([f for f in os.listdir(data_dir)
                        if re.match(r'^Map\d+\.json$', f)])
    log(f"🗺️ Found {len(map_files)} map files")

    for mf in map_files:
        path = os.path.join(data_dir, mf)
        try:
            data = _read_game_json(path)[0]
        except Exception as e:
            log(f"⚠️ Failed to read {mf}: {e}")
            continue

        strings = {}
        # Map display name
        display_name = data.get("displayName", "")
        if _is_translatable(display_name):
            strings["displayName"] = display_name

        # Events
        events = data.get("events", [])
        for ev_idx, event in enumerate(events):
            if not event or not isinstance(event, dict):
                continue
            ev_name = event.get("name", "")
            if _is_translatable(ev_name):
                strings[f"event_{ev_idx}_name"] = ev_name

            pages = event.get("pages", [])
            for pg_idx, page in enumerate(pages):
                if not page or not isinstance(page, dict):
                    continue
                cmds = page.get("list", [])
                for key_suffix, text in _extract_event_strings(cmds, refs):
                    key = f"event_{ev_idx}_page_{pg_idx}_{key_suffix}"
                    strings[key] = text

        if strings:
            all_strings[mf] = strings
            log(f"   📄 {mf}: {len(strings)} strings")

    return all_strings


def extract_db_strings(data_dir: str, log: Callable = print,
                       refs: "GameReferences" = None) -> Dict[str, Dict[str, str]]:
    """Extract translatable strings from database JSON files."""
    all_strings = {}

    for db_file in _DB_FILES:
        path = os.path.join(data_dir, db_file)
        if not os.path.exists(path):
            continue
        try:
            data = _read_game_json(path)[0]
        except Exception as e:
            log(f"⚠️ Failed to read {db_file}: {e}")
            continue

        strings = {}

        if db_file == "System.json":
            # System has a unique structure
            for field in _SYSTEM_FIELDS:
                val = data.get(field, "")
                if _is_translatable(val):
                    strings[field] = val
            currency = data.get("currencyUnit", "")
            if isinstance(currency, str) and len(currency.strip()) > 1 and _is_translatable(currency):
                strings["currencyUnit"] = currency
            for field in _SYSTEM_NAME_LISTS:
                names = data.get(field)
                for idx, val in enumerate(names if isinstance(names, list) else []):
                    if isinstance(val, str) and _is_translatable(val) \
                            and not (refs and refs.in_note_tag(val)):
                        strings[f"{field}_{idx}"] = val
            # Terms
            terms = data.get("terms", {})
            for section in _SYSTEM_TERMS_FIELDS:
                section_data = terms.get(section, {})
                if isinstance(section_data, list):
                    for idx, val in enumerate(section_data):
                        if isinstance(val, str) and _is_translatable(val):
                            strings[f"terms_{section}_{idx}"] = val
                elif isinstance(section_data, dict):
                    for k, v in section_data.items():
                        if isinstance(v, str) and _is_translatable(v):
                            strings[f"terms_{section}_{k}"] = v
        elif db_file == "CommonEvents.json":
            # CommonEvents is an array of events
            if isinstance(data, list):
                for idx, event in enumerate(data):
                    if not event or not isinstance(event, dict):
                        continue
                    ev_name = event.get("name", "")
                    if _is_translatable(ev_name):
                        strings[f"ce_{idx}_name"] = ev_name
                    cmds = event.get("list", [])
                    for key_suffix, text in _extract_event_strings(cmds, refs):
                        strings[f"ce_{idx}_{key_suffix}"] = text
        else:
            # Standard DB array (Actors, Items, etc.)
            if isinstance(data, list):
                for idx, entry in enumerate(data):
                    if not entry or not isinstance(entry, dict):
                        continue
                    for field in _TRANSLATABLE_FIELDS:
                        val = entry.get(field, "")
                        if isinstance(val, str) and _is_translatable(val):
                            strings[f"{idx}_{field}"] = val

        if strings:
            all_strings[db_file] = strings
            log(f"   📦 {db_file}: {len(strings)} strings")

    return all_strings


# ============================================================
# MV / MZ text outside the fixed database and map fields
# ============================================================
# Many games keep their dialogue in files of their own (scenario/*.json, extra data/*.json) that
# a plugin hands to the interpreter. They are found by what they hold, lists of RPG Maker event
# commands, not by name. Troops.json (battle event pages) is one of them too.

# Folders never searched: saves, GTool's own output, the browser runtime
_SKIP_SCAN_DIRS = {"save", "gtool_translation", "translated_data", "locales", "node_modules",
                   "swiftshader", ".git"}
# Key of a string in such a file: "<JSON pointer to the command list>#<command suffix>"
_LIBRARY_KEY = re.compile(r'((?:/[^#]*)?)#(.+)', re.DOTALL)
_FONT_PATCH_PLUGIN = "GTool_FontPatch"


def _read_game_json(path: str):
    """(data, text) of a game's JSON file; a UTF-8 byte order mark is accepted."""
    with open(path, 'r', encoding='utf-8', newline='') as f:
        text = f.read()
    return json.loads(text[1:] if text.startswith('\ufeff') else text), text


def _write_game_json(path: str, data, original_text: str):
    """Write patched game data back like the original: same byte order mark, compact if it was."""
    compact = not re.search(r'(?<!\\)": ', original_text)
    text = json.dumps(data, ensure_ascii=False, separators=(',', ':') if compact else None)
    try:
        payload = text.encode('utf-8')
    except UnicodeEncodeError:  # a lone surrogate escape: keep escapes for the whole file
        payload = json.dumps(data, separators=(',', ':') if compact else None).encode('ascii')
    if original_text.startswith('\ufeff'):
        payload = b'\xef\xbb\xbf' + payload
    with open(path, 'wb') as f:
        f.write(payload)


def _is_event_list(value) -> bool:
    """A list of RPG Maker event commands: every item has code, indent and parameters."""
    return (isinstance(value, list) and bool(value)
            and all(isinstance(c, dict) and isinstance(c.get("code"), int) and "indent" in c
                    and isinstance(c.get("parameters"), list) for c in value))


def _iter_event_lists(value, pointer: str = ""):
    """(pointer, commands) of every event command list in *value*, in document order."""
    if _is_event_list(value):
        yield pointer, value
    elif isinstance(value, (list, dict)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for k, item in items:
            if isinstance(item, (list, dict)):
                yield from _iter_event_lists(item, f"{pointer}/{_escape_pointer(k)}")


def find_event_libraries(game_dir: str, data_dir: str, log: Callable = print) -> Dict[str, object]:
    """{path from the game folder: data} of every JSON file that holds event command lists,
    apart from the database and map files the extractors above read."""
    found = {}
    data_dir = os.path.abspath(data_dir)
    for root, dirs, files in os.walk(os.path.abspath(game_dir)):
        dirs[:] = sorted(d for d in dirs if d.lower() not in _SKIP_SCAN_DIRS)
        in_data = os.path.normcase(root) == os.path.normcase(data_dir)
        if not in_data and "System.json" in files and "MapInfos.json" in files:
            files, dirs[:] = [], []  # a second copy of the data folder: never pay for it twice
        for name in sorted(files):
            if not name.lower().endswith(".json"):
                continue
            if in_data and (name in _DB_FILES or re.match(r'^Map\d+\.json$', name)):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, game_dir).replace(os.sep, '/')
            try:
                with open(path, 'rb') as f:
                    raw = f.read()
                if b'"code"' not in raw or b'"parameters"' not in raw or b'"indent"' not in raw:
                    continue
                data = json.loads(raw.decode('utf-8-sig'))
                if next(_iter_event_lists(data), None) is None:
                    continue
            except (OSError, ValueError, RecursionError) as e:
                log(f"   ⚠️ Could not read {rel}: {e}")
                continue
            found[rel if '/' in rel else f"./{rel}"] = data
    return found


class GameReferences:
    """Names the game looks things up by: a translation of one of them would not be found again."""

    def __init__(self, game_dir: str, data_dir: str, libraries: Dict[str, object] = None):
        self._game_dir, self._data_dir = game_dir, data_dir
        self._libraries = libraries or {}
        self._names = None
        self._tags = None
        self._words = None
        self._scenarios = {part for data in self._libraries.values()
                           for pointer, _commands in _iter_event_lists(data)
                           for part in _split_pointer(pointer) if not part.isdigit()}

    def _data(self, name):
        try:
            return _read_game_json(os.path.join(self._data_dir, name))[0]
        except (OSError, ValueError):
            return None

    def _load_names(self):
        names = set(self._scenarios)
        system = self._data("System.json")
        if isinstance(system, dict):
            for field in ("switches", "variables"):
                names.update(v for v in system.get(field) or [] if isinstance(v, str))
        for file in ("CommonEvents.json", "MapInfos.json", "Troops.json"):
            entries = self._data(file)
            for entry in entries if isinstance(entries, list) else []:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    names.add(entry["name"])
        for root, dirs, files in os.walk(self._game_dir):
            dirs[:] = [d for d in dirs if d.lower() not in _SKIP_SCAN_DIRS]
            names.update(dirs)
            for file in files:
                names.add(file)
                names.add(file.split(".", 1)[0])
        return {n.strip() for n in names if n.strip()}

    def is_scenario(self, text: str) -> bool:
        """Is *text* the name an event library keeps a command list under?"""
        return text.strip() in self._scenarios

    def is_reference(self, text: str) -> bool:
        """Is *text* the name of a switch, variable, event, map, scenario or file?"""
        if self._names is None:
            self._names = self._load_names()
        text = text.strip()
        return text in self._names or re.split(r'[\\/]', text)[-1] in self._names

    def in_note_tag(self, text: str) -> bool:
        """Does a database note tag use *text*? Inline (``<Equip Slot: ...>``) or on the lines
        between two tags (``<Equip Slot>`` ... ``</Equip Slot>``)."""
        if self._tags is None:
            tags = []
            for file in _DB_FILES:
                entries = self._data(file)
                for entry in entries if isinstance(entries, list) else []:
                    if isinstance(entry, dict) and isinstance(entry.get("note"), str):
                        tags += re.findall(r'<.*>', entry["note"], re.DOTALL)  # first tag to last
            self._tags = "\n".join(tags)
        return text in self._tags

    def in_command(self, text: str) -> bool:
        """Is *text* a word of a plugin command, a whole argument of one, or a string of a script call?"""
        if self._words is None:
            words = set()
            maps = [f for f in os.listdir(self._data_dir) if re.match(r'^Map\d+\.json$', f)]
            for data in [*self._libraries.values(), *map(self._data, ["CommonEvents.json", *sorted(maps)])]:
                for _pointer, commands in _iter_event_lists(data):
                    for command in commands:
                        code, params = command["code"], command["parameters"]
                        if code == _PLUGIN_MV_CODE and params and isinstance(params[0], str):
                            words.update(params[0].split(" "))
                        elif code == _PLUGIN_MZ_CODE and len(params) >= 4:
                            words.update(value.strip() for _n, _p, value in _iter_param_texts(params[3], "", ""))
                        elif code in _SCRIPT_CODES:
                            for script in params:
                                if isinstance(script, str):
                                    words.update(a or b for a, b in re.findall(r"'([^'\n]*)'|\"([^\"\n]*)\"", script))
            self._words = words
        return text in self._words


def extract_library_strings(libraries: Dict[str, object], refs: "GameReferences" = None,
                            log: Callable = print) -> Dict[str, Dict[str, str]]:
    """Translatable strings of the find_event_libraries files, keyed by path from the game folder."""
    all_strings = {}
    for rel, data in libraries.items():
        strings = {}
        for pointer, commands in _iter_event_lists(data):
            for key_suffix, text in _extract_event_strings(commands, refs):
                # nothing to translate in "……" or in a speaker like "\N[74]A"
                plain = _ESC_PATTERN.sub('', text).strip()
                if any(c.isalpha() for c in plain) and not (len(plain) == 1 and plain.isascii()):
                    strings[f"{pointer}#{key_suffix}"] = text
        if strings:
            all_strings[rel] = strings
            log(f"   📜 {rel}: {len(strings)} strings (event scripts)")
    return all_strings


# -- js/plugins.js: the parameters set in the Plugin Manager ----------------

def _is_plugins_js(filename: str) -> bool:
    return filename.replace("\\", "/").endswith("js/plugins.js")


def _read_plugins_js(path: str):
    """(text, plugins, (start, end)) of js/plugins.js: ``var $plugins = [...]`` with its array's span."""
    with open(path, 'r', encoding='utf-8', newline='') as f:
        text = f.read()
    match = re.search(r'\$plugins\s*=\s*(?=\[)', text)
    if not match:
        raise ValueError("no $plugins array")
    plugins, end = json.JSONDecoder().raw_decode(text, match.end())
    return text, plugins, (match.end(), end)


def _write_plugins_js(path: str, text: str, plugins: list, span: Tuple[int, int]):
    """Replace the array, one plugin per line as the editor writes it; the rest of the file stays."""
    newline = '\r\n' if '\r\n' in text else '\n'
    rows = [json.dumps(p, ensure_ascii=False, separators=(',', ':')) for p in plugins]
    array = '[' + newline + (',' + newline).join(rows) + newline + ']'
    payload = (text[:span[0]] + array + text[span[1]:]).encode('utf-8')
    with open(path, 'wb') as f:
        f.write(payload)


def extract_plugin_param_strings(game_dir: str, data_dir: str, refs: "GameReferences" = None,
                                 log: Callable = print) -> Dict[str, Dict[str, str]]:
    """Display text among the parameters of the enabled plugins (key: /plugin name/parameter...)."""
    path = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "js", "plugins.js")
    if not os.path.isfile(path):
        return {}
    rel = os.path.relpath(path, game_dir).replace(os.sep, '/')
    try:
        _text, plugins, _span = _read_plugins_js(path)
    except (OSError, ValueError, RecursionError) as e:
        log(f"   ⚠️ Could not read {rel}: {e}")
        return {}
    strings = {}
    seen = set()
    for plugin in plugins:
        if not isinstance(plugin, dict):
            continue
        name = plugin.get("name")
        if name in seen or not plugin.get("status") or name == _FONT_PATCH_PLUGIN:
            continue
        seen.add(name)
        for param, ptr, text in _iter_param_texts(
                plugin.get("parameters"), "", f"/{_escape_pointer(name)}"):
            if _is_display_text(param, text, refs):
                strings[ptr] = text
    if not strings:
        return {}
    log(f"   🧩 {rel}: {len(strings)} strings (plugin parameters)")
    return {rel: strings}


# -- js/plugins/*.js: menu and UI words written in the plugins' own code -------
#
# Some plugins keep their words in code: ``TextManager.save = 'セーブ'``, ``title: '回想'``,
# ``this.drawText('体験版', ...)``. The files are split into tokens (never run, never searched with a
# regular expression), and a string literal is only taken when the code around it says it is text for
# the player. Strings the code compares, looks up, logs or names files with stay as they are.
# rust/engine/crates/glossarion-translator/src/rpg_plugin_code.rs is the same code in Rust.

class _JsError(ValueError):
    """The code could not be split into tokens: the file is left alone."""


@dataclass
class _JsToken:
    kind: str  # id, num, str, tpl, regex, or op
    text: str
    start: int
    end: int
    value: Optional[str] = None  # of a string; of a template with %1, %2 ... for its ${...}
    holes: List[str] = field(default_factory=list)  # the ${...} of a template, as written
    outer: int = -1  # index of the bracket this token is in
    pair: int = -1  # of a bracket: the other one


_JS_TOKEN = re.compile(
    r'(?P<skip>[\s\ufeff]+|//[^\n\r\u2028\u2029]*|/\*.*?\*/)'
    r'|(?P<num>\.?[0-9](?:[eE][+-]|[\w.])*)'
    r'|(?P<id>(?:[\w$#]|\\u[0-9A-Fa-f]{4}|\\u\{[0-9A-Fa-f]+\})+)'
    r'''|(?P<str>'(?:[^'\\\r\n]|\\\r\n|\\.)*'|"(?:[^"\\\r\n]|\\\r\n|\\.)*")'''
    r'|(?P<op>\.\.\.|=>|===|!==|==|!=|\?\?=|\|\|=|&&=|\?\?|\|\||&&|\?\.(?![0-9])|>>>=|<<=|>>=|\*\*=|<=|>='
    r'|\+\+|--|[-+*/%&|^]=|[-+*/%&|^~!<>=?:;,.@()\[\]{}])', re.DOTALL)
_JS_REGEX = re.compile(r'/(?![*/])(?:[^\\/\[\r\n]|\\[^\r\n]|\[(?:[^\]\\\r\n]|\\[^\r\n])*\])+/\w*')
_JS_ESCAPE = re.compile(r'\\(u\{[0-9A-Fa-f]+\}|u[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2}|\r\n|.)', re.DOTALL)
_JS_ESCAPES = {'n': '\n', 't': '\t', 'r': '\r', 'b': '\b', 'f': '\f', 'v': '\v', '0': '\0',
               '\n': '', '\r': '', '\r\n': '', '\u2028': '', '\u2029': ''}
_JS_KEYWORDS = frozenset(
    "return case throw typeof in of else do new delete void instanceof await yield if while for with switch "
    "function var let const default extends".split())
_JS_COMPARE = frozenset(("==", "===", "!=", "!=="))
_JS_ASSIGN = frozenset(("=", "+=", "||=", "??=", "&&="))
_JS_LOGIC = frozenset(("?", "&&", "||", "??"))

# Calls that hand a string on: String('x'), '%1個'.format(n), 'x'.concat(y)
_JS_PASS_CALLS = frozenset("String format concat replace replaceAll trim toString padStart padEnd repeat".split())
# Calls that look something up by the string
_JS_LOOKUP_CALLS = frozenset(
    "indexOf lastIndexOf includes contains startsWith endsWith match matchAll test search split RegExp "
    "localeCompare getItem setItem removeItem require parameters registerCommand has get equals".split())
_JS_LIST_LOOKUPS = frozenset("indexOf lastIndexOf includes contains".split())
# Calls that write to the developer console
_JS_LOG_CALLS = frozenset("log warn error info debug trace assert".split())
# drawText, setHelpText, showMessage, addTextLine: something is done with a text word
_JS_DRAW_VERBS = frozenset(
    "draw show set add push display write render put print open say measure".split())
_JS_DRAW_WORDS = frozenset(
    "text message msg title caption label help hint tooltip notice toast popup dialog dialogue".split())
_JS_DRAW_CALLS = frozenset("alert confirm textWidth textSizeEx".split())
# playBgm({name: 'x'}), new Sprite_Picture({title: 'x'}): what such a call gets names a sound or a picture
_JS_MEDIA_WORDS = frozenset(
    "bgm bgs me se sound audio bitmap picture image img movie video sprite animation file".split())
# The objects that hold a game's vocabulary
_JS_VOCAB = frozenset("textmanager vocab vocabs vocabulary terms i18n l10n locale locales translations".split())
_JS_LABEL_WORDS = frozenset("label labels".split())
_JS_NAME_WORDS = frozenset("name names".split())
# A table of files, sounds or keys: nothing in its rows is text
_JS_FILE_WORDS = frozenset(
    "file files filename image images img picture pictures pic pics icon icons sprite sprites sound sounds se bgm "
    "bgs me audio music movie movies video path paths folder folders dir key keys tag tags switch switches variable "
    "variables command commands regex pattern patterns font fonts color colors motion motions animation "
    "animations".split())
# Values under these names are data, also in a vocabulary: a font family, the parameters of an event command
_JS_DATA_WORDS = frozenset("face family parameters".split())
# The source of a regular expression, JSON, or a ``key:value`` setting inside a string
_JS_DATA_TEXT = re.compile(r'\(\?[:=!<]|\\[wdsb][+*?)\]]|\[\^|\.[*+]|^[\[{]\s*[\\"{\[]|^[a-z]\w*:[^\s/]')
_JS_CLOSING = frozenset(")]}）］｝〕〉》」』】")  # five of them in one string: a list of characters

# The enabled plugins in a js/plugins.js that somebody edited, so that it is no valid JSON any more
_JS_ENABLED = re.compile(r'\bname"?\s*:\s*"([^"\\]+)"\s*,\s*"?status"?\s*:\s*true\b')


def _js_unescape(raw: str) -> str:
    def one(m):
        code = m.group(1)
        if len(code) > 2 and code[0] in "ux":
            number = int(code[1:].strip("{}"), 16)
            return chr(number) if number <= 0x10FFFF else m.group()
        return _JS_ESCAPES.get(code, code)
    text = _JS_ESCAPE.sub(one, raw)
    if any('\ud800' <= c <= '\udfff' for c in text):  # two \uXXXX of one character
        text = text.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace')
    return text


def _js_escape(text: str, quote: str) -> str:
    """*text* as the inside of a string literal with these quotes."""
    out = []
    for c in text:
        if c in ('\\', quote) or (quote == '`' and c == '$'):
            out.append('\\' + c)
        elif c in '\n\r\t':
            out.append({'\n': '\\n', '\r': '\\r', '\t': '\\t'}[c])
        elif c < ' ' or c in '\u2028\u2029' or '\ud800' <= c <= '\udfff':
            out.append(f'\\u{ord(c):04x}')
        else:
            out.append(c)
    return ''.join(out)


def _js_template(code: str, start: int) -> _JsToken:
    """The template literal at *start*. Its ``${...}`` become %1, %2 ... in the value."""
    pos, value, holes = start + 1, [], []
    piece = pos
    while pos < len(code):
        c = code[pos]
        if c == '\\':
            pos += 2
        elif c == '`':
            value.append(_js_unescape(code[piece:pos].replace('\r\n', '\n')))
            text = ''.join(v if isinstance(v, str) else f"%{v}" for v in value)
            if holes and any('%' in v for v in value if isinstance(v, str)):
                text = None  # its own % would be taken for a place holder
            return _JsToken('tpl', code[start:pos + 1], start, pos + 1, text, holes)
        elif code.startswith('${', pos):
            value.append(_js_unescape(code[piece:pos].replace('\r\n', '\n')))
            _tokens, end = _js_tokens(code, pos + 2, nested=True)
            holes.append(code[pos:end])
            value.append(len(holes))
            pos = piece = end
        else:
            pos += 1
    raise _JsError("a template literal does not end")


def _js_tokens(code: str, pos: int = 0, nested: bool = False) -> Tuple[List[_JsToken], int]:
    """(tokens, end) of JavaScript code; *nested*: up to the ``}`` that ends a template's ``${``."""
    tokens, stack = [], []
    while pos < len(code):
        last = tokens[-1] if tokens else None
        if code[pos] == '`':
            token = _js_template(code, pos)
        else:
            m = None
            if code[pos] == '/' and _js_regex_may_start(tokens, last):
                m = _JS_REGEX.match(code, pos)
            if m:
                token = _JsToken('regex', m.group(), pos, m.end())
            else:
                m = _JS_TOKEN.match(code, pos)
                if not m:
                    raise _JsError(f"unexpected {code[pos]!r} at {pos}")
                if m.lastgroup == 'skip':
                    pos = m.end()
                    continue
                token = _JsToken(m.lastgroup, m.group(), pos, m.end())
                if token.kind == 'str':
                    token.value = _js_unescape(token.text[1:-1])
        token.outer = stack[-1] if stack else -1
        if token.kind == 'op' and token.text in ')]}':
            if not stack:
                if nested and token.text == '}':
                    return tokens, token.end
                raise _JsError(f"unexpected {token.text} at {pos}")
            opened = tokens[stack[-1]]
            if opened.text + token.text not in ('()', '[]', '{}'):
                raise _JsError(f"unexpected {token.text} at {pos}")
            opened.pair, token.pair, token.outer = len(tokens), stack.pop(), opened.outer
        elif token.kind == 'op' and token.text in '([{':
            stack.append(len(tokens))
        tokens.append(token)
        pos = token.end
    if stack or nested:
        raise _JsError("a bracket is not closed")
    return tokens, pos


def _js_regex_may_start(tokens: List[_JsToken], last: Optional[_JsToken]) -> bool:
    if last is None:
        return True
    if last.kind == 'op':
        if last.text == ')':  # if (x) /re/.test(y)
            before = tokens[last.pair - 1] if last.pair > 0 else None
            return before is not None and before.text in ("if", "while", "for", "with")
        return last.text not in (']', '++', '--')
    return last.kind == 'id' and last.text in _JS_KEYWORDS


class _JsUse:
    """How the code uses one string literal.

    ``kind``: 'lookup' (compared, a key, searched for), 'log', 'call' (an argument nothing is known
    about), 'media' (of a call for a sound or a picture), 'draw' (an argument of drawText and the like), 'named' (it is the value of a variable, a
    property or a function: ``names``, innermost first, ``owners`` the objects they belong to), or ''.
    ``row``: it stands in a list next to numbers (a data table), ``twice``: more than once there.
    """

    def __init__(self, tokens: List[_JsToken], index: int):
        self.names, self.owners, self.row, self.twice = [], [], False, False
        self.in_list = False
        self._t = tokens
        self.kind = self._read(index)

    # -- helpers ------------------------------------------------------------

    def _text(self, i: int) -> str:
        """The operator or word at *i*; '' for a literal or past the ends."""
        return self._t[i].text if 0 <= i < len(self._t) and self._t[i].kind in ('op', 'id') else ''

    def _is_name(self, i: int) -> bool:
        return 0 <= i < len(self._t) and self._t[i].kind == 'id' and self._t[i].text not in _JS_KEYWORDS

    def _path(self, end: int) -> Tuple[List[str], int]:
        """(parts, index of the first token) of the member path that ends at *end*: a.b('c')['d']."""
        parts, i = [], end
        while i >= 0:
            t = self._t[i]
            if t.kind == 'op' and t.text == ']':
                inside = self._t[t.pair + 1:i]
                parts.append(inside[0].value if len(inside) == 1 and inside[0].kind == 'str' else '')
                i = t.pair - 1
                if self._text(i) not in (')', ']') and not self._is_name(i):
                    return parts[::-1], i + 1
                continue
            if t.kind == 'op' and t.text == ')':
                i = t.pair - 1
                if self._text(i) != ']' and not self._is_name(i):
                    return parts[::-1], i + 1  # (function () { ... })
                continue
            if t.kind == 'id':
                parts.append(t.text)
            elif t.kind not in ('str', 'tpl', 'regex'):
                return parts[::-1], i + 1
            if self._text(i - 1) not in ('.', '?.'):
                return parts[::-1], i
            i -= 2
        return parts[::-1], 0

    def _name(self, parts: List[str]):
        while parts and not parts[-1]:  # labels[0] = 'x'
            parts = parts[:-1]
        if parts:
            self.names.append(parts[-1])
            self.owners += parts[:-1]

    def _function_name(self, before: int):
        """Name of the function whose ``(`` or arrow parameter list follows the token *before*."""
        i = before
        if self._text(i) == 'function' or self._text(i) == '*':
            i -= 1
            if self._text(i) == 'function':
                i -= 1
        elif self._is_name(i) and self._text(i - 1) in ('function', '*'):
            self.names.append(self._t[i].text)  # function name(
            return
        elif self._is_name(i) and self._text(i) != 'async':
            self.names.append(self._t[i].text)  # name( of a class or an object
            return
        if self._text(i) == 'async':
            i -= 1
        if self._text(i) in _JS_ASSIGN:
            self._name(self._path(i - 1)[0])
        elif self._text(i) == ':' and i > 0:
            self._name([self._t[i - 1].value or self._t[i - 1].text])

    def _enclosing_function(self, i: int):
        """Name the function a ``return`` at *i* belongs to."""
        o = self._t[i].outer
        while o >= 0:
            if self._t[o].text == '{':
                if self._text(o - 1) == '=>':
                    return self._arrow(o - 1)
                if self._text(o - 1) == ')':
                    before = self._t[o - 1].pair - 1
                    if self._text(before) not in ("if", "while", "for", "with", "switch", "catch"):
                        return self._function_name(before)
            o = self._t[o].outer

    def _arrow(self, i: int):
        first = self._t[i - 1].pair if self._text(i - 1) == ')' else i - 1
        self._function_name(first - 1)

    # -- the walk -------------------------------------------------------------

    def _left(self, i: int, compare: bool):
        """(index of the token that says what the value is for, compared?) left of *i* in its bracket."""
        i -= 1
        while i >= 0 and self._t[i].pair <= i:  # up to the bracket the value is in
            t = self._t[i]
            if self._new_statement(i + 1):
                return i, False
            if t.kind == 'op':
                if t.text in ')]}':
                    if t.text == '}' and self._text(i + 1) not in ('.', '?.', '['):
                        return i, False
                    i = t.pair - 1
                    continue
                if t.text in _JS_COMPARE and compare:
                    return i, True
                if t.text in _JS_LOGIC:
                    compare = False  # c === 'x' ? 'yes' : 'no': only the first is compared
                elif t.text in _JS_ASSIGN or t.text in (',', ';', '=>', '(', '[', '{'):
                    return i, False
                elif t.text == ':':
                    question = self._question(i)
                    if question < 0:
                        return i, False
                    i, compare = question, False
            elif t.kind == 'id' and t.text in ('return', 'case', 'throw', 'else', 'do', 'default', 'yield'):
                return i, False
            i -= 1
        return i, False

    def _new_statement(self, i: int) -> bool:
        """Does the token at *i* start a statement without a ``;`` before it? (two values in a row)"""
        if not 0 < i < len(self._t) or self._t[i].kind == 'op' or self._t[i].text in ('in', 'of', 'instanceof'):
            return False
        before = self._t[i - 1]
        return before.text in (')', ']', '}') if before.kind == 'op' else before.text not in _JS_KEYWORDS

    def _question(self, i: int) -> int:
        """The ``?`` of the ``:`` at *i*, or -1 when it belongs to a key or a case."""
        j, depth, inner = i - 1, 0, self._t[i].outer
        while j > inner:
            t = self._t[j]
            if t.kind == 'op' and t.text in ')]}':
                j = t.pair
            elif t.text == ':' and t.kind == 'op':
                depth += 1
            elif t.text == '?' and t.kind == 'op':
                if not depth:
                    return j
                depth -= 1
            elif t.kind == 'op' and t.text in (',', ';') or t.kind == 'id' and t.text in ('case', 'default'):
                return -1
            j -= 1
        return -1

    def _right(self, i: int) -> str:
        """'lookup' when the value that ends at *i* is compared or searched to the right."""
        i += 1
        while i < len(self._t):
            t = self._t[i]
            if self._new_statement(i):
                return ''
            if t.kind == 'op':
                if t.text in _JS_COMPARE:
                    return 'lookup'
                if t.text in ('.', '?.'):
                    if self._text(i + 1) in _JS_LOOKUP_CALLS:
                        return 'lookup'
                elif t.text in '([{':
                    i = t.pair
                elif t.text in ')]},;:' or t.text in _JS_LOGIC or t.text == '=>':
                    return ''
            elif t.kind == 'id' and t.text in ('in', 'instanceof'):
                return 'lookup'
            i += 1
        return ''

    def _read(self, index: int) -> str:
        t, lo, hi = self._t, index, index
        if t[index].kind == 'tpl' and (self._is_name(index - 1) or self._text(index - 1) in (')', ']')):
            return 'call'  # a tagged template
        while True:
            o = t[lo].outer
            if not self.names and self._right(hi):
                return 'lookup'
            at, compared = self._left(lo, not self.names)
            if compared:
                return 'lookup'
            sign = self._text(at)
            if at != o and at >= 0:
                if sign == 'case':
                    return 'lookup'
                if sign == 'throw':
                    return 'log'
                if sign == 'return':
                    self._enclosing_function(at)
                    return 'named' if self.names else ''
                if sign == '=>':
                    self._arrow(at)
                    return 'named' if self.names else ''
                if sign in _JS_ASSIGN:
                    self._name(self._path(at - 1)[0])
                    return 'named' if self.names else ''
                if sign == ':' and o >= 0 and t[o].text == '{' and self._text(at - 2) in ('{', ','):
                    if any(x.outer == o and x.text in ("volume", "pitch") for x in t[o + 1:t[o].pair]):
                        return 'call'  # {name: 'x', volume: 90}: a sound
                    key = t[at - 1]
                    if key.kind == 'id' or key.kind == 'str':
                        self.names.append(key.value or key.text)
                    lo, hi = o, t[o].pair
                    continue
                if sign != ',' or o < 0 or t[o].text == '{':
                    if t[index + 1:index + 2] and self._text(index + 1) == ':' and o >= 0 and t[o].text == '{':
                        return 'lookup'  # a key: {'x': ...}
                    return 'named' if self.names else ''
            elif o < 0:
                return 'named' if self.names else ''
            # an item of a list, an argument, or in brackets of its own
            if t[o].text == '{':
                if self._text(hi + 1) == ':':
                    return 'lookup'
                return 'named' if self.names else ''
            callee = self._is_name(o - 1) or self._text(o - 1) in (')', ']') or (
                o > 0 and t[o - 1].kind in ('str', 'tpl'))
            if t[o].text == '[':
                if callee:
                    return 'lookup'
                self._list(o, index)
                lo, hi = o, t[o].pair
                continue
            if callee or self._text(o - 1) == '?.':
                kind, first = self._call(o, lo)
                if kind != 'pass':
                    if kind in ('log', 'media') or not self.names:
                        return kind
                    return 'named'
                lo, hi = first, t[o].pair
                continue
            if self._text(o - 1) in _JS_KEYWORDS - {"return", "case", "throw", "typeof", "in", "of", "else", "do",
                                                    "await", "yield", "default"}:
                return 'named' if self.names else ''  # switch ('x'), function ('x')
            lo, hi = o, t[o].pair

    def _list(self, o: int, index: int):
        """The literal stands in the list that opens at *o*: a row of a data table, or a plain list?"""
        items = [x for x in self._t[o + 1:self._t[o].pair] if x.outer == o]
        self.in_list = True
        if not self.names and any(x.kind == 'num' for x in items):
            self.row = True
        if sum(x.value is not None and x.value == self._t[index].value for x in items) > 1:
            self.twice = True

    def _call(self, o: int, lo: int) -> Tuple[str, int]:
        """(kind, first token of the call) for an argument of the call whose ``(`` is at *o*."""
        parts, first = self._path(o - 1 if self._text(o - 1) != '?.' else o - 2)
        name = parts[-1] if parts else ''
        position = sum(1 for x in self._t[o + 1:lo] if x.outer == o and x.kind == 'op' and x.text == ',')
        owners = [p.lower() for p in parts[:-1]]
        if name in _JS_LOG_CALLS or name.endswith("Error") or "console" in owners:
            return 'log', first
        if name in _JS_LOOKUP_CALLS or name in ("replace", "replaceAll") and position == 0:
            return 'lookup', first
        if name in _JS_PASS_CALLS:
            return 'pass', first
        if name in ("push", "unshift") and len(parts) > 1:
            if not self.names:
                self._name(parts[:-1])
            return 'named', first
        if name == "addCommand":
            return ('draw' if position == 0 else 'lookup'), first
        words = _name_words(name)
        if name in _JS_DRAW_CALLS or (name == "add" and "$gamemessage" in owners) or (
                words and words[0] in _JS_DRAW_VERBS and _JS_DRAW_WORDS.intersection(words)):
            return 'draw', first
        return ('media' if _JS_MEDIA_WORDS.intersection(words) else 'call'), first


class PluginCode:
    """One plugin file: its string literals with CJK letters and how the code uses them."""

    def __init__(self, text: str):
        self.text = text
        self.tokens, _end = _js_tokens(text[1:] if text.startswith('\ufeff') else text)
        self.offset = int(text.startswith('\ufeff'))
        self.lookups, self.arguments = set(), set()  # values compared or looked up / passed to unknown calls
        self._searched = {self.tokens[i - 2].text for i in range(2, len(self.tokens))
                          if self.tokens[i].text in _JS_LIST_LOOKUPS and self.tokens[i - 1].text in ('.', '?.')
                          and self.tokens[i - 2].kind == 'id'}
        self.literals = []  # (key, token, use)
        line, per_line, at = 1, {}, 0
        for i, token in enumerate(self.tokens):
            if token.kind == 'id' and _HAS_CJK.search(token.text):
                self.lookups.add(token.text)
            for hole in token.holes:
                self._inner_uses(hole)
            if token.kind not in ('str', 'tpl'):
                continue
            line += text.count('\n', at, token.start + self.offset)
            at = token.start + self.offset
            per_line[line] = per_line.get(line, 0) + 1
            if token.value and _HAS_CJK.search(token.value):
                use = self._use(self.tokens, i)
                self.literals.append((f"L{line}_{per_line[line]}", token, use))

    def _use(self, tokens, i) -> _JsUse:
        use = _JsUse(tokens, i)
        if use.in_list and use.kind == 'named' and self._searched.intersection(use.names):
            use.kind = 'lookup'
        value = tokens[i].value.strip()
        if use.kind == 'lookup':
            self.lookups.add(value)
        elif use.kind in ('call', 'media'):
            self.arguments.add(value)
        return use

    def _inner_uses(self, hole: str):
        """Strings inside a template's ``${...}``: never translated, but they may be lookups."""
        tokens, _end = _js_tokens(hole[2:-1])
        for i, token in enumerate(tokens):
            for inner in token.holes:
                self._inner_uses(inner)
            if token.value and _HAS_CJK.search(token.value):
                self._use(tokens, i)

    def strings(self, lookups: set, arguments: set, refs: "GameReferences" = None) -> Dict[str, str]:
        """{key: text} of the literals shown to the player. *lookups* / *arguments*: of all plugins."""
        return {key: token.value for key, token, use in self.literals
                if _is_ui_literal(token.value, use, lookups, arguments, refs)}

    def patched(self, translations: Dict[str, str]) -> Tuple[str, List[str]]:
        """(the code with these literals replaced, keys that could not be). Checks its own result."""
        by_key = {key: token for key, token, _use in self.literals}
        out, at, done, failed = [], 0, [], []
        code = self.text[self.offset:]
        for key in sorted(translations, key=lambda k: by_key[k].start if k in by_key else -1):
            token = by_key.get(key)
            literal = _js_literal(token, translations[key]) if token else None
            if literal is None:
                failed.append(key)
                continue
            out += [code[at:token.start], literal]
            at = token.end
            done.append(token)
        result = ''.join(out) + code[at:]
        changed = {id(token) for token in done}
        tokens, _end = _js_tokens(result)
        if len(tokens) != len(self.tokens) or any(
                new.kind != old.kind or (new.text != old.text and id(old) not in changed)
                or new.holes != old.holes and sorted(new.holes) != sorted(old.holes)
                for new, old in zip(tokens, self.tokens)):
            raise _JsError("the patched code would not be the same program")
        return self.text[:self.offset] + result, failed


def _js_literal(token: _JsToken, translated: str) -> Optional[str]:
    """The literal with *translated* in it: same quotes, same spaces around the text, same ``${...}``."""
    original = token.value
    core = original.strip()
    lead = original[:len(original) - len(original.lstrip())]
    trail = original[len(lead) + len(core):]
    text, quote = lead + translated.strip() + trail, token.text[0]
    if not token.holes:
        return quote + _js_escape(text, quote) + quote
    pieces = re.split(r'%(\d+)', text)
    if sorted(int(n) for n in pieces[1::2]) != list(range(1, len(token.holes) + 1)):
        return None  # a place holder was lost or doubled
    return quote + ''.join(token.holes[int(p) - 1] if i % 2 else _js_escape(p, quote)
                           for i, p in enumerate(pieces)) + quote


def _is_ui_literal(text: str, use: _JsUse, lookups: set, arguments: set, refs: "GameReferences" = None) -> bool:
    """Is a string literal of a plugin's code shown to the player?

    * never: a string that is compared, a key, or searched for anywhere in the plugins; a console
      message; a file name, script code, a pattern or JSON; an argument of a call nothing is known about;
    * yes: what is drawn (drawText, addCommand, ...), or set in the game's vocabulary (TextManager);
    * by the name of its variable, property or function: yes under a display name (title, helpText,
      label); never under a technical one (file, se, switch);
    * a name, a row of a data table, or a sentence under any other name: only when it is not the name
      of something in the game and no plugin passes it on.
    """
    stripped = text.strip()
    if (not _HAS_CJK.search(stripped) or not _is_translatable(text) or stripped in lookups
            or _FILE_NAME.search(stripped) or _SCRIPT_CODE.search(stripped)
            or _JS_DATA_TEXT.search(stripped) or len(_JS_CLOSING.intersection(stripped)) >= 5):
        return False
    if use.kind == 'draw':
        return True
    if use.kind != 'named':
        return False
    name = use.names[0]
    words, kind = _name_words(name), _param_kind(name)
    if words and words[-1] in _JS_DATA_WORDS:
        return False
    if any(p.lower() in _JS_VOCAB for p in use.names + use.owners):
        return True
    if kind == "technical":
        if not use.row or _JS_FILE_WORDS.intersection(words):
            return False
    elif kind == "display" or (words and words[-1] in _JS_LABEL_WORDS) or any(
            _param_kind(p) == "display" for p in use.names[1:] + use.owners):
        return not (refs and refs.is_scenario(stripped))
    if (len(stripped) < 2 or '_' in stripped or words[:1] == ["log"] or use.twice or stripped in arguments
            or refs and (refs.is_reference(stripped) or refs.in_note_tag(stripped) or refs.in_command(stripped))):
        return False
    return use.row or bool(words and words[-1] in _JS_NAME_WORDS) or bool(_SENTENCE.search(stripped))


def _is_plugin_code(filename: str) -> bool:
    return "js/plugins/" in filename.replace("\\", "/") and filename.lower().endswith(".js")


def _enabled_plugins(path: str) -> List[str]:
    """Names of the enabled plugins of js/plugins.js, in load order."""
    try:
        plugins = _read_plugins_js(path)[1]
        names = [p.get("name") for p in plugins if isinstance(p, dict) and p.get("status") is True]
    except (OSError, ValueError, RecursionError):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                names = _JS_ENABLED.findall(f.read())
        except (OSError, ValueError):
            return []
    return list(dict.fromkeys(n for n in names if isinstance(n, str) and n))


def _read_plugin_code(path: str) -> PluginCode:
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return PluginCode(f.read())


def extract_plugin_code_strings(game_dir: str, data_dir: str, refs: "GameReferences" = None,
                                log: Callable = print) -> Dict[str, Dict[str, str]]:
    """Text for the player written in the code of the enabled plugins (js/plugins/*.js)."""
    js_dir = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "js")
    files = {}
    for name in _enabled_plugins(os.path.join(js_dir, "plugins.js")):
        path = os.path.join(js_dir, "plugins", f"{name}.js")
        if name == _FONT_PATCH_PLUGIN or not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, game_dir).replace(os.sep, '/')
        try:
            files.setdefault(rel, _read_plugin_code(path))
        except (OSError, ValueError, RecursionError) as e:
            log(f"   ⚠️ Could not read {rel}: {e}")
    lookups = set().union(*(code.lookups for code in files.values()))
    arguments = set().union(*(code.arguments for code in files.values()))
    all_strings = {}
    for rel, code in files.items():
        strings = code.strings(lookups, arguments, refs)
        if strings:
            all_strings[rel] = strings
            log(f"   🧩 {rel}: {len(strings)} strings (plugin code)")
    return all_strings


# ============================================================
# Ruby Marshal parser (pure Python) — for VX Ace / VX / XP
# ============================================================
import struct
import io

class RubyMarshalReader:
    """Minimal Ruby Marshal 4.8 reader.  Enough to extract RPG Maker objects."""

    def __init__(self, data: bytes):
        self._io = io.BytesIO(data)
        self._symbols = []
        self._objects = []

    # -- primitives --
    def _read_byte(self) -> int:
        b = self._io.read(1)
        if not b:
            raise EOFError
        return b[0]

    def _read_bytes(self, n: int) -> bytes:
        return self._io.read(n)

    def _read_fixnum(self) -> int:
        c = struct.unpack('b', self._io.read(1))[0]
        if c == 0:
            return 0
        if 5 < c:
            return c - 5
        if -5 <= c < 0:
            return c + 5
        if c > 0:
            x = 0
            for i in range(c):
                x |= self._read_byte() << (8 * i)
            return x
        c = -c
        x = -1
        for i in range(c):
            x &= ~(0xff << (8 * i))
            x |= self._read_byte() << (8 * i)
        return x

    def _read_raw_string(self) -> bytes:
        n = self._read_fixnum()
        return self._read_bytes(n)

    # -- top-level --
    def load(self):
        major = self._read_byte()
        minor = self._read_byte()
        return self._read_value()

    def _read_value(self):
        tag = chr(self._read_byte())

        if tag == '0':  # nil
            return None
        if tag == 'T':
            return True
        if tag == 'F':
            return False
        if tag == 'i':  # Fixnum
            return self._read_fixnum()
        if tag == 'f':  # Float
            s = self._read_raw_string()
            return float(s)
        if tag == ':':  # Symbol
            name = self._read_raw_string().decode('utf-8', errors='replace')
            self._symbols.append(name)
            return ('__sym__', name)
        if tag == ';':  # Symbol ref
            idx = self._read_fixnum()
            name = self._symbols[idx] if idx < len(self._symbols) else f'sym_{idx}'
            return ('__sym__', name)
        if tag == '"':  # Raw string
            s = self._read_raw_string()
            obj_id = len(self._objects)
            self._objects.append(s)
            return s
        if tag == 'I':  # Instance (usually string with encoding)
            obj = self._read_value()
            n_ivars = self._read_fixnum()
            encoding = 'utf-8'
            for _ in range(n_ivars):
                k = self._read_value()
                v = self._read_value()
                k_name = k[1] if isinstance(k, tuple) and k[0] == '__sym__' else str(k)
                if k_name == 'E' and v is True:
                    encoding = 'utf-8'
                elif k_name == 'encoding':
                    if isinstance(v, bytes):
                        encoding = v.decode('ascii', errors='replace')
            if isinstance(obj, bytes):
                try:
                    return obj.decode(encoding, errors='replace')
                except Exception:
                    return obj.decode('utf-8', errors='replace')
            return obj
        if tag == '[':  # Array
            n = self._read_fixnum()
            arr = []
            obj_id = len(self._objects)
            self._objects.append(arr)
            for _ in range(n):
                arr.append(self._read_value())
            return arr
        if tag == '{':  # Hash
            n = self._read_fixnum()
            h = {}
            obj_id = len(self._objects)
            self._objects.append(h)
            for _ in range(n):
                k = self._read_value()
                v = self._read_value()
                # Flatten symbol keys
                if isinstance(k, tuple) and k[0] == '__sym__':
                    k = k[1]
                h[k] = v
            return h
        if tag == 'o':  # Object
            klass = self._read_value()
            klass_name = klass[1] if isinstance(klass, tuple) and klass[0] == '__sym__' else str(klass)
            n_ivars = self._read_fixnum()
            obj = {'__class__': klass_name}
            obj_id = len(self._objects)
            self._objects.append(obj)
            for _ in range(n_ivars):
                k = self._read_value()
                v = self._read_value()
                k_name = k[1] if isinstance(k, tuple) and k[0] == '__sym__' else str(k)
                # Strip leading @ from instance var names
                if k_name.startswith('@'):
                    k_name = k_name[1:]
                obj[k_name] = v
            return obj
        if tag == '@':  # Object ref
            idx = self._read_fixnum()
            return self._objects[idx] if idx < len(self._objects) else None
        if tag == 'l':  # Bignum
            sign = chr(self._read_byte())
            n = self._read_fixnum()
            val = 0
            for i in range(n * 2):
                val |= self._read_byte() << (8 * i)
            return val if sign == '+' else -val
        if tag == 'u':  # User-defined (Table, Tone, Color, etc.) — skip data
            klass = self._read_value()
            data = self._read_raw_string()
            klass_name = klass[1] if isinstance(klass, tuple) and klass[0] == '__sym__' else str(klass)
            obj = {'__class__': klass_name, '__userdata__': True}
            self._objects.append(obj)
            return obj
        if tag == 'U':  # User marshal
            klass = self._read_value()
            val = self._read_value()
            return val
        if tag == 'e':  # Extended module
            mod = self._read_value()
            return self._read_value()
        if tag == 'C':  # Subclass of built-in
            klass = self._read_value()
            return self._read_value()

        # Unknown tag — try to skip gracefully
        return None


def _marshal_load(filepath: str):
    """Load a Ruby Marshal file and return the deserialized Python object."""
    with open(filepath, 'rb') as f:
        data = f.read()
    reader = RubyMarshalReader(data)
    return reader.load()


def _extract_marshal_strings(obj, prefix: str, strings: dict):
    """Recursively extract translatable strings from a deserialized Marshal object."""
    if obj is None:
        return
    if isinstance(obj, dict):
        cls = obj.get('__class__', '')
        # Skip non-data classes
        if obj.get('__userdata__'):
            return
        for field in _TRANSLATABLE_FIELDS + ['display_name']:
            val = obj.get(field)
            if isinstance(val, str) and _is_translatable(val):
                strings[f"{prefix}_{field}"] = val
        # Event commands — list of RPG::EventCommand objects
        cmd_list = obj.get('list')
        if isinstance(cmd_list, list):
            for ci, cmd in enumerate(cmd_list):
                if isinstance(cmd, dict) and cmd.get('__class__', '').endswith('EventCommand'):
                    code = cmd.get('code', 0)
                    params = cmd.get('parameters', [])
                    if code in _DIALOG_CODES and params:
                        text = params[0] if isinstance(params[0], str) else None
                        if text and _is_translatable(text):
                            strings[f"{prefix}_cmd_{ci}"] = text
                    elif code == _CHOICE_CODE and params:
                        choices = params[0] if isinstance(params[0], list) else []
                        for chi, ch in enumerate(choices):
                            if isinstance(ch, str) and _is_translatable(ch):
                                strings[f"{prefix}_cmd_{ci}_ch_{chi}"] = ch
                    elif code == _NAME_CODE and len(params) >= 2:
                        name = params[1] if isinstance(params[1], str) else None
                        if name and _is_translatable(name):
                            strings[f"{prefix}_cmd_{ci}_chname"] = name
                    elif code == _NICKNAME_CODE and len(params) >= 2:
                        nick = params[1] if isinstance(params[1], str) else None
                        if nick and _is_translatable(nick):
                            strings[f"{prefix}_cmd_{ci}_chnick"] = nick
        # Pages (for map events)
        pages = obj.get('pages')
        if isinstance(pages, list):
            for pi, page in enumerate(pages):
                if isinstance(page, dict):
                    _extract_marshal_strings(page, f"{prefix}_pg_{pi}", strings)
        # Events hash (for maps)
        events = obj.get('events')
        if isinstance(events, dict):
            for ev_id, ev in events.items():
                if isinstance(ev, dict):
                    ev_name = ev.get('name', '')
                    if isinstance(ev_name, str) and _is_translatable(ev_name):
                        strings[f"{prefix}_ev_{ev_id}_name"] = ev_name
                    _extract_marshal_strings(ev, f"{prefix}_ev_{ev_id}", strings)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, dict):
                _extract_marshal_strings(item, f"{prefix}_{idx}", strings)


def extract_marshal_data(data_dir: str, ext: str, log: Callable = print
                         ) -> Dict[str, Dict[str, str]]:
    """Extract translatable strings from Ruby Marshal data files (.rvdata2/.rvdata/.rxdata)."""
    all_strings = {}
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(ext)])
    log(f"📦 Found {len(files)} {ext} files")

    # Database files to process
    db_names = ['Actors', 'Armors', 'Classes', 'CommonEvents', 'Enemies',
                'Items', 'Skills', 'States', 'System', 'Weapons']

    for fname in files:
        path = os.path.join(data_dir, fname)
        base = os.path.splitext(fname)[0]
        try:
            obj = _marshal_load(path)
        except Exception as e:
            log(f"   ⚠️ Failed to parse {fname}: {e}")
            continue

        strings = {}

        if base.startswith('Map') and base[3:].isdigit():
            # Map file
            if isinstance(obj, dict):
                dn = obj.get('display_name', '')
                if isinstance(dn, str) and _is_translatable(dn):
                    strings['display_name'] = dn
                _extract_marshal_strings(obj, 'map', strings)
        elif base in db_names:
            if isinstance(obj, list):
                for idx, entry in enumerate(obj):
                    if isinstance(entry, dict):
                        _extract_marshal_strings(entry, f"{idx}", strings)
            elif isinstance(obj, dict):
                _extract_marshal_strings(obj, base.lower(), strings)
        elif base == 'System':
            if isinstance(obj, dict):
                for field in ['game_title', 'title', 'currency_unit']:
                    val = obj.get(field)
                    if isinstance(val, str) and _is_translatable(val):
                        strings[field] = val
                # Words/terms
                words = obj.get('words') or obj.get('terms')
                if isinstance(words, dict):
                    for k, v in words.items():
                        if isinstance(v, str) and _is_translatable(v):
                            strings[f"terms_{k}"] = v
                        elif isinstance(v, list):
                            for vi, vv in enumerate(v):
                                if isinstance(vv, str) and _is_translatable(vv):
                                    strings[f"terms_{k}_{vi}"] = vv
        else:
            # Generic — try to extract from any structure
            if isinstance(obj, list):
                for idx, entry in enumerate(obj):
                    if isinstance(entry, dict):
                        _extract_marshal_strings(entry, f"{idx}", strings)

        if strings:
            all_strings[fname] = strings
            log(f"   📄 {fname}: {len(strings)} strings")

    return all_strings


# ============================================================
# RPG Maker 2000/2003 binary parser (.ldb / .lmu / .lmt)
# ============================================================

def _ber_read(f) -> int:
    """Read a BER-encoded variable-length integer."""
    result = 0
    shift = 0
    while True:
        b = f.read(1)
        if not b:
            raise EOFError
        byte = b[0]
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            break
        shift += 7
    return result


def _read_rm2k_string(f, encoding='shift_jis') -> str:
    """Read a BER-length-prefixed string."""
    length = _ber_read(f)
    raw = f.read(length)
    try:
        return raw.decode(encoding, errors='replace')
    except Exception:
        return raw.decode('utf-8', errors='replace')


def _skip_rm2k_chunk(f):
    """Skip a BER-length-prefixed chunk."""
    length = _ber_read(f)
    f.read(length)


def extract_rm2k3_ldb(filepath: str, log: Callable = print
                      ) -> Dict[str, Dict[str, str]]:
    """Extract translatable strings from RPG Maker 2000/2003 LDB (database) file."""
    all_strings = {}
    basename = os.path.basename(filepath)

    # Detect encoding — try shift_jis first (Japanese), then cp949 (Korean), gbk (Chinese)
    encoding = 'shift_jis'

    try:
        with open(filepath, 'rb') as f:
            # Read header string
            header = _read_rm2k_string(f, 'ascii')
            if 'RPG_RT' not in header and 'LcfDataBase' not in header:
                log(f"⚠️ {basename}: unexpected header '{header}'")
                return {}

            strings = {}
            # The LDB is a sequence of tagged sections
            # Each section: tag(BER) + length(BER) + data
            # Key sections: 0x0B=Actors, 0x0C=Skills, 0x0D=Items,
            #   0x0E=Enemies, 0x11=Classes, 0x12=System terms
            section_names = {
                0x0B: 'Actors', 0x0C: 'Skills', 0x0D: 'Items',
                0x0E: 'Enemies', 0x0F: 'Troops', 0x10: 'Terrains',
                0x11: 'States', 0x12: 'Animations', 0x13: 'ChipSets',
                0x14: 'Terms', 0x15: 'System', 0x16: 'Switches',
                0x17: 'Variables', 0x18: 'CommonEvents',
            }
            # String field tags within each DB entry (simplified)
            # Actors: 0x01=name, 0x02=title, 0x07=skill_name
            # Items: 0x01=name, 0x02=description
            # Skills: 0x01=name, 0x02=description
            string_tags = {0x01, 0x02, 0x03, 0x07}

            while True:
                try:
                    section_tag = _ber_read(f)
                except EOFError:
                    break

                section_len = _ber_read(f)
                section_end = f.tell() + section_len
                section_name = section_names.get(section_tag, f"section_{section_tag:02x}")

                if section_tag in (0x0B, 0x0C, 0x0D, 0x0E, 0x11):
                    # Array of entries — each entry is: index(BER) + entry_data
                    try:
                        count = _ber_read(f)
                        for _ in range(count):
                            entry_idx = _ber_read(f)
                            entry_len = _ber_read(f)
                            entry_end = f.tell() + entry_len
                            while f.tell() < entry_end:
                                try:
                                    field_tag = _ber_read(f)
                                    field_len = _ber_read(f)
                                    field_data = f.read(field_len)
                                    if field_tag in string_tags and field_data:
                                        try:
                                            text = field_data.decode(encoding, errors='replace')
                                            if _is_translatable(text):
                                                key = f"{section_name}_{entry_idx}_f{field_tag:02x}"
                                                strings[key] = text
                                        except Exception:
                                            pass
                                except EOFError:
                                    break
                    except Exception:
                        f.seek(section_end)
                elif section_tag == 0x14:
                    # Terms section — flat list of strings for menu text
                    try:
                        term_idx = 0
                        pos_start = f.tell()
                        while f.tell() < section_end:
                            try:
                                t_tag = _ber_read(f)
                                t_len = _ber_read(f)
                                t_data = f.read(t_len)
                                if t_data:
                                    try:
                                        text = t_data.decode(encoding, errors='replace')
                                        if _is_translatable(text):
                                            strings[f"Terms_{t_tag}"] = text
                                    except Exception:
                                        pass
                                term_idx += 1
                            except EOFError:
                                break
                    except Exception:
                        f.seek(section_end)
                else:
                    f.seek(section_end)

            if strings:
                all_strings[basename] = strings
                log(f"   📦 {basename}: {len(strings)} strings")

    except Exception as e:
        log(f"⚠️ Failed to parse {basename}: {e}")

    return all_strings


def extract_rm2k3_maps(game_dir: str, log: Callable = print
                       ) -> Dict[str, Dict[str, str]]:
    """Extract translatable strings from RPG Maker 2000/2003 LMU (map) files."""
    all_strings = {}
    map_files = sorted([f for f in os.listdir(game_dir)
                        if re.match(r'^Map\d+\.lmu$', f, re.IGNORECASE)])
    log(f"🗺️ Found {len(map_files)} LMU map files")

    encoding = 'shift_jis'

    for mf in map_files:
        path = os.path.join(game_dir, mf)
        strings = {}
        try:
            with open(path, 'rb') as f:
                header = _read_rm2k_string(f, 'ascii')
                # LMU structure: tagged fields, events section at tag 0x51
                file_size = os.path.getsize(path)
                while f.tell() < file_size:
                    try:
                        tag = _ber_read(f)
                        length = _ber_read(f)
                        chunk_end = f.tell() + length

                        if tag == 0x51:  # Events section
                            try:
                                ev_count = _ber_read(f)
                                for _ in range(ev_count):
                                    ev_id = _ber_read(f)
                                    ev_len = _ber_read(f)
                                    ev_end = f.tell() + ev_len
                                    # Parse event fields
                                    while f.tell() < ev_end:
                                        try:
                                            ft = _ber_read(f)
                                            fl = _ber_read(f)
                                            fd = f.read(fl)
                                            # 0x01=name, 0x05=pages contain commands
                                            if ft == 0x01 and fd:
                                                try:
                                                    text = fd.decode(encoding, errors='replace')
                                                    if _is_translatable(text):
                                                        strings[f"ev_{ev_id}_name"] = text
                                                except Exception:
                                                    pass
                                            # Event commands with text are in pages
                                            # Command strings have codes 10110 (show text)
                                            # For simplicity, extract all non-trivial strings
                                            elif ft in (0x02, 0x03, 0x04, 0x15, 0x16) and fd:
                                                try:
                                                    text = fd.decode(encoding, errors='replace')
                                                    if _is_translatable(text) and len(text) > 2:
                                                        strings[f"ev_{ev_id}_f{ft:02x}"] = text
                                                except Exception:
                                                    pass
                                        except EOFError:
                                            break
                            except Exception:
                                f.seek(chunk_end)
                        else:
                            f.seek(chunk_end)
                    except EOFError:
                        break
        except Exception as e:
            log(f"   ⚠️ Failed to parse {mf}: {e}")
            continue

        if strings:
            all_strings[mf] = strings
            log(f"   📄 {mf}: {len(strings)} strings")

    return all_strings


# Subfolder of originals_backup for files of the game folder itself ("./story.json"): a backup
# without a subfolder is a data file of an older version
_ROOT_BACKUP = "_game_root"


def _backup_name(filename: str) -> str:
    """Path inside originals_backup of a translation map file (undone by _restore_destination)."""
    return f"{_ROOT_BACKUP}/{filename[2:]}" if filename.startswith("./") else filename


def _restore_destination(rel: str, data_dir: str, game_dir: str) -> str:
    """Where a file of originals_backup goes back to: its path from the game folder, or the data
    folder for a legacy backup without a subfolder."""
    folder, _, name = rel.replace(os.sep, '/').rpartition('/')
    if folder == _ROOT_BACKUP:
        return os.path.join(game_dir, name)
    return os.path.join(game_dir if folder else data_dir, rel)


def extract_all(game_dir: str, log: Callable = print, plugin_code: bool = True
                ) -> Tuple[str, str, Dict[str, Dict[str, str]]]:
    """Full extraction pipeline. Returns (version, data_dir, all_strings).

    *plugin_code*: also the menu and UI words in the code of the plugins (js/plugins/*.js, MV / MZ;
    the ``gtool_translate_plugin_code`` setting).
    """
    version, data_dir = detect_version(game_dir)
    if version == RPGMakerVersion.UNKNOWN:
        log("❌ Could not detect RPG Maker version")
        return version, "", {}

    log(f"🎮 Detected RPG Maker {version.upper()}")
    log(f"📁 Data directory: {data_dir}")

    # Always restore originals before extracting so the translation map is
    # built from clean Japanese data, never from previously-patched files.
    backup_dir = os.path.join(game_dir, "GTool_Translation", "originals_backup")

    if os.path.isdir(backup_dir):
        # Walk backup dir recursively to restore files in their original subfolder structure
        backed_files = []
        for root, _dirs, files in os.walk(backup_dir):
            for fn in files:
                src = os.path.join(root, fn)
                rel = os.path.relpath(src, backup_dir)  # e.g. www/data/Map001.json or Map001.json
                backed_files.append((src, rel))
        if backed_files:
            log(f"🔄 Restoring {len(backed_files)} original files from backup...")
            for src, rel in backed_files:
                dst = _restore_destination(rel, data_dir, game_dir)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
            log("✅ Originals restored — extracting from clean data")

    # Compute the relative path from game root to data dir (e.g. "www/data" or "data")
    data_prefix = os.path.relpath(data_dir, game_dir).replace(os.sep, '/')

    extra_strings = {}  # keyed by their path from the game folder already
    if version in (RPGMakerVersion.MV, RPGMakerVersion.MZ):
        libraries = find_event_libraries(game_dir, data_dir, log)
        refs = GameReferences(game_dir, data_dir, libraries)
        db_strings = extract_db_strings(data_dir, log, refs)
        map_strings = extract_map_strings(data_dir, log, refs)
        all_strings = {**db_strings, **map_strings}
        extra_strings = extract_library_strings(libraries, refs, log)
        extra_strings.update(extract_plugin_param_strings(game_dir, data_dir, refs, log))
        if plugin_code:
            extra_strings.update(extract_plugin_code_strings(game_dir, data_dir, refs, log))
    elif version == RPGMakerVersion.VX_ACE:
        log("📦 Parsing Ruby Marshal (.rvdata2) files...")
        all_strings = extract_marshal_data(data_dir, '.rvdata2', log)
    elif version == RPGMakerVersion.VX:
        log("📦 Parsing Ruby Marshal (.rvdata) files...")
        all_strings = extract_marshal_data(data_dir, '.rvdata', log)
    elif version == RPGMakerVersion.XP:
        log("📦 Parsing Ruby Marshal (.rxdata) files...")
        all_strings = extract_marshal_data(data_dir, '.rxdata', log)
    elif version == RPGMakerVersion.RM2K3:
        log("📦 Parsing RPG Maker 2000/2003 binary files...")
        ldb_path = None
        for f in os.listdir(game_dir):
            if f.lower() == 'rpg_rt.ldb':
                ldb_path = os.path.join(game_dir, f)
                break
        all_strings = {}
        if ldb_path:
            all_strings.update(extract_rm2k3_ldb(ldb_path, log))
        all_strings.update(extract_rm2k3_maps(game_dir, log))
    else:
        all_strings = {}

    # Prefix keys with subfolder structure so translation_map.json is self-documenting
    # e.g. "Map001.json" → "www/data/Map001.json"
    if data_prefix and data_prefix != '.':
        prefixed = {}
        for filename, strings in all_strings.items():
            prefixed_key = f"{data_prefix}/{filename}"
            prefixed[prefixed_key] = strings
        all_strings = prefixed
    all_strings.update(extra_strings)

    total = sum(len(v) for v in all_strings.values())
    log(f"📊 Total extractable strings: {total}")
    return version, data_dir, all_strings


def create_translation_file(game_dir: str, all_strings: Dict,
                            log: Callable = print) -> str:
    """Save extracted strings to a translation JSON file."""
    out_dir = os.path.join(game_dir, "GTool_Translation")
    os.makedirs(out_dir, exist_ok=True)

    trans_path = os.path.join(out_dir, "translation_map.json")
    # Format: {file: {key: {"original": text, "translated": ""}}}
    trans_data = {}
    for filename, strings in all_strings.items():
        trans_data[filename] = {}
        for key, text in strings.items():
            trans_data[filename][key] = {
                "original": text,
                "translated": ""
            }

    with open(trans_path, 'w', encoding='utf-8') as f:
        json.dump(trans_data, f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in trans_data.values())
    log(f"💾 Saved translation map: {trans_path} ({total} entries)")
    return trans_path


def _get_tiktoken_encoder():
    """Lazy-load tiktoken encoder (cached after first call)."""
    if not hasattr(_get_tiktoken_encoder, '_enc'):
        try:
            import tiktoken
            _get_tiktoken_encoder._enc = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            _get_tiktoken_encoder._enc = None
    return _get_tiktoken_encoder._enc


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken, fallback to char estimate."""
    enc = _get_tiktoken_encoder()
    if enc:
        return len(enc.encode(text))
    # Fallback: ~1.5 tokens per JP char, ~0.25 tokens per EN char
    return max(1, len(text) // 2)


def build_translation_chunks(all_strings: Dict, max_chars: int = 4000,
                             max_tokens: int = None) -> List[Dict]:
    """Group extracted strings into chunks for batch translation.

    Each chunk is sent as one API request (like a "chapter").
    Returns list of dicts with 'file', 'keys', 'texts' fields.

    If max_tokens is provided, uses tiktoken for accurate token counting
    and ignores max_chars. Otherwise falls back to max_chars.
    """
    use_tokens = max_tokens is not None
    budget = max_tokens if use_tokens else max_chars

    chunks = []
    current_chunk = {"file": "", "keys": [], "texts": []}
    current_cost = 0

    for filename, strings in all_strings.items():
        for key, text in strings.items():
            cost = _count_tokens(text) if use_tokens else len(text)
            if current_cost + cost > budget and current_chunk["keys"]:
                chunks.append(current_chunk)
                current_chunk = {"file": "", "keys": [], "texts": []}
                current_cost = 0

            current_chunk["file"] = filename
            current_chunk["keys"].append(f"{filename}::{key}")
            current_chunk["texts"].append(text)
            current_cost += cost

    if current_chunk["keys"]:
        chunks.append(current_chunk)

    return chunks


_ESC_PATTERN = re.compile(
    r'\\+[a-zA-Z]\[\d+\]|\\+[a-zA-Z](?![a-zA-Z])|\\+[{}GS$.|!><^]'
)


def _strip_escape_wrapping(text: str):
    """Strip leading/trailing RPG Maker escape codes from text.

    Returns (prefix_codes, clean_text, suffix_codes).
    Only strips codes at the very start/end — mid-text codes are preserved.
    """
    remaining = text

    # Extract leading codes
    prefix = ""
    while True:
        m = _ESC_PATTERN.match(remaining)
        if m:
            prefix += m.group()
            remaining = remaining[m.end():]
        else:
            break

    # Extract trailing codes — match a contiguous block of escape codes at the end
    suffix_match = re.search(
        r'(' + _ESC_PATTERN.pattern + r')+$', remaining
    )
    if suffix_match:
        suffix = suffix_match.group()
        remaining = remaining[:suffix_match.start()]
    else:
        suffix = ""

    return prefix, remaining, suffix


def _is_escape_only(text: str) -> bool:
    """True if text contains ONLY RPG Maker escape codes with no real content."""
    if not text or not text.strip():
        return True
    return not _ESC_PATTERN.sub('', text).strip()


# Regex to detect text that contains Japanese characters (hiragana/katakana/CJK)
_HAS_JAPANESE = re.compile(r'[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]')


def scrub_stale_progress(progress: Dict, all_strings: Dict,
                         log: Callable = print) -> int:
    """Detect and remove stale progress entries whose original text changed.

    When originals are restored from backup, the extracted text changes
    back to Japanese while progress may still hold translations that were
    made from corrupted (English) originals.  These stale translations
    would be silently reapplied, breaking the game.

    Detection: for each progress key, look up the current original text
    from all_strings.  If the original contains Japanese characters but
    the progress translation is suspiciously short compared to the
    original, or lacks any target-language text, invalidate it.

    Returns the number of invalidated entries.
    """
    # Build lookup: progress_key -> original text
    originals = {}
    for filename, strings in all_strings.items():
        for key, text in strings.items():
            pkey = f"{filename}::{key}"
            originals[pkey] = text

    stale_keys = []
    for pkey, translated in list(progress.items()):
        if not isinstance(translated, str) or not translated:
            continue
        original = originals.get(pkey)
        if not original:
            continue  # key no longer exists in extraction — harmless orphan

        # If original has Japanese but translation is suspiciously bad:
        if _HAS_JAPANESE.search(original):
            # 1. Translation is far too short relative to original
            #    (e.g. orig=28chars JP, trans=2chars "On")
            #    Japanese→English typically produces 0.6-2x char ratio.
            #    Anything below 0.35x for text >10 chars is suspicious.
            orig_len = len(original.strip())
            trans_len = len(translated.strip())
            if orig_len > 10 and trans_len < orig_len * 0.35:
                stale_keys.append(pkey)
                continue

            # 2. Translation is identical to original (was never translated)
            if translated.strip() == original.strip():
                stale_keys.append(pkey)
                continue

            # 3. Translation is mostly escape codes with trivial text
            #    (e.g. "Protagonist is \\v", "icon\\c", "boobs\\c")
            real_text = _ESC_PATTERN.sub('', translated).strip()
            if orig_len > 15 and real_text and len(real_text) < orig_len * 0.35:
                stale_keys.append(pkey)
                continue

    if stale_keys:
        for k in stale_keys:
            del progress[k]
        log(f"🔄 Invalidated {len(stale_keys)} stale translations "
            f"(originals changed after backup restore)")

    return len(stale_keys)


def enforce_translation_consistency(progress: Dict, all_strings: Dict,
                                     log: Callable = print) -> int:
    """Ensure identical Japanese originals always get the same translation.

    RPG Maker games reuse the same text in ChangeName (320) and
    CondBranch (111) commands.  If the AI translates '留奈' as 'Runa'
    in one spot and 'Luna' in another, conditional logic breaks.

    Strategy: for each unique original text, pick the most frequent
    translation (majority vote) and overwrite all divergent entries.

    Returns the number of entries corrected.
    """
    # Build: original_text -> {translation: [pkey, ...]}
    originals = {}
    for filename, strings in all_strings.items():
        for key, text in strings.items():
            pkey = f"{filename}::{key}"
            originals[pkey] = text

    # Group progress entries by their original text
    from collections import Counter, defaultdict
    text_groups = defaultdict(list)  # original -> [(pkey, translation), ...]
    for pkey, translated in progress.items():
        if not isinstance(translated, str) or not translated.strip():
            continue
        original = originals.get(pkey)
        if not original:
            continue
        text_groups[original].append((pkey, translated.strip()))

    corrected = 0
    for original, entries in text_groups.items():
        if len(entries) < 2:
            continue
        # Count translation frequencies
        translations = [t for _, t in entries]
        counts = Counter(translations)
        if len(counts) <= 1:
            continue  # all consistent
        # Pick the most common translation
        best_translation = counts.most_common(1)[0][0]
        for pkey, current in entries:
            if current != best_translation:
                progress[pkey] = best_translation
                corrected += 1

    if corrected:
        log(f"🔗 Enforced translation consistency: {corrected} entries "
            f"aligned to majority translation")

    return corrected

def format_chunk_for_translation(chunk: Dict) -> str:
    """Format a chunk into a numbered list for the AI to translate.

    Strips leading/trailing escape codes and stores them in
    chunk['_escape_map'] so parse_translated_chunk can reattach them.
    Pure escape-code entries are stored in chunk['_auto_copy'] and
    excluded from the AI prompt.
    """
    lines = []
    chunk["_escape_map"] = {}   # idx -> (prefix, suffix)
    chunk["_auto_copy"] = {}    # idx -> original text (escape-only, skip AI)

    for i, text in enumerate(chunk["texts"]):
        # Pure escape-code entry — auto-copy, don't send to AI
        if _is_escape_only(text):
            chunk["_auto_copy"][i] = text
            continue

        prefix, clean, suffix = _strip_escape_wrapping(text)
        if prefix or suffix:
            chunk["_escape_map"][i] = (prefix, suffix)
        # Use 1-based numbering for the AI prompt
        lines.append(f"[{i + 1}] {clean}")

    return "\n".join(lines)


def _clean_translation(text: str) -> str:
    """Clean up messy AI translation output.

    Handles common LLM quirks per-line:
    - 'original text -> translation' → keep only the translation
    - '"quoted translation"' → strip quotes
    Works on multi-line entries, preserving line count.
    """
    if not text or not text.strip():
        return text.strip()

    lines = text.split('\n')
    cleaned = []
    for line in lines:
        t = line.strip()

        # Strip 'original -> translation' pattern (keep right side)
        arrow_match = re.search(r'\s*->\s*', t)
        if arrow_match:
            right = t[arrow_match.end():].strip()
            if right:
                t = right

        # Strip surrounding quotes
        if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
            t = t[1:-1].strip()

        cleaned.append(t)

    return '\n'.join(cleaned)


def parse_translated_chunk(response: str, chunk: Dict) -> Dict[str, str]:
    """Parse numbered translation response back into key->translation map.

    Handles multi-line entries where each [N] block can span multiple
    lines until the next [N+1] tag or end of response.
    Also cleans up common LLM output quirks (arrows, quotes, references).
    """
    translations = {}
    keys = chunk["keys"]

    # Two-step split: protect escape codes, then split on [N] markers.
    #
    # Problem: RPG Maker escape codes like \c[27], \v[261], \N[1] and
    # conditional codes like s[140], v[101] all contain [digits] that
    # could be mistaken for entry markers.
    #
    # Solution: temporarily replace known false-positive patterns with
    # placeholders, split freely, then restore.
    _PH = "\x00#"  # placeholder prefix
    _protected = []

    def _protect(m):
        _protected.append(m.group())
        return f"{_PH}{len(_protected) - 1}\x00"

    work = response.strip()
    # Protect \X[N] — RPG Maker escape codes (\c[27], \v[261], \N[1], etc.)
    work = re.sub(r'\\[a-zA-Z]\[\d+\]', _protect, work)
    # Protect single-letter conditional codes preceded by non-letter
    work = re.sub(r'(?<![a-zA-Z])([a-zA-Z])\[(\d+)\]', _protect, work)

    parts = re.split(r'\[(\d+)\]\s*', work)

    # Restore placeholders in every part
    def _restore(text):
        return re.sub(r'\x00#(\d+)\x00',
                      lambda m: _protected[int(m.group(1))], text)

    parts = [_restore(p) for p in parts]

    if len(parts) > 2:
        # First pass: collect raw translations
        raw = {}
        idx = 1
        while idx < len(parts) - 1:
            try:
                num = int(parts[idx])
                text = parts[idx + 1].strip()
                key_idx = num - 1
                if 0 <= key_idx < len(keys):
                    raw[num] = (key_idx, text)
            except (ValueError, IndexError):
                pass
            idx += 2

        # Second pass: clean and resolve references
        for num, (key_idx, text) in raw.items():
            # Handle 'same as [N]' or 'same as [22]' references
            same_match = re.match(r'(?:same(?:\s+as)?)\s*\[?(\d+)\]?', text, re.IGNORECASE)
            if same_match:
                ref_num = int(same_match.group(1))
                if ref_num in raw:
                    _, ref_text = raw[ref_num]
                    text = _clean_translation(ref_text)
                else:
                    text = _clean_translation(text)
            else:
                text = _clean_translation(text)
            translations[keys[key_idx]] = text
    else:
        # Fallback: split by lines and match 1:1
        flines = [ln.strip() for ln in response.strip().split('\n') if ln.strip()]
        for j, line in enumerate(flines):
            if j < len(keys):
                clean = re.sub(r'^\d+[.)\]]\s*', '', line)
                translations[keys[j]] = _clean_translation(clean)

    # Filter out empty/whitespace-only AND escape-code-only translations
    # (AI sometimes returns bare \c, \n[1] etc. which render blank in-game)
    translations = {k: v for k, v in translations.items()
                    if v and v.strip() and not _is_escape_only(v)}

    # Reattach escape code prefixes/suffixes that were stripped before sending
    escape_map = chunk.get("_escape_map", {})
    for idx, (prefix, suffix) in escape_map.items():
        key = keys[idx]
        if key in translations:
            translations[key] = prefix + translations[key] + suffix

    # Merge in auto-copied escape-code-only entries (never sent to AI)
    auto_copy = chunk.get("_auto_copy", {})
    for idx, original_text in auto_copy.items():
        if idx < len(keys):
            translations[keys[idx]] = original_text

    return translations


def apply_translations(data_dir: str, trans_map_path: str,
                       log: Callable = print, version: str = None,
                       game_dir: str = None) -> bool:
    """Apply translations from the translation map back to game files.

    For MV/MZ (JSON): patches files directly with backups.
    For VX Ace/VX/XP/2K3 (binary): generates a patch JSON that can be
    used with a game plugin or applied via a separate tool.

    Keys in trans_data may be:
      - Prefixed with subfolder: "www/data/Map001.json" (new format)
      - Flat basename only: "Map001.json" (legacy format)
    """
    if not game_dir:
        # Infer game_dir from trans_map_path (GTool_Translation is inside game_dir)
        game_dir = os.path.dirname(os.path.dirname(trans_map_path))

    try:
        with open(trans_map_path, 'r', encoding='utf-8') as f:
            trans_data = json.load(f)
    except Exception as e:
        log(f"❌ Failed to load translation map: {e}")
        return False

    backup_dir = os.path.join(os.path.dirname(trans_map_path), "originals_backup")
    os.makedirs(backup_dir, exist_ok=True)

    # Always restore originals before patching to prevent compound corruption.
    # Without this, re-running patches already-translated files, stacking errors.
    if os.path.isdir(backup_dir):
        backed_files = []
        for root, _dirs, files in os.walk(backup_dir):
            for fn in files:
                src = os.path.join(root, fn)
                rel = os.path.relpath(src, backup_dir)
                backed_files.append((src, rel))
        if backed_files:
            log(f"🔄 Restoring {len(backed_files)} original files from backup before patching...")
            for src, rel in backed_files:
                dst = _restore_destination(rel, data_dir, game_dir)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)

    # For binary formats, we can't patch in-place easily — generate a patch file
    if version and version not in (RPGMakerVersion.MV, RPGMakerVersion.MZ):
        return _apply_binary_format_translations(data_dir, trans_data, trans_map_path, log, version)

    patched = 0
    failed_patch_keys = []  # (filename, key) pairs where translation existed but patch failed
    _first_path_logged = False
    for filename, entries in trans_data.items():
        # Support both prefixed ("www/data/Map001.json") and flat ("Map001.json") keys
        if '/' in filename or os.sep in filename:
            file_path = os.path.join(game_dir, filename)
        else:
            file_path = os.path.join(data_dir, filename)
        if not _first_path_logged:
            log(f"   📍 Path resolution: key='{filename}' → '{file_path}' (exists={os.path.exists(file_path)})")
            _first_path_logged = True
        if not os.path.exists(file_path):
            continue
        is_plugins_js = _is_plugins_js(filename)
        is_plugin_code = _is_plugin_code(filename)
        if (is_plugins_js or is_plugin_code) and not any(e.get("translated") for e in entries.values()):
            continue  # not a data file: leave it (and its backup) alone unless it changes

        # Backup original — preserve subfolder structure
        backup_path = os.path.join(backup_dir, _backup_name(filename))
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        if not os.path.exists(backup_path):
            shutil.copy2(file_path, backup_path)

        try:
            if is_plugins_js:
                raw, data, span = _read_plugins_js(file_path)
            elif is_plugin_code:
                patched_code, failed_code_keys = _read_plugin_code(file_path).patched(
                    {k: e["translated"] for k, e in entries.items() if e.get("translated")})
            else:
                data, raw = _read_game_json(file_path)
        except Exception as e:
            log(f"⚠️ Failed to read {filename}: {e}")
            continue

        file_patched = 0
        file_failed = 0
        file_untranslated = 0
        for key, entry in entries.items():
            translated = entry.get("translated", "")
            if not translated:
                file_untranslated += 1
                continue

            # Use basename for type detection (keys may be prefixed: www/data/Map001.json)
            base = os.path.basename(filename)
            if is_plugins_js:
                result = _patch_plugin_param(data, key, translated)
            elif is_plugin_code:
                result = int(key not in failed_code_keys)
            elif _LIBRARY_KEY.match(key):
                result = _patch_library_entry(data, key, translated)
            elif base.startswith("Map"):
                result = _patch_map_entry(data, key, translated)
            elif base == "System.json":
                result = _patch_system_entry(data, key, translated)
            elif base == "CommonEvents.json":
                result = _patch_common_event(data, key, translated)
            else:
                result = _patch_db_entry(data, key, translated)

            if result > 0:
                file_patched += result
            else:
                file_failed += 1
                failed_patch_keys.append((filename, key))

        if file_patched > 0:
            if is_plugins_js:
                _write_plugins_js(file_path, raw, data, span)
            elif is_plugin_code:
                with open(file_path, 'w', encoding='utf-8', newline='') as f:
                    f.write(patched_code)
            else:
                _write_game_json(file_path, data, raw)
            patched += file_patched

        # Per-file log with breakdown
        parts = [f"{file_patched} patched"]
        if file_failed > 0:
            parts.append(f"{file_failed} failed")
        if file_untranslated > 0:
            parts.append(f"{file_untranslated} untranslated")
        if file_patched > 0 or file_failed > 0:
            icon = "✅" if file_failed == 0 else "⚠️"
            log(f"   {icon} {filename}: {' | '.join(parts)}")

    # ── Summary ──────────────────────────────────────────────────
    total_strings = sum(len(entries) for entries in trans_data.values())
    total_had_translation = patched + len(failed_patch_keys)
    total_untranslated = total_strings - total_had_translation
    log(f"🎮 Total: {patched} strings patched into game files")
    if len(failed_patch_keys) > 0:
        log(f"❌ Patch failures: {len(failed_patch_keys)} strings had translations but couldn't be applied (structural mismatch)")
    if total_untranslated > 0:
        log(f"⚠️ Untranslated: {total_untranslated} strings remaining ({total_untranslated * 100 // total_strings}%)")
    if total_untranslated == 0 and len(failed_patch_keys) == 0:
        log(f"✅ All {total_strings} strings translated and patched!")

    # ── Invalidate failed patches & empty translations ────────────
    # Clear failed/empty keys from translation_map.json and progress.json
    # so they will be re-sent for translation on the next run.
    trans_map_dirty = False

    if failed_patch_keys:
        log(f"🔄 Invalidating {len(failed_patch_keys)} failed keys for re-translation on next run...")
        for fn, key in failed_patch_keys:
            if fn in trans_data and key in trans_data[fn]:
                trans_data[fn][key]["translated"] = ""
        trans_map_dirty = True

    # Also detect empty/whitespace/escape-code-only translations that slipped
    # into the map (e.g. from older runs).
    empty_translation_keys = []
    for fn, entries in trans_data.items():
        for key, entry in entries.items():
            translated = entry.get("translated", "")
            if not isinstance(translated, str) or not translated:
                continue
            # Whitespace-only or escape-code-only
            if not translated.strip() or _is_escape_only(translated):
                empty_translation_keys.append((fn, key))
                entry["translated"] = ""
                trans_map_dirty = True

    if empty_translation_keys:
        log(f"🧹 Found {len(empty_translation_keys)} invalid translations (whitespace/escape-code-only) — cleared for re-translation")

    if trans_map_dirty:
        try:
            with open(trans_map_path, 'w', encoding='utf-8') as f:
                json.dump(trans_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log(f"⚠️ Failed to update translation map: {e}")

    # Clean progress.json: remove failed patches + empty/escape-only translations
    all_invalid_keys = failed_patch_keys + empty_translation_keys
    if all_invalid_keys:
        progress_path = get_progress_path(game_dir)
        try:
            if os.path.exists(progress_path):
                with open(progress_path, 'r', encoding='utf-8') as f:
                    progress_data = json.load(f)
                invalidated = 0
                # Scan for empty-valued or escape-only keys in progress
                # (from older runs where these weren't filtered)
                bad_progress_keys = [
                    k for k, v in progress_data.items()
                    if isinstance(v, str) and (not v.strip() or _is_escape_only(v))
                ]
                for k in bad_progress_keys:
                    del progress_data[k]
                    invalidated += 1
                for fn, key in all_invalid_keys:
                    full_key = f"{fn}::{key}"
                    if full_key in progress_data:
                        del progress_data[full_key]
                        invalidated += 1
                if invalidated > 0:
                    with open(progress_path, 'w', encoding='utf-8') as f:
                        json.dump(progress_data, f, ensure_ascii=False, indent=2)
                    log(f"   🗑️ Removed {invalidated} invalid keys from progress — will re-translate next run")
        except Exception as e:
            log(f"⚠️ Failed to update progress file: {e}")

    # Apply GTool settings (font size, etc.)
    _apply_gtool_settings(data_dir, os.path.dirname(trans_map_path), log)

    return True


_GTOOL_PLUGIN_JS = """\
/*:
 * @plugindesc GTool Translation Patch - Auto-generated by Glossarion
 * @author Glossarion GTool
 *
 * @help Sets base font size and auto-shrinks dialog lines that overflow.
 * Edit GTool_Translation/settings.json to configure:
 *   fontSize     - base font size (default: {FONT_SIZE})
 *   minFontSize  - smallest auto-shrink size (default: 14)
 */
(function() {
    var fs = require('fs');
    var path = require('path');
    var base = path.dirname(process.mainModule.filename);
    var settingsPath = path.join(base, 'GTool_Translation', 'settings.json');
    var S = { fontSize: {FONT_SIZE}, minFontSize: 14 };
    try {
        if (fs.existsSync(settingsPath)) {
            var loaded = JSON.parse(fs.readFileSync(settingsPath, 'utf8'));
            for (var k in loaded) S[k] = loaded[k];
        }
    } catch(e) {}

    // Strip escape codes to get raw visible text for measurement
    function stripCodes(t) {
        return t.replace(/\\\\[A-Za-z]\\[[^\\]]*\\]/g, '')
                .replace(/\\\\[.!|><%{}$^]/g, '')
                .replace(/\\x1b[A-Za-z]\\[[^\\]]*\\]/g, '')
                .replace(/\\x1b./g, '');
    }

    // Base font size override for all windows
    var _WB_resetFontSettings = Window_Base.prototype.resetFontSettings;
    Window_Base.prototype.resetFontSettings = function() {
        _WB_resetFontSettings.call(this);
        if (S.fontSize) this.contents.fontSize = S.fontSize;
    };

    // Auto-shrink for message windows specifically
    var _WM_startMessage = Window_Message.prototype.startMessage;
    Window_Message.prototype.startMessage = function() {
        _WM_startMessage.call(this);
        if (!this._textState || !S.fontSize) return;
        var text = this._textState.text || '';
        var lines = text.split('\\n');
        var maxW = this.contentsWidth ? this.contentsWidth() : this.contents.width;
        var bestSize = S.fontSize;
        // Check each line's width at current font size
        this.contents.fontSize = S.fontSize;
        for (var i = 0; i < lines.length; i++) {
            var raw = stripCodes(lines[i]);
            if (!raw) continue;
            var tw = this.textWidth(raw);
            if (tw > maxW) {
                var needed = Math.floor(S.fontSize * maxW / tw);
                if (needed < bestSize) bestSize = needed;
            }
        }
        if (bestSize < S.fontSize) {
            bestSize = Math.max(S.minFontSize, bestSize);
            this.contents.fontSize = bestSize;
        }
    };

    // Also shrink per-page in case of multi-page messages
    var _WM_newPage = Window_Message.prototype.newPage;
    Window_Message.prototype.newPage = function(textState) {
        _WM_newPage.call(this, textState);
        if (!textState || !S.fontSize) return;
        var text = textState.text ? textState.text.substring(textState.index) : '';
        var nextPageBreak = text.indexOf('\\f');
        var pageText = nextPageBreak >= 0 ? text.substring(0, nextPageBreak) : text;
        var lines = pageText.split('\\n');
        var maxW = this.contentsWidth ? this.contentsWidth() : this.contents.width;
        var bestSize = S.fontSize;
        this.contents.fontSize = S.fontSize;
        for (var i = 0; i < lines.length; i++) {
            var raw = stripCodes(lines[i]);
            if (!raw) continue;
            var tw = this.textWidth(raw);
            if (tw > maxW) {
                var needed = Math.floor(S.fontSize * maxW / tw);
                if (needed < bestSize) bestSize = needed;
            }
        }
        if (bestSize < S.fontSize) {
            this.contents.fontSize = Math.max(S.minFontSize, bestSize);
        }
    };
})();
"""

_DEFAULT_SETTINGS = {
    "fontSize": 22,
    "minFontSize": 14,
    "imageTranslation": {
        "scanDirectories": ["titles1", "titles2", "pictures", "system"],
        "skipPatterns": ["*battle*", "*animation*"]
    }
}

# ============================================================
# RPG Maker Image Asset Translation (Phases 1-4)
# ============================================================

# RPGMV encrypted file header signature
_RPGMV_HEADER = bytes([
    0x52, 0x50, 0x47, 0x4D, 0x56, 0x00, 0x00, 0x00,
    0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
])

# Directories likely to contain text-bearing images
_IMAGE_SCAN_DIRS = ["titles1", "titles2", "pictures", "system"]

# Directories to skip (unlikely to contain translatable text)
_IMAGE_SKIP_DIRS = {
    "animations", "battlebacks1", "battlebacks2", "characters",
    "enemies", "faces", "parallaxes", "sv_actors", "sv_enemies",
    "tilesets", "balloon",
}

# Encrypted image extensions
_ENCRYPTED_IMG_EXT = {".rpgmvp", ".png_"}
_PLAIN_IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class ImageEntry:
    """Represents a single game image asset for translation."""
    original_path: str        # Path to encrypted/original file
    decrypted_png: bytes = b''  # Decrypted PNG data
    category: str = ''        # 'title', 'picture', 'system'
    has_text: bool = False    # Vision AI detection result
    is_encrypted: bool = False
    relative_path: str = ''   # Relative path from game img/ root


# -- Phase 1: Decryption / Encryption --------------------------

def get_encryption_key(data_dir: str) -> Optional[str]:
    """Read encryption key from System.json.

    Returns the hex key string, or None if images aren't encrypted.
    """
    sys_path = os.path.join(data_dir, "System.json")
    if not os.path.exists(sys_path):
        return None
    try:
        with open(sys_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not data.get("hasEncryptedImages"):
            return None
        key = data.get("encryptionKey", "")
        return key if key else None
    except Exception:
        return None


def _hex_key_to_bytes(hex_key: str) -> bytes:
    """Convert a hex encryption key string to a 16-byte XOR key."""
    # Pad or truncate to exactly 32 hex chars (16 bytes)
    hex_key = hex_key.ljust(32, '0')[:32]
    return bytes.fromhex(hex_key)


def decrypt_rpgmv_image(file_path: str, key: str) -> bytes:
    """Decrypt an RPG Maker MV/MZ encrypted image.

    Format: 16-byte RPGMV header + XOR'd first 16 bytes + plain remainder.
    Returns valid PNG/JPEG bytes.
    """
    with open(file_path, 'rb') as f:
        data = f.read()

    if len(data) < 32:
        raise ValueError(f"File too small to be encrypted: {file_path}")

    # Strip the 16-byte RPGMV header
    body = data[16:]

    # XOR the first 16 bytes with the key
    key_bytes = _hex_key_to_bytes(key)
    decrypted_head = bytes(b ^ k for b, k in zip(body[:16], key_bytes))

    return decrypted_head + body[16:]


def encrypt_to_rpgmv(png_bytes: bytes, key: str) -> bytes:
    """Encrypt PNG bytes back to RPG Maker MV/MZ format.

    Reverse of decryption: prepend RPGMV header + XOR first 16 bytes.
    """
    key_bytes = _hex_key_to_bytes(key)
    encrypted_head = bytes(b ^ k for b, k in zip(png_bytes[:16], key_bytes))
    return _RPGMV_HEADER + encrypted_head + png_bytes[16:]


def _read_image_bytes(file_path: str, encryption_key: Optional[str]) -> Tuple[bytes, bool]:
    """Read image bytes, decrypting if necessary.

    Returns (image_bytes, was_encrypted).
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext in _ENCRYPTED_IMG_EXT and encryption_key:
        return decrypt_rpgmv_image(file_path, encryption_key), True
    else:
        with open(file_path, 'rb') as f:
            return f.read(), False


# -- Phase 2: Image Discovery & Filtering ----------------------

def _find_img_root(game_dir: str) -> Optional[str]:
    """Locate the img/ directory for MV/MZ games."""
    for candidate in [
        os.path.join(game_dir, "www", "img"),
        os.path.join(game_dir, "img"),
    ]:
        if os.path.isdir(candidate):
            return candidate
    return None


def discover_translatable_images(
    game_dir: str,
    data_dir: str,
    log: Callable = print,
) -> List[ImageEntry]:
    """Scan game img/ directories for potential text-bearing images.

    Returns a list of ImageEntry with decrypted PNG data loaded.
    """
    img_root = _find_img_root(game_dir)
    if not img_root:
        log("⚠️ No img/ directory found — skipping image phase")
        return []

    encryption_key = get_encryption_key(data_dir)
    if encryption_key:
        log(f"🔑 Decrypting with key: {encryption_key[:8]}...")

    # Load settings for custom dirs / skip patterns
    gtool_dir = os.path.join(game_dir, "GTool_Translation")
    settings = _load_image_settings(gtool_dir)
    scan_dirs = settings.get("scanDirectories", _IMAGE_SCAN_DIRS)
    skip_patterns = settings.get("skipPatterns", [])

    entries: List[ImageEntry] = []

    for subdir in scan_dirs:
        dir_path = os.path.join(img_root, subdir)
        if not os.path.isdir(dir_path):
            continue

        category = "title" if "title" in subdir else (
            "system" if subdir == "system" else "picture")

        for fname in sorted(os.listdir(dir_path)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _ENCRYPTED_IMG_EXT and ext not in _PLAIN_IMG_EXT:
                continue

            # Apply skip patterns
            if any(fnmatch.fnmatch(fname.lower(), pat.lower()) for pat in skip_patterns):
                continue

            fpath = os.path.join(dir_path, fname)
            rel_path = os.path.join("img", subdir, fname)

            try:
                img_bytes, was_encrypted = _read_image_bytes(fpath, encryption_key)
                entries.append(ImageEntry(
                    original_path=fpath,
                    decrypted_png=img_bytes,
                    category=category,
                    is_encrypted=was_encrypted,
                    relative_path=rel_path,
                ))
            except Exception as e:
                log(f"   ⚠️ Could not read {rel_path}: {e}")

    log(f"📷 Found {len(entries)} images in {', '.join(scan_dirs)}")
    return entries


def _load_image_settings(gtool_dir: str) -> dict:
    """Load imageTranslation block from settings.json."""
    settings_path = os.path.join(gtool_dir, "settings.json")
    try:
        if os.path.exists(settings_path):
            with open(settings_path, 'r', encoding='utf-8') as f:
                settings = json.load(f)
            return settings.get("imageTranslation", {})
    except Exception:
        pass
    return {}


def _detect_mime(data: bytes) -> str:
    """Detect image MIME from magic bytes."""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return "image/png"
    if data[:3] == b'\xff\xd8\xff':
        return "image/jpeg"
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return "image/webp"
    if data[:3] == b'GIF':
        return "image/gif"
    return "image/png"  # fallback


def filter_images_with_vision(
    entries: List[ImageEntry],
    client,
    game_dir: str,
    filter_system_prompt: str = "",
    filter_user_prompt: str = "",
    temperature: float = 0.3,
    batch_size: int = 1,
    api_key: str = "",
    model: str = "",
    output_dir: str = "",
    log: Callable = print,
    stop_check: Callable = None,
) -> List[ImageEntry]:
    """Use Vision AI to detect which images contain readable text.

    Results are cached in GTool_Translation/image_scan_cache.json.

    Args:
        filter_system_prompt: System prompt for the YES/NO filter.
        filter_user_prompt:   User prompt for the YES/NO filter.
        batch_size:           Number of parallel workers for the scan.
    """
    # Defaults
    if not filter_system_prompt or not filter_system_prompt.strip():
        filter_system_prompt = (
            "You are an image analyst. "
            "Does this image contain readable text "
            "(Japanese, Chinese, Korean, or any language)? Reply with only YES or NO."
        )

    cache_path = os.path.join(game_dir, "GTool_Translation", "image_scan_cache.json")
    cache: Dict[str, bool] = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    filtered: List[ImageEntry] = []
    uncached: List[ImageEntry] = []

    # Separate cached from uncached
    for entry in entries:
        cache_key = entry.relative_path
        if cache_key in cache:
            entry.has_text = cache[cache_key]
            if entry.has_text:
                filtered.append(entry)
        else:
            uncached.append(entry)

    if not uncached:
        log(f"🤖 All {len(entries)} images cached — {len(filtered)} have text")
        return filtered

    log(f"🔍 Scanning {len(uncached)} uncached images ({len(entries) - len(uncached)} cached) "
        f"with {batch_size} worker(s)...")

    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_lock = threading.Lock()

    # Tell _send_core not to serialise requests behind the sequential lock
    _prev_batch = os.environ.get('BATCH_TRANSLATION', '')
    if batch_size > 1:
        os.environ['BATCH_TRANSLATION'] = '1'

    # Thread-local flag to force vision mode in scan threads only
    # (do NOT touch os.environ — it's process-wide and would block concurrent image gen)
    _scan_tls = threading.local()

    def _scan_single(entry):
        """Worker: check one image for text. Returns (entry, has_text)."""
        # Mark this thread as a scan thread so the API client uses vision mode
        _scan_tls.force_vision = True
        threading.current_thread()._force_vision_mode = True
        messages = [
            {"role": "system", "content": filter_system_prompt},
            {"role": "user", "content": filter_user_prompt}
        ]
        result = client.send_image(
            messages, entry.decrypted_png,
            temperature=temperature,
            context='image_scan',
        )
        answer = ""
        if isinstance(result, tuple):
            answer = (result[0] or "").strip().upper()
        elif isinstance(result, str):
            answer = result.strip().upper()
        elif hasattr(result, 'content'):
            answer = (result.content or "").strip().upper()

        return entry, answer.startswith("YES")

    try:
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            futures = {}
            for entry in uncached:
                if stop_check and stop_check():
                    break
                future = pool.submit(_scan_single, entry)
                futures[future] = entry

            for future in as_completed(futures):
                if stop_check and stop_check():
                    log("⏹️ Image scan stopped by user")
                    break
                try:
                    entry, has_text = future.result()
                    entry.has_text = has_text
                    with cache_lock:
                        cache[entry.relative_path] = has_text
                    if has_text:
                        filtered.append(entry)
                except Exception as e:
                    entry = futures[future]
                    err_str = str(e).lower()
                    # Suppress cancel-related warnings — user hit stop
                    if 'cancel' in err_str or (stop_check and stop_check()):
                        continue
                    log(f"   Warning: Vision check failed for {entry.relative_path}: {e}")
                    # On failure, include the image (false-positive is better than miss)
                    entry.has_text = True
                    filtered.append(entry)
                    with cache_lock:
                        cache[entry.relative_path] = True
    finally:
        if _prev_batch:
            os.environ['BATCH_TRANSLATION'] = _prev_batch
        elif 'BATCH_TRANSLATION' in os.environ:
            del os.environ['BATCH_TRANSLATION']

    # Save cache
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass

    log(f"Detected text in {len(filtered)} of {len(entries)} images")
    return filtered


# -- Phase 4: Result Injection ---------------------------------

def backup_game_image(entry: ImageEntry, game_dir: str, log: Callable = print):
    """Backup an original game image before replacement."""
    backup_root = os.path.join(game_dir, "GTool_Translation", "originals_backup")
    # Preserve subdirectory structure: img/pictures/foo.rpgmvp
    rel = entry.relative_path  # e.g. img/pictures/foo.rpgmvp
    backup_path = os.path.join(backup_root, rel)
    try:
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        if not os.path.exists(backup_path):
            shutil.copy2(entry.original_path, backup_path)
            log(f"   💾 Backed up: {rel}")
    except Exception as e:
        log(f"   ⚠️ Failed to backup {rel}: {e}")


def inject_translated_image(
    entry: ImageEntry,
    translated_png: bytes,
    encryption_key: Optional[str],
    log: Callable = print,
):
    """Write translated image back to game directory, re-encrypting if needed."""
    if entry.is_encrypted and encryption_key:
        final_bytes = encrypt_to_rpgmv(translated_png, encryption_key)
    else:
        final_bytes = translated_png

    with open(entry.original_path, 'wb') as f:
        f.write(final_bytes)


def update_image_progress(
    game_dir: str,
    entry: ImageEntry,
    status: str = "translated",
):
    """Track translated images in progress.json under __images__ key."""
    progress_path = get_progress_path(game_dir)
    progress = {}
    if os.path.exists(progress_path):
        try:
            with open(progress_path, 'r', encoding='utf-8') as f:
                progress = json.load(f)
        except Exception:
            progress = {}

    if "__images__" not in progress:
        progress["__images__"] = {}

    img_hash = hashlib.md5(entry.decrypted_png).hexdigest()
    progress["__images__"][entry.relative_path] = {
        "status": status,
        "hash": img_hash,
    }

    with open(progress_path, 'w', encoding='utf-8') as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def _is_image_already_translated(game_dir: str, entry: ImageEntry) -> bool:
    """Check if an image was already translated (by hash comparison)."""
    progress_path = get_progress_path(game_dir)
    if not os.path.exists(progress_path):
        return False
    try:
        with open(progress_path, 'r', encoding='utf-8') as f:
            progress = json.load(f)
        images = progress.get("__images__", {})
        record = images.get(entry.relative_path)
        if not record:
            return False
        if record.get("status") != "translated":
            return False
        img_hash = hashlib.md5(entry.decrypted_png).hexdigest()
        return record.get("hash") == img_hash
    except Exception:
        return False


# -- Phase 3 helper: end-to-end image translation entry point --

def translate_game_images(
    game_dir: str,
    data_dir: str,
    client,
    target_lang: str = "English",
    system_prompt: str = "",
    filter_system_prompt: str = "",
    filter_user_prompt: str = "",
    temperature: float = 0.3,
    max_tokens: int = None,
    batch_size: int = 1,
    api_key: str = "",
    model: str = "",
    output_dir: str = "",
    log: Callable = print,
    stop_check: Callable = None,
) -> int:
    """Full image-asset translation pipeline.

    1. Discover images  2. Filter with vision  3. Translate  4. Inject
    Returns number of images translated.

    Args:
        system_prompt: System prompt from the RPGMaker_GTool_Image profile.
                       If empty, a sensible default is used.
        batch_size:    Number of parallel workers (1 = sequential).
        api_key:       API key for creating per-thread clients.
        model:         Model name for per-thread clients.
        output_dir:    Output dir for per-thread clients.
    """
    log("\n🖼️ Image mode: scanning game images for text...")

    # Discover
    entries = discover_translatable_images(game_dir, data_dir, log)
    if not entries:
        log("ℹ️ No translatable images found — skipping image phase")
        return 0

    # Filter with vision AI (parallelized with batch_size)
    text_entries = filter_images_with_vision(
        entries, client, game_dir,
        filter_system_prompt=filter_system_prompt,
        filter_user_prompt=filter_user_prompt,
        temperature=temperature,
        batch_size=batch_size,
        api_key=api_key,
        model=model,
        output_dir=output_dir,
        log=log, stop_check=stop_check)
    if not text_entries:
        log("ℹ️ No images with detectable text — skipping image phase")
        return 0

    # Skip already-translated
    pending = [e for e in text_entries
               if not _is_image_already_translated(game_dir, e)]
    if not pending:
        log("✅ All text images already translated")
        return 0

    log(f"🎨 Translating {len(pending)} image(s) with {batch_size} worker(s)...")

    # Default system prompt if none provided
    if not system_prompt or not system_prompt.strip():
        system_prompt = (
            "You are a game UI image translator specializing in RPG Maker games.\n\n"
            "TASK:\n"
            f"Generate a new version of this game image with all visible text translated to {target_lang}.\n\n"
            "RULES:\n"
            "- Translate ALL readable text in the image (menus, labels, titles, buttons, tooltips).\n"
            "- Preserve the original visual style exactly: background art, colors, gradients, effects, and layout.\n"
            "- Match the original font style as closely as possible (weight, size, shadow, outline, glow).\n"
            "- Keep text positioning identical — translated text should occupy the same regions.\n"
            "- If text is part of a decorative element (e.g. stylized title logo), recreate the decoration with the translated text.\n"
            "- Do NOT add, remove, or reposition any non-text visual elements.\n"
            "- Do NOT add watermarks, signatures, or any extra markings.\n"
            "- Output the translated image at the same resolution as the input.\n"
        )
    else:
        # Replace {target_lang} placeholder in user-provided prompt
        system_prompt = system_prompt.replace("{target_lang}", target_lang)

    encryption_key = get_encryption_key(data_dir)
    translated_count = 0

    # Ensure the unified client knows to intercept generated images
    translated_images_dir = os.path.join(game_dir, "GTool_Translation", "translated_images")
    os.makedirs(translated_images_dir, exist_ok=True)

    # Save and set env vars so unified_api_client intercepts generated media
    _prev_output_dir = os.environ.get('OUTPUT_DIRECTORY', '')
    _prev_image_mode = os.environ.get('ENABLE_IMAGE_OUTPUT_MODE', '')
    _prev_batch = os.environ.get('BATCH_TRANSLATION', '')
    os.environ['OUTPUT_DIRECTORY'] = translated_images_dir
    os.environ['ENABLE_IMAGE_OUTPUT_MODE'] = '1'
    # Tell _send_core not to serialise requests behind the sequential lock
    if batch_size > 1:
        os.environ['BATCH_TRANSLATION'] = '1'

    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    progress_lock = threading.Lock()

    def _translate_single(idx_entry):
        """Worker: translate a single image. Returns (idx, translated_png, entry)."""
        idx, entry = idx_entry

        rel = entry.relative_path
        log(f"🎨 [{idx}/{len(pending)}] Translating: {rel}")

        # Backup original
        backup_game_image(entry, game_dir, log)

        # Pre-compute expected output filename — preserve subdir structure
        # to avoid cross-thread collisions (e.g. two 'foo.rpgmvp' in different dirs)
        rel_png = os.path.splitext(rel)[0] + ".png"  # img/pictures/foo.png
        expected_output = os.path.join(translated_images_dir, rel_png)
        os.makedirs(os.path.dirname(expected_output), exist_ok=True)
        entry_basename = os.path.splitext(os.path.basename(rel))[0]

        # Skip API call if translated image already exists from a previous run
        if os.path.exists(expected_output) and os.path.getsize(expected_output) > 0:
            with open(expected_output, 'rb') as gf:
                cached_png = gf.read()
            log(f"   ♻️ Using cached translation: {rel_png}")
            return idx, cached_png, entry, "[CACHED]"

        user_text = (
            f"Translate all visible text in this game image to {target_lang}. "
            f"Generate the translated image."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ]

        result = client.send_image(
            messages, entry.decrypted_png,
            temperature=temperature,
            max_tokens=max_tokens,
            context='image_translation',
            response_name=rel_png,  # _send_gemini uses this to name the saved file
        )

        translated_png = None
        response_text = ""
        if isinstance(result, tuple):
            response_text = result[0] or ""
        elif isinstance(result, str):
            response_text = result
        elif hasattr(result, 'content'):
            response_text = result.content or ""

        # PRIMARY: Check the translated_images folder for our specific file
        if os.path.exists(expected_output):
            with open(expected_output, 'rb') as gf:
                translated_png = gf.read()
            log(f"   📥 Generated image: {entry_basename}.png")

        # FALLBACK 1: Thread-local storage (bypasses text chain)
        if not translated_png:
            try:
                tls = client._get_thread_local_client()
                tls_bytes = getattr(tls, '_last_generated_image_bytes', None)
                if tls_bytes:
                    translated_png = tls_bytes
                    log(f"   📥 Generated image (TLS fallback)")
                tls._last_generated_image_bytes = None
                tls._last_generated_image_path = None
            except Exception:
                pass

        # FALLBACK 2: [GENERATED_IMAGE:path] in response text
        if not translated_png and "[GENERATED_IMAGE:" in response_text:
            match = re.search(r'\[GENERATED_IMAGE:(.+?)\]', response_text)
            if match:
                gen_path = match.group(1)
                if os.path.exists(gen_path):
                    with open(gen_path, 'rb') as gf:
                        translated_png = gf.read()
                    log(f"   📥 Generated image (text fallback)")

        # FALLBACK 3: raw data:image/...;base64, responses
        if not translated_png and response_text.startswith("data:image/"):
            try:
                _, b64data = response_text.split(",", 1)
                translated_png = base64.b64decode(b64data)
                log(f"   📥 Generated image (base64)")
            except Exception as e:
                log(f"   ⚠️ Failed to decode base64 image response: {e}")

        # Resize translated image to match original dimensions
        if translated_png and entry.decrypted_png:
            try:
                from PIL import Image
                import io
                orig_img = open_image(io.BytesIO(entry.decrypted_png))
                trans_img = open_image(io.BytesIO(translated_png))
                orig_w, orig_h = orig_img.size
                trans_w, trans_h = trans_img.size
                if (trans_w, trans_h) != (orig_w, orig_h):
                    trans_img = trans_img.resize((orig_w, orig_h), Image.LANCZOS)
                    buf = io.BytesIO()
                    trans_img.save(buf, format='PNG')
                    translated_png = buf.getvalue()
                    log(f"   📐 Resized {trans_w}×{trans_h} → {orig_w}×{orig_h}")
            except Exception as e:
                log(f"   ⚠️ Resize failed (using as-is): {e}")

        return idx, translated_png, entry, response_text

    try:
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            futures = {}
            for idx, entry in enumerate(pending, 1):
                if stop_check and stop_check():
                    break
                future = pool.submit(_translate_single, (idx, entry))
                futures[future] = idx

            for future in as_completed(futures):
                if stop_check and stop_check():
                    log("⏹️ Image translation stopped by user")
                    break
                try:
                    idx, translated_png, entry, response_text = future.result()
                    rel = entry.relative_path
                    if translated_png:
                        with progress_lock:
                            inject_translated_image(entry, translated_png, encryption_key, log)
                            update_image_progress(game_dir, entry, "translated")
                            translated_count += 1
                        log(f"   ✅ {rel}: translated and injected")
                    else:
                        log(f"   ⚠️ {rel}: no image returned from AI — skipped")
                        log(f"   📝 Response was: {response_text[:200]}")
                        # Dump full response to Payloads/image/skipped/ for debugging
                        try:
                            skipped_dir = os.path.join(instance_payloads_dir("Payloads"), "image", "skipped")
                            os.makedirs(skipped_dir, exist_ok=True)
                            safe_name = re.sub(r'[\\/:*?"<>|]', '_', os.path.splitext(os.path.basename(rel))[0])
                            ts = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
                            dump_path = os.path.join(skipped_dir, f"skipped_{safe_name}_{ts}.json")
                            import json as _json
                            with open(dump_path, 'w', encoding='utf-8') as df:
                                _json.dump({
                                    "image": rel,
                                    "timestamp": ts,
                                    "response_text": response_text,
                                    "response_length": len(response_text) if response_text else 0,
                                    "had_generated_image_tag": "[GENERATED_IMAGE:" in (response_text or ""),
                                    "had_base64_prefix": (response_text or "").startswith("data:image/"),
                                }, df, indent=2, ensure_ascii=False)
                            log(f"   📁 Skipped debug: {dump_path}")
                        except Exception as dump_err:
                            log(f"   ⚠️ Failed to save skip debug: {dump_err}")
                        with progress_lock:
                            update_image_progress(game_dir, entry, "skipped")
                except Exception as e:
                    log(f"   ❌ Image {futures[future]} failed: {e}")

    finally:
        # Restore original env vars
        if _prev_output_dir:
            os.environ['OUTPUT_DIRECTORY'] = _prev_output_dir
        elif 'OUTPUT_DIRECTORY' in os.environ:
            del os.environ['OUTPUT_DIRECTORY']
        if _prev_image_mode:
            os.environ['ENABLE_IMAGE_OUTPUT_MODE'] = _prev_image_mode
        elif 'ENABLE_IMAGE_OUTPUT_MODE' in os.environ:
            del os.environ['ENABLE_IMAGE_OUTPUT_MODE']
        if _prev_batch:
            os.environ['BATCH_TRANSLATION'] = _prev_batch
        elif 'BATCH_TRANSLATION' in os.environ:
            del os.environ['BATCH_TRANSLATION']

    log(f"✅ Image translation complete: {translated_count} images processed")
    log(f"📁 Translated images saved to: {translated_images_dir}")
    return translated_count


def _apply_gtool_settings(data_dir: str, gtool_dir: str, log: Callable):
    """Create settings.json if missing and install the font patch plugin."""
    settings_path = os.path.join(gtool_dir, "settings.json")

    # Create default settings.json if it doesn't exist
    if not os.path.exists(settings_path):
        with open(settings_path, 'w', encoding='utf-8') as f:
            json.dump(_DEFAULT_SETTINGS, f, indent=2)
        log(f"⚙️ Created settings.json (fontSize: {_DEFAULT_SETTINGS['fontSize']})")

    # Load current settings
    try:
        with open(settings_path, 'r', encoding='utf-8') as f:
            settings = json.load(f)
    except Exception:
        settings = dict(_DEFAULT_SETTINGS)

    font_size = settings.get("fontSize", _DEFAULT_SETTINGS["fontSize"])

    # Find game root (parent of data dir)
    game_dir = os.path.dirname(data_dir)
    plugins_dir = os.path.join(game_dir, "js", "plugins")
    if not os.path.isdir(plugins_dir):
        return  # Not MV/MZ layout

    # Write the plugin JS
    plugin_path = os.path.join(plugins_dir, "GTool_FontPatch.js")
    with open(plugin_path, 'w', encoding='utf-8') as f:
        f.write(_GTOOL_PLUGIN_JS.replace('{FONT_SIZE}', str(font_size)))

    # Register in plugins.js if not already present
    plugins_js_path = os.path.join(game_dir, "js", "plugins.js")
    if os.path.exists(plugins_js_path):
        try:
            with open(plugins_js_path, 'r', encoding='utf-8') as f:
                content = f.read()
            if "GTool_FontPatch" not in content:
                entry = '{"name":"GTool_FontPatch","status":true,"description":"GTool Font Patch","parameters":{}}'
                # Insert after opening bracket of plugin array
                for pattern in ["var $plugins =\n[", "var $plugins = ["]:
                    if pattern in content:
                        content = content.replace(pattern, pattern + "\n" + entry + ",", 1)
                        break
                with open(plugins_js_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                log(f"🔧 Registered GTool_FontPatch plugin (fontSize: {font_size})")
            else:
                log(f"⚙️ Font size: {font_size}")
        except Exception as e:
            log(f"⚠️ Could not register plugin: {e}")


def _apply_binary_format_translations(data_dir: str, trans_data: dict,
                                      trans_map_path: str, log: Callable,
                                      version: str) -> bool:
    """For binary formats (VX Ace/VX/XP/2K3), attempt in-place Marshal patching
    or generate a readable patch file for manual/plugin use."""
    backup_dir = os.path.join(os.path.dirname(trans_map_path), "originals_backup")
    os.makedirs(backup_dir, exist_ok=True)

    patched_total = 0

    for filename, entries in trans_data.items():
        file_path = os.path.join(data_dir, filename)
        if not os.path.exists(file_path):
            continue

        # Count how many translations we have for this file
        translated_entries = {k: v for k, v in entries.items()
                              if v.get("translated")}
        if not translated_entries:
            continue

        # For Marshal formats, try to load, patch, and re-serialize
        if version in (RPGMakerVersion.VX_ACE, RPGMakerVersion.VX, RPGMakerVersion.XP):
            try:
                # Backup original
                backup_path = os.path.join(backup_dir, filename)
                if not os.path.exists(backup_path):
                    shutil.copy2(file_path, backup_path)

                obj = _marshal_load(file_path)
                file_patched = _patch_marshal_object(obj, translated_entries)

                if file_patched > 0:
                    # Re-serialize using Ruby Marshal format
                    serialized = _marshal_dump(obj)
                    with open(file_path, 'wb') as f:
                        f.write(serialized)
                    patched_total += file_patched
                    log(f"   ✅ {filename}: {file_patched} strings patched (Marshal)")
            except Exception as e:
                log(f"   ⚠️ {filename}: Marshal patch failed ({e}), saving to patch file")
                patched_total += len(translated_entries)
        else:
            # 2K3 binary — too complex for in-place patching, count as patch-file output
            patched_total += len(translated_entries)

    # Always generate a human-readable patch file
    patch_path = os.path.join(os.path.dirname(trans_map_path), "translation_patch.json")
    patch_data = {}
    for filename, entries in trans_data.items():
        file_entries = {}
        for key, entry in entries.items():
            if entry.get("translated"):
                file_entries[key] = {
                    "original": entry["original"],
                    "translated": entry["translated"]
                }
        if file_entries:
            patch_data[filename] = file_entries

    with open(patch_path, 'w', encoding='utf-8') as f:
        json.dump(patch_data, f, ensure_ascii=False, indent=2)

    log(f"💾 Translation patch saved: {patch_path}")
    log(f"🎮 Total: {patched_total} strings processed")
    return True


def _patch_marshal_object(obj, translated_entries: dict, prefix: str = "") -> int:
    """Recursively patch translatable strings in a deserialized Marshal object."""
    if obj is None or not isinstance(obj, (dict, list)):
        return 0

    patched = 0

    if isinstance(obj, dict):
        if obj.get('__userdata__'):
            return 0
        # Direct field patches
        for field in _TRANSLATABLE_FIELDS + ['display_name']:
            for key, entry in translated_entries.items():
                if key.endswith(f"_{field}") and field in obj:
                    if isinstance(obj[field], str) and obj[field] == entry["original"]:
                        obj[field] = entry["translated"]
                        patched += 1
        # Recurse into pages, events, command lists
        for sub_key in ('pages', 'list', 'events'):
            sub = obj.get(sub_key)
            if isinstance(sub, (dict, list)):
                patched += _patch_marshal_object(sub, translated_entries, prefix)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                patched += _patch_marshal_object(item, translated_entries, prefix)

    return patched


# ============================================================
# Ruby Marshal writer (minimal) — for writing patched VX Ace/VX/XP data
# ============================================================

def _marshal_dump(obj) -> bytes:
    """Serialize a Python object back to Ruby Marshal 4.8 format."""
    buf = io.BytesIO()
    writer = RubyMarshalWriter(buf)
    buf.write(b'\x04\x08')  # Marshal magic
    writer.write_value(obj)
    return buf.getvalue()


class RubyMarshalWriter:
    """Minimal Ruby Marshal writer for re-serializing patched RPG Maker data."""

    def __init__(self, buf: io.BytesIO):
        self._buf = buf
        self._symbols = {}
        self._objects = {}

    def _write_byte(self, b: int):
        self._buf.write(bytes([b & 0xFF]))

    def _write_fixnum(self, n: int):
        if n == 0:
            self._buf.write(b'\x00')
        elif 0 < n < 123:
            self._write_byte(n + 5)
        elif -128 < n < 0:
            self._write_byte(n - 5 & 0xFF)
        elif n > 0:
            # Positive multi-byte
            bs = []
            tmp = n
            while tmp > 0:
                bs.append(tmp & 0xFF)
                tmp >>= 8
            self._write_byte(len(bs))
            for b in bs:
                self._write_byte(b)
        else:
            # Negative multi-byte
            bs = []
            tmp = -n - 1
            for i in range(4):
                bs.append(~(tmp >> (8 * i)) & 0xFF)
                if tmp >> (8 * (i + 1)) == 0:
                    break
            self._write_byte(-len(bs) & 0xFF)
            for b in bs:
                self._write_byte(b)

    def _write_raw_string(self, s: bytes):
        self._write_fixnum(len(s))
        self._buf.write(s)

    def _write_symbol(self, name: str):
        if name in self._symbols:
            self._write_byte(ord(';'))
            self._write_fixnum(self._symbols[name])
        else:
            idx = len(self._symbols)
            self._symbols[name] = idx
            self._write_byte(ord(':'))
            self._write_raw_string(name.encode('utf-8'))

    def write_value(self, obj):
        if obj is None:
            self._write_byte(ord('0'))
        elif obj is True:
            self._write_byte(ord('T'))
        elif obj is False:
            self._write_byte(ord('F'))
        elif isinstance(obj, int):
            self._write_byte(ord('i'))
            self._write_fixnum(obj)
        elif isinstance(obj, float):
            self._write_byte(ord('f'))
            s = repr(obj).encode('ascii')
            self._write_raw_string(s)
        elif isinstance(obj, str):
            # Instance string with UTF-8 encoding
            self._write_byte(ord('I'))
            self._write_byte(ord('"'))
            encoded = obj.encode('utf-8')
            self._write_raw_string(encoded)
            # 1 ivar: :E => true (UTF-8)
            self._write_fixnum(1)
            self._write_symbol('E')
            self._write_byte(ord('T'))
        elif isinstance(obj, bytes):
            self._write_byte(ord('"'))
            self._write_raw_string(obj)
        elif isinstance(obj, list):
            self._write_byte(ord('['))
            self._write_fixnum(len(obj))
            for item in obj:
                self.write_value(item)
        elif isinstance(obj, dict):
            cls = obj.get('__class__')
            if cls and not obj.get('__userdata__'):
                # Object with class
                self._write_byte(ord('o'))
                self._write_symbol(cls)
                # Count non-meta keys
                real_keys = [k for k in obj if k not in ('__class__', '__userdata__')]
                self._write_fixnum(len(real_keys))
                for k in real_keys:
                    self._write_symbol(f'@{k}')
                    self.write_value(obj[k])
            elif obj.get('__userdata__'):
                # User-defined type — write as nil (data was not modified)
                self._write_byte(ord('0'))
            elif isinstance(obj, tuple) and len(obj) == 2 and obj[0] == '__sym__':
                self._write_symbol(obj[1])
            else:
                # Regular hash
                self._write_byte(ord('{'))
                self._write_fixnum(len(obj))
                for k, v in obj.items():
                    if isinstance(k, str):
                        self._write_symbol(k)
                    else:
                        self.write_value(k)
                    self.write_value(v)
        elif isinstance(obj, tuple) and len(obj) == 2 and obj[0] == '__sym__':
            self._write_symbol(obj[1])


def _wrap_to_lines(text: str, num_lines: int) -> list:
    """Distribute text evenly across num_lines, splitting at word boundaries.

    RPG Maker dialog boxes have a fixed number of lines per message command.
    If the AI returns a single-line translation for a multi-line original,
    this splits it into the required number of lines.
    Trailing lines are padded with a single space (not empty string) so
    RPG Maker renders them cleanly instead of showing blank dialog.
    """
    words = text.split()
    if not words or num_lines <= 1:
        return [text] if num_lines == 1 else [text] + [" "] * (num_lines - 1)

    # Target roughly equal character count per line
    total_len = sum(len(w) for w in words) + len(words) - 1
    target_per_line = total_len / num_lines

    lines = []
    current_line = []
    current_len = 0

    for word in words:
        word_len = len(word) + (1 if current_line else 0)
        if current_line and current_len + word_len > target_per_line and len(lines) < num_lines - 1:
            lines.append(" ".join(current_line))
            current_line = [word]
            current_len = len(word)
        else:
            current_line.append(word)
            current_len += word_len

    if current_line:
        lines.append(" ".join(current_line))

    # Pad if we somehow got fewer lines — use space, not empty string
    while len(lines) < num_lines:
        lines.append(" ")

    return lines


def _set_param_text(container, parts: List[str], translated: str) -> bool:
    """Set the string at *parts* (_split_pointer) in a plugin parameter value, re-encoding any
    embedded JSON on the way ("~j")."""
    index = int(parts[0]) if isinstance(container, list) else parts[0]
    current = container[index]
    if len(parts) == 1:
        if not isinstance(current, str):
            return False
        container[index] = translated
        return True
    if parts[1] != "~j":
        return _set_param_text(current, parts[1:], translated)
    holder = [json.loads(current)]
    if not _set_param_text(holder, ["0"] + parts[2:], translated):
        return False
    container[index] = json.dumps(holder[0], ensure_ascii=False, separators=(',', ':'))
    return True


def _patch_event_command(cmd_list: list, suffix: str, translated: str) -> int:
    """Patch the text an _extract_event_strings suffix names into its event command list."""
    m = re.match(r'(speaker|msg|choice|chname|chnick|chprofile|cond|plugarg|plugtok)_(\d+)'
                 r'(?:_(\d+))?(/.*)?$', suffix, re.DOTALL)
    if not m:
        return 0
    kind, first = m.group(1), int(m.group(2))
    second = int(m.group(3)) if m.group(3) else None
    try:
        cmd = cmd_list[first]
        code, params = cmd.get("code", 0), cmd.get("parameters", [])

        if kind == "msg":
            # Message block of commands first..second
            num_lines = second - first + 1
            # Split translated text into the same number of lines
            trans_lines = translated.split("\n")
            if len(trans_lines) < num_lines and num_lines > 1:
                # AI returned fewer lines — word-wrap to fill original line count
                full_text = " ".join(ln.strip() for ln in trans_lines if ln.strip())
                trans_lines = _wrap_to_lines(full_text, num_lines)
            elif len(trans_lines) > num_lines:
                # Merge excess lines into the last slot
                trans_lines = trans_lines[:num_lines - 1] + [" ".join(trans_lines[num_lines - 1:])]
            for offset in range(num_lines):
                if first + offset < len(cmd_list):
                    line = cmd_list[first + offset]
                    if isinstance(line, dict) and line.get("code", 0) in _DIALOG_CODES:
                        line["parameters"][0] = trans_lines[offset]
            return 1

        if kind == "speaker" and code == 101 and len(params) > 4:
            params[4] = translated
            return 1

        if kind == "choice" and code == _CHOICE_CODE:
            choices = params[0]
            if isinstance(choices, list) and second < len(choices):
                choices[second] = translated
                return 1

        change_code = {"chname": _NAME_CODE, "chnick": _NICKNAME_CODE, "chprofile": _PROFILE_CODE}.get(kind)
        if change_code and code == change_code and len(params) >= 2:
            params[1] = translated
            return 1

        if kind == "cond" and code == _COND_CODE:
            # Conditional Branch (actor name check)
            if len(params) >= 4 and params[0] == 4 and params[2] == 1:
                params[3] = translated
                return 1

        if kind == "plugarg" and code == _PLUGIN_MZ_CODE and m.group(4):
            return int(_set_param_text(params, _split_pointer(m.group(4)), translated))

        if kind == "plugtok" and code == _PLUGIN_MV_CODE:
            tokens = params[0].split(" ")
            # The engine splits the line at spaces: no-break spaces keep the text one argument
            tokens[second] = re.sub(r'\s+', '\u00a0', translated.strip())
            params[0] = " ".join(tokens)
            return 1
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        pass
    return 0


def _patch_library_entry(data, key: str, translated: str) -> int:
    """Patch a string of an event library file (key: _LIBRARY_KEY)."""
    pointer, suffix = _LIBRARY_KEY.match(key).groups()
    try:
        for part in _split_pointer(pointer):
            data = data[int(part)] if isinstance(data, list) else data[part]
    except (IndexError, KeyError, TypeError, ValueError):
        return 0
    return _patch_event_command(data, suffix, translated) if isinstance(data, list) else 0


def _patch_plugin_param(plugins: list, key: str, translated: str) -> int:
    """Patch a plugin parameter (key: /plugin name/parameter...)."""
    parts = _split_pointer(key)
    for plugin in plugins:
        if isinstance(plugin, dict) and plugin.get("name") == parts[0] and plugin.get("status"):
            try:
                return int(_set_param_text(plugin["parameters"], parts[1:], translated))
            except (IndexError, KeyError, TypeError, ValueError):
                return 0
    return 0


def _patch_map_entry(data: dict, key: str, translated: str) -> int:
    """Patch a single map entry with translated text."""
    if key == "displayName":
        data["displayName"] = translated
        return 1

    m = re.match(r'event_(\d+)_name', key)
    if m:
        idx = int(m.group(1))
        events = data.get("events", [])
        if idx < len(events) and events[idx]:
            events[idx]["name"] = translated
            return 1
        return 0

    # Text of an event command: event_E_page_P_<suffix of _extract_event_strings>
    m = re.match(r'event_(\d+)_page_(\d+)_(.+)', key, re.DOTALL)
    if m:
        try:
            cmd_list = data["events"][int(m.group(1))]["pages"][int(m.group(2))]["list"]
        except (IndexError, KeyError, TypeError):
            return 0
        return _patch_event_command(cmd_list, m.group(3), translated)

    return 0


def _patch_system_entry(data: dict, key: str, translated: str) -> int:
    if key in _SYSTEM_FIELDS or key == "currencyUnit":
        data[key] = translated
        return 1
    m = re.match(r'(equipTypes|skillTypes)_(\d+)$', key)
    if m:
        names, idx = data.get(m.group(1)), int(m.group(2))
        if isinstance(names, list) and idx < len(names):
            names[idx] = translated
            return 1
        return 0
    m = re.match(r'terms_(\w+)_(.+)', key)
    if m:
        section, sub = m.group(1), m.group(2)
        terms = data.get("terms", {})
        section_data = terms.get(section, {})
        if isinstance(section_data, list):
            try:
                section_data[int(sub)] = translated
                return 1
            except (ValueError, IndexError):
                pass
        elif isinstance(section_data, dict):
            if sub in section_data:
                section_data[sub] = translated
                return 1
    return 0


def _patch_common_event(data: list, key: str, translated: str) -> int:
    m = re.match(r'ce_(\d+)_name', key)
    if m:
        idx = int(m.group(1))
        if idx < len(data) and data[idx]:
            data[idx]["name"] = translated
            return 1
        return 0

    # Text of an event command: ce_E_<suffix of _extract_event_strings>
    m = re.match(r'ce_(\d+)_(.+)', key, re.DOTALL)
    if m:
        try:
            cmd_list = data[int(m.group(1))]["list"]
        except (IndexError, KeyError, TypeError):
            return 0
        return _patch_event_command(cmd_list, m.group(2), translated)

    return 0


def _patch_db_entry(data: list, key: str, translated: str) -> int:
    m = re.match(r'(\d+)_(\w+)', key)
    if m:
        idx, field = int(m.group(1)), m.group(2)
        if idx < len(data) and data[idx] and isinstance(data[idx], dict):
            if field in data[idx]:
                data[idx][field] = translated
                return 1
    return 0


def get_progress_path(game_dir: str) -> str:
    return os.path.join(game_dir, "GTool_Translation", "progress.json")


def save_progress(game_dir: str, translated_keys: Dict[str, str]):
    """Save translation progress for resume capability."""
    path = get_progress_path(game_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(translated_keys, f, ensure_ascii=False, indent=2)


def load_progress(game_dir: str) -> Dict[str, str]:
    """Load previous translation progress."""
    path = get_progress_path(game_dir)
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def process_game(exe_path: str, log: Callable = print,
                 stop_check: Callable = None,
                 translate_func: Callable = None) -> bool:
    """Main entry point: extract, translate, and patch an RPG Maker game.

    Args:
        exe_path: Path to the game's .exe file
        log: Logging callback
        stop_check: Returns True if user requested stop
        translate_func: Callable(source_text, chunk_info) -> translated_text
    """
    game_dir = os.path.dirname(os.path.abspath(exe_path))
    log(f"🎮 GTool: Processing game at {game_dir}")

    # Detect version
    version, data_dir, all_strings = extract_all(game_dir, log)
    if not all_strings:
        log("❌ No translatable strings found")
        return False

    # Create translation file
    trans_path = create_translation_file(game_dir, all_strings, log)

    # Load previous progress
    progress = load_progress(game_dir)
    # Scrub empty-valued and escape-code-only entries from previous runs
    bad_keys = [k for k, v in progress.items()
                if isinstance(v, str) and (not v or not v.strip() or _is_escape_only(v))]
    if bad_keys:
        for k in bad_keys:
            del progress[k]
        save_progress(game_dir, progress)
        log(f"🧹 Cleaned {len(bad_keys)} invalid translations from progress (empty/escape-code-only)")

    # Detect stale translations from previous runs where originals
    # were corrupted (now restored from backup).
    stale_count = scrub_stale_progress(progress, all_strings, log)
    if stale_count:
        save_progress(game_dir, progress)

    if progress:
        log(f"📋 Resuming: {len(progress)} strings already translated")

    # Build chunks
    chunks = build_translation_chunks(all_strings)
    log(f"📦 Split into {len(chunks)} translation chunks")

    if not translate_func:
        log("ℹ️ No translation function provided - extraction only")
        log(f"💾 Translation map saved to: {trans_path}")
        return True

    # Translate each chunk
    total_translated = 0
    for i, chunk in enumerate(chunks):
        if stop_check and stop_check():
            log("⏹️ Translation stopped by user")
            break

        # Skip already-translated keys
        untranslated_keys = []
        untranslated_texts = []
        for k, t in zip(chunk["keys"], chunk["texts"]):
            if k not in progress or not progress[k].strip():
                untranslated_keys.append(k)
                untranslated_texts.append(t)

        if not untranslated_keys:
            continue

        sub_chunk = {"keys": untranslated_keys, "texts": untranslated_texts}
        source = format_chunk_for_translation(sub_chunk)

        log(f"🔄 Translating chunk {i+1}/{len(chunks)} "
            f"({len(untranslated_keys)} strings)...")

        try:
            response = translate_func(source, {
                "chunk_index": i,
                "total_chunks": len(chunks),
            })
            if response:
                parsed = parse_translated_chunk(response, sub_chunk)
                progress.update(parsed)
                total_translated += len(parsed)
                save_progress(game_dir, progress)
        except Exception as e:
            log(f"⚠️ Chunk {i+1} failed: {e}")

    log(f"✅ Translated {total_translated} strings total")

    # Update translation map with results
    try:
        with open(trans_path, 'r', encoding='utf-8') as f:
            trans_data = json.load(f)
        for full_key, translated in progress.items():
            parts = full_key.split("::", 1)
            if len(parts) == 2:
                fn, key = parts
                if fn in trans_data and key in trans_data[fn]:
                    trans_data[fn][key]["translated"] = translated
        with open(trans_path, 'w', encoding='utf-8') as f:
            json.dump(trans_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log(f"⚠️ Failed to update translation map: {e}")

    # Apply translations to game files
    log("🔧 Applying translations to game files...")
    apply_translations(data_dir, trans_path, log)

    log("🎮 GTool: Game translation complete!")
    return True
