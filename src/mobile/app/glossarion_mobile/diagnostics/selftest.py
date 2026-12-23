"""Device/host self-test.

Run on device by the deep link ``glossarion://app/__selftest__?suite=smoke`` (CI
emulator smoke) or the "Run self-test" button; on the host by
``tests_host/test_bootstrap.py`` or ``python -m glossarion_mobile.diagnostics.selftest``.

Suites: ``smoke`` (packages, env contract, offline assets, the native in-app browser pages
surviving screen changes on devices, the Library / Book page / Chapters tab / Reader on a
translated workspace of the self-test EPUB, the Glossary Manager's document + a QA quick
scan on scratch files, and a scan batch in a child interpreter; seconds) and ``e2e``
(``diagnostics.e2e``: real chat / translate / stop / resume jobs against the fake
OpenAI server on 127.0.0.1; minutes), run on device by
``glossarion://app/__selftest__?suite=e2e`` or the "Run end-to-end test" button, on the
host by ``python -m glossarion_mobile.diagnostics.e2e``. Suite ``background`` (hotfix 4, the CI
emulator only: ``ci/android_smoke.sh`` presses HOME when it asks): the native in-app browser keeps
running while Glossarion is in the background.

``run_selftest()`` is blocking (call it from a worker thread, never from the
Flet loop), returns a JSON-serialisable dict, writes ``<logs>/selftest-last.json``
(and ``<logs>/selftest-<suite>.json``) and prints exactly one marker line::

    GLOSSARION_SELFTEST PASS {"suite":"smoke","passed":11,...}
    GLOSSARION_SELFTEST FAIL {"suite":"smoke","failed":1,"failed_checks":[...]}

A suite that runs the ``fernet`` or ``pillow`` check (smoke) first prints their
results on one more line, ``GLOSSARION_WHEELS {"suite":"smoke",...,"checks":[...]}``:
CI asserts the self-built cryptography (and its OpenSSL) and Pillow wheels from it with
``ci/wheels/wheels.py assert-selftest`` (on Android from logcat, since release-mode APKs
do not allow ``run-as``; on the iOS simulator from ``selftest-smoke.json``).

A suite that runs the ``scan_interpreters`` check (smoke) prints its result on a line of its own,
``GLOSSARION_INTERPRETERS {"result":"pass"|"fallback",...}`` (``diagnostics.interpreter_check``): how
CI shows which of the two a platform got. It does not fail a device that falls back, except on Android.

In strict mode (default on Android/iOS, and wherever ``GLOSSARION_SELFTEST_STRICT=1``: the Flet Mini
desktop smoke run in CI) a missing package is a failure; on the
host (non-strict) checks whose packages are missing are reported as skipped.
"""

from __future__ import annotations

import base64
import importlib
import json
import os
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

from glossarion_mobile import runtime_bootstrap as rb
from glossarion_mobile.diagnostics import fixtures

__all__ = ["SUITES", "CheckSkipped", "run_selftest", "summary_line", "main"]

_RUN_LOCK = threading.Lock()


class CheckSkipped(Exception):
    """Raised by a check that cannot run here (non-strict mode only)."""


class Context:
    def __init__(self, strict: bool) -> None:
        self.strict = strict
        self.state = rb.get_state()
        self.paths = self.state.paths if self.state is not None else None
        self.cleanups: list[Callable[[], Any]] = []  # run after the last check (e2e session teardown)

    def need(self, module: str):
        """Import ``module``; missing -> failure (strict) or skip (host)."""
        try:
            return importlib.import_module(module)
        except ImportError as exc:
            if self.strict:
                raise
            raise CheckSkipped(f"{module} not installed ({exc})") from exc

    def require_bootstrap(self):
        if self.paths is None:
            raise AssertionError("runtime_bootstrap.bootstrap() has not run in this process")
        return self.paths


# --------------------------------------------------------------------------
# Checks (each returns a JSON-serialisable detail dict or raises)
# --------------------------------------------------------------------------


def _same_dir(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    """True when ``a`` and ``b`` are the same directory, however each is spelled.

    Android's app storage ``/data/user/0/<pkg>`` is a symlink to ``/data/data/<pkg>``:
    the data dir keeps the symlinked spelling while ``os.getcwd()`` reads back the
    resolved one. Different directories still compare unequal.
    """
    try:
        return os.path.samefile(a, b)
    except OSError:  # one side is missing or unreadable: compare the resolved spellings
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def check_env_contract(ctx: Context) -> dict[str, Any]:
    paths = ctx.require_bootstrap()
    expected = paths.env_contract()
    mismatched = {
        key: {"expected": value, "actual": os.environ.get(key)}
        for key, value in expected.items()
        if os.environ.get(key) != value
    }
    ca_file = os.environ.get("SSL_CERT_FILE")
    problems: list[str] = []
    if not ca_file or not os.path.isfile(ca_file):
        problems.append(f"SSL_CERT_FILE missing or not a file: {ca_file!r}")
    if os.environ.get("REQUESTS_CA_BUNDLE") != ca_file:
        problems.append("REQUESTS_CA_BUNDLE != SSL_CERT_FILE")
    cwd = os.getcwd()
    if not _same_dir(cwd, paths.data):
        problems.append(f"cwd is {cwd!r}, expected the data dir {str(paths.data)!r}")
    stack = rb.current_thread_stack_size()
    if stack < rb.THREAD_STACK_SIZE:
        problems.append(f"thread stack size {stack} < 16 MiB")
    if paths.backend_dir is None:
        problems.append(f"backend dir unresolved ({paths.backend_source})")
    elif str(paths.backend_dir) not in sys.path:
        problems.append("backend dir not on sys.path")
    if mismatched or problems:
        raise AssertionError(json.dumps({"mismatched": mismatched, "problems": problems}, ensure_ascii=True))
    return {"checked": len(expected) + 2, "backend": paths.backend_source, "platform": paths.platform}


def check_writable_dirs(ctx: Context) -> dict[str, Any]:
    paths = ctx.require_bootstrap()
    failures: dict[str, str] = {}
    for name, directory in paths.writable_dirs().items():
        probe = Path(directory) / f".glossarion-probe-{os.getpid()}-{threading.get_ident()}"
        try:
            probe.write_text("ok", encoding="utf-8")
            if probe.read_text(encoding="utf-8") != "ok":
                failures[name] = "read-back mismatch"
        except OSError as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                probe.unlink()
            except OSError:
                pass
    if failures:
        raise AssertionError(json.dumps(failures, ensure_ascii=True))
    return {"dirs": sorted(paths.writable_dirs())}


def check_backend_imports(ctx: Context) -> dict[str, Any]:
    paths = ctx.require_bootstrap()
    if paths.backend_dir is None:
        raise AssertionError(f"backend dir unresolved ({paths.backend_source})")
    root = os.path.normcase(str(paths.backend_dir))
    timings: dict[str, float] = {}
    missing_third_party: dict[str, str] = {}
    errors: dict[str, str] = {}
    outside: list[str] = []
    for name in rb.WARM_IMPORT_MODULES:
        t0 = time.monotonic()
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] not in rb.WARM_IMPORT_MODULES and exc.name != name:
                missing_third_party[name] = str(exc)
            else:
                errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        except BaseException as exc:  # a backend import calling sys.exit() must not end the test
            if isinstance(exc, KeyboardInterrupt):
                raise
            errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        timings[name] = round(time.monotonic() - t0, 3)
        filename = os.path.normcase(os.path.abspath(getattr(module, "__file__", "") or ""))
        if not filename.startswith(root + os.sep):
            outside.append(name)
    if errors or outside or (missing_third_party and ctx.strict):
        raise AssertionError(
            json.dumps(
                {"errors": errors, "missing": missing_third_party, "not_from_backend": outside},
                ensure_ascii=True,
            )
        )
    if missing_third_party:
        raise CheckSkipped(f"third-party packages missing on host: {missing_third_party}")
    return {"secs": timings, "backend": paths.backend_source}


def check_tiktoken_offline(ctx: Context) -> dict[str, Any]:
    tiktoken = ctx.need("tiktoken")
    tk_load = importlib.import_module("tiktoken.load")
    cache_dir = os.environ.get("TIKTOKEN_CACHE_DIR")
    if not cache_dir:
        raise AssertionError("TIKTOKEN_CACHE_DIR is not set")
    missing = [
        name
        for name, (url, _digest) in rb.TIKTOKEN_ENCODINGS.items()
        if not (Path(cache_dir) / rb.tiktoken_cache_key(url)).is_file()
    ]
    if missing:
        message = f"tiktoken cache not seeded for {missing} in {cache_dir} (run tools/prepare_assets.py)"
        if ctx.strict:
            raise AssertionError(message)
        raise CheckSkipped(message)

    def no_network(blobpath: str) -> bytes:
        raise AssertionError(f"tiktoken tried to download {blobpath} (cache miss)")

    original = getattr(tk_load, "read_file", None)
    detail: dict[str, Any] = {"cache_dir": cache_dir}
    try:
        if original is not None:
            tk_load.read_file = no_network
        for name in rb.TIKTOKEN_ENCODINGS:
            encoding = tiktoken.get_encoding(name)
            tokens = encoding.encode(fixtures.KOREAN_SAMPLE)
            if encoding.decode(tokens) != fixtures.KOREAN_SAMPLE:
                raise AssertionError(f"{name}: decode(encode(x)) != x")
            detail[name] = len(tokens)
    finally:
        if original is not None:
            tk_load.read_file = original
    detail["version"] = getattr(tiktoken, "__version__", None)
    return detail


def check_epub_lxml(ctx: Context) -> dict[str, Any]:
    ebooklib = ctx.need("ebooklib")
    epub = importlib.import_module("ebooklib.epub")
    lxml_html = ctx.need("lxml.html")
    paths = ctx.paths
    asset = fixtures.find_selftest_epub(paths.assets_dir if paths is not None else None)
    source = "asset"
    if asset is None:
        if ctx.strict:
            raise AssertionError("selftest EPUB missing from assets/selftest (tools/prepare_assets.py)")
        base = paths.temp if paths is not None else None
        asset = fixtures.build_tiny_epub(fixtures.scratch_dir(base) / "selftest-tiny.epub")
        source = "generated"
    expected: dict[str, Any] = {}
    if source == "asset":
        manifest = asset.parent / "MANIFEST.toml"
        if manifest.is_file():
            data = rb._load_toml(manifest) or {}
            expected = data.get("epub", {}) if isinstance(data, dict) else {}
        digest = expected.get("sha256")
        if digest and rb._sha256_file(asset) != digest:
            raise AssertionError(f"{asset.name}: sha256 differs from assets/selftest/MANIFEST.toml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        book = epub.read_epub(str(asset))
    documents = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    paragraphs = 0
    hangul = False
    for item in documents:
        content = item.get_content()
        if not content:
            continue
        tree = lxml_html.fromstring(content)
        paragraphs += len(tree.xpath("//p"))
        text = tree.text_content()
        hangul = hangul or any("가" <= ch <= "힣" for ch in text)
    if not documents or paragraphs == 0:
        raise AssertionError(f"{asset.name}: {len(documents)} documents, {paragraphs} paragraphs")
    if not hangul:
        raise AssertionError(f"{asset.name}: no Hangul text decoded")
    chapters = expected.get("chapters")
    if isinstance(chapters, int) and len(documents) < chapters:
        raise AssertionError(f"{asset.name}: {len(documents)} documents < {chapters} chapters in MANIFEST.toml")
    return {"epub": asset.name, "source": source, "documents": len(documents), "paragraphs": paragraphs}


def _openssl_version_text() -> Optional[str]:
    """The OpenSSL cryptography is linked with (the self-built mobile wheels: static 3.5.9)."""
    try:
        from cryptography.hazmat.backends.openssl.backend import backend

        return str(backend.openssl_version_text())
    except Exception:  # an API move must not fail the Fernet round trip
        try:
            from cryptography.hazmat.bindings._rust import openssl as rust_openssl

            return str(rust_openssl.openssl_version_text())
        except Exception:
            return None


def check_fernet(ctx: Context) -> dict[str, Any]:
    fernet_mod = ctx.need("cryptography.fernet")
    key = fernet_mod.Fernet.generate_key()
    cipher = fernet_mod.Fernet(key)
    secret = "sk-selftest-🔑-값".encode("utf-8")
    token = cipher.encrypt(secret)
    if cipher.decrypt(token) != secret:
        raise AssertionError("Fernet round-trip mismatch")
    cryptography = importlib.import_module("cryptography")
    return {
        "version": getattr(cryptography, "__version__", None),
        "token_len": len(token),
        "openssl": _openssl_version_text(),
    }


def check_share_link_crypto(ctx: Context) -> dict[str, Any]:
    """U10 Send share links: RFC 8188 aes128gcm (the example vector) with the bundled cryptography, and the
    websockets sync client the upload uses. No network."""
    import base64
    import io

    ctx.need("cryptography.hazmat.primitives.ciphers.aead")
    websockets_client = ctx.need("websockets.sync.client")
    import share_hosting_send as send_e2ee

    def b64(text: str) -> bytes:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))

    body = b64("I1BsxtFttlv3u_Oo94xnmwAAEAAA-NAVub2qFgBEuQKRapoZu-IxkIva3MEB1PD-ly8Thjg")
    plain = b"I am the walrus"
    chunks = [c for c, _ in send_e2ee.ece_encrypt(io.BytesIO(plain).read, len(plain), b64("yqdlZ-tYemfogSmv7Ws5PQ"),
                                                    salt=body[:16], rs=4096)]
    if b"".join(chunks) != body:
        raise AssertionError("aes128gcm does not reproduce the RFC 8188 example")
    keys = send_e2ee.Keychain()
    if len(keys.auth_key) != 64 or len(keys.meta_key) != 16:
        raise AssertionError("Send key derivation sizes are wrong")
    return {"ece": "rfc8188", "websockets": getattr(importlib.import_module("websockets"), "__version__", None),
            "client": websockets_client.__name__}


_PILLOW_FEATURES = (("jpg", "codec"), ("zlib", "codec"), ("webp", "module"), ("freetype2", "module"))
# Reported, not required here: PyPI's iOS wheel has them, the Android build does not
# (ci/wheels/wheels.py assert-selftest requires them on iOS).
_PILLOW_MODULES = ("avif", "littlecms2")


def check_pillow(ctx: Context) -> dict[str, Any]:
    """Pillow's codecs and FreeType (Android: the self-built 13.0.0 wheel on flet-lib*;
    iOS: PyPI's official wheel, retagged in the wheelhouse): JPEG / PNG / WebP round trips
    through safe_image.open_image and text drawn with the scalable default font."""
    import io

    pil = ctx.need("PIL")
    image_mod = ctx.need("PIL.Image")
    features = ctx.need("PIL.features")
    font_mod = ctx.need("PIL.ImageFont")
    draw_mod = ctx.need("PIL.ImageDraw")
    safe_image = ctx.need("safe_image")
    found = {
        name: bool(features.check_codec(name) if kind == "codec" else features.check_module(name))
        for name, kind in _PILLOW_FEATURES
    }
    missing = [name for name, ok in found.items() if not ok]
    if missing:
        raise AssertionError(f"Pillow {pil.__version__} lacks {missing}")
    roundtrip: dict[str, Any] = {}
    sample = image_mod.new("RGB", (16, 12), (225, 143, 152))
    for fmt in ("JPEG", "PNG", "WEBP"):
        buffer = io.BytesIO()
        sample.save(buffer, format=fmt)
        buffer.seek(0)
        with safe_image.open_image(buffer) as image:
            image.load()
            if image.format != fmt or image.size != sample.size:
                raise AssertionError(f"{fmt} round trip gave {image.format} {image.size}")
            roundtrip[fmt] = list(image.size)
    font = font_mod.load_default(size=24)
    if not isinstance(font, font_mod.FreeTypeFont):
        raise AssertionError(f"ImageFont.load_default(size=24) returned {type(font).__name__}, not FreeTypeFont")
    canvas = image_mod.new("L", (64, 32), 0)
    draw_mod.Draw(canvas).text((2, 2), "Gl", font=font, fill=255)
    if canvas.getbbox() is None:
        raise AssertionError("FreeType drew nothing")
    modules = {name: name in features.modules and bool(features.check_module(name)) for name in _PILLOW_MODULES}
    return {"version": pil.__version__, "features": found, "roundtrip": roundtrip, "font": type(font).__name__,
            "modules": modules}


_KEY_FILE_NAMES = (".glossarion_key", "glossarion_key.txt")  # api_key_encryption's desktop key files


def check_encryption_keys(ctx: Context) -> dict[str, Any]:
    """The backend encrypts with the SecureStorage keys (``services.secure_keys``), not a key file."""
    from glossarion_mobile.services import secure_keys

    paths = ctx.require_bootstrap()
    status = secure_keys.current_status()
    if status is None:
        message = "encryption keys were never installed (SecureStorage -> set_key_material/set_symmetric_key)"
        if ctx.strict:
            raise AssertionError(message)
        raise CheckSkipped(message)
    if not status.installed:
        raise AssertionError(f"key setters failed: {status.errors}")
    if status.degraded and ctx.strict:
        raise AssertionError(f"SecureStorage unusable, keys from {status.source}: {status.notes}")
    ctx.need("cryptography.fernet")
    aek = importlib.import_module("api_key_encryption")
    handler = aek.get_handler()
    key_file = getattr(handler, "key_file", "<missing attribute>")
    if key_file is not None:
        raise AssertionError(f"api_key_encryption uses the key file {key_file!r}, not the SecureStorage key")
    secret = "sk-selftest-🔑-값"
    token = handler.encrypt_value(secret)
    if not isinstance(token, str) or not token.startswith("ENC:"):
        raise AssertionError(f"encrypt_value did not encrypt (got {str(token)[:16]!r})")
    if handler.decrypt_value(token) != secret:
        raise AssertionError("decrypt_value(encrypt_value(x)) != x")
    try:
        injected = secure_keys.decrypt_with_installed_api_key(base64.b64decode(token[4:])).decode("utf-8")
    except Exception as exc:
        raise AssertionError(f"the API-key handler does not use the installed key: {type(exc).__name__}: {exc}")
    if injected != secret:
        raise AssertionError("the installed key decrypted a different value")
    tok = importlib.import_module("token_encryption")
    active_token_key = getattr(tok, "_get_symmetric_key")()
    if secure_keys.fingerprint(active_token_key) != status.token_key_fingerprint:
        raise AssertionError("token_encryption does not use the installed key")
    # The desktop branch writes its key file next to the backend (or under HOME).
    # On the host the backend dir may be the repo src/, where a desktop key file is normal.
    must_be_clean = [paths.home, paths.data] + ([Path(aek.__file__).resolve().parent] if ctx.strict else [])
    stray = [str(d / name) for d in must_be_clean for name in _KEY_FILE_NAMES if (d / name).exists()]
    if stray:
        raise AssertionError(f"key file(s) exist although the SecureStorage keys are in use: {stray}")
    return {
        "source": status.source,
        "degraded": status.degraded,
        "api_key": status.api_key_fingerprint,
        "token_key": status.token_key_fingerprint,
    }


def check_openai_pydantic(ctx: Context) -> dict[str, Any]:
    openai = ctx.need("openai")
    pydantic = ctx.need("pydantic")
    jiter = ctx.need("jiter")
    parsed = jiter.from_json(b'{"a":[1,2,3],"b":"\xea\xb0\x80"}')
    if parsed != {"a": [1, 2, 3], "b": "가"}:
        raise AssertionError(f"jiter parsed {parsed!r}")

    class Probe(pydantic.BaseModel):
        a: list[int]
        b: str

    model = Probe.model_validate_json('{"a":[4],"b":"x"}')
    if model.a != [4]:
        raise AssertionError("pydantic validation mismatch")
    client = openai.OpenAI(api_key="selftest", base_url="http://127.0.0.1:9/v1", max_retries=0)
    try:
        base_url = str(client.base_url)
    finally:
        client.close()
    return {
        "openai": getattr(openai, "__version__", None),
        "pydantic": getattr(pydantic, "VERSION", None),
        "jiter": getattr(jiter, "__version__", None),
        "client_base_url": base_url,
    }


def check_pymupdf(ctx: Context) -> dict[str, Any]:
    fitz = ctx.need("fitz")
    data = fixtures.build_tiny_pdf_bytes()
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        page = doc[0]
        pixmap = page.get_pixmap(dpi=72)
        png = pixmap.tobytes("png")
        text = page.get_text()
        if "Glossarion self-test" not in text:
            raise AssertionError(f"text extraction returned {text[:80]!r}")
        return {
            "version": getattr(fitz, "VersionBind", None),
            "pages": doc.page_count,
            "png_bytes": len(png),
            "size": [pixmap.width, pixmap.height],
        }
    finally:
        doc.close()


def check_cv2(ctx: Context) -> dict[str, Any]:
    cv2 = ctx.need("cv2")
    numpy = ctx.need("numpy")
    image = numpy.zeros((16, 16, 3), dtype=numpy.uint8)
    image[4:12, 4:12] = (152, 143, 225)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, buffer = cv2.imencode(".png", image)
    if not ok or gray.shape != (16, 16):
        raise AssertionError("cv2 cvtColor/imencode failed")
    return {"version": getattr(cv2, "__version__", None), "png_bytes": int(len(buffer)), "numpy": numpy.__version__}


def check_onnxruntime(ctx: Context) -> dict[str, Any]:
    ort = ctx.need("onnxruntime")
    providers = list(ort.get_available_providers())
    if "CPUExecutionProvider" not in providers:
        raise AssertionError(f"no CPUExecutionProvider in {providers}")
    return {"version": getattr(ort, "__version__", None), "providers": providers}


def check_llama_engine(ctx: Context) -> dict[str, Any]:
    """The built-in llama.cpp engine: ``llama_cpp`` imports at ``ENGINE_VERSION``, its native libraries load
    (``llama_print_system_info``) and so does libmtmd, the vision models' image encoder (our own
    llama-cpp-python build). Host without llama-cpp-python: skipped."""
    ctx.need("llama_cpp")
    from glossarion_mobile.services.local_llm.selfcheck import engine_check

    return engine_check()


#: what a video's sound and picture subtitles are read with
VIDEO_DECODERS = ("aac", "ac3", "eac3", "dca", "flac", "mp3", "opus", "vorbis", "pgssub", "dvdsub", "ass", "srt",
                  "mov_text", "webvtt")


def check_video_engines(ctx: Context) -> dict[str, Any]:
    """Subtitles for videos on a phone: whisper.cpp loads, and PyAV writes a file with sound and a subtitle track,
    lists its tracks and takes both out again, through ``video_media``. Off a phone the ffmpeg program does this."""
    import runtime_packages

    if not runtime_packages.on_phone():
        raise CheckSkipped("only phones read videos with PyAV and transcribe in the app")
    av = ctx.need("av")
    ctx.need("_pywhispercpp")
    import math
    import shutil
    import wave

    import transcription_core
    import video_media
    import whisper_on_device

    missing = [name for name in VIDEO_DECODERS if name not in av.codecs_available]
    if missing:
        raise AssertionError(f"FFmpeg has no {', '.join(missing)}")
    work = fixtures.scratch_dir(ctx.paths.temp if ctx.paths is not None else None) / f"video-{os.getpid()}"
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        tone, subtitle, video = work / "tone.wav", work / "tone.srt", work / "tone.mka"
        with wave.open(str(tone), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(16000)
            target.writeframes(b"".join(int(8000 * math.sin(n / 6)).to_bytes(2, "little", signed=True)
                                        for n in range(48000)))
        subtitle.write_text(transcription_core.to_srt([transcription_core.Cue(500, 2000, "안녕하세요")]), encoding="utf-8")
        video_media.mux(video_media.probe(str(tone)),
                        [video_media.MuxTrack(str(subtitle), "ko", "Korean")], str(video))
        info = video_media.probe(str(video))
        tracks = [f"{stream.kind}:{stream.codec}:{stream.language}" for stream in info.streams]
        taken = video_media.extract_subtitle(info, info.subtitles[0], str(work / "taken"))
        if "안녕하세요" not in Path(taken).read_text(encoding="utf-8"):
            raise AssertionError(f"the subtitle track of {tracks} reads differently")
        video_media.extract_audio(info, str(work / "taken.wav"))
        seconds = video_media.wav_seconds(str(work / "taken.wav"))
        if abs(seconds - 3.0) > 0.05:
            raise AssertionError(f"3 seconds of sound came back as {seconds}")
        return {"av": av.__version__, "tracks": tracks, "whisper": whisper_on_device.describe()[:300]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check_llama_suite(ctx: Context) -> dict[str, Any]:
    """Suite ``llama``: download (or reuse) the GLOSSARION_LLAMA_SUITE_PRESET model, load it, generate
    through the ``local/`` route, unload; prints the GLOSSARION_LLAMA line."""
    ctx.require_bootstrap()
    ctx.need("llama_cpp")
    from glossarion_mobile.services.local_llm.selfcheck import llama_suite

    return llama_suite(emit=rb.emit_marker, log=lambda text: print(text, flush=True))


def check_llama_vision(ctx: Context) -> dict[str, Any]:
    """Suite ``llama``, second check: the same preset with its vision projector describes a tiny test
    picture through ``UnifiedClient.send_image`` (the chat's Vision mode / image jobs) -> ``local/`` ->
    libmtmd; prints the GLOSSARION_LLAMA_VISION line."""
    ctx.require_bootstrap()
    ctx.need("llama_cpp")
    from glossarion_mobile.services.local_llm.selfcheck import llama_vision_suite

    return llama_vision_suite(emit=rb.emit_marker, log=lambda text: print(text, flush=True))


def check_thread_stack(ctx: Context) -> dict[str, Any]:
    """Deep C recursion (json/repr of nested lists) on a fresh worker thread."""
    outcome: dict[str, Any] = {}

    def work() -> None:
        # Each level is a C-level recursion (list repr / json encoder), which is
        # what overflows small native thread stacks. Hitting the interpreter's
        # own C-recursion guard (RecursionError) is fine: the point is no SIGSEGV.
        reached = 0
        for depth in (1000, 2500):
            nested: list[Any] = []
            for _ in range(depth):
                nested = [nested]
            try:
                repr(nested)
                json.dumps(nested)
                reached = depth
            except RecursionError as exc:
                outcome["recursion_guard"] = f"depth {depth}: {exc}"
                break
        outcome["depth_ok"] = reached

    thread = threading.Thread(target=work, name="gl-selftest-stack")
    thread.start()
    thread.join(60)
    if thread.is_alive():
        raise AssertionError("stack probe thread did not finish")
    outcome["stack_size"] = rb.current_thread_stack_size()
    if outcome["stack_size"] < rb.THREAD_STACK_SIZE:
        raise AssertionError(f"thread stack size {outcome['stack_size']} < 16 MiB")
    return outcome


def check_native_webview(ctx: Context) -> dict[str, Any]:
    """Hotfix 3: the native in-app browser pages survive screen changes (``diagnostics.webview_check``:
    a loopback page keeps its JavaScript state across a Settings push / pop and a sheet, takes typing and
    returns a 200 000-character result). Devices only: the host (desktop, host tests, simulated-platform
    host smoke runs) has no extension; ``GLOSSARION_NATIVE_WEBVIEW=0`` skips it too. On a device in strict
    mode another (or no) in-app browser fails the check. Browser-route requests holding every page slot
    skip it (``webview_check.PagesBusy``), like the checks that wait for a running job."""
    paths = ctx.paths
    if paths is None or not paths.is_device or os.environ.get("GLOSSARION_SIMULATE_PLATFORM", "").strip():
        raise CheckSkipped("the native in-app browser runs on Android and iOS devices only")
    from glossarion_mobile.diagnostics import webview_check
    from glossarion_mobile.services import native_webview

    driver, why = webview_check.wait_for_native_driver()
    if driver is None:
        if ctx.strict and not native_webview.disabled_by_env():
            raise AssertionError(f"the native in-app browser is not installed: {why}")
        raise CheckSkipped(f"no native in-app browser here ({why})")
    try:
        return webview_check.run(driver)
    except webview_check.PagesBusy as exc:
        raise CheckSkipped(str(exc)) from exc


def check_native_webview_background(ctx: Context) -> dict[str, Any]:
    """Hotfix 4 (suite ``background``, the CI emulator: ``ci/android_smoke.sh`` presses HOME when the
    check prints ``GLOSSARION_BGWEB_READY``): a native in-app page keeps running its timers and fetches,
    and Chromium keeps it ``visible``, while Glossarion is in the background under the foreground service
    (``diagnostics.webview_check.run_background``). Android devices only: iOS suspends web content in the
    background by design; the host has no extension."""
    paths = ctx.paths
    if paths is None or not paths.is_device or os.environ.get("GLOSSARION_SIMULATE_PLATFORM", "").strip():
        raise CheckSkipped("the native in-app browser runs on Android and iOS devices only")
    if paths.platform == "ios":
        raise CheckSkipped("iOS suspends the in-app browser in the background by design")
    from glossarion_mobile.diagnostics import webview_check
    from glossarion_mobile.services import native_webview

    driver, why = webview_check.wait_for_native_driver()
    if driver is None:
        if ctx.strict and not native_webview.disabled_by_env():
            raise AssertionError(f"the native in-app browser is not installed: {why}")
        raise CheckSkipped(f"no native in-app browser here ({why})")
    try:
        return webview_check.run_background(driver, emit=rb.emit_marker)
    except webview_check.PagesBusy as exc:
        raise CheckSkipped(str(exc)) from exc


def check_library_reader(ctx: Context) -> dict[str, Any]:
    """U5: Library scan, Book page, Chapters tab and Reader page on a translated workspace.

    ``diagnostics.library_check``: a partly translated workspace of the self-test EPUB in a
    scratch Library / Output (the shared Library env is pinned there and put back after),
    opened through the app's own Library, Progress and Reader code over the shared cores.
    The job lock is held meanwhile, so a translation started from the app cannot resolve
    its output folder into the scratch Output.
    """
    for module in ("ebooklib", "lxml", "bs4"):
        ctx.need(module)
    paths = ctx.paths
    asset = fixtures.find_selftest_epub(paths.assets_dir if paths is not None else None)
    base = paths.temp if paths is not None else None
    title = None
    if asset is None:
        if ctx.strict:
            raise AssertionError("selftest EPUB missing from assets/selftest (tools/prepare_assets.py)")
        asset = fixtures.build_tiny_epub(fixtures.scratch_dir(base) / "selftest-library-tiny.epub", chapters=8)
        title = "글로사리온 자가진단"
    else:
        manifest = asset.parent / "MANIFEST.toml"
        data = rb._load_toml(manifest) if manifest.is_file() else None
        epub_info = data.get("epub", {}) if isinstance(data, dict) else {}
        title = epub_info.get("title") if isinstance(epub_info, dict) else None
    import job_runner

    from glossarion_mobile.diagnostics import library_check

    if not job_runner.JOB_LOCK.acquire(timeout=5.0):
        raise CheckSkipped("a job is running; the Library check pins the Library folders and waits for it")
    try:
        work = fixtures.scratch_dir(base) / f"library-{os.getpid()}-{threading.get_ident()}"
        return library_check.check_selftest_library(work, asset, expect_title=title)
    finally:
        job_runner.JOB_LOCK.release()


def check_glossary_qa(ctx: Context) -> dict[str, Any]:
    """U6: the Glossary Manager's document (``glossary_document``: parse -> edit -> save ->
    re-parse, byte-stable) and a QA quick scan (``qa_scan_runtime.run_qa_scan_path``, forced
    onto threads on mobile) on scratch files (``diagnostics.glossary_qa_check``). The job lock
    is held meanwhile: the scan sets QA env variables for its length, like a ``qa_scan`` job."""
    for module in ("bs4", "lxml", "tiktoken"):
        ctx.need(module)
    import shutil

    import job_runner

    from glossarion_mobile.diagnostics import glossary_qa_check

    paths = ctx.paths
    if not job_runner.JOB_LOCK.acquire(timeout=5.0):
        raise CheckSkipped("a job is running; the glossary / QA check waits for it")
    work = fixtures.scratch_dir(paths.temp if paths is not None else None) / f"glossary-qa-{os.getpid()}-{threading.get_ident()}"
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        return {"glossary": glossary_qa_check.check_glossary_document(work),
                "qa_scan": glossary_qa_check.check_qa_quick_scan(work)}
    finally:
        job_runner.JOB_LOCK.release()
        shutil.rmtree(work, ignore_errors=True)


def check_scan_interpreters(ctx: Context) -> dict[str, Any]:
    """A QA scan batch in a child interpreter, or why this device scans on threads (``diagnostics.interpreter_check``);
    the line CI reads is printed here, whichever it was."""
    ctx.need("bs4")
    import shutil

    from glossarion_mobile.diagnostics import interpreter_check

    paths = ctx.paths
    platform = paths.platform if paths is not None else rb.detect_platform()
    work = fixtures.scratch_dir(paths.temp if paths is not None else None) / f"interpreters-{os.getpid()}-{threading.get_ident()}"
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        detail = interpreter_check.check_scan_in_child(work, platform)
    except BaseException as exc:
        rb.emit_marker(interpreter_check.MARKER, {"result": "fail", "platform": platform,
                                                  "error": _short(f"{type(exc).__name__}: {exc}", 300)})
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rb.emit_marker(interpreter_check.MARKER, detail)
    return detail


# --------------------------------------------------------------------------
# e2e suite (diagnostics.e2e; one session shared by the checks of one run)
# --------------------------------------------------------------------------


def _e2e_session(ctx: Context):
    session = getattr(ctx, "e2e", None)
    if session is None:
        paths = ctx.require_bootstrap()
        for module in ("ebooklib", "openai", "httpx", "lxml"):
            ctx.need(module)  # host without the backend dependencies: skip (strict: fail)
        from glossarion_mobile.diagnostics import e2e

        session = e2e.E2ESession(paths, keep=os.environ.get("GLOSSARION_E2E_KEEP") == "1")
        ctx.e2e = session
        ctx.cleanups.append(session.close)
    session.setup()
    return session


def _e2e_check(method: str) -> Callable[[Context], dict[str, Any]]:
    def check(ctx: Context) -> dict[str, Any]:
        session = _e2e_session(ctx)
        try:
            return getattr(session, method)()
        except BaseException:
            session.failed = True
            raise

    check.__name__ = f"check_{method}"
    return check


def _e2e_checks() -> tuple:
    from glossarion_mobile.diagnostics.e2e import SCENARIOS

    return tuple((name, _e2e_check(method)) for name, method in SCENARIOS)


SUITES: dict[str, tuple[tuple[str, Callable[[Context], dict[str, Any]]], ...]] = {
    "smoke": (
        ("env_contract", check_env_contract),
        ("writable_dirs", check_writable_dirs),
        ("backend_imports", check_backend_imports),
        ("tiktoken_offline", check_tiktoken_offline),
        ("epub_lxml", check_epub_lxml),
        ("fernet", check_fernet),
        ("pillow", check_pillow),
        ("encryption_keys", check_encryption_keys),
        ("openai_pydantic_jiter", check_openai_pydantic),
        ("pymupdf", check_pymupdf),
        ("cv2", check_cv2),
        ("onnxruntime", check_onnxruntime),
        ("thread_stack", check_thread_stack),
        ("native_webview", check_native_webview),
        ("library_reader", check_library_reader),
        ("glossary_qa", check_glossary_qa),
        ("scan_interpreters", check_scan_interpreters),
        ("share_link_crypto", check_share_link_crypto),
        ("llama_engine", check_llama_engine),
        ("video_engines", check_video_engines),
    ),
    "e2e": _e2e_checks(),
    "llama": (("llama_download_generate", check_llama_suite), ("llama_vision_describe", check_llama_vision)),
    "background": (("native_webview_background", check_native_webview_background),),
}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def summary_line(result: dict[str, Any]) -> str:
    """The marker line for ``result`` (kept under ~900 chars for os_log/logcat)."""
    status = "PASS" if result.get("ok") else "FAIL"
    summary: dict[str, Any] = {
        "suite": result.get("suite"),
        "passed": result.get("passed"),
        "failed": result.get("failed"),
        "skipped": result.get("skipped"),
        "secs": result.get("secs"),
        "platform": result.get("platform"),
        "strict": result.get("strict"),
    }
    failed = [c for c in result.get("checks", []) if c.get("status") == "fail"]
    if result.get("error"):
        summary["error"] = _short(result["error"], 160)
    if failed:
        summary["failed_checks"] = [{"name": c["name"], "error": _short(c.get("error", ""), 120)} for c in failed]
    line = json.dumps(summary, separators=(",", ":"), ensure_ascii=True)
    while len(line) > rb.MARKER_MAX_CHARS and summary.get("failed_checks"):
        summary["failed_checks"] = [{"name": c["name"]} for c in failed][: max(1, len(summary["failed_checks"]) - 1)]
        summary["truncated"] = True
        line = json.dumps(summary, separators=(",", ":"), ensure_ascii=True)
    return f"{rb.MARKER_SELFTEST} {status} {line}"


MARKER_WHEELS = "GLOSSARION_WHEELS"
# What ci/wheels/wheels.py assert-selftest reads from each check's detail.
_WHEELS_DETAIL = {"fernet": ("version", "openssl"), "pillow": ("version", "features", "roundtrip", "font", "modules")}


def wheels_marker_payload(result: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The ``fernet`` and ``pillow`` checks of ``result`` for the GLOSSARION_WHEELS line.

    CI checks the self-built mobile wheels on the device from it. On Android the logcat line is
    the only way out: ``flet build apk`` makes release-mode APKs, whose files ``run-as`` cannot
    read. Bounded well under ``rb.MARKER_MAX_CHARS``. None when neither check ran.
    """
    checks: list[dict[str, Any]] = []
    for check in result.get("checks", []):
        keys = _WHEELS_DETAIL.get(check.get("name"))
        if keys is None:
            continue
        entry: dict[str, Any] = {"name": check["name"], "status": check.get("status")}
        if check.get("status") == "pass":
            detail = check.get("detail") or {}
            entry["detail"] = {
                key: _short(detail[key], 80) if isinstance(detail.get(key), str) else detail.get(key)
                for key in keys
                if key in detail
            }
        else:
            entry["error"] = _short(check.get("error") or check.get("reason") or "", 160)
        checks.append(entry)
    if not checks:
        return None
    return {
        "suite": result.get("suite"),
        "platform": result.get("platform"),
        "strict": result.get("strict"),
        "checks": checks,
    }


#: ``1`` makes a self-test strict off a phone too: the Flet Mini desktop smoke run in CI
#: (``ci/flet_mini.py smoke``), whose built app carries every package
STRICT_ENV = "GLOSSARION_SELFTEST_STRICT"


def strict_from_env() -> bool:
    return os.environ.get(STRICT_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def run_selftest(
    suite: str = "smoke",
    *,
    strict: Optional[bool] = None,
    emit: bool = True,
    write_report: bool = True,
    only: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Run a suite (blocking). Never raises for check failures."""
    with _RUN_LOCK:
        state = rb.get_state()
        if strict is None:
            strict = bool(state is not None and state.paths.is_device) or strict_from_env()
        ctx = Context(strict=strict)
        started = time.time()
        t0 = time.monotonic()
        checks: list[dict[str, Any]] = []
        error = None
        definitions = SUITES.get(suite)
        if definitions is None:
            error = f"unknown suite {suite!r} (known: {sorted(SUITES)})"
            definitions = ()
        try:
            for name, func in definitions:
                if only is not None and name not in only:
                    continue
                c0 = time.monotonic()
                entry: dict[str, Any] = {"name": name}
                try:
                    entry["detail"] = func(ctx)
                    entry["status"] = "pass"
                except CheckSkipped as exc:
                    entry["status"] = "skip"
                    entry["reason"] = str(exc)
                except BaseException as exc:
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                    entry["status"] = "fail"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    entry["traceback"] = traceback.format_exc()[-2000:]
                entry["secs"] = round(time.monotonic() - c0, 3)
                checks.append(entry)
        finally:
            for cleanup in reversed(ctx.cleanups):
                try:
                    cleanup()
                except Exception:
                    traceback.print_exc()

        passed = sum(1 for c in checks if c["status"] == "pass")
        failed = sum(1 for c in checks if c["status"] == "fail")
        skipped = sum(1 for c in checks if c["status"] == "skip")
        result: dict[str, Any] = {
            "suite": suite,
            "ok": error is None and failed == 0 and passed > 0,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "secs": round(time.monotonic() - t0, 2),
            "strict": strict,
            "platform": state.paths.platform if state is not None else rb.detect_platform(),
            "python": sys.version.split()[0],
            "started_at": started,
            "checks": checks,
        }
        if error:
            result["error"] = error
        if write_report and state is not None:
            try:
                text = json.dumps(result, indent=1, ensure_ascii=False, default=str)
                report = state.paths.logs / "selftest-last.json"
                report.write_text(text, encoding="utf-8")
                if suite in SUITES:  # per suite too: the smoke jobs run smoke, then e2e
                    (state.paths.logs / f"selftest-{suite}.json").write_text(text, encoding="utf-8")
                result["report"] = str(report)
            except OSError:
                pass
        if emit:
            wheels = wheels_marker_payload(result)
            if wheels is not None:  # before the PASS/FAIL line the smoke scripts wait for
                rb.emit_marker(MARKER_WHEELS, wheels)
            line = summary_line(result)
            rb.emit_marker(line.split(" ", 1)[0], line.split(" ", 1)[1])
        return result


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Glossarion mobile self-test")
    parser.add_argument("--suite", default="smoke")
    parser.add_argument("--strict", action="store_true", help="missing packages fail instead of skip")
    parser.add_argument("--json", action="store_true", help="print the full result JSON to stdout")
    args = parser.parse_args(argv)
    rb.bootstrap()
    result = run_selftest(args.suite, strict=True if args.strict else None)
    if args.json:
        print(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    return 0 if result["ok"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
