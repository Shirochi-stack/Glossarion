"""Self-test bodies of the on-device engine (``diagnostics.selftest`` / ``diagnostics.e2e``).

* ``engine_check()`` (smoke ``llama_engine``): ``llama_cpp`` imports, its version is
  ``ENGINE_VERSION``, ``llama_print_system_info()`` loads the native libraries and libmtmd (vision)
  loads; ``gpu_backend_check()``: the build ships the GPU backend the app offers (Metal on iOS, OpenCL
  on Android arm64, none on x86_64) and nothing registered it while the GPU is off.
* ``npu_backend_check()`` (in ``engine_check``): the wheel's NPU functions and whether it ships the backend;
  ``npu_lines(service, speeds)``: the NPU block of the device checks (check steps, arch, device, "Run on", the last
  load, ``npu_speed_check``'s timing of the suite prompt in every mode this phone has (``SPEED_MODES``: the "Run on"
  modes but Auto, plus NPU + CPU with a layer split and NPU reads, CPU writes): prompt and generation tokens per
  second, stored in ``svc.SPEED_KEY``; the fallbacks, the "ggml-hex:" log), or "NPU: not available (step: reason)"
  with "Run on" and the timing where the phone has a GPU. Their services share the app's NPU markers and run mode
  (``SHARED_PREF_KEYS``).
  ``npu_lines(service, speeds)``: the NPU block of the device checks (check steps, arch, device, the last load,
  ``npu_speed_check``'s timing of the suite prompt on NPU, GPU and CPU, the fallbacks, the "ggml-hex:" log), or one
  "NPU: not available (step: reason)" line. Their services share the app's NPU markers (``SHARED_PREF_KEYS``).
  On iOS (Apple Neural Engine) the block names the chip, how long the check and the start took and whether the
  test program came from the iOS cache, the NPU copies of models iOS keeps (an estimate), and the "ggml-ane" log;
  ``npu_backend_check`` also reports stage 1 itself (``precheck``: it stops at "device" on a simulator).
* ``fake_route_check(root)`` (e2e ``local_route_fake_engine``): ``LocalLLMServer`` + ``FakeEngine`` +
  ``UnifiedClient`` with ``local/fake-echo``, offline, plain and streaming.
* ``llama_suite()`` (suite ``llama``, ``glossarion://app/__selftest__?suite=llama``): downloads the
  preset named by ``GLOSSARION_LLAMA_SUITE_PRESET`` (default Garbage) into the models folder (a verified
  file is reused), loads it with ``n_ctx`` 2048, generates at most 16 tokens through ``UnifiedClient``,
  unloads, and prints ``GLOSSARION_LLAMA {...}``;
* ``llama_vision_suite()`` (suite ``llama``, second check ``llama_vision_describe``): the same preset with
  its vision projector (mmproj), a tiny test picture described through ``UnifiedClient.send_image`` (the
  chat's Vision mode and image jobs use it) and libmtmd; prints ``GLOSSARION_LLAMA_VISION {...}``.

Each one restores ``GLOSSARION_LOCAL_LLM_URL`` and the default service, so the app's own engine keeps
working after a self-test.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import threading
import time
from typing import Any, Iterator, Optional

from glossarion_mobile.services.local_llm import downloads as dl
from glossarion_mobile.services.local_llm import engine as eng
from glossarion_mobile.services.local_llm import hf, presets
from glossarion_mobile.services.local_llm import service as svc

__all__ = ["MARKER_LLAMA", "MARKER_LLAMA_VISION", "PRESET_ENV", "engine_check", "fake_route_check", "llama_suite",
           "llama_vision_suite", "sample_image_png"]

MARKER_LLAMA = "GLOSSARION_LLAMA"
MARKER_LLAMA_VISION = "GLOSSARION_LLAMA_VISION"
PRESET_ENV = "GLOSSARION_LLAMA_SUITE_PRESET"
SUITE_CTX = 2048
SUITE_TOKENS = 16
#: the llama suite's prompt; the NPU block of the device checks times the same one on NPU, GPU and CPU
SUITE_MESSAGES = (
    {"role": "system", "content": "You translate Korean to English. Reply with the translation only."},
    {"role": "user", "content": "안녕하세요, 만나서 반갑습니다."},
)


#: the Prefs keys a check's own service shares with the app's (the NPU crash markers, fallbacks and check): the
#: backend aborts the process on DSP failures, so a self-check that dies on the NPU is recorded like the app's own
SHARED_PREF_KEYS = (svc.NPU_ATTEMPT_KEY, svc.NPU_INFLIGHT_KEY, svc.NPU_FALLBACK_KEY, svc.NPU_CHECK_KEY,
                    svc.NPU_SESSION_KEY, svc.NPU_CHECK_ATTEMPT_KEY, svc.RUN_MODE_KEY, svc.NPU_POWER_KEY,
                    svc.NPU_COPIES_KEY)


class _DictPrefs:
    """A check's own settings; ``SHARED_PREF_KEYS`` read and write ``shared`` (the app's Prefs) when given."""

    def __init__(self, data: Optional[dict] = None, shared: Any = None) -> None:
        self.data = dict(data or {})
        self.shared = shared

    def get(self, key: str, default: Any = None) -> Any:
        if self.shared is not None and key in SHARED_PREF_KEYS:
            try:
                return self.shared.get(key, default)
            except Exception:
                return default
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        if self.shared is not None and key in SHARED_PREF_KEYS:
            try:
                self.shared.set(key, value)
                return
            except Exception:
                pass
        self.data[key] = value

    def flush(self) -> None:
        """The shared markers on disk now (``LocalEngineService._set_pref(durable=True)``)."""
        flush = getattr(self.shared, "flush", None)
        if callable(flush):
            flush()


def _app_prefs() -> Any:
    """The app's Prefs (through its running engine service), None outside the app."""
    service = svc.default_service()
    return getattr(service, "prefs", None) if service is not None else None


@contextlib.contextmanager
def _isolated_route() -> Iterator[None]:
    """Keep the app's endpoint URL and default service across a check's own service."""
    saved_url = os.environ.get(svc.URL_ENV)
    saved_default = svc.default_service()
    try:
        yield
    finally:
        if saved_url is None:
            os.environ.pop(svc.URL_ENV, None)
        else:
            os.environ[svc.URL_ENV] = saved_url
        svc.set_default_service(saved_default)


def engine_check() -> dict:
    llama_cpp = importlib.import_module("llama_cpp")
    version = str(getattr(llama_cpp, "__version__", ""))
    if version != eng.ENGINE_VERSION:
        raise AssertionError(f"llama_cpp {version} != ENGINE_VERSION {eng.ENGINE_VERSION}")
    info = eng.system_info()
    if not info or info.startswith("unavailable"):
        raise AssertionError(f"llama_print_system_info failed: {info}")
    if "CPU" not in info:  # Android arm64 loads its CPU backend at run time (a variant per feature set)
        raise AssertionError(f"no CPU backend registered (CPU variant {eng.cpu_variant()}): {info!r}")
    vision, reason = eng.vision_status()  # libmtmd (our own build): the vision models' image encoder
    if not vision:
        raise AssertionError(reason or eng.NO_MTMD)
    return {"version": version, "system_info": info[:300], "cpu_variant": eng.cpu_variant(), "vision": vision,
            "gpu": gpu_backend_check(), "npu": npu_backend_check()}


def _registered(ext: Any, registry_name: str) -> bool:
    """ggml has a backend registered under ``registry_name`` (``ggml_backend_reg_by_name``: a name lookup in the
    registry, it starts no backend); False without the loader's libggml handle."""
    libggml = getattr(ext, "_LIBGGML", None)
    if libggml is None:
        return False
    import ctypes

    by_name = libggml.ggml_backend_reg_by_name
    by_name.restype = ctypes.c_void_p
    by_name.argtypes = [ctypes.c_char_p]
    return bool(by_name(registry_name.encode("ascii")))


def gpu_backend_check() -> dict:
    """The optional GPU backend is shipped where it should be and inert until the app asks for it:
    iOS loaded libggml-metal (linked into libggml), the Android arm64 build names OpenCL, and no GPU
    backend is registered with ggml unless ``register_gpu_backend`` ran (a GPU run mode or a model's "GPU" row)."""
    ext = importlib.import_module("llama_cpp._ctypes_extensions")
    name_of = getattr(ext, "gpu_backend_name", None)
    if name_of is None:
        raise AssertionError("this llama-cpp-python build has no GPU loader (mobile.patch 8.)")
    backend = name_of()
    offered = eng.gpu_offer()
    if offered is not None and offered != backend:  # (iOS 13 / 14: Metal shipped, not offered)
        raise AssertionError(f"the app offers GPU backend {offered!r}, the engine build ships {backend!r}")
    requested = bool(getattr(ext, "GPU_STATE", {}))
    # by their registry names (ggml-metal registers as "MTL"): reported by the app's names
    registered = [n for n in ("Metal", "OpenCL") if _registered(ext, eng.GPU_REGISTRY_NAMES[n])]
    if registered and not requested:
        raise AssertionError(f"GPU backend {registered} registered although the GPU was never switched on")
    return {"backend": backend, "registered": registered, "requested": requested,
            "state": dict(getattr(ext, "GPU_STATE", {}) or {})}


def _client_send(model: str, messages: list, *, stream: bool, max_tokens: int) -> tuple:
    import unified_api_client as uac

    previous = os.environ.get("ENABLE_STREAMING")
    os.environ["ENABLE_STREAMING"] = "1" if stream else "0"
    try:
        client = uac.UnifiedClient(api_key="", model=model)
        result = client.send(messages, temperature=0.2, max_tokens=max_tokens)
    finally:
        if previous is None:
            os.environ.pop("ENABLE_STREAMING", None)
        else:
            os.environ["ENABLE_STREAMING"] = previous
    content = result[0] if isinstance(result, tuple) else getattr(result, "content", result)
    finish = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    return str(content or ""), finish


def fake_route_check(root: Any) -> dict:
    """The shared ``local/`` route end to end on this device, without a model download."""
    registry = dl.Registry(os.path.join(str(root), "models"))
    os.makedirs(registry.root, exist_ok=True)
    with open(registry.file_path("fake-echo"), "wb") as handle:
        handle.write(b"GGUF-fake")
    registry.add("fake-echo", {"repo": "glossarion/selftest", "file": "fake-echo.gguf", "revision": "local",
                               "sha256": "0" * 64, "size": 9, "downloaded_at": int(time.time())})
    engine = eng.FakeEngine(think=True)
    with _isolated_route():
        service = svc.LocalEngineService(prefs=_DictPrefs(), registry=registry, engine_factory=lambda: engine,
                                         watch=False, memory=lambda: (0, None))
        service.start()
        try:
            plain, _finish = _client_send("local/fake-echo", [{"role": "system", "content": "Translate."},
                                                              {"role": "user", "content": "안녕 world"}],
                                          stream=False, max_tokens=64)
            streamed, _finish = _client_send("local/fake-echo", [{"role": "user", "content": "stream check"}],
                                             stream=True, max_tokens=64)
            models = service.list_models()
        finally:
            service.stop()
    if plain.strip() != "Echo: 안녕 world":
        raise AssertionError(f"plain answer was {plain!r}")
    if streamed.strip() != "Echo: stream check":
        raise AssertionError(f"streamed answer was {streamed!r}")
    if "<think>" in plain + streamed:
        raise AssertionError("a think block leaked")
    return {"plain": plain, "streamed": streamed, "models": [m["id"] for m in models],
            "enable_thinking": engine.calls[-1]["params"].get("enable_thinking")}


def _preset(name: str) -> dict:
    for row in presets.DEFAULT_PRESETS:
        if row["name"].casefold() == name.casefold():
            return dict(row)
    raise AssertionError(f"no default preset called {name!r} (known: {[p['name'] for p in presets.DEFAULT_PRESETS]})")


def _progress(say: Any, label: str) -> Any:
    last = [0.0]

    def progress(update: dict) -> None:
        now = time.monotonic()
        if now - last[0] >= 10:
            last[0] = now
            say(f"llama suite: {label} {update.get('phase')} {update.get('bytes_done', 0)}/{update.get('bytes_total', 0)}")

    return progress


def _ensure_model(row: dict, registry: dl.Registry, say: Any, *, projector: bool = False) -> tuple:
    """``(stem, sha256_ok, downloaded)``: the preset's GGUF in ``registry`` (a verified file is reused), and
    with ``projector`` its vision projector too (the preset's ``mmproj``, sha256 checked)."""
    stem = registry.find(row["repo"], row["file"])
    sha_ok = False
    downloaded = False
    listing = None
    if stem:
        sha_ok = str(registry.load()[stem].get("sha256") or "") == row["sha256"]
    if not sha_ok:
        listing = hf.list_repo(hf.HfRef(row["repo"], row["file"]))
        file = hf.pick_file(listing.files, file=row["file"])
        if file.sha256 != row["sha256"]:
            raise AssertionError(f"Hugging Face lists sha256 {file.sha256} for {row['file']}, expected {row['sha256']}")
        stem = registry.stem_for(row["repo"], file.path)
        started = time.monotonic()
        entry = dl.download_blocking(dl.DownloadSpec(row["repo"], file.path, listing.commit, file.size, file.sha256,
                                                     stem), registry, progress=_progress(say, stem),
                                     should_stop=lambda: None)
        downloaded = True
        sha_ok = entry["sha256"] == row["sha256"]
        say(f"llama suite: downloaded {stem} in {time.monotonic() - started:.0f} s")
    if projector:
        have = (registry.load().get(stem) or {}).get("mmproj") or {}
        if str(have.get("sha256") or "") != row.get("mmproj_sha256"):
            repo = presets.projector_repo(row)  # ``mmproj_repo`` when the projector lives in a sibling repository
            if repo.casefold() != row["repo"].casefold() or listing is None:
                listing = hf.list_repo(hf.HfRef(repo))
            file = hf.pick_projector(listing.projectors, row.get("mmproj"))
            if file is None or file.sha256 != row.get("mmproj_sha256"):
                raise AssertionError(f"Hugging Face lists {file and file.sha256} for {repo}/{row.get('mmproj')}, "
                                     f"expected {row.get('mmproj_sha256')}")
            started = time.monotonic()
            entry = dl.download_blocking(dl.DownloadSpec(repo, file.path, listing.commit, file.size, file.sha256,
                                                         registry.projector_key(stem), "mmproj", stem), registry,
                                         progress=_progress(say, f"{stem} projector"), should_stop=lambda: None)
            downloaded = True
            sha_ok = sha_ok and entry["sha256"] == row["mmproj_sha256"]
            say(f"llama suite: downloaded {stem}'s vision projector in {time.monotonic() - started:.0f} s")
    return stem, sha_ok, downloaded


def llama_suite(*, emit: Optional[Any] = None, log: Optional[Any] = None) -> dict:
    """Download (or reuse), load, generate, unload; returns the GLOSSARION_LLAMA payload."""
    say = log or (lambda text: None)
    row = _preset(os.environ.get(PRESET_ENV, "").strip() or "Garbage")
    registry = dl.Registry()
    stem, sha_ok, downloaded = _ensure_model(row, registry, say)
    prefs = _DictPrefs({svc.SETTINGS_KEY: {"n_ctx": SUITE_CTX}, presets.PREF_KEY: [row]}, shared=_app_prefs())
    payload: dict = {"model": f"local/{stem}", "sha256_ok": sha_ok, "downloaded": downloaded}
    with _isolated_route():
        # never the GPU: its crash marker and fallback stay in this check's own Prefs, so the app would not learn of
        # a driver abort here (the NPU's markers are shared, `SHARED_PREF_KEYS`)
        service = svc.LocalEngineService(prefs=prefs, registry=registry, watch=False, recover_npu=False,
                                         gpu_backend="")
        service.start()
        try:
            ok, error = service.load_blocking(stem)
            if not ok:
                raise AssertionError(f"load failed: {error}")
            payload["limits"] = {"cpu_cores": service.thread_limit(), "threads": service.threads(),
                                 "gpu_layers": service.gpu_layer_limit(stem)}
            assert 1 <= payload["limits"]["threads"] <= payload["limits"]["cpu_cores"]
            assert payload["limits"]["gpu_layers"] is not None and payload["limits"]["gpu_layers"] > 1
            payload["load_s"] = service.log[-1][1] if service.log else None
            payload["backend"] = (service.last_load or {}).get("backend")
            payload["npu"] = npu_summary(service)
            started = time.monotonic()
            text, finish = _client_send(f"local/{stem}", [dict(m) for m in SUITE_MESSAGES], stream=False,
                                        max_tokens=SUITE_TOKENS)
            seconds = time.monotonic() - started
            usage = getattr(service.engine, "last_usage", {}) or {}
            tokens = int(usage.get("completion_tokens") or 0)
            payload.update({"tokens": tokens, "tok_s": round(tokens / seconds, 2) if seconds > 0 else None,
                            "text": text[:120], "finish": finish, "system_info": (eng.system_info() or "")[:200]})
            payload["parallel"] = parallel_generation_check(service, stem)
            assert payload["parallel"]["native_decode_overlap_seconds"] > 0.001
        finally:
            service.stop()
    payload["ok"] = bool(payload.get("text", "").strip()) and sha_ok
    if emit is not None:
        emit(MARKER_LLAMA, payload)
    if not payload["ok"]:
        raise AssertionError(f"llama suite failed: {payload}")
    return payload



def parallel_generation_check(service: svc.LocalEngineService, stem: str) -> dict:
    """Measure concurrent native decode calls in two independent on-device contexts."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    old = service.parallel_requests()
    service.save_parallel_requests(True)
    runs = []
    second = None
    decoded = [[], []]
    patched = []
    decode_lock = threading.Lock()
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            try:
                body = lambda text: {"messages": [{"role": "user", "content": text}],
                                     "max_tokens": 8, "temperature": 0.2}
                runs.append(service.chat(stem, body("Say hello in English."), lambda: False))
                second = workers.submit(service.chat, stem, body("Name one colour in English."), lambda: False)
                runs.append(second.result(timeout=180))
                extra = service._parallel.secondary
                assert extra is not None and extra.engine is not service.engine
                assert extra.engine.loaded and service.engine.loaded
                assert len(service._parallel.active) == 2
                # Time the actual native decode calls. No barrier or sleep is inserted:
                # queued requests alone must not count as concurrent inference.
                for index, engine in enumerate((service.engine, extra.engine)):
                    context = getattr(getattr(engine, "llm", None), "_ctx", None)
                    if context is None:  # host FakeEngine tests have no native context
                        continue
                    original = context.decode
                    def measured(batch, original=original, index=index):
                        began = time.perf_counter()
                        try:
                            return original(batch)
                        finally:
                            ended = time.perf_counter()
                            with decode_lock:
                                decoded[index].append((began, ended, threading.get_ident()))
                    context.decode = measured
                    patched.append((context, original))
                def finish(run):
                    text = "".join(run.deltas)
                    return {"text": text[:120], "tokens": run.usage.get("completion_tokens", 0)}
                futures = [workers.submit(finish, run) for run in runs]
                results = [future.result(timeout=180) for future in futures]
                assert all(result["text"].strip() and result["tokens"] > 0 for result in results)
            finally:
                service.stop_generation()
                for run in runs:
                    run.close()
                if second is not None and len(runs) < 2:
                    def close_late(future):
                        if not future.cancelled() and future.exception() is None:
                            future.result().close()
                    second.add_done_callback(close_late)
        assert not service._parallel.active and not extra.engine.loaded
        overlap = sum(max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
                      for a in decoded[0] for b in decoded[1])
        return {"overlapping_requests": 2, "independent_contexts": True,
                "extra_context_unloaded": True, "answers": results,
                "native_decode_overlap_seconds": overlap,
                "decode_calls_per_context": [len(calls) for calls in decoded],
                "generation_threads": len({row[2] for calls in decoded for row in calls})}
    finally:
        for context, original in patched:
            context.decode = original
        service.save_parallel_requests(old)


def npu_backend_check() -> dict:
    """The NPU backend as this build has it, without registering anything: whether the wheel has the NPU
    functions and ships the backend (``npu_backend_shipped``), whether this platform could use it, and which NPU
    backends ggml has registered ("registered"; one registered before the app started the NPU is an error). A
    platform without an NPU backend (``engine.NPU_BACKENDS``: Flet Mini today) answers without touching the wheel."""
    if not eng.npu_platform():
        return {"functions": False, "shipped": None, "platform": False, "device_index": False,
                "reason": eng.npu_unavailable_reason()}
    ext = importlib.import_module("llama_cpp._ctypes_extensions")
    shipped = getattr(ext, "npu_backend_shipped", None)
    try:
        carried = bool(shipped()) if shipped is not None else None
    except Exception as exc:
        carried = f"{type(exc).__name__}: {exc}"
    functions = all(getattr(ext, name, None) is not None
                    for name in ("npu_backend_shipped", "npu_precheck", "npu_skeleton_source", "register_npu_backend"))
    out = {"functions": functions, "shipped": carried, "platform": eng.npu_platform(),
           "device_index": getattr(ext, "device_index", None) is not None}
    name = getattr(ext, "npu_backend_name", None)
    if name is not None:
        try:
            out["backend"] = name()
        except Exception as exc:
            out["backend"] = f"{type(exc).__name__}: {exc}"
    precheck = getattr(ext, "npu_precheck", None)
    if precheck is not None:
        # stage 1 itself: cheap, registers nothing; on an iPhone simulator it stops at "device", before the framework
        try:
            raw = precheck()
            out["precheck"] = {"backend": raw.get("backend"), "error": raw.get("error"),
                               "steps": [dict(s) for s in raw.get("steps") or [] if isinstance(s, dict)]} \
                if isinstance(raw, dict) else {"error": f"unexpected answer {type(raw).__name__}", "steps": []}
        except Exception as exc:
            out["precheck"] = {"error": f"{type(exc).__name__}: {exc}", "steps": []}
    # nothing registers an NPU backend before register_npu_backend has loaded it (NPU_STATE): not the import, not
    # ggml's registry start (ane-backend.patch 1.), not this check
    requested = bool(getattr(ext, "NPU_STATE", {}))
    out["registered"] = [n for n in (eng.NPU_BACKEND, eng.ANE_BACKEND) if _registered(ext, n)]
    out["requested"] = requested
    if out["registered"] and not requested:
        raise AssertionError(f"NPU backend {out['registered']} registered although the app never started the NPU")
    return out


def npu_summary(service: Any) -> dict:
    """What the diagnostics and the llama suite report about the NPU (no native call)."""
    failure = service.npu_failure()
    fallbacks = {stem: fb["reason"] for stem in service._npu_fallbacks() if (fb := service.npu_fallback(stem))}
    # the NPU + GPU options a model runs on the NPU alone instead of, per run mode ("npu_gpu", "npu_gpu_tensor")
    splits = {mode: {stem: fb["reason"] for stem in service._split_fallbacks(split)
                     if (fb := service.split_fallback(stem, split))}
              for mode, split in svc.RUN_MODE_SPLITS.items()}
    source = service.npu_source() or {}
    spec = service.npu_skeleton()
    return {"offered": service.npu_offered(), "failure": list(failure) if failure else None,
            "state": service.npu_state(), "run_mode": service.run_mode(), "power": service.npu_power(),
            "last_load": service.last_load, "fallbacks": fallbacks, "split_fallbacks": splits, "hung": service.npu_hung,
            "seconds": service.npu_seconds(), "release": source.get("release"),
            "files": {spec["name"]: service.npu_files_ready(refresh=True)} if spec else {},
            "download_error": service.npu_download_error, "backend": service.npu_backend(),
            "copies": len(service.npu_copies()), "copies_bytes": service.npu_copies_bytes()}


def _ane_head_line(service: Any, state: dict) -> str:
    """"Apple Neural Engine (h15) · check 0.1 s · start 1.4 s (test program from the iOS cache)"."""
    parts = [eng.npu_label(state)]
    seconds = service.npu_seconds()
    for key, label in (("check", "check"), ("start", "start")):
        parts.append(f"{label} {seconds[key]:.1f} s" if key in seconds else f"{label}: not run")
    compile_step = next((s for s in state.get("steps") or [] if s.get("name") == "compile"), None)
    text = " · ".join(parts)
    if compile_step and compile_step.get("ok"):
        detail = str(compile_step.get("detail") or "")
        text += " (test program from the iOS cache)" if "cache" in detail else " (test program compiled)"
    return text


def _npu_stage_lines(service: Any) -> list:
    """How long the two NPU stages took, the skeleton release and whether the phone's file is on disk, and the
    last download error (only what is known)."""
    summary = npu_summary(service)
    seconds = summary["seconds"]
    lines = []
    if seconds:
        lines.append(" · ".join(f"{label}: {seconds[key]:.1f} s" if key in seconds else f"{label}: not run"
                                for key, label in (("check", "Stage 1 (check)"), ("start", "Stage 2 (start)"))))
    if summary["release"]:
        files = ", ".join(f"{name} {'on the phone' if present else 'not downloaded'}"
                          for name, present in summary["files"].items())
        lines.append(f"NPU files: llama.cpp {summary['release']}" + (f" · {files}" if files else ""))
    if summary["download_error"]:
        lines.append(f"Last download error: {summary['download_error']}")
    return lines


#: the timed modes in their order: the "Run on" modes but Auto, then the timing-only ones (NPU + CPU with a layer split;
#: NPU reads, CPU writes); the tensor split last (it aborted the app while the model loaded on the first phone)
SPEED_MODES = ("npu", "npu_gpu", "cpu_gpu", "gpu", "cpu", "npu_cpu", "handoff", "npu_gpu_tensor")
SPEED_LABELS = {**{mode: svc.RUN_MODE_LABELS[mode] for mode in svc.RUN_MODES if mode != "auto"},
                "npu_cpu": "NPU + CPU, layer split", "handoff": "NPU + CPU, NPU reads, CPU writes"}
#: what each mode runs on when nothing falls back (``LocalEngineService._engine_backend``)
SPEED_BACKENDS = {"npu": "NPU", "npu_gpu": "NPU + GPU", "npu_gpu_tensor": "NPU + GPU", "cpu_gpu": "GPU", "gpu": "GPU",
                  "cpu": "CPU", "npu_cpu": "NPU", "handoff": "NPU + CPU"}
#: the stored format of ``svc.SPEED_KEY``; an entry without it (the five-way timing) is read with ``SPEED_RENAMES``
#: (its "gpu" was the GPU layers setting: CPU + GPU)
SPEED_FORMAT = 2
SPEED_RENAMES = {"gpu": "cpu_gpu", "layer": "npu_gpu", "tensor": "npu_gpu_tensor"}
_NPU_SPEED_MODES = ("npu", "npu_gpu", "npu_gpu_tensor", "npu_cpu", "handoff")
_GPU_SPEED_MODES = ("npu_gpu", "npu_gpu_tensor", "cpu_gpu", "gpu")
SPEED_CRASHED = "crashed last time"
SPEED_CRASHED_SKIPPED = "crashed last time, skipped (time again to try it)"
SPEED_STOPPED = "stopped"
SPEED_RUNNING = "the timing is already running"
_SPEED_LOCK = threading.Lock()  # one timing at a time in this process (its crash marker is the app's)


def speed_modes(service: Any) -> tuple:
    """The modes the timing lists here, in ``SPEED_MODES`` order: the NPU ones where the NPU is offered, the GPU ones
    where the build has a GPU backend (both for the NPU + GPU ones), CPU only everywhere; nothing else, not even as a
    "not available" line. The Apple Neural Engine (iOS) times NPU only: the splits and the hand-off are Hexagon loads."""
    npu, gpu = bool(service.npu_offered()), bool(service.gpu_backend)
    ane = npu and bool(getattr(service, "npu_is_ane", lambda: False)())
    return tuple(mode for mode in SPEED_MODES
                 if (npu or mode not in _NPU_SPEED_MODES) and (gpu or mode not in _GPU_SPEED_MODES)
                 and not (ane and mode in _NPU_SPEED_MODES and mode != "npu"))


def _renamed(raw: Any) -> Any:
    """A stored timing in this format: an older entry's mode names renamed (``SPEED_RENAMES``) in its results, its
    running mode, its crashed modes and their notes."""
    if not isinstance(raw, dict) or raw.get("format") == SPEED_FORMAT:
        return raw

    def name(mode: Any) -> Any:
        return SPEED_RENAMES.get(mode, mode)

    out = dict(raw)
    if isinstance(raw.get("modes"), dict):
        out["modes"] = {name(mode): result for mode, result in raw["modes"].items()}
    if raw.get("running"):
        out["running"] = name(raw["running"])
    out["crashed"] = [name(mode) for mode in list(raw.get("crashed") or [])]
    out["notes"] = {name(mode): note for mode, note in dict(raw.get("notes") or {}).items()}
    return out


def saved_speeds(service: Any) -> Optional[dict]:
    """The last timing's results as stored (``svc.SPEED_KEY``, older entries renamed), with the mode the app died in as
    ``{"crashed": ...}``; None before any timing. Prefs only."""
    raw = _renamed(service._pref(svc.SPEED_KEY))
    if not isinstance(raw, dict) or not isinstance(raw.get("modes"), dict):
        return None
    modes = {mode: dict(result) for mode, result in raw["modes"].items() if mode in SPEED_MODES and
             isinstance(result, dict)}
    running = raw.get("running")
    if running in SPEED_MODES and not _SPEED_LOCK.locked():
        modes[running] = {"crashed": _crashed(SPEED_CRASHED, eng.abort_reason(raw))}
    return {mode: modes[mode] for mode in SPEED_MODES if mode in modes}


def _crashed(text: str, native: Optional[str]) -> str:
    """A crashed mode's text, ending with the native abort message of the run that died in it when there is one."""
    return f"{text}: {native}" if native else text


def _speed_result(service: Any, ran: str, usage: dict, timing: dict, seconds: float) -> dict:
    """One mode's numbers: prompt tokens per second (the prompt's evaluation up to the first output token) and
    generation tokens per second (from the first output token to the last); NPU reads, CPU writes adds its hand-off
    (seconds and MB of the copied state)."""
    prompt, prompt_s = int(timing.get("prompt_tokens") or 0), float(timing.get("prompt_s") or 0.0)
    count = int(usage.get("completion_tokens") or timing.get("tokens") or 0)
    gen_s = float(timing.get("gen_s") or 0.0)
    result = {"backend": ran, "device": getattr(service.engine, "device", None), "prompt_tokens": prompt,
              "prompt_tok_s": round(prompt / prompt_s, 2) if prompt and prompt_s > 0 else None, "tokens": count,
              "gen_tok_s": round((count - 1) / gen_s, 2) if count > 1 and gen_s > 0 else None,
              "seconds": round(seconds, 2), "tok_s": round(count / seconds, 2), "load_s": service._load_seconds,
              "layers": int(getattr(service, "_loaded_gpu_layers", 0) or 0), "layer_limit": _layer_limit(service)}
    if "handoff_s" in timing:
        result.update(handoff_s=round(float(timing["handoff_s"]), 3),
                      handoff_mb=round(int(timing.get("handoff_bytes") or 0) / 1e6, 1))
    return result


def _layer_limit(service: Any) -> Optional[int]:
    """The loaded model's transformer blocks plus its output layer (``gpu_layer_limit``), None when unknown."""
    try:
        return service.gpu_layer_limit(service.loaded_stem) if service.loaded_stem else None
    except Exception:
        return None


def _speed_skip(service: Any, stem: str, mode: str) -> Optional[str]:
    """Why ``mode`` is not timed for ``stem`` now, None when it runs: the NPU or the GPU not here; a model the NPU
    dropped (every NPU mode but NPU only, which falls back as it would in use) or the GPU dropped (the NPU + GPU ones);
    GPU layers 0 (CPU + GPU); an unknown layer count (NPU + CPU, layer split); too little memory for two copies (NPU
    reads, CPU writes)."""
    if mode in _NPU_SPEED_MODES and not service.npu_offered():
        failure = service.npu_failure() or ("check", "not available")
        return f"NPU not available ({failure[0]}: {failure[1]})"
    if mode in _GPU_SPEED_MODES and not service.gpu_backend:
        return "this build has no GPU backend"
    if mode in _NPU_SPEED_MODES and mode != "npu":
        fallback = service.npu_fallback(stem)
        if fallback:
            return f"NPU unavailable for {stem}: {fallback['reason']}"
    if mode in svc.RUN_MODE_SPLITS and not service._gpu_free(stem, service._split_gpu_layers(stem)):
        fallback = service.gpu_fallback() or {"reason": "unknown reason"}
        return f"GPU unavailable for {stem}: {fallback['reason']}"
    if mode == "cpu_gpu" and service.gpu_layers(stem) == 0:
        return "GPU layers is 0"
    if mode == "npu_cpu" and service.npu_cpu_layers(stem) is None:
        return "layer count unknown"
    if mode == "handoff":
        verdict, message = service.ram_check(stem, handoff=True)
        if verdict == "refuse":
            return message
    return None


def npu_speed_check(service: Any, stem: str, *, backends: Optional[tuple] = None, tokens: int = SUITE_TOKENS,
                    should_stop: Optional[Any] = None, progress: Optional[Any] = None) -> dict:
    """The llama suite's prompt (``SUITE_MESSAGES``, at most ``tokens`` tokens) timed in each mode in turn
    (``backends``, default ``speed_modes``), through the service (``run_override``: NPU only, CPU + GPU, GPU only and
    CPU only load as they would in use, with their markers and fallbacks; the NPU + GPU modes, NPU + CPU and NPU reads,
    CPU writes load exactly as asked and never fall back): ``{mode: {"backend", "prompt_tok_s", "gen_tok_s", ...}}``,
    or ``{"skipped": why}`` / ``{"error": why}``; a mode llama.cpp refuses gets its reason and the next one still runs.
    Each mode is marked on disk (``svc.SPEED_KEY`` ``running``) from before its load until its model is freed: when the
    app dies in it, it joins ``crashed`` and every later timing reports it "crashed last time" and skips it until a
    timing has done so and ended without dying; the one after that tries it again (no automatic retry: each crash is
    reported before that mode runs again). The results are stored there too (``SPEED_FORMAT``, with what Auto runs as),
    over the last timing's of the same model (a mode this one did not reach keeps its earlier result).
    ``should_stop()`` ends the timing at the next stop check (a load is native and runs to its end first);
    ``progress(text)`` follows it. The model is unloaded before (outside any mode's marker) and after each mode: its
    next request loads it as usual. Refused while a job runs."""
    if service.job_active():
        return {"error": "a job is running: try again when it is done"}
    if not _SPEED_LOCK.acquire(blocking=False):
        return {"error": SPEED_RUNNING}
    stop = should_stop or (lambda: False)
    say = progress or (lambda text: None)
    modes = tuple(backends) if backends is not None else speed_modes(service)
    saved = _renamed(service._pref(svc.SPEED_KEY))
    saved = saved if isinstance(saved, dict) else {}
    # the modes the app died in and that no timing has reported since (the last one: ``running``)
    pending = {m for m in list(saved.get("crashed") or []) + [saved.get("running")] if m in SPEED_MODES}
    # the native abort message of each pending mode: the one the last run died in gets its note when that run wrote it
    notes = {m: str(n) for m, n in dict(saved.get("notes") or {}).items() if m in pending and n}
    native = eng.abort_reason(saved) if saved.get("running") in pending else None
    if native:
        notes[saved["running"]] = native
    reported: set = set()
    kept = saved.get("modes") if saved.get("stem") == stem and isinstance(saved.get("modes"), dict) else {}
    entry = {"format": SPEED_FORMAT, "version": service.app_version, "stem": stem, "at": int(time.time()),
             "run": eng.RUN_ID, "running": None, "crashed": sorted(pending), "notes": notes,
             "auto": service.auto_mode(),
             "modes": {m: dict(r) for m, r in kept.items() if m in SPEED_MODES and isinstance(r, dict)}}
    results: dict = {}
    previous = service.run_override
    try:
        service.unload()  # the model loaded before the timing is freed outside any mode's marker
        for index, mode in enumerate(modes, 1):
            if stop():
                results[mode] = {"skipped": SPEED_STOPPED}
                continue
            if mode in pending:
                results[mode] = {"crashed": _crashed(SPEED_CRASHED, notes.get(mode)),
                                 "skipped": _crashed(SPEED_CRASHED_SKIPPED, notes.get(mode))}
                reported.add(mode)
                continue
            skipped = _speed_skip(service, stem, mode)
            if skipped:
                results[mode] = {"skipped": skipped}
                continue
            say(speed_progress_text(stem, mode, index, len(modes), results))
            if stop():
                results[mode] = {"skipped": SPEED_STOPPED}
                continue
            _store_speeds(service, entry, results, mode)  # on disk before any native call of this mode
            try:
                results[mode] = _time_mode(service, stem, mode, tokens, stop)
            finally:
                service.run_override = previous
                service.unload()  # this mode's model is freed under its own marker
                _store_speeds(service, entry, results, None)
    finally:
        service.run_override = previous
        try:
            service.unload()
        finally:
            entry["crashed"] = sorted(pending - reported)  # this timing ended: what it reported runs again next time
            entry["notes"] = {m: n for m, n in notes.items() if m in entry["crashed"]}
            _store_speeds(service, entry, results, None)
            _SPEED_LOCK.release()
    return results


def _store_speeds(service: Any, entry: dict, results: dict, running: Optional[str]) -> None:
    """Write the timing's state to `svc.SPEED_KEY` on disk now: `running` (the mode under way, else None), the
    crashed modes not reported yet, and the results so far over the earlier ones of the same model (a mode stopped
    this time keeps its earlier result; a copy: Prefs keep what they were given)."""
    modes = {m: dict(r) for m, r in entry["modes"].items()}
    for mode, result in results.items():
        if result.get("skipped") != SPEED_STOPPED or mode not in modes:
            modes[mode] = dict(result)
    service._set_pref(svc.SPEED_KEY, {**entry, "running": running, "modes": modes}, durable=True)


def _time_mode(service: Any, stem: str, mode: str, tokens: int, stop: Any) -> dict:
    """Load ``stem`` in ``mode`` (``run_override``) and time one answer to the suite prompt."""
    service.run_override = mode
    ok, error = service.load_blocking(stem)
    if not ok:
        return {"error": error or "the model did not load"}
    if stop():
        return {"skipped": SPEED_STOPPED}
    ran = service._engine_backend() or "CPU"
    started = time.monotonic()
    try:
        run = service.chat(stem, {"messages": [dict(m) for m in SUITE_MESSAGES], "max_tokens": int(tokens),
                                  "temperature": 0.2}, lambda: bool(stop()))
        with run:
            "".join(run.deltas)
            usage = run.usage or {}
    except Exception as exc:
        if stop():
            return {"skipped": SPEED_STOPPED}
        return {"backend": ran, "error": f"{type(exc).__name__}: {exc}"}
    if stop():
        return {"skipped": SPEED_STOPPED}
    seconds = max(time.monotonic() - started, 1e-6)
    ran = service._engine_backend() or ran  # an NPU answer that failed was answered elsewhere
    return _speed_result(service, ran, usage, dict(getattr(service.engine, "last_timing", {}) or {}), seconds)


def speed_progress_text(stem: str, mode: str, index: int, total: int, results: dict) -> str:
    """The card while the timing runs: what runs now, then the modes done so far."""
    lines = [f"Timing local/{stem}: {SPEED_LABELS.get(mode, mode)} ({index} of {total})…"]
    lines.extend(speed_lines(results))
    return "\n".join(lines)


def _rate(value: Any) -> str:
    return f"{float(value):.1f} tok/s" if isinstance(value, (int, float)) else "?"


def _speed_text(result: Optional[dict], mode: Optional[str] = None) -> str:
    if not result:
        return "not run"
    if "tok_s" in result:
        ran = result.get("backend")
        prompt = f"prompt {_rate(result.get('prompt_tok_s'))}"
        if "handoff_s" in result:
            prompt += f" (hand-off {float(result['handoff_s']):.2f} s, {float(result.get('handoff_mb') or 0):.1f} MB)"
        text = f"{prompt} · generation {_rate(result.get('gen_tok_s'))}"
        text += f" (ran on {ran})" if ran and ran != SPEED_BACKENDS.get(mode or "") else ""
        return text + _partial_text(result, mode)
    if result.get("skipped"):
        return str(result["skipped"])
    if result.get("crashed"):
        return str(result["crashed"])
    return str(result.get("error") or "not run")


def _partial_text(result: dict, mode: Optional[str] = None) -> str:
    """Where the layers ran: " (8 of 33 layers on the GPU, the rest on the CPU)" when the NPU or the GPU ran some of
    them (the GPU layers setting, NPU + CPU), " (all 33 layers on the GPU)" when the GPU ran all of them (-1, or the
    model's whole count), " (layers split 1:1)" / " (every layer split 1:1)" for the NPU + GPU modes; nothing for the
    NPU alone with every layer, or the CPU."""
    ran, layers, limit = result.get("backend"), result.get("layers"), result.get("layer_limit")
    if ran == "NPU + GPU" and mode in svc.RUN_MODE_SPLITS:
        return " (layers split 1:1)" if mode == "npu_gpu" else " (every layer split 1:1)"
    if ran not in ("NPU", "GPU") or not isinstance(layers, int) or layers == 0:
        return ""
    known = isinstance(limit, int) and limit > 0
    if layers < 0 or (known and layers >= limit):
        if ran != "GPU":
            return ""
        return f" (all {limit} layers on the GPU)" if known else " (all layers on the GPU)"
    if known:
        return f" ({layers} of {limit} layers on the {ran}, the rest on the CPU)"
    return f" ({layers} layers on the {ran})"


def _fastest(speeds: dict) -> Optional[str]:
    """"  Fastest: prompt <label> · generation <label>" over the modes with numbers that ran on their own device (two
    or more of them; a mode that fell back, "ran on CPU", is left out)."""
    timed = {mode: result for mode, result in speeds.items() if mode in SPEED_MODES and isinstance(result, dict)
             and "tok_s" in result and result.get("backend", SPEED_BACKENDS[mode]) == SPEED_BACKENDS[mode]}
    if len(timed) < 2:
        return None
    parts = []
    for key, name in (("prompt_tok_s", "prompt"), ("gen_tok_s", "generation")):
        rated = [(float(r[key]), m) for m, r in timed.items() if isinstance(r.get(key), (int, float))]
        if rated:
            parts.append(f"{name} {SPEED_LABELS[max(rated, key=lambda pair: pair[0])[1]]}")
    return f"  Fastest: {' · '.join(parts)}" if parts else None


def speed_lines(speeds: dict, auto: Optional[str] = None) -> list:
    """One line per timed mode, in ``SPEED_MODES`` order: first what Auto runs as (``auto``: "npu" / "cpu", when
    known), last the fastest modes."""
    lines = [f"  Auto runs as: {svc.RUN_MODE_LABELS[auto]}"] if auto in ("npu", "cpu") else []
    lines.extend(f"  {SPEED_LABELS[mode]}: {_speed_text(speeds.get(mode), mode)}" for mode in SPEED_MODES
                 if mode in speeds)
    fastest = _fastest(speeds)
    return lines + ([fastest] if fastest else [])


def _abort_line() -> Optional[str]:
    """"Last native abort (2026-11-19 14:02): ggml-backend-meta.cpp:635: …" of the note, None without one."""
    note = eng.abort_note()
    if not note:
        return None
    return f"Last native abort ({time.strftime('%Y-%m-%d %H:%M', time.localtime(note['at']))}): {note['message']}"


def _run_on_line(service: Any, power: bool = False) -> Optional[str]:
    """"Run on: Auto (NPU only)" / "Run on: CPU + GPU (Auto: NPU only)" where the phone has the dropdown; ``power``
    adds the NPU power mode."""
    if not service.run_mode_options():
        return None
    shown = service.run_mode_shown()
    text = service.run_mode_label(shown) if shown == "auto" else \
        f"{svc.RUN_MODE_LABELS[shown]} (Auto: {svc.RUN_MODE_LABELS[service.auto_mode()]})"
    line = f"Run on: {text}"
    if power:
        line += f" · power mode: {service.npu_power()}" + (" (applies after a restart)" if service.npu_power_pending()
                                                            else "")
    return line


def _speed_block(service: Any, speeds: Optional[dict]) -> list:
    """The timing's lines: the given results, else the stored ones ("last timing"); nothing before any timing."""
    stored = speeds is None
    auto = None
    if stored:
        raw = service._pref(svc.SPEED_KEY)
        auto = raw.get("auto") if isinstance(raw, dict) else None
        speeds = saved_speeds(service)
    else:
        auto = service.auto_mode()
    if not speeds:
        return []
    if "error" in speeds and not any(k in speeds for k in SPEED_MODES):
        return [f"Speed ({SUITE_TOKENS} tokens): {speeds['error']}"]
    return [f"Speed ({SUITE_TOKENS} tokens{', last timing' if stored else ''}):"] + speed_lines(speeds, auto)


def _ane_copies_lines(service: Any) -> list:
    """"NPU copies: 2 models, about 3.4 GB of phone storage (estimate)" while the ledger has some, else []."""
    count = len(service.npu_copies())
    if not count:
        return []
    return [f"NPU copies: {count} model{'s' if count != 1 else ''}, about "
            f"{service.npu_copies_bytes() / 1e9:.1f} GB of phone storage (estimate)"]


def npu_lines(service: Any, speeds: Optional[dict] = None, *, soc: Optional[str] = None) -> list:
    """The NPU block of Logs & diagnostics › device checks (selectable text: copy it from there). Without the NPU:
    "NPU: not available (step: reason)", the stage lines where the build could have it, "Run on" and the timing where
    the phone has a GPU, and the last native abort."""
    if service is None:
        return ["NPU: not available (engine: the on-device engine is not running)"]
    failure = service.npu_failure()
    ane = service.npu_is_ane()
    if failure is not None:
        hang = service.npu_hang_note() if getattr(service, "npu_hung", False) else None
        extra = _npu_stage_lines(service) if service.npu_possible() else []
        aborted = _abort_line() if service.npu_possible() else None
        run_on = _run_on_line(service)
        # iOS: the copies made while the NPU worked stay on the phone
        copies = _ane_copies_lines(service) if ane else []
        return [f"NPU: not available ({failure[0]}: {failure[1]})"] + ([hang] if hang else []) + extra + copies \
            + ([run_on] if run_on else []) + (_speed_block(service, speeds) if run_on else []) \
            + ([aborted] if aborted else [])
    state = service.npu_state() or {}
    soc = eng.soc_label() if soc is None else soc
    lines = ["NPU: available"]
    if soc:
        lines.append(f"SoC: {soc}")
    if ane:
        lines.append(_ane_head_line(service, state))
        lines.extend(_ane_copies_lines(service))
    else:
        lines.extend(_npu_stage_lines(service))
    for step in state.get("steps") or []:
        detail = str(step.get("detail") or "")
        lines.append(f"{'✓' if step.get('ok') else '✕'} {step.get('name')}" + (f": {detail}" if detail else ""))
    if ane:
        # the Apple Neural Engine has no arch and no power mode
        run_on = _run_on_line(service)
        if run_on:
            lines.append(run_on)
    else:
        lines.append(f"Arch: v{state.get('arch')}")
        lines.append(f"Device: {state.get('device') or '?'}")
        lines.append(_run_on_line(service, power=True) or f"Power mode: {service.npu_power()}")
    last = service.last_load
    if last:
        lines.append(f"Last load: {last['stem']} on {last['backend']} ({last['device']}) in {last['seconds']:.1f} s")
    else:
        lines.append("Last load: none since the app started")
    lines.extend(_speed_block(service, speeds))
    summary = npu_summary(service)
    fallbacks = summary["fallbacks"]
    if fallbacks:
        lines.extend(f"Fallback: {stem}: {reason}" for stem, reason in sorted(fallbacks.items()))
    else:
        lines.append("Fallback: none")
    # the NPU + GPU options a model runs on the NPU alone instead of (one record per option)
    for mode, dropped in summary["split_fallbacks"].items():
        lines.extend(f"{svc.RUN_MODE_LABELS[mode]} dropped: {stem}: {reason}" for stem, reason in sorted(dropped.items()))
    if service.npu_hung:
        lines.append(service.npu_hang_note() or "")
    aborted = _abort_line()
    if aborted:
        lines.append(aborted)
    hex_lines = eng.hex_log_lines()
    label = "ggml-ane log" if ane else "ggml-hex log"
    lines.append(f"{label}:" if hex_lines else f"{label}: none captured")
    lines.extend(f"  {line}" for line in hex_lines)
    return lines


def sample_image_png(size: int = 96) -> bytes:
    """A tiny test picture: a red disc on white (what the vision check asks the model to describe)."""
    import io

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (size, size), (255, 255, 255))
    margin = size // 6
    ImageDraw.Draw(image).ellipse((margin, margin, size - margin, size - margin), fill=(220, 20, 20))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _client_send_image(model: str, png: bytes, *, max_tokens: int) -> tuple:
    """``UnifiedClient.send_image``: the shared path of the chat's Vision mode and the image jobs."""
    import base64

    import unified_api_client as uac

    previous = os.environ.get("ENABLE_STREAMING")
    os.environ["ENABLE_STREAMING"] = "0"
    try:
        client = uac.UnifiedClient(api_key="", model=model)
        result = client.send_image([{"role": "system", "content": "You describe pictures briefly."},
                                    {"role": "user", "content": "What shape and colour is in this picture? "
                                                                "Answer in a few words."}],
                                   base64.b64encode(png).decode("ascii"), temperature=0.2, max_tokens=max_tokens)
    finally:
        if previous is None:
            os.environ.pop("ENABLE_STREAMING", None)
        else:
            os.environ["ENABLE_STREAMING"] = previous
    content = result[0] if isinstance(result, tuple) else getattr(result, "content", result)
    finish = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    return str(content or ""), finish


def llama_vision_suite(*, emit: Optional[Any] = None, log: Optional[Any] = None) -> dict:
    """The smallest vision preset (``GLOSSARION_LLAMA_SUITE_PRESET``, default Garbage: uncensored Qwen3.5 0.8B and
    its f16 projector from the sibling ``mmproj_repo``): download (or reuse) the model and its projector, load it, describe a tiny test picture
    through ``UnifiedClient.send_image`` -> ``local/`` -> libmtmd, unload; the GLOSSARION_LLAMA_VISION
    payload. Passes on a non-empty description with verified files (``red`` says whether it saw red)."""
    say = log or (lambda text: None)
    row = _preset(os.environ.get(PRESET_ENV, "").strip() or "Garbage")
    if not row.get("mmproj"):
        raise AssertionError(f"preset {row['name']} has no vision projector")
    available, reason = eng.vision_status()
    if not available:
        raise AssertionError(reason or eng.NO_MTMD)
    registry = dl.Registry()
    stem, sha_ok, downloaded = _ensure_model(row, registry, say, projector=True)
    prefs = _DictPrefs({svc.SETTINGS_KEY: {"n_ctx": SUITE_CTX}, presets.PREF_KEY: [row]}, shared=_app_prefs())
    payload: dict = {"model": f"local/{stem}", "sha256_ok": sha_ok, "downloaded": downloaded,
                     "projector": row.get("mmproj")}
    png = sample_image_png()
    with _isolated_route():
        # never the GPU: its crash marker and fallback stay in this check's own Prefs, so the app would not learn of
        # a driver abort here (the NPU's markers are shared, `SHARED_PREF_KEYS`)
        service = svc.LocalEngineService(prefs=prefs, registry=registry, watch=False, recover_npu=False,
                                         gpu_backend="")
        service.start()
        try:
            if not service.is_vision(stem):
                raise AssertionError(f"local/{stem} has no projector after the download")
            ok, error = service.load_blocking(stem)
            if not ok:
                raise AssertionError(f"load failed: {error}")
            started = time.monotonic()
            text, finish = _client_send_image(f"local/{stem}", png, max_tokens=SUITE_TOKENS)
            seconds = time.monotonic() - started
            usage = getattr(service.engine, "last_usage", {}) or {}
            payload.update({"image_px": 96, "seconds": round(seconds, 1), "text": text[:160], "finish": finish,
                            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            "tokens": int(usage.get("completion_tokens") or 0),
                            "projector_loaded": bool(getattr(service.engine, "vision_loaded", False)),
                            "red": "red" in text.lower()})
        finally:
            service.stop()
    payload["ok"] = bool(payload.get("text", "").strip()) and sha_ok and bool(payload.get("projector_loaded"))
    if emit is not None:
        emit(MARKER_LLAMA_VISION, payload)
    if not payload["ok"]:
        raise AssertionError(f"llama vision check failed: {payload}")
    return payload
