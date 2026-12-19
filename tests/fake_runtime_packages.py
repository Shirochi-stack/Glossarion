"""A stand-in for runtime_packages in the PySide6 Packages tab and manga download screen tests.

It uses runtime_packages' own catalog, texts and data classes (PackageStatus, InstallPlan, InstallProgress,
InstallResult, Wheel), so the widgets see what the real module returns; only the state lives in memory and the
"downloads" are a few progress reports. Every call records the thread it ran on. :class:`FakeModels` stands in for
the ``manga_models`` registry the manga download screen lists and downloads the local models with."""
import os
import threading
import types

import runtime_packages as rp
import verified_download

MB = 1024 * 1024
MODELS_ROOT = r"C:\Users\you\AppData\Local\Glossarion\models"


class FakeModels:
    """``manga_models``: two required models (detector + inpainter; ``cloud`` settings need none), downloads that
    report half the file, wait on ``gate``, then finish, fail (``fail``) or stop (the cancel event)."""

    def __init__(self):
        self.installed = set()
        self.fail = ""
        self.downloads = []
        self.gate = threading.Event()
        self.gate.set()
        self.in_download = threading.Event()
        self.specs = [
            types.SimpleNamespace(key="rtdetr_v4_s_int8", title="RT-DETR v4-S INT8",
                                  description="Small quantized bubble/text detector.", size=11 * MB,
                                  cache_env="BUBBLE_CACHE_DIR"),
            types.SimpleNamespace(key="aot_onnx", title="AOT ONNX", description="Fast, light inpainting model.",
                                  size=22 * MB, cache_env="MODEL_CACHE_DIR"),
        ]

    def required_models(self, config):
        return [] if config.get("cloud") else list(self.specs)

    def is_installed(self, spec):
        return spec.key in self.installed

    def cache_dir(self, env):
        return os.path.join(MODELS_ROOT, env)

    def download(self, key, progress=None, cancel=None):
        spec = next(s for s in self.specs if s.key == key)
        self.downloads.append((key, threading.get_ident()))
        self.in_download.set()
        if progress is not None:
            progress(verified_download.DownloadProgress(key, spec.size // 2, spec.size))
        self.gate.wait(5)
        if cancel is not None and cancel.is_set():
            raise verified_download.DownloadCancelled(f"{spec.title}: download cancelled")
        if self.fail:
            raise verified_download.ModelDownloadError(self.fail)
        self.installed.add(key)
        return os.path.join(self.cache_dir(spec.cache_env), key)

MANGA_WHEELS = [
    rp.Wheel("onnxruntime", "1.22.1", "onnxruntime-1.22.1-cp312-cp312-win_amd64.whl",
             "https://files.example/onnxruntime.whl", "a" * 64, 13_100_000),
    rp.Wheel("opencv-python-headless", "4.12.0.88", "opencv_python_headless-4.12.0.88-cp37-abi3-win_amd64.whl",
             "https://files.example/opencv.whl", "b" * 64, 39_500_000),
    rp.Wheel("rapidocr-onnxruntime", "1.4.4", "rapidocr_onnxruntime-1.4.4-py3-none-any.whl",
             "https://files.example/rapidocr.whl", "c" * 64, 14_900_000),
]
PYTORCH_WHEELS = [rp.Wheel("torch", "2.13.0+cpu", "torch-2.13.0+cpu-cp312-cp312-win_amd64.whl",
                           "https://files.example/torch.whl", "d" * 64, 120_000_000)]
FOLDER = r"C:\Users\you\AppData\Local\Glossarion\packages\cp312-win_amd64"


class FakeBackend:
    GROUPS = rp.GROUPS
    GROUP_TITLES = rp.GROUP_TITLES
    RESTART_NOTE = rp.RESTART_NOTE
    PackageError = rp.PackageError
    PackageCancelled = rp.PackageCancelled
    get_package = staticmethod(rp.get_package)
    format_size = staticmethod(rp.format_size)

    def __init__(self, nvidia="", states=None, steps=4):
        self.nvidia = nvidia
        self.state = {p.id: "missing" for p in rp.CATALOG}
        self.state["app"] = "built_in"
        self.state.update(states or {})
        self.outdated = set()   # installed ids this release's manifest lists other wheels for (Update)
        self.pending = set()    # ids whose install or removal finishes at the next start
        self.calls = []
        self.steps = steps
        self.restart = False
        self.plan_error = None
        self.install_error = None
        self.step_gate = threading.Event()
        self.step_gate.set()
        self.in_install = threading.Event()

    def _call(self, name, *args):
        self.calls.append((name, threading.get_ident(), args))

    def packages_dir(self):
        return FOLDER

    def nvidia_gpu(self):
        return self.nvidia

    def _wheels(self, package_id):
        return {"manga": MANGA_WHEELS, "pytorch": PYTORCH_WHEELS}.get(package_id, [])

    def statuses(self, manifest=None):
        self._call("statuses")
        result = {}
        for package in rp.CATALOG:
            state = self.state[package.id]
            group = "recommended" if package.recommended_with_nvidia and self.nvidia else package.group
            st = rp.PackageStatus(package.id, package.title, package.purpose, group, state,
                                  needs_any=package.needs_any, conflicts=package.conflicts, locked=package.locked,
                                  installable=state == "missing", removable=state == "installed")
            if state == "missing":
                wheels = self._wheels(package.id)
                st.size = sum(w.size for w in wheels) or package.approx_size
                st.exact_size = bool(wheels)
                st.size_text = rp.format_size(st.size)
            if state == "unavailable":
                st.reason = rp.ERR_PLATFORM.format(title=package.title)
            if state == "installed" and package.id in self.outdated:
                st.outdated = st.installable = True
            if package.id in self.pending:
                st.restart_required, st.reason = True, rp.RESTART_NOTE
            result[package.id] = st
        for package in rp.CATALOG:
            st = result[package.id]
            for other in package.conflicts:
                if result[other].present and st.state == "missing":
                    st.state, st.included_in, st.installable = result[other].state, other, False
                    st.size, st.size_text = 0, ""
                    st.reason = rp.ERR_INCLUDED.format(other=result[other].title, title=package.title)
        return [result[p.id] for p in rp.CATALOG]

    def missing_for(self, ids, manifest=None):
        self._call("missing_for", list(ids))
        return [s for s in self.statuses() if s.id in set(ids) and not s.present]

    def plan_install(self, ids, manifest=None):
        self._call("plan_install", list(ids))
        if self.plan_error is not None:
            raise self.plan_error
        current = {s.id: s for s in self.statuses()}
        plan = rp.InstallPlan(ids=[])
        for package_id in ids:
            if current[package_id].present and not current[package_id].outdated:
                plan.skipped.append(package_id)
                continue
            package = rp.get_package(package_id)
            if package.needs_any and not any(current[o].present or o in ids for o in package.needs_any):
                if "pytorch" not in plan.ids:
                    plan.ids.append("pytorch")
                    plan.added.append("pytorch")
            plan.ids.append(package_id)
        plan.ids.sort(key=lambda i: i not in plan.added)  # needed packages first, as runtime_packages does
        for package_id in plan.ids:
            plan.wheels[package_id] = list(self._wheels(package_id))
            plan.total_bytes += sum(w.size for w in plan.wheels[package_id]) or rp.get_package(package_id).approx_size
        return plan

    def install(self, ids, progress=None, cancel=None, manifest=None):
        self._call("install", list(ids))
        self.in_install.set()
        plan = self.plan_install(ids)
        total = plan.total_bytes
        report = progress or (lambda _p: None)
        for step in range(1, self.steps + 1):
            self.step_gate.wait(5)
            if cancel is not None and cancel.is_set():
                raise rp.PackageCancelled(rp.ERR_CANCELLED)
            wheel = (MANGA_WHEELS + PYTORCH_WHEELS)[step % 3]
            report(rp.InstallProgress(plan.ids[0], "download", wheel.filename, total * step // (self.steps + 1),
                                      total, 0, wheel.size, 0.0, step, self.steps))
        if self.install_error is not None:
            raise self.install_error
        report(rp.InstallProgress(plan.ids[-1], "unpack", "", total, total))
        for package_id in plan.ids:
            self.state[package_id] = "installed"
            self.outdated.discard(package_id)
        live = [] if self.restart else list(plan.ids)
        return rp.InstallResult(installed=list(plan.ids), live=live, restart_required=self.restart)

    def remove(self, ids):
        self._call("remove", list(ids))
        for package_id in ids:
            self.state[package_id] = "missing"
        return rp.InstallResult(removed=list(ids), restart_required=self.restart)
