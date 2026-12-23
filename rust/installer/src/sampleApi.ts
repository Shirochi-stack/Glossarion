// A stand-in for the Tauri commands, used when the page runs in a plain browser (screenshots, design
// work). The numbers are those of release 9.15.35's package list. Nothing is downloaded or written.
import type { Api, AppChoice, Finished, PackageChoice, PackageList, Progress, Resolution } from "./api";
import { formatSize } from "./api";

const MB = 1024 * 1024;
const app = (id: AppChoice["id"], title: string, file: string, mb: number): AppChoice => ({
  id, title, available: true, reason: "", version: "9.15.35", tag: "v9.15.35", file, size: mb * MB,
  size_text: formatSize(mb * MB), default_folder: `C:\\Users\\You\\AppData\\Local\\Glossarion\\${title}`,
});

const APPS: AppChoice[] = [
  app("pyside6", "PySide6", "Glossarion_v9.15.35.zip", 366),
  app("flet", "Flet", "X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip", 96),
  app("rust", "Rust", "R_Glossarion_Rust_v9.15.35_Windows_x64.zip", 14),
];

const pkg = (id: string, title: string, purpose: string, group: PackageChoice["group"], mb: number, extra: Partial<PackageChoice> = {}): PackageChoice => ({
  id, title, purpose, group, size: mb * MB, size_text: formatSize(mb * MB), approx: false, ticked: group === "recommended" || group === "mandatory",
  locked: group === "mandatory", needs_any: [], replaces: [], items: [], installed: false, note: "", ...extra,
});

function packagesFor(id: AppChoice["id"]): PackageList {
  const a = APPS.find((x) => x.id === id)!;
  const groups: [string, string][] = [["mandatory", "Mandatory"], ["recommended", "Recommended"], ["optional", "Optional"]];
  const base = pkg("app", "Glossarion", `The app itself (${a.title}).`, "mandatory", a.size / MB);
  if (id === "flet") {
    return { app: id, app_size: a.size, packages: [base], groups, gpu_name: null, note: "There is nothing to add here for Flet. You can add packages such as Video subtitles (ffmpeg) later in the app, in Settings > App updates > Packages." };
  }
  const gpu = "NVIDIA GeForce RTX 4070";
  const list = [
    base,
    // Rust: the data folder already holds the manga files and most of CPU libtorch (an earlier Rust app)
    pkg("manga", "Manga translation", "OCR, bubble detection and cleaning with ONNX models (onnxruntime, OpenCV, RapidOCR).", "recommended", id === "rust" ? 0 : 78, id === "rust" ? { installed: true, size_text: "" } : {}),
    pkg("gpu", "PyTorch (GPU)", "CUDA PyTorch and onnxruntime-gpu, so the manga models and the local voice run on an NVIDIA card.", "recommended", id === "rust" ? 1500 : 2041, { replaces: ["pytorch"], note: gpu, ticked: false, variant_of: "pytorch" }),
    pkg("pytorch", "PyTorch (CPU)", "For the PyTorch bubble detector and inpainter models.", "recommended", id === "rust" ? 0.11 : 175, { replaces: [] }),
    pkg("qa_truncation", "QA truncation check", "Finds silently cut-off chapters in QA Scan (sentence-transformers, scikit-learn).", "optional", 35, { needs_any: ["pytorch", "gpu"] }),
  ];
  if (id === "pyside6") {
    list.push(
      pkg("huggingface", "Hugging Face models", "RT-DETR detector and Qwen-Image-Edit cleaning (transformers, diffusers).", "optional", 32, { needs_any: ["pytorch", "gpu"] }),
      pkg("argos", "Offline translator", "Argos Translate: a fallback translator that works without internet.", "optional", 59, { needs_any: ["pytorch", "gpu"] }),
      pkg("local_voice", "Local voice engine", "Reads books aloud with the Halgakos voice on this computer.", "optional", 150, { needs_any: ["pytorch", "gpu"], approx: true }),
    );
  }
  list.push(id === "rust"
    ? pkg("ffmpeg", "Video subtitles (ffmpeg)", "Reads video and audio files, adds translated subtitles to them and makes Interactive Images GIFs (ffmpeg and ffprobe).", "optional", 56)
    : pkg("ffmpeg", "Video subtitles (ffmpeg)", "Reads video and audio files and adds translated subtitles to them (ffmpeg and ffprobe).", "optional", 56, { approx: true }));
  return { app: id, app_size: a.size, packages: list, groups, gpu_name: gpu, note: "" };
}

function resolve(list: PackageList, chosen: string[]): Resolution {
  const ids = chosen.filter((c) => c !== "app" && list.packages.some((p) => p.id === c));
  const notes: string[] = [];
  const has = (i: string) => ids.includes(i);
  if (has("gpu") && has("pytorch")) {
    ids.splice(ids.indexOf("pytorch"), 1);
    notes.push("PyTorch (GPU) replaces PyTorch (CPU), so PyTorch (CPU) is left out.");
  }
  for (const id of [...ids]) {
    const p = list.packages.find((x) => x.id === id)!;
    if (p.needs_any.length && !p.needs_any.some(has)) {
      notes.push(`${p.title} needs PyTorch (CPU), which is added.`);
      ids.push("pytorch");
    }
  }
  const total = list.app_size + ids.reduce((s, i) => s + (list.packages.find((p) => p.id === i)?.size ?? 0), 0);
  return { ids, notes, total, total_text: formatSize(total) };
}

let lists: Record<string, PackageList> = {};
let progressHandlers: Array<(p: Progress) => void> = [];
let finishedHandlers: Array<(f: Finished) => void> = [];
let timer: ReturnType<typeof setInterval> | null = null;

export const sampleApi: Api = {
  setupInfo: async () => ({
    version: "9.15.35", base: "C:\\Users\\You\\AppData\\Local\\Glossarion", gpu_name: "NVIDIA GeForce RTX 4070",
    existing: [], uninstall_folder: null, test_source: false, windows: true, os: "windows",
  }),
  listApps: async () => APPS,
  listPackages: async (id, installed) => {
    const list = packagesFor(id);
    lists[id] = list;
    if (!installed) return list;
    return { ...list, packages: list.packages.map((p) => (p.locked ? p : { ...p, installed: installed.includes(p.id), ticked: installed.includes(p.id) })) };
  },
  resolveSelection: async (id, chosen) => resolve(lists[id] ?? packagesFor(id), chosen),
  defaultFolder: async (id) => APPS.find((a) => a.id === id)!.default_folder,
  checkFolder: async (_id, path) => (path.includes(":") ? { ok: true, kind: "new", message: "" } : { ok: false, kind: "bad", message: "Type the full path of a folder, like C:\\Glossarion." }),
  startInstall: async (request) => {
    const total = APPS.find((a) => a.id === request.app)!.size;
    let done = 0;
    let stage = 0;
    const stages: Progress["stage"][] = ["release", "download", "extract", "packages", "shortcuts"];
    timer = setInterval(() => {
      done += total / 40;
      if (done >= total) {
        done = 0;
        stage += 1;
      }
      if (stage >= stages.length) {
        if (timer) clearInterval(timer);
        const finished: Finished = {
          ok: true, cancelled: false, error: null,
          done: { app: request.app, folder: request.folder, exe: `${request.folder}\\Glossarion.exe`, version: "9.15.35", tag: "v9.15.35", packages: request.packages, shortcuts: [], warnings: [], restart_note: "" },
        };
        finishedHandlers.forEach((h) => h(finished));
        return;
      }
      const s = stages[stage];
      const p: Progress = {
        stage: s, step: stage + 1, steps: stages.length,
        title: s === "download" ? `Downloading Glossarion (${request.app})` : s === "packages" ? "Installing Manga translation" : s === "extract" ? "Unpacking" : s === "shortcuts" ? "Making shortcuts" : "Looking up the release",
        file: s === "download" ? "Glossarion_v9.15.35.zip" : "", done: s === "release" || s === "shortcuts" ? 0 : done, total: s === "release" || s === "shortcuts" ? 0 : total,
        speed: 11.4 * MB, note: "", retrying: false,
      };
      progressHandlers.forEach((h) => h(p));
    }, 250);
  },
  cancelInstall: async () => {
    if (timer) clearInterval(timer);
    finishedHandlers.forEach((h) => h({ ok: false, cancelled: true, error: "Cancelled", done: null }));
  },
  launchApp: async () => {},
  openFolder: async () => {},
  uninstallPreview: async (folder) => ({ folder, files: 4210, bytes: 612 * MB, app: "pyside6", shortcuts: [] }),
  runUninstall: async () => ({ removed_folder: true, self_exe_left: null, warnings: [] }),
  exitApp: async () => {},
  pickFolder: async () => null,
  onProgress: async (h) => {
    progressHandlers.push(h);
    return () => { progressHandlers = progressHandlers.filter((x) => x !== h); };
  },
  onFinished: async (h) => {
    finishedHandlers.push(h);
    return () => { finishedHandlers = finishedHandlers.filter((x) => x !== h); };
  },
};
