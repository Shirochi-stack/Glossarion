"""TorchScript exports of the three YOLOv8 detectors PySide6 offers (manga_settings_dialog.py
detector_models: YOLOv8 Speech / Text / Manga), made once in CI (build-rust.yml job torch-export,
dispatched with torch_assets) and published as pinned release assets for Glossarion Rust.

For each model: download the ultralytics .pt from its pinned Hugging Face commit (checked against the
LFS SHA-256), `yolo export format=torchscript imgsz=640`, then run ultralytics' own predict on a test
page with the .pt (what PySide6 runs) and with the export (what Glossarion Rust runs) at PySide6's
settings (conf 0.3, iou 0.45, max_det 100), and write a manifest with sizes, SHA-256s, class names
and both prediction lists. torch_runner.rs / yolo.rs pin the sizes and hashes; the Rust end-to-end
test compares its detections with the export's reference predictions.

Usage: python export_yolo.py <out_dir> <test_image>
"""

import hashlib
import json
import os
import shutil
import sys

import torch
import ultralytics
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

MODELS = [
    # (repo, commit, file, LFS sha256)
    ("ogkalu/comic-speech-bubble-detector-yolov8m", "21d5af0a9c69bb522b9968d6cc915f898d71a264",
     "comic-speech-bubble-detector.pt", "10bc9f702698148e079fb4462a6b910fcd69753e04838b54087ef91d5633097b"),
    ("ogkalu/comic-text-segmenter-yolov8m", "5aff9096ce0c892cefe3aca07440cff9b482e30f",
     "comic-text-segmenter.pt", "f2dded0d2f5aaa25eed49f1c34a4720f1c1cd40da8bc3138fde1abb202de625e"),
    ("ogkalu/manga-text-detector-yolov8s", "22b5bc82abbb89de0c3abc7c44ce2e04fd55f990",
     "manga-text-detector.pt", "297447cc99c47f15ffced11bebebd88034e56f0fac6c96d9a27cd725314909a1"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def boxes(results):
    out = []
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append({"xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "conf": round(float(b.conf[0]), 4), "cls": int(b.cls[0])})
    return out


def main():
    out_dir, image = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    manifest = {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "test_image": os.path.basename(image), "models": []}
    for repo, commit, filename, lfs_sha in MODELS:
        pt = hf_hub_download(repo_id=repo, filename=filename, revision=commit)
        got = sha256(pt)
        if got != lfs_sha:
            raise SystemExit(f"{repo}/{filename}: SHA-256 {got}, expected {lfs_sha}")
        work = os.path.join(out_dir, "work", filename)
        os.makedirs(os.path.dirname(work), exist_ok=True)
        shutil.copyfile(pt, work)
        model = YOLO(work)
        names = {int(k): v for k, v in model.names.items()}
        task = model.task
        exported = model.export(format="torchscript", imgsz=640)
        ts_name = filename[:-3] + ".torchscript"
        ts_path = os.path.join(out_dir, ts_name)
        shutil.move(exported, ts_path)
        settings = dict(conf=0.3, iou=0.45, max_det=100, verbose=False)
        ref_pt = boxes(YOLO(work)(image, **settings))
        ref_ts = boxes(YOLO(ts_path, task=task)(image, imgsz=640, **settings))
        entry = {"repo": repo, "commit": commit, "source": filename, "source_sha256": lfs_sha,
                 "file": ts_name, "size": os.path.getsize(ts_path), "sha256": sha256(ts_path),
                 "task": task, "names": names, "predict_pt": ref_pt, "predict_torchscript": ref_ts}
        manifest["models"].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if not k.startswith("predict")}, indent=1))
        print(f"  .pt predict: {len(ref_pt)} boxes; TorchScript predict: {len(ref_ts)} boxes")
        for b in ref_ts:
            print("   ", b)
    shutil.rmtree(os.path.join(out_dir, "work"), ignore_errors=True)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
