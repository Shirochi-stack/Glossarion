"""Build check of the TorchScript runner shim (build-rust.yml job torch-shim): open the downloaded
libtorch and the freshly built shim with ctypes (no PyTorch in this process), load a YOLOv8
TorchScript export, run it on a gray 640 x 640 input and on the letterboxed test page, and check the
output shape and that the page gives confident boxes.

Usage: python smoke_shim.py <libtorch lib dir> <shim file> <model.torchscript> <test image>
"""

import ctypes
import json
import os
import sys

import cv2
import numpy as np


def main():
    lib_dir, shim_path, model_path, image_path = sys.argv[1:5]
    if os.name == "nt":
        os.add_dll_directory(os.path.abspath(lib_dir))
        core = ctypes.CDLL(os.path.join(lib_dir, "torch_cpu.dll"))
    elif sys.platform == "darwin":
        core = ctypes.CDLL(os.path.join(lib_dir, "libtorch_cpu.dylib"))
    else:
        core = ctypes.CDLL(os.path.join(lib_dir, "libtorch_cpu.so"))
    assert core is not None
    shim = ctypes.CDLL(os.path.abspath(shim_path))
    shim.gts_abi_version.restype = ctypes.c_int
    print("abi", shim.gts_abi_version(), "cuda devices", shim.gts_cuda_device_count())
    shim.gts_load.restype = ctypes.c_void_p
    shim.gts_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    shim.gts_module_config.restype = ctypes.c_char_p
    shim.gts_module_config.argtypes = [ctypes.c_void_p]
    shim.gts_forward.restype = ctypes.c_void_p
    shim.gts_forward.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                                 ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)), ctypes.POINTER(ctypes.c_int),
                                 ctypes.c_char_p, ctypes.c_size_t]
    shim.gts_output_count.argtypes = [ctypes.c_void_p]
    shim.gts_output_ndim.argtypes = [ctypes.c_void_p, ctypes.c_int]
    shim.gts_output_shape.restype = ctypes.POINTER(ctypes.c_int64)
    shim.gts_output_shape.argtypes = [ctypes.c_void_p, ctypes.c_int]
    shim.gts_output_data.restype = ctypes.POINTER(ctypes.c_float)
    shim.gts_output_data.argtypes = [ctypes.c_void_p, ctypes.c_int]
    shim.gts_output_free.argtypes = [ctypes.c_void_p]
    shim.gts_free.argtypes = [ctypes.c_void_p]

    err = ctypes.create_string_buffer(4096)
    data = open(model_path, "rb").read()
    module = shim.gts_load(data, len(data), -1, 0, err, len(err))
    if not module:
        raise SystemExit("gts_load failed: " + err.value.decode("utf-8", "replace"))
    config = json.loads(shim.gts_module_config(module).decode("utf-8") or "{}")
    print("config", {k: config.get(k) for k in ("task", "imgsz", "stride", "names")})
    nc = len(config["names"])

    # a bad file fails cleanly with a message
    bad = shim.gts_load(b"not a model", 11, -1, 0, err, len(err))
    assert not bad and err.value, "a bad module must fail with an error"
    print("bad file:", err.value.decode("utf-8", "replace")[:120])

    def run(chw):
        arr = np.ascontiguousarray(chw, dtype=np.float32)
        shape = (ctypes.c_int64 * 4)(*arr.shape)
        datas = (ctypes.POINTER(ctypes.c_float) * 1)(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        shapes = (ctypes.POINTER(ctypes.c_int64) * 1)(ctypes.cast(shape, ctypes.POINTER(ctypes.c_int64)))
        ndims = (ctypes.c_int * 1)(4)
        out = shim.gts_forward(module, 1, datas, shapes, ndims, err, len(err))
        if not out:
            raise SystemExit("gts_forward failed: " + err.value.decode("utf-8", "replace"))
        n = shim.gts_output_count(out)
        dims = [shim.gts_output_shape(out, 0)[k] for k in range(shim.gts_output_ndim(out, 0))]
        size = int(np.prod(dims))
        values = np.ctypeslib.as_array(shim.gts_output_data(out, 0), shape=(size,)).copy().reshape(dims)
        shim.gts_output_free(out)
        return n, dims, values

    n, dims, _ = run(np.full((1, 3, 640, 640), 114 / 255.0))
    print("gray input ->", n, "outputs, first", dims)
    assert dims[0] == 1 and dims[1] >= 4 + nc and dims[2] == 8400, dims

    img = cv2.imread(image_path)[..., ::-1]
    h, w = img.shape[:2]
    r = min(640 / h, 640 / w)
    nw, nh = max(round(w * r), 1), max(round(h * r), 1)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (640 - nw) / 2, (640 - nh) / 2
    top, left = round(dh - 0.1), round(dw - 0.1)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    chw = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    _, dims, values = run(chw)
    best = values[0, 4:4 + nc, :].max()
    print("page -> best class score", float(best))
    assert best > 0.3, "the test page should give a box above PySide6's 0.3 confidence"
    shim.gts_free(module)
    print("OK")


if __name__ == "__main__":
    main()
