"""Split GGUF files (``model-00001-of-00003.gguf`` ...): read their layout, merge them into one file, and split
one (for tests), the way llama.cpp's ``llama-gguf-split`` does, in plain Python.

A shard is a complete GGUF file: the first carries every metadata key plus ``split.no`` / ``split.count`` /
``split.tensors.count``, the others only the ``split.*`` keys; each lists its own tensors with offsets into its
own data section. Merging keeps the first shard's metadata without the ``split.*`` keys, lists every tensor in
shard order with new offsets and copies the tensor data, so the result is the model as one file.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable, Optional, Sequence

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
_COPY_CHUNK = 8 * 1024 * 1024


class GgufError(ValueError):
    """Not a GGUF file, or shards that do not belong together."""


class GgufCancelled(GgufError):
    """``cancel()`` asked to stop."""


@dataclass
class Tensor:
    name: str
    info: bytes  # the tensor info without its offset: name, dims, type
    offset: int  # into its file's data section
    size: int = 0  # bytes up to the next tensor (or the end of the data), padding included


@dataclass
class Layout:
    path: str
    version: int
    kvs: list = field(default_factory=list)  # (key, raw bytes of the whole entry, value or None)
    tensors: list = field(default_factory=list)
    alignment: int = DEFAULT_ALIGNMENT
    data_start: int = 0

    def value(self, key: str, default: Any = None) -> Any:
        return next((v for k, _raw, v in self.kvs if k == key), default)


class _Reader:
    def __init__(self, fh: BinaryIO):
        self.fh = fh

    def take(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise GgufError("The GGUF file ends early")
        return data

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> bytes:
        length = self.unpack("<Q")
        if length > 1 << 30:
            raise GgufError("A GGUF string is impossibly long")
        return self.take(length)

    def value(self, kind: int) -> Any:
        if kind in _SCALAR:
            return self.unpack(_SCALAR[kind])
        if kind == _STRING:
            return self.string().decode("utf-8", "replace")
        if kind == _ARRAY:
            item_kind = self.unpack("<I")
            count = self.unpack("<Q")
            if item_kind in _SCALAR:  # skip in one read; arrays (token lists) can be large
                self.take(struct.calcsize(_SCALAR[item_kind]) * count)
            else:
                for _ in range(count):
                    self.value(item_kind)
            return None
        raise GgufError(f"Unknown GGUF value type {kind}")


def _pad(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def read_layout(path: str) -> Layout:
    """The metadata and tensor list of a GGUF file (the tensor data is not read)."""
    with open(path, "rb") as fh:
        reader = _Reader(fh)
        if reader.take(4) != MAGIC:
            raise GgufError(f"{os.path.basename(path)} is not a GGUF file")
        version = reader.unpack("<I")
        if version < 2:
            raise GgufError(f"{os.path.basename(path)}: GGUF version {version} is too old")
        tensor_count = reader.unpack("<Q")
        kv_count = reader.unpack("<Q")
        layout = Layout(path, version)
        for _ in range(kv_count):
            start = fh.tell()
            key = reader.string().decode("utf-8", "replace")
            kind = reader.unpack("<I")
            value = reader.value(kind)
            end = fh.tell()
            fh.seek(start)
            layout.kvs.append((key, fh.read(end - start), value))
        alignment = layout.value("general.alignment", DEFAULT_ALIGNMENT)
        layout.alignment = int(alignment) if isinstance(alignment, int) and alignment > 0 else DEFAULT_ALIGNMENT
        for _ in range(tensor_count):
            start = fh.tell()
            name = reader.string().decode("utf-8", "replace")
            dims = reader.unpack("<I")
            reader.take(8 * dims + 4)  # dims, type
            info_end = fh.tell()
            offset = reader.unpack("<Q")
            fh.seek(start)
            info = fh.read(info_end - start)
            fh.seek(info_end + 8)
            layout.tensors.append(Tensor(name, info, offset))
        layout.data_start = _pad(fh.tell(), layout.alignment)
        data_size = os.path.getsize(path) - layout.data_start
    ordered = sorted(layout.tensors, key=lambda t: t.offset)
    for index, tensor in enumerate(ordered):
        end = ordered[index + 1].offset if index + 1 < len(ordered) else data_size
        if end < tensor.offset:
            raise GgufError(f"{os.path.basename(path)}: tensor {tensor.name} lies past the end of the file")
        tensor.size = end - tensor.offset
    return layout


def _kv(key: str, kind: int, value: Any) -> bytes:
    raw = key.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + struct.pack("<I", kind) + struct.pack(_SCALAR[kind], value)


def _write_file(out: str, version: int, kvs: Sequence[bytes], tensors: Sequence[tuple], alignment: int,
                progress: Optional[Callable[[int], None]], cancel: Optional[Callable[[], bool]]) -> None:
    """Write a GGUF file: ``kvs`` raw entries, ``tensors`` as (Tensor, source path, source data start)."""
    header = bytearray(MAGIC + struct.pack("<IQQ", version, len(tensors), len(kvs)))
    for raw in kvs:
        header += raw
    offset = 0
    for tensor, _src, _start in tensors:
        header += tensor.info + struct.pack("<Q", offset)
        offset += _pad(tensor.size, alignment)
    header += b"\0" * (_pad(len(header), alignment) - len(header))
    written = 0
    tmp = out + ".partial"
    handles: dict = {}
    try:
        with open(tmp, "wb") as dst:
            dst.write(header)
            for tensor, src, start in tensors:
                fh = handles.get(src) or handles.setdefault(src, open(src, "rb"))
                fh.seek(start + tensor.offset)
                left = tensor.size
                while left:
                    if cancel is not None and cancel():
                        raise GgufCancelled("Merging the split GGUF was stopped")
                    chunk = fh.read(min(_COPY_CHUNK, left))
                    if not chunk:
                        raise GgufError(f"{os.path.basename(src)} ends inside tensor {tensor.name}")
                    dst.write(chunk)
                    left -= len(chunk)
                    written += len(chunk)
                    if progress is not None:
                        progress(written)
                dst.write(b"\0" * (_pad(tensor.size, alignment) - tensor.size))
        os.replace(tmp, out)
    finally:
        for fh in handles.values():
            fh.close()
        if os.path.exists(tmp):
            os.remove(tmp)


def merge(shards: Sequence[str], out: str, *, progress: Optional[Callable[[int, int], None]] = None,
          cancel: Optional[Callable[[], bool]] = None) -> str:
    """Merge the shards (in order, first shard first) into ``out``; ``progress(done, total)`` in bytes."""
    layouts = [read_layout(path) for path in shards]
    first = layouts[0]
    count = first.value("split.count")
    if count is not None and count != len(layouts):
        raise GgufError(f"The model has {count} parts; {len(layouts)} were given")
    for index, layout in enumerate(layouts):
        number = layout.value("split.no")
        if number is not None and number != index:
            raise GgufError(f"{os.path.basename(layout.path)} is part {number + 1}, expected part {index + 1}")
        if layout.alignment != first.alignment:
            raise GgufError("The parts use different alignments")
    kvs = [raw for key, raw, _value in first.kvs if key not in SPLIT_KEYS]
    tensors = [(t, layout.path, layout.data_start) for layout in layouts for t in layout.tensors]
    expected = first.value("split.tensors.count")
    if expected is not None and expected != len(tensors):
        raise GgufError(f"The parts hold {len(tensors)} tensors; the first part says {expected}")
    total = sum(t.size for t, _src, _start in tensors)
    _write_file(out, first.version, kvs, tensors, first.alignment,
                (lambda done: progress(done, total)) if progress else None, cancel)
    return out


def split(path: str, parts: int, out_dir: str) -> list:
    """Split a GGUF file into ``parts`` shards named like Hugging Face's (``<name>-00001-of-0000N.gguf``)."""
    layout = read_layout(path)
    base = os.path.splitext(os.path.basename(path))[0]
    chunks = [layout.tensors[i * len(layout.tensors) // parts:(i + 1) * len(layout.tensors) // parts]
              for i in range(parts)]
    outputs = []
    for number, chunk in enumerate(chunks):
        kvs = [raw for key, raw, _v in layout.kvs if key not in SPLIT_KEYS] if number == 0 else []
        kvs += [_kv("split.no", 2, number), _kv("split.count", 2, parts),
                _kv("split.tensors.count", 5, len(layout.tensors))]
        out = os.path.join(out_dir, f"{base}-{number + 1:05d}-of-{parts:05d}.gguf")
        _write_file(out, layout.version, kvs, [(t, path, layout.data_start) for t in chunk], layout.alignment,
                    None, None)
        outputs.append(out)
    return outputs
