"""Portable typed snapshots. The decoder admits data and known records only."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import importlib
import io
import json
import math
import mmap
import re
from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self, cast

from mirage import contracts
from mirage.contracts import TransformationType, canonical
from mirage.storage import strided


@dataclass(frozen=True)
class Unsupported:
    """Keep the observation's type for a reasoned skip when it cannot be copied."""

    type_name: str


def sha(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def _torch() -> Any:
    return importlib.import_module("torch")


def _numpy() -> Any:
    return importlib.import_module("numpy")


def _binary(data: bytes | memoryview) -> str:
    return base64.b64encode(data).decode("ascii")


_DLPACK_ERRORS = (ImportError, AttributeError, BufferError, RuntimeError, TypeError)


def cpu_byte_view(raw: Any) -> memoryview:
    """Read contiguous CPU uint8 bytes without changing the storage resize policy."""
    # Tensor.numpy() disables resizing for *all* aliases. DLPack lends the
    # allocation to a read-only array, including for an out= slot about to grow.
    try:
        return memoryview(_numpy().from_dlpack(raw))
    except _DLPACK_ERRORS:
        # NumPy is optional in standalone mutation tests.
        return memoryview(bytes(raw.tolist()))


@lru_cache(maxsize=128)
def _fields(cls: type) -> tuple[str, ...]:
    return tuple(f.name for f in dataclasses.fields(cls))


class Encoder:
    """Preserve shared storages separately from repeated tensor objects."""

    def __init__(
        self,
        put: Callable[[bytes], str] | None = None,
        *,
        compact: bool = False,
        streaming: bool = False,
        _borrow: Callable[[memoryview], str] | None = None,
    ):
        self.put = put or _binary
        self._borrow = sha if put is sha else _borrow
        self.compact = compact or streaming
        self.streaming = streaming
        self.objects: dict[int, int] = {}
        self._states: dict[int, list[Any]] = {}
        self._vocabularies: dict[tuple[TransformationType, ...], int] = {}
        self.storages: dict[tuple[str, int], int] = {}
        self.keep_alive: list[Any] = []
        self.ranges: dict[str, list[tuple[int, int]]] = {}

    def _buffer(self, view: memoryview) -> str:
        """Keep the heartbeat runnable during multi-GiB snapshots."""
        if len(view) <= _BINARY_PAGE:
            return self.put(view.tobytes())
        if self._borrow is not None:
            # Only internal consumers can use the buffer before the caller resumes.
            return self._borrow(view.toreadonly())
        # Public sinks may retain the result. Always give them immutable bytes.
        with io.BytesIO() as stream:
            for i in range(0, len(view), _BINARY_PAGE):
                stream.write(view[i : i + _BINARY_PAGE])
            return self.put(stream.getvalue())

    def _claim(self, device: str, start: int, size: int) -> None:
        """Distinct storage handles may still wrap the same external buffer.

        Serializing them independently would silently remove an alias. Ordinary
        views with a known storage key never need to claim their bytes twice.
        """
        if not size:
            return
        spans = self.ranges.setdefault(device, [])
        end = start + size
        i = bisect_left(spans, (start, 0))
        if (i and spans[i - 1][1] > start) or (i < len(spans) and spans[i][0] < end):
            raise ValueError(
                "overlapping external storage wrappers cannot be preserved"
            )
        spans.insert(i, (start, end))

    def _tensor(self, t: Any) -> list[Any]:
        from mirage.mutation.groups import Descriptor

        torch = _torch()
        if t.layout != torch.strided or t.is_meta or t.is_quantized or t.is_nested:
            return self.value(Unsupported(str(t.layout)))
        if id(t) in self.objects:
            return ["ref", self.objects[id(t)]]
        oid = self.objects[id(t)] = len(self.objects)
        self.keep_alive.append(t)
        storage = t.untyped_storage()
        key = ("torch", storage._cdata)
        desc = Descriptor.of(t)
        payload: Any = None
        if key not in self.storages:
            self._claim(str(t.device), storage.data_ptr(), storage.nbytes())
            self.storages[key] = len(self.storages)
            raw = (
                torch.empty(0, device=t.device, dtype=torch.uint8)
                .set_(storage, 0, (storage.nbytes(),), (1,))
                .cpu()
            )
            buf = cpu_byte_view(raw)
            dense = (
                strided.factor(buf, desc, t.element_size()) if self.streaming else None
            )
            payload = (
                self._buffer(buf)
                if dense is None
                else ["strided", len(buf), self.put(dense)]
            )
        # The ordinary tag retains its portable identity. An externally
        # backed CPU storage must remain non-resizable across reconstruction.
        external = (
            payload is not None and t.device.type == "cpu" and not storage.resizable()
        )
        return [
            "tensor_external" if external else "tensor",
            oid,
            self.storages[key],
            payload,
            str(t.device),
            str(t.dtype),
            t.is_pinned(),
            self.value(desc),
        ]

    def _array(self, x: Any) -> list[Any]:
        np = _numpy()
        if isinstance(x, np.dtype):
            return ["dtype", x.str]
        if isinstance(x, type) and issubclass(x, np.generic):
            return ["scalar_type", np.dtype(x).str]
        if x.dtype.hasobject or x.dtype.fields:
            raise ValueError("unsupported object or structured array")
        if isinstance(x, np.generic):
            return ["scalar", x.dtype.str, self.put(x.tobytes())]
        if id(x) in self.objects:
            return ["ref", self.objects[id(x)]]
        oid = self.objects[id(x)] = len(self.objects)
        self.keep_alive.append(x)
        root = x
        while isinstance(root.base, np.ndarray):
            root = root.base
        if not root.flags.forc and not root.flags.c_contiguous:
            raise ValueError("unverifiable NumPy backing store")
        key = ("numpy", id(root))
        data = None
        if key not in self.storages:
            self._claim("cpu", root.ctypes.data, root.nbytes)
            self.storages[key] = len(self.storages)
            if root.nbytes <= _BINARY_PAGE:
                data = self.put(root.tobytes(order="A"))
            else:
                # The root is C- or F-contiguous. Expose physical byte order
                # without converting dtype, endian order or view offsets.
                data = self._buffer(memoryview(root.ravel(order="K").view(np.uint8)))
        return [
            "array",
            oid,
            self.storages[key],
            data,
            x.dtype.str,
            list(x.shape),
            list(x.strides),
            x.ctypes.data - root.ctypes.data,
        ]

    def _state(self, x: contracts.RepresentationState) -> list[Any]:
        # This positional schema is fixed. Shape and stride are integral tuples,
        # and the remaining scalar facts need no recursive type dispatch.
        return [
            "state1",
            x.shape,
            str(x.dtype),
            str(x.device),
            str(x.layout),
            x.stride,
            x.storage_offset,
            x.storage_nbytes,
            x.data_ptr_alignment,
            x.storage_data_ptr_alignment,
            x.is_contiguous,
            x.is_channels_last_contiguous,
            x.is_channels_last_3d_contiguous,
            x.is_pinned,
            x.is_view,
            x.has_internal_overlap,
            x.is_non_overlapping_and_dense,
            x.is_conj,
            x.is_neg,
            x.requires_grad,
            x.is_leaf,
            x.grad_fn_type,
            [
                [name, rel.same_object, rel.shares_storage, rel.overlaps_memory]
                for name, rel in x.relationships.items()
            ],
        ]

    def value(self, x: Any) -> Any:
        if x is None or type(x) in (bool, int, str):
            return x
        # Centaur's abstract dtype metadata can contain the class itself.
        if x is bool:
            return ["bool_type"]
        if type(x) is float:
            return x if math.isfinite(x) else ["float", repr(x)]
        if type(x) is complex:
            return ["complex", self.value(x.real), self.value(x.imag)]
        if isinstance(x, bytes):
            return ["bytes", self.put(x)]
        if isinstance(x, TransformationType):
            return ["op", x.value]
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            # A final step, its candidate and the primary snapshot can all
            # refer to the same immutable state. Reuse only its encoded tree
            # within this record. Tensors have separate alias semantics.
            state = self.compact and type(x) is contracts.RepresentationState
            if state and id(x) in self._states:
                return self._states[id(x)]
            encoded = (
                self._state(x)
                if state and self.streaming
                else [
                    "record",
                    type(x).__name__,
                    {name: self.value(getattr(x, name)) for name in _fields(type(x))},
                ]
            )
            if state:
                self.keep_alive.append(x)
                self._states[id(x)] = encoded
            return encoded
        if isinstance(x, Mapping):
            return ["mapping", [[self.value(k), self.value(v)] for k, v in x.items()]]
        if isinstance(x, list):
            return ["list", [self.value(e) for e in x]]
        if isinstance(x, tuple):
            if isinstance(x, tuple) and type(x).__module__ == "torch.return_types":
                return ["return_type", type(x).__name__, [self.value(e) for e in x]]
            if type(x).__name__ == "Size" and type(x).__module__ == "torch":
                return ["size", list(x)]
            if type(x) is not tuple:
                return self.value(Unsupported(type(x).__qualname__))
            if (
                self.streaming
                and x
                and type(x[0]) is TransformationType
                and all(type(e) is TransformationType for e in x)
            ):
                # Histories repeat the vocabulary for every learned outcome.
                # Index only long sequences, locally to this snapshot. Check
                # exact types first since str enums also compare equal to strings.
                if len(x) <= 5:
                    return ["ops", x]
                if x in self._vocabularies:
                    return ["vocab_ref", self._vocabularies[x]]
                self._vocabularies[x] = len(self._vocabularies)
                return ["vocab", x]
            if self.compact and len(x) >= 128 and all(type(e) is int for e in x):
                # Python RNG states repeat across many distinct observations.
                # Share their exact integer sequence like the other RNG buffers.
                return ["integer_tuple", self.put(canonical(x).encode())]
            return ["tuple", [self.value(e) for e in x]]
        if (
            type(x).__module__.startswith("numpy")
            or isinstance(x, type)
            and x.__module__.startswith("numpy")
        ):
            return self._array(x)
        if type(x).__module__.startswith("torch"):
            torch = _torch()
            if isinstance(x, torch.Tensor):
                return self._tensor(x)
            if isinstance(x, torch.device):
                return ["device", str(x)]
            if isinstance(x, (torch.layout, torch.memory_format, torch.dtype)):
                return ["torch", str(x)]
        raise TypeError(f"cannot encode {type(x)}")


def _torch_constant(name: str) -> Any:
    torch = _torch()
    attr = name.removeprefix("torch.")
    constant = getattr(torch, attr, None)
    if not isinstance(constant, (torch.dtype, torch.layout, torch.memory_format)):
        raise TypeError(f"unsupported torch constant {name}")
    return constant


class Decoder:
    """Rebuild only the saved data model, without loading arbitrary Python objects."""

    def __init__(self, get: Callable[[str], bytes] | None = None, *, cpu: bool = False):
        self.get = get or base64.b64decode
        self.cpu = cpu
        self._vocabularies: list[tuple[TransformationType, ...]] = []
        self.objects: dict[int, Any] = {}
        self.storages: dict[int, Any] = {}

    def _writable(self, key: str) -> bytearray:
        raw = self.get(key)
        if isinstance(raw, _Decoded):
            return raw
        return (
            bytearray(raw)
            if len(raw) <= _BINARY_PAGE
            else _private_copy(memoryview(raw))
        )

    def value(self, x: Any) -> Any:
        if not isinstance(x, list):
            return x
        tag = x[0]
        if tag == "bool_type" and len(x) == 1:
            return bool
        if tag == "state1":
            if len(x) != 23:
                raise ValueError("invalid representation state")
            return contracts.RepresentationState(
                tuple(x[1]),
                _torch_constant(x[2]),
                _torch().device(x[3]),
                _torch_constant(x[4]),
                tuple(x[5]),
                *x[6:22],
                relationships=MappingProxyType(
                    {
                        name: contracts.TensorRelationship(same, shared, overlap)
                        for name, same, shared, overlap in x[22]
                    }
                ),
            )
        if tag == "record":
            name = x[1]
            if name == "Descriptor":
                from mirage.mutation.groups import Descriptor

                cls: Any = Descriptor
            elif name == "Unsupported":
                cls = Unsupported
            else:
                cls = getattr(contracts, name, None)
                if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
                    raise ValueError(f"invalid saved type {name}")
            values = {k: self.value(v) for k, v in x[2].items()}
            if cls is contracts.RepresentationState:
                values["relationships"] = MappingProxyType(
                    values.get("relationships", {})
                )
            return cls(**values)
        if tag in ("ops", "vocab"):
            ops = tuple(map(TransformationType, x[1]))
            if tag == "vocab":
                self._vocabularies.append(ops)
            return ops
        if tag == "vocab_ref":
            if type(x[1]) is not int or not 0 <= x[1] < len(self._vocabularies):
                raise ValueError("invalid vocabulary reference")
            return self._vocabularies[x[1]]
        if tag == "op":
            return TransformationType(x[1])
        if tag == "mapping":
            return {self.value(k): self.value(v) for k, v in x[1]}
        if tag == "integer_tuple":
            values = json.loads(self.get(x[1]))
            if not isinstance(values, list) or not all(type(e) is int for e in values):
                raise ValueError("invalid saved integer tuple")
            return tuple(values)
        if tag == "tuple":
            return tuple(self.value(v) for v in x[1])
        if tag == "list":
            return [self.value(v) for v in x[1]]
        if tag == "float":
            return float(x[1])
        if tag == "complex":
            return complex(self.value(x[1]), self.value(x[2]))
        if tag == "bytes":
            payload = self.get(x[1])
            return bytes(payload) if isinstance(payload, _Decoded) else payload
        if tag == "ref":
            return self.objects[x[1]]
        if tag == "torch":
            return _torch_constant(x[1])
        if tag == "device":
            return _torch().device(x[1])
        if tag == "size":
            return _torch().Size(x[1])
        if tag == "return_type":
            return_type = getattr(_torch().return_types, x[1], None)
            if not isinstance(return_type, type) or not issubclass(return_type, tuple):
                raise ValueError("invalid torch return type")
            return return_type(tuple(self.value(v) for v in x[2]))
        if tag in ("tensor", "tensor_external"):
            _, oid, sid, payload, device, dtype, pinned, desc = x
            torch = _torch()
            descriptor = self.value(desc)
            element_type = _torch_constant(dtype)
            if payload is not None:
                if isinstance(payload, list):
                    if len(payload) != 3 or payload[0] != "strided":
                        raise ValueError("invalid tensor buffer reference")
                    raw = strided.expand(
                        self.get(payload[2]),
                        payload[1],
                        descriptor,
                        element_type.itemsize,
                    )
                else:
                    raw = self._writable(payload)
                if raw:
                    t = torch.frombuffer(raw, dtype=torch.uint8)
                    if not self.cpu and device != "cpu":
                        t = t.to(device)
                    elif tag == "tensor":
                        # frombuffer borrows its allocation. A native CPU
                        # tensor needs an owned, resizable storage instead.
                        t = t.clone()
                elif tag == "tensor_external":
                    t = torch.from_dlpack(
                        torch.empty(0, dtype=torch.uint8, device="cpu")
                    )
                else:
                    t = torch.empty(
                        0, dtype=torch.uint8, device="cpu" if self.cpu else device
                    )
                if pinned and not self.cpu:
                    t = t.pin_memory()
                self.storages[sid] = t
            # A typed view can end before a trailing partial element. Slice only
            # the view so byte aliases still see the complete shared allocation.
            raw_storage = self.storages[sid]
            end = raw_storage.numel() - raw_storage.numel() % element_type.itemsize
            result = descriptor.bind(raw_storage[:end].view(element_type))
            self.objects[oid] = result
            return result
        if tag in ("dtype", "scalar_type", "scalar", "array"):
            np = _numpy()
            if tag == "array":
                _, oid, sid, data, name, shape, strides, offset = x
                dtype = np.dtype(name)
                if dtype.hasobject:
                    raise ValueError("object arrays unsupported")
                if data is not None:
                    self.storages[sid] = np.frombuffer(
                        self._writable(data), dtype=np.uint8
                    )
                result = np.ndarray(
                    shape,
                    dtype,
                    buffer=self.storages[sid],
                    offset=offset,
                    strides=strides,
                )
                self.objects[oid] = result
                return result
            dtype = np.dtype(x[1])
            if dtype.hasobject:
                raise ValueError("object scalars unsupported")
            if tag == "scalar":
                return np.frombuffer(self.get(x[2]), dtype=dtype)[0]
            return dtype.type if tag == "scalar_type" else dtype
        raise ValueError(f"invalid tag {tag}")


def copy_inputs(value: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a Centaur input group with private buffers and unchanged aliases."""
    buffers: dict[str, bytes] = {}

    def put(data: bytes | memoryview) -> str:
        key = str(len(buffers))
        buffers[key] = (
            cast(bytes, _private_copy(data)) if isinstance(data, memoryview) else data
        )
        return key

    # The wire data model preserves repeated tensor objects and shared
    # storages. An in-process copy needs no JSON or base64 intermediate.
    tree = Encoder(put, _borrow=put).value(value)
    return Decoder(buffers.__getitem__).value(tree)


def pack(
    value: object,
    put: Callable[[bytes], str] | None = None,
    *,
    compact: bool = False,
    streaming: bool = False,
) -> bytes:
    """Encode portable metadata and optional content-addressed binary buffers."""
    return canonical(
        [
            "mirage-data-v1",
            Encoder(put, compact=compact, streaming=streaming).value(value),
        ]
    ).encode()


def unpack(
    data: bytes, get: Callable[[str], bytes] | None = None, *, cpu: bool = False
) -> Any:
    version, payload = json.loads(data)
    if version != "mirage-data-v1":
        raise ValueError("unsupported data version")
    return Decoder(get, cpu=cpu).value(payload)


# This is a multiple of three input bytes and four encoded characters.
# A file remains the same portable JSON document, independent of page size.
_BINARY_PAGE = 12 * 1024 * 1024
_BUFFER_PREFIX = re.compile(
    rb'\["(?:(?:array|tensor|tensor_external)",[0-9]+,[0-9]+|bytes"|scalar","[^"\\]*"),"$'
)
ByteProgress = Callable[[str, int], None]


class _Segment(str):
    """An internal tag in the encoder tree, distinct from ordinary user strings."""

    data: bytes | memoryview

    def __new__(cls, data: bytes | memoryview) -> Self:
        result = super().__new__(cls, "")
        result.data = data
        return result


def packed_sha(value: object, progress: ByteProgress | None = None) -> str:
    """Hash exactly pack(value), avoiding one enormous base64 or JSON operation."""
    large = False

    def stage(raw: bytes | memoryview) -> str:
        nonlocal large
        if len(raw) <= _BINARY_PAGE:
            return _binary(raw)
        large = True
        return _Segment(raw)

    tree = ["mirage-data-v1", Encoder(stage, _borrow=stage).value(value)]
    if not large:
        return sha(canonical(tree).encode())
    h = hashlib.sha256()
    consumed = 0

    def write(node: Any) -> None:
        nonlocal consumed
        if isinstance(node, _Segment):
            h.update(b'"')
            data = memoryview(node.data)
            for offset in range(0, len(data), _BINARY_PAGE):
                part = data[offset : offset + _BINARY_PAGE]
                h.update(base64.b64encode(part))
                consumed += len(part)
                if progress and (
                    offset + len(part) == len(data)
                    or (offset // _BINARY_PAGE) % 32 == 31
                ):
                    progress("source_digest", consumed)
            h.update(b'"')
        elif isinstance(node, (tuple, list, dict)):
            mapping = isinstance(node, dict)
            h.update(b"{" if mapping else b"[")
            for i, x in enumerate(node):
                if i:
                    h.update(b",")
                if mapping:
                    h.update(canonical(x).encode())
                    h.update(b":")
                    write(node[x])
                else:
                    write(x)
            h.update(b"}" if mapping else b"]")
        else:
            h.update(canonical(node).encode())

    write(tree)
    return h.hexdigest()


class _Decoded(bytearray):
    """One fresh writable buffer, whose storage can pass directly to the decoder."""


def _private_copy(view: memoryview) -> _Decoded:
    result = _Decoded()
    for i in range(0, len(view), _BINARY_PAGE):
        result.extend(view[i : i + _BINARY_PAGE])
    return result


def read_verified(
    path: Path, expected: str, *, progress: ByteProgress | None = None
) -> Any:
    """Check the exact file before decoding. Page only canonical binary fields.

    Metadata, type restrictions, object references and stride reconstruction use
    the normal decoder. The base64 alphabet cannot contain a quote or a backslash.
    """
    if path.stat().st_size <= _BINARY_PAGE:
        data = path.read_bytes()
        if sha(data) != expected:
            raise OSError(f"corrupt case {path}")
        return unpack(data)
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
        memoryview(mapped) as view,
    ):
        return _verified_pages(mapped, view, expected, progress)


def _verified_pages(
    data: mmap.mmap, view: memoryview, expected: str, progress: ByteProgress | None
) -> Any:
    h = hashlib.sha256()
    stride = 32 * _BINARY_PAGE
    for offset in range(0, len(data), stride):
        h.update(view[offset : offset + stride])
        if progress:
            progress("row_digest", min(offset + stride, len(data)))
    if h.hexdigest() != expected:
        raise OSError("corrupt case in mapped input")

    # Only long runs immediately following a canonical *typed* buffer header
    # are replaced. Quoted fragments in arbitrary metadata have escaped quotes.
    ranges: dict[str, tuple[int, int]] = {}
    pieces = []
    last = 0
    pos = 0
    scan = 0
    while scan < len(data):
        end = data.find(b'"', scan, scan + _BINARY_PAGE)
        if end < 0:
            scan += _BINARY_PAGE
            continue
        if end - pos > _BINARY_PAGE and _BUFFER_PREFIX.search(
            data[max(0, pos - 128) : pos]
        ):
            key = f"!mirage:{pos}"
            ranges[key] = (pos, end)
            pieces.extend((data[last:pos], key.encode()))
            last = end
        pos = scan = end + 1
    if not ranges:
        return unpack(data[:])
    pieces.append(data[last:])

    def get(key: str) -> bytes:
        if key not in ranges:
            return base64.b64decode(key, validate=True)
        start, stop = ranges.pop(key)
        result = _Decoded()
        for idx in range(start, stop, _BINARY_PAGE):
            bound = min(idx + _BINARY_PAGE, stop)
            result.extend(base64.b64decode(view[idx:bound], validate=True))
            if progress and (bound == stop or (bound - start) % stride == 0):
                progress("decode", bound)
        return cast(bytes, result)

    result = unpack(b"".join(pieces), get)
    if ranges:
        raise ValueError("unconsumed frozen binary data")
    return result
