"""Portable typed snapshots. The decoder admits data and known records only."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import importlib
import json
import math
from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mirage import contracts
from mirage.contracts import TransformationType, canonical


@dataclass(frozen=True)
class Unsupported:
    """Keep the observation's type for a reasoned skip when it cannot be copied."""

    type_name: str


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _torch() -> Any:
    return importlib.import_module("torch")


def _numpy() -> Any:
    return importlib.import_module("numpy")


def _binary(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class Encoder:
    """Preserve shared storages separately from repeated tensor objects."""

    def __init__(self, put: Callable[[bytes], str] | None = None):
        self.put = put or _binary
        self.objects: dict[int, int] = {}
        self.storages: dict[tuple[str, int], int] = {}
        self.keep_alive: list[Any] = []
        self.ranges: dict[str, list[tuple[int, int]]] = {}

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
        payload = None
        if key not in self.storages:
            self._claim(str(t.device), storage.data_ptr(), storage.nbytes())
            self.storages[key] = len(self.storages)
            raw = (
                torch.empty(0, device=t.device, dtype=torch.uint8)
                .set_(storage, 0, (storage.nbytes(),), (1,))
                .cpu()
            )
            try:
                data = raw.numpy().tobytes()
            except RuntimeError:
                data = bytes(raw.tolist())
            payload = self.put(data)
        return [
            "tensor",
            oid,
            self.storages[key],
            payload,
            str(t.device),
            str(t.dtype),
            t.is_pinned(),
            self.value(Descriptor.of(t)),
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
            data = self.put(root.tobytes(order="A"))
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

    def value(self, x: Any) -> Any:
        if x is None or type(x) in (bool, int, str):
            return x
        if type(x) is float:
            return x if math.isfinite(x) else ["float", repr(x)]
        if type(x) is complex:
            return ["complex", self.value(x.real), self.value(x.imag)]
        if isinstance(x, bytes):
            return ["bytes", self.put(x)]
        if isinstance(x, TransformationType):
            return ["op", x.value]
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return [
                "record",
                type(x).__name__,
                {f.name: self.value(getattr(x, f.name)) for f in dataclasses.fields(x)},
            ]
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
        self.objects: dict[int, Any] = {}
        self.storages: dict[int, Any] = {}

    def value(self, x: Any) -> Any:
        if not isinstance(x, list):
            return x
        tag = x[0]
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
            return cls(**{k: self.value(v) for k, v in x[2].items()})
        if tag == "op":
            return TransformationType(x[1])
        if tag == "mapping":
            return {self.value(k): self.value(v) for k, v in x[1]}
        if tag == "tuple":
            return tuple(self.value(v) for v in x[1])
        if tag == "list":
            return [self.value(v) for v in x[1]]
        if tag == "float":
            return float(x[1])
        if tag == "complex":
            return complex(self.value(x[1]), self.value(x[2]))
        if tag == "bytes":
            return self.get(x[1])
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
        if tag == "tensor":
            _, oid, sid, payload, device, dtype, pinned, desc = x
            torch = _torch()
            if payload is not None:
                raw = bytearray(self.get(payload))
                t = (
                    torch.frombuffer(raw, dtype=torch.uint8)
                    if raw
                    else torch.empty(0, dtype=torch.uint8)
                )
                if not self.cpu:
                    t = t.to(device)
                    if pinned:
                        t = t.pin_memory()
                self.storages[sid] = t
            result = self.value(desc).bind(
                self.storages[sid].view(_torch_constant(dtype))
            )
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
                        bytearray(self.get(data)), dtype=np.uint8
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


def pack(value: object, put: Callable[[bytes], str] | None = None) -> bytes:
    """Encode portable metadata and optional content-addressed binary buffers."""
    return canonical(["mirage-data-v1", Encoder(put).value(value)]).encode()


def unpack(
    data: bytes, get: Callable[[str], bytes] | None = None, *, cpu: bool = False
) -> Any:
    version, payload = json.loads(data)
    if version != "mirage-data-v1":
        raise ValueError("unsupported data version")
    return Decoder(get, cpu=cpu).value(payload)
