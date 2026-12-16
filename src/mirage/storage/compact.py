"""Per-item content references and a fixed-width checkpoint mirror for campaigns.

Small snapshots live once in a synced JSONL event. Larger buffers use the
ordinary immutable artifact protocol. Neither a placement nor a compression
choice changes the logical checksums used in the portable wire format.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import struct
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

from mirage.contracts import canonical
from mirage.storage.wire import sha

# A mirror follows durable HEAD. Its log, byte count and chain hash suffice to
# reconstruct the entire manifest from the authenticated record and its prefix.
FRAME = struct.Struct(">BI32s")
FORMAT = 2
STREAM = 3
INLINE_LIMIT = 32 * 1024


# Alternate between two pages so an interrupted write leaves the previous
# complete head intact. Bind each pair to an atomically renamed base manifest.
_PAGE = 4096
_CHECKSUM = hashlib.sha256().digest_size


def write_page(fd: int, anchor: str, head: dict[str, Any]) -> bool:
    """Publish a head in the inactive slot, or request a full rename if too big."""
    data = canonical(head).encode()
    if len(data) > _PAGE - _CHECKSUM:
        return False
    body = data.ljust(_PAGE - _CHECKSUM, b" ")
    page = hashlib.sha256(bytes.fromhex(anchor) + body).digest() + body
    if os.pwrite(fd, page, (head["sequence"] % 2) * _PAGE) != _PAGE:
        raise OSError("short checkpoint write")
    os.fsync(fd)
    return True


def _validate(head: dict[str, Any]) -> None:
    seq = head["sequence"]
    if type(seq) is not int or seq < 1 or seq != head["manifest"]["sequence"]:
        raise OSError("invalid checkpoint sequence")
    if sha(canonical(head["manifest"]).encode()) != head["hash"]:
        raise OSError("damaged latest manifest")


def read_head(checkpoints: Path) -> dict[str, Any]:
    """Read the newest complete manifest. Recovery also checks the durable mirror."""
    # Read both slots in one request *before* the anchor. A concurrent
    # rotation can supersede these pages with a newer anchor. Reading in
    # reverse order could pair the old anchor with two new, unrelated pages
    # and make a confirmed sequence appear to go backwards.
    try:
        with (checkpoints / "heads").open("rb", buffering=0) as stream:
            pages = stream.read(2 * _PAGE)
    except FileNotFoundError:
        pages = b""
    anchor = json.loads((checkpoints / "HEAD").read_bytes())
    _validate(anchor)
    base = anchor["manifest"]
    if base.get("format") not in (FORMAT, STREAM) or not pages:
        return anchor
    latest = anchor
    salt = bytes.fromhex(anchor["hash"])
    for slot in range(len(pages) // _PAGE):
        page = pages[slot * _PAGE : (slot + 1) * _PAGE]
        body = page[_CHECKSUM:]
        if hashlib.sha256(salt + body).digest() != page[:_CHECKSUM]:
            # This slot was written against a different anchor or torn.
            continue
        head = json.loads(body)
        _validate(head)
        m = head["manifest"]
        if (
            head["sequence"] % 2 != slot
            or head["sequence"] <= anchor["sequence"]
            or m["generation"] != base["generation"]
            or (base["format"] == FORMAT and m["log"] != base["log"])
            or m.get("format") != base["format"]
        ):
            raise OSError("inconsistent checkpoint page")
        if head["sequence"] > latest["sequence"]:
            latest = head
    return latest


# Stable zlib preset for short, independent attempt and issue records. This
# vocabulary contains only wire grammar and common schema values, no pilot
# observations. Its bytes are part of the format. Retain them for old journals
# even if a new dictionary is introduced in the future.
_TRACE_V1 = (
    b'["mirage-data-v1",["mapping",[["event","attempt"],["attempt",["record",'
    b'"AttemptRecord",{"phases":["tuple",["backward","prepare","forward",'
    b'"alias_reconstruction","inspect","validate"]],"backward":["tuple",[["record",'
    b'"StepRecord",{"index":0,"params":["mapping",[]],"after":["record",'
    b'"RepresentationState",{"shape":["tuple",[]],"dtype":["torch","torch.float32"],'
    b'"device":["device","cpu"],"layout":["torch","torch.strided"],"stride":["tuple",'
    b'[]],"storage_offset":0,"storage_nbytes":4,"data_ptr_alignment":64,'
    b'"storage_data_ptr_alignment":64,"is_contiguous":true,'
    b'"is_channels_last_contiguous":false,"is_channels_last_3d_contiguous":false,'
    b'"is_pinned":false,"is_view":false,"has_internal_overlap":false,'
    b'"is_non_overlapping_and_dense":true,"is_conj":false,"is_neg":false,'
    b'"requires_grad":false,"is_leaf":true,"grad_fn_type":null,"relationships":['
    b'"mapping",[]]}]}]]],"shared_prefix":0,"forward":["tuple",[]],'
    b'"source_state":null,"candidate_state":null,"failure":["record","FailureInfo",'
    b'{"phase":"backward","category":"no_candidates","reason":"","failed_step":0,'
    b'"exception_type":null}]}]],["candidate",null],["alias_work",0]]]]['
    b'"mirage-data-v1",["mapping",[["event","issue"],["reservation",["tuple",[['
    b'"tuple",[["op","view"],["op","transpose"]]],["record","GuidanceDecision",'
    b'{"selected":["tuple",[]],"ties":1}]]]],["summary",["mapping",[["reservation",'
    b'""]]]],["primary_seed",0],["strategy_seed",42],["initial",["record",'
    b'"RepresentationState",'
)


def compress_trace(data: bytes) -> bytes:
    """Compress a single search record without depending on earlier events."""
    stream = zlib.compressobj(level=1, zdict=_TRACE_V1)
    return stream.compress(data) + stream.flush()


def decode_payload(data: bytes) -> bytes:
    """Read dictionary and ordinary zlib frames, including prior pilot journals."""
    if len(data) < 2 or not data[1] & 0x20:  # zlib FDICT flag
        return zlib.decompress(data)
    stream = zlib.decompressobj(zdict=_TRACE_V1)
    decoded = stream.decompress(data)
    if not stream.eof or stream.unused_data:
        raise OSError("invalid compressed trace")
    return decoded


# Separate high bytes only for large buffers where ordinary DEFLATE finds
# little repetition. The leading zero cannot start a zlib stream. Raw buffers
# are addressed by the logical digest and never undergo format detection.
_PLANES = b"\x00B8\x01"
_ZERO_WORDS = b"\x00Z4\x01"
_WORDS_PER_PAGE = 1 << 20
_HEADER = struct.Struct(">4sI")
_MIN_PLANES = 1 << 20
_MAX_PLANES = 32 << 20


def _huffman(data: bytes) -> bytes:
    writer = zlib.compressobj(1, strategy=zlib.Z_HUFFMAN_ONLY)
    return writer.compress(data) + writer.flush()


def _pack_planes(data: bytes, sample: bytes) -> bytes:
    # Float64 upstream vectors often have six high-entropy mantissa bytes
    # and two biased bytes per word. The split is reversible for *any* bits.
    # The sample just avoids work. Check the size of the actual result too.
    probe = sample[6::8] + sample[7::8]
    if len(_huffman(probe)) * 4 >= len(probe) * 3:
        return data
    high = _huffman(data[6::8] + data[7::8])
    # Require at least a quarter off the two high planes (1/16 overall).
    # A favorable sample can hide otherwise incompressible data.
    if (len(high) + _HEADER.size) * 16 >= 3 * len(data):
        return data
    return b"".join(
        [_HEADER.pack(_PLANES, len(data)), *(data[i::8] for i in range(6)), high]
    )


def _unpack_planes(data: bytes) -> bytes:
    if len(data) < _HEADER.size:
        raise OSError("truncated byte-plane header")
    _, size = _HEADER.unpack_from(data)
    if not _MIN_PLANES <= size <= _MAX_PLANES or size % 8:
        raise OSError("invalid byte-plane size")
    n = size // 8
    body = memoryview(data)[_HEADER.size :]
    decoder = zlib.decompressobj()
    try:
        high = decoder.decompress(body[6 * n :], 2 * n + 1)
    except zlib.error as exc:
        raise OSError("corrupt byte-plane data") from exc
    if len(high) != 2 * n or not decoder.eof or decoder.unused_data:
        raise OSError("invalid byte-plane stream")
    raw = bytearray(size)
    for i in range(6):
        raw[i::8] = body[i * n : (i + 1) * n]
    raw[6::8] = high[:n]
    raw[7::8] = high[n:]
    return bytes(raw)


def _pack_zero_words(data: bytes) -> bytes | None:
    """Drop every second 32-bit word only if all its bits are zero."""
    import numpy as np

    pairs = np.frombuffer(data, dtype=np.uint32).reshape(-1, 2)
    with io.BytesIO() as stream:
        stream.write(_ZERO_WORDS)
        for start in range(0, len(pairs), _WORDS_PER_PAGE):
            page = pairs[start : start + _WORDS_PER_PAGE]
            if np.count_nonzero(page[:, 1]):
                # Even negative floating point zero must retain its sign.
                return None
            stream.write(np.ascontiguousarray(page[:, 0]).tobytes())
        return stream.getvalue()


def _unpack_zero_words(data: bytes) -> bytes:
    """Derive the full length from the body, including for buffers above 4 GiB."""
    import numpy as np

    size = len(data) - len(_ZERO_WORDS)
    if size <= 0 or size % 4:
        raise OSError("invalid zero-word snapshot")
    words = np.frombuffer(data, dtype=np.uint32, offset=len(_ZERO_WORDS))
    page = np.zeros((min(len(words), _WORDS_PER_PAGE), 2), dtype=np.uint32)
    with io.BytesIO() as stream:
        for start in range(0, len(words), _WORDS_PER_PAGE):
            src = words[start : start + _WORDS_PER_PAGE]
            page[: len(src), 0] = src
            stream.write(page[: len(src)].tobytes())
        return stream.getvalue()


def _encode(data: bytes, *, planes: bool = False) -> bytes:
    """Avoid a full compression pass for large, nearly incompressible buffers."""
    if len(data) > 256 * 1024:
        split = (
            planes and _MIN_PLANES <= len(data) <= _MAX_PLANES and len(data) % 8 == 0
        )
        large = planes and len(data) > _MAX_PLANES and len(data) % 8 == 0
        mid = len(data) // 2
        if split or large:
            mid -= mid % 8
        sample = data[:4096] + data[mid : mid + 4096] + data[-4096:]
        ratio = len(zlib.compress(sample, 1)) / len(sample)
        if ratio >= 0.9:
            return _pack_planes(data, sample) if split else data
        if large and ratio >= 0.5 and not any(any(sample[i::8]) for i in range(4, 8)):
            packed = _pack_zero_words(data)
            if packed is not None:
                return packed
    encoded = zlib.compress(data, 1)
    return encoded if len(encoded) < len(data) else data


class Blobs:
    """One verified content index per item, with an optional single writer-side byte comparison."""

    def __init__(self, root: Path):
        self.root = root
        self.locations: dict[str, str | tuple[str, int, int]] = {}
        self.recent: tuple[bytes, str] | None = None

    def prepare(
        self,
        category: str,
        data: bytes,
        additions: dict[str, str],
        stage: Callable[[str, bytes], None],
        *,
        payload: bool = False,
        streaming: bool = False,
    ) -> str:
        """Return the stable logical name, staging only the first copy."""
        # Repeated layout variants often have identical logical bytes. Compare
        # the full immutable value, never a pointer, a sample or a tensor version.
        if streaming and type(data) is bytes and 2**20 <= len(data) <= 96 * 2**20:
            if self.recent is not None and self.recent[0] == data:
                digest = self.recent[1]
            else:
                digest = sha(data)
                self.recent = data, digest
        else:
            digest = sha(data)
        if digest not in self.locations and digest not in additions:
            if len(data) <= INLINE_LIMIT:
                additions[digest] = ":" + base64.b64encode(data).decode("ascii")
            else:
                # Metadata payloads have already been compressed by the journal.
                stored = data if payload else _encode(data, planes=streaming)
                physical = digest if stored is data else sha(stored)
                name = f"{category}/{physical}"
                stage(name, stored)
                additions[digest] = name
        return f"{category}/{digest}"

    def register(
        self,
        additions: dict[str, str],
        log: str,
        start: int,
        line: bytes,
    ) -> None:
        """Index locations only after publication or during verified recovery."""
        stop = len(line)
        for digest, value in reversed(additions.items()):
            if digest in self.locations:
                raise OSError("duplicate buffer definition")
            if value.startswith(":"):
                # Canonical JSON ends with the blobs mapping. Base64 needs no
                # escaping, so a pread can fetch just this buffer on replay.
                prefix = f'"{digest}":":'.encode()
                position = line.rfind(prefix, 0, stop)
                stop = position
                if position < 0:
                    raise OSError("missing inline buffer")
                self.locations[digest] = (
                    log,
                    start + position + len(prefix),
                    len(value) - 1,
                )
            else:
                self.locations[digest] = value

    def read(
        self,
        digest: str,
        logs: Mapping[str, BinaryIO],
        read_file: Callable[[str], bytes],
    ) -> bytes:
        """Verify a lazily loaded snapshot, including its uncompressed bytes."""
        ref = self.locations[digest]
        if isinstance(ref, str):
            data = read_file(ref)
            if ref.endswith("/" + digest):
                return data
            if data.startswith(_PLANES):
                data = _unpack_planes(data)
            elif data.startswith(_ZERO_WORDS):
                data = _unpack_zero_words(data)
            else:
                data = zlib.decompress(data)
        else:
            log, start, size = ref
            if log in logs and not logs[log].closed:
                line = os.pread(logs[log].fileno(), size, start)
            else:
                with (self.root / f"{log}.jsonl").open("rb") as stream:
                    stream.seek(start)
                    line = stream.read(size)
            data = base64.b64decode(line, validate=True)
        if sha(data) != digest:
            raise OSError("corrupt compact snapshot")
        return data


def manifest(
    entry: Mapping[str, Any],
    log: str,
    line: bytes,
    previous: str,
    offsets: dict[str, int],
    *,
    streaming: bool = False,
) -> dict[str, Any]:
    """Build the same manifest during publication and sequential verification."""
    return {
        "format": STREAM if streaming else FORMAT,
        "sequence": entry["sequence"],
        "previous": previous,
        "generation": entry["generation"],
        "log": log,
        "checksum": sha(line),
        "offsets": offsets,
        "artifacts": sorted(
            v for v in entry["blobs"].values() if not v.startswith(":")
        ),
    }
