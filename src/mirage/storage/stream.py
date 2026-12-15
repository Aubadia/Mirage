"""Lossless block compression for campaign JSONL logs (Parallel D4–5).

Each line contains a reset bit, a flushed raw DEFLATE fragment in base64,
and an optional mapping of new buffer definitions. Dictionaries are local
to one log and one writer. A reader can stop at *any* committed line and
can seek to a payload by inflating from its block's first line.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from mirage.contracts import canonical
from mirage.storage.wire import sha

# Bound random-access work by uncompressed bytes. A single larger record
# (a primary and its strategy, for example) gets its own block.
_BLOCK = 256 * 1024
_CLOCKS = struct.Struct(">dd")


class Blocks:
    """Encode and index one item's three independent logs without storing bodies."""

    def __init__(self, root: Path):
        self.root = root
        self._writers: dict[str, Any] = {}
        self._readers: dict[str, Any] = {}
        self._sizes: dict[str, int] = {}
        self._cursor: dict[str, tuple[int, int, Any]] = {}
        self._starts: dict[str, int] = {}
        self._locations: dict[str, tuple[str, int, int]] = {}

    def encode(self, log: str, event: dict[str, Any], payload: bytes) -> bytes:
        """Produce one complete JSON line, including all input needed after a crash."""
        header = canonical(
            [
                event["key"],
                event["generation"],
                event["owner"],
                event["event"],
                event["elapsed"],
                event["summary"],
            ]
        ).encode()
        body = (
            _CLOCKS.pack(event["time"], event["checkpoint_seconds"])
            + header
            + b"\n"
            + payload
        )
        blobs = event["blobs"]
        suffix = b"," + canonical(blobs).encode() if blobs else b""
        cost = len(body) + len(suffix)
        size = self._sizes.get(log, 0)
        reset = not size or size + cost > _BLOCK
        if reset:
            self._writers[log] = zlib.compressobj(level=5, wbits=-15)
            size = 0
        writer = self._writers[log]
        self._sizes[log] = size + cost
        fragment = writer.compress(body) + writer.flush(zlib.Z_SYNC_FLUSH)
        prefix = b'[1,"' if reset else b'[0,"'
        return prefix + base64.b64encode(fragment) + b'"' + suffix + b"]\n"

    def decode(self, log: str, seq: int, line: bytes) -> dict[str, Any]:
        """Recover typed event metadata from a sequential, verified prefix."""
        try:
            data = json.loads(line)
            if data[0] == 1:
                self._readers[log] = zlib.decompressobj(wbits=-15)
            elif data[0] != 0:
                raise ValueError("bad dictionary marker")
            body = self._readers[log].decompress(
                base64.b64decode(data[1], validate=True)
            )
            stamp, seconds = _CLOCKS.unpack_from(body)
            meta, payload = body[_CLOCKS.size :].split(b"\n", 1)
            key, generation, owner, tag, elapsed, summary = json.loads(meta)
        except (
            zlib.error,
            struct.error,
            KeyError,
            ValueError,
            IndexError,
            TypeError,
        ) as exc:
            raise OSError("invalid compressed journal record") from exc
        category = "replay" if log == "exploration" else "outputs"
        return {
            "sequence": seq,
            "key": key,
            "generation": generation,
            "owner": owner,
            "time": stamp,
            "checkpoint_seconds": seconds,
            "event": tag,
            "elapsed": elapsed,
            "summary": summary,
            "payload": f"{category}/{sha(payload)}",
            "blobs": data[2] if len(data) == 3 else {},
        }

    def register(self, name: str, log: str, start: int, line: bytes) -> None:
        """Index the compressed byte range only after the manifest has been checked."""
        if line.startswith(b"[1,"):
            self._starts[log] = start
        self._locations[name] = (log, self._starts[log], start + len(line))

    def read(self, name: str, logs: Mapping[str, BinaryIO]) -> bytes:
        """Inflate a bounded prefix and check the requested wire bytes again."""
        log, block, end = self._locations[name]
        # Pop before advancing. A failed or short read cannot pollute a later
        # lookup. Keep only one inflater per log, and never cache tensor bytes.
        prior = self._cursor.pop(log, None)
        if prior and prior[0] == block and prior[1] < end:
            _, start, decoder = prior
        else:
            start = block
            decoder = zlib.decompressobj(wbits=-15)
        if log in logs and not logs[log].closed:
            data = os.pread(logs[log].fileno(), end - start, start)
        else:
            with (self.root / f"{log}.jsonl").open("rb") as stream:
                stream.seek(start)
                data = stream.read(end - start)
        if len(data) != end - start or not data.endswith(b"\n"):
            raise OSError("truncated compressed journal block")
        body = b""
        try:
            for line in data.splitlines():
                # The optional blob mapping follows the quoted fragment.
                fragment = line.split(b'"', 2)[1]
                body = decoder.decompress(base64.b64decode(fragment, validate=True))
            payload = body[_CLOCKS.size :].split(b"\n", 1)[1]
        except (zlib.error, ValueError, IndexError) as exc:
            raise OSError("invalid compressed journal block") from exc
        if not name.endswith("/" + sha(payload)):
            raise OSError("corrupt compressed payload")
        self._cursor[log] = (block, end, decoder)
        return payload
