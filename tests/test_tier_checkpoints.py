"""Parallel FR-5–7. Exact large checkpoint buffers within the original time limit."""

import zlib

import numpy as np
import pytest

from mirage.storage import compact
from mirage.storage.journal import FileJournal
from mirage.storage.wire import sha


def _words() -> bytes:
    # Just above the byte-plane ceiling, with an odd number of complex values.
    x = np.zeros(((33 << 17) + 1, 2), dtype=np.uint32)
    x[:, 0] = np.random.default_rng(42).integers(0, 2**32, len(x), dtype=np.uint32)
    x[:4, 0] = [0x80000000, 0x7FC01234, 0x7F800001, 1]
    return x.tobytes()


def _load(tmp_path, logical: bytes, stored: bytes):
    blobs = compact.Blobs(tmp_path)
    digest = sha(logical)
    blobs.locations[digest] = "outputs/" + sha(stored)
    return blobs.read(digest, {}, lambda _: stored)


def test_no_monolithic_deflate_for_empty_upper_words(tmp_path, monkeypatch):
    """FR-5/7. The zero upper half can be elided only after complete verification."""
    raw = _words()
    original = zlib.compress

    def bounded(data, *args, **kwargs):
        assert len(data) < 1 << 20
        return original(data, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(zlib, "compress", bounded)
        encoded = compact._encode(raw, planes=True)
    assert len(encoded) <= len(raw) // 2 + 64
    assert _load(tmp_path, raw, encoded) == raw
    for broken in (encoded[:-1], encoded[:-1] + bytes([encoded[-1] ^ 1])):
        with pytest.raises(OSError):
            _load(tmp_path, raw, broken)


def test_retain_negative_zero_outside_samples(tmp_path):
    """FR-6. A single unseen sign bit must survive, including reads of old frames."""
    raw = bytearray(_words())
    raw[-65537] = 0x80
    data = bytes(raw)
    assert _load(tmp_path, data, compact._encode(data, planes=True)) == data
    assert _load(tmp_path, data, zlib.compress(data, 1)) == data


def test_streamed_checkpoint_large_complex_alias(tmp_path):
    """FR-6/7 E2E. Reopen an immutable snapshot with exact words and shared views."""
    raw = _words()
    x = np.frombuffer(raw, dtype="<c8")
    key = ("executions", "view")
    with FileJournal(tmp_path, "a", streaming=True) as writer:
        writer.commit(key, {"event": "device_end", "views": (x, x[2::3], x)})
        ref = writer._blobs.locations[sha(raw)]
        assert isinstance(ref, str)
        assert (tmp_path / ref).stat().st_size <= len(raw) // 2 + 64
    with FileJournal(tmp_path, "b", readonly=True) as reader:
        record = reader.load(key)
        assert record is not None
        first, second, last = record["views"]
        assert first is last and np.shares_memory(first, second)
        assert first.tobytes() == raw and second.tobytes() == x[2::3].tobytes()
