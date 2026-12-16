"""Parallel execution FR-3, FR-5–7. Preserve exact snapshots across large inputs."""

from typing import Any, cast

import numpy as np
import pytest
import torch

from mirage.storage import wire
from mirage.storage.journal import FileJournal


class GuardedArray(np.ndarray):
    """Fail on the long uninterruptible array copy measured on the H200 host."""

    __module__ = "numpy"

    def tobytes(self, *args, **kwargs):
        raise AssertionError("entire array copied in one operation")


def _array(order: str):
    x = cast(Any, np.ndarray.__new__)(GuardedArray, (11, 7), dtype=">f8", order=order)
    x[...] = np.arange(77).reshape(x.shape)
    x[1, 2] = -0.0
    return x


def _inputs(x) -> dict[str, Any]:
    return {"view": x[::-1, 1::2], "original": x, "again": x}


@pytest.mark.parametrize("order", ["C", "F"])
def test_source_digest_and_private_copy(monkeypatch, order):
    """FR-3/5. Digest the source and copy for a call without a monolithic copy."""
    x = _array(order)
    plain = _inputs(np.array(x, copy=True, order=order))
    expected = wire.sha(wire.pack(plain))
    expected_replay = wire.pack(plain, put=wire.sha)
    monkeypatch.setattr(wire, "_BINARY_PAGE", 24)
    original = _inputs(x)
    assert wire.packed_sha(original) == expected
    assert wire.pack(original, put=wire.sha) == expected_replay
    copied = wire.copy_inputs(original)
    assert wire.sha(wire.pack(copied)) == expected
    assert copied["again"] is copied["original"]
    assert copied["view"].strides == original["view"].strides
    assert not np.shares_memory(copied["original"], x)
    copied["view"][0, 0] = 42
    assert copied["original"][-1, 1] == 42 and x[-1, 1] == 71


def test_checkpoint_retains_immutable_buffers(tmp_path, monkeypatch):
    """FR-6/7 E2E. A streamed checkpoint survives source writes and worker exit."""
    x = _array("F")
    t = torch.arange(125, dtype=torch.float32)
    group = dict(_inputs(x), tensors=(t, t[3::2], t))
    expected = wire.pack(
        dict(_inputs(np.array(x, order="F")), tensors=group["tensors"])
    )
    monkeypatch.setattr(wire, "_BINARY_PAGE", 24)
    captured: list[bytes] = []

    def capture(data: bytes) -> str:
        assert type(data) is bytes
        captured.append(data)
        return wire.sha(data)

    tree = wire.pack(group, put=capture)
    key = ("executions", "input")
    with FileJournal(tmp_path, "a", streaming=True) as journal:
        journal.commit(key, {"event": "input", "summary": {}, "group": group})
    x.fill(99)
    t.zero_()
    index = {wire.sha(b): b for b in captured}
    assert (
        len(index) == 2 and wire.pack(wire.unpack(tree, index.__getitem__)) == expected
    )
    with FileJournal(tmp_path, "b", readonly=True, streaming=True) as journal:
        saved = journal.load(key)
        assert saved is not None
        restored = cast(Any, saved["group"])
        assert wire.pack(restored) == expected
        a, view, b = restored["tensors"]
        assert a is b and a.untyped_storage() is view.untyped_storage()
        assert view.stride() == (2,) and view.storage_offset() == 3
