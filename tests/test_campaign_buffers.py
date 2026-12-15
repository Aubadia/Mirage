"""Parallel FR-4/6/7, INV-2. Only immutable bytes may be coalesced after completion."""

import hashlib
import os
import random
import shutil

import pytest
import torch

from mirage.cluster import scheduler
from mirage.cluster.campaign import Item
from mirage.storage.journal import FileJournal

_PAYLOAD = random.Random(42).randbytes(270_012)
_DIGEST = hashlib.sha256(_PAYLOAD).hexdigest()
_RECORD = ("executions", "sample")


def _finish(root, item, *, streaming=True, done=True):
    path = root / "items" / item.item_id()
    meta = {"campaign": "frozen", "item": item.item_id(), "status": "completed"}
    with FileJournal(path, "fresh", streaming=streaming, compact=True) as j:
        j.commit(("executions", "binding"), {"event": "binding", "summary": meta})
        j.commit(
            _RECORD,
            {
                "event": "sample",
                "value": torch.frombuffer(bytearray(_PAYLOAD), dtype=torch.uint8),
            },
        )
        j.commit(
            ("exploration", "seed"), {"event": "seed", "value": item.configuration}
        )
        if done:
            j.finalize(meta)
    return path


def _check(root, item):
    return scheduler._complete(
        root / "items" / item.item_id(), item, "frozen", pool=root / ".buffers"
    )


def test_completed_items_share_no_state(tmp_path):
    """E2E FR-7. A finalized item remains self-contained after deleting the index and peers."""
    first = Item("2.7.1", "mirage", "torch.mm")
    second = Item("2.15.0", "mirage-random", "torch.mm")
    a, b = (_finish(tmp_path, i) for i in (first, second))
    old = {p: p.read_bytes() for d in (a, b) for p in d.rglob("*") if p.is_file()}
    paths = [d / "outputs" / _DIGEST for d in (a, b)]
    assert not paths[0].samefile(paths[1])
    for item in (first, second, first, second):
        assert _check(tmp_path, item)
    assert paths[0].samefile(paths[1])
    assert not paths[0].stat().st_mode & 0o222
    assert old == {
        p: p.read_bytes() for d in (a, b) for p in d.rglob("*") if p.is_file()
    }
    for name in (
        "item.json",
        "DONE",
        "executions.jsonl",
        "exploration.jsonl",
        "checkpoints/history",
    ):
        assert not (a / name).samefile(b / name)
    shutil.rmtree(a)
    shutil.rmtree(tmp_path / ".buffers")
    with FileJournal(b, "read", readonly=True) as j:
        j.verify_binding(second.item_id(), "frozen")
        assert j.finalized()
        saved = j.load(_RECORD)
        assert saved
        saved["value"].zero_()
        again = j.load(_RECORD)
        seed = j.load(("exploration", "seed"))
        assert again and again["value"].numpy().tobytes() == _PAYLOAD
        assert seed and seed["value"] == second.configuration


def test_skip_active_old_or_unbound(tmp_path):
    """FR-4/6. No changes for live items, read-only status checks or earlier formats."""
    live = Item("2.15.0", "mirage", "torch.mm")
    older = Item("2.7.1", "mirage", "torch.mm")
    other = Item("2.15.0", "centaur", "torch.mm")
    a = _finish(tmp_path, live, done=False)
    b = _finish(tmp_path, older, streaming=False)
    c = _finish(tmp_path, other)
    assert not _check(tmp_path, live)
    assert _check(tmp_path, older)
    assert scheduler._complete(c, other, "frozen")
    with pytest.raises(ValueError, match="binding"):
        scheduler._complete(c, live, "frozen", pool=tmp_path / ".buffers")
    assert not (tmp_path / ".buffers").exists()
    assert all((d / "outputs" / _DIGEST).stat().st_nlink == 1 for d in (a, b, c))


@pytest.mark.parametrize("failure", ["content", "symlink", "unsupported", "replace"])
def test_pool_is_disposable(tmp_path, failure, monkeypatch):
    """D5. A bad index or unavailable filesystem optimization never changes the source."""
    first = Item("2.7.1", "mirage", "torch.mm")
    second = Item("2.7.1", "mirage-bandit-1", "torch.mm")
    _finish(tmp_path, first)
    b = _finish(tmp_path, second)
    assert _check(tmp_path, first)
    pool = tmp_path / ".buffers"
    (ref,) = pool.rglob(_DIGEST)
    src = b / "outputs" / _DIGEST
    inode = src.stat().st_ino

    def fail(*a, **kw):
        raise OSError("unavailable")

    if failure in ("content", "symlink"):
        ref.unlink()
        if failure == "content":
            ref.write_bytes(bytes(len(_PAYLOAD)))
            ref.chmod(0o400)
        else:
            ref.symlink_to(src)
    elif failure == "unsupported":
        monkeypatch.setattr(os, "link", fail)
    else:
        monkeypatch.setattr(os, "replace", fail)
    assert _check(tmp_path, second)
    assert src.stat().st_ino == inode and not src.is_symlink()
    assert src.read_bytes() == _PAYLOAD
    assert [p for p in (b / "outputs").iterdir() if p.name.startswith(".")] == []
    with FileJournal(b, "check", readonly=True) as j:
        assert j.finalized()


def test_invalid_committed_file_is_never_repaired_from_pool(tmp_path):
    """INV-5. A corrupted committed prefix blocks even if exact bytes exist in another item."""
    a = Item("2.15.0", "mirage", "torch.mm")
    b = Item("2.7.1", "mirage", "torch.mm")
    _finish(tmp_path, a)
    assert _check(tmp_path, a)
    damaged = _finish(tmp_path, b) / "outputs" / _DIGEST
    damaged.write_bytes(b"changed")
    with pytest.raises(OSError, match="corrupt"):
        _check(tmp_path, b)
    assert damaged.read_bytes() == b"changed"


def test_skip_completed_item_while_worker_holds_lease(tmp_path):
    """FR-4 INV-2. The final worker can still be inside the writer context after DONE."""
    item = Item("2.15.0", "mirage", "torch.mm")
    d = tmp_path / "items" / item.item_id()
    summary = {"item": item.item_id(), "campaign": "frozen", "status": "completed"}
    buffer = d / "outputs" / _DIGEST
    with FileJournal(d, "worker", streaming=True) as j:
        j.commit(_RECORD, {"event": "sample", "value": _PAYLOAD})
        j.finalize(summary)
        before = buffer.stat().st_mode
        assert _check(tmp_path, item)
        assert not (tmp_path / ".buffers").exists()
        assert buffer.stat().st_mode == before and buffer.stat().st_nlink == 1
    assert _check(tmp_path, item)
    assert buffer.stat().st_nlink == 2
