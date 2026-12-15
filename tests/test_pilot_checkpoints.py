"""Parallel FR-4/6/7 D5. Two alternating checksummed manifests for burst writes."""

import json
import os

import pytest

from mirage.storage import journal
from mirage.storage.journal import FileJournal


def key(i):
    return ("exploration", "attempt", str(i))


def test_visible_commits_and_bounded_renames(tmp_path, monkeypatch):
    """D5. Every ack is readable, including while a long search is open."""
    replaced = []
    original = journal.atomic_json

    def counted(path, value):
        if path.name == "HEAD":
            replaced.append(value["sequence"])
        original(path, value)

    monkeypatch.setattr(journal, "atomic_json", counted)
    with FileJournal(tmp_path, "worker", compact=True) as w:
        for i in range(65):
            w.commit(key(i), {"n": i})
            with FileJournal(tmp_path, "reader", readonly=True) as r:
                assert r.load(key(i)) == {"n": i}
                assert [e["sequence"] for e in r.events()] == list(range(1, i + 2))
        assert len(replaced) <= 2
        assert (tmp_path / "checkpoints/heads").stat().st_size <= 8192
    with FileJournal(tmp_path, "replacement") as w:
        w.commit(("executions", "first"), {"event": "start"})
        w.commit(("executions", "last"), {"event": "end"})
        w.finalize({"status": "completed"})
    with FileJournal(tmp_path, "check", readonly=True) as j:
        assert j.finalized() and len(list(j.entries())) == 68


@pytest.mark.parametrize("previous", [1, 2, 3, 4])
def test_interrupted_page_never_discards_prior_commit(tmp_path, monkeypatch, previous):
    """FR-6. An incomplete page cannot overwrite the most recent valid one."""
    with FileJournal(tmp_path, "run", compact=True) as w:
        for i in range(previous):
            w.commit(key(i), {"n": i})
        pwrite = os.pwrite

        def tear(fd, data, pos):
            pwrite(fd, data[:17], pos)
            raise OSError("torn manifest")

        with monkeypatch.context() as m:
            m.setattr(os, "pwrite", tear)
            with pytest.raises(OSError, match="torn manifest"):
                w.commit(key(previous), {"n": previous})
    with FileJournal(tmp_path, "reader", readonly=True) as r:
        assert [v["n"] for k, v in r.entries()] == list(range(previous))
    with FileJournal(tmp_path, "recover") as w:
        w.commit(key(previous), {"n": previous})
        w.commit(key(previous + 1), {"n": previous + 1})
    with FileJournal(tmp_path, "reader", readonly=True) as r:
        assert [v["n"] for k, v in r.entries()] == list(range(previous + 2))


@pytest.mark.parametrize("damage", ["missing", "rollback", "corrupt"])
def test_committed_page_is_required(tmp_path, damage):
    """FR-7. A newer durable mirror rules out fallback to an older page."""
    pages = tmp_path / "checkpoints/heads"
    with FileJournal(tmp_path, "a", compact=True) as w:
        for i in range(4):
            w.commit(key(i), {"n": i})
        old = pages.read_bytes()
        w.commit(key(4), {"n": 4})
    log = tmp_path / "exploration.jsonl"
    expected = log.read_bytes()
    if damage == "missing":
        pages.unlink()
    elif damage == "rollback":
        pages.write_bytes(old)
    else:
        pages.write_bytes(b"?" * 8192)
    for mode in (True, False):
        with pytest.raises(OSError), FileJournal(tmp_path, "recovery", readonly=mode):
            pytest.fail("committed evidence could be rolled back")
    assert log.read_bytes() == expected


def test_page_before_index_fsync_and_next_generation(tmp_path, monkeypatch):
    """FR-6. Crash after publication but before confirmation advances once."""
    with FileJournal(tmp_path, "one", compact=True) as j:
        j.commit(key(0), {"n": 0})
        original = journal._append

        def fail(stream, offset, data):
            if str(stream.name).endswith("history"):
                raise OSError("before mirror")
            original(stream, offset, data)

        with monkeypatch.context() as m:
            m.setattr(journal, "_append", fail)
            with pytest.raises(OSError, match="before mirror"):
                j.commit(key(1), {"n": 1})
    with FileJournal(tmp_path, "two") as j:
        assert j.load(key(1)) == {"n": 1}
        j.commit(key(1), {"n": 1})
        j.commit(key(2), {"n": 2})
        j.commit(key(3), {"n": 3})
    with FileJournal(tmp_path, "three", readonly=True) as j:
        assert [v["n"] for _, v in j.entries()] == list(range(4))
        assert [e["owner"] for e in j.events()] == ["one", "one", "two", "two"]


def test_wide_manifest_and_switches(tmp_path):
    """FR-7. Large immutable attachments and all three logs survive rotation."""
    records = [
        (("exploration", "a"), {"event": "issue"}),
        (
            ("exploration", "b"),
            {"event": "attempt", "raw": [os.urandom(32769) for _ in range(62)]},
        ),
        (("exploration", "c"), {"event": "report"}),
        (("executions", "a"), {"event": "device_start"}),
        (("executions", "b"), {"event": "device_entered"}),
        (("comparisons", "c"), {"event": "co_end"}),
        (("comparisons", "d"), {"event": "ro_end"}),
    ]
    with FileJournal(tmp_path, "one", compact=True) as j:
        for k, v in records:
            j.commit(k, v)
            with FileJournal(tmp_path, "read", readonly=True) as r:
                assert r.load(k) == v
    with FileJournal(tmp_path, "two") as j:
        assert list(j.entries()) == records
        j.finalize({"status": "completed"})
    assert (
        json.loads((tmp_path / "checkpoints/HEAD").read_bytes())["sequence"]
        == len(records) + 1
    )


@pytest.mark.parametrize("rotate", [True, False])
def test_read_while_multiple_heads_advance(tmp_path, monkeypatch, rotate):
    """FR-7. Don't compare an advanced head with an older mirror lower bound."""
    with FileJournal(tmp_path, "live", compact=True) as w:
        w.commit(key(0), {"n": 0})
        read = journal.layout.read_head
        calls = 0

        def crossed(folder):
            nonlocal calls
            calls += 1
            if calls == 1:
                head = read(folder)
                w.commit(key(1), {"n": 1})
                return head
            if calls == 2:
                k = ("executions", "switch") if rotate else key(2)
                w.commit(k, {"n": 2})
                w.commit(key(3), {"n": 3})
            return read(folder)

        monkeypatch.setattr(journal.layout, "read_head", crossed)
        with FileJournal(tmp_path, "reader", readonly=True) as r:
            assert [v["n"] for _, v in r.entries()] == [0, 1, 2, 3]


@pytest.mark.parametrize("field", ["item", "campaign"])
def test_finalized_rechecks_reader_binding(tmp_path, field):
    """FR-7. A new DONE cannot switch a verified reader to another item or run."""
    summary = {"item": "expected", "campaign": "run", "status": "completed"}
    with FileJournal(tmp_path, "reader", readonly=True) as r:
        r.verify_binding("expected", "run")
        with FileJournal(tmp_path, "worker", compact=True) as w:
            w.finalize({**summary, field: "foreign"})
        for _ in range(2):
            with pytest.raises(ValueError, match="binding"):
                r.finalized()


def test_replaced_claim_rejects_cached_writer(tmp_path):
    """FR-4. Retaining an open descriptor cannot hide a new lease generation."""
    with FileJournal(tmp_path, "worker", compact=True) as w:
        w.commit(key(0), {"n": 0})
        journal.atomic_json(tmp_path / "claim", {"generation": "newer"})
        with pytest.raises(RuntimeError, match="stale"):
            w.commit(key(1), {"n": 1})
    with FileJournal(tmp_path, "reader", readonly=True) as r:
        assert list(r.entries()) == [(key(0), {"n": 0})]


def test_orphaned_pages_block_destructive_recovery(tmp_path):
    """FR-7. A nonempty page file proves that an anchor existed previously."""
    with FileJournal(tmp_path, "worker", compact=True) as j:
        j.commit(key(0), {"n": 0})
        j.commit(key(1), {"n": 1})
    for name in ("HEAD", "history"):
        (tmp_path / "checkpoints" / name).unlink()
    log = tmp_path / "exploration.jsonl"
    before = log.read_bytes()
    for mode in (True, False):
        with pytest.raises(OSError), FileJournal(tmp_path, "again", readonly=mode):
            pytest.fail("accepted a committed log without an anchor")
        assert log.read_bytes() == before


def test_publish_mutex_is_held_until_handoff(tmp_path, monkeypatch):
    """FR-4 D5. Claims and all publication points stay under one exclusive lock."""
    lock = journal.fcntl
    observed = []

    def probe():
        with (tmp_path / ".publish").open("r+b") as competing:
            with pytest.raises(BlockingIOError):
                lock.flock(competing, lock.LOCK_EX | lock.LOCK_NB)
            observed.append(True)

    publish = journal.atomic_json

    def verify(path, data):
        probe()
        publish(path, data)

    monkeypatch.setattr(journal, "atomic_json", verify)
    with FileJournal(tmp_path, "active", compact=True) as j:
        for i in range(4):
            j.commit(key(i), {"n": i})
            probe()
        j.finalize({"status": "completed"})
        probe()
    assert len(observed) >= 9
    with (tmp_path / ".publish").open("r+b") as competing:
        lock.flock(competing, lock.LOCK_EX | lock.LOCK_NB)


def test_publish_mutex_released_when_writer_fails(tmp_path, monkeypatch):
    """FR-6. Release both locks on a failed enter and a failed page write."""
    with monkeypatch.context() as m:

        def fail(*args):
            raise OSError("claim failed")

        m.setattr(journal, "atomic_json", fail)
        with (
            pytest.raises(OSError, match="claim failed"),
            FileJournal(tmp_path, "bad", compact=True),
        ):
            pytest.fail("opened with an uncommitted claim")
    with FileJournal(tmp_path, "recover", compact=True) as j:
        j.commit(key(0), {"n": 0})
        with monkeypatch.context() as m:
            m.setattr(os, "pwrite", lambda *args: 0)
            with pytest.raises(OSError, match="short checkpoint"):
                j.commit(key(1), {"n": 1})
    with FileJournal(tmp_path, "next") as j:
        assert list(j.entries()) == [(key(0), {"n": 0})]


def test_cached_directory_metadata_cannot_hide_frames(tmp_path, monkeypatch):
    """D5. A remote stat may lag behind the bytes visible when reopening a file."""
    history = tmp_path / "checkpoints/history"
    with FileJournal(tmp_path, "active", compact=True) as w:
        w.commit(key(0), {"n": 0})
        cached = history.stat()
        for i in range(1, 7):
            w.commit(key(i), {"n": i})
        stat = type(history).stat

        def delayed(path, *args, **kwargs):
            return cached if path == history else stat(path, *args, **kwargs)

        monkeypatch.setattr(type(history), "stat", delayed)
        with FileJournal(tmp_path, "read", readonly=True) as j:
            assert [v["n"] for _, v in j.entries()] == list(range(7))


def test_anchor_moves_before_pages_are_read(tmp_path, monkeypatch):
    """FR-7. An anchor rotation cannot make the last confirmed head go backwards."""
    anchor = tmp_path / "checkpoints/HEAD"
    with FileJournal(tmp_path, "live", compact=True) as w:
        w.commit(key(0), {"n": 0})
        w.commit(key(1), {"n": 1})
        read = type(anchor).read_bytes
        crossed = []

        def rotate(path):
            data = read(path)
            if path == anchor and not crossed:
                crossed.append(True)
                w.commit(("executions", "switch"), {"n": 2})
                w.commit(("executions", "next"), {"n": 3})
            return data

        monkeypatch.setattr(type(anchor), "read_bytes", rotate)
        snapshot = journal.layout.read_head(tmp_path / "checkpoints")
        assert snapshot["sequence"] >= 2
        with FileJournal(tmp_path, "reader", readonly=True) as r:
            assert [v["n"] for _, v in r.entries()] == list(range(4))


@pytest.mark.parametrize("kind", ["attempt", "issue"])
def test_self_contained_trace_compression(tmp_path, kind):
    """FR-6 D4. Independently readable compressed traces keep the exact wire value."""
    import zlib

    import torch

    from mirage.contracts import AttemptRecord, FailureInfo, StepRecord
    from mirage.mutation.state import inspect_tensor
    from mirage.storage.wire import pack

    state = inspect_tensor(torch.arange(12).view(3, 4).T)
    record = (
        {
            "event": kind,
            "attempt": AttemptRecord(
                ("backward",),
                (StepRecord(0, None, state),),
                0,
                (),
                None,
                None,
                FailureInfo("backward", "no_candidates", "example", 0),
            ),
            "candidate": None,
            "alias_work": 0,
        }
        if kind == "attempt"
        else {
            "event": kind,
            "reservation": (),
            "primary_seed": 42,
            "strategy_seed": 42,
            "initial": state,
        }
    )
    k = ("exploration", kind, "0")
    plain = pack(record, compact=True)
    with FileJournal(tmp_path, "first", compact=True) as w:
        w.commit(k, record)
        stored = w._read(next(w.events())["payload"])
        assert len(stored) < 0.75 * len(zlib.compress(plain, 1))
    with FileJournal(tmp_path, "second") as w:
        assert w.load(k) == record
        w.commit(k, record)
        w.finalize({"status": "completed"})
    with FileJournal(tmp_path, "reader", readonly=True) as j:
        assert j.finalized() and j.load(k) == record


def test_previous_trace_compression_is_idempotent(tmp_path, monkeypatch):
    """FR-6/7. A prior standard zlib stream and a dictionary stream can coexist."""
    import zlib

    trace = {"event": "attempt", "steps": ("backward", "forward") * 38}
    with monkeypatch.context() as m:
        m.setattr(
            journal.layout,
            "compress_trace",
            lambda data: zlib.compress(data, 1),
            raising=False,
        )
        with FileJournal(tmp_path, "prior", compact=True) as w:
            w.commit(key(0), trace)
    with FileJournal(tmp_path, "resume") as w:
        w.commit(key(0), trace)
        with pytest.raises(ValueError, match="conflicting"):
            w.commit(key(0), {**trace, "other": 1})
        w.commit(key(1), trace)
    with FileJournal(tmp_path, "reader", readonly=True) as j:
        assert [v for _, v in j.entries()] == [trace, trace]
        assert len({e["payload"] for e in j.events()}) == 2


def test_shared_snapshot_encoding_is_record_local(monkeypatch):
    """Milestone INV-10. Repeated frozen states encode once without changing bytes."""
    from dataclasses import replace

    import torch

    from mirage.mutation.state import inspect_tensor
    from mirage.storage import wire

    x = torch.arange(20)
    state = inspect_tensor(x[2:9:2], references={"base": x})
    expected = wire.pack([replace(state) for _ in range(20)])
    fields = wire.dataclasses.fields
    visits = []

    def track(value):
        if value is state:
            visits.append(value)
        return fields(value)

    monkeypatch.setattr(wire.dataclasses, "fields", track)
    for _ in range(2):
        actual = wire.pack([state] * 20, compact=True)
        assert actual == expected
        assert wire.unpack(actual) == [state] * 20
    assert len(visits) <= 2


def test_trace_dictionary_version_and_frame_boundaries():
    """FR-7. The original dictionary remains stable and each stream is complete."""
    from mirage.storage import compact

    assert journal.sha(compact._TRACE_V1) == (
        "217bb796c7d34f9389f51a31d1fb96193f8846f30ed992723ed7adbeb76220a2"
    )
    value = b"backward" * 500
    frame = compact.compress_trace(value)
    assert compact.decode_payload(frame) == value
    with pytest.raises(OSError):
        compact.decode_payload(frame[:-1])
    with pytest.raises(OSError):
        compact.decode_payload(frame + b"extra")


def test_missing_head_reopens_cached_empty_history(tmp_path, monkeypatch):
    """FR-7. Stale directory metadata must never authorize truncation after loss."""
    history = tmp_path / "checkpoints/history"
    with FileJournal(tmp_path, "first", compact=True) as w:
        stale = history.stat()
        w.commit(key(0), {"n": 0})
    (tmp_path / "checkpoints/HEAD").unlink()
    log = tmp_path / "exploration.jsonl"
    committed = log.read_bytes()
    stat = type(history).stat

    def cached(path, *args, **kwargs):
        return stale if path == history else stat(path, *args, **kwargs)

    monkeypatch.setattr(type(history), "stat", cached)
    for mode in (False, True):
        with pytest.raises(OSError), FileJournal(tmp_path, "recheck", readonly=mode):
            pytest.fail("stale metadata hid confirmed history")
        assert log.read_bytes() == committed
