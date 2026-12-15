"""Parallel FR-4–7, D4–5 and Milestone INV-10. Pilot persistence and supervision."""

import json
import os
import threading
import time
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from mirage.analysis import summarize
from mirage.centaur.adapter import CentaurAdapter
from mirage.centaur.execution import case_id
from mirage.centaur.replay import replay_case
from mirage.cluster import scheduler
from mirage.cluster.campaign import PHASES, Item
from mirage.contracts import MutationConfig
from mirage.mutation.engine import Engine
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.storage import journal as storage
from mirage.storage.journal import FileJournal
from tests.test_milestone import centaur as centaur  # noqa: PLC0414 - register the shared fixture
from tests.test_milestone import fixture_case
from tests.test_recovery import cluster as cluster  # noqa: PLC0414 - register the shared fixture


def test_inline_commits_and_resume(tmp_path):
    """FR-6/7. Small events share logs, retain their order and stay idempotent."""
    saved = [
        (("exploration", "p", str(i)), {"event": "attempt", "n": i}) for i in range(96)
    ]
    with FileJournal(tmp_path, "a", compact=True) as j:
        for k, entry in saved:
            j.commit(k, entry)
        assert list(j.entries()) == saved
        assert len([p for p in tmp_path.rglob("*") if p.is_file()]) < 16
        assert not any(tmp_path.glob("checkpoints/*.json"))
    log = tmp_path / "exploration.jsonl"
    prefix = log.read_bytes()
    with log.open("ab") as f:
        f.write(b'{"incomplete')
    with FileJournal(tmp_path, "b") as j:
        assert log.read_bytes() == prefix
        j.commit(*saved[0])
        with pytest.raises(ValueError):
            j.commit(saved[0][0], {"event": "different"})
        assert list(j.entries()) == saved
        j.commit(("executions", "new"), {"event": "last"})
    with FileJournal(tmp_path, "analysis", readonly=True) as j:
        assert [e["sequence"] for e in j.events()] == list(range(1, 98))
        assert list(j.entries())[:-1] == saved


def test_compact_large_buffers_and_aliases(tmp_path):
    """FR-5/7. Identical bytes across logs occupy one blob, aliases stay local."""
    raw = torch.zeros(1_000_001, dtype=torch.uint8)
    raw[16:20] = 191
    raw[-1] = 249
    view = raw[:-1].view(torch.float32)[4:20:3]
    noise = os.urandom(131072)
    source = {"raw": raw, "view": view, "repeat": view, "noise": noise}
    keys = [(kind, "copy") for kind in storage.LOGS]
    with FileJournal(tmp_path, "a", compact=True) as j:
        for key in keys:
            j.commit(key, source)
    assert sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file()) < 200_000
    with FileJournal(tmp_path, "b") as j:
        for key in keys:
            j.commit(key, source)
            value = j.load(key)
            assert value and torch.equal(value["raw"], raw) and value["noise"] == noise
            assert value["view"] is value["repeat"]
            assert (
                value["view"].stride() == (3,) and value["view"].storage_offset() == 4
            )
            assert (
                value["raw"].untyped_storage()._cdata
                == value["view"].untyped_storage()._cdata
            )
            value["raw"].zero_()
        assert len(list(j.events())) == 3
    blob = max(
        (p for name in ("replay", "outputs") for p in (tmp_path / name).iterdir()),
        key=lambda p: p.stat().st_size,
    )
    blob.write_bytes(b"corrupt")
    with pytest.raises(OSError), FileJournal(tmp_path, "check", readonly=True):
        pytest.fail("corrupt blob accepted")


@pytest.mark.parametrize(
    "damage", ["missing", "rollback", "history", "line", "manifest"]
)
def test_compact_rejects_damaged_prefix(tmp_path, damage):
    """FR-6/7. Never truncate later evidence on rollback or broken chain."""
    head = tmp_path / "checkpoints/HEAD"
    with FileJournal(tmp_path, "a", compact=True) as j:
        j.commit(("exploration", "a"), {"event": "one"})
        saved = head.read_bytes()
        j.commit(("executions", "b"), {"event": "two"})
        j.commit(("comparisons", "c"), {"event": "three"})
    if damage == "missing":
        head.unlink()
    elif damage == "rollback":
        head.write_bytes(saved)
    elif damage == "history":
        history = head.with_name("history")
        b = bytearray(history.read_bytes())
        b[7] ^= 1
        history.write_bytes(b)
    elif damage == "manifest":
        changed = json.loads(head.read_bytes())
        changed["manifest"]["generation"] = "forged"
        head.write_text(json.dumps(changed))
    else:
        p = tmp_path / "executions.jsonl"
        p.write_bytes(p.read_bytes().replace(b'"two"', b'"TWO"'))
    before = [p.read_bytes() for p in sorted(tmp_path.glob("*.jsonl"))]
    with pytest.raises(OSError), FileJournal(tmp_path, "recovery"):
        pytest.fail("damaged history accepted")
    assert [p.read_bytes() for p in sorted(tmp_path.glob("*.jsonl"))] == before


@pytest.mark.parametrize("lost", [1, 37])
def test_compact_repair_last_mirror(tmp_path, lost):
    """D5. A durable HEAD survives a torn or absent final 37-byte index entry."""
    history = tmp_path / "checkpoints/history"
    with FileJournal(tmp_path, "a", compact=True) as j:
        for k in storage.LOGS:
            j.commit((k, "same"), {"v": 7})
    before = history.read_bytes()
    history.write_bytes(before[:-lost])
    with FileJournal(tmp_path, "check", readonly=True) as j:
        assert len(list(j.entries())) == 3
    assert history.read_bytes() == before[:-lost]
    with FileJournal(tmp_path, "resume") as j:
        assert history.read_bytes() == before
        j.commit(("executions", "another"), {"v": 8})
    with FileJournal(tmp_path, "check", readonly=True) as j:
        assert [e["v"] for _, e in j.entries()] == [7, 7, 7, 8]


def test_compact_fenced_and_failed_head(tmp_path, monkeypatch):
    """FR-4/6. Stale writers and pre-HEAD failures never publish a new event."""
    k = ("exploration", "1")
    with FileJournal(tmp_path, "a", compact=True) as j:
        j.commit(k, {"event": "one"})
        claim = tmp_path / "claim"
        saved = claim.read_bytes()
        claim.write_text('{"generation":"other"}')
        with pytest.raises(RuntimeError, match="stale"):
            j.commit(("executions", "stale"), {"v": 9})
        claim.write_bytes(saved)
        original = storage.atomic_json

        def fail(path, data):
            if path.name == "HEAD":
                raise OSError("fault")
            original(path, data)

        with monkeypatch.context() as m:
            m.setattr(storage, "atomic_json", fail)
            with pytest.raises(OSError, match="fault"):
                j.commit(("comparisons", "bad"), {"event": "two"})
            with pytest.raises(RuntimeError):
                j.commit(("executions", "after"), {"v": 8})
    with FileJournal(tmp_path, "b") as j:
        assert list(j.entries()) == [(k, {"event": "one"})]
        assert (tmp_path / "comparisons.jsonl").stat().st_size == 0


def test_legacy_history_stays_readable(tmp_path):
    """FR-7. Existing histories keep their original proof format on resumption."""
    k = ("exploration", "legacy")
    with FileJournal(tmp_path, "legacy") as old:
        old.commit(k, {"value": b"old"})
    with FileJournal(tmp_path, "new", compact=True) as j:
        assert j.load(k) == {"value": b"old"}
        j.commit(("executions", "next"), {"value": b"new"})
    with FileJournal(tmp_path, "analysis", readonly=True) as j:
        assert [v["value"] for _, v in j.entries()] == [b"old", b"new"]


def test_finalization_freezes_timing(tmp_path):
    """FR-7. Progress during final verification cannot change committed timings."""
    peaks = {"checkpoint": 0.5}

    def progress(phase, key):
        if key[:2] == ("enter", "verify"):
            peaks["checkpoint"] = 3.5

    with FileJournal(tmp_path, "worker", notify=progress) as j:
        j.finalize({"status": "completed", "phase_gaps": peaks})
        assert j.finalized() and peaks["checkpoint"] == 3.5
    with FileJournal(tmp_path, "analysis", readonly=True) as j:
        assert j.finalized()
        assert (
            json.loads((tmp_path / "item.json").read_bytes())["phase_gaps"][
                "checkpoint"
            ]
            == 0.5
        )


def test_compact_end_to_end(centaur, tmp_path, monkeypatch):
    """FR-5/6/7, INV-4, Milestone INV-10. CPU CO/RO, restart, replay and VJPs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    c = fixture_case()
    cfg = MutationConfig(path_budget=1, parameter_budget=3)
    ids = []
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        for compact in (False, True):
            root = tmp_path / str(compact)
            with FileJournal(root, "run", compact=compact) as j:
                results = list(
                    CentaurAdapter(Engine(), cfg).run(c.api, cases=[c], journal=j)
                )
                assert len(results) == 5
                ids.append([case_id(r.case) for r in results])
                for r in results[1:]:
                    ro = r.representation_result
                    assert ro and ro.forward.status == ro.backward.status == "pass"
                counts = summarize(j.events())["counts"]
                assert (
                    counts["cases"],
                    counts["device_executions"],
                    counts["vjp_calls"],
                ) == (5, 13, 8)
            with FileJournal(root, "resume") as j:
                assert not list(
                    CentaurAdapter(Engine(), cfg).run(c.api, cases=[c], journal=j)
                )
                assert replay_case(j, ids[-1][2], c)["status"] == "matched"
                assert counts == summarize(j.events())["counts"]
    assert ids[0] == ids[1]


def test_drain_does_not_hide_failed_gpu_step(cluster, monkeypatch):
    """FR-4/6. A genuine failed GPU step is visible even during a stop."""
    scheduler._STOP.set()
    failed = SimpleNamespace(poll=lambda: 2, wait=lambda: 2, returncode=2)
    monkeypatch.setattr(scheduler.subprocess, "Popen", lambda *a, **kw: failed)
    with pytest.raises(RuntimeError, match="GPU step"):
        scheduler._run_steps(cluster, deque(), {})


def test_monitor_waits_for_readiness(tmp_path, monkeypatch):
    """FR-6. A quiet pipe must wake on readiness without fixed polling sleeps."""
    monkeypatch.setattr(scheduler, "_STOP", threading.Event())
    reader, writer = os.pipe()
    calls = iter((None, 75))
    m = scheduler.ProgressMonitor(
        60, {str(p): 600.0 for p in PHASES}, now=time.monotonic()
    )
    try:
        with os.fdopen(reader, "rb") as stream:
            fake = SimpleNamespace(
                stdout=stream, poll=lambda: next(calls), returncode=75
            )
            monkeypatch.setattr(
                scheduler.time, "sleep", lambda *_: pytest.fail("blind sleep")
            )
            assert scheduler._monitor(cast(Any, fake), m) == (75, None)
    finally:
        os.close(writer)


def test_stop_waits_for_old_lease(cluster, monkeypatch):
    """FR-4/6. A delayed wrapper release must not lose the controlled stop."""
    item = Item("2.15.0", "mirage", "torch.matmul")
    folder = cluster.root / "items" / item.item_id()
    flock = storage.fcntl.flock
    blocked = []

    def transient(fd, op):
        if op & storage.fcntl.LOCK_NB and not blocked:
            blocked.append(True)
            raise BlockingIOError()
        return flock(fd, op)

    def monitor(*args):
        monkeypatch.setattr(storage.fcntl, "flock", transient)
        return 75, None

    class Wrapper:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def poll(self):
            return 75

    monkeypatch.setattr(scheduler.subprocess, "Popen", Wrapper)
    monkeypatch.setattr(scheduler, "_monitor", monitor)
    scheduler.supervise(cluster, item)
    with FileJournal(folder, "check", readonly=True) as j:
        assert [e["event"] for e in j.events()] == ["external"]
        assert not (folder / "DONE").exists()


def test_reader_refreshes_empty_head(tmp_path):
    """FR-7. A reader predating the first commit can validate a later DONE."""
    with FileJournal(tmp_path, "read", readonly=True) as r:
        assert not list(r.events())
        with FileJournal(tmp_path, "a", compact=True) as j:
            j.finalize({"status": "completed"})
        assert r.finalized()


def test_reader_crosses_first_commit(tmp_path, monkeypatch):
    """FR-7. Seeing a new mirror after an absent HEAD warrants a fresh read."""
    with FileJournal(tmp_path, "a", compact=True) as j:
        j.commit(("executions", "one"), {"v": 1})
    head = tmp_path / "checkpoints/HEAD"
    exists = type(head).exists
    missing = [True]

    def crossed(path):
        if path == head and missing:
            return not missing.pop()
        return exists(path)

    monkeypatch.setattr(type(head), "exists", crossed)
    with FileJournal(tmp_path, "read", readonly=True) as r:
        assert r.load(("executions", "one")) == {"v": 1}


def test_recovery_syncs_cached_mirror_before_advancing(tmp_path, monkeypatch):
    """D5. A previous writer's complete but unsynced final frame needs a barrier."""
    history = tmp_path / "checkpoints/history"
    sync = os.fsync
    calls = []

    def track(fd):
        if history.exists() and os.path.samestat(history.stat(), os.fstat(fd)):
            calls.append(history.stat().st_size)
            if len(calls) == 1:
                raise OSError("lost mirror sync")
        sync(fd)

    with FileJournal(tmp_path, "a", compact=True) as j:
        monkeypatch.setattr(os, "fsync", track)
        with pytest.raises(OSError, match="lost mirror sync"):
            j.commit(("exploration", "one"), {"n": 1})
    with FileJournal(tmp_path, "next") as j:
        assert j.load(("exploration", "one")) == {"n": 1}
        assert calls == [37, 37]
        j.commit(("exploration", "two"), {"n": 2})
    with FileJournal(tmp_path, "check", readonly=True) as j:
        assert len(list(j.events())) == 2


@pytest.mark.parametrize("valid", [True, False])
def test_worker_finishes_during_lease_handoff(cluster, monkeypatch, valid):
    """FR-4/7. Accept a concurrent finalization only if it really binds this item."""
    item = Item("2.15.0", "mirage", "torch.matmul")
    directory = cluster.root / "items" / item.item_id()
    complete = scheduler._complete

    def finish_on_handoff(path, request, campaign):
        if (path / "DONE").exists():
            return complete(path, request, campaign)
        with FileJournal(path, "last-worker", compact=True) as j:
            j.finalize(
                {
                    "item": item.item_id(),
                    "campaign": campaign if valid else "other",
                    "status": "completed",
                }
            )
        return False

    monkeypatch.setattr(scheduler, "_complete", finish_on_handoff)
    if valid:
        scheduler.supervise(cluster, item)
        with FileJournal(directory, "check", readonly=True) as j:
            assert j.finalized()
            assert [e["event"] for e in j.events()] == ["final"]
    else:
        with pytest.raises(ValueError, match="binding"):
            scheduler.supervise(cluster, item)


def test_many_inline_storages(tmp_path):
    """FR-5/7. Keep empty, repeated and many distinct small buffers addressable."""
    buffers = [i.to_bytes(4, "little") for i in range(2048)]
    saved = {"xs": [b"", *buffers, *reversed(buffers), b""]}
    with FileJournal(tmp_path, "first", compact=True) as j:
        j.commit(("executions", "source"), saved)
    with FileJournal(tmp_path, "reader", readonly=True) as j:
        assert j.load(("executions", "source")) == saved
