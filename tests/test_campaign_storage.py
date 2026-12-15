"""Parallel FR-4–7, D4–5. Lossless campaign events, buffers and direct replay."""

import json
import os
import random
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from mirage.analysis import summarize
from mirage.centaur.adapter import CentaurAdapter
from mirage.centaur.execution import case_id
from mirage.centaur.replay import replay_case
from mirage.cluster import environment, scheduler, worker
from mirage.cluster.campaign import Item
from mirage.contracts import MutationConfig
from mirage.mutation.engine import Engine
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.storage import compact
from mirage.storage.journal import LOGS, FileJournal
from tests.test_milestone import centaur as centaur  # noqa: PLC0414
from tests.test_milestone import fixture_case
from tests.test_recovery import cluster as cluster  # noqa: PLC0414


def _event(i):
    return (LOGS[i % 3], "same-original-" + "x" * 150, str(i)), {
        "event": "attempt",
        "summary": {"index": i},
        "elapsed": i / 888,
        "rows": [("step", j, "storage_offset", "tensor") for j in range(32)],
        "binary": (i % 3).to_bytes() * 512,
    }


def test_dense_log_blocks_and_random_access(tmp_path):
    """D4/FR-7. Preserve every event and allow random reads during and after appends."""
    expected = [_event(i) for i in range(900)]
    with FileJournal(tmp_path, "first", streaming=True) as j:
        for i, (k, record) in enumerate(expected):
            j.commit(k, record)
            if i in (0, 16, 350, 899):
                with FileJournal(tmp_path, "r", readonly=True) as r:
                    assert r.load(k) == record
                    assert r.load(expected[0][0]) == expected[0][1]
        for pos in (546, 901 - 3, 33, 2, 256, 119, 0):
            assert j.load(expected[pos][0]) == expected[pos][1]
        events = list(j.events())
        assert [e["sequence"] for e in events] == list(range(1, 901))
        assert [e["elapsed"] for e in events] == [i / 888 for i in range(900)]
    logsize = 0
    for log in LOGS:
        data = (tmp_path / f"{log}.jsonl").read_bytes()
        assert len([json.loads(line) for line in data.splitlines()]) == 300
        logsize += len(data)
    assert logsize < 900 * 300
    with FileJournal(tmp_path, "resume") as j:
        assert list(j.entries()) == expected
        assert json.loads(json.dumps(events)) == list(j.events())
        j.commit(*expected[233])
        with pytest.raises(ValueError, match="conflict"):
            j.commit(expected[233][0], {"event": "other"})
        j.commit(*_event(900))
        j.finalize({"status": "completed"})
    with FileJournal(tmp_path, "reader", readonly=True) as reader:
        assert reader.finalized()
        assert reader.load(_event(900)[0]) == _event(900)[1]


def test_stream_large_record_and_mixed_buffers(tmp_path):
    """FR-6. Handle a large snapshot between short records and resume on a block boundary."""
    rng = random.Random(42)
    bulk = rng.randbytes(90_000)
    record = {
        "event": "primary",
        "x": bulk,
        "t": tuple(range(625)),
        "small": b"abc",
        "long": rng.randbytes(420_000).hex(),
    }
    k = ("exploration", "snap")
    with FileJournal(tmp_path, "a", streaming=True) as j:
        j.commit(*_event(0))
        j.commit(k, record)
        j.commit(("executions", "again"), {"x": bulk, "small": b"abc"})
        j.commit(*_event(3))
        assert j.load(k) == record
    with FileJournal(tmp_path, "b") as j:
        j.commit(k, record)
        j.commit(*_event(6))
        assert j.load(("executions", "again")) == {"x": bulk, "small": b"abc"}
    with FileJournal(tmp_path, "c", readonly=True) as j:
        assert j.load(k) == record
        assert j.load(_event(6)[0]) == _event(6)[1]
    ext = next(
        p for p in (tmp_path / "replay").iterdir() if p.stat().st_size >= len(bulk)
    )
    ext.write_bytes(b"invalid")
    with pytest.raises(OSError), FileJournal(tmp_path, "bad", readonly=True):
        pytest.fail("external corruption accepted")


@pytest.mark.parametrize("damage", ["event", "history", "anchor", "page"])
def test_stream_rejects_durable_corruption(tmp_path, damage):
    """FR-6/7. A broken interior record or lost commit point never shortens a prefix."""
    with FileJournal(tmp_path, "a", streaming=True) as j:
        for i in range(20):
            j.commit(*_event(i))
    folder = tmp_path / "checkpoints"
    if damage == "anchor":
        (folder / "HEAD").unlink()
    else:
        path = {
            "event": tmp_path / "executions.jsonl",
            "history": folder / "history",
            "page": folder / "heads",
        }[damage]
        b = bytearray(path.read_bytes())
        b[10] ^= 1
        path.write_bytes(b)
    logs = [f.read_bytes() for f in sorted(tmp_path.glob("*.jsonl"))]
    for readonly in (True, False):
        with pytest.raises(OSError), FileJournal(tmp_path, "reader", readonly=readonly):
            pytest.fail("committed corruption accepted")
    assert logs == [f.read_bytes() for f in sorted(tmp_path.glob("*.jsonl"))]


def test_published_offsets_and_interrupted_append(tmp_path, monkeypatch):
    """FR-4/6 D5. A log switch can use a page, but a torn publication stays invisible."""
    with FileJournal(tmp_path, "a", streaming=True) as j:
        for i in range(10):
            j.commit(*_event(i))
        assert json.loads((tmp_path / "checkpoints/HEAD").read_bytes())["sequence"] == 1
        assert compact.read_head(tmp_path / "checkpoints")["sequence"] == 10
        pwrite = os.pwrite

        def tear(fd, data, offset):
            pwrite(fd, data[:20], offset)
            raise OSError("torn")

        with monkeypatch.context() as ctx:
            ctx.setattr(os, "pwrite", tear)
            with pytest.raises(OSError, match="torn"):
                j.commit(*_event(10))
    with FileJournal(tmp_path, "b") as j:
        assert list(j.entries()) == [_event(i) for i in range(10)]
        j.commit(*_event(10))
    with FileJournal(tmp_path, "c", readonly=True) as j:
        assert list(j.entries()) == [_event(i) for i in range(11)]


@pytest.mark.parametrize("compact_old", [False, True])
def test_upgrade_continues_existing_history(tmp_path, compact_old):
    """FR-7. The original writer format remains authoritative after a restart."""
    with FileJournal(tmp_path, "old", compact=compact_old) as j:
        j.commit(*_event(0))
    with FileJournal(tmp_path, "new", streaming=True) as j:
        j.commit(*_event(1))
        j.commit(*_event(0))
    assert compact.read_head(tmp_path / "checkpoints")["manifest"].get("format", 1) == (
        2 if compact_old else 1
    )
    with FileJournal(tmp_path, "reader", readonly=True) as j:
        assert list(j.entries()) == [_event(0), _event(1)]


def _bytes(t):
    return torch.empty(0, dtype=torch.uint8).set_(
        t.untyped_storage(), 0, (t.untyped_storage().nbytes(),), (1,)
    )


def test_shared_dense_data_independent_storages(tmp_path):
    """Milestone INV-10. Keep views and all physical bits while factoring equal layouts."""
    original = torch.frombuffer(
        bytearray(random.Random(4).randbytes(512 * 192 * 4)), dtype=torch.float32
    ).reshape(512, 192)
    original[0, :3] = torch.tensor([float("inf"), float("nan"), -0.0])
    source = original.clone()
    variants = [original, source.T.contiguous().T]
    for step in (2, 3, 4, 5):
        backing = torch.zeros(source.numel() * step + 13)
        view = backing.as_strided(source.shape, (step, step * 512), 7)
        view.copy_(source)
        variants.append(view)
    with FileJournal(tmp_path, "one", streaming=True) as j:
        for i, t in enumerate(variants):
            j.commit((LOGS[i % 3], str(i)), {"x": t, "alias": t[:2], "again": t})
        j.commit(("executions", "last"), {"pair": (source, source.clone())})
    assert (
        sum(f.stat().st_size for f in tmp_path.rglob("*") if f.is_file())
        < original.numel() * 4 * 1.3
    )
    with FileJournal(tmp_path, "two") as j:
        for i, t in enumerate(variants):
            row = j.load((LOGS[i % 3], str(i)))
            assert row and row["x"] is row["again"]
            v = row["x"]
            assert torch.equal(_bytes(v), _bytes(t))
            assert v.untyped_storage()._cdata == row["alias"].untyped_storage()._cdata
            assert v.untyped_storage().resizable() == t.untyped_storage().resizable()
            assert v.stride() == t.stride() and v.storage_offset() == t.storage_offset()
            assert v._is_view() == t._is_view()
        x, y = cast(dict, j.load(("executions", "last")))["pair"]
        assert x.untyped_storage()._cdata != y.untyped_storage()._cdata


@pytest.mark.parametrize(
    "kind", ["holes", "overlap", "zero", "flags", "empty", "odd", "external"]
)
def test_nontrivial_backing_bytes(tmp_path, kind):
    """State model FR-1. Nonzero padding, byte aliases and lazy bits are observable."""
    buf = bytearray(131073)
    raw = (
        torch.frombuffer(buf, dtype=torch.uint8)
        if kind == "external"
        else torch.zeros(len(buf), dtype=torch.uint8)
    )
    typed = raw[:-1].view(torch.complex64)
    t = typed[3::3]
    if kind == "holes":
        raw[41::133] = 231
    if kind == "overlap":
        t = typed[:9000].expand(9, -1)
    if kind == "zero":
        t = typed[::2]
    if kind == "empty":
        t = typed[5:5]
    if kind == "odd":
        raw[-1] = 221
    if kind == "flags":
        t = torch.ops.aten._neg_view.default(t.conj())
    raw[24:31] = torch.arange(7, dtype=torch.uint8)
    k = ("exploration", "candidate")
    with FileJournal(tmp_path, "one", streaming=True) as j:
        j.commit(k, {"v": t, "raw": raw})
    with FileJournal(tmp_path, "two") as j:
        r = j.load(k)
        assert r and torch.equal(_bytes(r["v"]), raw)
        assert (
            r["v"].stride(),
            r["v"].storage_offset(),
            r["v"].is_conj(),
            r["v"].is_neg(),
        ) == (t.stride(), t.storage_offset(), t.is_conj(), t.is_neg())
        assert r["v"].untyped_storage()._cdata == r["raw"].untyped_storage()._cdata
        assert r["v"].untyped_storage().resizable() == t.untyped_storage().resizable()
        j.commit(k, {"v": t, "raw": raw})
        raw[-1] ^= 1
        with pytest.raises(ValueError, match="conflict"):
            j.commit(k, {"v": t, "raw": raw})


@pytest.mark.parametrize("pilot", [False, True])
def test_new_campaign_uses_same_durable_format(cluster, pilot, monkeypatch):
    """FR-4/7. Both worker types publish the new format, even on an empty sample."""
    cfg = replace(cluster, pilot=pilot)
    monkeypatch.setattr(
        environment,
        "verify_environment",
        lambda env: {"bytes": 40 * 2**30, "uuid": "GPU-test"},
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda *args: None
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("MIRAGE_ATTEMPT", "one")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    signals = cast(
        worker.Signals,
        SimpleNamespace(
            start=time.monotonic(),
            stop=threading.Event(),
            send=lambda *a: None,
            sample=lambda: None,
            monitor=SimpleNamespace(peaks={}, heartbeat_gap=0.0),
            pss_peak_kib=1,
            device_peak_mib=20,
        ),
    )
    item = Item("2.15.0", "centaur", "torch.matmul")
    assert worker._run(cfg, item, signals) == 0
    d = cfg.root / "items" / item.item_id()
    assert compact.read_head(d / "checkpoints")["manifest"]["format"] == 3
    assert scheduler._complete(
        d, item, (cfg.root / "campaign.sha256").read_text().strip()
    )


def test_stream_search_resume_and_replay(centaur, monkeypatch, tmp_path):
    """FR-5/6, INV-4, Milestone INV-10. Preserve search, case order, CO, RO, VJPs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    c = fixture_case()
    cfg = MutationConfig(path_budget=1, parameter_budget=3)
    reference = None
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        for mode in (False, True):
            directory = tmp_path / str(mode)
            with FileJournal(directory, "start", streaming=mode) as j:
                results = list(
                    CentaurAdapter(Engine(), cfg).run(c.api, cases=[c], journal=j)
                )
                ids = [case_id(x.case) for x in results]
                assert len(ids) == 5
                assert all(
                    r.representation_result
                    and r.representation_result.forward.status
                    == r.representation_result.backward.status
                    == "pass"
                    for r in results[1:]
                )
                stats = summarize(j.events())["counts"]
                assert stats["vjp_calls"] == 8
            with FileJournal(directory, "restart") as j:
                assert not list(
                    CentaurAdapter(Engine(), cfg).run(c.api, cases=[c], journal=j)
                )
                assert replay_case(j, ids[2], c)["status"] == "matched"
                observed = [
                    (e["key"], e["event"], e["summary"])
                    for e in j.events()
                    if e["event"]
                    in ("issue", "primary", "report", "co_end", "ro_end", "case_end")
                ]
                assert stats == summarize(j.events())["counts"]
                if reference is None:
                    reference = (ids, stats, observed)
                else:
                    assert reference == (ids, stats, observed)


def test_failed_initial_anchor_retains_no_dictionary(tmp_path, monkeypatch):
    """FR-6. Re-entering the same writer cannot reuse an uncommitted dictionary."""
    from mirage.storage import journal

    original = journal.atomic_json
    reuse = FileJournal(tmp_path, "writer", streaming=True)

    def fail(path, value):
        if path.name == "HEAD":
            raise OSError("failed anchor")
        original(path, value)

    with monkeypatch.context() as m, reuse:
        m.setattr(journal, "atomic_json", fail)
        with pytest.raises(OSError, match="failed anchor"):
            reuse.commit(*_event(0))
    with reuse:
        reuse.commit(*_event(0))
    with FileJournal(tmp_path, "check", readonly=True) as j:
        assert list(j.entries()) == [_event(0)]


def test_inline_reads_and_sequential_cost(tmp_path, monkeypatch):
    """FR-7. Inline data counts toward the bound and a forward scan reuses its prefix."""
    with FileJournal(tmp_path, "first", streaming=True) as j:
        rng = random.Random(72)
        for i in range(40):
            j.commit(("executions", str(i)), {"n": i, "blob": rng.randbytes(32 * 1024)})
        for i in range(160):
            j.commit(("exploration", str(i)), {"i": i, "t": "fixed" * 40})
        reads = []
        real = os.pread

        def read(fd, size, start):
            reads.append(size)
            return real(fd, size, start)

        monkeypatch.setattr(os, "pread", read)
        record = j.load(("executions", "39"))
        assert record and record["n"] == 39
        assert sum(reads) < 380 * 1024
        reads.clear()
        for i in range(160):
            entry = j.load(("exploration", str(i)))
            assert entry == {"i": i, "t": "fixed" * 40}
        assert sum(reads) <= (tmp_path / "exploration.jsonl").stat().st_size
