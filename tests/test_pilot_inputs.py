"""Read-only tensor evidence, pilot input copies and launch headroom."""

import hashlib
import random
from array import array
from typing import Any, cast

import pytest
import torch

from mirage.centaur import execution
from mirage.centaur.adapter import CentaurAdapter
from mirage.cluster import scheduler
from mirage.contracts import MutationConfig
from mirage.contracts import TestCase as Case
from mirage.mutation.engine import Engine
from mirage.mutation.state import logical_digest
from mirage.storage import wire
from mirage.storage.journal import FileJournal
from tests.test_milestone import centaur as centaur  # noqa: PLC0414 - pytest fixture
from tests.test_recovery import cluster as cluster  # noqa: PLC0414 - pytest fixture


@pytest.mark.parametrize("size", [0, 1, 6, 65537])
@pytest.mark.parametrize("inspect", [logical_digest, wire.pack])
def test_evidence_does_not_freeze_storage(size, inspect):
    """State FR-1, Milestone INV-3. Evidence must not change caller storage."""
    raw = torch.arange(size + 2, dtype=torch.int32)
    x = raw[1 : size + 1]
    before = raw.untyped_storage()
    assert before.resizable()
    old = (raw.data_ptr(), raw._version, raw.clone())
    observed = inspect(x)
    assert (
        raw.data_ptr() == old[0] and raw._version == old[1] and torch.equal(raw, old[2])
    )
    assert before.resizable()
    if inspect == logical_digest:
        digest = hashlib.sha256(str(((size,), str(x.dtype), "cpu")).encode())
        digest.update(array("i", range(1, size + 1)).tobytes())
        assert observed == digest.hexdigest()
    raw.resize_(size + 3)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("count", [0, 9])
def test_replayed_storage_retains_resize_policy(tmp_path, native, count):
    """Milestone INV-10. Preserve native and externally backed CPU storages."""
    raw = (
        torch.arange(count, dtype=torch.uint8)
        if native
        else torch.from_numpy(pytest.importorskip("numpy").arange(count, dtype="uint8"))
    )
    source = {"raw": raw, "view": raw[1::2]}
    with FileJournal(tmp_path, "write", compact=True) as j:
        j.commit(("exploration", "sample"), source)
    with FileJournal(tmp_path, "read", readonly=True) as j:
        clone = j.load(("exploration", "sample"))
        assert clone and torch.equal(clone["raw"], raw)
        assert raw.untyped_storage().resizable() == native
        assert clone["raw"].untyped_storage().resizable() == native
        assert (
            clone["raw"].untyped_storage()._cdata
            == clone["view"].untyped_storage()._cdata
        )


def test_out_resize_matches_uninstrumented(centaur, monkeypatch, tmp_path):
    """Milestone FR-1 E2E. Centaur torch.eq may grow an independent CPU out."""
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, utils, _ = centaur
    case = Case(
        "torch.eq",
        "eq-size",
        {
            "input": np.ones(19, dtype=bool),
            "other": np.zeros((8, 1), dtype=np.float16),
            "out": np.ones(6, dtype=np.int8),
        },
    )

    def build(api, inputs, cpu=True, lib="torch"):
        return {
            "args": [torch.tensor(inputs["input"]), torch.tensor(inputs["other"])],
            "kwargs": {"out": torch.tensor(inputs["out"])},
            "inner": {},
        }

    monkeypatch.setattr(utils, "get_input", build)
    monkeypatch.setattr(utils, "get_func", lambda *args, **kw: torch.eq)
    args = build(case.api, case.input_dict)
    expected = torch.eq(*args["args"], **args["kwargs"])
    with FileJournal(tmp_path, "run", compact=True) as j:
        results = list(
            CentaurAdapter(Engine(), MutationConfig()).run(
                case.api, cases=[case], mutation=False, ro=False, journal=j
            )
        )
        assert len(results) == 1 and results[0].oracle_result == ("nominal", "")
        (observed,) = results[0].executions
        output = cast(torch.Tensor, observed.output)
        assert observed.reached_api and torch.equal(output, expected)
        assert tuple(output.shape) == (8, 19)
        assert np.array_equal(
            cast(Any, case.input_dict["out"]), np.ones(6, dtype=np.int8)
        )
    with FileJournal(tmp_path, "resume") as j:
        assert not list(
            CentaurAdapter(Engine(), MutationConfig()).run(
                case.api, cases=[case], mutation=False, ro=False, journal=j
            )
        )


def test_private_input_copies_avoid_text_buffers(centaur, monkeypatch):
    """Milestone FR-1/INV-5. Preserve repeated slots, not a reference to the caller."""
    _, utils, _ = centaur
    np = pytest.importorskip("numpy")
    backing = np.arange(2048, dtype=np.float64)
    tensor = torch.arange(13.0)
    group = {
        "a": backing,
        "b": backing[1::2],
        "x": tensor,
        "again": tensor,
        "y": tensor[1:],
        "flag": bool,
    }

    def get_input(api, inputs, **kw):
        return inputs

    monkeypatch.setattr(utils, "get_input", get_input)

    def fail(data):
        pytest.fail("unnecessary base64 round trip for an in-memory input")

    monkeypatch.setattr(wire, "_binary", fail)
    case = Case("torch.add", "copy", group)
    out = execution.materialize(case, "cpu")
    assert out["flag"] is bool and out["x"] is out["again"]
    assert np.shares_memory(out["a"], out["b"])
    assert out["x"].untyped_storage()._cdata == out["y"].untyped_storage()._cdata
    out["b"][0] = -3
    out["y"][0] = -4
    assert out["a"][1] == -3 and out["x"][1].item() == -4
    assert backing[1] == 1 and tensor[1].item() == 1
    assert tensor.untyped_storage().resizable()


def test_compact_shares_rng_words(tmp_path):
    """Parallel D4/D5. Repeated RNG state remains exact across distinct observations."""
    state = random.Random(56).getstate()
    for compact in (False, True):
        root = tmp_path / str(compact)
        with FileJournal(root, "run", compact=compact) as j:
            for i in range(32):
                j.commit(
                    ("executions", str(i)),
                    {"event": "device_target", "python": state, "n": i},
                )
        with FileJournal(root, "next") as j:
            j.commit(
                ("executions", "0"), {"event": "device_target", "python": state, "n": 0}
            )
            assert [e["python"] for _, e in j.entries()] == [state] * 32

    def size(path):
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

    assert size(tmp_path / "True") * 2 < size(tmp_path / "False")


def test_rng_bytes_do_not_need_python_lists(monkeypatch):
    """Milestone FR-1. Avoid per-byte Python objects and keep RNG replay exact."""
    pytest.importorskip("numpy")
    before = bytes(torch.get_rng_state().tolist())
    saved = execution.rng_state()
    try:
        monkeypatch.setattr(
            torch.Tensor, "tolist", lambda *_: pytest.fail("byte list conversion")
        )
        now = execution.rng_state()
        assert now["cpu"] == before
        random.random()
        torch.rand(5)
        execution.set_rng(now)
        assert execution.rng_state() == now
    finally:
        execution.set_rng(saved)


@pytest.mark.parametrize(
    ("free", "allowed"), [(18 * 1024 - 1, False), (18 * 1024, True), (140 * 1024, True)]
)
def test_free_gpu_headroom_before_pilot_slots(
    cluster, tmp_path, monkeypatch, free, allowed
):
    """Parallel FR-4/5. Account for existing users before new allocator limits."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    slots = []

    def query(cmd, **kw):
        assert cmd[0] == "nvidia-smi" and "--query-gpu=memory.free" in cmd
        return f"{free}\n"

    monkeypatch.setattr(scheduler.subprocess, "check_output", query)
    monkeypatch.setattr(scheduler, "_serve_slot", lambda *args: slots.append(1))
    if allowed:
        scheduler.gpu_step(cluster.root, tmp_path, 0)
        assert slots == [1]
    else:
        with pytest.raises(ValueError, match="headroom"):
            scheduler.gpu_step(cluster.root, tmp_path, 0)
        assert not slots


def test_torch_only_empty_storage_and_digest(monkeypatch):
    """Milestone INV-10. Handle empty external storages without importing NumPy."""

    def unavailable():
        raise ImportError("no numpy")

    monkeypatch.setattr(wire, "_numpy", unavailable)
    x = torch.arange(6, dtype=torch.uint8)
    assert logical_digest(x) and x.untyped_storage().resizable()
    empty = torch.from_dlpack(torch.empty(0, dtype=torch.uint8))
    assert empty.numel() == 0 and not empty.untyped_storage().resizable()
    y, z = wire.unpack(wire.pack((empty, empty[:])))
    assert y.untyped_storage()._cdata == z.untyped_storage()._cdata
    assert y.numel() == 0 and not y.untyped_storage().resizable()


@pytest.mark.parametrize(
    ("physical", "allowed"), [("GPU-first", False), ("GPU-second", True)]
)
def test_gpu_headroom_uses_physical_identity(
    cluster, tmp_path, monkeypatch, physical, allowed
):
    """Parallel FR-4/5. A wider NVML listing cannot select a different GPU."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", physical)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    ran = []

    def query(cmd, **kwargs):
        values = {"GPU-first": "1024", "GPU-second": "132000"}
        if "-i" in cmd:
            return values[cmd[cmd.index("-i") + 1]] + "\n"
        return "1024\n132000\n"

    monkeypatch.setattr(scheduler.subprocess, "check_output", query)
    monkeypatch.setattr(scheduler, "_serve_slot", lambda *args: ran.append(1))
    if allowed:
        scheduler.gpu_step(cluster.root, tmp_path, 0)
        assert ran == [1]
    else:
        with pytest.raises(ValueError, match="headroom"):
            scheduler.gpu_step(cluster.root, tmp_path, 0)
        assert not ran
