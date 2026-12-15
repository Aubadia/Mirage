"""Cluster recovery and isolation checks with no external calls or workloads."""

import ast
import json
import os
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage.cluster import scheduler
from mirage.cluster.campaign import (
    PHASES,
    VERSIONS,
    CampaignConfig,
    Item,
    freeze_campaign,
    read_campaign,
)
from mirage.cluster.scheduler import ProgressMonitor, srun_command, worker_invocation
from mirage.mutation.policy import SearchPolicy
from mirage.storage.journal import FileJournal, file_sha


def test_python_312_compatibility():
    """Parallel FR-5 D6. Every shared worker module parses on the 2.7.1 stack."""
    src = Path(__file__).resolve().parents[1] / "src/mirage"
    for path in sorted(src.glob("*.py")):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 12))


@pytest.mark.parametrize("stale", [False, True])
def test_lost_checkpoint_head(tmp_path, stale):
    """FR-6–7. A rollback must never truncate committed operations."""
    head = tmp_path / "checkpoints/HEAD"
    with FileJournal(tmp_path, "first") as j:
        j.commit(("executions", "call", "start"), {"event": "device_start"})
        saved = head.read_bytes()
        j.commit(("executions", "call", "end"), {"event": "device_end"})
    log = tmp_path / "executions.jsonl"
    expected = log.read_bytes()
    if stale:
        head.write_bytes(saved)
    else:
        head.unlink()
    with pytest.raises(OSError), FileJournal(tmp_path, "recovery"):
        pytest.fail("accepted incomplete history")
    assert log.read_bytes() == expected


def test_failed_flush_and_generation_fence(tmp_path, monkeypatch):
    """FR-4/6. Refuse stale generations, quarantine a failed journal and keep the prefix."""
    with FileJournal(tmp_path, "owner") as j:
        j.commit(("executions", "one"), {"event": "one"})
        claim = tmp_path / "claim"
        initial = claim.read_bytes()
        claim.write_text(json.dumps({"generation": "different"}))
        with pytest.raises(RuntimeError, match="stale"):
            j.commit(("executions", "stale"), {"event": "wrong"})
        claim.write_bytes(initial)
        with monkeypatch.context() as patch:

            def fail(fd):
                raise OSError("injected sync failure")

            patch.setattr(os, "fsync", fail)
            with pytest.raises(OSError, match="sync failure"):
                j.commit(("executions", "unsynced"), {"event": "two"})
        with pytest.raises(RuntimeError):
            j.commit(("executions", "another"), {"event": "three"})
    with FileJournal(tmp_path, "another") as resumed:
        assert [r["event"] for r in resumed.events()] == ["one"]


def test_identical_commit_does_not_pause_progress_clock(tmp_path):
    """FR-6. Identical commits change neither the sequence nor the progress clock."""
    events = []
    with FileJournal(tmp_path, "a", notify=lambda p, k: events.append((p, k))) as j:
        j.commit(("executions", "id"), {"event": "known"})
        before = events.copy()
        j.commit(("executions", "id"), {"event": "known"})
        assert before and before == events
        assert len(list(j.events())) == 1


def test_checkpoint_clock():
    """FR-6. Storage time is independent and cannot forgive previous lost work."""
    m = ProgressMonitor(100, {str(p): 10 for p in PHASES}, now=0)
    m.progress("mutation", ("a",), now=1)
    m.progress("checkpoint", ("enter", "x"), now=7)
    m.progress("checkpoint", ("exit", "x"), now=14)
    assert m.expired(now=17) is None and m.expired(now=18) == "mutation"
    m.progress("mutation", ("b",), now=19)
    m.progress("checkpoint", ("enter", "y"), now=20)
    m.progress("checkpoint", ("enter", "y"), now=26)
    assert m.expired(now=30) == "checkpoint"


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """An empty synthetic corpus still schedules every configuration, no target required."""
    from dataclasses import asdict

    def save(name, obj):
        path = tmp_path / name
        path.write_text(json.dumps(obj))
        return path

    apis = tmp_path / "apis.txt"
    apis.write_text("torch.matmul\n")
    cfg = CampaignConfig(
        "cluster",
        apis,
        (),
        save("index.json", {"apis": {"torch.matmul": []}}),
        save("policy.json", asdict(SearchPolicy())),
        {
            v: save(
                f"{v}.json",
                {
                    "version": v,
                    "build": v + "+cu",
                    "fingerprint": "fake-" + v,
                    "python": str(tmp_path / v / "bin/python"),
                    "centaur_root": str(tmp_path / "centaur"),
                    "availability": {"torch.matmul": True},
                },
            )
            for v in VERSIONS
        },
        1,
        1,
        1,
        16,
        5,
        60,
        {k: 600 for k in PHASES},
        "B1",
        tmp_path,
        pilot=True,
    )
    monkeypatch.setattr(scheduler, "_STOP", threading.Event())
    return read_campaign(freeze_campaign(cfg))


def test_worker_isolated_env_and_step(cluster, monkeypatch, tmp_path):
    """FR-4 D1. Fresh build/slot, single GPU, explicit CPUs and no inherited secrets."""
    monkeypatch.setenv("CREDENTIAL_SHOULD_NOT_PASS", "sensitive")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    cfg = replace(cluster, workers_per_gpu=2, threads_per_worker=2)
    for v in VERSIONS:
        item = Item(v, "centaur", "torch.matmul")
        cmd, env = worker_invocation(cfg, item, tmp_path)
        assert (
            cmd[0] == "bwrap" and "--unshare-net" in cmd and cmd[-1] == item.item_id()
        )
        assert str(tmp_path / v / "bin/python") in cmd
        assert (
            "CREDENTIAL_SHOULD_NOT_PASS" not in env
            and env["CUDA_VISIBLE_DEVICES"] == "3"
        )
        assert env["MKL_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "2"
    argv = srun_command(cfg, tmp_path, 0)
    assert {"--gpus-per-task=1", "--cpus-per-task=5", "--ntasks=1"} <= set(argv)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError):
        scheduler.launch_node(cfg.root)
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "0")
    with pytest.raises(ValueError):
        scheduler.launch_node(cfg.root)
    with pytest.raises(ValueError):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        scheduler.gpu_step(cfg.root, tmp_path, 0)


def test_missing_done_and_cross_item(cluster):
    """FR-7. Rebuild a missing marker, refuse to attribute another item's results."""
    item = Item("2.15.0", "mirage", "torch.matmul")
    folder = cluster.root / "items" / item.item_id()
    with FileJournal(folder, "a") as j:
        j.finalize(
            {
                "status": "completed",
                "item": item.item_id(),
                "campaign": file_sha(cluster.root / "campaign.json"),
            }
        )
    (folder / "DONE").unlink()
    (folder / "item.json").unlink()
    scheduler.supervise(cluster, item)
    with FileJournal(folder, "check", readonly=True) as j:
        assert j.finalized()
    other = Item("2.7.1", "centaur", "torch.matmul")
    target = cluster.root / "items" / other.item_id()
    target.parent.mkdir(parents=True)
    folder.rename(target)
    with pytest.raises((OSError, ValueError), match="item|identity|binding"):
        scheduler.supervise(cluster, other)


def test_mocked_worker_empty_and_unsupported(cluster, monkeypatch):
    """FR-2/4/5. Empty and unavailable APIs have different outcomes and zero calls."""
    import torch

    from mirage.cluster import environment, worker

    monkeypatch.setattr(
        environment,
        "verify_environment",
        lambda env: {"bytes": 40 * 2**30, "uuid": "GPU-test"},
    )
    fractions = []
    samples = []
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda f, i: fractions.append((f, i)),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("MIRAGE_ATTEMPT", "1")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    import time
    from typing import cast

    fake = cast(
        worker.Signals,
        SimpleNamespace(
            start=time.monotonic(),
            stop=threading.Event(),
            send=lambda *args: None,
            sample=lambda: samples.append(1),
            monitor=SimpleNamespace(peaks={}, heartbeat_gap=1.0),
            pss_peak_kib=32,
            device_peak_mib=20,
        ),
    )
    for v, expected in zip(VERSIONS, ("unsupported", "completed"), strict=True):
        item = Item(v, "centaur", "torch.matmul")
        if v == "2.7.1":
            f = cluster.environments[v]
            f.write_text(
                json.dumps(
                    {
                        **json.loads(f.read_bytes()),
                        "availability": {"torch.matmul": False},
                    }
                )
            )
        assert worker._run(cluster, item, fake) == 0
        folder = cluster.root / "items" / item.item_id()
        with FileJournal(folder, "read", readonly=True) as j:
            assert j.finalized()
        result = json.loads((folder / "item.json").read_bytes())
        assert result["status"] == expected
        assert (
            result["counts"]["originals"] == result["counts"]["device_executions"] == 0
        )
    assert fractions == [(0.4, 0), (0.4, 0)]
    assert len(samples) >= 4


@pytest.mark.parametrize(
    ("exit_status", "expected"),
    [(-9, "poisoned"), (70, "integration_error"), (75, None)],
)
def test_mock_supervision(cluster, monkeypatch, exit_status, expected):
    """FR-6. A signal has no CO verdict. A controlled stop consumes no restart."""
    calls = []

    class Fake:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs["env"]["MIRAGE_ATTEMPT"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def poll(self):
            return exit_status

    monkeypatch.setattr(scheduler.subprocess, "Popen", Fake)
    monkeypatch.setattr(scheduler, "_monitor", lambda *args: (exit_status, None))
    item = Item("2.15.0", "mirage", "torch.matmul")
    scheduler.supervise(replace(cluster, max_restarts=1), item)
    folder = cluster.root / "items" / item.item_id()
    with FileJournal(folder, "check", readonly=True) as j:
        assert j.finalized() == bool(expected)
        events = [e["event"] for e in j.events()]
        assert "co_end" not in events and events.count("restart") == int(
            exit_status == -9
        )
    assert len(set(calls)) == len(calls) == (2 if exit_status == -9 else 1)
    if expected:
        final = json.loads((folder / "item.json").read_bytes())
        assert final["status"] == expected and final["remaining"]


def test_stop_signal_reaches_queue_and_worker(cluster, tmp_path, monkeypatch):
    """FR-4/6. A warning crosses both wrappers without relying on signal forwarding."""
    from typing import Any, cast

    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "8")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    observed = []

    class Step:
        returncode = None

        def __init__(self, args, **kwargs):
            self.queue = Path(args[-2])
            self.count = 0
            scheduler._STOP.set()

        def poll(self):
            self.count += 1
            if (self.queue / "STOP").exists():
                observed.append(True)
                self.returncode = 0
            elif self.count > 5:
                self.returncode = 1
            return self.returncode

        def send_signal(self, *args):
            pytest.fail("relied on srun forwarding a user signal")

        def wait(self):
            return self.returncode

    monkeypatch.setattr(scheduler.subprocess, "Popen", Step)
    scheduler.launch_node(cluster.root)
    assert observed
    monitor = ProgressMonitor(
        60, {str(p): 600.0 for p in PHASES}, now=scheduler.time.monotonic()
    )
    path = tmp_path / "worker-stop"
    cast(Any, monitor).stop_file = path
    with (tmp_path / "empty.pipe").open("w+b") as stream:

        class Worker:
            stdout = stream
            returncode = 75
            polls = 0

            def poll(self):
                self.polls += 1
                return 75 if self.polls > 1 else None

            def send_signal(self, *args):
                pytest.fail("sent warning to container wrapper")

        assert scheduler._monitor(cast(Any, Worker()), monitor) == (75, None)
    assert path.exists()


def test_monitor_ignores_late_ticks_and_records_last_phase(
    cluster, tmp_path, monkeypatch
):
    """FR-6. A late message cannot cancel an already expired progress deadline."""
    import time
    from typing import Any, cast

    with (tmp_path / "pipe").open("w+b") as stream:
        stream.write(b'mirage:["mutation",["next"]]\n')
        stream.seek(0)
        fake = SimpleNamespace(stdout=stream, poll=lambda: None, returncode=-15)
        stopped = []
        monkeypatch.setattr(
            scheduler, "_stop_process", lambda proc: stopped.append(proc)
        )
        monitor = ProgressMonitor(
            60, {str(p): 5.0 for p in PHASES}, now=time.monotonic() - 10
        )
        assert scheduler._monitor(cast(Any, fake), monitor) == (-15, "materialization")
        assert stopped == [fake] and not monitor.key


def test_environment_checks_before_restoring(monkeypatch):
    """D6. Validate the sole visible GPU, exact version and all dependency fingerprints."""
    import torch

    from mirage.centaur.execution import version
    from mirage.cluster import environment
    from mirage.contracts import digest

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError):
        environment.cuda_device()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(name="fake", total_memory=123, uuid="fake-uuid"),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (9, 0))
    monkeypatch.setattr(environment, "_driver", lambda: "driver")
    monkeypatch.setattr(
        environment,
        "_identity",
        lambda root, device: {
            "build": str(torch.__version__),
            "dependencies": "fixture",
        },
    )
    monkeypatch.delenv("MIRAGE_ENV_FINGERPRINT", raising=False)
    identity = {"build": str(torch.__version__), "dependencies": "fixture"}
    env = {
        "centaur_root": "fixture",
        "build": str(torch.__version__),
        "version": version(),
        "preflight": {"status": "passed"},
        "fingerprint": digest(identity).hex(),
    }
    assert environment.verify_environment(env)["uuid"] == "fake-uuid"
    for key in ("build", "version", "fingerprint"):
        with pytest.raises(RuntimeError):
            environment.verify_environment({**env, key: "wrong"})
    with pytest.raises(RuntimeError):
        environment.verify_environment({**env, "preflight": {"status": "failed"}})


def test_sandbox_for_setup_and_replay(cluster, tmp_path, monkeypatch):
    """Milestone D1, parallel D6. The CLI launches all data-consuming helpers isolated."""
    from mirage import cli

    # Do not call Centaur or a GPU. Capture only the planned child argv.
    commands = []
    src = tmp_path / "centaur"
    src.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (src / "torch_apis.txt").write_text("torch.matmul\n")
    monkeypatch.setenv("INHERITED_TOKEN", "never pass")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    def intercepted(argv, *, env, **kwargs):
        assert (
            argv[0] == "bwrap"
            and "--unshare-net" in argv
            and "INHERITED_TOKEN" not in env
        )
        commands.append(argv)
        i = argv.index("--output")
        result = Path(argv[i + 1])
        if "prepare" in argv:
            result.mkdir()
            (result / "index.json").write_text("{}")
        else:
            result.write_text('{"test":true}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(scheduler.subprocess, "run", intercepted)
    monkeypatch.setattr("mirage.environment.pinned_checkout", lambda path: None)

    def forbidden(*args, **kwargs):
        pytest.fail("operation escaped the isolated child")

    monkeypatch.setattr("mirage.environment.preflight", forbidden)
    monkeypatch.setattr("mirage.corpus.freeze_corpus", forbidden)
    monkeypatch.setattr("mirage.replay.replay", forbidden)
    for operation in ("preflight", "prepare", "replay"):
        out = tmp_path / (operation + "-output")
        args = [operation, "--output", str(out)]
        if operation == "replay":
            args.extend(
                [
                    str(cluster.root),
                    "--item",
                    "2.7.1/mirage/torch.matmul",
                    "--case-id",
                    "example",
                ]
            )
        else:
            args.extend(["--centaur-root", str(src)])
        if operation == "prepare":
            args.extend(["--inputs", str(inputs)])
        assert cli.dispatch(args) == 0 and out.exists()
        assert str(out.parent) not in [
            commands[-1][i + 1] for i, arg in enumerate(commands[-1]) if arg == "--bind"
        ]
    assert str(tmp_path / "2.7.1/bin/python") in commands[2]
    assert str(inputs) in commands[1]
    assert len(commands) == 3


def test_setup_scripts_and_cli(tmp_path):
    """Parallel D6. Shell entry points and CLI template generation never submit implicitly."""
    import subprocess

    from mirage.cli import dispatch

    script = Path(__file__).parents[1] / "scripts" / "setup-workers.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    out = subprocess.run(
        ["bash", str(script), "--help"], capture_output=True, text=True, check=True
    )
    assert "3.12" in out.stdout and "3.14" in out.stdout
    apis = tmp_path / "selected"
    apis.write_text("torch.add\ntorch.matmul\n")
    new = tmp_path / "setup"
    assert (
        dispatch(
            ["init", str(new), "--apis", str(apis), "--output-root", str(tmp_path)]
        )
        == 0
    )
    assert (new / "apis.txt").read_bytes() == apis.read_bytes()
    assert (
        len(json.loads((new / "search_policy.json").read_bytes())["transforms"]) == 40
    )
    with pytest.raises(SystemExit):
        dispatch(["init", str(new)])


@pytest.mark.parametrize("stage", ["start", "entered", "target", "vjp"])
def test_supervisor_closes_pending_once(cluster, monkeypatch, stage):
    """Parallel FR-6/7. A stopped worker leaves known costs and unknown reachability distinct."""
    from mirage.analysis import summarize

    item = Item("2.15.0", "mirage", "torch.matmul")
    folder = cluster.root / "items" / item.item_id()
    cid = "example"
    key = ("executions", cid, "co" if stage != "vjp" else "gradient_mutant", "cpu", "0")
    detail = {
        "mode": "gradient" if stage == "vjp" else "original",
        "role": key[2],
        "device": "cpu",
    }
    launches = []

    class Fake:
        def __init__(self, *args, **kw):
            attempt = kw["env"]["MIRAGE_ATTEMPT"]
            launches.append(attempt)
            if len(launches) > 1:
                return
            with FileJournal(folder, attempt) as journal:
                journal.commit(
                    ("executions", "worker", attempt),
                    {
                        "event": "worker",
                        "summary": {"host": "test", "attempt": attempt},
                    },
                )
                journal.commit(
                    ("executions", cid, "case", "start"),
                    {
                        "event": "case_start",
                        "summary": {"original": True, "corpus_id": "s"},
                    },
                )
                if stage != "vjp":
                    journal.commit(
                        ("comparisons", cid, "co", "start"), {"event": "co_start"}
                    )
                for state in ("start", "entered", "target", "end"):
                    journal.commit(
                        (*key, state), {"event": "device_" + state, "summary": detail}
                    )
                    if state == stage:
                        break
                if stage == "vjp":
                    for state in ("start", "entered"):
                        journal.commit(
                            (*key, "vjp", state),
                            {"event": "vjp_" + state, "summary": detail},
                        )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def poll(self):
            return -15

    monkeypatch.setattr(scheduler.subprocess, "Popen", Fake)
    monkeypatch.setattr(scheduler, "_monitor", lambda *args: (-15, "heartbeat"))
    scheduler.supervise(replace(cluster, max_restarts=1), item)
    with FileJournal(folder, "read", readonly=True) as journal:
        events = list(journal.events())
        (lost,) = [e for e in events if e["event"] == "interrupted_call"]
        assert (
            lost["summary"]["reason"] == "timeout"
            and lost["summary"]["attempt"] == launches[0]
        )
        assert lost["summary"]["cost"] == (None if stage == "start" else 1)
        assert lost["summary"]["reached_api"] == (
            True if stage in ("target", "vjp") else None
        )
        assert tuple(lost["key"][:-1]) == ((*key, "vjp") if stage == "vjp" else key)
        summary = summarize(events)
        assert not summary["co"] and summary["counts"]["suspects"] == 0
        assert summary["counts"]["vjp_calls"] == int(stage == "vjp")
        assert summary["counts"]["co_aborted"] == int(stage != "vjp")
        assert summary["cases"][0]["cost"] == (
            None if stage == "start" else int(stage != "vjp")
        )
    result = json.loads((folder / "item.json").read_bytes())
    assert result["status"] == "poisoned" and result["counts"] == summary["counts"]
    assert result["history"][0]["host"] == "test" and result["times"]["checkpoint"] >= 0
    assert result["remaining"] and result["elapsed"] >= 0


def test_completed_prefix_before_next_fetch(monkeypatch):
    """Parallel D6. Include work on case ten and exclude any time spent loading eleven."""
    from mirage.centaur import corpus
    from mirage.cluster import worker
    from mirage.contracts import TestCase as Case

    clock = [1.0]
    observed = []

    def rows(index, api, indices):
        for i in indices:
            clock[0] += 2.0
            yield Case(api, str(i), {})

    monkeypatch.setattr(corpus, "frozen_cases", rows)
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    stream = worker._stream(
        Path("index"), "torch.matmul", list(range(11)), 1.0, observed.append
    )
    for i, c in enumerate(stream):
        assert c.corpus_id == str(i)
        clock[0] += 3.0
    assert observed == [50.0]
    observed.clear()
    assert (
        len(
            list(
                worker._stream(
                    Path("index"), "torch.matmul", list(range(10)), 1.0, observed.append
                )
            )
        )
        == 10
    )
    assert not observed


def test_worker_isolation_scopes_cluster_mounts(cluster, tmp_path):
    """Parallel FR-4/5. Both workers use the same deterministic BLAS and scoped inputs."""
    for v in VERSIONS:
        item = Item(v, "centaur", "torch.matmul")
        folder = cluster.root / "items" / item.item_id()
        folder.mkdir(parents=True)
        cmd, env = worker_invocation(cluster, item, tmp_path / "scratch")
        reads = [cmd[i + 1] for i, flag in enumerate(cmd) if flag == "--ro-bind"]
        assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert str(cluster.root) not in reads
        assert str(cluster.root / "corpus" / item.api) in reads
        assert str(cluster.root / "campaign.json") in reads
        assert str(cluster.root / "campaign.sha256") in reads
        assert str(cluster.root / "manifest.jsonl") in reads
        assert str(cluster.corpus_index) in reads
        assert str(folder) in [
            cmd[i + 1] for i, flag in enumerate(cmd) if flag == "--bind"
        ]


def test_environment_fingerprints_lock_and_runtime(tmp_path, monkeypatch):
    """Parallel D6. Build settings and dependency lock changes invalidate checkpoints."""
    from mirage.cluster import environment
    from mirage.contracts import digest
    from mirage.storage.journal import file_sha

    lock = tmp_path / "mirage-requirements.txt"
    lock.write_text("torch==2.15.0\n")
    monkeypatch.setattr(environment.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        environment,
        "distributions",
        lambda: [SimpleNamespace(metadata={"Name": "test"}, version="1")],
    )
    importer = environment.importlib.import_module
    monkeypatch.setattr(
        environment.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(__version__="fixture")
            if name == "numpy"
            else importer(name)
        ),
    )
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for file in ("signatures.json", "requirements.txt"):
        (tmp_path / file).write_text("fixture")
    gpu = {"gpu": "fake", "driver": "test", "bytes": 123, "capability": [9, 0]}
    original = environment._identity(tmp_path, gpu)
    assert original["dependency_lock_sha256"] == file_sha(lock)
    assert original["settings"]["cublas_workspace_config"] == ":4096:8"
    assert original["installed_packages"] == [("test", "1")]
    monkeypatch.setenv("MIRAGE_ENV_FINGERPRINT", digest(original).hex())
    assert environment._identity(tmp_path, gpu) == original
    lock.write_text("other lock")
    assert environment._identity(tmp_path, gpu) != original


@pytest.mark.parametrize("early_stop", [False, True])
def test_launch_timing_and_separate_queue_delay(cluster, monkeypatch, early_stop):
    """Parallel FR-4/7 and time planning. Only measured delays, one record per submission."""
    from mirage.analysis import analyze

    monkeypatch.setenv("SLURM_JOB_ID", "fake")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "8")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    monkeypatch.setenv("SLURM_JOB_START_TIME", "125")
    if early_stop:
        monkeypatch.delenv("SLURM_JOB_SUBMIT_TIME", raising=False)
        monkeypatch.delenv("MIRAGE_SUBMITTED_AT", raising=False)
    else:
        monkeypatch.setenv("SLURM_JOB_SUBMIT_TIME", "100")
    monkeypatch.setattr(scheduler, "_signals", lambda: None)

    class FakeStep:
        def __init__(self, *args, **kwargs):
            if early_stop:
                scheduler._STOP.set()

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(scheduler.subprocess, "Popen", FakeStep)
    scheduler.launch_node(cluster.root)
    report = analyze(cluster.root)
    assert report["incomplete"] and report["campaign_elapsed_seconds"] >= 0
    (submission,) = report["submissions"]
    assert submission["job"] == "fake" and submission["node"] == 0
    assert submission["outcome"] == ("stopped" if early_stop else "finished")
    assert submission["queue_delay_seconds"] == (None if early_stop else 25)
    assert submission["elapsed"] >= 0 and submission["started"] <= submission["ended"]
    assert not report["items"]["2.15.0/mirage/torch.matmul"]["counts"]["cases"]


def test_timing_concurrent_windows(tmp_path):
    """Parallel D6. Count concurrent nodes once and keep resubmission gaps visible."""
    from mirage.cluster import timing

    root = tmp_path / "submissions"
    root.mkdir()
    rows = [(0, 10), (3, 8), (8, 15), (20, 30)]
    for i, (a, b) in enumerate(rows):
        (root / f"{i}.json").write_text(
            json.dumps(
                {
                    "campaign": "abc",
                    "started": a,
                    "ended": b,
                    "node": i,
                    "job": "fixture",
                    "launcher_seconds": i,
                    "shutdown_seconds": 2,
                }
            )
        )
    report = timing.submission_times(tmp_path, "abc")
    assert report["campaign_elapsed_seconds"] == 30
    assert report["active_wall_seconds"] == 25
    assert report["launcher_shutdown_seconds"] == 5
    with pytest.raises(ValueError, match="campaign"):
        timing.submission_times(tmp_path, "other")


def test_gpu_uuid_normalization_for_device_sampling(monkeypatch):
    """Parallel FR-4/5. Preserve physical UUIDs across torch property display formats."""
    import torch

    from mirage.cluster import environment

    raw = "00112233-4455-6677-8899-aabbccddeeff"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 0))
    monkeypatch.setattr(environment, "_driver", lambda: "fixture")
    for value in (raw, "GPU-" + raw):
        gpu = SimpleNamespace(name="fixture", total_memory=1, uuid=value)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i, gpu=gpu: gpu)
        assert environment.cuda_device()["uuid"] == "GPU-" + raw


def test_large_prefix_verified_in_chunks(tmp_path, monkeypatch):
    """Parallel FR-6/7. A long verified prefix keeps its own bounded checkpoint gaps."""
    from mirage.storage import journal as module

    with FileJournal(tmp_path, "old") as previous:
        for idx in range(150):
            previous.commit(
                ("exploration", "path", str(idx)), {"event": "record", "order": idx}
            )
    t = [0.0]
    tracker = ProgressMonitor(1e6, {str(k): 100.0 for k in PHASES}, now=0)
    seen = []

    def progress(phase, key):
        tracker.progress(phase, key, now=t[0])
        seen.append((phase, key))

    check_file = module.file_sha

    def verify(path):
        if path.parent.name == "replay":
            t[0] += 1
            assert tracker.expired(now=t[0]) is None
        return check_file(path)

    monkeypatch.setattr(module, "file_sha", verify)
    with FileJournal(tmp_path, "new", notify=progress) as j:
        assert len(list(j.events())) == 150
        assert len([k for p, k in seen if p == "checkpoint" and k[0] == "exit"]) >= 2
        assert tracker.checkpoint is None
        j.finalize({"status": "completed"})
        assert j.finalized() and tracker.checkpoint is None
    assert t[0] >= 300 and tracker.expired(now=t[0]) is None


def test_failed_commit_never_announces_success(tmp_path, monkeypatch):
    """Parallel FR-6/7. A failed sync cannot pause and successfully resume a work clock."""
    progress = []
    with FileJournal(
        tmp_path, "one", notify=lambda phase, key: progress.append(key)
    ) as j:

        def fail(*args):
            raise OSError("injected write failure")

        monkeypatch.setattr(j, "_publish", fail)
        with pytest.raises(OSError):
            j.commit(("executions", "failure"), {"event": "failure"})
        assert not [key for key in progress if key[0] == "exit"]
        assert not list(j.events())


def test_analyze_uses_complete_checkpoint_timing(cluster):
    """Parallel FR-7. Use verified phase totals including durable sync and publication time."""
    from mirage.analysis import analyze

    item = Item("2.15.0", "mirage", "torch.matmul").item_id()
    with FileJournal(cluster.root / "items" / item, "worker") as j:
        j.commit(("executions", "sample"), {"event": "sample"})
        j.finalize(
            {
                "item": item,
                "campaign": file_sha(cluster.root / "campaign.json"),
                "status": "completed",
                "elapsed": 1.0,
                "times": {"checkpoint": 0.25},
            }
        )
    report = analyze(cluster.root)
    assert report["items"][item]["times"]["checkpoint"] == 0.25
    assert (
        report["releases"]["2.15.0"]["configurations"]["mirage"]["times"]["checkpoint"]
        == 0.25
    )


def test_failed_start_preserves_item_assignment(cluster, monkeypatch):
    """Parallel D4/FR-7. Even a startup failure retains its placement and worker identity."""
    from contextlib import nullcontext

    item = Item("2.7.1", "mirage", "torch.matmul")

    class Failed:
        def poll(self):
            return 70

    monkeypatch.setattr(
        scheduler.subprocess, "Popen", lambda *a, **kw: nullcontext(Failed())
    )
    monkeypatch.setattr(scheduler, "_monitor", lambda *a: (70, None))
    scheduler.supervise(cluster, item)
    row = next(
        json.loads(line)
        for line in (cluster.root / "manifest.jsonl").read_text().splitlines()
        if json.loads(line)["item"] == item.item_id()
    )
    summary = json.loads(
        (cluster.root / "items" / item.item_id() / "item.json").read_bytes()
    )
    assert summary["status"] == "integration_error"
    assert summary["placement"] == {
        "policy": "B1",
        "node": row["node"],
        "position": row["position"],
        "weight": row["weight"],
    }
    assert summary["environment"] == "fake-2.7.1"
    meta = json.loads((cluster.root / "campaign.json").read_bytes())
    assert summary["corpus"] == meta["corpus"] and summary["policy"] == meta["policy"]


@pytest.mark.parametrize("memory", [None, "184320", "184323"])
def test_step_share(cluster, tmp_path, monkeypatch, memory):
    """Parallel FR-4. Each step claims one GPU and fits its share of node memory."""
    monkeypatch.setenv("SLURM_GPUS_PER_NODE", "4")
    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    if memory is not None:
        monkeypatch.setenv("SLURM_MEM_PER_NODE", memory)
    cfg = replace(cluster, gpus_per_node=4, workers_per_gpu=8)
    argv = srun_command(cfg, tmp_path, 0)
    assert {"--gpus-per-node=1", "--gpus-per-task=1", "--cpus-per-task=9"} <= set(argv)
    if memory is None:
        assert not any(arg.startswith("--mem=") for arg in argv)
    else:
        assert "--mem=46080M" in argv


def test_step_share_launch_node(cluster, monkeypatch):
    """Parallel FR-4 E2E. A four-GPU allocation admits four simultaneous steps."""
    root = freeze_campaign(replace(cluster, name="four-gpus", gpus_per_node=4))
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "40")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "4")
    monkeypatch.setenv("SLURM_GPUS_PER_NODE", "4")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "184320")
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    calls = []

    class Step:
        def __init__(self, argv, **kwargs):
            calls.append(argv)

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(scheduler.subprocess, "Popen", Step)
    scheduler.launch_node(root)
    assert [command[-1] for command in calls] == ["0", "1", "2", "3"]
    for command in calls:
        assert {"--exclusive", "--exact", "--gpus-per-node=1", "--mem=46080M"} <= set(
            command
        )
