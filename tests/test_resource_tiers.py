"""Parallel Execution FR-1–7, tiered pilot, replay and formal admission."""

import json
from collections import Counter, deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mirage.cli import dispatch
from mirage.cluster import campaign, placement, scheduler
from mirage.cluster.pilot import pilot_report
from mirage.contracts import canonical
from mirage.storage.journal import FileJournal, file_sha
from tests import test_campaign
from tests.test_campaign import write_json

GIB = 2**30
base_config = test_campaign.config


def tensor(n, obj=0, storage=0, dtype="uint8"):
    return {"object": obj, "storage": storage, "dtype": dtype, "shape": [n]}


def profile(*tensors):
    return {
        "tensors": list(tensors),
        "primaries": len({t["object"] for t in tensors}),
        "tensor_list": False,
    }


def make_plan(table):
    from mirage.cluster.resources import TierPlan

    return TierPlan.build(
        table,
        free_bytes_after_freeze=100 * GIB,
        ordinary_headroom_gib=8,
        large_headroom_gib=2,
    )


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_exact_byte_boundary(offset):
    """FR-1–3. Promote all rows at the inclusive byte threshold."""
    plan = make_plan(
        {
            "torch.a": [profile(tensor(1)), profile(tensor(GIB + offset))],
            "torch.empty": [],
        }
    )
    assert (plan.kind("torch.a") == "large") == (offset >= 0)
    assert plan.kind("torch.empty") == "ordinary"
    assert plan.minimum_free_bytes == 10 * GIB


def test_shapes_references_and_views():
    """FR-3. Repeated slots count once. Two views on the same storage both count."""
    from mirage.cluster.resources import logical_bytes

    single = tensor(5, dtype="torch.float32")
    assert logical_bytes(profile(single, single, tensor(2, 1, 0, "float32"))) == 28
    assert logical_bytes(profile({**single, "shape": []})) == 4
    assert logical_bytes(profile({**single, "shape": [8, 0, 7]})) == 0
    assert logical_bytes(profile()) == 0


@pytest.mark.parametrize(
    "bad", ["dtype", "object", "shape", "missing", "negative", "alias", "count"]
)
def test_invalid_profiles_fail_closed(bad):
    """FR-1/3. Never infer a small input from missing or contradictory profiles."""
    from mirage.cluster.resources import logical_bytes

    row = profile(tensor(12))
    if bad == "missing":
        del row["tensors"]
    elif bad == "negative":
        row["tensors"][0]["shape"] = [-2]
    elif bad == "alias":
        row["tensors"].append(tensor(4))
    elif bad == "count":
        row["primaries"] = 2
    else:
        del row["tensors"][0][bad]
    with pytest.raises(ValueError):
        logical_bytes(row)


@pytest.fixture
def tiered(base_config):
    """Two ordinary APIs and four large APIs including a potential RO witness."""
    cfg = base_config
    source = cfg.output_root / "input.json"
    table = {}
    for k, size in enumerate([4, 8, GIB, GIB + 2, 17 * GIB, 65 * GIB]):
        name = f"torch.op{k}"
        table[name] = [
            dict(
                profile(tensor(6, dtype="float32") if i != 2 else tensor(size)),
                id=f"{name}-{i}",
                index=i,
                file=source.name,
                sha256=file_sha(source),
            )
            for i in range(4)
        ]
    cfg.api_list.write_text("\n".join(table) + "\n")
    write_json(cfg.corpus_index, {"apis": table})
    for path in cfg.environments.values():
        env = json.loads(path.read_bytes())
        write_json(
            path,
            {
                **env,
                "availability": dict.fromkeys(table, True),
                "bytes": 140 * GIB,
                "preflight": {"status": "passed"},
            },
        )
    return replace(
        cfg, tiers=make_plan(table), nodes=1, gpus_per_node=4, max_cases_per_api=2
    )


def test_frozen_matrix_and_caps(tiered):
    """FR-2/3 E2E. Classify before sampling and keep one immutable matrix."""
    cfg = tiered
    source = write_json(cfg.output_root / "settings.json", cfg.as_dict())
    assert (
        dispatch(
            [
                "pilot",
                str(source),
                "--stage",
                "sweep",
                "--name",
                "control",
                "--workers-per-gpu",
                "8",
            ]
        )
        == 0
    )
    root = cfg.output_root / "control"
    assert set(json.loads((root / "campaign.json").read_bytes())["selected"]) == {
        "torch.op0",
        "torch.op1",
    }
    assert campaign.read_campaign(root).tiers == cfg.tiers
    diagnostic = campaign.freeze_campaign(
        replace(cfg, name="capacity", gpus_per_node=1), stage="capacity"
    )
    meta = json.loads((diagnostic / "campaign.json").read_bytes())
    assert meta["selected"] == {"torch.op2": [0, 2], "torch.op4": [2], "torch.op5": [2]}
    assert {i.torch_version for i, _ in campaign.manifest_rows(diagnostic)} == set(
        campaign.VERSIONS
    )
    assert all(
        i.configuration == "mirage" for i, _ in campaign.manifest_rows(diagnostic)
    )
    root = campaign.freeze_campaign(replace(cfg, name="all", nodes=4))
    data = json.loads((root / "campaign.json").read_bytes())
    assert data["tier_digest"] == cfg.tiers.fingerprint()
    assert all(len(v) == 2 for v in data["selected"].values())
    rows = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["item"] for r in rows}) == 96
    for k in range(6):
        items = [r for r in rows if r["item"].endswith(f"/torch.op{k}")]
        assert len(items) == 16 and {r["tier"] for r in items} == (
            {"large"} if k >= 2 else {"ordinary"}
        )
    for label in ("ordinary", "large"):
        group = [r for r in rows if r["tier"] == label]
        assert [(r["item"], r["node"]) for r in group] == placement.lpt(
            {r["item"]: r["weight"] for r in group}, 4
        )
    positions = Counter()
    for row in rows:
        key = row["tier"], row["node"]
        assert row["position"] == positions[key]
        positions[key] += 1
        assert row["weight"] == (2 if "/centaur/" in row["item"] else 2 + 512 * 2)
    assert any(2 not in data["selected"][f"torch.op{k}"] for k in range(2, 6))
    assert all(cfg.for_api(f"torch.op{k}").gpu_memory_gib == 134 for k in range(2, 6))
    assert cfg.for_api("torch.op0").gpu_memory_gib == 16


@pytest.mark.parametrize("fault", ["digest", "missing", "manifest", "maximum"])
def test_changed_tier_cannot_resume(tiered, fault):
    """FR-6/7. Rebinding the outer checksum cannot silently select the old policy."""
    root = campaign.freeze_campaign(tiered)
    f = root / "campaign.json"
    data = json.loads(f.read_bytes())
    if fault == "digest":
        data["tier_digest"] = "other"
    elif fault == "missing":
        del data["settings"]["tiers"]
    elif fault == "manifest":
        path = root / "manifest.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["tier"] = "large" if rows[0]["tier"] == "ordinary" else "ordinary"
        path.write_text("".join(canonical(row) + "\n" for row in rows))
        data["checksums"]["manifest.jsonl"] = file_sha(path)
    else:
        path = root / "corpus/index.json"
        frozen = json.loads(path.read_bytes())
        frozen["apis"]["torch.op5"][2]["tensors"][0]["shape"] = [1]
        write_json(path, frozen)
        data["checksums"]["corpus/index.json"] = file_sha(path)
    write_json(f, data)
    (root / "campaign.sha256").write_text(file_sha(f))
    with pytest.raises((ValueError, OSError)):
        campaign.read_campaign(root)
        list(campaign.manifest_rows(root))


def test_mixed_simulation():
    """FR-2. The first GPU becomes ordinary only after the large queue drains."""
    large = {"torch.large"}
    durations = {f"v/c/torch.op{i}": 4.0 for i in range(6)}
    durations["v/c/torch.large"] = 6.0
    result = placement.simulate_assignment(
        durations, durations, 1, 4, large_apis=large, workers_per_gpu=2
    )
    assert result["makespan"] == 10.0
    assert result["imbalance"] == 1.0


def test_mixed_resources(tiered, monkeypatch, tmp_path):
    """FR-4. One exclusive large lane, three ordinary steps, reserve 96 GiB."""
    cfg = replace(tiered, workers_per_gpu=8)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(1600 * 1024))
    for gpu in range(4):
        cmd = scheduler.srun_command(cfg, tmp_path, gpu)
        assert f"--mem={(1024 if gpu == 0 else 160) * 1024}M" in cmd
        assert "--cpus-per-task=9" in cmd and "--gpus-per-node=1" in cmd
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(1599 * 1024))
    with pytest.raises(ValueError):
        scheduler.srun_command(cfg, tmp_path, 1)
    assert cfg.for_api("torch.op4").workers_per_gpu == 1
    assert cfg.for_api("torch.op0").workers_per_gpu == 8


def test_tier_switch_after_drain(tiered, monkeypatch, tmp_path):
    """FR-4. The exclusive step rechecks headroom before serving ordinary work."""
    cfg = replace(tiered, workers_per_gpu=2)
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "LARGE").touch()
    monkeypatch.setattr(scheduler, "read_campaign", lambda root: cfg)
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    monkeypatch.setattr(scheduler, "_STOP", scheduler.threading.Event())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    events: list[Any] = []

    def memory(*args, **kwargs):
        events.append("memory")
        return str(140 * 1024)

    def slots(config, queue, gpu, slot, *, large=False):
        events.append((large, slot))

    monkeypatch.setattr(scheduler.subprocess, "check_output", memory)
    monkeypatch.setattr(scheduler, "_serve_slot", slots)
    scheduler.gpu_step(tmp_path, queue, 0)
    assert events[:3] == ["memory", (True, 0), "memory"]
    assert set(events[3:]) == {(False, 0), (False, 1)}
    scheduler._STOP.clear()
    events.clear()
    scheduler.gpu_step(tmp_path, queue, 1)
    assert events[0] == "memory" and set(events[1:]) == {(False, 0), (False, 1)}


def test_recheck_refuses_insufficient_memory(tiered, monkeypatch, tmp_path):
    """FR-4. A low reading after the large worker exits prevents any ordinary worker."""
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "LARGE").touch()
    monkeypatch.setattr(scheduler, "read_campaign", lambda root: tiered)
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    monkeypatch.setattr(scheduler, "_STOP", scheduler.threading.Event())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    readings = iter([str(140 * 1024), str(24 * 1024 - 1)])
    monkeypatch.setattr(
        scheduler.subprocess, "check_output", lambda *a, **kw: next(readings)
    )
    served = []
    monkeypatch.setattr(
        scheduler, "_serve_slot", lambda *a, large=False: served.append(large)
    )
    with pytest.raises(ValueError):
        scheduler.gpu_step(tmp_path, queue, 0)
    assert served == [True]


def test_disk_guard_blocks_claim(tiered, monkeypatch):
    """FR-6/7. Preserve a pending item below the reserve, including a large one."""
    from mirage.cluster.resources import enough_space

    assert enough_space(tiered, 10 * GIB)
    assert not enough_space(tiered, 10 * GIB - 1)
    assert enough_space(replace(tiered, tiers=None), 0)
    import shutil

    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * GIB - 1)
    )
    monkeypatch.setattr(scheduler, "_STOP", scheduler.threading.Event())
    jobs = deque(["2.7.1/mirage/torch.op4", "2.7.1/mirage/torch.op0"])
    original = list(jobs)
    monkeypatch.setattr(
        scheduler.subprocess,
        "Popen",
        lambda *a, **kw: pytest.fail("step launched below reserve"),
    )
    scheduler._run_steps(tiered, jobs, {"launcher_seconds": None})
    assert list(jobs) == original and scheduler._STOP.is_set()


def test_storage_planning(tiered):
    """FR-7. Include simultaneous writers as well as completed, shared contents."""
    from mirage.cluster.resources import storage_check

    args = {
        "ordinary_peak": GIB // 16,
        "large_peak": GIB,
        "retained": 25 * GIB,
        "workers": 8,
    }
    # Four large writers and 96 general writers cost 10 GiB at peak.
    check = storage_check(tiered.tiers, 45 * GIB, **args)
    assert check["fits"] and check["in_flight"] == 10 * GIB
    assert not storage_check(tiered.tiers, 45 * GIB - 1, **args)["fits"]
    with pytest.raises(ValueError):
        storage_check(tiered.tiers, 45 * GIB, **{**args, "large_peak": 0})


def test_large_placement_falls_back_as_one_unit(tiered):
    """FR-2. A single sampled large API cannot identify the large fit."""
    profiles = {f"torch.op{i}": [{"primaries": 1}] * (i + 1) for i in range(5)}
    samples = {
        f"v/mirage/{api}": {
            "completed": True,
            "n": i + 1,
            "m": i**2 + 2,
            "seconds": 4 + i,
        }
        for i, api in enumerate(profiles)
    }
    result = placement.evaluate_placement(
        samples,
        profiles,
        ["v/mirage"],
        256,
        32,
        large_apis={"torch.op4"},
        workers_per_gpu=8,
    )
    assert result["placement"] == "B1"
    assert result["tiers"]["large"]["errors"]
    assert not result["tiers"]["ordinary"]["errors"]


def test_tier_selection_changes_are_rejected(tiered):
    """FR-1/3. Never use an old classification after the population changes."""
    data = json.loads(tiered.corpus_index.read_bytes())
    data["apis"]["torch.op4"][2]["tensors"][0]["shape"] = [7]
    write_json(tiered.corpus_index, data)
    with pytest.raises(ValueError):
        campaign.freeze_campaign(replace(tiered, gpus_per_node=1), stage="functional")


def test_bad_capacity_configuration(tiered):
    """FR-4. Capacity evidence uses one designated worker and one physical card."""
    for changes in (
        {"gpus_per_node": 2},
        {"gpus_per_node": 1, "workers_per_gpu": 2},
        {"gpus_per_node": 1, "tiers": None},
    ):
        with pytest.raises(ValueError):
            campaign.freeze_campaign(replace(tiered, **changes), stage="capacity")


def test_old_or_incomplete_evidence_cannot_admit_tiers(tiered):
    """FR-1/7. No single-policy or incomplete report can admit a tiered campaign."""
    from mirage.cluster.campaign import _validate_resources

    cfg = replace(
        tiered, workers_per_gpu=8, pilot=False, nodes=4, max_cases_per_api=None
    )
    envs = {v: json.loads(f.read_bytes()) for v, f in cfg.environments.items()}
    source = cfg.as_dict()
    evidence = {
        k: source[k]
        for k in (
            *campaign.MEASURED_SETTINGS,
            "gpus_per_node",
            "seed",
            "path_budget",
            "parameter_budget",
            "paths_per_target",
            "max_length",
        )
    }
    evidence.update(headroom_gib=8, accepted=True, missing_checks=[])
    cfg = replace(
        cfg, pilot_evidence=write_json(cfg.output_root / "evidence.json", evidence)
    )
    for extra in (
        {},
        {"tier_digest": cfg.tiers.fingerprint()},
        {"tier_digest": "wrong", "capacity": {}},
    ):
        with pytest.raises(ValueError):
            _validate_resources(cfg, None, {**evidence, **extra}, envs)


def test_replay_releases_prior_cuda_observations(monkeypatch):
    """FR-5/7. The prior full-size snapshot must be released before replay."""
    import gc
    import weakref

    import torch

    from mirage.centaur import replay
    from mirage.centaur.execution import case_id
    from mirage.contracts import DeviceExecutionResult, TestCase, TestResult

    case = TestCase("torch.unbind", "source", {})
    ref = []

    def obs(t):
        return DeviceExecutionResult(
            "2.7.1", "cuda", "original", True, {}, {}, t, None, {}, {}, 0, None, False
        )

    class Saved:
        def load(self, key):
            if key[-1] == "start":
                return {"case": case, "program": replay.program_identity(case)}
            if key[0] == "comparisons" and key[-2] == "co":
                prior = torch.arange(3.0)
                ref.append(weakref.ref(prior))
                return {"oracle": ("nominal", ""), "observations": (obs(prior),)}
            return None

    monkeypatch.setattr(replay, "program_identity", lambda c: {"api": c.api})

    def compare(log, **kw):
        gc.collect()
        assert ref[0]() is None
        return TestResult(
            case, ("nominal", ""), (obs(torch.arange(3.0)),), 0, None, None
        )

    monkeypatch.setattr(replay, "_co", compare)
    assert (
        replay.replay_case(cast(Any, Saved()), case_id(case), case)["status"]
        == "matched"
    )


def fake_measurement(cfg, stage, *, resume=(), replays=None):
    """Exercise real immutable manifests and journal validation without a CUDA dependency."""
    root = campaign.freeze_campaign(cfg, stage=stage)
    h = json.loads((root / "campaign.json").read_bytes())
    binding = file_sha(root / "campaign.json")
    placed = list(campaign.manifest_rows(root))
    counters = Counter()
    (root / "submissions").mkdir()
    for node in range(cfg.nodes):
        for job in ["1", "2"] if resume else ["1"]:
            stopped = job == "1" and bool(resume)
            start = 1000 * int(job)
            mixed = stage in ("node", "four", "recovery")
            write_json(
                root / "submissions" / f"{node}-{job}.json",
                {
                    "job": job,
                    "campaign": binding,
                    "node": node,
                    "host": f"node-{node}" if job == "1" else f"resumed-{node}",
                    "started": start,
                    "ended": start + 200 / cfg.workers_per_gpu,
                    "launcher_seconds": 0.1,
                    "shutdown_seconds": 0.1,
                    "outcome": "stopped" if stopped else "finished",
                    "transition": None
                    if stopped or not mixed
                    else {"step": "0", "free_mib": 139 * 1024, "at": start + 10},
                },
            )
    for item, node in placed:
        iid = item.item_id()
        tier = cfg.tiers.kind(item.api)
        step = 0 if tier == "large" else counters[node] % cfg.gpus_per_node
        if tier == "ordinary":
            counters[node] += 1
        memory = 134 if tier == "large" else 16
        history = [
            {
                "host": f"node-{node}",
                "job": "1",
                "gpu_uuid": f"GPU-{node}-{step}",
                "step": str(step),
                "startup_seconds": 0.01,
                "fraction": memory / 140,
                "tier": tier,
            }
        ]
        ids = h["selected_ids"][item.api]
        count = 0
        with FileJournal(root / "items" / iid, "fixture") as journal:

            def emit(key, event, **summary):
                journal.commit(key, {"event": event, "summary": summary})

            emit(("executions", "worker", "a"), "worker", **history[0])
            if tier in resume:
                emit(
                    ("executions", "supervisor", "a"),
                    "external",
                    host=history[0]["host"],
                    attempt="a",
                )
                history.append(
                    dict(
                        history[0],
                        host=f"resumed-{node}",
                        gpu_uuid=f"GPU-resumed-{node}-{step}",
                        job="2",
                    )
                )
                emit(("executions", "worker", "b"), "worker", **history[-1])
            for source in ids:
                for original in (
                    [True, False]
                    if stage == "capacity"
                    and item.api == "torch.op2"
                    and source.endswith("-0")
                    else [True]
                ):
                    cid = canonical(
                        (item.api, source, "original" if original else "cuda")
                    )
                    count += 1
                    emit(
                        ("executions", cid, "case", "start"),
                        "case_start",
                        original=original,
                        corpus_id=source,
                    )
                    for dev in ("cpu", "cuda"):
                        emit(
                            ("executions", cid, "co", dev, "0", "target"),
                            "device_target",
                            role="co",
                            device=dev,
                            reached=True,
                        )
                        emit(
                            ("executions", cid, "co", dev, "0", "end"),
                            "device_end",
                            role="co",
                            device=dev,
                            reached=True,
                            return_code=0,
                            infra_error=False,
                        )
                    emit(
                        ("comparisons", cid, "co", "end"), "co_end", category="nominal"
                    )
                    if not original:
                        emit(
                            ("comparisons", cid, "ro", "end"),
                            "ro_end",
                            forward="pass",
                            backward="pass",
                            device="cuda",
                        )
                    emit(
                        ("executions", cid, "case", "end"),
                        "case_end",
                        completed=True,
                        original=original,
                        ro=not original,
                        co=True,
                    )
                    if replays is not None:
                        write_json(
                            replays / f"{item.torch_version}-{item.api}-{count}.json",
                            {
                                "campaign": binding,
                                "item": iid,
                                "case_id": cid,
                                "status": "matched",
                                "co": "nominal",
                                "differences": [],
                                "ro": {}
                                if original
                                else {"forward": "pass", "backward": "pass"},
                            },
                        )
            journal.finalize(
                {
                    "item": iid,
                    "campaign": binding,
                    "status": "completed",
                    "history": history,
                    "restarts": 0,
                    "counts": {
                        "originals": len(ids),
                        "completed": count,
                        "incomplete": 0,
                        "infra_errors": 0,
                        "mutations": count - len(ids),
                    },
                    "times": {},
                    "latency": {},
                    "elapsed": 2,
                    "prefix_seconds": None,
                    "resources": {
                        "device_bytes": 140 * GIB,
                        "device_peak_mib": 2048,
                        "pss_peak_kib": 2048,
                        "allocator_peak": 1000,
                        "reserved_peak": 1200,
                    },
                    "phase_gaps": {"mutation": 220 if tier == "ordinary" else 340},
                    "heartbeat_gap": 3,
                }
            )
    return root


def test_all_gates_and_recovery(tiered, tmp_path):
    """FR-1–7 E2E. Replay, controls, per-tier timing, recovery and uncapped admission."""
    cfg = tiered
    small = replace(cfg, gpus_per_node=1)
    replay = tmp_path / "replays"
    replay.mkdir()
    capacity = fake_measurement(
        replace(small, name="capacity"), "capacity", replays=replay
    )
    functional = fake_measurement(replace(small, name="functional"), "functional")
    sweeps = [
        fake_measurement(replace(small, name=f"w{w}", workers_per_gpu=w), "sweep")
        for w in (1, 2, 4, 8)
    ]
    opts = {"headroom_gib": 8, "functional": functional, "available_cpus": 10}
    missing = pilot_report(sweeps, None, None, **opts)
    assert not missing["accepted"] and "capacity" in missing["missing_checks"]
    opts.update(capacity=capacity, capacity_replays=replay)
    receipt = next(replay.glob("*.json"))
    valid = json.loads(receipt.read_bytes())
    write_json(receipt, {**valid, "campaign": "unrelated"})
    with pytest.raises(ValueError):
        pilot_report(sweeps, None, None, **opts)
    receipt.unlink()
    with pytest.raises(ValueError):
        pilot_report(sweeps, None, None, **opts)
    write_json(receipt, valid)
    first = pilot_report(sweeps, None, None, **opts)
    assert first["tier_digest"] == cfg.tiers.fingerprint()
    assert first["large_deadlines"]["progress_timeout_seconds"]["mutation"] == 1020
    assert first["progress_timeout_seconds"]["mutation"] == 660
    assert first["capacity"]["replays"] >= 8
    cfg = replace(
        cfg,
        pilot_evidence=write_json(tmp_path / "sweep.json", first),
        workers_per_gpu=first["workers_per_gpu"],
        progress_timeout_seconds=first["progress_timeout_seconds"],
    )
    node = fake_measurement(replace(cfg, name="node"), "node")
    record = next((node / "submissions").glob("*.json"))
    status = json.loads(record.read_bytes())
    write_json(record, {**status, "transition": None})
    with pytest.raises(ValueError):
        pilot_report(sweeps, node, None, **opts)
    write_json(record, status)
    model = pilot_report(sweeps, node, None, **opts)
    assert model["placement"] == "B1"
    cfg = replace(
        cfg, nodes=4, pilot_evidence=write_json(tmp_path / "model.json", model)
    )
    four = fake_measurement(replace(cfg, name="four"), "four")
    incomplete = fake_measurement(
        replace(cfg, name="incomplete"), "recovery", resume={"ordinary"}
    )
    with pytest.raises(ValueError):
        pilot_report(sweeps, node, four, recovery=incomplete, **opts)
    recovered = fake_measurement(
        replace(cfg, name="resumed"), "recovery", resume={"ordinary", "large"}
    )
    report = pilot_report(sweeps, node, four, recovery=recovered, **opts)
    assert (
        report["accepted"]
        and report["missing_checks"] == []
        and report["storage"]["fits"]
    )
    approved = write_json(tmp_path / "admitted.json", report)
    settings = write_json(tmp_path / "setup.json", tiered.as_dict())
    assert (
        dispatch(
            [
                "manifest",
                str(settings),
                "--name",
                "full",
                "--formal",
                "--evidence",
                str(approved),
                "--nodes",
                "4",
            ]
        )
        == 0
    )
    full = campaign.read_campaign(tmp_path / "full")
    assert full.for_api("torch.op5").progress_timeout_seconds["mutation"] == 1020
    assert full.for_api("torch.op5").workers_per_gpu == 1
    assert full.for_api("torch.op0").progress_timeout_seconds["mutation"] == 660
    assert all(
        v == list(range(4))
        for v in json.loads((full.root / "campaign.json").read_bytes())[
            "selected"
        ].values()
    )
    assert len(list(campaign.manifest_rows(full.root))) == 96
    with pytest.raises(ValueError):
        campaign.build_manifest(replace(full, tiers=None, pilot_evidence=approved))
    for dropped in ("capacity", "storage", "large_deadlines", "tier_digest"):
        write_json(approved, {k: v for k, v in report.items() if k != dropped})
        with pytest.raises(ValueError):
            campaign.build_manifest(replace(full, pilot_evidence=approved))
