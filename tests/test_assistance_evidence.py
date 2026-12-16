"""Parallel FR-1–7. Separate source compatibility from simultaneous resource proof."""

import json
from dataclasses import replace
from typing import Any

import pytest

from mirage.cli import dispatch
from mirage.cluster import campaign, provenance
from mirage.cluster.pilot import pilot_report
from mirage.contracts import digest
from mirage.storage.journal import FileJournal, file_sha
from tests import test_resource_tiers as tiers
from tests.test_campaign import write_json
from tests.test_large_assistance import _device

base_config = tiers.base_config
tiered = tiers.tiered


def _sources(path):
    (path / "cluster").mkdir(parents=True)
    (path / "cluster/scheduler.py").write_text("original = True\n")
    (path / "mutation.py").write_text("policy = 1\n")
    return path


def _preflight(cfg, source, folder):
    envs = {}
    for v, p in cfg.environments.items():
        record = json.loads(p.read_bytes())
        record.update(
            mirage_files=provenance.source_digest(source), gpu_uuid="GPU-" + source.name
        )
        identity = {
            k: x
            for k, x in record.items()
            if k
            not in ("preflight", "availability", "python", "gpu_uuid", "fingerprint")
        }
        record["fingerprint"] = digest(identity).hex()
        envs[v] = write_json(folder / f"{source.name}-{v}.json", record)
    return replace(cfg, environments=envs)


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "policy",
        "files",
        "record",
        "driver",
        "build",
        "availability",
        "preflight",
        "original",
    ],
)
def test_source_bridge(tiered, tmp_path, fault):
    """FR-1/5. Both manifests must authenticate, only the reviewed delta may differ."""
    from mirage.cluster.assistance import source_bridge

    old = _sources(tmp_path / "before")
    new = _sources(tmp_path / "after")
    (new / "cluster/scheduler.py").write_text("original = False\n")
    if fault == "policy":
        (new / "mutation.py").write_text("policy = 2\n")
    if fault == "files":
        (new / "unknown.py").touch()
    before = _preflight(tiered, old, tmp_path)
    after = _preflight(tiered, new, tmp_path)
    if fault == "original":
        (old / "cluster/scheduler.py").write_text("original = None\n")
    if fault in ("record", "driver", "build", "availability", "preflight"):
        path = after.environments["2.7.1"]
        env = json.loads(path.read_bytes())
        env[{"record": "fingerprint"}.get(fault, fault)] = "unexpected"
        write_json(path, env)
    if fault != "none":
        with pytest.raises(ValueError):
            source_bridge(before, after, old, new)
    else:
        bound = source_bridge(before, after, old, new)
        assert bound["environment_records"] == {
            v: file_sha(f) for v, f in after.environments.items()
        }
        assert bound["sources"]["reference"]["cluster/scheduler.py"] == file_sha(
            old / "cluster/scheduler.py"
        )
        assert bound["sources"]["current"]["cluster/scheduler.py"] == file_sha(
            new / "cluster/scheduler.py"
        )


def _pressure(cfg, *, high_memory=False):
    """Write a real journal and one witnessed overlap in a synthetic Slurm window."""
    import time

    root = campaign.freeze_campaign(cfg, stage="pressure")
    token = file_sha(root / "campaign.json")
    meta = json.loads((root / "campaign.json").read_bytes())
    start = time.time() - 2
    initial = [_device(i, start + 0.1) for i in range(4)]
    note: dict[str, Any] = {"initial": initial, "items": []}
    order = list(campaign.manifest_rows(root))
    order.sort(key=lambda r: cfg.tiers.kind(r[0].api) == "large")
    # The designated worker takes the first large item. Its work finishes
    # after the assistant has handled the other three across both builds.
    order.append(order.pop(4))
    for idx, (item, _) in enumerate(order):
        name = item.item_id()
        large = cfg.tiers.kind(item.api) == "large"
        if idx == 4:
            note.update(drained=time.time(), device=_device(4, time.time()))
        slot = (4 if idx < 7 else 0) if large else 1 + idx % 3
        if slot == 4:
            note["items"].append({"item": name, "at": time.time()})
        device = _device(slot, 0)
        record = {
            "step": device["step"],
            "gpu_uuid": device["gpu_uuid"],
            "host": "host",
            "job": "1",
            "startup_seconds": 0.01,
            "fraction": (134 if large else 16) / 140,
            "tier": cfg.tiers.kind(item.api),
            "started": start + 0.5 if idx == 7 else time.time(),
        }
        (source,) = meta["selected_ids"][item.api]
        with FileJournal(root / "items" / name, "test") as journal:

            def emit(key, event, **summary):
                journal.commit(key, {"event": event, "summary": summary})

            emit(("executions", "worker", "attempt"), "worker", **record)
            emit(
                ("executions", source, "case", "start"),
                "case_start",
                original=True,
                corpus_id=source,
            )
            for dev in ("cpu", "cuda"):
                emit(
                    ("executions", source, "co", dev, "0", "target"),
                    "device_target",
                    role="co",
                    device=dev,
                    reached=True,
                )
                emit(
                    ("executions", source, "co", dev, "0", "end"),
                    "device_end",
                    role="co",
                    device=dev,
                    reached=True,
                    return_code=0,
                    infra_error=False,
                )
            emit(("comparisons", source, "co", "end"), "co_end", category="nominal")
            emit(
                ("executions", source, "case", "end"),
                "case_end",
                completed=True,
                original=True,
                co=True,
                ro=False,
            )
            journal.finalize(
                {
                    "item": name,
                    "campaign": token,
                    "status": "completed",
                    "history": [record],
                    "restarts": 0,
                    "counts": {
                        "originals": 1,
                        "mutations": 0,
                        "completed": 1,
                        "incomplete": 0,
                        "infra_errors": 0,
                        "device_executions": 2,
                    },
                    "times": {"checkpoint": 0.05},
                    "latency": {},
                    "elapsed": 1,
                    "prefix_seconds": None,
                    "resources": {
                        "device_bytes": 140 * 2**30,
                        "pss_peak_kib": (400 if idx == 7 and high_memory else 4)
                        * 1024**2,
                        "device_peak_mib": 2048,
                        "allocator_peak": 10,
                        "reserved_peak": 15,
                    },
                    "phase_gaps": {"checkpoint": 0.05},
                    "heartbeat_gap": 1,
                }
            )
    (root / "submissions").mkdir()
    write_json(
        root / "submissions" / "a.json",
        {
            "node": 0,
            "job": "1",
            "host": "host",
            "campaign": token,
            "started": start,
            "transition": {"step": "0", "at": time.time(), "free_mib": 139 * 1024},
            "assistance": note,
            "ended": time.time() + 0.1,
            "outcome": "finished",
            "launcher_seconds": 0.01,
            "shutdown_seconds": 0.01,
        },
    )
    return root


def test_bridge_workflow(tiered, tmp_path, monkeypatch):
    """FR-1–7 E2E. Reuse verified controls once and admit only the next two stages."""
    old = _sources(tmp_path / "before")
    new = _sources(tmp_path / "after")
    (new / "cluster/scheduler.py").write_text("original = False\n")
    monkeypatch.setattr(provenance, "PACKAGE", old)
    before = _preflight(tiered, old, tmp_path)
    small = replace(before, gpus_per_node=1)
    replay = tmp_path / "replays"
    replay.mkdir()
    capacity = tiers.fake_measurement(
        replace(small, name="capacity"), "capacity", replays=replay
    )
    functional = tiers.fake_measurement(replace(small, name="functional"), "functional")
    sweeps = [
        tiers.fake_measurement(replace(small, name=f"w{w}", workers_per_gpu=w), "sweep")
        for w in (1, 2, 4, 8)
    ]
    opts = {
        "headroom_gib": 8,
        "functional": functional,
        "available_cpus": 10,
        "capacity": capacity,
        "capacity_replays": replay,
    }
    control = pilot_report(sweeps, None, None, **opts)
    cfg = replace(
        before,
        name="node",
        pilot_evidence=write_json(tmp_path / "control.json", control),
        workers_per_gpu=8,
        progress_timeout_seconds=control["progress_timeout_seconds"],
    )
    node = tiers.fake_measurement(cfg, "node")
    original = pilot_report(sweeps, node, None, **opts)
    assert original["missing_checks"] == ["four", "recovery"]
    original_sha = file_sha(node / "campaign.json")
    after = _preflight(tiered, new, tmp_path)
    monkeypatch.setattr(provenance, "PACKAGE", new)
    pressure = _pressure(replace(after, name="pressure", workers_per_gpu=8))
    output = tmp_path / "augmented.json"
    command = [
        "pilot-report",
        "--sweep",
        *map(str, sweeps),
        "--node",
        str(node),
        "--headroom-gib",
        "8",
        "--functional",
        str(functional),
        "--capacity",
        str(capacity),
        "--capacity-replays",
        str(replay),
        "--available-cpus",
        "10",
        "--pressure",
        str(pressure),
        "--reference-sources",
        str(old),
        "--output",
        str(output),
    ]
    assert dispatch(command) == 0
    report = json.loads(output.read_bytes())
    assert not report["accepted"] and report["missing_checks"] == ["four", "recovery"]
    assert report["environment_records"] == original["environment_records"]
    assert report["node"]["signature"] == original["node"]["signature"]
    assert file_sha(node / "campaign.json") == original_sha
    proof = report["assistance"]
    assert proof["eligible"] == ["torch.op2", "torch.op3"]
    assert proof["pressure"]["campaign"] == file_sha(pressure / "campaign.json")
    # The designated step can absorb this observation, but the assistant
    # cannot maintain a fifth of its 480 GiB as spare RAM for that API.
    heavy = _pressure(replace(after, name="high", workers_per_gpu=8), high_memory=True)
    limited = pilot_report(
        sweeps, node, None, **opts, pressure=heavy, reference_sources=old
    )
    assert limited["assistance"]["eligible"] == ["torch.op3"]
    settings = write_json(tmp_path / "current.json", after.as_dict())
    for stage in ("four", "recovery"):
        assert (
            dispatch(
                [
                    "pilot",
                    str(settings),
                    "--stage",
                    stage,
                    "--name",
                    stage,
                    "--evidence",
                    str(output),
                ]
            )
            == 0
        )
        root = tmp_path / stage
        assert campaign.read_campaign(root).workers_per_gpu == 8
        assert len(list(campaign.manifest_rows(root))) == 96
        assert (
            json.loads((root / "campaign.json").read_bytes())["selected_ids"]
            == json.loads((node / "campaign.json").read_bytes())["selected_ids"]
        )
    with pytest.raises(SystemExit):
        dispatch(
            [
                "manifest",
                str(settings),
                "--formal",
                "--evidence",
                str(output),
                "--check-only",
            ]
        )
    for bad in (
        None,
        {**proof, "eligible": ["torch.op4"]},
        {**proof, "pressure": {}},
        {**proof, "environment_records": original["environment_records"]},
    ):
        broken = {**report, "assistance": bad}
        if bad is None:
            del broken["assistance"]
        write_json(output, broken)
        with pytest.raises(SystemExit):
            dispatch(
                [
                    "pilot",
                    str(settings),
                    "--stage",
                    "four",
                    "--name",
                    "bad",
                    "--evidence",
                    str(output),
                ]
            )
        assert not (tmp_path / "bad").exists()
    submission = pressure / "submissions" / "a.json"
    data = json.loads(submission.read_bytes())
    data["assistance"]["items"] = []
    write_json(submission, data)
    with pytest.raises(SystemExit):
        dispatch([*command[:-1], str(tmp_path / "bad.json")])
