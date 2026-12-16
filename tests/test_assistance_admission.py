"""Parallel FR-2, FR-4–7. Hold new claims and distinguish timing from recovery."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mirage.cluster import assistance, campaign, pilot, scheduler
from mirage.storage.journal import FileJournal, file_sha
from tests import test_resource_tiers as tiers
from tests.test_campaign import write_json

base_config = tiers.base_config
tiered = tiers.tiered


@pytest.mark.parametrize("gpu", [0, 4])
def test_resource_failure_stops_claims(tiered, tmp_path, monkeypatch, gpu):
    """Both large steps retire after an infrastructure failure and preserve the charge."""
    root = campaign.freeze_campaign(
        replace(tiered, workers_per_gpu=8, max_restarts=1), stage="pressure"
    )
    cfg = campaign.read_campaign(root)
    queue = tmp_path / "queue"
    queue.mkdir()
    item = "2.7.1/centaur/torch.op2"
    write_json(queue / "TRACK", ["torch.op2", "torch.op3"])
    (queue / f"{gpu:04}-0000.large.task").write_text(item)
    attempts = []
    stop = scheduler.threading.Event()
    monkeypatch.setattr(scheduler, "_STOP", stop)

    class Process:
        def __init__(self, *args, **kw):
            attempts.append(kw["env"]["MIRAGE_ATTEMPT"])

        def poll(self):
            return 71

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def invocation(c, i, work):
        return ["worker"], {"MIRAGE_STOP_FILE": str(work / "stop")}

    monkeypatch.setattr(scheduler, "worker_invocation", invocation)
    monkeypatch.setattr(scheduler.subprocess, "Popen", Process)
    monkeypatch.setattr(scheduler, "_monitor", lambda *args: (71, None))
    write = scheduler.atomic_write

    def track(path, data):
        if path.suffix == ".ready" and attempts:
            stop.set()
            pytest.fail("step requested another item after a resource failure")
        write(path, data)

    monkeypatch.setattr(scheduler, "atomic_write", track)
    scheduler._serve_slot(cfg, queue, gpu, 0, large=True)
    assert (queue / "STOP").exists() and len(attempts) == 1
    folder = root / "items" / item
    with FileJournal(folder, "inspect", readonly=True) as journal:
        events = [e["event"] for e in journal.events()]
        assert events.count("infra_error") == events.count("restart") == 1
        assert not journal.finalized() and "co_end" not in events


def test_ordinary_failure_blocks_transfer(tmp_path):
    """FR-4. A sealed item with a resource failure does not qualify an idle node."""
    item = "2.7.1/centaur/torch.op1"
    folder = tmp_path / "items" / item
    with FileJournal(folder, "a") as journal:
        journal.finalize(
            {
                "item": item,
                "campaign": "id",
                "status": "completed",
                "counts": {"infra_errors": 1},
            }
        )
    (folder / ".supervision").touch()
    with pytest.raises(RuntimeError):
        scheduler._released(tmp_path, item, "id")


@pytest.mark.parametrize(
    "fault", ["none", "swapped", "duplicate", "modified", "no_witness"]
)
def test_distinct_assisted_histories(tiered, tmp_path, monkeypatch, fault):
    """FR-1/6. Equal signatures must not mask a wrong stage or altered evidence."""
    proof = {
        "eligible": ["torch.op2"],
        "pressure": {"root": "press", "campaign": "cap"},
        "reference_sources": "before",
        "reference_campaign": "n",
        "reference_signature": "s",
    }
    cfg = replace(
        tiered,
        pilot=False,
        pilot_evidence=write_json(tmp_path / "base.json", {"assistance": proof}),
    )
    monkeypatch.setattr(assistance, "qualification", lambda *a: proof)
    monkeypatch.setattr(assistance, "read_campaign", lambda path: cfg)
    report: dict[str, Any] = {
        "assistance": proof,
        "storage": {"fits": True},
        "headroom_gib": 8,
        "node": {
            "campaign": "n",
            "signature": "s",
            "items": {"2.7.1/mirage/torch.op2": {}},
        },
    }
    sealed = {}
    for stage in ("four", "recovery"):
        folder = tmp_path / stage
        folder.mkdir()
        meta = write_json(folder / "campaign.json", {"stage": stage})
        sealed[folder] = {
            "campaign": file_sha(meta),
            "root": str(folder),
            "signature": "s",
            "errors": [],
            "overlap_versions": ["2.7.1"],
            "submissions": [{"job": stage}],
        }
        report[stage] = dict(sealed[folder])

    def measured(root, stage, headroom):
        path = Path(root)
        if stage != path.name:
            raise ValueError("mixed stage mismatch")
        return SimpleNamespace(
            config=cfg, details=sealed[path], signature="s", errors=[]
        )

    monkeypatch.setattr(pilot, "_measure", measured)
    if fault == "duplicate":
        report["four"] = report["recovery"]
    if fault == "swapped":
        report["four"], report["recovery"] = report["recovery"], report["four"]
    if fault == "modified":
        report["recovery"]["submissions"] = [{"job": "different"}]
    if fault == "no_witness":
        report["node"]["items"] = {"2.7.1/mirage/torch.op4": {}}
    if fault == "none":
        assistance.verify_assistance(cfg, report, preparing=True)
    else:
        with pytest.raises(ValueError):
            assistance.verify_assistance(cfg, report, preparing=True)


def test_controller_observes_step_stop(tiered, tmp_path, monkeypatch):
    """FR-6. A stop from a child must fence ready requests in the parent."""
    from pathlib import Path
    from types import SimpleNamespace

    root = campaign.freeze_campaign(
        replace(tiered, workers_per_gpu=8), stage="pressure"
    )
    steps = []
    sent = []
    stop = scheduler.threading.Event()
    monkeypatch.setattr(scheduler, "_STOP", stop)
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    monkeypatch.setattr(
        scheduler.shutil, "disk_usage", lambda p: SimpleNamespace(free=500 * 2**30)
    )
    for k, v in {
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_JOB_ID": "31",
        "SLURM_GPUS_ON_NODE": "4",
        "SLURM_CPUS_ON_NODE": "40",
        "SLURM_MEM_PER_NODE": str(1600 * 1024),
    }.items():
        monkeypatch.setenv(k, v)

    class Step:
        def __init__(self, cmd, **kw):
            self.returncode = None
            self.queue = Path(cmd[-2])
            steps.append(self)
            if len(steps) == 4:
                (self.queue / "0000-0000.large.ready").touch()
                (self.queue / "STOP").write_text("stop")

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    def tick(delay):
        sent.extend(
            path.read_text()
            for path in steps[0].queue.glob("*.task")
            if path.stat().st_size
        )
        for proc in steps:
            proc.returncode = 0

    monkeypatch.setattr(scheduler.subprocess, "Popen", Step)
    monkeypatch.setattr(scheduler.time, "sleep", tick)
    scheduler.launch_node(root)
    assert stop.is_set() and not sent
