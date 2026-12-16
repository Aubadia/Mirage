"""Parallel FR-2, FR-4–7. One extra large step after the ordinary steps exit."""

import json
import time
from dataclasses import replace
from typing import Any

import pytest

from mirage.cli import dispatch
from mirage.cluster import campaign, placement, scheduler
from mirage.cluster.admission import step_evidence
from mirage.cluster.resources import GIB, storage_check
from mirage.storage.journal import FileJournal, file_sha
from tests import test_resource_tiers as tiers
from tests.test_campaign import write_json

base_config = tiers.base_config
tiered = tiers.tiered


def test_candidate_envelope():
    """FR-4/5. Derive candidates from the full maximum, reject expansion risks."""
    plan = tiers.make_plan(
        {
            api: [tiers.profile(tiers.tensor(4)), tiers.profile(tiers.tensor(n))]
            for api, n in {
                "torch.det": GIB,
                "torch.negative": 13 * GIB,
                "torch.large": 13 * GIB + 1,
                "torch.outer": GIB,
                "torch.logical_or": GIB,
                "torch.small": 5,
            }.items()
        }
    )
    assert plan.assistance_candidates == {"torch.det", "torch.negative"}
    ix = plan.pressure_indices()
    assert ix == {"torch.det": [1], "torch.negative": [1], "torch.small": [1]}


@pytest.mark.parametrize("mode", ["large", "mixed", "ordinary"])
def test_simultaneous_writer_bound(tiered, mode):
    """FR-7. Preserve the two earlier bounds and charge up to eight large writers."""
    o, big, expected = {
        "large": (1, 100, 800),
        "mixed": (1, 10, 136),
        "ordinary": (1, 4, 128),
    }[mode]
    opts = {
        "ordinary_peak": o,
        "large_peak": big,
        "retained": 100,
        "workers": 8,
        "assisted": True,
    }
    required = tiered.tiers.minimum_free_bytes + 100 + expected
    assert storage_check(tiered.tiers, required, **opts)["fits"]
    assert not storage_check(tiered.tiers, required - 1, **opts)["fits"]


def test_assisted_estimate():
    """FR-2. Wait for drain and startup, never bypass an ineligible FIFO head."""
    ids = ["v/c/torch." + a for a in ("big", "fixed", "small", "other", "ordinary")]
    weights = dict(zip(ids, [10, 9, 8, 7, 1], strict=True))
    durations = dict(zip(ids, [20, 10, 5, 12, 2], strict=True))
    opts: dict[str, Any] = {
        "large_apis": {"torch.big", "torch.fixed", "torch.small", "torch.other"}
    }
    old = placement.simulate_assignment(weights, durations, 1, 4, **opts)
    assert old["makespan"] == 47
    opts.update(assisted_apis={"torch.small", "torch.other"})
    # The designated worker alone takes [0,20] and [20,30]. The assistant
    # waits until t=20, runs for 5, then 12. No item is skipped at t=2.
    new = placement.simulate_assignment(weights, durations, 1, 4, **opts)
    assert new["makespan"] == 37 and new["lower_bound"] <= 37
    # A late helper has no effect when ordinary work ends last.
    durations[ids[-1]] = 60
    assert (
        placement.simulate_assignment(weights, durations, 1, 4, **opts)["makespan"]
        == 60
    )
    durations[ids[-1]] = 2
    assert (
        placement.simulate_assignment(
            weights, durations, 1, 4, **opts, helper_delay=26
        )["makespan"]
        == 42
    )
    with pytest.raises(ValueError):
        placement.simulate_assignment(weights, durations, 1, 4, **opts, helper_delay=-1)


def test_extra_step_resources(tiered, tmp_path, monkeypatch):
    """FR-4. A fifth step is legal only for a released slot with 480 GiB."""
    cfg = replace(tiered, workers_per_gpu=8)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(1600 * 1024))
    with pytest.raises(ValueError):
        scheduler.srun_command(cfg, tmp_path, 4)
    (tmp_path / "ASSIST").touch()
    cmd = scheduler.srun_command(cfg, tmp_path, 4)
    for option in (
        "--exclusive",
        "--exact",
        "--gpus-per-node=1",
        "--gpus-per-task=1",
        "--mem=491520M",
        "--cpus-per-task=9",
    ):
        assert cmd.count(option) == 1
    with pytest.raises(ValueError):
        scheduler.srun_command(cfg, tmp_path, 5)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(1600 * 1024 - 1))
    with pytest.raises(ValueError):
        scheduler.srun_command(cfg, tmp_path, 4)


def _device(slot, at):
    return {
        "step": str(slot),
        "gpu_uuid": f"GPU-{1 if slot == 4 else slot}",
        "free_mib": 136 * 1024,
        "cpus": 9,
        "host_gib": (1024 if slot == 0 else 480 if slot == 4 else 160),
        "at": at,
    }


@pytest.mark.parametrize("fault", ["none", "vram", "uuid", "cpu", "host", "stop"])
def test_helper_only_runs_one_large_slot(tiered, monkeypatch, tmp_path, fault):
    """FR-4–6. Check the physical UUID and margin again on the reclaimed card."""
    cfg = replace(tiered, workers_per_gpu=8)
    folder = tmp_path / "q"
    folder.mkdir()
    (folder / "LARGE").touch()
    write_json(
        folder / "ASSIST", {"initial": [_device(i, 1) for i in range(4)], "drained": 2}
    )
    if fault == "stop":
        (folder / "STOP").touch()
    monkeypatch.setattr(scheduler, "read_campaign", lambda root: cfg)
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    monkeypatch.setattr(scheduler, "_STOP", scheduler.threading.Event())
    for key, val in {
        "CUDA_VISIBLE_DEVICES": "0",
        "SLURM_STEP_GPUS": "1",
        "SLURM_STEP_ID": "4",
        "SLURM_CPUS_PER_TASK": "8" if fault == "cpu" else "9",
        "SLURM_MEM_PER_NODE": str(480 * 1024 - (fault == "host")),
    }.items():
        monkeypatch.setenv(key, val)

    def memory(cmd, **kwargs):
        free = 136 * 1024 - (fault == "vram")
        uid = "GPU-0" if fault == "uuid" else "GPU-1"
        return f"{uid}, {free}\n" if "uuid" in " ".join(cmd) else str(free)

    monkeypatch.setattr(scheduler.subprocess, "check_output", memory)
    served = []
    monkeypatch.setattr(
        scheduler,
        "_serve_slot",
        lambda cfg, q, gpu, slot, *, large=False: served.append((slot, large)),
    )
    if fault in ("none", "stop"):
        scheduler.gpu_step(tmp_path, folder, 4)
        assert served == ([] if fault == "stop" else [(0, True)])
    else:
        with pytest.raises(ValueError):
            scheduler.gpu_step(tmp_path, folder, 4)
        assert not served


def _details():
    iid = "2.7.1/centaur/torch.op3"
    assignment = {"item": iid, "at": 12.0}
    info = {
        "drained": 10,
        "initial": [_device(i, 1) for i in range(4)],
        "device": _device(4, 11),
        "items": [assignment],
    }
    job = {
        "node": 0,
        "host": "host",
        "job": "1",
        "started": 0,
        "ended": 28,
        "outcome": "finished",
        "transition": {"step": "0", "at": 24, "free_mib": 138 * 1024},
        "assistance": info,
    }
    items = {}
    for slot, api in enumerate(
        ("torch.op2", "torch.op0", "torch.op1", "torch.op1", "torch.op3")
    ):
        name = f"{'2.15.0' if slot == 3 else '2.7.1'}/centaur/{api}"
        h = {
            "job": "1",
            "host": "host",
            "step": str(slot),
            "gpu_uuid": _device(slot, 1)["gpu_uuid"],
            "tier": "large" if slot in (0, 4) else "ordinary",
            "started": 13 if slot == 4 else 2,
        }
        items[name] = {
            "node": 0,
            "finished": 23 if slot == 0 else 21 if slot == 4 else 9,
            "history": [h],
            "resources": {"pss_peak_kib": 12 * 1024**2},
        }
    return {"items": items, "submissions": [job]}, iid


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "early",
        "uuid",
        "gap",
        "unknown",
        "late",
        "duplicate",
        "missing",
        "overlap",
        "prior",
        "size",
        "serial",
        "two_helpers",
    ],
)
def test_only_verified_reuse(tiered, fault):
    """FR-4/6/7. A reused UUID needs distinct, nonoverlapping step evidence."""
    data, iid = _details()
    info = data["submissions"][0]["assistance"]
    sample = data["items"][iid]
    history = sample["history"]
    if fault == "early":
        info["drained"] = 5
    if fault == "uuid":
        info["device"]["gpu_uuid"] = "GPU-0"
    if fault == "gap":
        info["device"]["free_mib"] -= 1
    if fault == "unknown":
        info["items"][0]["item"] = "2.7.1/centaur/torch.op4"
    if fault == "late":
        info["items"][0]["at"] = 17
    if fault == "duplicate":
        info["items"] *= 2
    if fault == "missing":
        del data["submissions"][0]["assistance"]
    if fault == "overlap":
        history[0]["started"] = 8
    if fault == "prior":
        history.insert(0, dict(history[0], step="0", started=3))
    if fault == "size":
        sample["resources"]["pss_peak_kib"] = 481 * 1024**2
    if fault == "serial":
        data["items"]["2.7.1/centaur/torch.op2"]["finished"] = 9
    if fault == "two_helpers":
        data["items"]["2.15.0/centaur/torch.op3"] = {
            **sample,
            "history": [dict(history[0], step="5", gpu_uuid="GPU-2")],
        }
    errors = step_evidence(replace(tiered, workers_per_gpu=8), "pressure", data)
    assert bool(errors) == (fault != "none"), errors


def test_interrupted_assistant_resumes_on_designated(tiered, tmp_path):
    """FR-6. Recovery keeps one history when an assistant is the first owner."""
    from mirage.cluster.admission import cross_host

    data, iid = _details()
    first = data["submissions"][0]
    first["outcome"] = "stopped"
    first.pop("transition")
    second = {
        "node": 0,
        "host": "next",
        "job": "2",
        "started": 34,
        "ended": 50,
        "outcome": "finished",
        "transition": {"step": "9", "at": 48, "free_mib": 138 * 1024},
    }
    data["submissions"].append(second)
    history = data["items"][iid]["history"]
    history.append(
        dict(history[0], host="next", job="2", started=36, step="9", gpu_uuid="GPU-new")
    )
    data["items"][iid]["finished"] = 45
    events = [
        {
            "event": "worker",
            "key": ["executions", "worker", "a"],
            "summary": history[0],
        },
        {
            "event": "external",
            "key": ["executions", "supervisor", "a"],
            "summary": {"host": "host", "job": "1", "attempt": "a"},
        },
        {
            "event": "worker",
            "key": ["executions", "worker", "b"],
            "summary": history[1],
        },
    ]
    assert cross_host(events)
    cfg = replace(
        tiered,
        workers_per_gpu=8,
        pilot_evidence=write_json(
            tmp_path / "evidence.json", {"assistance": {"eligible": ["torch.op3"]}}
        ),
    )
    assert not step_evidence(cfg, "recovery", data)
    second["transition"]["step"] = "0"
    assert step_evidence(cfg, "recovery", data)


def test_pressure_cli(tiered, tmp_path, capsys):
    """FR-1–5 E2E. A two-build maximum-source check is never a research sample."""
    settings = write_json(tmp_path / "settings.json", tiered.as_dict())
    cli = [
        "pilot",
        str(settings),
        "--stage",
        "pressure",
        "--workers-per-gpu",
        "8",
        "--name",
        "pressure",
    ]
    assert dispatch(cli) == 0
    root = tmp_path / "pressure"
    raw = json.loads((root / "campaign.json").read_bytes())
    assert raw["selected"] == {f"torch.op{i}": [0 if i < 2 else 2] for i in range(4)}
    assert raw["settings"]["nodes"] == 1
    assert {(i.item_id(), n) for i, n in campaign.manifest_rows(root)} == {
        (f"{v}/centaur/torch.op{i}", 0) for i in range(4) for v in campaign.VERSIONS
    }
    assert campaign.read_campaign(root).for_api("torch.op3").workers_per_gpu == 1
    with pytest.raises(SystemExit):
        dispatch(["analyze", str(root)])
    assert "pilot-report" in capsys.readouterr().err.split("error:")[-1]
    with pytest.raises(SystemExit):
        dispatch([*cli, "--name", "invalid", "--gpus-per-node", "1"])


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "prior",
        "stop",
        "failed",
        "disk",
        "unsealed",
        "corrupt",
        "lease",
        "writer",
    ],
)
def test_dynamic_dispatch(tiered, tmp_path, monkeypatch, fault, request):
    """FR-2/4/6 E2E. Exercise the node coordinator with deterministic Slurm steps."""
    import fcntl
    from pathlib import Path
    from types import SimpleNamespace

    cfg = replace(tiered, name="pressure", workers_per_gpu=8)
    root = campaign.freeze_campaign(cfg, stage="pressure")
    expected = [
        i.item_id()
        for i, _ in campaign.manifest_rows(root)
        if cfg.tiers.kind(i.api) == "large"
    ]
    if fault == "prior":
        prior = root / "items" / expected[1]
        prior.mkdir(parents=True)
        (prior / ".supervision").touch()
    for key, val in {
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_JOB_ID": "23",
        "SLURM_CPUS_ON_NODE": "40",
        "SLURM_GPUS_ON_NODE": "4",
        "SLURM_MEM_PER_NODE": str(1600 * 1024),
    }.items():
        monkeypatch.setenv(key, val)
    stop = scheduler.threading.Event()
    monkeypatch.setattr(scheduler, "_STOP", stop)
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    steps = []
    claims = []
    ticks = 0

    def free(path):
        return SimpleNamespace(free=1 if fault == "disk" and ticks >= 4 else 500 * GIB)

    monkeypatch.setattr(scheduler.shutil, "disk_usage", free)

    class Step:
        def __init__(self, cmd, **kw):
            self.slot = int(cmd[-1])
            self.queue = Path(cmd[-2])
            self.large = self.slot in (0, 4)
            self.prefix = f"{self.slot:04}-0000" + (".large" if self.large else "")
            self.returncode = None
            self.done = None
            if self.slot == 4:
                assert len(steps) == 4 and all(s.returncode == 0 for s in steps[1:])
                assert steps[0].returncode is None and not stop.is_set()
                assert "--mem=491520M" in cmd
            steps.append(self)
            write_json(
                self.queue / f"gpu-{self.slot}.json", _device(self.slot, time.time())
            )
            (self.queue / f"{self.prefix}.ready").touch()

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

        def advance(self):
            if self.returncode is not None:
                return
            task = self.queue / f"{self.prefix}.task"
            if task.exists():
                name = task.read_text()
                task.unlink()
                if not name:
                    self.returncode = 2 if self.slot == 3 and fault == "failed" else 0
                    return
                claims.append((self.slot, name))
                self.done = (name, ticks + (12 if self.slot == 0 else 1))
            if stop.is_set():
                self.returncode = 0
            elif self.done and ticks >= self.done[1]:
                folder = root / "items" / self.done[0]
                folder.mkdir(exist_ok=True, parents=True)
                (folder / ".supervision").touch()
                with FileJournal(folder, "simulation") as journal:
                    journal.finalize(
                        {
                            "status": "completed",
                            "item": self.done[0],
                            "campaign": file_sha(root / "campaign.json"),
                        }
                    )
                if not self.large:
                    if fault == "unsealed":
                        (folder / "DONE").unlink()
                    if fault == "corrupt":
                        write_json(folder / "item.json", {"status": "completed"})
                    if fault in ("lease", "writer"):
                        owner = (
                            folder / (".supervision" if fault == "lease" else ".lease")
                        ).open("a+b")
                        request.addfinalizer(owner.close)
                        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.done = None
                (self.queue / f"{self.prefix}.ready").touch()

    def advance(delay):
        nonlocal ticks
        ticks += 1
        assert ticks < 100
        for s in steps:
            s.advance()
        if fault == "stop" and ticks == 3:
            stop.set()

    monkeypatch.setattr(scheduler.subprocess, "Popen", Step)
    monkeypatch.setattr(scheduler.time, "sleep", advance)
    monkeypatch.setattr(
        scheduler, "_stop_process", lambda s: setattr(s, "returncode", 1)
    )
    if fault in ("failed", "unsealed", "corrupt", "lease", "writer"):
        with pytest.raises(RuntimeError):
            scheduler.launch_node(root)
    else:
        scheduler.launch_node(root)
    if fault not in ("none", "prior"):
        assert len(steps) == 4 and not any(gpu == 4 for gpu, _ in claims)
        return
    assert len(steps) == 5
    large = [(g, i) for g, i in claims if g in (0, 4)]
    assert [i for g, i in large] == expected
    assert large[0][0] == 0 and large[1][0] == (0 if fault == "prior" else 4)
    assert any(g == 4 for g, _ in large)
    assert len({i for g, i in claims}) == len(claims) == 8
    result = json.loads(next((root / "submissions").glob("*.json")).read_bytes())
    assert result["outcome"] == "finished"
    assert [x["item"] for x in result["assistance"]["items"]] == [
        i for g, i in claims if g == 4
    ]
