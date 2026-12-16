"""Parallel FR-1, FR-5–7. Include verified pressure gaps without retraining placement."""

import json
import shutil
from dataclasses import replace

import pytest

from mirage.cli import dispatch
from mirage.cluster import campaign, provenance
from mirage.cluster.pilot import pilot_report
from mirage.storage.journal import FileJournal, file_sha
from tests import test_assistance_evidence as fixture
from tests import test_resource_tiers as tiers
from tests.test_campaign import write_json

base_config = tiers.base_config
tiered = tiers.tiered


@pytest.fixture
def measured(tmp_path, tiered, monkeypatch):
    old = fixture._sources(tmp_path / "reference")
    (old / "cluster/placement.py").write_text("same_queue = True\n")
    (old / "cluster/pilot.py").write_text("reporting = False\n")
    before = fixture._preflight(tiered, old, tmp_path)
    monkeypatch.setattr(provenance, "PACKAGE", old)
    small = replace(before, gpus_per_node=1)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    cap = tiers.fake_measurement(
        replace(small, name="capacity"), "capacity", replays=receipts
    )
    check = tiers.fake_measurement(replace(small, name="functional"), "functional")
    sweeps = [
        tiers.fake_measurement(replace(small, name=f"w{w}", workers_per_gpu=w), "sweep")
        for w in (1, 2, 4, 8)
    ]
    opts = {
        "functional": check,
        "available_cpus": 10,
        "capacity": cap,
        "capacity_replays": receipts,
    }
    control = pilot_report(sweeps, None, None, 8, **opts)
    node = tiers.fake_measurement(
        replace(
            before,
            name="node",
            workers_per_gpu=8,
            pilot_evidence=write_json(tmp_path / "control.json", control),
            progress_timeout_seconds=control["progress_timeout_seconds"],
        ),
        "node",
    )
    previous = json.loads(json.dumps(pilot_report(sweeps, node, None, 8, **opts)))
    during = fixture._sources(tmp_path / "during")
    (during / "cluster/placement.py").write_text("same_queue = True\n")
    (during / "cluster/scheduler.py").write_text("assistant = True\n")
    (during / "cluster/pilot.py").write_text("reporting = True\n")
    after = fixture._preflight(tiered, during, tmp_path)
    monkeypatch.setattr(provenance, "PACKAGE", during)
    finalize = FileJournal.finalize

    def slow(self, data):
        large = data["history"][0]["tier"] == "large"
        data["phase_gaps"] = (
            {"checkpoint": 247.5} if large else {"materialization": 212}
        )
        data["heartbeat_gap"] = 21 if large else 2
        finalize(self, data)

    with monkeypatch.context() as recording:
        recording.setattr(FileJournal, "finalize", slow)
        root = fixture._pressure(replace(after, name="pressure", workers_per_gpu=8))
    args = [
        "pilot-report",
        "--sweep",
        *map(str, sweeps),
        "--node",
        str(node),
        "--headroom-gib",
        "8",
        "--functional",
        str(check),
        "--capacity",
        str(cap),
        "--capacity-replays",
        str(receipts),
        "--available-cpus",
        "10",
        "--pressure",
        str(root),
        "--reference-sources",
        str(old),
    ]
    return previous, args, during, after


def test_pressure_deadlines(measured, tmp_path):
    """FR-5. Apply three times each verified gap to the corresponding tier only."""
    previous, args, _, _ = measured
    out = tmp_path / "pressure-report.json"
    assert dispatch([*args, "--output", str(out)]) == 0
    report = json.loads(out.read_bytes())
    assert report["node"] == previous["node"]
    assert report["tiers"] == previous["tiers"]
    assert report["concurrency"] == previous["concurrency"]
    assert report["large_deadlines"]["progress_timeout_seconds"]["checkpoint"] == 742.5
    assert (
        report["large_deadlines"]["progress_timeout_seconds"]["materialization"] == 600
    )
    assert report["large_deadlines"]["heartbeat_timeout_seconds"] == 63
    assert report["progress_timeout_seconds"]["materialization"] == 636
    assert report["progress_timeout_seconds"]["checkpoint"] == 600
    assert report["heartbeat_timeout_seconds"] == 60


def test_pressure_gap_cannot_be_omitted(measured, tmp_path):
    """FR-5. A self-consistent yet stale deadline must block freezing a mixed stage."""
    previous, args, _, after = measured
    out = tmp_path / "pressure-report.json"
    assert dispatch([*args, "--output", str(out)]) == 0
    report = json.loads(out.read_bytes())
    report["large_deadlines"] = previous["large_deadlines"]
    write_json(out, report)
    settings = write_json(tmp_path / "settings.json", after.as_dict())
    with pytest.raises(SystemExit):
        dispatch(
            [
                "pilot",
                str(settings),
                "--stage",
                "four",
                "--name",
                "invalid",
                "--evidence",
                str(out),
            ]
        )
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "scheduler",
        "worker",
        "current_record",
        "2.7.1",
        "2.15.0",
        "placement",
        "no_sources",
        "pressure_record",
        "missing",
        "tampered",
    ],
)
def test_reporting_only_transition(measured, tmp_path, monkeypatch, fault, capsys):
    """FR-1/6/7. Old pressure is usable only under identical execution and both new preflights."""
    previous, args, during, pressure_cfg = measured
    after = tmp_path / "reported"
    shutil.copytree(during, after)
    (after / "cluster/pilot.py").write_text("verified_pressure_gaps = True\n")
    if fault == "scheduler":
        (after / "cluster/scheduler.py").write_text("assistant = False\n")
    elif fault == "placement":
        (after / "cluster/placement.py").write_text("same_queue = False\n")
    elif fault == "worker":
        (after / "mutation.py").write_text("policy = 2\n")
    current = fixture._preflight(pressure_cfg, after, tmp_path)
    monkeypatch.setattr(provenance, "PACKAGE", after)
    if fault == "current_record":
        current = replace(current, environments=pressure_cfg.environments)
    if fault in ("2.7.1", "2.15.0"):
        current = replace(
            current,
            environments={
                **current.environments,
                fault: pressure_cfg.environments[fault],
            },
        )
    if fault == "pressure_record":
        (during / "cluster/pilot.py").write_text("changed = True\n")
    settings = write_json(tmp_path / "settings.json", current.as_dict())
    out = tmp_path / "qualified.json"
    command = [*args, "--pressure-sources", str(during), "--output", str(out)]
    if fault == "no_sources":
        command = [*args, "--output", str(out)]
    if fault != "missing":
        command.extend(["--current-config", str(settings)])
    if fault not in ("none", "tampered"):
        with pytest.raises(SystemExit):
            dispatch(command)
        assert "unrecognized arguments" not in capsys.readouterr().err
        assert not out.exists()
        return
    assert dispatch(command) == 0
    proof = json.loads(out.read_bytes())
    assert proof["node"]["signature"] == previous["node"]["signature"]
    assert proof["large_deadlines"]["progress_timeout_seconds"]["checkpoint"] == 742.5
    info = proof["assistance"]
    assert info["environment_records"] == {
        k: file_sha(v) for k, v in current.environments.items()
    }
    assert info["pressure_release"]["environment_records"] == {
        k: file_sha(v) for k, v in pressure_cfg.environments.items()
    }
    assert info["pressure_release"]["sources"] == info["sources"]["current"] | {
        "cluster/pilot.py": file_sha(during / "cluster/pilot.py")
    }
    freeze = [
        "pilot",
        str(settings),
        "--stage",
        "four",
        "--name",
        "four",
        "--evidence",
        str(out),
    ]
    if fault == "tampered":
        (during / "cluster/scheduler.py").write_text("assistant = False\n")
        with pytest.raises(SystemExit):
            dispatch(freeze)
        assert not (tmp_path / "four").exists()
    else:
        assert dispatch(freeze) == 0
        cfg = campaign.read_campaign(tmp_path / "four")
        assert cfg.for_api("torch.op2").progress_timeout_seconds["checkpoint"] == 742.5
        assert cfg.for_api("torch.op2").heartbeat_timeout_seconds == 63
        assert cfg.progress_timeout_seconds["materialization"] == 636
        assert cfg.heartbeat_timeout_seconds == 60
