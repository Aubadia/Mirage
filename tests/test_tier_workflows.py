"""Parallel FR-1–7. Live evidence and entry point isolation."""

import json
from dataclasses import replace
from typing import Any

import pytest

from mirage.analysis import analyze
from mirage.cli import dispatch
from mirage.cluster import campaign
from tests import test_resource_tiers as tiers

base_config = tiers.base_config
tiered = tiers.tiered


def test_diagnostic_excluded_from_analysis(tiered, capsys):
    """FR-2/7. Never project an incomplete capacity matrix into research counts."""
    root = campaign.freeze_campaign(replace(tiered, gpus_per_node=1), stage="capacity")
    with pytest.raises(SystemExit):
        dispatch(["analyze", str(root)])
    assert "pilot-report" in capsys.readouterr().err.split("error:")[-1]
    with pytest.raises(ValueError, match="capacity.*pilot-report"):
        analyze(root)


def test_unambiguous_plan(tiered):
    """FR-1/6. Dropping plan and digest together cannot convert tier evidence into legacy."""
    with pytest.raises(ValueError):
        campaign._tier_evidence(
            replace(tiered, tiers=None),
            {"capacity": {}, "tiers": {}, "large_deadlines": {}},
        )


def test_order_independent_settings(tiered):
    """FR-1. Ordinary JSON key sorting does not change the frozen policy."""
    data = json.loads(json.dumps(tiered.as_dict(), sort_keys=True))
    assert campaign.CampaignConfig.resolve(data, tiered.output_root) == tiered


def test_recovery_order():
    """FR-6. A stop after the new worker is not a witness for the preceding handoff."""
    from mirage.cluster.admission import cross_host

    first = {"host": "h1", "job": "1", "gpu_uuid": "GPU-a", "attempt": "a"}
    second = {"host": "h2", "job": "2", "gpu_uuid": "GPU-b", "attempt": "b"}
    workers = [
        {"event": "worker", "summary": w, "key": ["executions", "worker", w["attempt"]]}
        for w in (first, second)
    ]
    stopped = {
        "event": "external",
        "summary": {"host": "h1", "attempt": "a", "job": "1"},
        "key": ["executions", "supervisor", "a"],
    }
    assert cross_host([workers[0], stopped, workers[1]])
    assert not cross_host([*workers, stopped])
    assert not cross_host([stopped, *workers])
    assert not cross_host(
        [
            workers[0],
            stopped,
            {**workers[1], "summary": {**second, "gpu_uuid": "GPU-a"}},
        ]
    )


def test_step_handoff_boundaries(tiered):
    """FR-4/6. A marker cannot excuse overlapping workers or replace a stopped window."""
    from mirage.cluster.admission import step_evidence

    details: dict[str, Any] = {
        "submissions": [
            {
                "node": 0,
                "job": "1",
                "host": "n",
                "started": 0,
                "ended": 99,
                "outcome": "finished",
                "transition": {"step": "0", "free_mib": 140 * 1024, "at": 50},
            }
        ],
        "items": {},
    }
    for step in range(4):
        details["items"][f"item{step}"] = {
            "node": 0,
            "finished": 90,
            "history": [
                {
                    "job": "1",
                    "host": "n",
                    "step": str(step),
                    "gpu_uuid": f"gpu{step}",
                    "tier": "ordinary",
                    "started": 51,
                }
            ],
        }
    details["items"]["large"] = {
        "node": 0,
        "finished": 49,
        "history": [
            {
                "job": "1",
                "host": "n",
                "step": "0",
                "gpu_uuid": "gpu0",
                "tier": "large",
                "started": 1,
            }
        ],
    }
    assert not step_evidence(tiered, "node", details)
    details["items"]["large"]["finished"] = 51
    assert step_evidence(tiered, "node", details)
    details["items"]["large"]["finished"] = 49
    details["items"]["item0"]["history"][0]["started"] = 48
    assert step_evidence(tiered, "node", details)
    details["items"]["item0"]["history"][0]["started"] = 51
    assert step_evidence(tiered, "recovery", details)


def test_request_receipts_before_admission(tiered, tmp_path):
    """FR-7 E2E. List exact case IDs for explicit triage without admitting a run."""
    cfg = replace(tiered, gpus_per_node=1)
    capacity = tiers.fake_measurement(replace(cfg, name="capacity"), "capacity")
    sweep = tiers.fake_measurement(replace(cfg, name="single"), "sweep")
    output = tmp_path / "requested.json"
    assert (
        dispatch(
            [
                "pilot-report",
                "--sweep",
                str(sweep),
                "--capacity",
                str(capacity),
                "--available-cpus",
                "10",
                "--headroom-gib",
                "8",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_bytes())
    assert not report["accepted"] and "capacity" in report["missing_checks"]
    evidence = report["capacity"]
    assert not evidence["verified"] and evidence["replays"] == 0
    calls = evidence["required_replays"]
    assert len({(c["item"], c["case_id"]) for c in calls}) == 10
    assert sum(bool(c["ro"]) for c in calls) == 2
    assert {c["item"].split("/")[0] for c in calls} == set(campaign.VERSIONS)
