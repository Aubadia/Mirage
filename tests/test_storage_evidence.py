"""Parallel FR-1/7. Preserve every independent measurement used at admission."""

from copy import deepcopy
from dataclasses import replace

import pytest

from mirage.cluster import admission, campaign
from mirage.cluster.pilot import pilot_report
from tests import test_resource_tiers as tiers
from tests import test_storage_diagnostic as diagnostic
from tests.test_campaign import write_json

base_config = tiers.base_config
tiered = tiers.tiered
blocked = diagnostic.blocked


def test_changed_measurement_before_refinement(blocked, monkeypatch):
    """FR-7. Reject drift of a different tier after the diagnostic was frozen."""
    cfg, _, node, opts = blocked
    storage = tiers.fake_measurement(cfg, "storage")
    measure = admission._tier_storage

    def drift(plan, kind, measurement, population):
        result = measure(plan, kind, measurement, population)
        if kind == "large":
            result["retained"] -= 1
        return result

    monkeypatch.setattr(admission, "_tier_storage", drift)
    with pytest.raises(ValueError):
        pilot_report(node=node, four=None, storage=storage, **opts)


@pytest.mark.parametrize("kind", ["ordinary", "large", "other_writer", "removed"])
def test_consistent_reduction_cannot_change_admission(blocked, tmp_path, kind):
    """FR-1/7 E2E. A self-consistent sum cannot lower unrelated estimates."""
    cfg, _, node, opts = blocked
    storage = tiers.fake_measurement(cfg, "storage")
    refined = pilot_report(node=node, four=None, storage=storage, **opts)
    mixed = replace(
        cfg,
        gpus_per_node=4,
        nodes=4,
        max_cases_per_api=2,
        pilot_evidence=write_json(tmp_path / "refined.json", refined),
    )
    four = tiers.fake_measurement(replace(mixed, name="four"), "four")
    resume = tiers.fake_measurement(
        replace(mixed, name="resumed"), "recovery", resume={"ordinary", "large"}
    )
    report = pilot_report(
        node=node, four=four, recovery=resume, storage=storage, **opts
    )
    assert report["accepted"]
    path = write_json(tmp_path / "verified.json", report)
    formal = replace(
        mixed, name="full", pilot=False, max_cases_per_api=None, pilot_evidence=path
    )
    assert len(campaign.build_manifest(formal)) == 96

    changed = deepcopy(report)
    budget = changed["storage"]
    if kind == "removed":
        replaced = budget.pop("supplement")
        for iid, item in replaced["items"].items():
            writer = budget["measurements"]["ordinary"]["writers"][iid]
            writer["estimate"] = max(writer["measured"], item["bytes"])
    elif kind == "other_writer":
        writers = budget["measurements"]["ordinary"]["writers"]
        other = writers["2.7.1/centaur/torch.op1"]
        assert other["estimate"] > other["measured"]
        other["estimate"] -= 1
    else:
        budget["measurements"][kind]["retained"] -= 1
        budget["retained"] -= 1
        budget["required"] -= 1
    altered = write_json(tmp_path / f"{kind}.json", changed)
    with pytest.raises(ValueError):
        campaign.build_manifest(replace(formal, pilot_evidence=altered))
