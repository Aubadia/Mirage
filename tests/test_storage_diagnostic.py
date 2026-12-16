"""Parallel Execution FR-1–3, FR-7. Independent full-input storage diagnostic."""

import json
import random
import shutil
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from mirage.analysis import analyze
from mirage.cli import dispatch
from mirage.cluster import campaign, resources
from mirage.cluster.pilot import pilot_report
from mirage.storage.journal import FileJournal, file_sha
from tests import test_resource_tiers as tiers
from tests.test_campaign import write_json

base_config = tiers.base_config
tiered = tiers.tiered
API = "torch.op0"


def test_replacement_floor_and_other_writer():
    """FR-7. Replace only measured IDs, keeping the sample floor and every other peak."""
    samples = {
        "a": {"estimate": 500, "measured": 50},
        "b": {"estimate": 90, "measured": 80},
    }
    assert resources.writer_peak(samples) == ("a", 500)
    assert resources.writer_peak(samples, {"a": 10}) == ("b", 90)
    assert resources.writer_peak(samples, {"a": 10, "b": 5}) == ("b", 80)
    assert resources.writer_peak(samples, {"a": 510}) == ("a", 510)
    assert samples["a"]["estimate"] == 500


@pytest.mark.parametrize("bad", [{"other": 1}, {"a": 0}, {"a": True}, {"a": 3.5}])
def test_invalid_writer_size(bad):
    """FR-7. Foreign items and nonpositive or nonintegral measurements cannot qualify."""
    with pytest.raises(ValueError):
        resources.writer_peak({"a": {"estimate": 3, "measured": 2}}, bad)


def test_storage_needs_failed_node(tiered):
    """FR-1/7. Never treat storage as a standalone uncapped test campaign."""
    with pytest.raises(ValueError):
        campaign.freeze_campaign(
            replace(tiered, gpus_per_node=1, max_cases_per_api=None), stage="storage"
        )


@pytest.fixture
def blocked(tiered, tmp_path, monkeypatch):
    """A tiny two-source sample and a much larger unsampled row in the same API."""
    table = json.loads(tiered.corpus_index.read_bytes())["apis"]
    skipped = min(set(range(4)) - set(campaign.select_cases(API, 4, tiered)))
    table[API][skipped]["tensors"] = [tiers.tensor(2**19)]
    write_json(tiered.corpus_index, {"apis": table})
    cfg = replace(tiered, tiers=tiers.make_plan(table))
    # Large logical inputs need no matching host allocations for this metadata test.
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: SimpleNamespace(free=128 * tiers.GIB)
    )
    original = FileJournal.finalize

    def finalize(self, summary):
        if self.root.name == API and self.root.parents[3].name in (
            "node",
            "different-node",
            "storage",
        ):
            payload = random.Random(10).randbytes(512 * 1024)
            self.commit(
                ("executions", "data"),
                {"event": "data", "summary": {}, "payload": payload},
            )
        original(self, summary)

    monkeypatch.setattr(FileJournal, "finalize", finalize)
    small = replace(cfg, gpus_per_node=1)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    opts: dict[str, Any] = {
        "sweeps": [
            tiers.fake_measurement(
                replace(small, name=f"w{w}", workers_per_gpu=w), "sweep"
            )
            for w in (1, 2, 4, 8)
        ],
        "functional": tiers.fake_measurement(
            replace(small, name="control"), "functional"
        ),
        "capacity": tiers.fake_measurement(
            replace(small, name="capacity"), "capacity", replays=receipts
        ),
        "headroom_gib": 8,
        "available_cpus": 10,
        "capacity_replays": receipts,
    }
    sweep = pilot_report(node=None, four=None, **opts)
    measured = replace(
        cfg,
        workers_per_gpu=sweep["workers_per_gpu"],
        progress_timeout_seconds=sweep["progress_timeout_seconds"],
        pilot_evidence=write_json(tmp_path / "sweep.json", sweep),
    )
    node = tiers.fake_measurement(replace(measured, name="node"), "node")
    model = pilot_report(node=node, four=None, **opts)
    assert model["missing_checks"] == ["four", "recovery", "storage"]
    assert not model["storage"]["fits"]
    ordinary = model["storage"]["measurements"]["ordinary"]
    assert ordinary["peak_item"].endswith("/" + API)
    assert model["storage"]["retained"] < model["storage"]["free_bytes"]
    evidence = write_json(tmp_path / "model.json", model)
    storage = replace(
        measured,
        name="storage",
        pilot_evidence=evidence,
        gpus_per_node=1,
        max_cases_per_api=None,
    )
    return storage, model, node, opts


def test_storage_fixture_has_independent_outputs(blocked):
    """FR-7. Exercise the fixture's real uncompressed buffers before stage support."""
    _, _, node, _ = blocked
    roots = list((node / "items").glob(f"*/*/{API}"))
    assert len(roots) == 16 and node / "items" / "2.7.1" / "centaur" / API in roots
    blobs = []
    for folder in roots:
        assert (folder / "DONE").is_file()
        (blob,) = (
            f for f in (folder / "outputs").iterdir() if f.stat().st_size == 512 * 1024
        )
        blobs.append(blob)
    assert len({file_sha(f) for f in blobs}) == 1
    assert len({(f.stat().st_dev, f.stat().st_ino) for f in blobs}) == 16


def test_storage_freeze_cli(blocked, tiered, tmp_path):
    """FR-1–3 E2E. Derive one API and retain its entire ordered matrix at the winner."""
    cfg, model, node, _ = blocked
    setup = write_json(
        tmp_path / "setup.json", replace(tiered, tiers=cfg.tiers).as_dict()
    )
    assert (
        dispatch(
            [
                "pilot",
                str(setup),
                "--name",
                cfg.name,
                "--stage",
                "storage",
                "--evidence",
                str(cfg.pilot_evidence),
            ]
        )
        == 0
    )
    frozen = campaign.read_campaign(cfg.root)
    assert frozen.pilot and frozen.max_cases_per_api is None
    assert (frozen.nodes, frozen.gpus_per_node, frozen.workers_per_gpu) == (1, 1, 8)
    assert frozen.tiers == cfg.tiers and frozen.seed == cfg.seed
    meta = json.loads((cfg.root / "campaign.json").read_bytes())
    assert meta["selected"] == {API: list(range(4))}
    assert meta["selected_ids"][API] == [f"{API}-{i}" for i in range(4)]
    assert len(json.loads((node / "campaign.json").read_bytes())["selected"][API]) == 2
    assert cfg.workers_per_gpu == model["workers_per_gpu"] == 8
    assert {(x.item_id(), n) for x, n in campaign.manifest_rows(cfg.root)} == {
        (f"{group}/{API}", 0) for group in campaign.GROUPS
    }
    assert not any((cfg.root / "items").iterdir())
    with pytest.raises(ValueError, match="storage"):
        analyze(cfg.root)


def test_storage_rejects_invalid_scope(blocked, tmp_path):
    """FR-1/3/7. Require the failed ordinary projection, selected W and uncapped rows."""
    cfg, model, _, _ = blocked
    for change in (
        {"workers_per_gpu": 2},
        {"nodes": 4},
        {"gpus_per_node": 4},
        {"max_cases_per_api": 2},
        {"pilot_evidence": tmp_path / "sweep.json"},
    ):
        with pytest.raises(ValueError):
            campaign.freeze_campaign(replace(cfg, **change), stage="storage")
    for key in ("fits", "peak", "other", "node"):
        bad = deepcopy(model)
        if key == "fits":
            bad["storage"]["fits"] = True
        elif key == "peak":
            bad["storage"]["measurements"]["ordinary"]["peak_item"] = (
                "2.7.1/mirage/torch.op5"
            )
        elif key == "other":
            bad["storage"]["measurements"]["ordinary"]["peak_item"] = (
                "2.7.1/mirage/torch.op1"
            )
        else:
            bad.pop("node")
        path = write_json(tmp_path / "bad.json", bad)
        with pytest.raises(ValueError):
            campaign.freeze_campaign(replace(cfg, pilot_evidence=path), stage="storage")


def test_storage_complete_admission(blocked, tmp_path, monkeypatch):
    """FR-1–3/7 E2E. Measure an independent matrix without replacing other gates."""
    cfg, model, node, opts = blocked
    storage = tiers.fake_measurement(cfg, "storage")
    # Model sharing only between independently committed, byte-identical files.
    before_sharing = {}
    common = None
    for item, _ in campaign.manifest_rows(storage):
        folder = storage / "items" / item.item_id()
        assert (folder / "DONE").is_file()
        before_sharing[item.item_id()] = sum(
            f.stat().st_blocks * 512 for f in folder.rglob("*")
        )
        (blob,) = (
            f for f in (folder / "outputs").iterdir() if f.stat().st_size == 512 * 1024
        )
        if common is None:
            common = blob
        else:
            assert blob.read_bytes() == common.read_bytes()
            blob.unlink()
            blob.hardlink_to(common)
    assert common is not None and common.stat().st_nlink == 16
    assert cfg.pilot_evidence is not None
    original = file_sha(cfg.pilot_evidence)
    refined = pilot_report(node=node, four=None, storage=storage, **opts)
    assert not refined["accepted"] and refined["missing_checks"] == ["four", "recovery"]
    after = refined["storage"]
    before = model["storage"]
    assert after["fits"] and after["ordinary_peak"] < before["ordinary_peak"]
    for field in ("retained", "minimum_free_bytes", "large_peak"):
        assert after[field] == before[field]
    for field in ("node", "workers_per_gpu", "placement", "progress_timeout_seconds"):
        assert refined[field] == model[field]
    witness = after["supplement"]
    assert witness["api"] == API
    assert witness["campaign"] == file_sha(storage / "campaign.json")
    assert witness["node_campaign"] == model["node"]["campaign"]
    assert witness["originals"] == 4 and len(witness["items"]) == 16
    assert after["ordinary_peak"] >= max(before_sharing.values())
    assert after["minimum_free_bytes"] == 10 * tiers.GIB
    assert after["in_flight"] == max(
        96 * after["ordinary_peak"] + 4 * after["large_peak"],
        128 * after["ordinary_peak"],
    )
    assert after["required"] == after["retained"] + after["in_flight"] + 10 * tiers.GIB
    for iid, row in witness["items"].items():
        folder = storage / "items" / iid
        assert row["bytes"] == before_sharing[iid]
        assert row["done"] == file_sha(folder / "DONE")
    assert file_sha(cfg.pilot_evidence) == original
    four_cfg = replace(
        cfg,
        gpus_per_node=4,
        nodes=4,
        max_cases_per_api=2,
        pilot_evidence=write_json(tmp_path / "refined.json", refined),
    )
    four = tiers.fake_measurement(replace(four_cfg, name="four"), "four")
    recovered = tiers.fake_measurement(
        replace(four_cfg, name="resume"), "recovery", resume={"large", "ordinary"}
    )
    report = tmp_path / "final.json"
    assert (
        dispatch(
            [
                "pilot-report",
                "--sweep",
                *map(str, opts["sweeps"]),
                "--node",
                str(node),
                "--four",
                str(four),
                "--recovery",
                str(recovered),
                "--storage",
                str(storage),
                "--functional",
                str(opts["functional"]),
                "--capacity",
                str(opts["capacity"]),
                "--capacity-replays",
                str(opts["capacity_replays"]),
                "--headroom-gib",
                "8",
                "--available-cpus",
                "10",
                "--output",
                str(report),
            ]
        )
        == 0
    )
    accepted = json.loads(report.read_bytes())
    assert accepted["accepted"] and accepted["missing_checks"] == []
    formal = replace(
        four_cfg,
        name="formal",
        pilot=False,
        max_cases_per_api=None,
        pilot_evidence=report,
    )
    assert len(campaign.build_manifest(formal)) == 96
    for fault in ("missing", "partial", "bytes", "source", "binding"):
        bad = deepcopy(accepted)
        s = bad["storage"]["supplement"]
        if fault == "missing":
            del bad["storage"]["supplement"]
        elif fault == "partial":
            s["items"].popitem()
        elif fault == "bytes":
            next(iter(s["items"].values()))["bytes"] = 0
        elif fault == "source":
            s["originals"] -= 1
        else:
            s["node_campaign"] = "0" * 64
        path = write_json(tmp_path / "tampered.json", bad)
        with pytest.raises(ValueError):
            campaign.build_manifest(replace(formal, pilot_evidence=path))
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: SimpleNamespace(free=after["required"] - 1)
    )
    too_small = pilot_report(
        node=node, four=four, recovery=recovered, storage=storage, **opts
    )
    assert too_small["missing_checks"] == ["storage"] and not too_small["accepted"]
    with pytest.raises(ValueError):
        campaign.build_manifest(formal)


def test_storage_rejects_unrelated_and_incomplete(blocked):
    """FR-7. A similar node history or a missing final journal cannot supply evidence."""
    cfg, _, node, opts = blocked
    storage = tiers.fake_measurement(cfg, "storage")
    other_node = tiers.fake_measurement(
        replace(
            campaign.read_campaign(node),
            name="different-node",
            output_root=node.parent,
            api_list=cfg.api_list,
            corpus_index=cfg.corpus_index,
            environments=cfg.environments,
            search_policy=cfg.search_policy,
        ),
        "node",
    )
    with pytest.raises(ValueError):
        pilot_report(node=other_node, four=None, storage=storage, **opts)
    with pytest.raises(ValueError):
        pilot_report(node=None, four=None, storage=storage, **opts)
    folder = next((storage / "items").glob("*/*/*"))
    (folder / "DONE").unlink()
    with pytest.raises((ValueError, OSError)):
        pilot_report(node=node, four=None, storage=storage, **opts)


@pytest.mark.parametrize(
    "fault", ["infra_errors", "restarts", "unsupported", "originals"]
)
def test_invalid_finalized_storage_item(blocked, monkeypatch, fault):
    """FR-7. A genuine DONE marker cannot qualify a failed or partial measurement."""
    cfg, _, node, opts = blocked
    original = FileJournal.finalize
    injected = []

    def finalize(self, summary):
        if summary["item"] == f"2.7.1/centaur/{API}":
            injected.append(fault)
            if fault == "unsupported":
                summary["status"] = "unsupported"
            elif fault == "restarts":
                summary["restarts"] = 1
            else:
                summary["counts"][fault] = 1
        original(self, summary)

    monkeypatch.setattr(FileJournal, "finalize", finalize)
    storage = tiers.fake_measurement(cfg, "storage")
    assert injected == [fault]
    assert len(list((storage / "items").glob("*/*/*/DONE"))) == 16
    with pytest.raises(ValueError):
        pilot_report(node=node, four=None, storage=storage, **opts)
