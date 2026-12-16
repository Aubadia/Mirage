"""Parallel FR-3–7. Large immutable inputs and complete admission evidence."""

import base64
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from mirage.centaur.corpus import frozen_cases
from mirage.cluster import campaign
from mirage.contracts import TestCase as SourceCase
from mirage.contracts import canonical
from mirage.storage import wire
from tests import test_resource_tiers as tiers

base_config = tiers.base_config
tiered = tiers.tiered


@pytest.mark.parametrize("tail", [0, 1, 2, 3, 23, 24, 25])
def test_paged_digest_and_roundtrip(tmp_path, monkeypatch, tail):
    """FR-3/5. Verify the exact portable digest and storage graph across page boundaries."""
    x = np.arange(300 + tail, dtype=np.uint8)
    z = np.asfortranarray(np.arange(100, dtype="<i4").reshape(10, 10))
    v = torch.arange(41, dtype=torch.float32)
    inp = {
        "a": x,
        "b": (x[1::2], x, x[::-1]),
        "z": z,
        "views": [v, v[2:], v],
        "text": '名"\\["array",0,0,"' + "A" * 333,
        "bytes": bytes(range(160)),
        "literal": "!mirage:0",
    }
    data = wire.pack(inp)
    path = tmp_path / "row"
    path.write_bytes(data)
    chunks = []

    def bounded(fn):
        def guard(blob, *a, **kw):
            chunks.append(len(blob))
            assert len(blob) <= 24
            return fn(blob, *a, **kw)

        return guard

    progress = []
    with monkeypatch.context() as patch:
        patch.setattr(wire, "_BINARY_PAGE", 24)
        patch.setattr(base64, "b64encode", bounded(base64.b64encode))
        patch.setattr(base64, "b64decode", bounded(base64.b64decode))
        assert wire.packed_sha(inp) == wire.sha(data)
        result = wire.read_verified(
            path, wire.sha(data), progress=lambda phase, n: progress.append((phase, n))
        )
    assert chunks and len(progress) > 1 and len(set(progress)) == len(progress)
    assert wire.pack(result) == data
    assert result["a"] is result["b"][1] and np.shares_memory(
        result["a"], result["b"][2]
    )
    assert result["z"].flags.f_contiguous
    first, view, last = result["views"]
    assert (
        first is last
        and first.untyped_storage() is view.untyped_storage()
        and view.storage_offset() == 2
    )


def test_large_corpus_identity(tmp_path, monkeypatch):
    """FR-3/6 E2E. Reads acknowledge real byte progress and reject a changed row before decoding."""
    api = "torch.unbind"
    src = {"suffix": 1, "seed": 13}
    cid = canonical([api, 1, 0, wire.sha(wire.pack(src))])
    x = np.arange(513, dtype=np.float64)
    case = SourceCase(api, cid, {"input": x})
    data = wire.pack((case, src))
    row = tmp_path / "row"
    row.write_bytes(data)
    index = tiers.write_json(
        tmp_path / "index",
        {
            "apis": {
                api: [{"file": "row", "index": 0, "id": cid, "sha256": wire.sha(data)}]
            }
        },
    )
    monkeypatch.setattr(wire, "_BINARY_PAGE", 48)
    events = []
    (actual,) = frozen_cases(index, api, [0], progress=lambda key: events.append(key))
    assert actual.corpus_id == cid and np.array_equal(
        x, cast(Any, actual.input_dict["input"])
    )
    assert events and len(events) == len(set(events))
    row.write_bytes(data[:-11] + b"5" + data[-10:])
    with pytest.raises(OSError, match="corrupt"):
        next(frozen_cases(index, api, [0]))


def test_full_item_in_flight_bound():
    """FR-7. A single measured large source cannot bound three distinct same-size rows."""
    from mirage.cluster.admission import full_item_peak

    g = tiers.GIB
    assert (
        full_item_peak(
            measured=131 * g,
            bulk=130 * g,
            sampled_bytes=65 * g,
            full_bytes=195 * g,
            sampled_work=3,
            full_work=7,
        )
        >= 393 * g
    )
    assert (
        full_item_peak(
            measured=300,
            bulk=0,
            sampled_bytes=0,
            full_bytes=0,
            sampled_work=1,
            full_work=1,
        )
        == 300
    )


def test_partial_and_stale_reports_refused(tiered, tmp_path, monkeypatch):
    """FR-1/4/7 E2E. An approval bit cannot replace individual measurements."""
    tiers.test_all_gates_and_recovery(tiered, tmp_path)
    cfg = campaign.read_campaign(tmp_path / "full")
    original = cfg.pilot_evidence
    assert original is not None
    path = tmp_path / "changed.json"
    for keys in (
        ("node",),
        ("capacity", "required_replays"),
        ("capacity", "replay_sha256"),
        ("sweeps", "2"),
        ("four", "transitions"),
        ("recovery", "transitions"),
        ("storage", "measurements", "large"),
        ("concurrency", "1"),
    ):
        report = json.loads(original.read_bytes())
        obj = report
        for k in keys[:-1]:
            obj = obj[k]
        del obj[keys[-1]]
        tiers.write_json(path, report)
        with pytest.raises(ValueError):
            campaign.build_manifest(replace(cfg, pilot_evidence=path))
    report = json.loads(original.read_bytes())
    report["capacity"]["replay_sha256"].popitem()
    tiers.write_json(path, report)
    with pytest.raises(ValueError):
        campaign.build_manifest(replace(cfg, pilot_evidence=path))
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda p: SimpleNamespace(free=report["storage"]["required"] - 1),
    )
    with pytest.raises(ValueError):
        campaign.build_manifest(cfg)


def test_no_stage_without_measurements(tiered, tmp_path):
    """FR-7. Each supplied stage must retain its bound submission and item evidence."""
    tiers.test_all_gates_and_recovery(tiered, tmp_path)
    cfg = campaign.read_campaign(tmp_path / "full")
    approved = cfg.pilot_evidence
    assert approved is not None
    for stage in ("four", "node", "recovery", "capacity", "functional"):
        for key in ("items", "submissions", "campaign"):
            report = json.loads(approved.read_bytes())
            del report[stage][key]
            path = tiers.write_json(tmp_path / "incomplete.json", report)
            with pytest.raises(ValueError):
                campaign.build_manifest(replace(cfg, pilot_evidence=path))
