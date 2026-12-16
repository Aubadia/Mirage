"""Live tier, capacity, and physical-space evidence for a tiered pilot."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mirage.cluster.campaign import GROUPS, VERSIONS, CampaignConfig, Item
from mirage.cluster.resources import (
    GIB,
    TIERS,
    TierPlan,
    logical_bytes,
    storage_check,
    writer_peak,
)
from mirage.storage.journal import file_sha


def worker_evidence(
    cfg: CampaignConfig,
    item: Item,
    status: Mapping[str, Any],
    history: Sequence[dict[str, Any]],
) -> bool:
    """Validate host and allocation evidence for every worker including resumed ones."""
    plan = cfg.tiers
    if plan is None:
        return True
    tier = plan.kind(item.api)
    info = status["resources"]
    large = tier == "large"
    host = plan.large_host_gib if large else plan.ordinary_host_gib
    limit = plan.large_limit_gib if large else plan.ordinary_limit_gib
    return (
        info["pss_peak_kib"] <= host * 1024**2
        and 0 <= info["allocator_peak"] <= info["reserved_peak"] <= limit * GIB
        and all(
            w.get("tier") == tier
            and all(w.get(k) for k in ("job", "step", "host", "gpu_uuid"))
            and math.isclose(w.get("fraction", 0), limit * GIB / info["device_bytes"])
            for w in history
        )
    )


def cross_host(events: Sequence[dict[str, Any]]) -> bool:
    """Only a witnessed external stop of that worker followed by a new owner qualifies."""
    owner = None
    attempt = None
    stopped = False
    for event in events:
        row = event["summary"]
        if event["event"] == "worker":
            if (
                owner
                and stopped
                and owner.get("host") != row.get("host")
                and owner.get("job") != row.get("job")
                and owner.get("gpu_uuid") != row.get("gpu_uuid")
            ):
                return True
            owner = row
            attempt = event["key"][-1]
            stopped = False
        elif event["event"] == "external" and owner:
            stopped = (
                row.get("attempt") == attempt == event["key"][-1]
                and row.get("host") == owner.get("host")
                and row.get("job", owner.get("job")) == owner.get("job")
            )
    return False


def step_evidence(
    cfg: CampaignConfig, stage: str, details: dict[str, Any]
) -> list[str]:
    """Check job, host, step and physical device fan-out, including post-drain headroom."""
    plan = cfg.tiers
    if not plan:
        return []
    errors = []
    submissions = details["submissions"]
    windows = {(s["job"], s["host"]): s for s in submissions}
    if (
        not windows
        or len(windows) != len(submissions)
        or {s["node"] for s in submissions} != set(range(cfg.nodes))
    ):
        return ["missing tiered submission windows"]
    from mirage.cluster.assistance import handoffs

    try:
        helpers = handoffs(cfg, stage, details)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return [f"invalid assistance evidence: {exc}"]
    devices = {}
    steps = {}
    large = set()
    mixed = stage in ("node", "four", "recovery")
    for iid, record in details["items"].items():
        for w in record["history"]:
            key = (w["job"], w["host"])
            step = w["step"]
            uuid = w["gpu_uuid"]
            if (
                key not in windows
                or devices.setdefault((key, step), uuid) != uuid
                or helpers.get(key) != step
                and steps.setdefault((key, uuid), step) != step
            ):
                errors.append(f"invalid GPU step or submission for {iid}")
                continue
            window = windows[key]
            if record.get("node") != window["node"]:
                errors.append(f"logical node mismatch for {iid}")
            if w["tier"] == "large" and helpers.get(key) != step:
                large.add((key, step))
            if w is not record["history"][-1] and window["outcome"] != "stopped":
                errors.append(f"no stopped window for {iid}")
            if "attempt" in w and "started" not in w:
                errors.append(f"missing worker start for {iid}")
            if "started" in w:
                if not window["started"] <= w["started"] <= window["ended"]:
                    errors.append(f"worker start outside submission for {iid}")
                switch = window.get("transition")
                if switch and switch.get("step") == step:
                    if (
                        w["tier"] == "large"
                        and w is record["history"][-1]
                        and record["finished"] > switch["at"]
                    ):
                        errors.append(f"large worker not drained at handoff for {iid}")
                    if w["tier"] == "ordinary" and w["started"] < switch["at"]:
                        errors.append(
                            f"early ordinary work on designated step for {iid}"
                        )
    if not mixed:
        return errors
    handoffs = []
    for key, window in windows.items():
        exclusive = {step for job, step in large if job == key}
        started = {
            step for job, step in devices if job == key and step != helpers.get(key)
        }
        if len(exclusive) > 1 or len(started) > cfg.gpus_per_node:
            errors.append("invalid exclusive step count")
        if window["outcome"] != "finished":
            continue
        if stage != "recovery" and len(started) != cfg.gpus_per_node:
            errors.append("missing physical GPU evidence")
        if exclusive:
            switch = window.get("transition")
            if (
                not switch
                or switch.get("step") not in exclusive
                or not window["started"] <= switch.get("at", 0) <= window["ended"]
                or switch.get("free_mib", 0)
                < 1024
                * (
                    cfg.workers_per_gpu * cfg.gpu_memory_gib
                    + plan.ordinary_headroom_gib
                )
            ):
                errors.append("missing verified large-to-ordinary transition")
            else:
                handoffs.append(switch)
    if stage == "recovery" and not any(w["outcome"] == "stopped" for w in submissions):
        errors.append("no stopped submission in recovery")
    if not handoffs:
        errors.append("no large-to-ordinary handoff")
    if stage == "four" and len({r["host"] for r in submissions}) != 4:
        errors.append("four separate physical nodes required")
    details["transitions"] = handoffs
    return errors


def capacity_calls(
    item: Item, events: Sequence[dict[str, Any]], mutation_source: str | None
) -> dict[str, dict[str, Any]]:
    """Bind replay candidates to completed calls and an observed same-device comparison."""
    calls: dict[str, dict[str, Any]] = defaultdict(dict)
    for event in events:
        key = event["key"]
        if len(key) < 2:
            continue
        row = calls[key[1]]
        summary = event["summary"]
        kind = event["event"]
        if kind in ("case_start", "case_end", "co_end", "ro_end"):
            row[kind] = summary
        if (
            kind in ("device_target", "device_end")
            and summary.get("role") == "co"
            and summary.get("reached")
        ) and (
            kind == "device_target"
            or (
                summary.get("return_code") == 0
                and not summary.get("infra_error")
                and not summary.get("integration_error")
            )
        ):
            row.setdefault(kind, set()).add(summary["device"])
    required = {}
    mutated = None
    for cid, row in calls.items():
        start = row.get("case_start")
        if not start:
            continue
        original = start["original"]
        if not original and start["corpus_id"] != mutation_source:
            continue
        end = row.get("case_end", {})
        category = row.get("co_end", {}).get("category")
        reached = all(
            row.get(key) == {"cpu", "cuda"} for key in ("device_target", "device_end")
        )
        if not (end.get("completed") and end.get("co") and category and reached):
            if original:
                raise ValueError(
                    f"capacity source did not complete both calls for {item.item_id()}"
                )
            continue
        entry = {"item": item.item_id(), "case_id": cid, "co": category, "ro": {}}
        if original:
            required[cid] = entry
            continue
        ro = row.get("ro_end", {})
        if (
            end.get("ro")
            and ro.get("forward") in ("pass", "mismatch")
            and ro.get("backward") in ("pass", "mismatch", "skipped")
            and ro.get("device") in ("cpu", "cuda")
            and start.get("device", ro["device"]) == ro["device"]
        ):
            entry["ro"] = {k: ro[k] for k in ("forward", "backward")}
            if mutated is None or ro["device"] == "cuda" and mutated[0] != "cuda":
                mutated = (ro["device"], entry)
    if mutation_source is not None:
        if mutated is None:
            raise ValueError(
                f"missing large tier mutation witness for {item.item_id()}"
            )
        required[mutated[1]["case_id"]] = mutated[1]
    return required


def verify_replays(details: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Require an exact, unique receipt for each expected observation in both builds."""
    expected = {(r["item"], r["case_id"]): r for r in details["required_replays"]}
    if {
        Item.parse(r["item"]).torch_version for r in expected.values() if r["ro"]
    } != set(VERSIONS):
        raise ValueError("capacity did not witness a mutation in each build")
    hashes = {}
    for file in sorted(directory.glob("*.json")):
        row = json.loads(file.read_bytes())
        key = row.get("item"), row.get("case_id")
        if (
            key not in expected
            or row.get("campaign") != details["campaign"]
            or row.get("status") != "matched"
            or row.get("differences") != []
            or any(row.get(k) != v for k, v in expected.pop(key).items())
        ):
            raise ValueError(f"mismatched or duplicated capacity replay {file.name}")
        hashes[file.name] = file_sha(file)
    if expected:
        raise ValueError(f"missing {len(expected)} required capacity replays")
    return {
        **details,
        "verified": True,
        "replays": len(hashes),
        "replay_sha256": hashes,
    }


def full_item_peak(
    *,
    measured: int,
    bulk: int,
    sampled_bytes: int,
    full_bytes: int,
    sampled_work: int,
    full_work: int,
) -> int:
    """Budget copies for a complete item, including rows omitted from the pilot."""
    if (
        measured <= 0
        or not 0 <= bulk <= measured
        or not 0 < sampled_work <= full_work
        or not 0 <= sampled_bytes <= full_bytes
    ):
        raise ValueError("inconsistent storage sample")
    # Work and byte multipliers cover different kinds of artifacts. Round
    # variable work up to whole sample groups before accounting for overlap.
    work = (full_work + sampled_work - 1) // sampled_work
    content = (
        (bulk * full_bytes + sampled_bytes - 1) // sampled_bytes
        if sampled_bytes
        else bulk * work
    )
    return (measured - bulk) * work + content


def _usage(folder: Path, seen: set[tuple[int, int]]) -> tuple[int, int, Counter[str]]:
    counts: Counter[str] = Counter()
    peak = 0
    bulk = 0
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("unexpected symlink in completed item")
        st = path.stat()
        size = 512 * st.st_blocks
        peak += size
        category = path.relative_to(folder).parts[0]
        if category in ("outputs", "replay") and st.st_size >= 256 * 1024:
            bulk += size
        tag = (st.st_dev, st.st_ino)
        if tag in seen:
            continue
        seen.add(tag)
        category = path.relative_to(folder).parts[0]
        name = category if category in ("outputs", "replay") else "logs_and_metadata"
        counts[name] += size
        if name != "logs_and_metadata" and st.st_size >= 256 * 1024:
            counts["bulk_shared" if st.st_nlink > 2 else "bulk_single"] += size
    return peak, bulk, counts


def unshared_bytes(folder: Path) -> int:
    """Count allocated bytes for every item path, even after verified linking."""
    return _usage(folder, set())[0]


def _tier_storage(
    plan: TierPlan,
    kind: str,
    measurement: Mapping[str, Any],
    population: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(measurement["root"])
    meta = json.loads((root / "campaign.json").read_bytes())
    profiles = json.loads((root / "corpus/index.json").read_bytes())["apis"]
    stats: Counter[str] = Counter()
    seen: set[tuple[int, int]] = set()
    writers = {}
    sample_work = 0
    apis = set()
    for iid in measurement["items"]:
        api = Item.parse(iid).api
        if plan.kind(api) != kind:
            continue
        apis.add(api)
        rows = [profiles[api][i] for i in meta["selected"][api]]
        sample_work += 1 + len(rows) + sum(r["primaries"] for r in rows)
        peak, bulk, counts = _usage(root / "items" / iid, seen)
        if peak <= 0:
            raise ValueError("no durable item sizes")
        sample_raw = sum(logical_bytes(r) for r in rows)
        estimate = full_item_peak(
            measured=peak,
            bulk=bulk,
            sampled_bytes=sample_raw,
            full_bytes=plan.by_api[api].total,
            sampled_work=1 + len(rows) + sum(r["primaries"] for r in rows),
            full_work=1 + sum(population[api]),
        )
        writers[iid] = {"measured": peak, "estimate": estimate}
        stats.update(counts)
    sample_bytes = sum(
        logical_bytes(profiles[a][i]) for a in apis for i in meta["selected"][a]
    )
    all_apis = [a for a in population if plan.kind(a) == kind]
    raw = sum(plan.by_api[a].total for a in all_apis)
    full_work = sum(1 + sum(population[a]) for a in all_apis) * len(GROUPS)
    physical = sum(stats[k] for k in ("logs_and_metadata", "outputs", "replay"))
    peak_item, projected = writer_peak(writers)
    largest = max(row["measured"] for row in writers.values())
    if not sample_work or not sample_bytes or not physical or not largest:
        raise ValueError(f"missing measured physical space for {kind}")
    # The capacity history covers two builds but only the full strategy. Only
    # actually shared bulk inodes get credit for reuse across configurations.
    configs = len(GROUPS) // len(VERSIONS) if kind == "large" else 1
    other = physical - stats["bulk_shared"] - stats["bulk_single"]
    retained = math.ceil(other * full_work / sample_work) + math.ceil(
        (stats["bulk_shared"] + configs * stats["bulk_single"]) * raw / sample_bytes
    )
    return {
        "sample_bytes": sample_bytes,
        "population_bytes": raw,
        "sample_work": sample_work,
        "population_work": full_work,
        "physical": physical,
        "files": dict(stats),
        "peak_before_sharing": largest,
        **({"writers": writers} if kind == "ordinary" else {}),
        "projected_peak": projected,
        "peak_item": peak_item,
        "retained": retained,
    }


def measurement_digest(measurements: Mapping[str, Any]) -> str:
    """Bind every raw measurement independently of JSON ordering and current free space."""
    raw = json.dumps(
        measurements, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def space_projection(
    plan: TierPlan,
    population: Mapping[str, Any],
    node: Mapping[str, Any],
    capacity: Mapping[str, Any],
    workers: int,
    *,
    supplement: Mapping[str, Any] | None = None,
    assisted: bool = False,
) -> dict[str, Any]:
    """Estimate incremental physical bytes from completed histories and concurrent writers."""
    measurements = {
        kind: _tier_storage(
            plan, kind, capacity if kind == "large" else node, population
        )
        for kind in TIERS
    }
    notes = []
    if supplement is not None:
        ordinary = measurements["ordinary"]
        if (
            supplement["measurements_sha256"] != measurement_digest(measurements)
            or supplement["node_campaign"] != node["campaign"]
            or supplement["initial_item"] != ordinary["peak_item"]
            or supplement["initial_peak"] != ordinary["projected_peak"]
            or supplement["originals"] != population[supplement["api"]][0]
        ):
            raise ValueError("changed initial storage projection")
        sizes = {iid: row["bytes"] for iid, row in supplement["items"].items()}
        ordinary["peak_item"], ordinary["projected_peak"] = writer_peak(
            ordinary["writers"], sizes
        )
        notes.append(
            "Use verified full-item blocks for the peak API, floored by each measured sample."
        )
    free = shutil.disk_usage(node["root"]).free
    result = storage_check(
        plan,
        free,
        ordinary_peak=measurements["ordinary"]["projected_peak"],
        large_peak=measurements["large"]["projected_peak"],
        retained=sum(x["retained"] for x in measurements.values()),
        workers=workers,
        assisted=assisted,
    )
    return {
        **result,
        "measurements": measurements,
        **({"supplement": supplement} if supplement is not None else {}),
        "assumptions": [
            "Logs, metadata and small records scale with items + originals + primary counts.",
            "Bulk storage scales with logical input bytes. Only observed shared inodes count once.",
            "Project each pre-sharing item to all its rows by bytes and whole work groups. Use the largest per tier.",
            *notes,
        ],
    }
