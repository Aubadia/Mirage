"""Compute pilot decisions from completed, comparable, measured campaigns only."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mirage.cluster.admission import (
    capacity_calls,
    cross_host,
    measurement_digest,
    space_projection,
    step_evidence,
    unshared_bytes,
    verify_replays,
    worker_evidence,
)
from mirage.cluster.campaign import (
    GROUPS,
    PHASES,
    CampaignConfig,
    Item,
    manifest_rows,
    read_campaign,
)
from mirage.cluster.placement import evaluate_placement
from mirage.cluster.resources import TIERS, TierPlan
from mirage.cluster.timing import submission_times
from mirage.contracts import digest
from mirage.storage.journal import FileJournal, file_sha


def choose_workers(measurements: Mapping[int, tuple[bool, float]]) -> int:
    """Choose the highest verified combined throughput, breaking ties toward fewer slots."""
    feasible = [
        (speed, -workers)
        for workers, (safe, speed) in measurements.items()
        if safe and speed > 0 and math.isfinite(speed)
    ]
    if not feasible:
        raise ValueError("no safe concurrency setting")
    return -max(feasible)[1]


@dataclass
class _Measurement:
    config: CampaignConfig
    meta: dict[str, Any]
    profiles: dict[str, Any]
    samples: dict[str, Any]
    signature: str
    throughput: float
    gaps: dict[str, float]
    errors: list[str]
    details: dict[str, Any]


def _measure(root: Path, stage: str, headroom: float) -> _Measurement:
    config = read_campaign(root)
    meta = json.loads((root / "campaign.json").read_bytes())
    if not config.pilot or meta["stage"] != stage:
        raise ValueError(f"{root} is not a {stage} pilot")
    profiles = json.loads(config.corpus_index.read_bytes())["apis"]
    binding = file_sha(root / "campaign.json")
    samples: dict[str, dict[str, Any]] = {}
    details = {}
    signatures = {}
    errors = []
    starts = []
    ends = []
    completed = 0
    cross_node = []
    unsupported = []
    censored = []
    gaps = {p: 0.0 for p in (*PHASES, "heartbeat")}
    large_gaps = dict(gaps)
    plan = config.tiers
    replays = []
    witness = (
        next(
            (
                p
                for p in plan.profiles
                if p.tier == "large" and p.mutation_index is not None
            ),
            None,
        )
        if plan and stage == "capacity"
        else None
    )
    for item, logical_node in manifest_rows(root):
        iid = item.item_id()
        folder = root / "items" / iid
        with FileJournal(folder, "pilot", readonly=True) as journal:
            journal.verify_binding(iid, binding)
            if not journal.finalized():
                errors.append(f"unfinished {iid}")
                continue
            events = list(journal.events())
        status = json.loads((folder / "item.json").read_bytes())
        history = status.get("history", [])
        if stage == "capacity" and status["status"] == "unsupported":
            raise ValueError("unsupported large capacity witness")
        if status["status"] == "unsupported":
            env = json.loads(config.environments[item.torch_version].read_bytes())
            if env.get("availability", {}).get(item.api) is not False or status[
                "counts"
            ].get("device_executions", 0):
                errors.append(f"invalid unsupported record {iid}")
            unsupported.append(iid)
            # Keep the sampled API visible even if neither build can time it.
            samples[iid] = {
                "completed": False,
                "seconds": None,
                "status": "unsupported",
            }
            signatures[iid] = "unsupported"
            continue
        stopped = any(e["event"] == "external" for e in events)
        if stopped and (
            cross_host(events)
            if plan
            else len({e.get("host") for e in history if e.get("host")}) > 1
        ):
            cross_node.append(iid)
        censored.extend(
            {"item": iid, **e["summary"]} for e in events if e["event"] == "timeout"
        )
        if (
            status["status"] != "completed"
            or status.get("restarts")
            or not history
            or stage != "recovery"
            and (stopped or len(history) != 1)
            or status.get("counts", {}).get("infra_errors")
        ):
            errors.append(f"unverified {iid}")
            continue
        if not events:
            errors.append(f"empty {iid}")
            continue
        starts.append(events[0]["time"] - status["history"][0]["startup_seconds"])
        ends.append(events[-1]["time"])
        info = status["resources"]
        total = info["device_bytes"] / 2**30
        large = plan and plan.kind(item.api) == "large"
        margin = plan.large_headroom_gib if plan and large else headroom
        allocation = (
            plan.large_limit_gib
            if plan and large
            else config.workers_per_gpu * config.gpu_memory_gib
        )
        observed = large_gaps if large else gaps
        if (
            info["device_peak_mib"] <= 0
            or info["pss_peak_kib"] <= 0
            or info["device_peak_mib"] / 1024 + margin > total
            or allocation + margin > total
            or not worker_evidence(config, item, status, history)
        ):
            errors.append(f"unverified memory headroom for {iid}")
        for phase, seconds in status["phase_gaps"].items():
            observed[phase] = max(observed[phase], seconds)
        observed["heartbeat"] = max(observed["heartbeat"], status["heartbeat_gap"])
        if stage == "capacity":
            mutation_source = None
            if (
                witness
                and item.api == witness.api
                and witness.mutation_index is not None
            ):
                mutation_source = profiles[item.api][witness.mutation_index]["id"]
            replays.extend(capacity_calls(item, events, mutation_source).values())
        selected = meta["selected"][item.api]
        case_starts = [e for e in events if e["event"] == "case_start"]
        source_ids = [
            e["summary"]["corpus_id"] for e in case_starts if e["summary"]["original"]
        ]
        if source_ids != meta["selected_ids"][item.api]:
            errors.append(f"wrong corpus order or identity for {iid}")
        submitted = [e["key"][1] for e in case_starts]
        finished = [
            e["key"][1]
            for e in events
            if e["event"] == "case_end" and e["summary"]["completed"]
        ]
        if submitted != finished or len(finished) != status["counts"]["completed"]:
            errors.append(
                f"case completions differ from submissions or counts for {iid}"
            )
        ms = [profiles[item.api][i]["primaries"] for i in selected]
        if status["counts"]["originals"] != len(ms) or status["counts"]["incomplete"]:
            errors.append(f"missing originals or incomplete work for {iid}")
        completed += status["counts"]["completed"]
        samples[iid] = {
            "n": len(ms),
            "m": sum(ms),
            "seconds": status["elapsed"],
            "completed": True,
            "prefix": (10, sum(ms[:10]), status["prefix_seconds"])
            if len(ms) > 10 and status["prefix_seconds"]
            else None,
        }
        signatures[iid] = digest(
            [
                (e["key"], e["event"], e["summary"])
                for e in events
                if e["event"]
                in (
                    "case_start",
                    "issue",
                    "report",
                    "primary",
                    "co_end",
                    "ro_end",
                    "case_end",
                    "exclusion",
                )
            ]
        ).hex()
        details[iid] = {
            k: status[k]
            for k in ("counts", "times", "latency", "resources", "elapsed", "history")
        }
        if plan:
            details[iid].update(node=logical_node, finished=events[-1]["time"])
        if stage == "pressure" and large:
            try:
                details[iid]["both_calls"] = (
                    len(capacity_calls(item, events, None)) == 1
                )
            except ValueError:
                # A missing call disqualifies this API for both builds.
                details[iid]["both_calls"] = False
    timing = submission_times(root, binding)
    duration = timing["active_wall_seconds"]
    if duration is None:
        duration = max(ends) - min(starts) if starts else 0.0
    if any(
        r["outcome"] != "finished"
        and not (stage == "recovery" and r["outcome"] == "stopped")
        for r in timing["submissions"]
    ):
        errors.append("incomplete submission window")
    measured = _Measurement(
        config,
        meta,
        profiles,
        samples,
        digest([meta["selected_ids"], sorted(signatures.items())]).hex(),
        completed / duration if duration > 0 else 0.0,
        gaps,
        errors,
        {
            **timing,
            "root": str(root),
            "campaign": binding,
            "elapsed": duration,
            "items": details,
            "errors": errors,
            "unsupported": unsupported,
            "cross_node": cross_node,
            "censored_gaps": censored,
            "completed_cases": completed,
        },
    )

    if plan:
        measured.details["signature"] = measured.signature
        zero = [key for key, s in samples.items() if s.get("n") == 0]
        measured.details["zero_weight"] = {
            "items": len(zero),
            "startup_seconds": sum(
                details[k]["history"][0]["startup_seconds"] for k in zero
            ),
            "elapsed_seconds": sum(details[k]["elapsed"] for k in zero),
            "node_counts": [
                sum(details[k]["node"] == n for k in zero) for n in range(config.nodes)
            ],
        }
        measured.details["large_gaps"] = large_gaps
        measured.details["ordinary_gaps"] = gaps
        if stage == "capacity":
            measured.details["required_replays"] = replays
            measured.details["headroom_gib"] = plan.large_headroom_gib
        errors.extend(step_evidence(config, stage, measured.details))
    return measured


def _identity(sample: _Measurement) -> dict[str, Any]:
    cfg = sample.config
    return {
        **({"tier_digest": sample.meta["tier_digest"]} if cfg.tiers else {}),
        "policy": sample.meta["policy"],
        "corpus": sample.meta["corpus"],
        "environments": {
            v: json.loads(p.read_bytes())["fingerprint"]
            for v, p in cfg.environments.items()
        },
        # Availability, gate evidence and site launcher settings are part of
        # the frozen record, beyond the numerical runtime fingerprint.
        "environment_records": {v: file_sha(p) for v, p in cfg.environments.items()},
        "threads_per_worker": cfg.threads_per_worker,
        "gpu_memory_gib": cfg.gpu_memory_gib,
        "seed": cfg.seed,
        "sampling_seed": cfg.sampling_seed,
        "max_cases_per_api": cfg.max_cases_per_api,
        "heartbeat_interval_seconds": cfg.heartbeat_interval_seconds,
        "path_budget": cfg.path_budget,
        "max_length": cfg.max_length,
        "parameter_budget": cfg.parameter_budget,
        "paths_per_target": cfg.paths_per_target,
    }


def _deadlines(
    verified: Sequence[_Measurement],
    *,
    large: bool = False,
    pressure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Carry forward only verified gaps, keeping each phase on its own clock."""
    gaps = {
        p: max((m.details["large_gaps"] if large else m.gaps)[p] for m in verified)
        for p in (*PHASES, "heartbeat")
    }
    if pressure is not None:
        # Diagnostics inform safety clocks only. Placement uses the mixed sample.
        observed = pressure["large_gaps" if large else "ordinary_gaps"]
        gaps = {p: max(value, observed[p]) for p, value in gaps.items()}
    return {
        "heartbeat_timeout_seconds": max(60.0, 3 * gaps["heartbeat"]),
        "progress_timeout_seconds": {p: max(600.0, 3 * gaps[p]) for p in PHASES},
        "observed_gaps": gaps,
    }


def storage_witness(root: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    """Read the completed full-input storage stage for the matched node campaign.

    Return pre-sharing block counts and receipt digests. Reject an incomplete
    matrix, a different policy or node, or a failed resource observation.
    """
    sample = _measure(root, "storage", report["headroom_gib"])
    cfg = sample.config
    node = report["node"]
    if (
        not cfg.tiers
        or not cfg.pilot_evidence
        or sample.errors
        or sample.details["unsupported"]
        or sample.details["censored_gaps"]
        or cfg.workers_per_gpu != report["workers_per_gpu"]
        or cfg.placement != report["placement"]
        or any(
            v != (None if k == "max_cases_per_api" else report[k])
            for k, v in _identity(sample).items()
        )
    ):
        raise ValueError(f"unverified storage pilot: {sample.errors[:3]}")
    model = json.loads(cfg.pilot_evidence.read_bytes())
    original = model["storage"]["measurements"]["ordinary"]
    target = original["peak_item"]
    api = Item.parse(target).api
    rows = sample.profiles[api]
    items = sample.details["items"]
    if (
        model["node"]["campaign"] != node["campaign"]
        or model["node"]["signature"] != node["signature"]
        or model["capacity"]["campaign"] != report["capacity"]["campaign"]
        or sample.meta["selected"] != {api: list(range(len(rows)))}
        or set(items) != {f"{group}/{api}" for group in GROUPS}
    ):
        raise ValueError("storage history does not match the node sample")
    return {
        "root": str(cfg.root),
        "api": api,
        "node_campaign": node["campaign"],
        "model_sha256": file_sha(cfg.pilot_evidence),
        "measurements_sha256": measurement_digest(model["storage"]["measurements"]),
        "initial_item": target,
        "initial_peak": original["projected_peak"],
        "initial_required": model["storage"]["required"],
        "campaign": sample.details["campaign"],
        "signature": sample.signature,
        "originals": len(rows),
        "selected_ids": sample.meta["selected_ids"][api],
        "submissions": sample.details["submissions"],
        "items": {
            iid: {
                "originals": row["counts"]["originals"],
                "bytes": unshared_bytes(root / "items" / iid),
                "done": file_sha(root / "items" / iid / "DONE"),
            }
            for iid, row in items.items()
        },
    }


def verify_storage_history(
    plan: TierPlan,
    report: Mapping[str, Any],
    population: Mapping[str, Sequence[int]],
) -> None:
    """Recompute physical measurements at formal preparation before trusting a report.

    Inspect both original frozen matrices even when the report contains no
    supplement. Workers use only the resulting checksummed local evidence.
    Raise ValueError on a changed history, measurement or insufficient capacity.
    """
    for stage in ("node", "capacity"):
        section = report[stage]
        root = Path(section["root"])
        cfg = read_campaign(root)
        meta = json.loads((root / "campaign.json").read_bytes())
        if (
            meta["stage"] != stage
            or cfg.tiers != plan
            or meta["corpus"] != report["corpus"]
            or meta["population"] != population
            or file_sha(root / "campaign.json") != section["campaign"]
            or {v: file_sha(p) for v, p in cfg.environments.items()}
            != report["environment_records"]
        ):
            raise ValueError("changed pilot storage campaign")
        expected = set()
        for item, _ in manifest_rows(root):
            iid = item.item_id()
            folder = root / "items" / iid
            done = json.loads((folder / "DONE").read_bytes())
            if file_sha(folder / "item.json") != done.get("summary"):
                raise ValueError("changed storage item summary")
            status = json.loads((folder / "item.json").read_bytes())
            if status["campaign"] != section["campaign"] or status["item"] != iid:
                raise ValueError("foreign storage item")
            if status["status"] == "completed":
                expected.add(iid)
            elif stage == "capacity" or status["status"] != "unsupported":
                raise ValueError("invalid storage item")
        if expected != set(section["items"]):
            raise ValueError("storage matrix differs from completed records")
    budget = report["storage"]
    proof = budget.get("supplement")
    if proof is not None and storage_witness(Path(proof["root"]), report) != proof:
        raise ValueError("storage diagnostic differs from its sealed history")
    observed = space_projection(
        plan,
        population,
        report["node"],
        report["capacity"],
        report["workers_per_gpu"],
        supplement=proof,
        assisted="assistance" in report,
    )
    if observed["measurements"] != budget["measurements"] or not observed["fits"]:
        raise ValueError("changed physical measurements or insufficient space")


def pilot_report(
    sweeps: Sequence[Path],
    node: Path | None,
    four: Path | None,
    headroom_gib: float,
    *,
    functional: Path | None = None,
    capacity: Path | None = None,
    capacity_replays: Path | None = None,
    recovery: Path | None = None,
    storage: Path | None = None,
    pressure: Path | None = None,
    reference_sources: Path | None = None,
    pressure_sources: Path | None = None,
    current_config: Path | None = None,
    available_cpus: int | None = None,
) -> dict[str, Any]:
    """First choose W, then fit placement, finally validate the four-node repeat."""
    if headroom_gib <= 0 or not math.isfinite(headroom_gib):
        raise ValueError("specify measured device headroom")
    rows = [_measure(root, "sweep", headroom_gib) for root in sweeps]
    choices = {r.config.workers_per_gpu: r for r in rows}
    if (
        len(rows) != len(choices)
        or 1 not in choices
        or not choices.keys() <= {1, 2, 4, 8}
    ):
        raise ValueError("need a unique single-slot control and verified sweep points")
    control = choices[1]
    base = _identity(control)
    if any(
        _identity(row) != base or row.config.gpus_per_node != 1 or row.config.nodes != 1
        for row in rows
    ):
        raise ValueError("incompatible concurrency sweep")
    missing = []
    infeasible = {}
    if available_cpus is not None and (
        type(available_cpus) is not int
        or available_cpus < control.config.threads_per_worker + 1
    ):
        raise ValueError("insufficient CPUs for the control and supervisor")
    device_capacity = min(
        (
            v["resources"]["device_bytes"] / 2**30
            for v in control.details["items"].values()
        ),
        default=0.0,
    )
    for count in (2, 4, 8):
        if count * control.config.gpu_memory_gib + headroom_gib > device_capacity:
            infeasible[str(count)] = "memory"
        elif (
            available_cpus is not None
            and count * control.config.threads_per_worker + 1 > available_cpus
        ):
            infeasible[str(count)] = "CPUs"
        elif count not in choices:
            missing.append(f"sweep W={count}")
    eligible = {
        w: (
            str(w) not in infeasible
            and not r.errors
            and r.signature == control.signature,
            r.throughput,
        )
        for w, r in choices.items()
    }
    if not eligible[1][0]:
        raise ValueError(f"control incomplete or unsafe: {control.errors[:3]}")
    winner = choose_workers(eligible)
    verified = [point for w, point in choices.items() if eligible[w][0]]
    report: dict[str, Any] = {
        **base,
        "workers_per_gpu": winner,
        "headroom_gib": headroom_gib,
        "placement": "B1",
        "accepted": False,
        "infeasible": infeasible,
        "missing_checks": missing,
        "available_cpus": available_cpus,
        "concurrency": eligible,
        "sweeps": {str(w): r.details for w, r in choices.items()},
    }
    if functional:
        trial = _measure(functional, "functional", headroom_gib)
        if (
            trial.errors
            or _identity(trial) != base
            or trial.signature != control.signature
            or trial.config.workers_per_gpu != 1
        ):
            raise ValueError("functional check does not match single-slot control")
        verified.append(trial)
        report.update(functional=trial.details)
    else:
        missing.append("functional")
    plan = control.config.tiers
    if (pressure is None) != (reference_sources is None) or pressure and not node:
        raise ValueError(
            "assistance requires pressure, reference sources and one-node histories"
        )
    if (pressure_sources is None) != (current_config is None) or (
        current_config is not None and pressure is None
    ):
        raise ValueError(
            "pressure sources and current config require each other and pressure"
        )
    if not plan and (capacity or capacity_replays or storage or pressure):
        raise ValueError("single-policy sweep cannot consume tier evidence")
    if storage is not None and node is None:
        raise ValueError("storage diagnostic requires one-node evidence")
    if plan:
        if headroom_gib != plan.ordinary_headroom_gib:
            raise ValueError("headroom differs from tier plan")
        if not capacity:
            missing.append("capacity")
        else:
            diagnostic = _measure(capacity, "capacity", headroom_gib)
            if diagnostic.errors or _identity(diagnostic) != base:
                raise ValueError(f"invalid capacity pilot: {diagnostic.errors[:3]}")
            if not capacity_replays:
                report["capacity"] = {
                    **diagnostic.details,
                    "verified": False,
                    "replays": 0,
                }
                missing.append("capacity")
            else:
                report["capacity"] = verify_replays(
                    diagnostic.details, capacity_replays
                )
                verified.append(diagnostic)
                report["large_deadlines"] = _deadlines(verified, large=True)
        if node and missing:
            raise ValueError(
                "mixed pilot requires complete sweep, functional and large capacity evidence"
            )
    if node is None:
        missing.extend(("node", "four", "recovery"))
        if four or recovery:
            raise ValueError("one-node evidence required")
        report.update(_deadlines(verified))
        return report
    first = _measure(node, "node", headroom_gib)
    if (
        _identity(first) != base
        or first.config.nodes != 1
        or first.config.workers_per_gpu != winner
        or first.errors
    ):
        raise ValueError(
            f"incompatible or incomplete one-node pilot: {first.errors[:3]}"
        )
    model = evaluate_placement(
        first.samples,
        first.profiles,
        GROUPS,
        first.config.path_budget,
        first.config.gpus_per_node * winner,
        population=first.meta["population"],
        large_apis=plan.large_apis if plan else None,
        workers_per_gpu=winner,
    )
    report.update(
        model,
        node=first.details,
        gpus_per_node=first.config.gpus_per_node,
        launcher_shutdown_seconds=first.details["launcher_shutdown_seconds"],
    )
    verified.append(first)
    mixed_identity = base
    pressure_data = None
    if pressure and reference_sources:
        from mirage.cluster.assistance import qualification

        current = (
            CampaignConfig.resolve(
                json.loads(current_config.read_bytes()), current_config.parent
            )
            if current_config is not None
            else None
        )
        proof = qualification(
            report,
            pressure,
            reference_sources,
            pressure_sources=pressure_sources,
            current=current,
        )
        pressure_data = proof["pressure"]
        report["assistance"] = proof
        mixed_identity = {
            **base,
            "environments": proof["environments"],
            "environment_records": proof["environment_records"],
        }

    def matches(sample: _Measurement) -> bool:
        path = sample.config.pilot_evidence
        attached = json.loads(path.read_bytes()).get("assistance") if path else None
        return _identity(sample) == mixed_identity and attached == report.get(
            "assistance"
        )

    if four:
        last = _measure(four, "four", headroom_gib)
        if (
            last.errors
            or not matches(last)
            or last.config.nodes != 4
            or last.config.gpus_per_node != first.config.gpus_per_node
            or last.config.workers_per_gpu != winner
            or last.config.placement != report["placement"]
            or last.signature != first.signature
        ):
            raise ValueError(f"four-node validation diverged: {last.errors[:3]}")
        verified.append(last)
        estimate = last.meta["estimate"]
        report.update(
            four=last.details,
            four_estimate=estimate,
            four_error_seconds=last.details["elapsed"] - estimate["total_seconds"]
            if estimate and estimate.get("total_seconds") is not None
            else None,
            launcher_shutdown_seconds=last.details["launcher_shutdown_seconds"],
        )
    else:
        missing.append("four")
    if recovery:
        resumed = _measure(recovery, "recovery", headroom_gib)
        if (
            resumed.errors
            or not matches(resumed)
            or resumed.config.workers_per_gpu != winner
            or resumed.config.gpus_per_node != first.config.gpus_per_node
            or resumed.config.placement != report["placement"]
            or resumed.signature != first.signature
            or not resumed.details["cross_node"]
            or plan
            and {plan.kind(Item.parse(i).api) for i in resumed.details["cross_node"]}
            != set(TIERS)
        ):
            raise ValueError(
                "recovery must demonstrate a controlled stop and matching cross-node resumption"
            )
        report.update(recovery=resumed.details)
    else:
        missing.append("recovery")
    if plan:
        report["large_deadlines"] = _deadlines(
            verified, large=True, pressure=pressure_data
        )
        report["storage"] = space_projection(
            plan,
            first.meta["population"],
            first.details,
            report["capacity"],
            winner,
            supplement=storage_witness(storage, report)
            if storage is not None
            else None,
            assisted=pressure is not None,
        )
        if not report["storage"]["fits"]:
            missing.append("storage")
    report["accepted"] = not missing
    report.update(_deadlines(verified, pressure=pressure_data))
    return report
