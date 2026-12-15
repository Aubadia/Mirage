"""Compute pilot decisions from completed, comparable, measured campaigns only."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mirage.cluster.campaign import (
    GROUPS,
    PHASES,
    CampaignConfig,
    manifest_rows,
    read_campaign,
)
from mirage.cluster.placement import evaluate_placement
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
    for item, _ in manifest_rows(root):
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
        if stopped and len({e.get("host") for e in history if e.get("host")}) > 1:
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
        if (
            info["device_peak_mib"] <= 0
            or info["pss_peak_kib"] <= 0
            or info["device_peak_mib"] / 1024 + headroom > total
            or config.workers_per_gpu * config.gpu_memory_gib + headroom > total
        ):
            errors.append(f"unverified memory headroom for {iid}")
        for phase, seconds in status["phase_gaps"].items():
            gaps[phase] = max(gaps[phase], seconds)
        gaps["heartbeat"] = max(gaps["heartbeat"], status["heartbeat_gap"])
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
    return _Measurement(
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


def _identity(sample: _Measurement) -> dict[str, Any]:
    cfg = sample.config
    return {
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


def _deadlines(verified: Sequence[_Measurement]) -> dict[str, Any]:
    """Carry forward only verified gaps, keeping each phase on its own clock."""
    gaps = {p: max(m.gaps[p] for m in verified) for p in (*PHASES, "heartbeat")}
    return {
        "heartbeat_timeout_seconds": max(60.0, 3 * gaps["heartbeat"]),
        "progress_timeout_seconds": {p: max(600.0, 3 * gaps[p]) for p in PHASES},
        "observed_gaps": gaps,
    }


def pilot_report(
    sweeps: Sequence[Path],
    node: Path | None,
    four: Path | None,
    headroom_gib: float,
    *,
    functional: Path | None = None,
    recovery: Path | None = None,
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
    capacity = min(
        (
            v["resources"]["device_bytes"] / 2**30
            for v in control.details["items"].values()
        ),
        default=0.0,
    )
    for count in (2, 4, 8):
        if count * control.config.gpu_memory_gib + headroom_gib > capacity:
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
    report = {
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
    )
    report.update(
        model,
        node=first.details,
        gpus_per_node=first.config.gpus_per_node,
        launcher_shutdown_seconds=first.details["launcher_shutdown_seconds"],
    )
    verified.append(first)
    if four:
        last = _measure(four, "four", headroom_gib)
        if (
            last.errors
            or _identity(last) != base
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
            or _identity(resumed) != base
            or resumed.config.workers_per_gpu != winner
            or resumed.config.gpus_per_node != first.config.gpus_per_node
            or resumed.config.placement != report["placement"]
            or resumed.signature != first.signature
            or not resumed.details["cross_node"]
        ):
            raise ValueError(
                "recovery must demonstrate a controlled stop and matching cross-node resumption"
            )
        report.update(recovery=resumed.details)
    else:
        missing.append("recovery")
    report["accepted"] = not missing
    report.update(_deadlines(verified))
    return report
