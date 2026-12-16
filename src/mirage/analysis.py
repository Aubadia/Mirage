"""Version-local analysis from committed facts. No execution or sampling here."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mirage.cluster.campaign import (
    CONFIGURATIONS,
    VERSIONS,
    manifest_rows,
    read_campaign,
)
from mirage.cluster.timing import submission_times
from mirage.contracts import CoverageReport, GuidanceDecision
from mirage.storage.journal import FileJournal, file_sha

Cost = tuple[int | None, bool]
SOURCES = frozenset(("co", "forward", "backward"))
PROJECTIONS = {
    "mirage-wo-ro": frozenset(("co",)),
    "mirage-wo-co": frozenset(("forward", "backward")),
}


def ratio(n: float, d: float) -> float | None:
    """JSON null denotes N/A. Do not invent a rate when the denominator is zero."""
    return n / d if d else None


def _boundaries(rows: Sequence[Cost]) -> dict[int, int]:
    total = 0
    indices = {}
    for i, (cost, complete) in enumerate(rows, 1):
        if cost is None:
            break
        if cost < 0:
            raise ValueError("negative execution cost")
        total += cost
        if complete and total:
            indices[total] = i
    return indices


def matched_prefix(
    baseline: Sequence[Cost], mutations: Sequence[Cost]
) -> tuple[int, int, int] | None:
    """Longest completed CO prefixes with the largest common positive cost."""
    c, m = _boundaries(baseline), _boundaries(mutations)
    common = c.keys() & m.keys()
    if not common:
        return None
    budget = max(common)
    return budget, c[budget], m[budget]


def attribution(sources: set[str]) -> str:
    if not sources or not sources <= SOURCES:
        raise ValueError("unknown or empty observation sources")
    if "co" in sources:
        return "CO only" if len(sources) == 1 else "CO and RO"
    if len(sources) == 2:
        return "RO forward and backward"
    return "RO backward only" if "backward" in sources else "RO forward only"


def coverage_summary(
    report: CoverageReport, guidance: Sequence[GuidanceDecision], enabled: bool
) -> dict[str, Any]:
    """Preserve raw counts, denominators, guidance effects and each witnessed path."""
    data: dict[str, Any] = asdict(report)
    for phase in ("construction", "forward"):
        row = data[phase]
        for kind in ("nodes", "pairs", "edges"):
            for state in ("attempted", "succeeded"):
                key = f"{kind}_{state}"
                row[key + "_ratio"] = ratio(row[key], row[kind + "_total"])
    count = len(guidance)
    ties = sum(g.tied_for_best > 1 for g in guidance)
    changes = sum(g.seeded_winner != g.gain_winner for g in guidance)
    data.update(
        path_success_rate=ratio(report.paths_succeeded, report.paths_attempted),
        mutation_yield=ratio(report.unique_representations, report.paths_attempted),
        costs_are_lower_bounds=any(not p.trace_complete for p in report.per_path),
        terminations=dict(Counter(p.termination for p in report.per_path)),
        guidance={
            "issued": count,
            "ties": ties,
            "tie_rate": ratio(ties, count),
            "changes": changes if enabled else 0,
            "change_rate": ratio(changes if enabled else 0, count),
            "counterfactual_changes": 0 if enabled else changes,
        },
    )
    return data


def summarize(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Fold a journal in durable order. Costs are charged on entry, never on intent."""
    cases: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter(
        dict.fromkeys(
            (
                "cases",
                "originals",
                "mutations",
                "completed",
                "device_executions",
                "co_evaluations",
                "ro_forward",
                "ro_backward",
                "vjp_calls",
                "co_attempts",
                "infra_errors",
                "integration_errors",
                "co_aborted",
                "ro_aborted",
                "reached_api",
                "preflight_exclusions",
                "api_rejections",
                "interrupted_materializations",
                "gradient_forwards",
                "gradient_timings",
                "co_completed",
                "valid",
            ),
            0,
        )
    )
    times: defaultdict[str, float] = defaultdict(float)
    co = Counter()
    ro = Counter()
    primary = []
    exclusions = Counter()
    invalid: defaultdict[str, set[str]] = defaultdict(set)
    pending = set()
    unresolved = set()
    interruptions = []
    for entry in events:
        event, key, data = entry["event"], entry["key"], entry["summary"]
        elapsed = entry.get("elapsed") or 0.0
        times["checkpoint"] += entry.get("checkpoint_seconds", 0.0)
        if event == "case_start":
            cases[key[1]] = {
                **data,
                "id": key[1],
                "cost": 0,
                "co_complete": False,
                "completed": False,
                "sources": [],
            }
            counts["cases"] += 1
            counts["originals" if data["original"] else "mutations"] += 1
        elif event == "case_end":
            cases[key[1]]["completed"] = data["completed"]
            counts["completed"] += int(data["completed"])
        elif event in ("mutation_infra_error", "mutation_sync_error"):
            counts["infra_errors"] += 1
        elif event == "materialization_end":
            counts["infra_errors"] += int(data.get("infra_error", False))
            times["materialization"] += elapsed
            counts["interrupted_materializations"] += int(data["interrupted"])
        elif event == "device_start":
            pending.add(tuple(key[:-1]))
        elif event == "device_entered":
            pending.discard(tuple(key[:-1]))
            unresolved.add(tuple(key[:-1]))
            counts["device_executions"] += 1
            counts[data["device"] + "_" + data["role"]] += 1
            if data["mode"] == "gradient":
                counts["gradient_forwards"] += 1
            if data["role"] == "co":
                cases[key[1]]["cost"] += 1
                counts["co_attempts"] += 1
        elif event == "device_target":
            counts["reached_api"] += 1
        elif event == "device_end":
            unresolved.discard(tuple(key[:-1]))
            if entry.get("elapsed") is not None:
                times[data["mode"] + "_forward"] += elapsed
                if data["mode"] == "gradient":
                    counts["gradient_timings"] += 1
            counts["infra_errors"] += int(data.get("infra_error", False))
            counts["integration_errors"] += int(data.get("integration_error", False))
            if data.get("infra_error") or data.get("integration_error"):
                role = data.get("role", key[2])
                if role == "co":
                    invalid[key[1]].add("co")
                elif role == "reference":
                    invalid[key[1]].update(("forward", "backward"))
                else:
                    invalid[key[1]].add("backward")
        elif event == "interrupted_call":
            interruptions.append({"key": key, **data})
        elif event == "vjp_entered":
            counts["vjp_calls"] += 1
            unresolved.add(tuple(key[:-1]))
        elif event == "vjp_end":
            unresolved.discard(tuple(key[:-1]))
            if entry.get("elapsed") is not None:
                times["vjp"] += elapsed
                counts["gradient_timings"] += 1
            if data.get("infra_error"):
                counts["infra_errors"] += 1
                invalid[key[1]].add("backward")
        elif event == "co_start":
            counts["co_evaluations"] += 1
        elif event == "co_end":
            c = cases[key[1]]
            c.update(co_complete=True, category=data["category"])
            co[data["category"]] += 1
            counts["co_completed"] += 1
            counts["valid"] += int(data["category"] != "invalid")
            if (
                data["category"] not in ("nominal", "invalid")
                and "co" not in invalid[key[1]]
            ):
                c["sources"].append("co")
        elif event in ("co_aborted", "ro_aborted"):
            counts[event] += 1
        elif event == "ro_end":
            c = cases[key[1]]
            times["comparison"] += elapsed
            for source in ("forward", "backward"):
                counts["ro_" + source] += 1
                ro[f"{data['device']}/{data['reference']}/{source}/{data[source]}"] += 1
                if data[source] == "mismatch" and source not in invalid[key[1]]:
                    c["sources"].append(source)
                elif data[source] == "skipped":
                    exclusions[source + "/" + data[source + "_reason"]] += 1
        elif event == "primary":
            primary.append(
                {
                    "corpus_id": key[1],
                    "device": key[2],
                    "primary": json.loads(key[3]),
                    "seconds": elapsed,
                    **data,
                }
            )
            times["exploration"] += elapsed
        elif event == "exclusion":
            counts[
                "api_rejections" if data["mutation"] else "preflight_exclusions"
            ] += 1
            exclusions[data["reason"]] += 1
        elif event in (
            "timeout",
            "crash",
            "infra_error",
            "external",
            "integration_error",
        ):
            counts[event] += 1
            interruptions.append(data)
    for key in pending:
        if key[2] == "co":
            cases[key[1]]["cost"] = None
    counts["incomplete"] = counts["cases"] - counts["completed"]
    counts["unknown_device_costs"] = len(pending)
    counts["interrupted_calls"] = len(unresolved)
    counts["suspects"] = sum(bool(c["sources"]) for c in cases.values())
    counts["generated"] = counts["mutations"] + counts["api_rejections"]
    nominal = {
        c["corpus_id"]
        for c in cases.values()
        if c["original"] and c.get("category") == "nominal"
    }
    counts["nominal_seeds_with_anomaly"] = len(
        {
            c["corpus_id"]
            for c in cases.values()
            if not c["original"] and c["sources"] and c["corpus_id"] in nominal
        }
    )
    return {
        "counts": dict(counts),
        "co": dict(co),
        "ro": dict(ro),
        "times": dict(times),
        "valid_rate": ratio(counts["valid"], counts["co_completed"]),
        "primaries": primary,
        "exclusions": dict(exclusions),
        "cases": list(cases.values()),
        "interruptions": interruptions,
    }


def _evidence(
    rows: Sequence[Mapping[str, Any]],
    item: str,
    verified: Mapping[tuple[str, str, str], list[tuple[str, bool]]],
    allowed: frozenset[str],
) -> dict[str, set[str]]:
    flags: dict[str, set[str]] = defaultdict(set)
    for case in rows:
        for source in allowed.intersection(case["sources"]):
            for bug, _ in verified.get((item, case["id"], source), []):
                flags[bug].add(source)
    return flags


def _union(into: dict[str, set[str]], other: Mapping[str, set[str]]) -> None:
    for bug, flags in other.items():
        into.setdefault(bug, set()).update(flags)


def _bugs(flags: Mapping[str, set[str]], historical: set[str]) -> dict[str, Any]:
    return {
        "unique_confirmed_bugs": len(flags),
        "historical": sorted(flags.keys() & historical),
        "backward_only": sorted(k for k, v in flags.items() if v == {"backward"}),
        "attribution": dict(Counter(attribution(v) for v in flags.values())),
        "sources": {k: sorted(v) for k, v in sorted(flags.items())},
    }


def _strategy_metrics(primaries: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    """Pool counts across primaries while preserving all per-primary coverage separately."""
    totals = {
        k: sum(p[k] for p in primaries)
        for k in (
            "paths_attempted",
            "paths_succeeded",
            "branches_used",
            "forward_calls",
            "valid_candidates",
            "duplicate_keys",
            "unique_representations",
            "unique_classes",
        )
    }
    diagnostics: dict[str, Any] = {
        k: sum(p["guidance"][k] for p in primaries)
        for k in ("issued", "ties", "changes", "counterfactual_changes")
    }
    diagnostics.update(
        tie_rate=ratio(diagnostics["ties"], diagnostics["issued"]),
        change_rate=ratio(diagnostics["changes"], diagnostics["issued"]),
        counterfactual_rate=ratio(
            diagnostics["counterfactual_changes"], diagnostics["issued"]
        ),
    )
    return {
        **totals,
        "primaries": len(primaries),
        "early_exhaustion": sum(
            p["paths_attempted"] < budget and not p.get("strategy_error")
            for p in primaries
        ),
        "strategy_failures": sum(bool(p.get("strategy_error")) for p in primaries),
        "costs_are_lower_bounds": any(p["costs_are_lower_bounds"] for p in primaries),
        "guidance": diagnostics,
        "path_success_rate": ratio(
            totals["paths_succeeded"], totals["paths_attempted"]
        ),
        "mutation_yield": ratio(
            totals["unique_representations"], totals["paths_attempted"]
        ),
    }


def _gradient_seconds(
    counts: Mapping[str, int], times: Mapping[str, float]
) -> float | None:
    """Only report a total when every observed gradient call has a duration."""
    calls = counts["gradient_forwards"] + counts["vjp_calls"]
    if not calls or counts["gradient_timings"] != calls:
        return None
    return times.get("gradient_forward", 0.0) + times.get("vjp", 0.0)


def _projection(group: str, counts: Counter[str]) -> dict[str, int]:
    if group == "mirage-wo-ro":
        return {
            "device_executions": counts["co_attempts"],
            **{
                k: counts[k]
                for k in (
                    "cases",
                    "originals",
                    "mutations",
                    "co_evaluations",
                    "co_aborted",
                    "co_completed",
                    "valid",
                )
            },
        }
    return {
        k: counts[k]
        for k in (
            "ro_forward",
            "ro_backward",
            "ro_aborted",
            "gradient_forwards",
            "vjp_calls",
        )
    }


def analyze(root: Path, confirmations: Path | None = None) -> dict[str, Any]:
    """Use reviewed, reproduced findings only, never promote mismatches automatically."""
    config = read_campaign(root)
    campaign = json.loads((root / "campaign.json").read_bytes())
    if campaign["stage"] in ("capacity", "storage", "pressure"):
        raise ValueError(
            f"{campaign['stage']} diagnostics are excluded from research counts. Use pilot-report"
        )
    verified: dict[tuple[str, str, str], list[tuple[str, bool]]] = defaultdict(list)
    historical: dict[str, set[str]] = defaultdict(set)
    if confirmations:
        for line in confirmations.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("confirmed") is not True
                or row.get("reproduced") is not True
                or row.get("replay_only")
            ):
                continue
            item, bug = row["item"], row["bug"]
            if row["source"] not in SOURCES or not bug:
                raise ValueError("invalid confirmation")
            historic = bool(row.get("historical"))
            verified[item, row["case_id"], row["source"]].append((bug, historic))
            if historic:
                historical[item.split("/")[0]].add(bug)
    binding = file_sha(root / "campaign.json")
    report: dict[str, Any] = {
        "campaign": config.name,
        **submission_times(root, binding),
        "pilot": config.pilot,
        "seed": config.seed,
        "releases": {},
        "corpus": campaign["corpus"],
        "unavailable": [],
        "items": {},
        "preparation_seconds": json.loads(config.corpus_index.read_bytes()).get(
            "seconds"
        ),
    }
    envs = {v: json.loads(p.read_bytes()) for v, p in config.environments.items()}
    report["environment_differences"] = {
        k: {v: envs[v].get(k) for v in VERSIONS}
        for k in (
            "build",
            "python_version",
            "numpy",
            "cuda",
            "driver",
            "gpu",
            "dependencies",
            "dependency_lock_sha256",
            "installed_packages",
            "mirage_files",
            "centaur_revision",
            "settings",
        )
        if envs[VERSIONS[0]].get(k) != envs[VERSIONS[1]].get(k)
    }
    starts = []
    ends = []
    apis = campaign["selected"]
    items = report["items"]
    for item, _ in manifest_rows(root):
        name = item.item_id()
        directory = root / "items" / name
        with FileJournal(directory, "analysis", readonly=True) as journal:
            journal.verify_binding(name, binding)
            done = journal.finalized()
            events = list(journal.events())
            if events:
                starts.append(events[0]["time"])
                ends.append(events[-1]["time"])
            summary = summarize(events)
        status = (
            json.loads((directory / "item.json").read_bytes())
            if done
            else {"status": "incomplete"}
        )
        if status["status"] != "completed":
            report["unavailable"].append(name)
        if status["status"] in ("unsupported", "poisoned", "integration_error"):
            for observed in summary["cases"]:
                observed["excluded_sources"] = observed["sources"]
                observed["sources"] = []
            summary["counts"]["suspects"] = 0
        # The finalized worker measurement includes log sync and HEAD publication.
        # An individual event can only record costs up to its own write.
        summary["times"].update(status.get("times", {}))
        seconds = status.get("elapsed")
        summary.update(
            status=status["status"],
            elapsed=seconds,
            throughput=ratio(summary["counts"]["completed"], seconds)
            if seconds
            else None,
        )
        items[name] = summary
    report["incomplete"] = bool(report["unavailable"])
    report["observed_span_seconds"] = max(ends) - min(starts) if starts else None
    report["estimate"] = campaign.get("estimate")
    for version in VERSIONS:
        groups: dict[str, Any] = {}
        for group in (*CONFIGURATIONS, *PROJECTIONS):
            flags: dict[str, set[str]] = {}
            counts: Counter[str] = Counter()
            classifications: Counter[str] = Counter()
            decisions: Counter[str] = Counter()
            primaries = []
            elapsed = 0.0
            wall_complete = True
            times: defaultdict[str, float] = defaultdict(float)
            original_group = "mirage" if group in PROJECTIONS else group
            for api in apis:
                name = f"{version}/{original_group}/{api}"
                entry = items[name]
                _union(
                    flags,
                    _evidence(
                        entry["cases"], name, verified, PROJECTIONS.get(group, SOURCES)
                    ),
                )
                counts.update(entry["counts"])
                classifications.update(entry["co"])
                decisions.update(entry["ro"])
                primaries.extend(entry["primaries"])
                if entry["elapsed"] is None:
                    wall_complete = False
                else:
                    elapsed += entry["elapsed"]
                for phase, seconds in entry["times"].items():
                    times[phase] += seconds
            stats = _bugs(flags, historical[version])
            if group in PROJECTIONS:
                stats.update(
                    projection_of="mirage",
                    additional_calls=0,
                    counts=_projection(group, counts),
                )
                if group == "mirage-wo-ro":
                    stats.update(
                        co=dict(classifications),
                        valid_rate=ratio(counts["valid"], counts["co_completed"]),
                    )
                else:
                    stats.update(ro=dict(decisions))
            else:
                stats.update(
                    counts=dict(counts),
                    co=dict(classifications),
                    ro=dict(decisions),
                    measured_item_seconds=elapsed if wall_complete else None,
                    valid_rate=ratio(counts["valid"], counts["co_completed"]),
                    times=dict(times),
                )
                if group != "centaur":
                    stats["search"] = _strategy_metrics(primaries, config.path_budget)
            groups[group] = stats
        budget = 0
        per_api: dict[str, Any] = {}
        matches: dict[str, set[str]] = {"centaur": set(), "mirage": set()}
        for api in apis:
            names = [f"{version}/{group}/{api}" for group in ("centaur", "mirage")]
            sides = [items[name]["cases"] for name in names]
            costs = [[(c["cost"], c["co_complete"]) for c in rows] for rows in sides]
            match = matched_prefix(costs[0], costs[1])
            if not match:
                per_api[api] = {
                    "budget": None,
                    "reason": "no common positive completed CO boundary",
                }
                continue
            budget += match[0]
            per_api[api] = {
                "budget": match[0],
                "centaur_prefix": match[1],
                "mirage_prefix": match[2],
            }
            for i, group in enumerate(("centaur", "mirage")):
                matches[group].update(
                    _evidence(
                        sides[i][: match[i + 1]], names[i], verified, frozenset({"co"})
                    )
                )
        report["releases"][version] = {
            "configurations": groups,
            "rq1": {
                "by_api": per_api,
                "matched_cost": budget,
                "bugs": {k: sorted(v) for k, v in matches.items()},
                "unique_confirmed_bugs": {k: len(v) for k, v in matches.items()},
                "excluded": [a for a, r in per_api.items() if r["budget"] is None],
            },
            "rq2_gradient_seconds": _gradient_seconds(
                groups["mirage"]["counts"], groups["mirage"]["times"]
            ),
        }
    return report
