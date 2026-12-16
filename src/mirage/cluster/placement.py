"""Pilot stratification, constrained cost fits and deterministic LPT simulation."""

from __future__ import annotations

import heapq
import itertools
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from mirage.contracts import seed_for

Profiles = Mapping[str, Sequence[Mapping[str, Any]]]
Row = tuple[int, int, float]
Fit = tuple[float, float, float]


def strata(profiles: Profiles, seed: int) -> list[list[str]]:
    """Tensor lists have priority. Split each group at the upper median count."""
    groups: list[list[str]] = [[] for _ in range(4)]
    for api, rows in profiles.items():
        num = max((r["primaries"] for r in rows), default=0)
        index = 0 if any(r["tensor_list"] for r in rows) else min(3, 1 + num)
        groups[index].append(api)
    halves = []
    for group in groups:
        group.sort(key=lambda a: (len(profiles[a]), a))
        split = (len(group) + 1) // 2
        for block in (group[:split], group[split:]):
            block.sort(key=lambda a: (seed_for(seed, "pilot-api", a), a))
            halves.append(block)
    return halves


def pilot_apis(profiles: Profiles, seed: int, *, sweep: bool = False) -> list[str]:
    """Up to four from each half, then fill shortages by hash order."""
    per = 1 if sweep else 4
    selected = [api for half in strata(profiles, seed) for api in half[:per]]
    rest = sorted(
        set(profiles) - set(selected), key=lambda a: (seed_for(seed, "pilot-api", a), a)
    )
    return (selected + rest)[: 8 * per]


def weights_count(baseline: bool, n: int, m: int, budget: int) -> int:
    return n if baseline else n + 2 * budget * m


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve a scaled system of at most three variables, rejecting rank loss."""
    n = len(rhs)
    rows = [[*line, y] for line, y in zip(matrix, rhs, strict=True)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(rows[j][i]))
        if abs(rows[pivot][i]) < 1e-10:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j in range(n):
            if i != j:
                rows[j] = [
                    v - rows[j][i] * u for v, u in zip(rows[j], rows[i], strict=True)
                ]
    return [r[-1] for r in rows]


def fit_cost(rows: Sequence[Row], *, baseline: bool) -> Fit | None:
    """Three-variable NNLS by enumerating active faces. Require an identifiable design."""
    dim = 2 if baseline else 3
    if len(rows) < dim or any(
        not math.isfinite(t) or min(n, m, t) < 0 for n, m, t in rows
    ):
        return None
    features = [(1.0, float(n), float(m)) for n, m, _ in rows]
    scales = [max(1.0, max(f[j] for f in features)) for j in range(dim)]
    scaled = [[a / scales[j] for j, a in enumerate(f[:dim])] for f in features]
    best = None
    residual = math.inf
    for active in range(dim, 0, -1):
        for cols in itertools.combinations(range(dim), active):
            matrix = [
                [math.fsum(x[i] * x[j] for x in scaled) for j in cols] for i in cols
            ]
            rhs = [
                math.fsum(x[i] * t for x, (_, _, t) in zip(scaled, rows, strict=True))
                for i in cols
            ]
            y = _solve(matrix, rhs)
            if y is None:
                if active == dim:
                    return None
                continue
            if min(y) < -1e-9:
                continue
            values = [0.0, 0.0, 0.0]
            for i, k in enumerate(cols):
                values[k] = max(0.0, y[i] / scales[k])
            g, a, b = values
            error = math.fsum((g + a * n + b * m - t) ** 2 for n, m, t in rows)
            if error < residual:
                residual = error
                best = (g, a, b)
    return best


def lpt(weights: Mapping[str, float], nodes: int) -> list[tuple[str, int]]:
    """Return ordered assignments with item ID and node index tie-breakers."""
    loads = [(0.0, i) for i in range(nodes)]
    order = []
    if nodes < 1 or any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("invalid LPT inputs")
    for item in sorted(weights, key=lambda i: (-weights[i], i)):
        load, node = heapq.heappop(loads)
        order.append((item, node))
        heapq.heappush(loads, (load + weights[item], node))
    return order


def tier_lpt(
    weights: Mapping[str, float], nodes: int, large_apis: AbstractSet[str]
) -> list[tuple[str, int]]:
    """Balance each tier independently, keeping its deterministic LPT order."""
    large = {}
    ordinary = {}
    for key, cost in weights.items():
        (large if key.rsplit("/", 1)[-1] in large_apis else ordinary)[key] = cost
    return lpt(large, nodes) + lpt(ordinary, nodes)


def simulate(
    queues: Sequence[Sequence[float]],
    slots: int,
    *,
    blocked: Sequence[float] | None = None,
    workers_per_gpu: int = 1,
) -> tuple[float, float | None]:
    """Use (finish time, slot index) as the priority, retaining idle nodes."""
    if slots < 1 or not queues:
        raise ValueError("positive slot and node counts required")
    totals = []
    for node, queue in enumerate(queues):
        free = [
            (blocked[node] if blocked and i < workers_per_gpu else 0.0, i)
            for i in range(slots)
        ]
        heapq.heapify(free)
        for seconds in queue:
            if seconds < 0 or not math.isfinite(seconds):
                raise ValueError("invalid measured time")
            when, i = heapq.heappop(free)
            heapq.heappush(free, (when + seconds, i))
        totals.append(max(free)[0])
    makespan = max(totals)
    mean = math.fsum(totals) / len(totals)
    return makespan, makespan / mean if mean else None


def simulate_assignment(
    weights: Mapping[str, float],
    durations: Mapping[str, float],
    nodes: int,
    slots: int,
    *,
    large_apis: AbstractSet[str] = frozenset(),
    workers_per_gpu: int = 1,
    assisted_apis: AbstractSet[str] = frozenset(),
    helper_delay: float = 0,
) -> dict[str, Any]:
    """Simulate the frozen FIFO queues, with optional assistance after drain."""
    if (
        helper_delay < 0
        or not math.isfinite(helper_delay)
        or not assisted_apis <= large_apis
        or assisted_apis
        and slots != workers_per_gpu * 4
    ):
        raise ValueError("invalid assistance estimate")
    if not 1 <= workers_per_gpu <= slots or slots % workers_per_gpu:
        raise ValueError("invalid GPU worker count")
    queues: list[list[float]] = [[] for _ in range(nodes)]
    blocked = [0.0] * nodes
    large_jobs: list[list[tuple[float, bool]]] = [[] for _ in range(nodes)]
    for name, node in tier_lpt(weights, nodes, large_apis):
        seconds = durations[name]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid measured time")
        if name.rsplit("/", 1)[-1] in large_apis:
            blocked[node] += seconds
            if assisted_apis:
                large_jobs[node].append(
                    (seconds, name.rsplit("/", 1)[-1] in assisted_apis)
                )
        else:
            queues[node].append(seconds)
    total_large = sum(blocked)
    for node, work in enumerate(large_jobs):
        if not work:
            continue
        drain, _ = simulate([queues[node]], slots - workers_per_gpu)
        if drain + helper_delay >= blocked[node]:
            continue
        # At this point ordinary work ends before the helper starts. Model
        # dispatch order separately from completion. The first step wins ties.
        main = last = 0.0
        helper = drain + helper_delay
        for duration, eligible in work:
            if eligible and max(last, helper) < max(last, main):
                last = max(last, helper)
                helper = last + duration
            else:
                last = max(last, main)
                main = last + duration
        blocked[node] = max(main, helper)
    makespan, imbalance = simulate(
        queues, slots, blocked=blocked, workers_per_gpu=workers_per_gpu
    )
    occupied = sum(durations.values()) + (workers_per_gpu - 1) * total_large
    return {
        "makespan": makespan,
        "imbalance": imbalance,
        "lower_bound": max(
            max(durations.values(), default=0),
            occupied / (nodes * slots),
            total_large / (nodes * (2 if assisted_apis else 1)),
        ),
    }


def _predict(fit: Fit, n: int, m: int) -> float:
    return fit[0] + n * fit[1] + m * fit[2]


def evaluate_placement(
    samples: Mapping[str, Mapping[str, Any]],
    profiles: Profiles,
    groups: Sequence[str],
    path_budget: int,
    slots: int,
    *,
    population: Mapping[str, Sequence[int]] | None = None,
    large_apis: AbstractSet[str] | None = None,
    workers_per_gpu: int = 1,
) -> dict[str, Any]:
    """LOO by API across builds. A failed fit selects B1 for the entire campaign."""
    if large_apis is not None:
        return _evaluate_tiers(
            samples,
            profiles,
            groups,
            path_budget,
            slots,
            population,
            large_apis,
            workers_per_gpu,
        )
    by_group: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    counts = population or {
        a: (len(cases), sum(row["primaries"] for row in cases))
        for a, cases in profiles.items()
    }
    actual = {}
    b1 = {}
    b2 = {}
    calibration = {}
    fits = {}
    residuals = {}
    outliers = {}
    errors = []
    sampled_apis: set[str] = set()
    for item, data in samples.items():
        group, api = item.rsplit("/", 1)
        if group not in groups or api not in profiles:
            errors.append(f"unknown sample {item}")
            continue
        sampled_apis.add(api)
        if not data.get("completed") or data.get("seconds") is None:
            errors.append(f"incomplete sample {item}")
            continue
        by_group[group][api] = data
        actual[item] = data["seconds"]
        b1[item] = weights_count(
            group.endswith("/centaur"), data["n"], data["m"], path_budget
        )
    for group in groups:
        observations = by_group[group]
        if not sampled_apis or observations.keys() != sampled_apis:
            calibration[group] = None
            errors.append(f"incomplete matrix for {group}")
            continue

        baseline = group.endswith("/centaur")
        denominator = sum(b1[f"{group}/{api}"] for api in observations)
        calibration[group] = (
            sum(r["seconds"] for r in observations.values()) / denominator
            if denominator
            else None
        )

        def train(
            omit: str | None,
            obs: Mapping[str, Mapping[str, Any]] = observations,
            control: bool = baseline,
        ) -> Fit | None:
            rows = []
            for name, info in sorted(obs.items()):
                if name == omit:
                    continue
                rows.append((info["n"], info["m"], info["seconds"]))
                if info["n"] > 10:
                    if not info.get("prefix"):
                        return None
                    rows.append(tuple(info["prefix"]))
            return fit_cost(rows, baseline=control)

        full = train(None)
        if full is None:
            errors.append(f"insufficient timing variation or prefix data for {group}")
            continue
        fits[group] = full
        for api, data in sorted(observations.items()):
            fit = train(api)
            item = f"{group}/{api}"
            if fit is None:
                errors.append(f"unidentified held-out fit for {item}")
                continue
            b2[item] = _predict(fit, data["n"], data["m"])
            residuals[item] = actual[item] - _predict(full, data["n"], data["m"])
        ns = [v["n"] for v in observations.values()]
        ms = [v["m"] for v in observations.values()]
        outliers[group] = [
            a
            for a, (n, m) in counts.items()
            if not (min(ns) <= n <= max(ns) and min(ms) <= m <= max(ms))
        ]
    first = simulate_assignment(b1, actual, 4, slots)
    second = simulate_assignment(b2, actual, 4, slots) if not errors else None
    use_model = (
        second is not None
        and second["makespan"] < first["makespan"]
        and first["imbalance"] is not None
        and second["imbalance"] is not None
        and second["imbalance"] <= first["imbalance"]
    )
    return {
        "placement": "B2" if use_model else "B1",
        "coefficients": fits,
        "b1_seconds_per_weight": calibration,
        "training": samples,
        "residuals": residuals,
        "outside_sample": outliers,
        "errors": errors,
        "held_out": {"B1": first, "B2": second, "predictions": b2},
    }


def _evaluate_tiers(
    samples: Mapping[str, Mapping[str, Any]],
    profiles: Profiles,
    groups: Sequence[str],
    path_budget: int,
    slots: int,
    population: Mapping[str, Sequence[int]] | None,
    large_apis: AbstractSet[str],
    workers_per_gpu: int,
) -> dict[str, Any]:
    """Fit by tier, but make exactly one placement choice on the joint held-out run."""
    fits = {}
    errors = []
    actual = {}
    b1 = {}
    b2 = {}
    for kind in ("large", "ordinary"):
        names = {a for a in profiles if (a in large_apis) == (kind == "large")}
        observations = {
            i: s
            for i, s in samples.items()
            if (i.rsplit("/", 1)[1] in large_apis) == (kind == "large")
        }
        fit = evaluate_placement(
            observations,
            {a: profiles[a] for a in names},
            groups,
            path_budget,
            1 if kind == "large" else slots,
            population={
                a: counts
                for a, counts in population.items()
                if (a in large_apis) == (kind == "large")
            }
            if population
            else None,
        )
        fits[kind] = fit
        errors.extend(f"{kind}: {e}" for e in fit["errors"])
        b2.update(fit["held_out"]["predictions"])
        for item, s in observations.items():
            if s.get("completed") and s.get("seconds") is not None:
                actual[item] = s["seconds"]
                b1[item] = weights_count(
                    item.split("/")[1] == "centaur", s["n"], s["m"], path_budget
                )

    def predict(weights: Mapping[str, float]) -> dict[str, Any]:
        return simulate_assignment(
            weights,
            actual,
            4,
            slots,
            large_apis=large_apis,
            workers_per_gpu=workers_per_gpu,
        )

    first = predict(b1)
    second = predict(b2) if not errors else None
    use_model = (
        second is not None
        and second["makespan"] < first["makespan"]
        and second["imbalance"] is not None
        and first["imbalance"] is not None
        and second["imbalance"] <= first["imbalance"]
    )
    return {
        "placement": "B2" if use_model else "B1",
        "tiers": fits,
        "errors": errors,
        "held_out": {"B1": first, "B2": second, "predictions": b2},
    }
