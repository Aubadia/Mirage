"""Qualify same-node assistance without changing the original pilot histories."""

from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

from mirage.cluster import provenance
from mirage.cluster.campaign import VERSIONS, CampaignConfig, Item, read_campaign
from mirage.contracts import digest
from mirage.storage.journal import file_sha


def _handoff(
    cfg: CampaignConfig,
    window: dict[str, Any],
    items: dict[str, Any],
    allowed: frozenset[str],
) -> tuple[str, set[str]]:
    plan = cfg.tiers
    assert plan is not None
    log = window["assistance"]
    initial = log["initial"]
    helper = log["device"]
    drain = log["drained"]
    if (
        len(initial) != 4
        or len({d["gpu_uuid"] for d in initial}) != 4
        or len({d["step"] for d in [*initial, helper]}) != 5
        or helper["gpu_uuid"] not in {d["gpu_uuid"] for d in initial[1:]}
        or not drain <= helper["at"] <= window["ended"]
    ):
        raise ValueError("invalid physical GPU reuse")
    devices = {}
    for index, d in enumerate([*initial, helper]):
        large = index in (0, 4)
        host = (
            plan.large_host_gib
            if index == 0
            else plan.ordinary_host_gib * (3 if index == 4 else 1)
        )
        need = (
            plan.large_limit_gib + plan.large_headroom_gib
            if large
            else plan.ordinary_limit_gib * cfg.workers_per_gpu
            + plan.ordinary_headroom_gib
        )
        if (
            not d["step"]
            or not d["gpu_uuid"]
            or d["host_gib"] != host
            or d["cpus"] < cfg.workers_per_gpu + 1
            or not d["free_mib"] >= 1024 * need
            or index != 4
            and not window["started"] <= d["at"] <= drain
        ):
            raise ValueError("invalid step resources at ordinary drain")
        devices[d["step"]] = d
    assignments = {a["item"]: a["at"] for a in log["items"]}
    if len(assignments) != len(log["items"]):
        raise ValueError("duplicate assistant dispatch")
    main = []
    extra = []
    for iid, row in items.items():
        for idx, h in enumerate(row["history"]):
            if (h["job"], h["host"]) != (window["job"], window["host"]):
                continue
            d = devices[h["step"]]
            end = min(row["finished"], window["ended"])
            if h["gpu_uuid"] != d["gpu_uuid"] or not d["at"] <= h["started"] <= end:
                raise ValueError("worker outside its physical step")
            if d is helper:
                if (
                    idx
                    or h["tier"] != "large"
                    or Item.parse(iid).api not in allowed
                    or not helper["at"] <= assignments.pop(iid) <= h["started"]
                    or not 0
                    < row["resources"]["pss_peak_kib"]
                    <= helper["host_gib"] * 1024**2
                ):
                    raise ValueError("invalid assistant worker")
                extra.append((h["started"], end, iid))
            elif d is initial[0] and h["tier"] == "large":
                main.append((h["started"], end, iid))
            elif h["tier"] != "ordinary" or end > drain or d is initial[0]:
                raise ValueError("ordinary or designated work crossed the drain")
    if assignments:
        raise ValueError("assistant assignments lack worker history")
    for lane in (main, extra):
        lane.sort()
        if any(a[1] > b[0] for a, b in pairwise(lane)):
            raise ValueError("overlapping workers on one large device")
    versions = set()
    for start, end, name in extra:
        for left, right, iid in main:
            if max(start, left) < min(end, right):
                versions.update((name.split("/")[0], iid.split("/")[0]))
    return helper["step"], versions


def handoffs(
    cfg: CampaignConfig, stage: str, details: dict[str, Any]
) -> dict[tuple[str, str], str]:
    """Validate the optional fifth step. Return its identity per witnessed window."""
    if not cfg.tiers:
        return {}
    if stage == "pressure":
        allowed = cfg.tiers.assistance_candidates
    elif stage in ("four", "recovery") and cfg.pilot_evidence:
        proof = json.loads(cfg.pilot_evidence.read_bytes()).get("assistance", {})
        allowed = frozenset(proof.get("eligible", ()))
    else:
        allowed = frozenset()
    helpers = {}
    witnessed = set()
    for window in details["submissions"]:
        if "assistance" not in window:
            continue
        if not allowed:
            raise ValueError("unexpected assistance")
        step, versions = _handoff(cfg, window, details["items"], allowed)
        helpers[window["job"], window["host"]] = step
        witnessed.update(versions)
    if allowed and not witnessed:
        raise ValueError("missing concurrent assistance")
    if helpers:
        details["overlap_versions"] = sorted(witnessed)
    return helpers


_CONTROLLER_FILES = {
    "cli.py",
    "analysis.py",
    "cluster/admission.py",
    "cluster/assistance.py",
    "cluster/scheduler.py",
    "cluster/placement.py",
    "cluster/campaign.py",
    "cluster/pilot.py",
    "cluster/resources.py",
}


def _files(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): file_sha(p)
        for p in sorted(folder.rglob("*.py"))
        if "__pycache__" not in p.parts
    }


def _runtime(path: Path, files: Mapping[str, str]) -> dict[str, Any]:
    env = json.loads(path.read_bytes())
    source = digest(list(files.items())).hex()
    # Preserve the order of the actual preflight identity. The other fields
    # identify the launcher and compatibility results, checked separately.
    identity = {
        k: v
        for k, v in env.items()
        if k
        not in (
            "python",
            "centaur_root",
            "library_roots",
            "isolation_prefix",
            "preflight_memory_gib",
            "gpu_uuid",
            "fingerprint",
            "preflight",
            "availability",
        )
    }
    if (
        env.get("mirage_files") != source
        or env.get("fingerprint") != digest(identity).hex()
        or not isinstance(env.get("preflight"), dict)
        or env["preflight"].get("status") != "passed"
    ):
        raise ValueError("source inventory or preflight fingerprint mismatch")
    return env


def source_bridge(
    reference: CampaignConfig, current: CampaignConfig, before: Path, after: Path
) -> dict[str, Any]:
    """Authenticate both inventories and allow only the reviewed controller changes.

    Both preflight records must be available for each release. Return the new
    identities and both inventories, raising ValueError on an unrelated change.
    """
    old, new = _files(before), _files(after)
    changed = {p for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
    if (
        "cluster/scheduler.py" not in changed
        or not changed <= _CONTROLLER_FILES
        or not old.keys() <= new.keys()
        or new.keys() - old.keys() - {"cluster/assistance.py"}
    ):
        raise ValueError("unapproved scheduling source change")
    if (
        "analysis.py" in changed
        and (before / "analysis.py")
        .read_bytes()
        .replace(b'("capacity", "storage")', b'("capacity", "storage", "pressure")', 1)
        != (after / "analysis.py").read_bytes()
    ):
        raise ValueError("research analysis changed")
    identities = {}
    for v in VERSIONS:
        a = _runtime(reference.environments[v], old)
        b = _runtime(current.environments[v], new)
        allowed = {"fingerprint", "gpu_uuid", "mirage_files"}
        if a.keys() != b.keys() or any(a[k] != b[k] for k in a.keys() - allowed):
            raise ValueError("worker environment or compatibility result changed")
        identities[v] = b["fingerprint"]
    return {
        "reference_sources": str(before.resolve()),
        "sources": {"reference": old, "current": new},
        "environments": identities,
        "environment_records": {
            v: file_sha(p) for v, p in current.environments.items()
        },
    }


def qualification(
    report: Mapping[str, Any],
    pressure: Path,
    reference_sources: Path,
    *,
    pressure_sources: Path | None = None,
    current: CampaignConfig | None = None,
) -> dict[str, Any]:
    """Recompute the two-build evidence for assistance from sealed histories.

    No pressure observation enters research totals, the sweep or the time fit.
    Raise ValueError for incompatible proof or a missing concurrent witness.
    """
    from mirage.cluster.pilot import _identity, _measure

    reference = read_campaign(Path(report["node"]["root"]))
    measured = _measure(pressure, "pressure", report["headroom_gib"])
    cfg = measured.config
    plan = cfg.tiers
    data = measured.details
    if (pressure_sources is None) != (current is None):
        raise ValueError("incomplete pressure release")
    bridge = source_bridge(
        reference, cfg, reference_sources, pressure_sources or provenance.PACKAGE
    )
    if (
        not plan
        or reference.tiers != plan
        or {v: file_sha(p) for v, p in reference.environments.items()}
        != report["environment_records"]
        or any(
            value
            != (bridge if k in ("environments", "environment_records") else report)[k]
            for k, value in _identity(measured).items()
        )
        or measured.errors
        or data["censored_gaps"]
        or data["unsupported"]
        or cfg.workers_per_gpu != report["workers_per_gpu"]
        or set(data.get("overlap_versions", [])) != set(VERSIONS)
        or len(data["submissions"]) != 1
    ):
        raise ValueError(f"unverified concurrent pressure check: {measured.errors[:3]}")
    if pressure_sources is not None and current is not None:
        # Check both releases against the same original controls. In particular,
        # the measured scheduling and placement code must still be byte-identical.
        updated = source_bridge(
            reference, current, reference_sources, provenance.PACKAGE
        )
        during = bridge["sources"]["current"]
        after = updated["sources"]["current"]
        changed = {p for p in during if during[p] != after.get(p)}
        if (
            current.tiers != plan
            or during.keys() != after.keys()
            or not changed
            or not changed <= {"cluster/pilot.py", "cluster/assistance.py", "cli.py"}
        ):
            raise ValueError("unapproved change after pressure measurement")
        updated["pressure_release"] = {
            "root": str(pressure_sources.resolve()),
            "sources": during,
            "environments": bridge["environments"],
            "environment_records": bridge["environment_records"],
        }
        bridge = updated
    step = data["submissions"][0]["assistance"]
    eligible = []
    for api in sorted(plan.assistance_candidates):
        runs = [data["items"][f"{v}/centaur/{api}"] for v in VERSIONS]
        if all(
            row["both_calls"]
            and row["times"].get("checkpoint", 0) > 0
            and 5 * row["resources"]["pss_peak_kib"]
            <= 4 * 3 * plan.ordinary_host_gib * 1024**2
            for row in runs
        ):
            eligible.append(api)
    if not eligible:
        raise ValueError("no measured API qualified for assistance")
    return {
        **bridge,
        "pressure": data,
        "eligible": eligible,
        "helper_delay": step["device"]["at"] - step["drained"],
        "reference_campaign": report["node"]["campaign"],
        "reference_signature": report["node"]["signature"],
    }


def verify_assistance(
    config: CampaignConfig, report: Mapping[str, Any], *, preparing: bool
) -> None:
    """Check frozen local proof and re-read the original measurements on admission."""
    proof = report["assistance"]
    plan = config.tiers
    if (
        not plan
        or not isinstance(proof, dict)
        or not proof.get("eligible")
        or not any(
            Item.parse(i).api in proof["eligible"] for i in report["node"]["items"]
        )
        or not set(proof["eligible"]) <= plan.assistance_candidates
        or proof.get("reference_campaign") != report["node"]["campaign"]
        or proof.get("reference_signature") != report["node"]["signature"]
        or not proof.get("pressure", {}).get("campaign")
        or not report["storage"]["fits"]
    ):
        raise ValueError("missing or incompatible assistance evidence")
    for key, clocks in (
        ("ordinary_gaps", report),
        ("large_gaps", report.get("large_deadlines", {})),
    ):
        for phase, seconds in proof["pressure"].get(key, {}).items():
            if not clocks["observed_gaps"][phase] >= seconds:
                raise ValueError("pressure gap omitted from tier deadlines")
    if preparing:
        options: dict[str, Any] = {}
        if "pressure_release" in proof:
            options = {
                "pressure_sources": Path(proof["pressure_release"]["root"]),
                "current": config,
            }
        if proof != qualification(
            report,
            Path(proof["pressure"]["root"]),
            Path(proof["reference_sources"]),
            **options,
        ):
            raise ValueError("assistance evidence differs from measured histories")
    if not config.pilot:
        for stage in ("four", "recovery"):
            row = report[stage]
            if not row.get("overlap_versions"):
                raise ValueError("missing assisted validation")
            if preparing:
                root = Path(row["root"])
                from mirage.cluster.pilot import _measure

                # A matching research signature is expected even across distinct
                # stages. Reopen each immutable history under its own stage.
                sample = _measure(root, stage, report["headroom_gib"])
                run = sample.config
                if (
                    sample.errors
                    or sample.details != row
                    or sample.signature != proof["reference_signature"]
                    or not run.pilot_evidence
                    or file_sha(root / "campaign.json") != row["campaign"]
                    or json.loads(run.pilot_evidence.read_bytes()).get("assistance")
                    != proof
                ):
                    raise ValueError("unverified assisted campaign identity")
