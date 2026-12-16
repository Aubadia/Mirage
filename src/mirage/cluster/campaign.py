"""Campaign preparation and immutable manifests. Safe to import without PyTorch."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast, get_args

from mirage.centaur import CENTAUR_REVISION
from mirage.centaur.corpus import artifact, read_apis, validate_api
from mirage.cluster.placement import (
    pilot_apis,
    simulate_assignment,
    strata,
    tier_lpt,
    weights_count,
)
from mirage.cluster.provenance import verify_sources
from mirage.cluster.resources import GIB, TIERS, TierPlan, storage_check, writer_peak
from mirage.contracts import TORCH_VERSIONS as VERSIONS
from mirage.contracts import MutationConfig, TorchVersion, canonical, digest, seed_for
from mirage.mutation.policy import SearchPolicy, positive, validate_config
from mirage.storage.journal import atomic_json, atomic_write, file_sha, sync_dir
from mirage.storage.wire import sha

ProgressPhase = Literal[
    "materialization",
    "mutation",
    "original_execution",
    "gradient_execution",
    "comparison",
    "checkpoint",
]
PHASES: tuple[ProgressPhase, ...] = get_args(ProgressPhase)
CAMPAIGN_SCHEMA = "mirage-campaign-v1"
PILOT_STAGES = (
    "capacity",
    "pressure",
    "functional",
    "sweep",
    "node",
    "storage",
    "four",
    "recovery",
)
MEASURED_SETTINGS = (
    "workers_per_gpu",
    "gpu_memory_gib",
    "threads_per_worker",
    "placement",
    "heartbeat_interval_seconds",
    "heartbeat_timeout_seconds",
    "progress_timeout_seconds",
)
EXCLUSIONS = tuple(
    "torch." + name
    for name in (
        "manual_seed",
        "set_default_device",
        "set_default_dtype",
        "set_default_tensor_type",
        "set_flush_denormal",
        "set_grad_enabled",
        "set_num_threads",
    )
)
CONFIGURATIONS = {
    "centaur": None,
    "mirage-random": MutationConfig(strategy="random", guided=False),
    "mirage-greedy": MutationConfig(strategy="greedy"),
    "mirage-bandit-1": MutationConfig(suffix_depth=1),
    "mirage-bandit-2": MutationConfig(suffix_depth=2),
    "mirage-bandit-full": MutationConfig(suffix_depth="full"),
    "mirage-wo-coverage": MutationConfig(coverage_guidance=False),
    "mirage": MutationConfig(),
}
GROUPS = tuple(f"{version}/{name}" for version in VERSIONS for name in CONFIGURATIONS)


@dataclass(frozen=True)
class CampaignConfig:
    """Resolved files and resource limits. Copy user mappings before freezing."""

    name: str
    api_list: Path
    excluded_apis: tuple[str, ...]
    corpus_index: Path
    search_policy: Path
    environments: Mapping[TorchVersion, Path]
    nodes: int
    gpus_per_node: int
    workers_per_gpu: int
    gpu_memory_gib: float
    heartbeat_interval_seconds: float
    heartbeat_timeout_seconds: float
    progress_timeout_seconds: Mapping[ProgressPhase, float]
    placement: Literal["B1", "B2"]
    output_root: Path
    pilot_evidence: Path | None = None
    versions: tuple[TorchVersion, ...] = VERSIONS
    seed: int = 42
    sampling_seed: int = 0
    pilot: bool = False
    max_cases_per_api: int | None = None
    max_length: int = 5
    path_budget: int = 256
    parameter_budget: int = 32
    paths_per_target: int | None = None
    threads_per_worker: int = 1
    max_restarts: int = 10
    tiers: TierPlan | None = None

    def __post_init__(self) -> None:
        if isinstance(self.tiers, Mapping):
            object.__setattr__(self, "tiers", TierPlan.resolve(self.tiers))
        if self.tiers is not None and not isinstance(self.tiers, TierPlan):
            raise ValueError("invalid tier settings")
        for name in ("environments", "progress_timeout_seconds"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "versions", tuple(self.versions))
        object.__setattr__(self, "excluded_apis", tuple(self.excluded_apis))

    @property
    def root(self) -> Path:
        return self.output_root / self.name

    def for_api(self, api: str) -> CampaignConfig:
        """Return the frozen per-process policy without changing item or RNG identity."""
        plan = self.tiers
        if plan is None or plan.kind(api) == "ordinary":
            return self
        deadlines = {}
        if self.pilot_evidence:
            measured = _read(self.pilot_evidence)["large_deadlines"]
            deadlines = {
                key: measured[key]
                for key in ("progress_timeout_seconds", "heartbeat_timeout_seconds")
            }
        return replace(
            self,
            workers_per_gpu=plan.large_workers,
            gpu_memory_gib=plan.large_limit_gib,
            **deadlines,
        )

    def headroom(self, api: str, default: float = 2.0) -> float:
        """Use the premeasured margin corresponding to the effective worker policy."""
        if self.tiers:
            return (
                self.tiers.large_headroom_gib
                if self.tiers.kind(api) == "large"
                else self.tiers.ordinary_headroom_gib
            )
        return (
            _read(self.pilot_evidence)["headroom_gib"]
            if self.pilot_evidence
            else default
        )

    def mutation_config(self, name: str) -> MutationConfig:
        base = CONFIGURATIONS[name]
        if base is None:
            # D3 gives the baseline the shared limits. Its Engine remains unused.
            base = MutationConfig()
        result = replace(
            base,
            seed=self.seed,
            max_length=self.max_length,
            path_budget=self.path_budget,
            parameter_budget=self.parameter_budget,
            paths_per_target=self.paths_per_target if name == "mirage-greedy" else None,
        )
        validate_config(result)
        return result

    def as_dict(self) -> dict[str, Any]:
        result = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, TierPlan):
                value = asdict(value)
            if isinstance(value, Mapping):
                value = {
                    k: str(v) if isinstance(v, Path) else v for k, v in value.items()
                }
            result[f.name] = str(value) if isinstance(value, Path) else value
        return result

    @classmethod
    def resolve(cls, options: Mapping[str, Any], base: Path) -> CampaignConfig:
        """Resolve user-supplied files relative to the configuration, never the process cwd."""
        data = dict(options)
        data.setdefault("excluded_apis", EXCLUSIONS)
        for field in (
            "api_list",
            "corpus_index",
            "search_policy",
            "output_root",
            "pilot_evidence",
        ):
            if data.get(field) is not None:
                data[field] = (base / Path(data[field]).expanduser()).resolve()
        data["environments"] = {
            k: (base / Path(v).expanduser()).resolve()
            for k, v in data["environments"].items()
        }
        return cls(**data)


@dataclass(frozen=True)
class Item:
    torch_version: TorchVersion
    configuration: str
    api: str

    def item_id(self) -> str:
        validate_api(self.api)
        if (
            self.torch_version not in VERSIONS
            or self.configuration not in CONFIGURATIONS
        ):
            raise ValueError("invalid worker build or configuration")
        return f"{self.torch_version}/{self.configuration}/{self.api}"

    @classmethod
    def parse(cls, value: str) -> Item:
        version, config, api = value.split("/")
        item = cls(cast(TorchVersion, version), config, api)
        item.item_id()
        return item


def select_cases(api: str, corpus_size: int, config: CampaignConfig) -> list[int]:
    """Sample pilot source indices by rank, then restore original input order."""
    cap = config.max_cases_per_api
    if (
        type(corpus_size) is not int
        or corpus_size < 0
        or cap is not None
        and (not positive(cap) or not config.pilot)
    ):
        raise ValueError("invalid corpus size or case cap")
    indices = list(range(corpus_size))
    if cap is None or cap >= corpus_size:
        return indices
    indices.sort(key=lambda i: (seed_for(config.sampling_seed, api, i), i))
    return sorted(indices[:cap])


def _validate(config: CampaignConfig, stage: str | None = None) -> None:
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", config.name)
        or not config.output_root.is_absolute()
    ):
        raise ValueError("expected path-safe name and absolute shared output root")
    if (
        config.versions != VERSIONS
        or set(config.environments) != set(VERSIONS)
        or config.placement not in ("B1", "B2")
    ):
        raise ValueError("two pinned builds and B1 or B2 required")
    if not all(
        positive(v)
        for v in (
            config.nodes,
            config.gpus_per_node,
            config.workers_per_gpu,
            config.threads_per_worker,
        )
    ):
        raise ValueError("invalid concurrency or CPU count")
    if (
        type(config.max_restarts) is not int
        or config.max_restarts < 0
        or type(config.sampling_seed) is not int
    ):
        raise ValueError("invalid restart cap or sampling seed")
    if (
        set(config.progress_timeout_seconds) != set(PHASES)
        or config.heartbeat_interval_seconds >= config.heartbeat_timeout_seconds
    ):
        raise ValueError("missing phase deadlines or invalid heartbeat")
    if not all(
        type(v) in (float, int) and math.isfinite(v) and v > 0
        for v in (
            config.gpu_memory_gib,
            config.heartbeat_interval_seconds,
            config.heartbeat_timeout_seconds,
            *config.progress_timeout_seconds.values(),
        )
    ):
        raise ValueError("positive finite limits required")
    if not config.pilot and (
        config.pilot_evidence is None
        or config.seed != 42
        or (
            config.max_length,
            config.path_budget,
            config.parameter_budget,
            config.threads_per_worker,
        )
        != (5, 256, 32, 1)
    ):
        raise ValueError(
            "formal runs require pilot evidence and the milestone settings"
        )
    if (
        type(config.pilot) is not bool
        or config.placement == "B2"
        and not config.pilot_evidence
    ):
        raise ValueError("B2 requires validated pilot weights")
    if config.tiers and (
        config.sampling_seed != 0
        or config.pilot
        and config.max_cases_per_api != (None if stage == "storage" else 2)
        or config.gpu_memory_gib != config.tiers.ordinary_limit_gib
        or config.workers_per_gpu not in (1, 2, 4, 8)
        or config.threads_per_worker != 1
        or config.heartbeat_interval_seconds != 5
        or not config.pilot
        and (config.nodes, config.gpus_per_node) != (4, 4)
    ):
        raise ValueError("invalid tiered execution settings")
    select_cases("", 0, config)
    for name in CONFIGURATIONS:
        config.mutation_config(name)


def _read(path: Path, payload: bytes | None = None) -> dict[str, Any]:
    data = json.loads(path.read_bytes() if payload is None else payload)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")  # noqa: TRY004 - invalid configuration
    return data


def measured_settings(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a complete resource decision or reject incomplete pilot evidence."""
    keys = MEASURED_SETTINGS
    # The sweep establishes W on one GPU. The node stage establishes G.
    if "node" in evidence or "gpus_per_node" in evidence:
        keys += ("gpus_per_node",)
    room = evidence.get("headroom_gib")
    if (
        not isinstance(room, (int, float))
        or isinstance(room, bool)
        or not math.isfinite(room)
        or room <= 0
    ):
        raise ValueError("missing or invalid pilot evidence for memory headroom")
    for key in keys:
        if key not in evidence:
            raise ValueError(f"missing pilot evidence for {key}")
    return {key: evidence[key] for key in keys}


@dataclass(frozen=True)
class _Inputs:
    profiles: dict[str, Any]
    evidence: dict[str, Any]
    policy: SearchPolicy
    index: dict[str, Any]
    environments: dict[TorchVersion, bytes]
    pilot_record: bytes | None


def _selection(
    config: CampaignConfig, profiles: Mapping[str, Any], stage: str | None = None
) -> tuple[dict[str, list[int]], dict[str, list[str]]]:
    """Bind each API to its ordered source indices and immutable corpus IDs."""
    selected = (
        config.tiers.capacity_indices()
        if config.tiers and stage == "capacity"
        else config.tiers.pressure_indices()
        if config.tiers and stage == "pressure"
        else {
            api: select_cases(api, len(rows), config) for api, rows in profiles.items()
        }
    )
    if selected.keys() != profiles.keys():
        raise ValueError("incompatible selected population")
    return selected, {
        api: [profiles[api][i]["id"] for i in indices]
        for api, indices in selected.items()
    }


def _profiles(
    config: CampaignConfig,
    names: list[str],
    index: Mapping[str, Any],
    *,
    preparing: bool,
) -> dict[str, Any]:
    """Check row metadata everywhere and actual files when preparing the campaign."""
    table = index["apis"]
    if preparing and "identity" in index and index["identity"] != digest(table).hex():
        raise ValueError("corpus index metadata checksum mismatch")
    if not config.pilot and set(names) != set(table).difference(config.excluded_apis):
        raise ValueError("formal API list must cover the included corpus")
    if config.tiers:
        config.tiers.verify(table, complete=preparing or not config.pilot)
        if set(names) != set(table):
            raise ValueError("tier population must cover every included API")
    profiles = {}
    for api in names:
        if api not in table:
            raise ValueError(f"missing corpus for {api}")
        rows = profiles[api] = table[api]
        ids = set()
        for i, row in enumerate(rows):
            if (
                type(row["index"]) is not int
                or row["index"] != i
                or not isinstance(row["id"], str)
                or not row["id"]
                or row["id"] in ids
                or type(row["primaries"]) is not int
                or row["primaries"] < 0
            ):
                raise ValueError(f"invalid source order or metadata for {api}")
            ids.add(row["id"])
            if preparing:
                artifact(config.corpus_index, row)
    return profiles


def _environments(
    config: CampaignConfig,
    names: list[str],
    index: Mapping[str, Any],
    *,
    preparing: bool,
) -> tuple[dict[TorchVersion, bytes], dict[TorchVersion, dict[str, Any]]]:
    """Match both worker records. Only a new campaign must use this checkout."""
    # Publish exactly the bytes that passed validation, even if a setup
    # file changes between manifest planning and copying the frozen inputs.
    records = {v: config.environments[v].read_bytes() for v in VERSIONS}
    envs = {v: _read(config.environments[v], records[v]) for v in VERSIONS}
    for v, env in envs.items():
        if (
            env.get("version") != v
            or env.get("build", "").split("+")[0] != v
            or not env.get("fingerprint")
            or not env.get("python")
        ):
            raise ValueError(f"mismatched environment for {v}")
    for field in (
        "gpu",
        "driver",
        "bytes",
        "capability",
        "centaur_revision",
        "centaur_files",
        "mirage_files",
    ):
        if envs[VERSIONS[0]].get(field) != envs[VERSIONS[1]].get(field):
            raise ValueError(f"unmatched worker environments: {field}")
    for field in ("fixture_sha256", "tolerances"):
        left, right = (envs[v].get("preflight", {}).get(field) for v in VERSIONS)
        if left != right:
            raise ValueError(f"mismatched compatibility inputs: {field}")
    # An externally supplied pair can agree with each other on the wrong pin.
    pinned = "centaur" in index or any("centaur_revision" in e for e in envs.values())
    if pinned and (
        index.get("centaur") != CENTAUR_REVISION
        or any(e.get("centaur_revision") != CENTAUR_REVISION for e in envs.values())
    ):
        raise ValueError("expected the pinned Centaur corpus and workers")
    if preparing:
        verify_sources(envs.values())
    if pinned or not config.pilot:
        for v, env in envs.items():
            if env.get("preflight", {}).get("status") != "passed":
                raise ValueError(f"requires compatible preflight evidence for {v}")
            if any(
                type(env.get("availability", {}).get(api)) is not bool for api in names
            ):
                raise ValueError(f"API availability was not verified for {v}")
    if len({e["fingerprint"] for e in envs.values()}) != len(VERSIONS):
        raise ValueError("environment fingerprints must differ")
    return records, envs


def _storage_target(plan: TierPlan, evidence: Mapping[str, Any]) -> str:
    """Choose the peak API from a failing, unrefined one-node report only."""
    data = evidence.get("storage", {})
    if (
        not evidence.get("node")
        or "storage" not in evidence.get("missing_checks", ())
        or data.get("fits") is not False
        or "supplement" in data
    ):
        raise ValueError("storage pilot requires the failed one-node projection")
    ordinary = data["measurements"]["ordinary"]
    api = Item.parse(ordinary["peak_item"]).api
    writers = ordinary["writers"]
    group = {f"{name}/{api}" for name in GROUPS}
    if plan.kind(api) != "ordinary" or not group <= writers.keys():
        raise ValueError("missing ordinary matrix for storage pilot")
    # A full measurement cannot make the sample's actual footprint disappear.
    # Refuse a diagnostic if even that floor still cannot resolve the failure.
    _, floor = writer_peak(writers, {i: writers[i]["measured"] for i in group})
    if not storage_check(
        plan,
        data["free_bytes"],
        ordinary_peak=floor,
        large_peak=data["large_peak"],
        retained=data["retained"],
        workers=evidence["workers_per_gpu"],
    )["fits"]:
        raise ValueError("single-API storage diagnostic cannot cover the shortfall")
    return api


def _check_storage(plan: TierPlan, evidence: Mapping[str, Any]) -> None:
    """Derive the writer maximum and the whole admission budget from item evidence."""
    data = evidence["storage"]
    measurements = data.get("measurements", {})
    if set(measurements) != set(TIERS) or not evidence.get("node"):
        raise ValueError("incomplete storage measurements")
    ordinary = measurements["ordinary"]
    writers = ordinary.get("writers", {})
    expected = {
        i
        for i in evidence["node"]["items"]
        if plan.kind(Item.parse(i).api) == "ordinary"
    }
    if not writers or set(writers) != expected:
        raise ValueError("storage estimates differ from measured ordinary items")
    sizes = {}
    if "supplement" in data:
        proof = data["supplement"]
        initial, peak = writer_peak(writers)
        api = Item.parse(initial).api
        if (
            not isinstance(proof, dict)
            or proof.get("api") != api
            or proof.get("node_campaign") != evidence["node"]["campaign"]
            or proof.get("initial_peak") != peak
            or proof.get("initial_item") != initial
            or proof.get("campaign") == proof.get("node_campaign")
            or set(proof.get("items", {})) != {f"{name}/{api}" for name in GROUPS}
            or not proof.get("signature")
            or not proof.get("model_sha256")
            or not proof.get("campaign")
            or not proof.get("root")
            or not positive(proof.get("originals"))
        ):
            raise ValueError("invalid full-input storage evidence")
        for iid, item in proof["items"].items():
            if not item.get("done") or item.get("originals") != proof["originals"]:
                raise ValueError("invalid storage item evidence")
            sizes[iid] = item.get("bytes")
    item_id, size = writer_peak(writers, sizes)
    if (
        ordinary.get("peak_item") != item_id
        or ordinary.get("projected_peak") != size
        or any(
            measurements[k].get("projected_peak") != data.get(k + "_peak")
            for k in TIERS
        )
        or sum(measurements[k].get("retained", 0) for k in TIERS)
        != data.get("retained")
    ):
        raise ValueError("inconsistent storage projection")
    check = storage_check(
        plan,
        data["free_bytes"],
        ordinary_peak=size,
        large_peak=data["large_peak"],
        retained=data["retained"],
        workers=evidence["workers_per_gpu"],
        assisted="assistance" in evidence,
    )
    if any(data.get(k) != v for k, v in check.items()):
        raise ValueError("storage evidence mismatch")


def _tier_evidence(config: CampaignConfig, evidence: Mapping[str, Any]) -> None:
    """Prevent admission with an unverified policy, incomplete replay or missing capacity."""
    plan = config.tiers
    if evidence.get("tier_digest") != (plan.fingerprint() if plan else None):
        raise ValueError("pilot resource tier mismatch")
    if not plan:
        if any(
            k in evidence
            for k in (
                "tier_digest",
                "capacity",
                "large_deadlines",
                "tiers",
                "storage",
                "assistance",
            )
        ):
            raise ValueError("cannot remove a pilot tier plan")
        return
    for stage in ("functional", "capacity", "node", "four", "recovery"):
        if (
            config.pilot
            and stage not in evidence
            and stage in ("node", "four", "recovery")
        ):
            continue
        section = evidence.get(stage, {})
        if (
            not all(section.get(key) for key in ("items", "submissions", "campaign"))
            or section.get("errors") != []
        ):
            raise ValueError(f"incomplete {stage} measurement")
        if any(
            s.get("campaign") != section["campaign"] for s in section["submissions"]
        ):
            raise ValueError(f"unbound {stage} submission")
    cap = evidence.get("capacity", {})
    required = cap.get("required_replays", [])
    receipts = cap.get("replay_sha256", {})
    count = len(VERSIONS) * (1 + sum(map(len, plan.capacity_indices().values())))
    if (
        len(required) != count
        or len(receipts) != count
        or cap.get("replays") != count
        or len({(r.get("item"), r.get("case_id")) for r in required}) != count
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in receipts.values())
        or {Item.parse(r["item"]).torch_version for r in required if r.get("ro")}
        != set(VERSIONS)
    ):
        raise ValueError("incomplete replay measurements")
    sweeps = evidence.get("sweeps", {})
    scores = evidence.get("concurrency", {})
    if (
        not sweeps
        or "1" not in scores
        or not scores["1"][0]
        or set(scores) != set(sweeps)
    ):
        raise ValueError("incomplete control evidence")
    eligible = []
    for w, score in scores.items():
        point = sweeps[w]
        if (
            not point.get("items")
            or not point.get("campaign")
            or not point.get("submissions")
        ):
            raise ValueError("missing sweep history")
        if score[0]:
            if (
                point.get("errors") != []
                or point.get("signature") != sweeps["1"].get("signature")
                or not math.isfinite(score[1])
                or score[1] <= 0
                or point["elapsed"] <= 0
                or score[1] != point["completed_cases"] / point["elapsed"]
            ):
                raise ValueError("unverified eligible sweep")
            eligible.append((score[1], -int(w)))
    if not eligible or -max(eligible)[1] != config.workers_per_gpu:
        raise ValueError("worker count differs from measured winner")
    if (
        not evidence.get("functional")
        or evidence["functional"].get("errors") != []
        or not evidence["functional"].get("signature")
        or evidence["functional"]["signature"] != sweeps["1"].get("signature")
    ):
        raise ValueError("unverified functional control")
    deadlines = evidence.get("large_deadlines", {})
    if (
        not cap.get("verified")
        or cap.get("errors") != []
        or not cap.get("campaign")
        or evidence.get("headroom_gib") != plan.ordinary_headroom_gib
        or cap.get("headroom_gib") != plan.large_headroom_gib
        or evidence.get("max_cases_per_api") != 2
        or evidence.get("sampling_seed") != 0
        or not evidence.get("functional")
        or not evidence.get("sweeps")
        or set(evidence.get("missing_checks", []))
        - {"node", "four", "recovery", "storage"}
    ):
        raise ValueError("unverified controls or capacity evidence")
    for record in (evidence, deadlines):
        gaps = record.get("observed_gaps", {})
        if (
            set(gaps) != {*PHASES, "heartbeat"}
            or any(
                type(x) not in (int, float) or not math.isfinite(x) or x < 0
                for x in gaps.values()
            )
            or record.get("heartbeat_timeout_seconds") != max(60, 3 * gaps["heartbeat"])
            or record.get("progress_timeout_seconds")
            != {p: max(600, 3 * gaps[p]) for p in PHASES}
        ):
            raise ValueError("missing or incompatible per-tier timeouts")
    if "storage" in evidence:
        _check_storage(plan, evidence)
    if config.pilot:
        return
    if any(
        not evidence.get(stage, {}).get("transitions")
        or evidence[stage].get("errors") != []
        or not evidence[stage].get("signature")
        or evidence[stage]["signature"] != evidence["node"]["signature"]
        for stage in ("node", "four", "recovery")
    ):
        raise ValueError("missing or divergent mixed-stage evidence")
    if not evidence.get("storage", {}).get("fits") or {
        plan.kind(Item.parse(i).api)
        for i in evidence.get("recovery", {}).get("cross_node", [])
    } != set(TIERS):
        raise ValueError("unverified tiered recovery or physical space")


def _validate_resources(
    config: CampaignConfig,
    stage: str | None,
    evidence: Mapping[str, Any],
    envs: Mapping[TorchVersion, dict[str, Any]],
) -> None:
    """Validate a measured decision at its pilot stage or for formal admission."""
    _tier_evidence(config, evidence)
    if config.tiers:
        cpus = evidence.get("available_cpus") or 10
        total = min(env["bytes"] / GIB for env in envs.values())
        feasible = {
            str(w)
            for w in (1, 2, 4, 8)
            if w + 1 <= cpus
            and w * config.gpu_memory_gib + config.tiers.ordinary_headroom_gib <= total
        }
        if not feasible <= evidence["sweeps"].keys():
            raise ValueError("missing feasible concurrency point")
    measured = measured_settings(evidence)
    try:
        _validate(replace(config, **measured), stage)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid measured pilot evidence") from exc
    if stage in ("four", "recovery") and (
        not isinstance(evidence.get("node"), dict)
        or config.gpus_per_node != measured.get("gpus_per_node")
    ):
        raise ValueError("requires matching one-node pilot evidence")
    if stage == "storage" and any(
        getattr(config, key) != evidence.get(key)
        for key in (
            *MEASURED_SETTINGS,
            "seed",
            "path_budget",
            "parameter_budget",
            "paths_per_target",
            "max_length",
        )
    ):
        raise ValueError("storage pilot differs from the measured policy")
    if stage in ("node", "four", "recovery") and (
        config.workers_per_gpu != measured["workers_per_gpu"]
    ):
        raise ValueError("worker count differs from pilot evidence")
    if config.pilot:
        return
    for key in (
        *MEASURED_SETTINGS,
        "gpus_per_node",
        "seed",
        "path_budget",
        "parameter_budget",
        "paths_per_target",
        "max_length",
    ):
        if key not in evidence or evidence[key] != getattr(config, key):
            raise ValueError(f"unverified formal resource {key}")
    room = evidence["headroom_gib"]
    if any(
        config.workers_per_gpu * config.gpu_memory_gib + room
        > env.get("bytes", 0) / 2**30
        for env in envs.values()
    ):
        raise ValueError("invalid measured headroom for formal workers")
    if evidence.get("accepted") is not True or evidence.get("missing_checks") != []:
        raise ValueError("pilot has not verified the common execution policy")


def _inputs(
    config: CampaignConfig,
    *,
    stage: str | None = None,
    frozen: Mapping[str, Any] | None = None,
) -> _Inputs:
    """Validate the same material for preparation, dispatch and offline inspection.

    A frozen index is already checksummed. Isolated workers can read its common
    metadata, but can only verify the actual payloads of their own API on load.
    """
    _validate(config, stage)
    _validate_stage(config, stage)
    names = read_apis(config.api_list, config.excluded_apis)
    if not names:
        raise ValueError("no included APIs")
    index = _read(config.corpus_index)
    preparing = frozen is None
    profiles = _profiles(config, names, index, preparing=preparing)
    if frozen is not None and frozen.get("tier_digest") != (
        config.tiers.fingerprint() if config.tiers else None
    ):
        raise ValueError("missing or changed frozen tier plan")
    raw_policy = _read(config.search_policy)
    policy = SearchPolicy.from_mapping(raw_policy)
    if frozen is not None:
        if set(raw_policy) != {f.name for f in fields(SearchPolicy)}:
            raise ValueError("incomplete frozen search policy")
        if policy.fingerprint() != frozen.get("policy"):
            raise ValueError("frozen search policy mismatch")
        indices, ids = _selection(config, profiles, stage)
        if (
            set(profiles) != set(index["apis"])
            or frozen.get("selected") != indices
            or frozen.get("selected_ids") != ids
            or any(type(i) is not int for ix in frozen["selected"].values() for i in ix)
        ):
            raise ValueError("frozen selection differs from the corpus index")
    records, envs = _environments(config, names, index, preparing=preparing)
    if config.tiers:
        plan = config.tiers
        need = max(
            plan.large_limit_gib + plan.large_headroom_gib,
            config.workers_per_gpu * plan.ordinary_limit_gib
            + plan.ordinary_headroom_gib,
        )
        if any(env.get("bytes", 0) < need * GIB for env in envs.values()):
            raise ValueError("insufficient device capacity for tier plan")
    evidence = {}
    pilot_record = None
    if config.pilot_evidence:
        pilot_record = config.pilot_evidence.read_bytes()
        evidence = _read(config.pilot_evidence, pilot_record)
        _validate_resources(config, stage, evidence, envs)
        if stage == "storage" and config.tiers:
            api = _storage_target(config.tiers, evidence)
            if (
                api not in profiles
                or len(profiles[api]) <= 2
                or (not preparing and names != [api])
            ):
                raise ValueError("invalid full-input storage selection")
        if (
            preparing
            and config.tiers
            and (not config.pilot or "assistance" in evidence)
            and shutil.disk_usage(config.corpus_index.parent).free
            < evidence["storage"]["required"]
        ):
            raise ValueError("insufficient remaining storage at formal freeze")
        # Stage indices contain a subset of the population used by the pilot.
        corpus = (
            corpus_fingerprint(index["apis"]) if frozen is None else frozen["corpus"]
        )
        target = evidence
        if "assistance" in evidence:
            from mirage.cluster.assistance import verify_assistance

            if config.pilot and stage not in ("four", "recovery"):
                raise ValueError("assistance requires the mixed validation stages")
            verify_assistance(config, evidence, preparing=preparing)
            target = evidence["assistance"]
        if (
            evidence.get("placement") != config.placement
            or evidence.get("policy") != policy.fingerprint()
            or target.get("environments")
            != {v: e["fingerprint"] for v, e in envs.items()}
            or target.get("environment_records")
            != {v: sha(payload) for v, payload in records.items()}
            or evidence.get("corpus") != corpus
        ):
            raise ValueError("incompatible pilot evidence")
        if preparing and not config.pilot and config.tiers:
            from mirage.cluster.pilot import verify_storage_history

            verify_storage_history(
                config.tiers,
                evidence,
                {
                    api: [len(rows), sum(row["primaries"] for row in rows)]
                    for api, rows in profiles.items()
                },
            )
    return _Inputs(profiles, evidence, policy, index, records, pilot_record)


def corpus_fingerprint(table: Mapping[str, Any]) -> str:
    """Content identity excludes the machine-specific paths to each artifact."""
    return digest(
        [
            (api, [(row["id"], row["sha256"]) for row in table[api]])
            for api in sorted(table)
        ]
    ).hex()


def _weight(
    config: CampaignConfig,
    item: Item,
    n: int,
    m: int,
    evidence: dict[str, Any],
) -> float:
    if config.placement == "B1":
        return weights_count(item.configuration == "centaur", n, m, config.path_budget)
    if config.tiers:
        evidence = evidence.get("tiers", {}).get(config.tiers.kind(item.api), {})
    fit = evidence.get("coefficients", {}).get(
        f"{item.torch_version}/{item.configuration}"
    )
    if (
        not fit
        or len(fit) != 3
        or not all(math.isfinite(v) and v >= 0 for v in fit)
        or item.configuration == "centaur"
        and fit[2] != 0
    ):
        raise ValueError("missing or invalid B2 coefficients")
    return fit[0] + fit[1] * n + fit[2] * m


def _strategies(stage: str | None) -> tuple[str, ...]:
    if stage == "capacity":
        return ("mirage",)
    if stage == "pressure":
        return ("centaur",)
    return tuple(CONFIGURATIONS)


def _assign(
    config: CampaignConfig,
    profiles: dict[str, Any],
    evidence: dict[str, Any],
    selected: Mapping[str, list[int]],
    stage: str | None = None,
) -> tuple[list[tuple[str, int]], dict[str, float]]:
    weights = {}
    for api, indices in selected.items():
        # Every configuration uses the same sample that will be published.
        n = len(indices)
        m = sum(profiles[api][i]["primaries"] for i in indices)
        for version in VERSIONS:
            for strategy in _strategies(stage):
                item = Item(version, strategy, api)
                weights[item.item_id()] = _weight(config, item, n, m, evidence)
    return tier_lpt(
        weights, config.nodes, config.tiers.large_apis if config.tiers else frozenset()
    ), weights


def build_manifest(config: CampaignConfig) -> list[tuple[Item, int]]:
    """Validate and assign each item exactly once. No worker processes are started."""
    inputs = _inputs(config)
    selected, _ = _selection(config, inputs.profiles)
    rows, _ = _assign(config, inputs.profiles, inputs.evidence, selected)
    return [(Item.parse(identifier), node) for identifier, node in rows]


def _link(source: Path, dest: Path) -> None:
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)
        with dest.open("rb") as stream:
            os.fsync(stream.fileno())


def _validate_stage(config: CampaignConfig, stage: str | None) -> None:
    if stage is not None and (stage not in PILOT_STAGES or not config.pilot):
        raise ValueError("invalid pilot stage")
    if stage == "pressure" and (
        not config.tiers
        or config.pilot_evidence
        or config.gpus_per_node != 4
        or config.workers_per_gpu != 8
        or config.placement != "B1"
    ):
        raise ValueError("pressure requires a separate four-GPU W=8 tiered pilot")
    if stage == "storage" and (
        not config.tiers or not config.pilot_evidence or config.gpus_per_node != 1
    ):
        raise ValueError("storage requires a failed tiered report and one GPU")
    if stage == "capacity" and (
        not config.tiers or config.gpus_per_node != 1 or config.workers_per_gpu != 1
    ):
        raise ValueError("capacity requires one large worker on one GPU")
    if (
        config.tiers
        and stage in ("four", "node", "recovery")
        and (not config.pilot_evidence or config.gpus_per_node != 4)
    ):
        raise ValueError(
            "mixed validation needs the control report and four GPUs per node"
        )
    if stage and (
        config.nodes != (4 if stage in ("four", "recovery") else 1)
        or stage in ("functional", "sweep")
        and config.gpus_per_node != 1
        or stage == "functional"
        and config.workers_per_gpu != 1
        or stage == "sweep"
        and config.workers_per_gpu not in (1, 2, 4, 8)
    ):
        raise ValueError("allocation incompatible with pilot stage")


def _frozen_config(config: CampaignConfig) -> CampaignConfig:
    root = config.root
    return replace(
        config,
        api_list=root / "apis.txt",
        search_policy=root / "search_policy.json",
        environments={v: root / "environments" / f"{v}.json" for v in VERSIONS},
        corpus_index=root / "corpus/index.json",
        pilot_evidence=root / "pilot.json" if config.pilot_evidence else None,
    )


def _checksums(frozen: CampaignConfig) -> dict[str, str]:
    files = [
        frozen.api_list,
        frozen.search_policy,
        *frozen.environments.values(),
        frozen.corpus_index,
        frozen.root / "manifest.jsonl",
    ]
    if frozen.pilot_evidence:
        files.append(frozen.pilot_evidence)
    return {str(p.relative_to(frozen.root)): file_sha(p) for p in files}


def freeze_campaign(config: CampaignConfig, *, stage: str | None = None) -> Path:
    """Publish a write-once campaign and selected source IDs. Never submit jobs."""
    inputs = _inputs(config, stage=stage)
    profiles, evidence = inputs.profiles, inputs.evidence
    all_profiles = profiles
    supplements = []
    if stage:
        sweep = stage in ("functional", "sweep")
        population = profiles
        if config.tiers and sweep:
            population = {
                a: r for a, r in profiles.items() if config.tiers.kind(a) == "ordinary"
            }
        if config.tiers and stage == "capacity":
            chosen = list(config.tiers.capacity_indices())
        elif config.tiers and stage == "pressure":
            chosen = list(config.tiers.pressure_indices())
        elif config.tiers and stage == "storage":
            chosen = [_storage_target(config.tiers, evidence)]
        else:
            chosen = pilot_apis(population, config.sampling_seed, sweep=sweep)
            if config.tiers and not sweep:
                for tier in TIERS:
                    if not any(config.tiers.kind(a) == tier for a in chosen):
                        candidates = [
                            a for a in profiles if config.tiers.kind(a) == tier
                        ]
                        if not candidates:
                            raise ValueError("missing mixed tier")
                        supplements.append(
                            min(
                                candidates,
                                key=lambda a: (
                                    seed_for(config.sampling_seed, "pilot-api", a),
                                    a,
                                ),
                            )
                        )
                chosen += supplements
        if not chosen:
            raise ValueError("no pilot API found")
        profiles = {api: profiles[api] for api in chosen}
    selected, selected_ids = _selection(config, profiles, stage)
    order, weights = _assign(config, profiles, evidence, selected, stage)
    root = config.root
    root.mkdir(parents=True, exist_ok=False)
    for name in ("environments", "corpus", "items"):
        (root / name).mkdir()
    frozen = _frozen_config(config)
    atomic_write(frozen.api_list, ("\n".join(profiles) + "\n").encode())
    atomic_json(frozen.search_policy, asdict(inputs.policy))
    if inputs.pilot_record is not None and frozen.pilot_evidence:
        atomic_write(frozen.pilot_evidence, inputs.pilot_record)
    for v, path in frozen.environments.items():
        atomic_write(path, inputs.environments[v])
    # Link immutable artifacts once. All workers verify actual bytes on load.
    index = inputs.index
    corpus = corpus_fingerprint(index["apis"])
    for api, rows in index["apis"].items():
        validate_api(api)
        if api not in profiles:
            continue
        folder = root / "corpus" / api
        folder.mkdir()
        for row in rows:
            src = config.corpus_index.parent / row["file"]
            dst = folder / f"{row['index']:09}.json"
            _link(src, dst)
            row["file"] = str(dst.relative_to(root / "corpus"))
        sync_dir(folder)
    index["apis"] = {api: index["apis"][api] for api in profiles}
    index["identity"] = digest(index["apis"]).hex()
    atomic_json(frozen.corpus_index, index)
    queues: Counter[tuple[int, str]] = Counter()
    lines = []
    for identifier, node in order:
        tier = config.tiers.kind(Item.parse(identifier).api) if config.tiers else ""
        key = (node, tier)
        lines.append(
            canonical(
                {
                    "item": identifier,
                    "node": node,
                    "position": queues[key],
                    "weight": weights[identifier],
                    **({"tier": tier} if tier else {}),
                }
            )
        )
        queues[key] += 1
    atomic_write(root / "manifest.jsonl", ("\n".join(lines) + "\n").encode())
    times = {}
    for item, weight in weights.items():
        group, api = item.rsplit("/", 1)
        fit = (
            evidence.get("tiers", {}).get(config.tiers.kind(api), {})
            if config.tiers
            else evidence
        )
        seconds = (
            1.0
            if config.placement == "B2"
            else fit.get("b1_seconds_per_weight", {}).get(group)
        )
        if seconds is not None:
            times[item] = seconds * weight
    assistance = evidence.get("assistance", {})
    plan = (
        simulate_assignment(
            weights,
            times,
            config.nodes,
            config.workers_per_gpu * config.gpus_per_node,
            large_apis=config.tiers.large_apis if config.tiers else frozenset(),
            workers_per_gpu=config.workers_per_gpu,
            assisted_apis=frozenset(assistance.get("eligible", ())),
            helper_delay=assistance.get("helper_delay", 0),
        )
        if len(times) == len(weights)
        else None
    )
    if plan is not None:
        overhead = evidence.get("launcher_shutdown_seconds")
        if overhead is not None and (
            type(overhead) not in (int, float)
            or not math.isfinite(overhead)
            or overhead < 0
        ):
            raise ValueError("invalid pilot launcher or shutdown time")
        plan["launcher_shutdown_seconds"] = overhead
        plan["total_seconds"] = (
            plan["makespan"] + overhead if overhead is not None else None
        )
    data = {
        "settings": frozen.as_dict(),
        **(
            {
                "tier_digest": config.tiers.fingerprint(),
                "supplemental_apis": supplements,
            }
            if config.tiers
            else {}
        ),
        "stage": stage,
        "population": {
            api: (len(rows), sum(r["primaries"] for r in rows))
            for api, rows in all_profiles.items()
        },
        "strata": strata(all_profiles, config.sampling_seed) if config.pilot else [],
        "selected": selected,
        "selected_ids": selected_ids,
        "corpus": corpus,
        "policy": inputs.policy.fingerprint(),
        "checksums": _checksums(frozen),
        "estimate": plan,
        "created_by": CAMPAIGN_SCHEMA,
    }
    atomic_json(root / "campaign.json", data)
    atomic_write(root / "campaign.sha256", file_sha(root / "campaign.json").encode())
    sync_dir(root.parent)
    return root


def read_campaign(root: Path) -> CampaignConfig:
    """Check all frozen configuration files before dispatch or recovery."""
    if (
        file_sha(root / "campaign.json")
        != (root / "campaign.sha256").read_text().strip()
    ):
        raise OSError("campaign checksum mismatch")
    data = _read(root / "campaign.json")
    settings = data.get("settings")
    if (
        data.get("created_by") != CAMPAIGN_SCHEMA
        or "stage" not in data
        or not isinstance(settings, dict)
        or set(settings) | {"tiers"} != {f.name for f in fields(CampaignConfig)}
    ):
        raise ValueError("unsupported or incomplete frozen campaign")
    config = CampaignConfig.resolve(settings, root)
    if root.resolve() != config.root or config != _frozen_config(config):
        raise ValueError("campaign root or frozen file path mismatch")
    if _checksums(config) != data.get("checksums"):
        raise OSError("missing or changed campaign file checksum")
    _inputs(config, stage=data["stage"], frozen=data)
    return config


def item_binding(
    config: CampaignConfig, item: Item, meta: Mapping[str, Any], fingerprint: str
) -> dict[str, Any]:
    """Bind normal and failed items to the same frozen inputs and placement."""
    name = item.item_id()
    with (config.root / "manifest.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["item"] == name:
                return {
                    "item": name,
                    **(
                        {
                            "tier": config.tiers.kind(item.api),
                            "tier_digest": meta["tier_digest"],
                        }
                        if config.tiers
                        else {}
                    ),
                    "campaign": file_sha(config.root / "campaign.json"),
                    "corpus": meta["corpus"],
                    "environment": fingerprint,
                    "policy": meta["policy"],
                    "placement": {
                        "policy": config.placement,
                        "node": row["node"],
                        "position": row["position"],
                        "weight": row["weight"],
                    },
                }
    raise ValueError(f"item not in manifest: {name}")


def manifest_rows(root: Path) -> Iterator[tuple[Item, int]]:
    """Verify the complete matrix before returning work in frozen dispatch order."""
    apis = read_apis(root / "apis.txt")
    meta = _read(root / "campaign.json")
    groups = tuple(f"{v}/{s}" for v in VERSIONS for s in _strategies(meta["stage"]))
    expected = {f"{group}/{api}" for group in groups for api in apis}
    nodes = meta["settings"]["nodes"]
    data = meta["settings"].get("tiers")
    plan = TierPlan.resolve(data) if data else None
    if (plan.fingerprint() if plan else None) != meta.get("tier_digest"):
        raise ValueError("manifest plan mismatch")
    positions: Counter[tuple[int, str | None]] = Counter()
    weights = {}
    rows = []
    with (root / "manifest.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            name, node = row["item"], row["node"]
            weight = row.get("weight")
            tier = plan.kind(Item.parse(name).api) if plan else None
            weights[name] = weight
            if (
                name not in expected
                or type(node) is not int
                or not 0 <= node < nodes
                or type(row["position"]) is not int
                or row["position"] != positions[node, tier]
                or row.get("tier") != tier
                or not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    "invalid item, placement or queue position in manifest"
                )
            expected.remove(name)
            positions[node, tier] += 1
            rows.append((Item.parse(name), node))
    if not rows or expected:
        raise ValueError("incomplete campaign matrix")
    if plan and [(item.item_id(), node) for item, node in rows] != tier_lpt(
        weights, nodes, plan.large_apis
    ):
        raise ValueError("manifest violates tiered LPT assignment")
    yield from rows
