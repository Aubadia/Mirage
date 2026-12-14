"""Campaign preparation and immutable manifests. Safe to import without PyTorch."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from mirage.centaur.corpus import artifact, read_apis, validate_api
from mirage.cluster.placement import (
    lpt,
    pilot_apis,
    simulate_assignment,
    strata,
    weights_count,
)
from mirage.contracts import MutationConfig, TorchVersion, canonical, digest, seed_for
from mirage.mutation.policy import SearchPolicy, positive, validate_config
from mirage.storage.journal import atomic_json, atomic_write, file_sha, sync_dir

ProgressPhase = Literal[
    "materialization",
    "mutation",
    "original_execution",
    "gradient_execution",
    "comparison",
    "checkpoint",
]
PHASES: tuple[ProgressPhase, ...] = (
    "materialization",
    "mutation",
    "original_execution",
    "gradient_execution",
    "comparison",
    "checkpoint",
)
VERSIONS: tuple[TorchVersion, ...] = ("2.7.1", "2.15.0")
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

    def __post_init__(self) -> None:
        for name in ("environments", "progress_timeout_seconds"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "versions", tuple(self.versions))
        object.__setattr__(self, "excluded_apis", tuple(self.excluded_apis))

    @property
    def root(self) -> Path:
        return self.output_root / self.name

    def mutation_config(self, name: str) -> MutationConfig:
        base = CONFIGURATIONS[name] or MutationConfig()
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


def _validate(config: CampaignConfig) -> None:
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
    select_cases("", 0, config)
    for name in CONFIGURATIONS:
        config.mutation_config(name)


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")  # noqa: TRY004 - invalid configuration
    return data


def _inputs(
    config: CampaignConfig, *, verify_files: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate(config)
    names = read_apis(config.api_list, config.excluded_apis)
    if not names:
        raise ValueError("no included APIs")
    index = _read(config.corpus_index)
    table = index["apis"]
    if "identity" in index and index["identity"] != digest(table).hex():
        raise ValueError("corpus index metadata checksum mismatch")
    if not config.pilot and set(names) != set(table).difference(config.excluded_apis):
        raise ValueError("formal API list must cover the included corpus")
    profiles = {}
    for api in names:
        if api not in table:
            raise ValueError(f"missing corpus for {api}")
        rows = profiles[api] = table[api]
        ids = set()
        for i, row in enumerate(rows):
            if (
                row["index"] != i
                or not row["id"]
                or row["id"] in ids
                or type(row["primaries"]) is not int
                or row["primaries"] < 0
            ):
                raise ValueError(f"invalid source order or metadata for {api}")
            ids.add(row["id"])
            if verify_files:
                artifact(config.corpus_index, row)
    policy = SearchPolicy.from_mapping(_read(config.search_policy))
    envs = {v: _read(config.environments[v]) for v in VERSIONS}
    for v, env in envs.items():
        if (
            env.get("version") != v
            or env.get("build", "").split("+")[0] != v
            or not env.get("fingerprint")
            or not env.get("python")
        ):
            raise ValueError(f"mismatched environment for {v}")
        if not config.pilot and env.get("preflight", {}).get("status") != "passed":
            raise ValueError(f"requires compatible preflight evidence for {v}")
        if not config.pilot and any(
            type(env.get("availability", {}).get(api)) is not bool for api in names
        ):
            raise ValueError(f"API availability was not verified for {v}")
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
    if len({e["fingerprint"] for e in envs.values()}) != len(VERSIONS):
        raise ValueError("environment fingerprints must differ")
    evidence = _read(config.pilot_evidence) if config.pilot_evidence else {}
    if config.pilot_evidence:
        if (
            evidence.get("placement") != config.placement
            or evidence.get("policy") != policy.fingerprint()
            or evidence.get("environments")
            != {v: e["fingerprint"] for v, e in envs.items()}
            or evidence.get("environment_records")
            != {v: file_sha(p) for v, p in config.environments.items()}
            or evidence.get("corpus") != corpus_fingerprint(table)
        ):
            raise ValueError("incompatible pilot evidence")
        if not config.pilot:
            for key in (
                "workers_per_gpu",
                "gpus_per_node",
                "seed",
                "path_budget",
                "parameter_budget",
                "paths_per_target",
                "max_length",
                "gpu_memory_gib",
                "heartbeat_interval_seconds",
                "heartbeat_timeout_seconds",
                "progress_timeout_seconds",
                "threads_per_worker",
            ):
                if key not in evidence or evidence[key] != getattr(config, key):
                    raise ValueError(f"unverified formal resource {key}")
            room = evidence.get("headroom_gib")
            if (
                not isinstance(room, (int, float))
                or isinstance(room, bool)
                or not math.isfinite(room)
                or room <= 0
                or any(
                    config.workers_per_gpu * config.gpu_memory_gib + room
                    > env.get("bytes", 0) / 2**30
                    for env in envs.values()
                )
            ):
                raise ValueError("invalid measured headroom for formal workers")
            if evidence.get("accepted") is not True or evidence.get("missing_checks"):
                raise ValueError("pilot has not verified the common execution policy")
    return profiles, evidence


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
    rows: list[dict[str, Any]],
    evidence: dict[str, Any],
) -> float:
    selected = select_cases(item.api, len(rows), config)
    n = len(selected)
    m = sum(rows[i]["primaries"] for i in selected)
    if config.placement == "B1":
        return weights_count(item.configuration == "centaur", n, m, config.path_budget)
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


def _assign(
    config: CampaignConfig, profiles: dict[str, Any], evidence: dict[str, Any]
) -> tuple[list[tuple[str, int]], dict[str, float]]:
    weights = {}
    for api, rows in profiles.items():
        for version in VERSIONS:
            for strategy in CONFIGURATIONS:
                item = Item(version, strategy, api)
                weights[item.item_id()] = _weight(config, item, rows, evidence)
    return lpt(weights, config.nodes), weights


def build_manifest(config: CampaignConfig) -> list[tuple[Item, int]]:
    """Validate and assign each item exactly once. No worker processes are started."""
    rows, _ = _assign(config, *_inputs(config))
    return [(Item.parse(identifier), node) for identifier, node in rows]


def _link(source: Path, dest: Path) -> None:
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)
        with dest.open("rb") as stream:
            os.fsync(stream.fileno())


def freeze_campaign(config: CampaignConfig, *, stage: str | None = None) -> Path:
    """Publish a write-once campaign and selected source IDs. Never submit jobs."""
    if (
        stage not in (None, "sweep", "node", "four", "functional", "recovery")
        or stage
        and not config.pilot
    ):
        raise ValueError("invalid pilot stage")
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
    profiles, evidence = _inputs(config)
    all_profiles = profiles
    if stage:
        chosen = pilot_apis(
            profiles, config.sampling_seed, sweep=stage in ("functional", "sweep")
        )
        profiles = {api: profiles[api] for api in chosen}
    order, weights = _assign(config, profiles, evidence)
    root = config.root
    root.mkdir(parents=True, exist_ok=False)
    for name in ("environments", "corpus", "items"):
        (root / name).mkdir()
    envs = {v: root / "environments" / f"{v}.json" for v in VERSIONS}
    frozen = replace(
        config,
        api_list=root / "apis.txt",
        search_policy=root / "search_policy.json",
        environments=envs,
        corpus_index=root / "corpus/index.json",
        pilot_evidence=root / "pilot.json" if config.pilot_evidence else None,
    )
    atomic_write(frozen.api_list, ("\n".join(profiles) + "\n").encode())
    atomic_write(frozen.search_policy, config.search_policy.read_bytes())
    if config.pilot_evidence and frozen.pilot_evidence:
        atomic_write(frozen.pilot_evidence, config.pilot_evidence.read_bytes())
    for v, path in envs.items():
        atomic_write(path, config.environments[v].read_bytes())
    selected = {}
    for api, rows in profiles.items():
        selected[api] = select_cases(api, len(rows), config)
    # Link immutable artifacts once. All workers verify actual bytes on load.
    index = _read(config.corpus_index)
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
    queues: Counter[int] = Counter()
    lines = []
    for identifier, node in order:
        lines.append(
            canonical(
                {
                    "item": identifier,
                    "node": node,
                    "position": queues[node],
                    "weight": weights[identifier],
                }
            )
        )
        queues[node] += 1
    atomic_write(root / "manifest.jsonl", ("\n".join(lines) + "\n").encode())
    files = [
        frozen.api_list,
        frozen.search_policy,
        *envs.values(),
        frozen.corpus_index,
        root / "manifest.jsonl",
    ]
    if frozen.pilot_evidence:
        files.append(frozen.pilot_evidence)
    times = {}
    for item, weight in weights.items():
        group = item.rsplit("/", 1)[0]
        seconds = (
            1.0
            if config.placement == "B2"
            else evidence.get("b1_seconds_per_weight", {}).get(group)
        )
        if seconds is not None:
            times[item] = seconds * weight
    plan = (
        simulate_assignment(
            weights, times, config.nodes, config.workers_per_gpu * config.gpus_per_node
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
        "stage": stage,
        "population": {
            api: (len(rows), sum(r["primaries"] for r in rows))
            for api, rows in all_profiles.items()
        },
        "strata": strata(all_profiles, config.sampling_seed) if config.pilot else [],
        "selected": selected,
        "selected_ids": {
            api: [profiles[api][i]["id"] for i in ix] for api, ix in selected.items()
        },
        "corpus": corpus_fingerprint(_read(config.corpus_index)["apis"]),
        "policy": SearchPolicy.from_mapping(_read(config.search_policy)).fingerprint(),
        "checksums": {str(p.relative_to(root)): file_sha(p) for p in files},
        "estimate": plan,
        "created_by": "mirage-campaign-v1",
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
    for name, expected in data["checksums"].items():
        if file_sha(root / name) != expected:
            raise OSError(f"changed campaign file {name}")
    config = CampaignConfig.resolve(data["settings"], root)
    if root.resolve() != config.root:
        raise ValueError("campaign root mismatch")
    _validate(config)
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
    """Iterate an already verified manifest in frozen dispatch order."""
    with (root / "manifest.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            yield Item.parse(row["item"]), row["node"]
