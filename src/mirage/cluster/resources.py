"""Frozen full-population resource decisions for the H200 milestone."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from mirage.contracts import digest

if TYPE_CHECKING:
    from mirage.cluster.campaign import CampaignConfig

GIB = 1 << 30
TIERS = ("large", "ordinary")
Profiles = Mapping[str, Sequence[Mapping[str, Any]]]


def _width(dtype: str) -> int:
    import numpy as np

    name = dtype.removeprefix("torch.")
    if name == "bfloat16":
        return 2
    try:
        obj = np.dtype(name)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown tensor dtype {dtype}") from exc
    if obj.kind not in "buifc" or not obj.itemsize:
        raise ValueError(f"invalid numeric dtype {dtype}")
    return obj.itemsize


def logical_bytes(row: Mapping[str, Any]) -> int:
    """Count each distinct tensor, rejecting missing or conflicting metadata."""
    tensors = row.get("tensors")
    if not isinstance(tensors, (list, tuple)) or type(row.get("primaries")) is not int:
        raise ValueError("missing tensor profiles")
    objects = {}
    for t in tensors:
        if not isinstance(t, Mapping):
            raise ValueError("invalid tensor record")  # noqa: TRY004 - bad index
        obj, storage, dtype, shape = (
            t.get(k) for k in ("object", "storage", "dtype", "shape")
        )
        if (
            type(obj) is not int
            or obj < 0
            or type(storage) is not int
            or storage < 0
            or not isinstance(dtype, str)
            or not dtype
            or not isinstance(shape, (list, tuple))
            or any(type(n) is not int or n < 0 for n in shape)
            or t.get("rank", len(shape)) != len(shape)
        ):
            raise ValueError("invalid tensor identity, shape or dtype")
        key = (storage, dtype, tuple(shape), t.get("gradient"))
        if objects.setdefault(obj, key) != key:
            raise ValueError("inconsistent repeated tensor object")
    if len(objects) != row["primaries"]:
        raise ValueError("inconsistent primary count")
    return sum(
        math.prod(shape) * _width(dtype) for _, dtype, shape, _ in objects.values()
    )


@dataclass(frozen=True)
class ApiProfile:
    api: str
    maximum: int
    total: int
    indices: tuple[int, ...]
    first_maximum: int | None
    mutation_index: int | None
    identity: str
    tier: str
    promotion: tuple[str, str, str] | None = None


def _profile(
    api: str, rows: Sequence[Mapping[str, Any]], promotion: tuple[str, str, str] | None
) -> ApiProfile:
    sizes = [logical_bytes(row) for row in rows]
    peak = max(sizes, default=0)
    indices = tuple(i for i, n in enumerate(sizes) if n >= GIB)
    if promotion and (
        not sizes
        or indices
        or len(promotion) != 3
        or not all(isinstance(x, str) and x.strip() for x in promotion)
    ):
        raise ValueError("invalid promotion or missing approval")
    witness = None
    for i, row in enumerate(rows):
        if row["primaries"] != 1 or len(row["tensors"]) != 1:
            continue
        t = row["tensors"][0]
        if (
            t["dtype"].removeprefix("torch.")
            in ("float32", "float64", "complex64", "complex128")
            and 2 <= math.prod(t["shape"]) <= 65536
            and any(d > 1 for d in t["shape"])
        ):
            witness = i
            break
    identity = digest([{k: v for k, v in r.items() if k != "file"} for r in rows]).hex()
    return ApiProfile(
        api,
        peak,
        sum(sizes),
        indices,
        sizes.index(peak) if sizes else None,
        witness,
        identity,
        "large" if indices or promotion else "ordinary",
        promotion,
    )


@dataclass(frozen=True)
class TierPlan:
    """Classify once, before sampling. The complete decision travels with every stage."""

    profiles: tuple[ApiProfile, ...]
    free_bytes_after_freeze: int
    ordinary_headroom_gib: float
    large_headroom_gib: float
    version: int = 1
    threshold: int = GIB
    ordinary_limit_gib: int = 16
    large_limit_gib: int = 134
    large_workers: int = 1
    ordinary_host_gib: int = 160
    large_host_gib: int = 1024
    reserve_host_gib: int = 96
    reserve_percent: int = 10

    def __post_init__(self) -> None:
        if (
            not self.profiles
            or [p.api for p in self.profiles] != sorted({p.api for p in self.profiles})
            or type(self.free_bytes_after_freeze) is not int
            or self.free_bytes_after_freeze <= 0
            or any(
                type(n) not in (int, float) or not math.isfinite(n) or n <= 0
                for n in (self.ordinary_headroom_gib, self.large_headroom_gib)
            )
            or (
                self.version,
                self.threshold,
                self.ordinary_limit_gib,
                self.large_limit_gib,
                self.large_workers,
                self.ordinary_host_gib,
                self.large_host_gib,
                self.reserve_host_gib,
                self.reserve_percent,
            )
            != (1, GIB, 16, 134, 1, 160, 1024, 96, 10)
        ):
            raise ValueError("invalid tier plan")
        for p in self.profiles:
            if (
                p.tier
                != (
                    "large"
                    if p.maximum >= self.threshold or p.promotion
                    else "ordinary"
                )
                or bool(p.indices) != (p.maximum >= self.threshold)
                or not 0 <= p.maximum <= p.total
                or p.indices
                and p.first_maximum not in p.indices
            ):
                raise ValueError(f"inconsistent tier for {p.api}")

    @classmethod
    def build(
        cls,
        table: Profiles,
        *,
        free_bytes_after_freeze: int,
        ordinary_headroom_gib: float,
        large_headroom_gib: float,
        promotions: Mapping[str, Mapping[str, str]] | None = None,
    ) -> TierPlan:
        """Build from the complete index and measured margins. Reject unsupported overrides."""
        overrides = promotions or {}
        if not overrides.keys() <= table.keys():
            raise ValueError("unknown API in promotions")
        profiles = []
        for name in sorted(table):
            promotion = None
            if name in overrides:
                route = overrides[name]
                if set(route) != {"reason", "measurement", "approval"}:
                    raise ValueError("incomplete promotion evidence")
                promotion = (route["reason"], route["measurement"], route["approval"])
            profiles.append(_profile(name, table[name], promotion))
        return cls(
            tuple(profiles),
            free_bytes_after_freeze,
            ordinary_headroom_gib,
            large_headroom_gib,
        )

    @classmethod
    def resolve(cls, data: Mapping[str, Any]) -> TierPlan:
        """Read a complete serialized decision without supplying missing policy fields."""
        try:
            profiles = []
            for saved in data["profiles"]:
                row: dict[str, Any] = dict(saved)
                row["indices"] = tuple(row["indices"])
                if row["promotion"] is not None:
                    row["promotion"] = tuple(row["promotion"])
                profiles.append(ApiProfile(**row))
            config = dict(data)
            config["profiles"] = tuple(profiles)
            plan = cls(**config)
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid frozen tier plan") from exc
        if set(data) != {field.name for field in fields(cls)}:
            raise ValueError("incomplete tier plan")
        return plan

    @cached_property
    def by_api(self) -> Mapping[str, ApiProfile]:
        return MappingProxyType({p.api: p for p in self.profiles})

    @cached_property
    def large_apis(self) -> frozenset[str]:
        return frozenset(p.api for p in self.profiles if p.tier == "large")

    def kind(self, api: str) -> str:
        """Return this API's frozen tier or reject an unknown API."""
        if api not in self.by_api:
            raise ValueError(f"API missing from tier plan: {api}")
        return self.by_api[api].tier

    def fingerprint(self) -> str:
        """Bind population, input identities, rule, margins and limits."""
        return digest(asdict(self)).hex()

    def verify(self, table: Profiles, *, complete: bool) -> None:
        """Compare full population at freeze and all resident rows on resume."""
        if complete and self.by_api.keys() != table.keys():
            raise ValueError("tier population mismatch")
        for api, rows in table.items():
            old = self.by_api.get(api)
            if not old or _profile(api, rows, old.promotion) != old:
                raise ValueError(f"tier profile mismatch for {api}")

    def capacity_indices(self) -> dict[str, list[int]]:
        """Pick two maxima, one threshold witness and a prespecified mutation witness."""
        large = [p for p in self.profiles if p.maximum >= self.threshold]
        if len(large) < 2:
            raise ValueError("insufficient large API coverage")
        chosen = sorted(large, key=lambda p: (-p.maximum, p.api))[:2]
        chosen.append(min(large, key=lambda p: (p.maximum, p.api)))
        indices: dict[str, set[int]] = {}
        for p in chosen:
            if p.first_maximum is None:
                raise ValueError("missing maximum index")
            indices.setdefault(p.api, set()).add(p.first_maximum)
        for p in self.profiles:
            if p.tier == "large" and p.mutation_index is not None:
                indices.setdefault(p.api, set()).add(p.mutation_index)
                return {a: sorted(ix) for a, ix in sorted(indices.items())}
        raise ValueError("missing large tier mutation candidate")

    @cached_property
    def assistance_candidates(self) -> frozenset[str]:
        """Screen full-population maxima before the independent pressure check."""
        return frozenset(
            p.api
            for p in self.profiles
            if GIB <= p.maximum <= 13 * GIB
            and p.api not in {"torch.logical_or", "torch.outer"}
        )

    def pressure_indices(self) -> dict[str, list[int]]:
        """Use maximum originals and up to 24 cheap ordinary step witnesses."""
        ordinary = [
            p.api
            for p in self.profiles
            if p.tier == "ordinary" and 0 < p.maximum <= 1024**2
        ][:12]
        if not ordinary or not self.assistance_candidates:
            raise ValueError("insufficient pressure check inputs")
        result = {}
        for api in sorted(self.assistance_candidates.union(ordinary)):
            index = self.by_api[api].first_maximum
            if index is None:
                raise ValueError("missing pressure maximum")
            result[api] = [index]
        return result

    @property
    def minimum_free_bytes(self) -> int:
        return (self.free_bytes_after_freeze * self.reserve_percent + 99) // 100


def enough_space(config: CampaignConfig, free_bytes: int) -> bool:
    """Allow a new claim only at or above the campaign's fixed reserve."""
    return config.tiers is None or free_bytes >= config.tiers.minimum_free_bytes


def writer_peak(
    samples: Mapping[str, Mapping[str, int]],
    full: Mapping[str, int] | None = None,
) -> tuple[str, int]:
    """Return the peak item and bytes, replacing only measured extrapolations.

    Each sample gives pre-sharing measured bytes and an estimate for the full
    item. Refuse unknown replacements or nonpositive, nonintegral byte counts.
    Matrix completeness and provenance are checked by the campaign.
    """
    full = {} if full is None else full
    if not samples or not full.keys() <= samples.keys():
        raise ValueError("missing sample or unknown full-input measurement")
    sizes = {}
    for iid, row in samples.items():
        measured, estimate = row.get("measured"), row.get("estimate")
        value = full.get(iid, estimate)
        if (
            type(measured) is not int
            or measured <= 0
            or type(estimate) is not int
            or estimate < measured
            or type(value) is not int
            or value <= 0
        ):
            raise ValueError("invalid writer byte count")
        sizes[iid] = max(measured, value)
    peak = min(sizes, key=lambda iid: (-sizes[iid], iid))
    return peak, sizes[peak]


def storage_check(
    plan: TierPlan,
    free_bytes: int,
    *,
    ordinary_peak: int,
    large_peak: int,
    retained: int,
    workers: int,
    assisted: bool = False,
) -> dict[str, Any]:
    """Charge retained data plus the largest simultaneous writer bound."""
    if any(
        type(x) is not int or x <= 0
        for x in (ordinary_peak, large_peak, retained, workers)
    ) or workers not in (1, 2, 4, 8):
        raise ValueError("missing or invalid measured storage evidence")
    in_flight = max(
        4 * large_peak + 12 * workers * ordinary_peak, 16 * workers * ordinary_peak
    )
    if assisted:
        # Each node is mixed, all ordinary, or drained with two large writers.
        in_flight = max(in_flight, 8 * large_peak)
    total = retained + in_flight + plan.minimum_free_bytes
    return {
        "ordinary_peak": ordinary_peak,
        "large_peak": large_peak,
        "retained": retained,
        "in_flight": in_flight,
        "minimum_free_bytes": plan.minimum_free_bytes,
        "free_bytes": free_bytes,
        "required": total,
        "fits": free_bytes >= total,
    }
