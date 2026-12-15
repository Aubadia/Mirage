"""Deterministic search settings, bound per worker without modifying public APIs."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any

from mirage.contracts import MutationConfig, TransformationType, digest


def positive(value: object) -> bool:
    return type(value) is int and value > 0


def validate_config(config: MutationConfig) -> None:
    """Reject invalid budgets and incompatible strategy options before search."""
    if not isinstance(config, MutationConfig) or type(config.seed) is not int:
        raise ValueError("expected a MutationConfig and integer seed")
    if (
        not all(
            positive(i)
            for i in (config.max_length, config.path_budget, config.parameter_budget)
        )
        or config.max_length > 5
    ):
        raise ValueError("positive budgets and length in 1..5 required")
    if config.strategy not in ("greedy", "random", "bandit") or config.guided is not (
        config.strategy != "random"
    ):
        raise ValueError("random is unguided, greedy and bandit require guided search")
    if config.paths_per_target is not None and (
        config.strategy != "greedy" or not positive(config.paths_per_target)
    ):
        raise ValueError("only greedy takes a positive paths_per_target")
    if type(config.coverage_guidance) is not bool or not valid_depth(
        config.suffix_depth
    ):
        raise ValueError("invalid Bandit settings")


def valid_depth(depth: object) -> bool:
    return type(depth) in (int, str) and depth in (1, 2, "full", "adaptive")


@dataclass(frozen=True)
class SearchPolicy:
    """Finite candidate ordering and resource limits shared by all strategies.

    Limits are in storage elements, explored alias placements and logical elements.
    Inspection uses fast proofs before enumerating bounded address sets.
    """

    version: str = "mirage-search-v1"
    transforms: tuple[str, ...] = tuple(t.value for t in TransformationType)
    candidate_limit: int = 32
    reverse_dimensions: bool = False
    narrow_padding: int = 2
    select_extent: int = 2
    shifts: tuple[int, ...] = (1, -1)
    diagonal_offsets: tuple[int, ...] = (0, 1, -1)
    fill: int = 0
    alias_storage_limit: int = 16_777_216
    alias_work_limit: int = 100_000
    inspection_limit: int = 1_048_576
    preimage_limit: int = 16_777_216
    # APIs whose output or meaning depends on the representation itself.
    representation_dependent: tuple[str, ...] = (
        "torch.as_strided",
        "torch.as_strided_copy",
        "torch.as_strided_scatter",
        "torch.empty_strided",
        "torch.is_conj",
        "torch.is_neg",
        "torch.is_pinned",
        "torch.is_contiguous",
        "torch._debug_has_internal_overlap",
        "torch.storage",
        "torch.stride",
        "torch.is_set_to",
        "torch.is_non_overlapping_and_dense",
        "torch.is_same_storage",
        "torch.view_as_complex",
        "torch.view_as_real",
    )
    exclude_mutation: tuple[str, ...] = ()
    require_no_overlap: tuple[str, ...] = ()
    allow_ro: tuple[str, ...] = ()
    deny_ro: tuple[str, ...] = ()
    stochastic: tuple[str, ...] = (
        "torch.rand_like",
        "torch.randn_like",
        "torch.randint_like",
        "torch.bernoulli",
        "torch.poisson",
        "torch.multinomial",
        "torch.normal",
        "torch.dropout",
        "torch.nn.functional.dropout",
        "torch.nn.functional.alpha_dropout",
        "torch.nn.functional.feature_alpha_dropout",
        "torch.nn.functional.dropout1d",
        "torch.nn.functional.dropout2d",
        "torch.nn.functional.dropout3d",
        "torch.nn.functional.rrelu",
        "torch.nn.functional.gumbel_softmax",
    )

    def __post_init__(self) -> None:
        for name in (
            "transforms",
            "shifts",
            "diagonal_offsets",
            "representation_dependent",
            "exclude_mutation",
            "require_no_overlap",
            "allow_ro",
            "deny_ro",
            "stochastic",
        ):
            values = getattr(self, name)
            expected = int if name in ("shifts", "diagonal_offsets") else str
            if (
                not isinstance(values, (tuple, list))
                or not all(type(v) is expected for v in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(f"invalid ordered choices for {name}")
            object.__setattr__(self, name, tuple(values))
        if not self.transforms or not set(self.transforms) <= {
            t.value for t in TransformationType
        }:
            raise ValueError("empty or unknown transformation vocabulary")
        if (
            self.version != "mirage-search-v1"
            or self.fill != 0
            or type(self.reverse_dimensions) is not bool
        ):
            raise ValueError("unsupported policy, fill value or dimension order")
        for value in (
            self.candidate_limit,
            self.alias_storage_limit,
            self.alias_work_limit,
            self.inspection_limit,
            self.preimage_limit,
            self.narrow_padding,
            self.select_extent,
        ):
            if not positive(value):
                raise ValueError("positive search policy limits required")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> SearchPolicy:
        """Parse a policy file, rejecting misspelled or unsupported options."""
        try:
            return cls(**dict(values))
        except TypeError as exc:
            raise ValueError("malformed search policy") from exc

    def fingerprint(self) -> str:
        return digest(asdict(self)).hex()


_DEFAULT = SearchPolicy()
_ACTIVE: ContextVar[SearchPolicy] = ContextVar("mirage_search_policy", default=_DEFAULT)


def policy() -> SearchPolicy:
    return _ACTIVE.get()


@contextmanager
def using_policy(settings: SearchPolicy) -> Generator[None]:
    """Apply the resolved immutable policy only in the current worker context."""
    token = _ACTIVE.set(settings)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
