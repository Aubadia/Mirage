"""Shared spec contracts. This module never imports an engine component."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol, get_args

if TYPE_CHECKING:
    import torch


Undetermined = Literal["undetermined"]


@dataclass(frozen=True)
class TensorRelationship:
    """Pairwise facts about the inspected tensor and one named reference."""

    same_object: bool
    shares_storage: bool | Undetermined
    overlaps_memory: bool | Undetermined


@dataclass(frozen=True)
class RepresentationState:
    """Snapshot for one tensor. Strides and storage_offset use element units."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    layout: torch.layout
    stride: tuple[int, ...]
    storage_offset: int
    storage_nbytes: int
    data_ptr_alignment: int | Undetermined
    storage_data_ptr_alignment: int | Undetermined
    is_contiguous: bool
    is_channels_last_contiguous: bool
    is_channels_last_3d_contiguous: bool
    is_pinned: bool
    is_view: bool
    has_internal_overlap: bool | Undetermined
    is_non_overlapping_and_dense: bool
    is_conj: bool
    is_neg: bool
    requires_grad: bool
    is_leaf: bool
    grad_fn_type: str | None
    relationships: Mapping[str, TensorRelationship] = field(default_factory=dict)


class TransformationType(str, Enum):
    """Stable names for paths, coverage and replay."""

    CLONE = "clone"
    CONTIGUOUS = "contiguous"
    VIEW = "view"
    VIEW_AS = "view_as"
    RESHAPE = "reshape"
    RESHAPE_AS = "reshape_as"
    FLATTEN = "flatten"
    RAVEL = "ravel"
    UNFLATTEN = "unflatten"
    SQUEEZE = "squeeze"
    UNSQUEEZE = "unsqueeze"
    TRANSPOSE = "transpose"
    T = "t"
    PERMUTE = "permute"
    MOVEDIM = "movedim"
    MOVEAXIS = "moveaxis"
    SWAPAXES = "swapaxes"
    SWAPDIMS = "swapdims"
    EXPAND = "expand"
    EXPAND_AS = "expand_as"
    BROADCAST_TO = "broadcast_to"
    AS_STRIDED = "as_strided"
    NARROW = "narrow"
    SELECT = "select"
    DIAGONAL = "diagonal"
    UNFOLD = "unfold"
    REPEAT = "repeat"
    REPEAT_INTERLEAVE = "repeat_interleave"
    TILE = "tile"
    FLIP = "flip"
    ROLL = "roll"
    CONJ = "conj"
    CONJ_PHYSICAL = "conj_physical"
    RESOLVE_CONJ = "resolve_conj"
    RESOLVE_NEG = "resolve_neg"
    REAL = "real"
    IMAG = "imag"
    VIEW_AS_REAL = "view_as_real"
    VIEW_AS_COMPLEX = "view_as_complex"
    PIN_MEMORY = "pin_memory"


@dataclass(frozen=True)
class PathSpec:
    """Exact unordered set of distinct transformations required in a path.

    Store a canonical tuple sorted by enum value. Reject an empty set,
    duplicates or more than five entries with ValueError. Reject non-enum
    entries with TypeError. The explorer checks input-specific limits.
    """

    transformations: tuple[TransformationType, ...]

    def __post_init__(self) -> None:
        values = tuple(self.transformations)
        if not all(isinstance(t, TransformationType) for t in values):
            raise TypeError("expected TransformationType entries")
        if not 1 <= len(values) <= 5 or len(set(values)) != len(values):
            raise ValueError("expected one to five distinct transformations")
        object.__setattr__(
            self, "transformations", tuple(sorted(values, key=lambda t: t.value))
        )


Path = tuple[TransformationType, ...]


Params = Mapping[str, object]


PathParams = tuple[Params, ...]


Termination = Literal[
    "candidates_exhausted",
    "budget_exhausted",
    "resource_limit",
    "environment",
    "crashed",
]


ExecutionPhase = Literal[
    "backward", "prepare", "forward", "alias_reconstruction", "inspect", "validate"
]


FailureCategory = Literal[
    "inapplicable",
    "no_candidates",
    "alias_conflict",
    "validation_failed",
    "candidates_exhausted",
    "budget_exhausted",
    "resource_limit",
    "environment",
    "unexpected",
]


@dataclass(frozen=True)
class FailureInfo:
    """Evidence for an unsuccessful attempt or path."""

    phase: ExecutionPhase | None
    category: FailureCategory
    reason: str
    failed_step: int | None = None
    exception_type: str | None = None


@dataclass(frozen=True)
class StepRecord:
    """One reached operation, indexed in forward order, in its actual phase."""

    index: int
    params: Params | None
    after: RepresentationState | None


@dataclass(frozen=True)
class AttemptRecord:
    """One terminal DFS branch, including any shared backward ancestry."""

    phases: tuple[ExecutionPhase, ...]
    backward: tuple[StepRecord, ...]
    shared_prefix: int
    forward: tuple[StepRecord, ...]
    source_state: RepresentationState | None
    candidate_state: RepresentationState | None
    failure: FailureInfo | None


@dataclass(frozen=True)
class ValidatedCandidate:
    """One independent, replayable group. The primary is result_tensor."""

    attempt_index: int
    params: PathParams
    result_tensor: torch.Tensor
    state: RepresentationState
    references: Mapping[str, torch.Tensor]
    reference_states: Mapping[str, RepresentationState]


@dataclass(frozen=True)
class ExecutionResult:
    """One path in DFS order. Yield and termination are independent."""

    path: Path
    attempts: tuple[AttemptRecord, ...]
    branches_used: int
    candidates: tuple[ValidatedCandidate, ...]
    termination: Termination
    trace_complete: bool
    interruption: FailureInfo | None

    @property
    def has_success(self) -> bool:
        """True if any branch produced a validated group, even before an interruption."""
        return bool(self.candidates)


class Transformation(Protocol):
    @property
    def transformation_type(self) -> TransformationType:
        """Return the stable operation identifier."""
        ...

    def candidate_params(self, output_tensor: torch.Tensor) -> list[Params]:
        """Return the finite ordered choices for this output, empty if inapplicable."""
        ...

    def construct_preimage(
        self, output_tensor: torch.Tensor, params: Params
    ) -> torch.Tensor:
        """Build one preimage. Reject infeasible constraints with ValueError."""
        ...

    def apply(self, input_tensor: torch.Tensor, params: Params) -> torch.Tensor:
        """Apply the recorded forward choice. Reject incompatible parameters with ValueError."""
        ...


Phase = Literal["construction", "forward"]


CoverageRequirement = (
    tuple[Literal["node"], TransformationType]
    | tuple[Literal["pair"], TransformationType, TransformationType]
    | tuple[Literal["edge"], TransformationType, TransformationType]
)


RepresentationClass = tuple[str, bool, bool, bool, tuple[bool, bool], str]


@dataclass(frozen=True)
class RepresentationRecord:
    """First occurrence of a key determines retention. A new class measures diversity."""

    attempt_index: int
    key: tuple
    representation_class: RepresentationClass
    is_new: bool
    is_new_class: bool


@dataclass(frozen=True)
class PhaseCoverage:
    """Cardinalities of the three requirement sets for one phase."""

    nodes_total: int
    nodes_attempted: int
    nodes_succeeded: int
    pairs_total: int
    pairs_attempted: int
    pairs_succeeded: int
    edges_total: int
    edges_attempted: int
    edges_succeeded: int


@dataclass(frozen=True)
class PathStatistics:
    """One entry per path, in commit order. Count novelty against pre-path history."""

    path: Path
    termination: Termination
    trace_complete: bool
    interruption: FailureInfo | None
    branches_used: int
    forward_calls: int
    valid_candidates: int
    duplicate_keys: int
    new_keys: int
    new_classes: int


@dataclass(frozen=True)
class CoverageReport:
    """One primary's cumulative totals, excluding baseline novelty."""

    construction: PhaseCoverage
    forward: PhaseCoverage
    paths_attempted: int
    paths_succeeded: int
    branches_used: int
    forward_calls: int
    valid_candidates: int
    duplicate_keys: int
    unique_representations: int
    unique_classes: int
    per_path: tuple[PathStatistics, ...]


ContextKey = tuple[int, bool, bool, bool, str, str, str]


@dataclass(frozen=True)
class TargetContext:
    """Read-only input to a strategy. Transforms are sorted by enum value."""

    initial: RepresentationState
    context: ContextKey
    seed: int
    transforms: tuple[TransformationType, ...]
    max_length: int
    parameter_budget: int
    tracker: CoverageView


@dataclass(frozen=True)
class GuidanceDecision:
    """Winners on the same highest-scoring candidates, using one seeded order."""

    path: Path
    tied_for_best: int
    seeded_winner: Path
    gain_winner: Path


@dataclass(frozen=True)
class TargetProposal:
    """An exact set and optionally the selected unseen ordering and Bandit evidence."""

    spec: PathSpec
    path: Path | None = None
    guidance: GuidanceDecision | None = None


@dataclass(frozen=True)
class Observation:
    """All observed classes and the number new to this primary before the commit."""

    path: Path
    classes: frozenset[RepresentationClass]
    new_classes: int
    termination: Termination
    interruption: FailureInfo | None


class TargetStrategy(Protocol):
    def propose(self, ctx: TargetContext) -> TargetProposal | None:
        """Return an eligible proposal, or None exactly when no unseen path remains.

        Repeated queries under identical state must return the same proposal.
        Do not modify the tracker or learning state.
        """
        ...

    def observe(self, ctx: TargetContext, obs: Observation) -> None:
        """Update strategy state once after a committed result. Never write to the tracker."""
        ...


TorchVersion = Literal["2.7.1", "2.15.0"]
TORCH_VERSIONS: tuple[TorchVersion, ...] = get_args(TorchVersion)


TensorPath = tuple[str | int, ...]


Device = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class MutationConfig:
    """Milestone defaults. The two final settings apply only to Bandit."""

    seed: int = 42
    max_length: int = 5
    path_budget: int = 256
    parameter_budget: int = 32
    strategy: Literal["random", "greedy", "bandit"] = "bandit"
    guided: bool = True
    paths_per_target: int | None = None
    coverage_guidance: bool = True
    suffix_depth: Literal[1, 2, "full", "adaptive"] = "adaptive"


@dataclass(frozen=True)
class ReplayRecord:
    """Data for one retained group, scoped to the case, device and primary."""

    primary: TensorPath
    path: Path
    attempt_index: int
    params: PathParams
    states: Mapping[TensorPath, RepresentationState]
    reconstruction: Mapping[str, object]


@dataclass(frozen=True)
class Variant:
    """One complete replacement group with its successful attempt and replay data."""

    primary: TensorPath
    replacements: Mapping[TensorPath, torch.Tensor]
    attempt: AttemptRecord
    replay: ReplayRecord


@dataclass(frozen=True)
class MutationResult:
    """Completed search for a primary. Materialize groups one at a time."""

    variants: Iterable[Variant]
    report: CoverageReport
    replay_records: Mapping[tuple[Path, int], ReplayRecord]
    duplicate_of: Mapping[tuple[Path, int], tuple[Path, int]]
    attempts: Mapping[Path, tuple[AttemptRecord, ...]]
    guidance: tuple[GuidanceDecision, ...]
    strategy_error: str | None


@dataclass(frozen=True)
class TestCase:
    """One concrete Centaur input with stable corpus identity."""

    api: str
    corpus_id: str
    input_dict: Mapping[str, object]


@dataclass(frozen=True)
class MutationCase:
    """Apply one replacement group only in the indicated device branch."""

    original: TestCase
    device: Device
    variant: Variant


class RunJournal(Protocol):
    """Storage for one item. The Adapter and Engine own their record formats."""

    def load(self, key: tuple[str, ...]) -> Mapping[str, object] | None:
        """Return a committed snapshot or None. Raise IOError for corrupt evidence."""
        ...

    def entries(self) -> Iterator[tuple[tuple[str, ...], Mapping[str, object]]]:
        """Read a snapshot of committed entries once in durable sequence order.

        Exclude uncommitted tails. Raise IOError for a corrupt committed prefix.
        """
        ...

    def commit(self, key: tuple[str, ...], record: Mapping[str, object]) -> None:
        """Durably publish a record and its referenced artifacts before returning.

        Identical repeats have no effect. Raise ValueError on conflicting content
        and IOError on storage failure. Never advance progress on a failed write.
        """
        ...

    def progress(self, phase: str, key: tuple[str, ...]) -> None:
        """Signal actual progress for a phase. This never commits work."""
        ...


Mode = Literal["original", "gradient"]


Status = Literal["pass", "mismatch", "skipped"]


ReferenceKind = Literal["contiguous", "original"]


@dataclass(frozen=True)
class DeviceExecutionResult:
    """One attempted device execution. Save evidence even on error."""

    torch_version: TorchVersion
    device: Device
    mode: Mode
    reached_api: bool
    input_states: Mapping[TensorPath, RepresentationState]
    canonical_slots: Mapping[TensorPath, TensorPath]
    output: object
    input_grads: Mapping[TensorPath, torch.Tensor | None] | None
    environment: Mapping[str, object]
    rng: Mapping[str, object]
    return_code: int | None
    exception_message: str | None
    vjp_attempted: bool


@dataclass(frozen=True)
class ExecutionPair:
    """Reference and mutant for one mode. The Adapter supplies any exclusion reason."""

    reference: DeviceExecutionResult | None
    mutated: DeviceExecutionResult | None
    reference_kind: ReferenceKind | None
    skip_reason: str | None


@dataclass(frozen=True)
class ComparisonRequest:
    """A version and device are required even when both sides are missing."""

    api: str
    torch_version: TorchVersion
    device: Device
    primary: TensorPath
    forward: ExecutionPair
    backward: ExecutionPair
    upstream: Mapping[TensorPath, torch.Tensor] | None


@dataclass(frozen=True)
class ComparisonResult:
    """Evidence for one observation, including effective (rtol, atol) by tensor."""

    status: Status
    reason: str
    tolerances: Mapping[TensorPath, tuple[float, float]]
    differences: Mapping[TensorPath, str]


@dataclass(frozen=True)
class RepresentationResult:
    """Keep both decisions, including a backward mismatch on a forward pass."""

    device: Device
    forward: ComparisonResult
    backward: ComparisonResult


@dataclass(frozen=True)
class TestResult:
    """Centaur's unchanged return, actual executions and optional RO evidence."""

    case: TestCase | MutationCase
    oracle_result: object
    executions: tuple[DeviceExecutionResult, ...]
    duration: float
    request: ComparisonRequest | None
    representation_result: RepresentationResult | None


class CoverageView(Protocol):
    """The live read-only tracker interface exposed to search strategies."""

    def is_seen(self, path: Path) -> bool: ...
    def unseen_count(
        self,
        length: int,
        *,
        suffix: tuple[TransformationType, ...] = (),
        target: PathSpec | None = None,
    ) -> int: ...
    def requirements_of(self, path: Path) -> frozenset[CoverageRequirement]: ...
    def unattempted_requirements(
        self, phase: Phase = "forward"
    ) -> frozenset[CoverageRequirement]: ...
    def seen_classes(self) -> frozenset[RepresentationClass]: ...
    def report(self) -> CoverageReport: ...


def canonical(value: object) -> str:
    """Encode stable ordered coordinates for slots, seeds and representation IDs."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(value: object) -> bytes:
    """Hash the canonical JSON without truncating the seed."""
    return hashlib.sha256(canonical(value).encode("utf-8")).digest()


def seed_for(*parts: object) -> int:
    """Use distinct coordinates for each stochastic purpose."""
    return int.from_bytes(digest(parts), "big")


def representation_key(state: RepresentationState) -> tuple:
    """Identify a representation independently of allocation and autograd history."""
    return (
        state.shape,
        state.stride,
        state.storage_offset,
        str(state.dtype),
        str(state.device),
        str(state.layout),
        state.is_contiguous,
        state.is_channels_last_contiguous,
        state.is_channels_last_3d_contiguous,
        state.is_non_overlapping_and_dense,
        state.has_internal_overlap,
        state.is_conj,
        state.is_neg,
        state.is_pinned,
        state.is_view,
    )


def representation_hash(state: RepresentationState) -> str:
    """SHA-256 in the mirage-repr-v1 format. Tuple equality determines novelty."""
    return digest(["mirage-repr-v1", representation_key(state)]).hex()


def representation_class(state: RepresentationState) -> RepresentationClass:
    """Return the six class features specified in Coverage FR-2."""
    layout = next(
        (
            name
            for name, present in (
                ("contiguous", state.is_contiguous),
                ("channels_last", state.is_channels_last_contiguous),
                ("channels_last_3d", state.is_channels_last_3d_contiguous),
                ("dense", state.is_non_overlapping_and_dense),
            )
            if present
        ),
        "strided",
    )
    shape = state.shape
    return (
        layout,
        state.storage_offset > 0,
        any(
            n > 1 and stride == 0 for n, stride in zip(shape, state.stride, strict=True)
        ),
        any(
            n == 1 and state.stride[d] != math.prod(shape[d + 1 :])
            for d, n in enumerate(shape)
        ),
        (state.is_conj, state.is_neg),
        "scalar" if not shape else "empty" if 0 in shape else "regular",
    )
