# Coverage and Deduplication

One `CoverageTracker` serves one primary tensor. It answers three questions independently. Has this ordered path been tried? Which transformations were reached during construction and forward execution? Does the validated primary have a new representation key or class?

## Requirements

### FR-0 — Coverage requirements

Use the [shared contracts](architecture.md#shared-contracts). A `Path` is a nonempty tuple of distinct transformations in forward order. Parameters, retries and failures belong to the [execution record](transformation_registry.md#fr-1--execute-path). They do not create new path identities.

```python
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Phase = Literal["construction", "forward"]
CoverageRequirement = (
    tuple[Literal["node"], TransformationType]
    | tuple[Literal["pair"], TransformationType, TransformationType]
    | tuple[Literal["edge"], TransformationType, TransformationType]
)
```

| Requirement | Evidence in one phase of one branch |
| --- | --- |
| `("node", t)` | The operation `t` was entered, including a known failing step. |
| `("pair", a, b)` | Both were reached in that branch and phase. Sort by enum value, irrespective of execution order. |
| `("edge", a, b)` | An observed execution of `b` immediately followed `a` in that phase. Require adjacent path indices in that phase's direction. |

For `k` allowed transformations and effective maximum `m`, each phase has `k` possible nodes when `m >= 1`, otherwise zero. It has `k(k−1)/2` pairs and `k(k−1)` edges when `m >= 2`, otherwise zero. Include transformations inapplicable to this particular tensor. At `k = 40` and `m = 5` this gives 40 nodes, 780 pairs and 1,560 edges, or 2,380 requirements per phase. These measure transformation usage. Keep tensor diversity in the representation counts.

### FR-1 — Path deduplication

```python
class CoverageTracker:
    """Single-writer tracker initialized by the Path Explorer for one primary."""

    def __init__(
        self, transforms: Sequence[TransformationType], max_length: int
    ) -> None:
        """Use the effective length. Raise ValueError for empty or duplicate
        transforms, unknown types or length outside 0..min(5, len(transforms)).
        """
        ...

    def is_seen(self, path: Path) -> bool:
        """Return whether this ordered path has a committed outcome."""
        ...

    def record_path(self, result: ExecutionResult) -> None:
        """Commit one path and its reached steps, outcomes and costs.

        Raise ValueError without mutation for an invalid or repeated path,
        impossible trace, mismatched outcome fields or invalid failure record.
        """
        ...

    def unseen_count(
        self, length: int, *, suffix: tuple[TransformationType, ...] = (), target: PathSpec | None = None
    ) -> int:
        """Count unseen orders of this length ending in suffix, or orders of target.

        Empty suffix permits every ending. A target requires empty suffix
        and matching length. Raise ValueError for an out-of-range length,
        repeated or unknown types, incompatible arguments or an overlong suffix.
        """
        ...
```

**D1 — Recording evidence.** Validate the entire result before committing. Require an allowed distinct path within the effective limit, matching status and payload, and valid zero-based forward indices. Check phase order, backward descent, forward ascent, correspondence of shared prefixes and branch counts, and consistency of parameters and failures. Reject contradictory evidence such as forward work after an incomplete preimage or a success with a missing step. A successful attempt has every index in both directions and passes all validation. Unobserved work after an interruption gets no credit.

For each attempt, map the recorded backward indices to operation names in the recorded order and do the same independently for the forward indices. Form node, pair and directed edge sets **before** taking the union across attempts. An inherited backward prefix is part of that branch's actual ancestry. Count the original work only once in costs. Never concatenate two traces, infer the other direction or fill a gap using `failed_step`. A missing index cannot establish an edge across it. Preparation, alias reconstruction, inspection and validation add no transformation visits.

- **Attempted** is the union of evidenced requirements across all reported attempts, including failures and crashes.
- **Succeeded** is the union of requirements from the final validated branch of each successful path, including paths whose key was already recorded.
- A path consumes one path slot. Branch cost is `branches_used`. Actual forward calls are counted across retries. Preserve partial cost evidence and failure details, including the phase and failed index where known.

**D1 — Counting unseen paths.** Maintain counts by length, by ordered suffix and by canonical transformation set. Each committed path increments one counter per suffix length and one for its set. For a fixed suffix of size `d`, subtract the matching recorded count from the number of possible distinct prefixes.

$$
N(L,s)=\frac{(k-d)!}{(k-L)!}-\operatorname{seen}(L,s).
$$

For an exact target of size `L` subtract its recorded count from `L!`. Use integer counts. The tracker can answer queries without enumerating or storing all possible paths.

### FR-2 — Representation deduplication

```python
RepresentationClass = tuple[str, bool, bool, bool, tuple[bool, bool], str]


@dataclass(frozen=True)
class RepresentationRecord:
    """First occurrence of a key determines retention. A new class measures diversity."""

    is_new: bool
    is_new_class: bool


class CoverageTracker:  # continued
    def add_representation(
        self, state: RepresentationState, path: Path | None
    ) -> RepresentationRecord:
        """Register the original with None first, then each successful primary once.

        Raise ValueError without mutation for an out-of-order baseline, an
        unrecorded or unsuccessful path, a different state from the validated
        primary or a second registration for the same path or baseline.
        """
        ...

    def seen_classes(self) -> frozenset[RepresentationClass]:
        """Return all observed classes for this primary, including the baseline."""
        ...


def representation_key(state: RepresentationState) -> tuple:
    """Return the ordered identity fields from D2. Both Registry and tracker use it."""
    ...


def representation_hash(state: RepresentationState) -> str:
    """Return the lowercase hex SHA-256 digest of the D2 serialization."""
    ...


def representation_class(state: RepresentationState) -> RepresentationClass:
    """Return the six D2 features for class counts and strategy observations."""
    ...
```

**D2 — Representation key.** Use the following ordered tuple. Format `dtype`, `device` and `layout` with `str`. All other entries retain their state values, including an explicit `"undetermined"` for uncertain internal overlap.

```python
(
    state.shape, state.stride, state.storage_offset,
    str(state.dtype), str(state.device), str(state.layout),
    state.is_contiguous, state.is_channels_last_contiguous,
    state.is_channels_last_3d_contiguous, state.is_non_overlapping_and_dense,
    state.has_internal_overlap, state.is_conj, state.is_neg,
    state.is_pinned, state.is_view,
)
```

The key focuses on layout and view properties. Keep storage capacity, pointer alignments, relationships, `requires_grad`, `is_leaf` and `grad_fn_type` in the state for evidence. Storage size depends on the backing allocation. Alignments can depend on allocator choices. Relationships and `requires_grad` have separate validation rules. Autograd history alone cannot make a mutation new.

**D2 — Hash format.** `"mirage-repr-v1"` identifies the initial serialization of the representation key. It is a literal inside the hash input, associated with this field list and encoding. The pre-publication draft and its edits belong to the same initial specification. Only a later incompatible change to a **published** key or encoding requires a new format tag. Save the format with the experiment and compare only like formats.

```python
import hashlib
import json

payload = json.dumps(
    ["mirage-repr-v1", representation_key(state)],
    separators=(",", ":"), ensure_ascii=True, allow_nan=False,
).encode("utf-8")
digest = hashlib.sha256(payload).hexdigest()
```

Semantic equality uses tuple equality. The tracker may index by digest and compare keys within a bucket. `is_new` is true exactly when the primary key has never been registered. A successful path returning a previously discovered key remains successful.

**D2 — Representation class.** Use this tuple in order. Its fields depend only on the key.

| Component | Definition |
| --- | --- |
| Layout kind | First matching label in order. `contiguous`, `channels_last`, `channels_last_3d` from their respective flags, then `dense` for non-overlapping dense, otherwise `strided`. |
| Offset | `storage_offset > 0` |
| Zero stride | Some axis of size greater than one has stride zero. |
| Singleton stride | Some axis of size one has stride different from the product of later sizes. The empty product is one. |
| Lazy bits | `(is_conj, is_neg)` |
| Shape kind | `scalar` for rank zero, `empty` for any zero extent, otherwise `regular`. |

A tensor that is contiguous in multiple formats takes the first matching label. An equal key always implies an equal class. The original input registers both before exploration but contributes zero to each reported diversity count. Only the primary participates in these counts.

### FR-3 — Coverage report

```python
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
class CoverageReport:
    """One primary's cumulative totals, excluding baseline novelty."""

    construction: PhaseCoverage
    forward: PhaseCoverage
    paths_attempted: int
    paths_succeeded: int
    branches_used: int
    forward_calls: int
    unique_representations: int
    unique_classes: int
    failures: tuple[tuple[Path, PathOutcome, FailureInfo], ...]


class CoverageTracker:  # continued
    def requirements_of(self, path: Path) -> frozenset[CoverageRequirement]:
        """Return hypothetical requirements of this complete ordered sequence.

        Raise ValueError for an empty, overlong, repeated or unknown sequence.
        The path need not be recorded. This query never grants coverage.
        """
        ...

    def unattempted_requirements(
        self, phase: Phase = "forward"
    ) -> frozenset[CoverageRequirement]:
        """Return possible requirements minus observed attempts for this phase.

        Raise ValueError for an unknown phase. Explorer guidance uses forward.
        """
        ...

    def report(self) -> CoverageReport:
        """Return a snapshot including unsuccessful paths in commit order."""
        ...
```

**D3 — Aggregation.** For each phase and kind report the cardinalities of possible, attempted and succeeded sets. For a zero denominator retain zero counts and omit the coverage ratio. Path failures list terminal causes. Retain individual attempt failures in the execution evidence, even when a subsequent branch succeeds. Report elapsed time separately in experiment records so it never influences deterministic search.

## Invariants

- **INV-FR1-1, INV-FR1-2.** Each path has one record regardless of outcome. Invalid writes leave the tracker unchanged.
- **INV-FR2-1 to INV-FR2-3.** Only first registrations count as new. A new class implies a new key. Identity and class are stable across processes for the same state.
- **INV-FR3-1 to INV-FR3-3.** Within each phase, succeeded requirements are a subset of attempted requirements. Counts grow monotonically. All queries are read-only and deterministic.

## End-to-end example

Take a fresh primary, `max_length=2` and allowed types `NARROW` (N), `TRANSPOSE` (T) and `EXPAND` (E). The Explorer registers the original state, calls `record_path(result)` once per row and calls `add_representation(result.state, result.path)` for successes only. The following is a tracker fixture using supplied execution evidence.

| Forward path | Construction reached | Forward reached | Outcome | New key / class |
| --- | --- | --- | --- | --- |
| N → E | E fails at index 1 | None | Failed | — |
| T | T | T | Succeeded | Yes / yes |
| N → T | T → N | N → T | Succeeded | Yes / yes |
| T → N | N → T | T → N | Succeeded | Yes / no |

Each phase has three possible nodes, three pairs and six directed edges. Construction attempts three nodes. Forward attempts only N and T. Both phases have one attempted pair and two attempted edges, all successful. The tracker reports four paths attempted, three succeeded, three new keys and two new classes. E remains unattempted in forward guidance. The path N → E is already seen.

For FR-2, two snapshots differing only in `is_leaf` and `grad_fn_type` yield the same key, digest and class. Changing a positive offset from 3 to 6 changes the key but preserves the class when all other fields are fixed. A changed `requires_grad` also leaves the key unchanged and fails the Registry’s separate semantic check.

**Additional acceptance cases.** On a fresh tracker with `max_length=3`, a single forward failure at index 1 of `(N, T, E)` counts N, T and N → T together with their unordered pair. E receives no forward credit. Two retries with forward evidence `[N]` and `[N, T]` cannot create N → N or T → E. A validation failure after complete execution grants attempted coverage for both phases and no success. A rejected second report leaves all totals unchanged.
