# Coverage and Deduplication

One `CoverageTracker` per original case, device and primary tracks ordered paths, construction and forward visits, and novelty of validated representation keys and classes separately.

## Requirements

### FR-0 — Coverage requirements

Under the [shared contracts](architecture.md#shared-contracts), a `Path` is a nonempty tuple of distinct transformations in forward order. Parameters, retries and failures in the [execution record](transformation_registry.md#fr-1--execute-path) do not change path identity.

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

For `k` allowed transformations and effective maximum `m`, each phase has `k` nodes if `m >= 1` and `k(k−1)/2` pairs and `k(k−1)` edges if `m >= 2`. Otherwise the respective counts are zero. Include inapplicable types. At `k = 40` and `m = 5`, 40 nodes, 780 pairs and 1,560 edges give 2,380 requirements per phase. Count representation diversity separately.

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

    def register_original(self, state: RepresentationState) -> None:
        """Seed key and class once before issuing paths. Reject repeats with ValueError."""
        ...

    def record_path(self, result: ExecutionResult) -> tuple[RepresentationRecord, ...]:
        """Commit one path and classify all validated candidates in DFS order.

        Require a registered original. Raise ValueError without mutation for
        invalid or repeated paths, impossible traces, inconsistent candidates,
        terminations or failures. Return one decision per candidate, possibly none.
        """
        ...

    def unseen_count(
        self,
        length: int,
        *,
        suffix: tuple[TransformationType, ...] = (),
        target: PathSpec | None = None,
    ) -> int:
        """Count unseen orders of this length ending in suffix, or orders of target.

        Empty suffix permits every ending. A target requires empty suffix
        and matching length. Raise ValueError for an out-of-range length,
        repeated or unknown types, incompatible arguments or an overlong suffix.
        """
        ...
```

**D1 — Recording evidence.** Before committing, validate the entire result.

- Require an allowed path of distinct types within the length limit and consistent termination and interruption fields. Check zero-based forward indices, phase order, backward descent, forward ascent, shared prefixes, branch charges, parameters and failures. Reject forward work on incomplete preimages.
- Match successes one-to-one with ordered candidate indices, final states and parameters. Each requires all steps in both directions, group validation and a changed primary key.
- With `trace_complete=False`, allow a missing tail or empty trace. Credit only observed work. Retained successes still require complete evidence.

Map recorded indices to operations in execution order. Build node, pair and edge sets **per attempt and phase** before taking unions. Include inherited backward prefixes in each branch but charge their work once. Never join traces, infer another direction, bridge gaps or infer visits from `failed_step`. Preparation, alias reconstruction, inspection and validation add no visits.

- **Attempted** includes all evidenced visits, even failures and crashes.
- **Succeeded** includes all validated branches, even duplicate keys and successes before interruption. API eligibility and Oracle results do not affect either count.
- Charge one path per result even at zero cost. `branches_used` counts one-step backward constructions and `forward_calls` counts entered `apply` calls across attempts, including failures. With `trace_complete=False`, report both and affected aggregates as lower bounds.
- Stage FR-2 decisions on temporary seen sets. Publish both phases, path identity, counters and novelty together. Any malformed candidate invalidates the entire write.

**D1 — Counting unseen paths.** Track counts by length, ordered suffix and canonical set. Each committed path increments one counter per suffix length and one for its set. For a suffix of size `d`, subtract seen paths from possible distinct prefixes.

$$
N(L,s)=\frac{(k-d)!}{(k-L)!}-\operatorname{seen}(L,s).
$$

For an exact target of size `L`, subtract its count from `L!`. Integer counts suffice without enumerating or storing all paths.

### FR-2 — Representation deduplication

```python
RepresentationClass = tuple[str, bool, bool, bool, tuple[bool, bool], str]


@dataclass(frozen=True)
class RepresentationRecord:
    """First occurrence of a key determines retention. A new class measures diversity."""

    attempt_index: int
    key: tuple
    representation_class: RepresentationClass
    is_new: bool
    is_new_class: bool


class CoverageTracker:  # continued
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

**D2 — Representation key.** Use this ordered tuple. Apply `str` to `dtype`, `device` and `layout`. Keep other values unchanged, including `"undetermined"` overlap.

```python
(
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
```

Keep storage capacity, pointer alignments, relationships, `requires_grad`, `is_leaf` and `grad_fn_type` as evidence outside the key. Allocation and autograd history alone cannot establish novelty. Validate relationships and `requires_grad` separately.

**D2 — Hash format.** Include the literal `"mirage-repr-v1"` in the hash input for this field list and encoding. Only incompatible changes after publication require a new tag. Save the format per experiment and compare like formats only.

```python
import hashlib
import json

payload = json.dumps(
    ["mirage-repr-v1", representation_key(state)],
    separators=(",", ":"),
    ensure_ascii=True,
    allow_nan=False,
).encode("utf-8")
digest = hashlib.sha256(payload).hexdigest()
```

Compare tuples for equality, even within digest buckets. In `attempt_index` order, set `is_new` only for keys absent from the original and all earlier registrations, including on this path. Check class novelty independently. Insert both before the next candidate.

- New key, even in a known class — retain the complete group and replay data.
- Duplicate — keep path, attempt, key and a link to the first occurrence without another variant or replay payload. A duplicate-only path still succeeds.

**D2 — Representation class.** Derive this ordered tuple solely from the key.

| Component | Definition |
| --- | --- |
| Layout kind | First matching label in order. `contiguous`, `channels_last`, `channels_last_3d` from their respective flags, then `dense` for non-overlapping dense, otherwise `strided`. |
| Offset | `storage_offset > 0` |
| Zero stride | Some axis of size greater than one has stride zero. |
| Singleton stride | Some axis of size one has stride different from the product of later sizes. The empty product is one. |
| Lazy bits | `(is_conj, is_neg)` |
| Shape kind | `scalar` for rank zero, `empty` for any zero extent, otherwise `regular`. |

Equal keys imply equal classes. Register the original primary's key and class before search. Neither contributes to diversity. Count only the primary.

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

**D3 — Aggregation.** Report counts and all twelve ratios. For each phase and kind divide attempted and succeeded by possible requirements. Use N/A for zero denominators, including both phases on empty input.

- `paths_attempted = len(per_path)`. Count rows with `valid_candidates > 0` toward `paths_succeeded` regardless of termination. Report termination counts and retain attempt failures.
- Per row, `valid_candidates = new_keys + duplicate_keys` and `0 <= new_classes <= new_keys`. Sum rows for totals, including `unique_representations = sum(new_keys)` and `unique_classes = sum(new_classes)`. Retain discoveries before interruption even without a posterior update.
- `unique_representations / paths_attempted` can exceed one. Record elapsed time separately from deterministic search.

## Invariants

- **INV-FR1-1, INV-FR1-2.** Each path has one record regardless of outcome. Invalid writes leave the tracker unchanged.
- **INV-FR2-1 to INV-FR2-3.** Only first registrations count as new. A new class implies a new key. Identity and class are stable across processes for the same state.
- **INV-FR3-1 to INV-FR3-3.** Within each phase, succeeded requirements are a subset of attempted requirements. Counts grow monotonically. All queries are read-only and deterministic.

## End-to-end example

Take a fresh primary with `max_length=2` and allowed types `NARROW` (N), `TRANSPOSE` (T) and `EXPAND` (E). Call `register_original` once and `record_path` once per row. This fixture supplies execution traces, including the [three N attempts](transformation_registry.md#invariants-and-end-to-end-example).

| Path | Construction | Forward | Valid candidates | Duplicate keys | New keys | New classes |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| N | N three times | N three times | 2 | 0 | 2 | 1 |
| N → E | E fails at index 1 | None | 0 | 0 | 0 | 0 |
| N → T | T → N | N → T | 1 | 0 | 1 | 1 |
| T → N | N → T | T → N | 1 | 1 | 0 | 0 |

Start 0 fails validation without counting as a duplicate. The last row repeats a retained key. Three of four paths succeed, yielding four validated candidates and three keys in two new classes. Construction attempts 3/3 nodes and succeeds on 2/3. Forward attempts and succeeds on 2/3. Both phases attempt and succeed on 1/3 pairs and 2/6 edges. E remains available for forward guidance.

For FR-2, changing only `is_leaf` and `grad_fn_type` preserves key, digest and class. Changing only the positive offset from 3 to 6 changes the key but preserves the class. Changing `requires_grad` preserves the key but fails Registry validation.

**Additional acceptance cases.** Use a fresh tracker with `max_length=3`.

- A forward failure at index 1 of `(N, T, E)` credits N, T, their pair and N → T only. Retries `[N]` and `[N, T]` cannot create N → N or T → E.
- Failed validation after full execution grants attempts in both phases without success. Rejecting a second report leaves totals unchanged.
- A lost worker without a trace adds one attempted path, zero confirmed successes and no visits. Mark both costs as lower bounds and skip learning.
