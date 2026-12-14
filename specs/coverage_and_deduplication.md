# Coverage and Deduplication

One `CoverageTracker` serves one original case, device and primary tensor. It answers three questions independently. Has this ordered path been tried? Which transformations were reached during construction and forward execution? Does the validated primary have a new representation key or class?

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

**D1 — Recording evidence.** Validate the entire result before committing. Require an allowed distinct path within the effective limit, matching termination and interruption fields, and valid zero-based forward indices. Check phase order, backward descent, forward ascent, shared prefixes, actual branch charges, parameters and failures. Reject forward work after an incomplete preimage. Require a one-to-one ordered match between successful attempts and candidate indices, including their final states and parameters. Each must have every step in both directions, passed group validation and a primary key different from the original. With `trace_complete=False` allow a missing tail after the last witnessed step, including an empty trace. A retained success still needs complete evidence. Unobserved work after an interruption gets no credit.

For each attempt, map the recorded backward indices to operation names in the recorded order and do the same independently for the forward indices. Form node, pair and directed edge sets **before** taking the union across attempts. An inherited backward prefix is part of that branch's actual ancestry. Count the original work only once in costs. Never concatenate two traces, infer the other direction or fill a gap using `failed_step`. A missing index cannot establish an edge across it. Preparation, alias reconstruction, inspection and validation add no transformation visits.

- **Attempted** is the union of evidenced requirements across all reported attempts, including failures and crashes.
- **Succeeded** is the union across **all** validated branches, including duplicate keys and validated branches preceding an interruption. Later API eligibility and Oracle results do not change search coverage.
- Charge one path slot per result. `branches_used` counts actual one-step backward constructions. `forward_calls` counts entered transformation `apply` calls across attempts, including failing calls. For `trace_complete=False` label these costs and any affected aggregates as observed lower bounds. Count the issued path even when both observed costs are zero.
- Stage the per-candidate decisions in FR-2 against a temporary copy of the seen sets. Publish both phases, path identity, counters and novelty together. A malformed last candidate invalidates the entire write.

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

**D2 — Representation key.** Use the following ordered tuple. Format `dtype`, `device` and `layout` with `str`. All other entries retain their state values, including an explicit `"undetermined"` for uncertain internal overlap.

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

The key focuses on layout and view properties. Keep storage capacity, pointer alignments, relationships, `requires_grad`, `is_leaf` and `grad_fn_type` in the state for evidence. Storage size depends on the backing allocation. Alignments can depend on allocator choices. Relationships and `requires_grad` have separate validation rules. Autograd history alone cannot make a mutation new.

**D2 — Hash format.** `"mirage-repr-v1"` identifies the initial serialization of the representation key. It is a literal inside the hash input, associated with this field list and encoding. The pre-publication draft and its edits belong to the same initial specification. Only a later incompatible change to a **published** key or encoding requires a new format tag. Save the format with the experiment and compare only like formats.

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

Semantic equality uses tuple equality. The tracker may index by digest and compare keys within a bucket. `is_new` is true exactly when the primary key has never been registered. Evaluate candidates in `attempt_index` order against the original and all earlier registrations, including earlier candidates on the same path. Record the class independently, then insert both key and class before processing the next candidate. For a new key retain its complete group and replay data even when its class is known. For a duplicate retain the path, attempt and key evidence and link to the first occurrence. Keep no second variant or replay payload. A path producing only duplicates still succeeds.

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

**D3 — Aggregation.** For each phase and kind divide attempted and succeeded by that phase's possible count. Publish all twelve ratios with counts. All zero denominators give N/A. For an empty input both phases have zero possible requirements.

- `paths_attempted = len(per_path)`, and `paths_succeeded` counts rows with `valid_candidates > 0` independently of termination. Report each termination count and preserve individual attempt failures in execution evidence.
- For each row, `valid_candidates = new_keys + duplicate_keys` and `0 <= new_classes <= new_keys`. Sum row counts for all totals, including `unique_representations = sum(new_keys)` and `unique_classes = sum(new_classes)`. Include retained results before interruptions. A skipped posterior update does not undo discovery.
- `unique_representations / paths_attempted` measures keys per path and can exceed one. Record elapsed time separately so it never influences deterministic search.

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

The first row yields two keys per path. Start 0 fails validation and contributes no duplicate. The final row repeats a previously retained key in this fixture. Overall, three of four paths succeed, four candidates validate and three keys in two new classes remain. Construction attempts 3/3 nodes and succeeds on 2/3. Forward attempts and succeeds on 2/3. Both phases attempt and succeed on 1/3 pairs and 2/6 edges. E remains available for forward guidance.

For FR-2, two snapshots differing only in `is_leaf` and `grad_fn_type` yield the same key, digest and class. Changing a positive offset from 3 to 6 changes the key but preserves the class when all other fields are fixed. A changed `requires_grad` also leaves the key unchanged and fails the Registry’s separate semantic check.

**Additional acceptance cases.** On a fresh tracker with `max_length=3`, a single forward failure at index 1 of `(N, T, E)` counts N, T and N → T together with their unordered pair. E receives no forward credit. Two retries with forward evidence `[N]` and `[N, T]` cannot create N → N or T → E. A validation failure after complete execution grants attempted coverage for both phases and no success. A rejected second report leaves all totals unchanged. A lost worker with no surviving trace adds one attempted path, zero confirmed successes and no transformation visits. Mark both costs as lower bounds and omit the learning update.
