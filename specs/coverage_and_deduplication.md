# Coverage and Deduplication

# Requirement

## Purpose

Coverage & Deduplication keeps, for each input tensor, a record of the paths that have been run and the tensors they produced. It measures how much of the transformation space has been tried as node, pair, and edge coverage, prevents any path from being run twice, and judges whether each produced representation is new, both exactly (by hash) and in kind (by representation class).

## Functional Requirements

### FR-0 — Common setting

#### Interface

```python
# From the State Model spec: RepresentationState, TransformationType
# From the Path Explorer spec: Path

CoverageRequirement = (
    tuple[Literal["node"], TransformationType]
    | tuple[Literal["pair"], TransformationType, TransformationType]
    | tuple[Literal["edge"], TransformationType, TransformationType]
)
"""A test requirement in the graph-coverage sense, where transformations are nodes and "t2 immediately follows t1 in a path" is an edge t1 -> t2, plus unordered pairs in the sense of pairwise combinatorial testing. Describes which transformations have been used, not tensor states:
("node", t): t appears in a path.
("pair", t1, t2): t1 and t2 both appear in a path, in any positions; t1's name sorts before t2's.
("edge", t1, t2): t2 immediately follows t1 in a path."""

PathOutcome = Literal["succeeded", "failed", "crashed"]
"""succeeded: B was produced and inspected.
	 failed: execute_path raised ValueError, which just simply means a certain combination can't work
   crashed: any other exception from execute_path, or inspect_tensor rejected B, which refers to real error or bugs"""
```

### FR-1 — [Path deduplication]

Record each executed path with its outcome, and report whether a path has been recorded.

#### Interface

```python
class CoverageTracker:
    """Coverage and deduplication records for one input tensor; create one per input."""

    def __init__(
        self, transforms: Sequence[TransformationType], max_length: int
    ) -> None:
        """Args:
                transforms: All transformations paths may use.
                max_length: Maximum path length; "pair" and "edge" requirements exist only if >= 2.

        Raises: ValueError if transforms is empty or has duplicates, or max_length < 0.
        """

    def is_seen(self, path: Path) -> bool:
        """Returns: Whether path has been recorded, whatever its outcome."""

    def record_path(
        self,
        path: Path,
        outcome: PathOutcome,
        reason: str | None = None,
        failed_step: int | None = None,
    ) -> None:
        """Record an executed path and mark its requirements attempted, and also succeeded if outcome is "succeeded". If failed_step is given, only the requirements of path[:failed_step + 1], the steps that were reached, are marked attempted.

        Args:
                reason: Required for "failed" and "crashed"; must be None for "succeeded".
                failed_step: Index in path of the failing transformation, if known; must be
                        None for "succeeded".

        Raises: ValueError if path was already recorded, is empty, is longer than max_length, repeats or names an unknown transformation, reason does not match outcome, or failed_step is out of range or given for "succeeded".
        """
```

### FR-2 — [Representation Deduplication]

Record the representation of each produced tensor, and report whether its exact representation (compared by hash) and its representation class are new for this input.

#### Interface

```python
RepresentationClass = tuple
"""An abstraction of a RepresentationState, coarser than representation_key, used to judge whether a representation is new in kind."""


@dataclass(frozen=True)
class RepresentationRecord:
    """Attributes:
    is_new: No recorded state has the same representation_key; the caller keeps B.
    is_new_class: No recorded state has the same representation_class.
    """

    is_new: bool
    is_new_class: bool


class CoverageTracker:  # (continued)
    def add_representation(
        self, state: RepresentationState, path: Path | None
    ) -> RepresentationRecord:
        """Record state, and report whether its key and its class are new for this input.

        Args:
                path: The path, recorded as "succeeded", that produced state; None for
                        the original input.

        Returns: Whether state's representation_key and representation_class are new.

        Raises: ValueError if path is not recorded as "succeeded", or a representation was already added for path (or for the original input, when path is None).
        """


def representation_key(state: RepresentationState) -> tuple:
    """The fields of state that identify its representation, in the order listed in the Design, with dtype, device, and layout as strings. Excludes storage_nbytes, data_ptr_alignment, storage_data_ptr_alignment, and relationships."""


def representation_hash(state: RepresentationState) -> str:
    """Lowercase hex SHA-256 digest of representation_key(state), serialized as
    defined in the Design. The tracker compares representations by this hash."""


def representation_class(state: RepresentationState) -> RepresentationClass:
    """(layout kind, storage_offset > 0, has a zero stride, has a size-1 dim with a non-canonical stride, conj/neg bit, degenerate shape) of state; each component is defined in the Design."""
```

### FR-3 — [Coverage Report]

Report the coverage requirements of a path, the requirements not yet covered by any recorded path, and a summary of the exploration so far.

#### Interface

```python
@dataclass(frozen=True)
class CoverageReport:
    """Attributes:
    nodes_total, pairs_total, edges_total: All "node" / "pair" / "edge" requirements
            within max_length, including those using transformations that never apply
            to this input.
    nodes_attempted, nodes_succeeded, pairs_attempted, pairs_succeeded,
    edges_attempted, edges_succeeded: Requirements of each kind covered by any
            recorded path / by a path recorded as "succeeded".
    paths_attempted, paths_succeeded: Number of recorded paths / of those recorded as "succeeded".
    unique_representations, unique_classes: Representation keys / classes added as new, excluding the input's own.
    failures: Each "failed" or "crashed" path with its outcome and reason, in record order.
    """

    nodes_total: int
    nodes_attempted: int
    nodes_succeeded: int
    pairs_total: int
    pairs_attempted: int
    pairs_succeeded: int
    edges_total: int
    edges_attempted: int
    edges_succeeded: int
    paths_attempted: int
    paths_succeeded: int
    unique_representations: int
    unique_classes: int
    failures: tuple[tuple[Path, PathOutcome, str], ...]


class CoverageTracker:  # (continued)
    def requirements_of(self, path: Path) -> frozenset[CoverageRequirement]:
        """The requirements a path covers.

        Returns: One "node" requirement per element, one "pair" requirement per two elements, and one "edge" requirement per two adjacent elements. Does not require path to be recorded.

        Raises: ValueError if path is empty, is longer than max_length, or repeats or names an unknown transformation.
        """

    def unattempted_requirements(self) -> frozenset[CoverageRequirement]:
        """Collect the requirements not yet attempted, for choosing future PathSpecs.

        Returns: All requirements within max_length not covered by any recorded path.
        "pair" and "edge" requirements exist only if max_length >= 2."""

    def report(self) -> CoverageReport:
        """Returns: A summary computed from the records so far; does not change them."""
```

## Constraints & Invariants (Optional)

INV-FR1-1 — Single Record: A path is recorded at most once. is_seen(path) is True if and only if the path has been recorded.

INV-FR1-2 — All or Nothing: If record_path or add_representation raises ValueError, the tracker stays exactly as it was.

INV-FR2-1 — First Is New: A representation_key is reported as new only the first time it is added; the same holds for a representation_class. The input's own representation is added first, so nothing that matches it is ever new.

INV-FR2-2 — Class Implies Key: Two states with the same key always have the same class. So a state with a new class always has a new key.

INV-FR2-3 — Stable Keys: The key, its hash, and the class depend only on the state's values, not on object identity or memory addresses. The same state gives the same key, hash, and class in every process.

INV-FR3-1 — Requirement Status: A requirement is attempted once a recorded path covers it within the steps the path reached (the whole path, unless a failed_step was given), and succeeded once a succeeded path covers it. A succeeded requirement is always attempted.

INV-FR3-2 — Only Grows: Recorded paths, attempted requirements, keys, and classes are never removed. So unattempted_requirements can only shrink.

INV-FR3-3 — Read-Only Queries: is_seen, requirements_of, unattempted_requirements, and report never change the tracker. The same sequence of calls gives the same results in every process.

# **Design**

## Summary

Each input tensor gets its own tracker, which records two things: the paths that have been run, and the tensors they produced.

For paths, it remembers every path to ensure that none is run twice, and it measures coverage by how many requirements it has covered. Requirements are which transformations have been used, which pairs of them have appeared together in a path, and which have appeared next to each other in a given order (e.g. NARROW → TRANSPOSE). A failed attempt still counts as tried up to the step that failed, so transformations that never apply are not retried, while steps after the failure stay untried.

For tensors, it compares representations at two levels of detail. An exact fingerprint, a SHA-256 hash of the fields that affect how PyTorch handles the tensor, decides whether a new tensor is kept. A coarser layout category, representation_class, which groups tensors by a few layout properties, decides whether the tensor counts as a new kind for this input; the bandit strategy is rewarded when it does.

## **Architecture Overview**

```mermaid
flowchart LR
    PE[["PathExplorer"]]
    K["representation_key()<br/>representation_hash()<br/>representation_class()"]

    subgraph CT["CoverageTracker (one per input)"]
        direction LR
        FR1["FR-1<br/>record_path()<br/>is_seen()"]
        FR2["FR-2<br/>add_representation()"]
        FR3["FR-3<br/>requirements_of()<br/>unattempted_requirements()<br/>report()"]
        FR1 -->|"succeeded paths"| FR2
        FR1 -->|"attempted requirements"| FR3
        FR2 -->|"hashes, classes"| FR3
    end

    PE -->|"path, outcome"| FR1
    PE -->|"RepresentationState"| FR2
    K -->|"hash, class"| FR2
    FR1 -.->|"is_seen"| PE
    FR2 -->|"RepresentationRecord"| PE
    FR3 -->|"requirements, CoverageReport"| PE
```

PathExplorer is the only caller. FR-1 records paths and marks the requirements they cover; FR-2 accepts a representation only for a path recorded as "succeeded", and computes its hash and class with the module-level functions; FR-3 answers queries from what FR-1 and FR-2 recorded.

## End-to-End Example

The calls below are the ones PathExplorer makes for one input A (2×3, float32, contiguous).

```python
T = TransformationType
tracker = CoverageTracker([T.NARROW, T.SELECT, T.TRANSPOSE], max_length=2)
# 3 "node" + 3 "pair" + 6 "edge" requirements

tracker.add_representation(state_a, None)  # the input itself

tracker.record_path((T.TRANSPOSE,), "succeeded")
tracker.add_representation(state_b1, (T.TRANSPOSE,))
# RepresentationRecord(is_new=True, is_new_class=True): transposed, offset 0

tracker.record_path((T.NARROW, T.TRANSPOSE), "succeeded")
tracker.add_representation(state_b2, (T.NARROW, T.TRANSPOSE))
# RepresentationRecord(is_new=True, is_new_class=True): transposed, offset > 0

tracker.record_path((T.TRANSPOSE, T.NARROW), "succeeded")
tracker.add_representation(state_b3, (T.TRANSPOSE, T.NARROW))
# RepresentationRecord(is_new=True, is_new_class=False): other strides, same class as B2

tracker.record_path((T.SELECT,), "failed", reason="no applicable params")

tracker.is_seen((T.TRANSPOSE,))  # True
tracker.unattempted_requirements()
# {("pair", NARROW, SELECT), ("pair", SELECT, TRANSPOSE),
#  ("edge", NARROW, SELECT), ("edge", SELECT, NARROW),
#  ("edge", SELECT, TRANSPOSE), ("edge", TRANSPOSE, SELECT)}
tracker.report()
# nodes_total=3, nodes_attempted=3, nodes_succeeded=2,
# pairs_total=3, pairs_attempted=1, pairs_succeeded=1,
# edges_total=6, edges_attempted=2, edges_succeeded=2,
# paths_attempted=4, paths_succeeded=3, unique_representations=3, unique_classes=2,
# failures=(((SELECT,), "failed", "no applicable params"),)
```

B3 is kept because its exact representation is new, but it earns no reward for the strategy because its class is not. SELECT counts as attempted but not succeeded, since its only path failed.

## Implementation

### D1 — Path Deduplication

**Related Requirements:** FR-0, FR-1

#### Execution Flow

```mermaid
flowchart LR
    A["record_path()"] --> B{"arguments valid?"}
    B -- no --> X["raise ValueError"]
    B -- yes --> C["record path"]
    C --> D["mark requirements<br/>attempted<br/>(up to failed_step)"]
    D --> E{"succeeded?"}
    E -- yes --> F["mark requirements<br/>succeeded"]
    E -- no --> R["return"]
    F --> R
```

### D2 — Representation Deduplication

**Related Requirements:** FR-2

#### Data Structures and Algorithms

`representation_key` reads these fields with `getattr`, in this order, and converts dtype, device, and layout with `str()` (e.g. "torch.float32", "cuda:0", "torch.strided"):

`shape`, `stride`, `storage_offset`, `dtype`, `device`, `layout`, `is_contiguous`, `is_channels_last_contiguous`, `is_channels_last_3d_contiguous`, `is_non_overlapping_and_dense`, `has_internal_overlap`, `is_conj`, `is_neg`, `is_pinned`, `is_view`, `requires_grad`, `is_leaf`, `grad_fn_type`

The excluded fields: `storage_nbytes` depends on the size of C, not on the view; the two alignments depend on the addresses the allocator returns, which can differ between runs; `relationships` describe other tensors.

`representation_hash` serializes `["mirage-repr-v1", representation_key(state)]` with `json.dumps(..., separators=(",", ":"), ensure_ascii=True, allow_nan=False)`, encodes it as UTF-8, and returns `hashlib.sha256(...).hexdigest()`. The version string is changed whenever the field list changes, so hashes from different versions never match. The tracker keeps the hashes and the classes of added states in sets; SHA-256 collisions are assumed not to occur.

`representation_class` returns a tuple of six components, all computed from fields that the key keeps, so INV-FR2-2 holds:

| Component     | Value                                                                                                                                                      |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| layout kind   | "contiguous" if is_contiguous; else "channels_last" or "channels_last_3d" if that flag holds; else "dense" if is_non_overlapping_and_dense; else "strided" |
| offset        | storage_offset > 0                                                                                                                                         |
| zero stride   | some dimension of size greater than 1 has stride 0                                                                                                         |
| size-1 stride | some dimension of size 1 has a stride other than the product of the later sizes                                                                            |
| lazy bits     | (is_conj, is_neg)                                                                                                                                          |
| shape kind    | "scalar" if ndim is 0; else "empty" if some size is 0; else "regular"                                                                                      |

The layout flags are checked in that order, so a tensor that is both contiguous and channels-last, such as one with C = 1, counts as contiguous.

#### Execution Flow

```mermaid
flowchart LR
    A["add_representation()"] --> B{"arguments valid?"}
    B -- no --> X["raise ValueError"]
    B -- yes --> C["compute hash and class"]
    C --> D["record = (hash new?,<br/>class new?)"]
    D --> E["add hash, class, path"]
    E --> R["return record"]
```

#### Internal Interfaces (Optional)

```python
class CoverageTracker:  # (continued)
    _hashes: set[str]  # hashes of added states, the input's own included
    _classes: set[
        RepresentationClass
    ]  # classes of added states, the input's own included
    _represented: set[
        Path | None
    ]  # paths that already have a representation; None for the input
```

#### Dependencies (Optional)

- RepresentationState: the fields above, as the State Model spec defines them. If the State Model adds or changes a field that affects the representation, update the field list and the version string together.

### D3 — Coverage Report

**Related Requirements:** FR-3

#### Execution Flow

```mermaid
flowchart LR
    A["report()"] --> B["count requirements<br/>and paths"]
    B --> C["count new hashes<br/>and classes"]
    C --> D["collect failures<br/>in record order"]
    D --> R["return CoverageReport"]
```

## References (Optional)

- Introduction to Software Testing, 2nd ed. (Ammann & Offutt, Cambridge University Press, 2017) → node and edge coverage as test requirements (Chapter 7, Graph Coverage); CoverageRequirement follows these definitions.
- COMET: Coverage-guided Model Generation For Deep Learning Library Testing (TOSEM 2023) → its layer sequence coverage over adjacent layer pairs corresponds to "edge" requirements here. COMET counts only the pairs that can occur, whereas `edges_total` here counts every ordered pair, including those that never apply to the input.
- A Survey of Combinatorial Testing (Nie & Leung, ACM Computing Surveys 2011) → combinatorial interaction testing; the "pair" requirements apply its 2-way case to which transformations appear together in a path.
- DeepHyperion: Exploring the Feature Space of Deep Learning-Based Systems through Illumination Search (ISSTA 2021) → grouping inputs into cells of a feature map; representation_class groups representations the same way, by a few discrete features.
