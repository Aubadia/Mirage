# Path Explorer

# Requirement

## Purpose

Path Explorer proposes the paths, i.e. ordered sequences of transformations, for the Transformation Registry to execute on one input tensor. It delegates the choice of each target to a pluggable `TargetStrategy`, expands the target into paths, and forwards each execution result to Coverage & Deduplication. It does not execute paths or inspect tensors.

## Functional Requirements

### FR-0 — Common setting

```python
# From the State Model spec: RepresentationState, TransformationType, PathSpec
# From the Coverage & Deduplication spec: CoverageTracker, PathOutcome

Path = tuple[TransformationType, ...]
"""Transformations applied, in order, to the contiguous preimage C to obtain B;
non-empty, no transformation appears twice. Concrete params are chosen by the Registry."""

ContextKey = tuple[int, bool, bool, bool]
"""(min(ndim, 5), has a size-1 dim, is complex, has no elements) of an input tensor.
Inputs are grouped by ContextKey, e.g. (3, True, True, False), and each group keeps
its own bandit statistics; different groups do not share Thompson sampling
distributions."""


def context_of(state: RepresentationState) -> ContextKey:
    """Transfer RepresentationState into ContextKey"""
```

### FR-1 — [Generate target]

Choose the next PathSpec for the current input by delegating to a `TargetStrategy`.

#### Interface

```python
@dataclass(frozen=True)
class TargetContext:
    """What a strategy may read when proposing a target for one input. (Especially for Contextual Multi-Armed Bandit)

    Attributes:
            initial: Representation state of the input tensor A.
            context: context_of(initial).
            seed: The explorer's seed for this input; strategies derive their random choices from it.
            transforms: Transformations a target may use, sorted.
            max_length: Effective maximum number of transformations in a target.
            tracker: This input's coverage and deduplication records; read only.
    """

    initial: RepresentationState
    context: ContextKey
    seed: int
    transforms: tuple[TransformationType, ...]
    max_length: int
    tracker: CoverageTracker


@dataclass(frozen=True)
class Observation:
    """The result of executing one proposed path.

    Attributes:
            new_class: Whether B's representation class is new for this input;
                    None unless outcome is "succeeded".
            failed_step: Index in path of the failing transformation, if known.
    """

    path: Path
    outcome: PathOutcome
    new_class: bool | None
    failed_step: int | None = None


class TargetStrategy(Protocol):
    """Chooses targets. One strategy object may serve many inputs."""

    def propose(self, ctx: TargetContext) -> PathSpec | None:
        """Return a non-empty target whose transformations are distinct, all in ctx.transforms, at most ctx.max_length in number, and that has at least one ordering not
        ctx.tracker.is_seen; or None if no such target exists. Given the same strategy state and the same ctx, return the same result."""

    def observe(self, ctx: TargetContext, obs: Observation) -> None:
        """Update the strategy's state with one execution result."""


class PathExplorer:
    """Proposes paths for one input tensor; create one explorer per input.
    The strategy may be shared across explorers."""

    tracker: CoverageTracker  # created by the explorer; read by callers for reports

    def __init__(
        self,
        initial: RepresentationState,
        transforms: Sequence[TransformationType],
        strategy: TargetStrategy,
        seed: int,
        max_length: int = 3,
        paths_per_target: int | None = None,
        guided: bool = True,
    ) -> None:
        """Create the tracker with the effective max length, which is max_length,
        but 1 if initial is 0-dim and 0 (no paths) if it has no elements, and record
        initial as the input's own representation.

        Args:
                seed: Passed to the strategy as TargetContext.seed. Give each input a different seed, e.g. derived from its test case and parameter name.
                paths_per_target: The most paths taken from one target; None for no limit.
                        Used only when guided is True.
                guided: If True, paths are ordered and taken by coverage (FR-2). If False,
                        one unseen ordering of each target is chosen at random, for the Random
                        baseline.

        Raises: ValueError if transforms is empty or has duplicates, max_length
                is less than 1, or paths_per_target is less than 1.
        """

    def next_target(self) -> PathSpec | None:
        """The strategy's proposal for this input, checked against INV-FR1-1.

        Returns: None if the strategy returns None or the effective max length is 0.

        Raises: ValueError if the strategy's proposal does not satisfy INV-FR1-1.
        """
```

### FR-2 — [Generate path]

Expand a target from FR-1 into paths: every ordering of its transformations not yet recorded in the tracker, with orderings covering more unattempted requirements first, then in the seeded order. `next_path` keeps taking the first such path from the current target while it still covers an unattempted requirement and fewer than `paths_per_target` paths have been taken from that target; otherwise it asks FR-1 for a new target. With `paths_per_target = 1`, only one path is taken per target.

If `guided` is False, `next_path` instead takes one unseen ordering of each target, chosen at random.

#### Interface

```python
class PathExplorer:  # (continued)
    def paths_for(self, spec: PathSpec) -> tuple[Path, ...]:
        """Orderings of spec.transformations, treated as a set, that are not
        tracker.is_seen, sorted by the number of requirements in
        tracker.requirements_of(path) that are in tracker.unattempted_requirements()
        (descending), then in the seeded order. Depends only on the seed and tracker state.

        Raises: ValueError if spec is empty, repeats or names an unknown transformation, or has more transformations than the effective max length.
        """

    def next_path(self) -> Path | None:
        """The next path to execute. If guided, the first path of paths_for(target):
        target stays the current target while that path covers an unattempted
        requirement and fewer than paths_per_target paths have been taken from it, and is otherwise a new next_target(), from which at least one path is taken. If not guided, an unseen ordering of next_target() chosen at random. The caller must report each returned path before calling again.

        Returns: None if next_target returns None.

        Raises: ValueError if the path last returned has not been reported.
        """
```

### FR-3 — [Report Result]

Record each execution result in the tracker, then pass it to the strategy.

#### Interface

```python
class PathExplorer:  # (continued)
    def report(
        self,
        path: Path,
        outcome: PathOutcome,
        state: RepresentationState | None = None,
        reason: str | None = None,
        failed_step: int | None = None,
    ) -> bool:
        """Record path with its outcome in the tracker; if outcome is "succeeded", add state as B's representation; then call strategy.observe once.

        Args:
                state: B's representation state; required for "succeeded", None otherwise.
                reason: Required for "failed" and "crashed"; None for "succeeded".
                failed_step: Index in path of the failing transformation, if the Registry
                        reports it; None for "succeeded". Passed to the tracker, so requirements
                        after that step are not marked attempted.

        Returns: True if outcome is "succeeded" and B's representation_key is new for this input, so the caller keeps B; otherwise False.

        Raises: ValueError if path is not the path last returned by next_path, was
                already reported, or the other arguments do not match outcome.
        """
```

## Constraints & Invariants (Optional)

INV-FR1-1 — Valid Proposals: Every PathSpec returned by `next_target` is non-empty, has distinct transformations, all in transforms, at most the effective max length in number, and at least one ordering not recorded in the tracker.

INV-FR1-2 — Determinism: next_target depends only on the seed and on the tracker's and the strategy's state. If the strategy satisfies its contract, the same state gives the same result in any process; no result depends on set iteration order or hash().

INV-FR1-3 — Strategy Isolation: A strategy reads the tracker but never writes to it; only report writes to the tracker.

INV-FR1-4 — Baseline: The input's own representation is recorded before the first proposal, so no B with the same `representation_key` as the input is reported as new.

INV-FR2-1 — Valid Paths: Every Path returned by next_path is an ordering of a PathSpec returned by next_target and is not recorded in the tracker.

INV-FR2-2 — Determinism: paths_for depends only on the seed and the tracker's state; next_path depends only on the seed, the current target and the number of paths taken from it, and the tracker's and the strategy's state. The same state gives the same result in any process.

INV-FR2-3 — Termination: Since every returned path is new and is recorded when reported, next_path returns None after at most as many calls as there are distinct paths within the effective max length.

INV-FR3-1 — Report Protocol: Each path returned by next_path is reported exactly once before next_path is called again.

INV-FR3-2 — Record Order: The tracker records the result before `strategy.observe` is called, and strategy.observe is called exactly once per report.

# **Design**

## Summary

Each input tensor gets its own `Path Explorer`, which decides which transformations to try next but never runs them itself. A strategy picks a `PathSpec`, a set of transformations to use, and the explorer runs orderings of it, each time the one that tries the most new neighboring pairs, until no ordering adds anything new. Each result is recorded in the `CoverageTracker` and passed back to the strategy.

The greedy strategy is a coverage-guided baseline that picks the set with the most untried transformations and pairs of transformations. The random strategy, with unguided ordering, picks every path uniformly at random. The multi-armed bandit strategy uses Thompson sampling to learn, for each context (kind of input), which transformations tend to produce a tensor whose representation_class is new for the input. Every random choice comes from a per-input seed, so runs can be reproduced.

## **Architecture Overview**

```mermaid
flowchart LR
    subgraph PE["PathExplorer"]
        direction LR
        FR1["FR-1<br/>next_target()"]
        FR2["FR-2<br/>paths_for() / next_path()"]
        FR3["FR-3<br/>report()"]
        FR1 -->|"PathSpec"| FR2
        FR2 -->|"Path, executed by the caller"| FR3
    end

    S["TargetStrategy"]
    T[("CoverageTracker")]

    FR1 -->|"TargetContext"| S
    S -->|"PathSpec"| FR1
    FR3 -->|"Observation"| S
    FR3 -->|"record_path, add_representation"| T
    T -.->|"coverage"| S
    T -.->|"is_seen"| FR1
    T -.->|"is_seen, requirements"| FR2
```

## End-to-End Example

```python
strategy = BanditStrategy(
    seed=0
)  # combinatorial Thompson sampling; shared across inputs

explorer = PathExplorer(
    state_a, transforms, strategy, seed=seed_a
)  # state_a = inspect_tensor(A); seed_a from A's test case
kept = []

while (
    len(kept) < n and (path := explorer.next_path()) is not None
):  # FR-1 (strategy.propose) + FR-2
    outcome, b, state_b, reason = run(
        path
    )  # executed by the caller (Registry + inspect_tensor)

    if explorer.report(
        path,
        outcome,  # FR-3; also calls strategy.observe
        state=state_b,
        reason=reason,
    ):
        kept.append(b)  # B's representation is new for this input
```

## Implementation

### D1 — [Generate Target]

**Related Requirements:** FR-0, FR-1

#### Data Structures and Algorithms (Optional)

**Proposals.** `next_target` builds a fresh `TargetContext` on each call, so nothing is cached (INV-FR1-2). It then calls `strategy.propose` and checks the result against INV-FR1-1. A target has an unseen ordering if any of its at most `max_length!` (≤ 6) orderings is not `tracker.is_seen`.

**`context_of`.** Returns `(min(ndim, 5), any size == 1, dtype.is_complex, numel == 0)`. Inputs with 5 or more dimensions share one context, so statistics are not split across rare cases.

**Determinism.** The caller passes a per-input `seed` to `PathExplorer`, e.g. derived with SHA-256 from the test case and parameter name, and strategies read it as `ctx.seed`. Every random choice uses a `random.Random` seeded with SHA-256 over the JSON of `(strategy seed, input seed, number of paths recorded in the tracker)`, never with `hash()`. Any set, such as `tracker.unattempted_requirements()`, is sorted before it is shuffled or iterated, since its iteration order can differ between processes.

**D1.1 — `GreedyCoverageStrategy`.** Coverage-guided greedy selection of a set of transformations, with one of two criteria:

- `PAIRWISE` (default): pursues the "node" and "pair" requirements, i.e. which transformations have been used and which have appeared together, regardless of order. Order is left to FR-2, which covers the "edge" requirements.
- `EXHAUSTIVE`: pursues none, so every call goes to step 2.

`propose`:

1. Let U be the pursued requirements in `tracker.unattempted_requirements()`. If U is not empty, score every set of 1 to `ctx.max_length` transformations from `ctx.transforms` that has an unseen ordering by how many of its "node" and "pair" requirements are in U, and return the highest-scoring set. Ties go to the smaller set, then to the seeded order.
2. If U is empty, return the first target in (size, seeded order) that has an unseen ordering.
3. Otherwise return None.

Candidates of each size are generated with `itertools.combinations` over `ctx.transforms` in the seeded order, about 10,700 sets for k = 40 and max_length = 3. Scoring needs no orderings: a set of size L has L "node" and L(L − 1)/2 "pair" requirements; only the check for an unseen ordering looks at its at most L! orderings. After the first path from the set, FR-2 keeps taking orderings while they cover untried edges, so the edges inside the set are covered too. `observe` does nothing.

**D1.2 — `BanditStrategy`.** Combinatorial Thompson sampling with statistics kept per context:

- `arms[context][t] = (S, F)` for each transformation t, and `sizes[context][L] = (S, F)` for each path length L.
- S and F start at the prior `(prior_s, prior_f)`, by default `(1, 1)`, and then count rewarded and unrewarded results.

`propose`:

1. For each L from 1 to `ctx.max_length`, draw from Beta(S, F) of `sizes[context][L]`, and try sizes in descending order of the draw.
2. For the current L, draw θ_t from Beta(S, F) for every transformation, and sort them by θ_t in descending order (ties by name).
3. Go through `itertools.combinations` of the sorted list in order, and return the first combination with an unseen ordering.
4. If no size yields one, return None.

`observe`: the reward r is 1 if the outcome is "succeeded" and `new_class` is True, otherwise 0. For each t in the path, `S += r` and `F += 1 − r`; if the outcome is "failed" and `failed_step` is set, only `path[failed_step]` gets `F += 1`. `sizes[context][len(path)]` is updated with the same r.

Confirmed bugs are not used as feedback in this version. A later version may reward representation classes that have triggered bugs, reported by the downstream components.

The strategy is meant to be used by one process; parallel runs give each worker its own strategy, so INV-FR1-2 holds per worker.

**D1.3 — `RandomStrategy`.** The unguided baseline, used with `guided=False`. `propose` picks a path uniformly at random from all unseen paths of length 1 to `ctx.max_length` and returns its set of transformations; `observe` does nothing. To sample without listing every path, it counts the unseen orderings of each set and draws a set with that weight. FR-2 then picks one of those orderings uniformly, so each round runs a path chosen uniformly from all unseen paths. Most such paths have the maximum length: for k = 40 and max_length = 3, about 97% have length 3.

#### Execution Flow

```mermaid
flowchart LR
    A["next_target()"] --> B{"effective<br/>max length = 0?"}
    B -- yes --> N["return None<br/>(no more targets)"]
    B -- no --> D["strategy.propose(TargetContext)"]
    D -- None --> N
    D -- PathSpec --> F{"valid PathSpec?<br/>(INV-FR1-1)"}
    F -- no --> X["raise ValueError"]
    F -- yes --> R["return PathSpec"]
```

#### Internal Interfaces (Optional)

```python
class GreedyCoverageStrategy:
    def __init__(
        self, criterion: Literal["PAIRWISE", "EXHAUSTIVE"] = "PAIRWISE", seed: int = 0
    ) -> None: ...


class BanditStrategy:
    def __init__(
        self, seed: int = 0, prior_s: float = 1.0, prior_f: float = 1.0
    ) -> None: ...


class RandomStrategy:
    def __init__(self, seed: int = 0) -> None: ...
```

#### Dependencies (Optional)

- CoverageTracker: specified in Coverage & Deduplication. Use only the methods that spec defines, and do not implement it here; until it exists, tests use a fake that records paths and representations in memory.
- Shared types: this spec defines Path, and Coverage & Deduplication defines PathOutcome and CoverageTracker while importing Path from here. To avoid a circular import, Path and PathOutcome should move to a shared module; which module is to be decided with the State Model owner.
- Standard library only: random, hashlib, json, and itertools are enough. Adding third-party packages, such as numpy, is not approved by this specification.

### D2 — [Generate Path]

**Related Requirements:** FR-0, FR-2

#### Data Structures and Algorithms (Optional)

- A Path is a tuple, so it is hashable and can be checked with tracker.is_seen and compared directly.
- Unattempted requirements are fetched once per call as a frozenset, so each ordering's score is a set intersection.
- `_pending: Path | None` holds the path last returned by next_path until report clears it, and is None otherwise, including right after `__init__`. This enforces INV-FR3-1.
- `_target: PathSpec | None` is the current target and `_taken: int` the number of paths taken from it; both are reset whenever next_target gives a new target.

Algorithm: exhaustive enumeration, then sorting. All orderings of the target are generated with itertools.permutations, unseen ones are kept, and they are sorted by the key (−score, seeded rank), where the seeded rank is an ordering's position after all orderings are shuffled with the seeded `random.Random`. Ties are thus broken differently for different inputs, and no ordering is favored for the names of its transformations. Enumeration is exact and simple because a target has at most max_length = 3 transformations, i.e. at most 6 orderings; a smarter search would gain nothing. The key is a total order, so the result is deterministic (INV-FR2-2).

When guided, next_path keeps `_target` while `_taken` is below `paths_per_target` (or there is no limit) and the first path of `paths_for(_target)` has a positive score; otherwise it calls next_target. A new target of 3 transformations yields at most 4 paths: each ordering covers 2 of the 6 edges inside the set, and the last 2 always need separate orderings. When not guided, next_path calls next_target every time and picks one of its unseen orderings with the seeded `random.Random`.

Complexity: for a target of size L and k transformations, a call costs O(L! · L) for the orderings plus O(k²) to fetch the unattempted requirements, about 1,600 for k = 40. Fetching the requirements dominates, and it is negligible next to executing a path.

#### Execution Flow

```mermaid
flowchart LR
    A["next_path()"] --> P{"previous path<br/>unreported?"}
    P -- yes --> X1["raise ValueError"]
    P -- no --> G{"guided?"}
    G -- yes --> K{"keep _target?<br/>(below limit and<br/>best score > 0)"}
    K -- yes --> PF["first path of<br/>paths_for(_target)"]
    K -- no --> T["next_target()"]
    T -- PathSpec --> PF
    T -- None --> N["return None"]
    G -- no --> T2["next_target()"]
    T2 -- PathSpec --> RND["random unseen<br/>ordering"]
    T2 -- None --> N
    PF --> F["store as _pending"]
    RND --> F
    F --> R["return Path"]
```

#### Internal Interfaces (Optional)

```python
class PathExplorer:  # (continued)
    _pending: Path | None = (
        None  # the path last returned by next_path and not yet reported
    )
    _target: PathSpec | None = None  # the current target when guided
    _taken: int = 0  # paths taken from _target
```

### D3 — [Report Result]

**Related Requirements:** FR-3

#### Data Structures and Algorithms (Optional)

Report and validates every argument before writing anything, so a `ValueError` leaves the tracker and the strategy unchanged. It clears `_pending` before calling strategy.observe, so if the strategy raises, the result stays recorded, the explorer can continue, and the exception propagates to the caller.

#### Execution Flow

```mermaid
flowchart LR
A["report()"] --> B{"arguments valid?"}
B -- no --> X["raise ValueError"]
B -- yes --> C["tracker.record_path"]
C --> D{"succeeded?"}
D -- yes --> E["tracker.add_representation"]
D -- no --> F["clear _pending"]
E --> F
F --> G["strategy.observe"]
G --> R["return is_new or False"]
```

## References (Optional)

- Large Language Models Are Zero-Shot Fuzzers: Fuzzing Deep-Learning Libraries via Large Language Models (TitanFuzz, ISSTA 2023) → TitanFuzz picks one mutation operator per step by Thompson sampling over arms that start at Beta(1, 1), rewarding programs that are valid and unique. D1.2 follows this Beta–Thompson sampling approach, but picks a set of transformations per context and rewards new representation classes.
- Thompson Sampling for Combinatorial Semi-Bandits (Wang & Chen, ICML 2018) → the combinatorial Thompson sampling that D1.2 follows: sample every arm, then pick the best set. It assumes an observed outcome for each chosen arm; D1.2 simplifies this by crediting the path's single reward to every transformation in it, except that a failure with a known `failed_step` is charged to that step only.
- Introduction to Software Testing, 2nd ed. (Ammann & Offutt, Cambridge University Press, 2017) → node and edge coverage as test requirements (Chapter 7, Graph Coverage), used by the ordering in D2.
- COMET: Coverage-guided Model Generation For Deep Learning Library Testing (TOSEM 2023) → its layer sequence coverage counts adjacent pairs of layers, where one layer's output feeds the next; D2 applies the same idea to adjacent transformations as "edge" requirements.
- A Survey of Combinatorial Testing (Nie & Leung, ACM Computing Surveys 2011) → combinatorial interaction testing, which requires interactions of factors to appear in some test; D1.1's "pair" requirements apply the 2-way case to which transformations appear together in a path.
