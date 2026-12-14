# Path Explorer

The Explorer selects ordered paths for one primary tensor. The engine runs each path through the [Registry](transformation_registry.md) and returns its result. The Explorer commits that evidence to [Coverage and Deduplication](coverage_and_deduplication.md) and updates its strategy. The objective is to discover as many **distinct representation classes** as possible within a fixed number of paths. Each new **key** is still retained.

## Requirements

### FR-0 — Search space and budgets

Use the [shared Path and PathSpec](tensor_representation_state_model.md#fr-3--target-path-specification). A path is an exact permutation of a target. It has no repeated type. The engine creates one explorer per distinct primary, even when other inputs need joint reconstruction.

| Setting | Default | Contract |
| --- | --- | --- |
| `max_length` | 3 | Integer from 1 through 5. With `k` allowed types, use `min(max_length, k)`. Use 1 for a scalar and 0 for an empty tensor. |
| `path_budget` | 256 | Positive integer per primary. Charge each issued path once, including failures, crashes and duplicate outputs. |
| `parameter_budget` | 32 | Positive integer per path, supplied by the engine to the Registry. Each attempted backward parameter branch consumes one unit. |
| `paths_per_target` | `None` | Optional positive cap when a strategy delegates ordering to the Explorer. An explicit path proposal always yields one path. |

The engine stops at the path limit or on exhaustion. If interrupted, record the reason. Never stop a comparison run early merely because it has retained a particular number of keys. The defaults are starting points for experiments.

```python
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

ContextKey = tuple[int, bool, bool, bool, str, str, str]


def context_of(state: RepresentationState) -> ContextKey:
    """Return capped rank, has singleton, is complex, empty, dtype family,
    device type and initial layout kind. Derive all fields from state.
    """
    ...
```

Use `min(len(shape), 5)`, `1 in shape`, `dtype.is_complex`, `0 in shape`, the dtype family, `device.type` and the first component of `representation_class(state)`. Use families `bool`, `integer`, `floating` or `complex` for ordinary numeric types and the exact dtype name for other supported types. Share strategy observations only within the same context and experiment configuration. The original key and class are always specific to the current primary.

### FR-1 — Generate target

```python
@dataclass(frozen=True)
class TargetContext:
    """Read-only input to a strategy. Transforms are sorted by enum value."""

    initial: RepresentationState
    context: ContextKey
    seed: int
    transforms: tuple[TransformationType, ...]
    max_length: int
    tracker: CoverageView


@dataclass(frozen=True)
class TargetProposal:
    """An exact set and, optionally, the unseen ordering selected by the strategy."""

    spec: PathSpec
    path: Path | None = None


@dataclass(frozen=True)
class Observation:
    """One final outcome. A success includes its class even when already known."""

    path: Path
    outcome: PathOutcome
    representation_class: RepresentationClass | None
    new_class: bool | None
    failure: FailureInfo | None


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


class PathExplorer:
    """Issue at most one pending path for a primary. Callers may query tracker."""

    tracker: CoverageView

    def __init__(
        self,
        initial: RepresentationState,
        transforms: Sequence[TransformationType],
        strategy: TargetStrategy,
        seed: int,
        max_length: int = 3,
        paths_per_target: int | None = None,
        guided: bool = True,
        *,
        path_budget: int = 256,
    ) -> None:
        """Validate settings and initialize the tracker with the effective length.

        Register the primary's original key and class before any proposal.
        Raise ValueError for an empty, duplicate or unknown vocabulary, invalid
        limits or incompatible strategy settings. Random requires guided=False.
        Bandit and Greedy require guided=True.
        """
        ...

    def next_target(self) -> TargetProposal | None:
        """Preview the next fresh proposal without consuming a path.

        Return None at the budget, zero effective length or exhaustion.
        Raise ValueError for an invalid strategy proposal, including premature
        exhaustion, an unavailable ordering or a path outside its target.
        """
        ...
```

`CoverageView` exposes only `is_seen`, `unseen_count`, `requirements_of`, `unattempted_requirements`, `seen_classes` and `report` with the query signatures in Coverage. Give strategies a read-only view over the live tracker. The Explorer keeps the writable tracker private and exposes the same query view to callers.

Only nonempty targets of allowed distinct types within the effective length qualify. Check availability with `tracker.unseen_count(len(spec.transformations), target=spec)`. A concrete ordering must additionally satisfy the exact set contract and be unseen. A strategy may serve many primaries in a single worker. Each worker keeps its own learning state.

### FR-2 — Generate path

```python
class PathExplorer:  # continued
    def paths_for(self, spec: PathSpec) -> tuple[Path, ...]:
        """Rank all unseen permutations by decreasing forward gain, then seeded order.

        Raise ValueError for a target outside this primary's allowed search space.
        """
        ...

    def next_path(self) -> Path | None:
        """Issue one unseen path or return None after budget or search exhaustion.

        Honor an explicit proposal ordering. Otherwise use the target policy
        below. Raise ValueError while a previously issued path is pending.
        """
        ...
```

Forward gain is the size of the intersection between `tracker.requirements_of(path)` and `tracker.unattempted_requirements("forward")`. It measures potential coverage before execution. Only `report` can commit actual coverage.

### FR-3 — Report result

```python
class PathExplorer:  # continued
    def report(self, result: ExecutionResult) -> bool:
        """Commit one result, clear pending and notify the strategy.

        Return True exactly for a successful primary with a new key.
        Raise ValueError before any write for a missing, wrong or repeated
        pending path, invalid trace or inconsistent payload.
        """
        ...
```

**Invariants.** Valid proposals and paths obey FR-0 and the exact target contract (INV-FR1-1, INV-FR2-1). Equal input, configuration, seed, worker history and tracker state give identical choices across processes in the same runtime (INV-FR1-2, INV-FR2-2). Only the Explorer writes the tracker, starting with the original primary (INV-FR1-3, INV-FR1-4). Each issued path must be reported once before another can be issued. At most the smaller of the path budget and the finite path count can be issued (INV-FR2-3, INV-FR3-1). The tracker commits before `observe` (INV-FR3-2).

## Design

### D1 — Proposal and randomness (FR-0, FR-1)

Derive the primary seed with SHA-256 from stable case and primary slot identities. Preserve the strategy seed separately. For each random stream, hash UTF-8 JSON of `[strategy_seed, primary_seed, paths_attempted, purpose, coordinates]` with compact separators and ASCII escaping. Convert the digest to an unsigned big-endian integer for `random.Random`. Use the pre-issue report count and stable coordinates such as length, enum values, target or suffix. Use distinct purposes for path ranks, candidate sampling, tree splits, Beta draws and tie breaking. Consume successive draws within a stream in canonical order. Sort sets before traversal. Never seed with Python's process-local `hash()`.

A proposal is a pure function of the current context and strategy state. Repeated previews leave the next draw unchanged. Different input schedules or worker assignments can change the learned posterior. Save the order, worker assignment, strategy settings, seeds and observed results to reproduce a search. Replaying one retained mutation requires none of these draws.

```python
class GreedyCoverageStrategy:
    def __init__(
        self, criterion: Literal["PAIRWISE", "EXHAUSTIVE"] = "PAIRWISE",
        seed: int = 0,
    ) -> None:
        """Select by unseen nodes and pairs, or by exhaustive set order."""
        ...


class RandomStrategy:
    def __init__(self, seed: int = 0) -> None:
        """Sample a uniform unseen ordered path without replacement."""
        ...


class BanditStrategy:
    def __init__(self, seed: int = 0) -> None:
        """Learn class distributions on adaptive suffix trees, initially empty."""
        ...
```

The search algorithms use the standard library, including `math`, `itertools`, `hashlib`, `json` and `random`. The Explorer obtains observations from the public tracker interface and never inspects a tensor.

#### D1.1 — Greedy coverage

For `PAIRWISE`, score a target set by the number of its nodes and unordered pairs still unattempted in **forward** execution. Among sets with an unseen ordering, maximize this score, then prefer smaller sets and seeded combination order. Generate combinations lazily over a seeded permutation of the vocabulary. Use the tracker count for that exact set in place of enumerating its permutations.

For a partial set of size `r` with score `g` and `h` slots left, the best possible score is at most $g+h+rh+h(h-1)/2$. Each added type contributes at most one node, `r` pairs with selected types and its share of new pairs. Prune when this bound cannot beat the incumbent under the tie rules. Search target sizes in ascending order. If no node or pair remains, or the criterion is `EXHAUSTIVE`, take the first available set by size and seeded order. If all remaining sets score zero, apply the same tie rules. Return `TargetProposal(spec)`. The Explorer ranks orderings using all three kinds of requirements. `observe` does nothing.

#### D1.2 — Uniform random baseline

Let $N(L,s)$ be the [unseen count](coverage_and_deduplication.md#fr-1--path-deduplication) for length $L$ and suffix $s$. Draw one integer rank uniformly from `range(sum(N(L, ()) for L in lengths))` over eligible lengths. Locate its length by subtracting block sizes. Starting with an empty suffix, partition its block by the next type prepended on the left, in enum order. Each child's block size is $N(L,(t,)+s)$. Subtract skipped blocks and descend with the residual rank until the path is complete.

The child blocks are disjoint and partition the parent. Every unseen path occupies one rank, so every one has probability $1/\sum_L N(L,())$. An empty block contributes no rank. Return the selected ordering with its canonical set. FR-2 executes it directly without drawing another ordering. `observe` does nothing.

#### D1.3 — Adaptive Bayesian Bandit

**Observation model.** A path yields one final class or a no-result event $\bot$ under the configured parameter budget. Successful duplicate keys and classes contribute their actual class. Ordinary rejections, exhausted lists and exhausted branch budgets contribute $\bot$. Save crashes, resource limits and environmental interruptions separately and skip the posterior update for them. They still consume a path slot. No step receives an individual success or blame label. The observation measures the result of the whole path.

For each context and length, group paths by their final operation. A node with suffix $s$ can split by the preceding operation into children $(t,)+s$ for each unused type. For example, a length-three branch ending in `NARROW` may distinguish `TRANSPOSE → NARROW` from `CLONE → NARROW` and then split either branch separately. At depth $L$ the node identifies an entire path.

**Class distribution and novelty.** Fix the class alphabet $\mathcal C$ before learning for a context. Use the Cartesian product of the [six class components](coverage_and_deduplication.md#fr-2--representation-deduplication), restricting shape kind to the context's kind. Use the five layout labels, three Boolean features and the four lazy-bit pairs. This finite support has 160 labels per shape kind. It is an upper bound that includes combinations unreachable for some tensors. Keeping the support fixed makes the prior comparable across splits.

For $K=|\mathcal C|$ set $\alpha_c=1/K$ for each class and $\alpha_\bot=1$. This assigns total prior mass one each to success and no result. At a node let $n_c$ count the learned outcomes of category $c$, including $\bot$. With a categorical likelihood conditional on the group, the posterior follows by multiplying the prior by the ordered observation likelihood:

$$
\begin{aligned}
p(\boldsymbol\theta\mid D_s)
&\propto \prod_{c\in\mathcal C\cup\{\bot\}}
\theta_c^{\alpha_c-1}\theta_c^{n_c}\\
&\propto \prod_c\theta_c^{\alpha_c+n_c-1},\\
\boldsymbol\theta\mid D_s &\sim \operatorname{Dirichlet}(\boldsymbol\alpha+\boldsymbol n).
\end{aligned}
$$

Let $U=\mathcal C\setminus\operatorname{seenClasses}(A)$ using `tracker.seen_classes()` for the **current primary**, including its original class. The event $\bot$ is always outside $U$. Summing independent unit-rate Gamma variables for the categories in each partition, then normalizing by the total, gives the [Dirichlet aggregation rule](https://vannevar.ece.uw.edu/techsite/papers/documents/UWEETR-2010-0006.pdf) and the following conditional novelty distribution.

$$
p_s=\sum_{c\in U}\theta_c,\qquad
p_s\mid D_s\sim\operatorname{Beta}
\left(\sum_{c\in U}(\alpha_c+n_c),
      \sum_{c\notin U}(\alpha_c+n_c)\right).
$$

Use score zero when $U$ is empty. For example, with four possible classes in a toy alphabet, two unseen classes, three observations of those classes from earlier primaries, one seen-class observation and two no-results, the parameters are $(0.5 + 3, 0.5 + 1 + 1 + 2) = (3.5, 4.5)$. The posterior mean probability of finding a new class is `3.5 / 8 = 43.75%`. When one of the two classes becomes known, move its prior and observations to the other sum. The model learns what is produced and recomputes novelty for each primary.

**Adaptive depth.** Compare pooling this suffix with modeling its children separately. Integrate the ordered categorical likelihood against the Dirichlet prior. With $B$ the multivariate beta function, $a=\sum_c\alpha_c$ and $n=\sum_c n_c$, the pooled marginal likelihood is

$$
M_s=\frac{B(\boldsymbol\alpha+\boldsymbol n)}{B(\boldsymbol\alpha)}
=\frac{\Gamma(a)}{\Gamma(a+n)}
\prod_c\frac{\Gamma(\alpha_c+n_c)}{\Gamma(\alpha_c)}.
$$

Counts summarize the same ordered observations under both hypotheses. There is no multinomial count coefficient. Adapt the model-averaging recursion of [Bayesian Context Trees](https://academic.oup.com/jrsssb/article/84/4/1287/7073257) to the suffixes of the chosen paths. At an internal node the prior probability of stopping is $\rho=1/2$. Conditional independence of the child models gives

$$
Z_s=\rho M_s+(1-\rho)\prod_{u\in\mathrm{children}(s)} Z_u,\qquad
P(\mathrm{split}\mid D_s)=
\frac{(1-\rho)\prod_u Z_u}{Z_s}.
$$

At depth $L$, force a stop and set $Z_s=M_s$. At an unobserved node $M_s=Z_s=1$ so a possible split initially has probability $1/2$. Unvisited children contribute a factor of one. A suffix with only one possible continuation may be collapsed to that child. On each learnable result increment one category count at each suffix of the actual path, then update the affected evidence bottom-up. These are alternative factorizations of the same observation. Each sampled tree uses exactly one terminal distribution per path.

Store sparse counts. Evaluate log marginal likelihoods with `math.lgamma`. Sum log child evidences and combine the two weighted alternatives with a stable two-term log-sum-exp, subtracting their maximum before exponentiation. Sample the conditional Beta using `random.Random.betavariate`. Empty histories initially give `Beta(1, 1)` for success and `Beta(159/160, 1 + 1/160)` for novelty when the original class is the only known one.

**Numerical check.** Take two terminal children, a toy binary alphabet with prior `(1, 1)`, equal prior odds of splitting and four observations per child. The marginal of an ordered binary sequence with $u$ successes and $v$ failures is $u!v!/(u+v+1)!$.

| Child observations | Pooled evidence | Split evidence | Posterior split probability |
| --- | --- | --- | --- |
| 4 successes in each | `1/9` | `1/25` | `9/34 ≈ 26.47%` |
| 4 successes in one, 4 failures in the other | `1/630` | `1/25` | `126/131 ≈ 96.18%` |

**Thompson sampling.** Repeat these steps after each committed observation.

1. For each allowed length $L$ and final operation $t$ with positive unseen count, sample one unseen path uniformly inside that suffix block using D1.2's rank procedure. Use a separate stream per `(L, t)`. Take its transformation set and enumerate all unseen permutations of that set ending in $t$, including the sampled path.
2. Starting at the final operation, draw stop or split from the node posterior. On a split follow the candidate's preceding operation. Cache the decision by node for this round. Draw a single novelty score at each sampled leaf, shared by every candidate reaching it. An unvisited branch is sampled lazily from its prior.
3. Maximize sampled score, then potential forward gain, then seeded tie order. Return `TargetProposal(spec, path)`. When all scores are zero, the same tie rules apply. Only an exhausted search has no proposal.

For 40 types and maximum length 5, the number of possible ordered paths is $\sum_{L=1}^5 40!/(40-L)!=81{,}215{,}200$. Each nonempty `(L, t)` block contributes at most $(L-1)!$ candidates, giving an upper bound of $40(1+1+2+6+24)=1{,}360$ scored orderings per round. The sampled candidate set approximates selection over the entire path space. No full suffix tree or list of all paths is required.

### D2 — Issuing paths (FR-2)

- Reject a second `next_path()` while `_pending` is set. Check the path budget and exhaustion before proposing. If a strategy supplies an explicit path, issue it directly and discard the target after this decision. This covers Random and Bandit.
- For a set-only proposal in guided mode, take the best unseen ordering and retain the set while the next ordering has positive forward gain and the per-target cap allows it. A fresh eligible set yields at least one path even at zero gain. In unguided mode, take one uniform unseen ordering of a set-only proposal. A fresh proposal can revisit a set with unseen orderings.
- `paths_for` enumerates permutations of a canonical set, filters seen paths, and ranks by gain and a seeded shuffle of the canonical ordering list. Fetch the forward requirements once per round. At length $L$, scoring costs $O(L!\,L^2)$ plus $O(L!\log(L!))$ for sorting and $O(k^2)$ for the requirements. A set produces at most 120 permutations. All six permutations of three types may remain useful after partial failures.
- Store the issued path in `_pending`. The single pending reservation and committed path count enforce the budget. No ranking or preview consumes budget. A final call returns `None` once no additional path can be issued.

### D3 — Committing results (FR-3)

1. Validate `_pending`, result consistency, trace and state before writing anything. Invalid input leaves the pending path, tracker and strategy unchanged.
2. Call `tracker.record_path(result)`. On success call `tracker.add_representation(result.state, result.path)` using the Registry's snapshot. Compute the observed class from that state. On failure or crash both class fields are `None`.
3. Clear `_pending` and call `strategy.observe(ctx, obs)` exactly once with the updated tracker. If the strategy raises, propagate the exception with the path still committed. Never repeat the report.
4. Return `record.is_new` for success and `False` otherwise. The caller retains the whole group only when this returns `True`.

## End-to-end example

```python
strategy = BanditStrategy(seed=0)  # one worker, shared across eligible primaries
explorer = PathExplorer(
    inspect_tensor(a, references=refs), transforms, strategy,
    seed=primary_seed, max_length=5, path_budget=256,
)
kept = []
records = []
while (path := explorer.next_path()) is not None:
    result = execute_path(a, path, references=refs, parameter_budget=32)
    records.append(result)
    if explorer.report(result):
        kept.append((result.result_tensor, result.references))
summary = explorer.tracker.report()
assert summary.paths_attempted == len(records) <= 256
assert summary.unique_representations == len(kept)
```

## Acceptance and experiments

| Requirement | Scenario and expected observation |
| --- | --- |
| FR-0 | Lengths 1 and 5 are valid. Reject 0 and 6 at configuration. With two allowed types cap at 2. A scalar permits singletons only. An empty input produces no path. |
| FR-1 | For two types and maximum length 2, the four ranks map bijectively to the two singletons and two ordered pairs. Once one path is seen the remaining ranks map to exactly three paths. Verify this for every possible seen subset. |
| FR-1 | For small vocabularies compare Greedy's pruned results with exhaustive scoring under identical tie order. Repeated previews and independent processes with the same history must agree. |
| FR-1 | Check both split probabilities above, the cold prior, shared draws for a leaf, forced stops and the unseen-mass update. A class discovered by one primary may be new to another. Interrupted observations leave category counts unchanged. |
| FR-2 | At a budget of one, return exactly one path and require its report before terminating. No path can recur. An execution that never entered forward contributes no forward coverage. |
| FR-3 | A retry ending in success produces one observation. A new key with an existing class returns true but leaves class count unchanged. Duplicate key returns false. A wrong report causes no partial write. |

**Research assumptions.** The suffix model treats eligible outcomes within a pooled group as conditionally exchangeable. Prefix interactions, finite sampling without replacement, configuration changes and censoring of crashes can violate this approximation. The prior reserves some mass for infeasible classes. Neither the posterior nor the numerical check establishes search superiority or causality of a particular operation.

**Ablations.** Compare adaptive depth against fixed suffix lengths 1, 2 (capped at path length) and full length using the same candidate sampler, priors and tie rules. Compare against uniform Random and Greedy on matched primary inputs, vocabulary, order, worker assignment, seeds and budgets. Reset learned state between runs. Report new classes per primary against issued paths as the primary measure. Also report retained keys, both coverage phases, attempted branches, forward calls, runtime, failures, censored outcomes and early exhaustion. Distinguish results across seeds from the analytic examples.
