# Path Explorer

The Explorer selects ordered paths for one primary tensor. The engine runs each path through the [Registry](transformation_registry.md) and returns its result. The Explorer commits that evidence to [Coverage and Deduplication](coverage_and_deduplication.md) and updates its strategy. The objective is to discover as many **distinct representation classes** as possible within a fixed number of paths. Each new **key** is still retained.

## Requirements

### FR-0 — Search space and budgets

Use the [shared Path and PathSpec](tensor_representation_state_model.md#fr-3--target-path-specification). A path is an exact permutation of a target. It has no repeated type. The engine creates a separate explorer for each original case, device and distinct primary, even when other inputs need joint reconstruction.

| Setting | Default | Contract |
| --- | --- | --- |
| `max_length` | 3 | Integer from 1 through 5. With `k` allowed types, use `min(max_length, k)`. Use 1 for a scalar and 0 for an empty tensor. |
| `path_budget` | 256 | Positive integer per primary. Charge each issued path once, including failures, crashes and duplicate outputs. |
| `parameter_budget` | 32 | Positive integer per path, supplied by the engine to the Registry. Each attempted backward parameter branch consumes one unit. |
| `paths_per_target` | `None` | Optional positive cap when a strategy delegates ordering to the Explorer. An explicit path proposal always yields one path. |

The engine stops at the path limit or on exhaustion. If interrupted, record the reason. Never stop a comparison run early merely because it has retained a particular number of keys. The [NablaFuzz experiment](nabla_fuzz.md#search-configurations) passes `max_length=5` explicitly. Both defaults use the same upper bound.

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

Use `min(len(shape), 5)`, `1 in shape`, `dtype.is_complex`, `0 in shape`, the dtype family, `device.type` and the first component of `representation_class(state)`. Use families `bool`, `integer`, `floating` or `complex` for ordinary numeric types and the exact dtype name for other supported types. Share strategy observations only within the same context and experiment configuration, including the vocabulary, parameter budget and candidate policy. The original key and class are always specific to the current primary.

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
        parameter_budget: int = 32,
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
class ObservationError(RuntimeError):
    """A post-commit strategy error. Preserve the original cause and all new groups."""

    retained: tuple[ValidatedCandidate, ...]


class PathExplorer:  # continued
    def report(self, result: ExecutionResult) -> tuple[ValidatedCandidate, ...]:
        """Commit one path and return its first-seen keys' groups in attempt order.

        Include independently replayable candidates from interrupted paths.
        Return an empty tuple when none qualify. Raise ValueError before any
        write for a missing or wrong pending path, invalid trace or payload.
        Raise ObservationError with the retained tuple if feedback fails after commit.
        """
        ...

    def guidance_decisions(self) -> tuple[GuidanceDecision, ...]:
        """Return one immutable diagnostic per issued Bandit path, empty otherwise."""
        ...
```

**Invariants.** Valid proposals and paths obey FR-0 and the exact target contract (INV-FR1-1, INV-FR2-1). Equal input, configuration, seed, worker history and tracker state give identical choices across processes in the same runtime (INV-FR1-2, INV-FR2-2). Only the Explorer writes the tracker, starting with the original primary (INV-FR1-3, INV-FR1-4). Each issued path must be reported once before another can be issued. At most the smaller of the path budget and the finite path count can be issued (INV-FR2-3, INV-FR3-1). The tracker commits before `observe` (INV-FR3-2).

## Design

### D1 — Proposal and randomness (FR-0, FR-1)

The caller supplies `primary_seed` via `PathExplorer(..., seed=primary_seed)`, exposed to the strategy as `ctx.seed`. Derive it by hashing `[strategy_seed, api, corpus_id, device, primary]` with SHA-256 using the encoding and integer conversion below. Preserve the strategy seed separately. For each random stream, hash UTF-8 JSON of `[strategy_seed, primary_seed, paths_attempted, purpose, coordinates]` with compact separators and ASCII escaping. Convert the digest to an unsigned big-endian integer for `random.Random`. Use the pre-issue report count and stable coordinates such as length, enum values, target or suffix. Use distinct purposes for path ranks, candidate sampling, tree splits, Dirichlet draws and tie breaking. Consume successive draws within a stream in canonical order. Sort sets before traversal. Never seed with Python's process-local `hash()`.

A proposal is a pure function of the current context and strategy state. Repeated previews leave the next draw unchanged. Different input schedules or worker assignments can change the learned posterior. Save the order, worker assignment, strategy settings, seeds and observed results to reproduce a search. Replaying one retained mutation requires none of these draws.

```python
class GreedyCoverageStrategy:
    def __init__(
        self,
        criterion: Literal["PAIRWISE", "EXHAUSTIVE"] = "PAIRWISE",
        seed: int = 0,
    ) -> None:
        """Select by unseen nodes and pairs, or by exhaustive set order."""
        ...


class RandomStrategy:
    def __init__(self, seed: int = 0) -> None:
        """Sample a uniform unseen ordered path without replacement."""
        ...


class BanditStrategy:
    def __init__(
        self,
        seed: int = 0,
        *,
        suffix_depth: Literal[1, 2, "full", "adaptive"] = "adaptive",
        coverage_guidance: bool = True,
    ) -> None:
        """Learn class-set distributions. Reject unknown modes with ValueError."""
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

**Observation and objective.** One path yields a set $S$ of distinct classes from **all** its validated primary candidates, including duplicate keys and previously known classes. A normal search with no candidates yields $\varnothing$. Learn from both `candidates_exhausted` and `budget_exhausted`. A crash, environment interruption or resource limit censors the whole observation, including earlier successes. The tracker still counts those candidates, and they remain eligible for testing. API filters and bug verdicts never enter the model.

Fix a class alphabet $\mathcal C$ per context from the [six class components](coverage_and_deduplication.md#fr-2--representation-deduplication). With shape kind fixed, five layout kinds, three Boolean features and four lazy-bit pairs give $K=|\mathcal C|=160$ labels. Some labels may be unreachable. For this primary take $U=\mathcal C\setminus\operatorname{seenClasses}(A)$ **before** registering this path, including the original among seen classes. The reward is

$$
R(S,U)=|S\cap U|.
$$

| Observed set | Already known | Reward |
| --- | --- | ---: |
| {A, B, C} | {A} | 2 |
| {A, B} | {A, B} | 0 |
| {C} | {A, B} | 1 |
| Empty | Any | 0 |

One class counts at most once per path. The sum of recorded discoveries, including any retained before interruptions, equals the increase in distinct classes. Learn the **whole set** so past observations can be scored against the current primary's unseen classes. Storing only the original reward would lose this information.

**Outcome distribution.** For each context and length $L$, group paths by their last operation. A suffix $s$ can split into children $(t,)+s$ by the preceding unused operation. A branch ending in `NARROW` may distinguish `TRANSPOSE → NARROW` from `CLONE → NARROW` and split either child independently. Depth $L$ identifies one ordered path.

For backward parameter budget $P$, the first complete parameter tuple costs $L$ steps. Each additional tuple needs at least one new step and can yield at most one validated group. Thus the support bound is

$$
M=\min(K,\max(0,P-L+1)),\qquad
\Omega=\{S\subseteq\mathcal C: |S|\le M\}.
$$

If $M=0$, only the empty set is possible. Its probability and pooled evidence are one, and the score is zero. Otherwise set $\alpha_{\varnothing}=1$. Give all nonempty outcomes together unit prior mass, distributed by a truncated geometric size law and uniformly within size $j$.

$$
w_j=\frac{2^{-j}}{1-2^{-M}},\qquad
\alpha_S=\frac{w_j}{\binom K j},\qquad j=|S|\in\{1,\ldots,M\}.
$$

Since $\sum_{j=1}^M 2^{-j}=1-2^{-M}$, the total concentration is two. This initial research prior gives an unobserved node probability $1/2$ of a nonempty outcome. For suffix $s$, let $n_{s,S}$ count completed searches yielding exactly $S$. Multiplying the Dirichlet prior by the ordered categorical likelihood gives

$$
p(\boldsymbol\theta_s\mid D_s)\propto
\prod_{S\in\Omega}\theta_{s,S}^{\alpha_S-1+n_{s,S}},
\qquad
\boldsymbol\theta_s\mid D_s\sim
\operatorname{Dirichlet}(\boldsymbol\alpha+\boldsymbol n_s).
$$

Store only positive counts keyed by canonical sets. Two classes found together contribute **one** likelihood factor. Keep empty observations as their own category.

**Sampling expected gain without enumerating subsets.** Sum category probabilities within each reward bin. Independent unit-rate Gamma variables sum to a Gamma variable with summed shape, and normalizing by their total gives the [Dirichlet aggregation property](https://vannevar.ece.uw.edu/techsite/papers/documents/UWEETR-2010-0006.pdf). Thus

$$
\beta_r=\sum_{S:\,|S\cap U|=r}(\alpha_S+n_{s,S}),\qquad
\boldsymbol q\mid D_s,U\sim\operatorname{Dirichlet}(\boldsymbol\beta),
\qquad \operatorname{score}(s)=\sum_r r q_r.
$$

Among uniformly chosen size-$j$ sets the number of unseen classes is hypergeometric. With $u=|U|$ and out-of-range binomial coefficients zero,

$$
\begin{aligned}
\Pr(R=r\mid |S|=j)
&=\frac{\binom u r\binom{K-u}{j-r}}{\binom K j},\\
\beta_r&=\mathbf 1_{\{r=0\}}+
\sum_{j=1}^{M}w_j\Pr(R=r\mid |S|=j)\\
&\quad+\sum_{S:\,n_{s,S}>0}n_{s,S}\mathbf 1_{\{|S\cap U|=r\}}.
\end{aligned}
$$

Compute prior bins with `math.comb` for $0\le r\le\min(M,u)$, then add sparse counts using the **current** $U$. Do not enumerate $2^K$ sets. Verify $\sum_r\beta_r=2+\sum_S n_{s,S}$ when $M>0$. Omit impossible bins, draw independent `gammavariate(beta_r, 1.0)` in increasing reward order and normalize to sample the expected gain. If only zero gain is possible, including $U=\varnothing$, return zero directly.

**Worked example.** For $K=4$, $M=2$ and $U=\{2,3\}$, each singleton has mass $1/6$ and each pair $1/18$. Prior bins for gains 0, 1 and 2 are $(25/18,5/9,1/18)$. Three historical outcomes $\varnothing,\{1,2\},\{2,3\}$ add one to each bin. The posterior has $\boldsymbol\beta=(43/18,14/9,19/18)$ and mean gain $(14/9+2\cdot19/18)/5=11/15$. Thompson sampling draws a score from the posterior instead of always using this mean.

**Adaptive depth.** Compare pooling this suffix with modeling its children separately, using full sets even when the current reward bins coincide. With $B$ the multivariate beta function, $a=\sum_S\alpha_S$ and $n=\sum_S n_{s,S}$, integrate the ordered categorical likelihood against its prior. The pooled marginal likelihood is

$$
M_s=\frac{B(\boldsymbol\alpha+\boldsymbol n_s)}{B(\boldsymbol\alpha)}
=\frac{\Gamma(a)}{\Gamma(a+n)}
\prod_{S:\,n_{s,S}>0}\frac{\Gamma(\alpha_S+n_{s,S})}{\Gamma(\alpha_S)}.
$$

Counts summarize the same ordered observations under both hypotheses. There is no multinomial count coefficient. Adapt the model-averaging recursion of [Bayesian Context Trees](https://academic.oup.com/jrsssb/article/84/4/1287/7073257) to the suffixes of the chosen paths. At an internal node the prior probability of stopping is $\rho=1/2$. Conditional independence of the child models gives

$$
Z_s=\rho M_s+(1-\rho)\prod_{u\in\mathrm{children}(s)} Z_u,\qquad
P(\mathrm{split}\mid D_s)=
\frac{(1-\rho)\prod_u Z_u}{Z_s}.
$$

At depth $L$, force a stop and set $Z_s=M_s$. At an unobserved node $M_s=Z_s=1$ so a possible split initially has probability $1/2$. Unvisited children contribute a factor of one. A suffix with only one possible continuation may be collapsed to that child. On each learnable result increment one category count at each suffix of the actual path, then update the affected evidence bottom-up. These are alternative factorizations of the same observation. Each sampled tree uses exactly one terminal distribution per path.

Evaluate log marginal likelihoods with `math.lgamma`. Sum log child evidences and combine weighted alternatives by subtracting their maximum in a two-term log-sum-exp. Sample splits from the resulting conditional probabilities. In fixed-depth runs, force splits until depth $1$, $\min(2,L)$ or $L$ respectively, then force a stop. Keep the same set prior and sampling rules.

**Numerical check.** For $K=M=1$ the two outcomes are the singleton and the empty set with prior `(1, 1)`. Take two terminal children, equal prior split odds and four observations per child. The marginal of an ordered binary sequence with $u$ successes and $v$ failures is $u!v!/(u+v+1)!$.

| Child observations | Pooled evidence | Split evidence | Posterior split probability |
| --- | --- | --- | --- |
| 4 successes in each | `1/9` | `1/25` | `9/34 ≈ 26.47%` |
| 4 successes in one, 4 failures in the other | `1/630` | `1/25` | `126/131 ≈ 96.18%` |

**Thompson sampling.** Repeat these steps after each committed observation.

1. For each allowed length $L$ and final operation $t$ with positive unseen count, sample one unseen path uniformly inside that suffix block using D1.2's rank procedure. Use a separate stream per `(L, t)`. Take its transformation set and enumerate all unseen permutations of that set ending in $t$, including the sampled path.
2. Starting at the final operation, draw stop or split from the node posterior. On a split follow the candidate's preceding operation. Cache the decision by node for this round. Draw a single expected-gain score at each sampled leaf, shared by every candidate reaching it. Sample unvisited branches lazily from the prior.
3. Among maximum-score paths, determine both the first in seeded order and the first after maximizing potential forward gain with that same seeded order. With `coverage_guidance=True` choose the latter. With `False` use the seeded winner directly and calculate the alternative solely for diagnostics, without changing any draw or state. This also resolves all-zero scores. Return `TargetProposal(spec, path, guidance)`. Both modes use `guided=True` and issue the complete path directly.
4. Record the number tied at the maximum and the two winners only on issue. Guidance **changed the choice** when enabled and the winners differ. Report this count and its fraction of issued Bandit paths, plus the number with a maximum-score tie. In the disabled arm report zero actual changes and label differing winners as counterfactual. Zero denominators give N/A.

For 40 types and maximum length 5, the number of possible ordered paths is $\sum_{L=1}^5 40!/(40-L)!=81{,}215{,}200$. Each nonempty `(L, t)` block contributes at most $(L-1)!$ candidates, giving an upper bound of $40(1+1+2+6+24)=1{,}360$ scored orderings per round. The sampled candidate set approximates selection over the entire path space. No full suffix tree or list of all paths is required.

### D2 — Issuing paths (FR-2)

- Reject a second `next_path()` while `_pending` is set. Check the path budget and exhaustion before proposing. If a strategy supplies an explicit path, issue it directly and discard the target after this decision. This covers Random and Bandit.
- For a set-only proposal in guided mode, take the best unseen ordering and retain the set while the next ordering has positive forward gain and the per-target cap allows it. A fresh eligible set yields at least one path even at zero gain. A fresh proposal can revisit a set with unseen orderings.
- `paths_for` enumerates permutations of a canonical set, filters seen paths, and ranks by gain and a seeded shuffle of the canonical ordering list. Fetch the forward requirements once per round. At length $L$, scoring costs $O(L!\,L^2)$ plus $O(L!\log(L!))$ for sorting and $O(k^2)$ for the requirements. A set produces at most 120 permutations. All six permutations of three types may remain useful after partial failures.
- Store the issued path in `_pending` and append its Bandit decision, if any, exactly once. The single pending reservation and committed path count enforce the budget. No ranking or preview consumes budget. A final call returns `None` once no additional path can be issued.

### D3 — Committing results (FR-3)

1. Verify `_pending`, trace, payload, branch cost against `ctx.parameter_budget` and the candidate count. At most `max(0, P - L + 1)` candidates can validate. Only the distinct class count is further capped by `K`. Invalid input leaves the reservation, tracker and strategy unchanged. Snapshot `tracker.seen_classes()` before committing.
2. Call `tracker.record_path(result)` once. Use its ordered decisions to form the set of all observed classes. Count the set difference from the snapshot. This equals the sum of `is_new_class` flags. Keep every candidate with `is_new`, in order.
3. Clear `_pending` and call `strategy.observe(ctx, obs)` once with the updated tracker, the complete set, the pre-commit gain and the termination evidence. On normal completion the Bandit increments one set count at each suffix. On interruption it leaves all learning state untouched. If feedback raises, wrap the cause in `ObservationError` with the already retained tuple. Leave the path committed, stop this search and quarantine the affected strategy state. Never repeat the report.
4. Return the retained groups, including those before an interruption. The engine saves one replay record per retained group and keeps attempt evidence for all other candidates. Apply this same handoff to `ObservationError.retained` and expose the integration error separately.

## End-to-end example

```python
strategy = BanditStrategy(seed=0)  # one worker, shared across eligible primaries
explorer = PathExplorer(
    inspect_tensor(a, references=refs),
    transforms,
    strategy,
    seed=primary_seed,
    max_length=5,
    path_budget=256,
)
kept = []
records = []
while (path := explorer.next_path()) is not None:
    result = execute_path(a, path, references=refs, parameter_budget=32)
    retained = explorer.report(result)
    kept.extend((path, c.attempt_index, c.params) for c in retained)
    records.append((path, result.attempts, result.termination))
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
| FR-1 | Compare sparse bins against direct enumeration for every unseen subset of a four-label alphabet and every bound from 0 to 4. Check the worked example, cold start, both split probabilities and shared leaf draws. Changing the primary can change gain for the same set. |
| FR-1 | Force depths 1, 2 and full on lengths 1 through 5. On tied scores with different winners, only enabled guidance selects by gain. With a unique best score both choose it. Previews never count. |
| FR-2 | At a budget of one, return exactly one path and require its report before terminating. No path can recur. An execution that never entered forward contributes no forward coverage. |
| FR-3 | Two offsets from `NARROW` yield two groups and one class-set observation. Duplicate keys add no group. A new key of a seen class is retained. Malformed reports cause no partial write. A failing `observe` leaves all retained groups accessible and the path committed exactly once. |
| FR-3 | With a normal budget stop, learn the empty or nonempty set once. With a later crash, retain earlier new keys, advance seen classes and leave all posterior counts unchanged. |

**Research assumptions.** The suffix model treats eligible outcomes within a pooled group as conditionally exchangeable. Prefix interactions, finite sampling without replacement, configuration changes and censoring of crashes can violate this approximation. The prior reserves some mass for infeasible classes. Neither the posterior nor the numerical check establishes search superiority or causality of a particular operation.

**Ablations.** Use the [paired Random and Guided configurations](nabla_fuzz.md#search-configurations) and report classes per primary against issued paths. Match corpus, order, worker assignment, vocabulary, budgets, parameter policy and seeds. Reset learned state between independent runs. In separate sensitivity analyses vary the prior mass on the empty outcome and the geometric decay, renormalizing each size law. Report yield, coverage, guidance effect, runtime, censored outcomes and early exhaustion across seeds. Keep these analyses separate from the primary comparison.
