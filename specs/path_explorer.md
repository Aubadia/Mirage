# Path Explorer

The Explorer selects ordered paths for one primary tensor to maximize **distinct representation classes** within a path budget. The engine executes each path through the [Registry](transformation_registry.md). The Explorer commits results to [Coverage and Deduplication](coverage_and_deduplication.md) before updating its strategy. Retain every new **key**.

## Requirements

### FR-0 — Search space and budgets

Under the [shared Path and PathSpec](tensor_representation_state_model.md#fr-3--target-path-specification), each path permutes its target without repeating types. Create one Explorer per original case, device and distinct primary, even for joint reconstruction.

| Setting | Default | Contract |
| --- | --- | --- |
| `max_length` | 3 | Integer from 1 through 5. With `k` allowed types, use `min(max_length, k)`. Use 1 for a scalar and 0 for an empty tensor. |
| `path_budget` | 256 | Positive integer per primary. Charge each issued path once, including failures, crashes and duplicate outputs. |
| `parameter_budget` | 32 | Positive integer per path, supplied by the engine to the Registry. Each attempted backward parameter branch consumes one unit. |
| `paths_per_target` | `None` | Optional positive cap when a strategy delegates ordering to the Explorer. An explicit path proposal always yields one path. |

Stop at the path limit or exhaustion. Never truncate a comparison run by retained-key count. Record any interruption reason. [NablaFuzz](nabla_fuzz.md#search-configurations) explicitly sets the maximum `max_length=5`.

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

Build context from `min(len(shape), 5)`, `1 in shape`, `dtype.is_complex`, `0 in shape`, dtype family, `device.type` and the first component of `representation_class(state)`. Use `bool`, `integer`, `floating` or `complex` for ordinary numeric types, otherwise the exact supported dtype name. Share observations only within identical contexts and experiment configurations, including vocabulary, parameter budget and candidate policy. Original keys and classes stay per primary.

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

Strategies and callers share a read-only `CoverageView` of the live tracker. Expose only Coverage's `is_seen`, `unseen_count`, `requirements_of`, `unattempted_requirements`, `seen_classes` and `report` queries with unchanged signatures. Only the Explorer can write.

Require a nonempty set of distinct allowed types within the effective length. Check `tracker.unseen_count(len(spec.transformations), target=spec)` for availability. Explicit orderings must match the set exactly and be unseen. A worker may reuse a strategy across primaries but keeps its learning state private.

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

Forward gain counts requirements in both `tracker.requirements_of(path)` and `tracker.unattempted_requirements("forward")`. It predicts potential coverage. Only `report` commits actual coverage.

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

**Invariants.**

- Proposals and paths obey FR-0 and the exact target contract (INV-FR1-1, INV-FR2-1).
- Identical input, configuration, seed, worker history and tracker state yield identical choices across processes in the same runtime (INV-FR1-2, INV-FR2-2).
- Only the Explorer writes the tracker, starting with the original primary (INV-FR1-3, INV-FR1-4).
- Report each path once before issuing another. Never exceed the smaller of the path budget and finite path count (INV-FR2-3, INV-FR3-1).
- Commit before `observe` (INV-FR3-2).

## Design

### D1 — Proposal and randomness (FR-0, FR-1)

Pass `primary_seed` via `PathExplorer(..., seed=primary_seed)` and expose it as `ctx.seed`. Preserve the strategy seed separately.

- Derive the primary seed from `[strategy_seed, api, corpus_id, device, primary]` and each random stream from `[strategy_seed, primary_seed, paths_attempted, purpose, coordinates]`.
- For both, hash compact ASCII-escaped UTF-8 JSON with SHA-256. Convert the digest to an unsigned big-endian integer. Seed `random.Random` with the stream integer. Never use Python's process-local `hash()`.
- Use the pre-issue report count and stable coordinates (length, enum values, target or suffix). Separate path ranks, candidate sampling, tree splits, Dirichlet draws and tie breaking by purpose. Draw in canonical order and sort sets before traversal.

Proposals depend only on context and strategy state. Repeated previews leave the next draw unchanged. Save input order and worker assignment, which can affect learning, plus settings, seeds and observations. Direct replay of retained mutations needs no draws.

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

Use standard-library `math`, `itertools`, `hashlib`, `json` and `random`. The Explorer uses only public tracker observations and never inspects tensors.

#### D1.1 — Greedy coverage

For `PAIRWISE`, among sets with an unseen ordering maximize the number of **forward** nodes and unordered pairs still unattempted. Break ties by smaller size, then seeded combination order. Generate sets lazily by ascending size over a seeded vocabulary permutation. Check availability by exact-set count without enumerating permutations.

For a partial set of size `r`, score `g` and `h` remaining slots, the upper bound $g+h+rh+h(h-1)/2$ counts potential new nodes, pairs with selected types and pairs among additions. Prune only if the bound cannot win under the tie rules.

Take the first available set by size and seeded order for `EXHAUSTIVE`, when no nodes or pairs remain, or when all eligible scores are zero. Return `TargetProposal(spec)`. The Explorer ranks orderings using all three requirement kinds. `observe` is a no-op.

#### D1.2 — Uniform random baseline

Let $N(L,s)$ count [unseen paths](coverage_and_deduplication.md#fr-1--path-deduplication) of length $L$ with suffix $s$. Draw a uniform rank from `range(sum(N(L, ()) for L in lengths))` over eligible lengths. Subtract skipped length blocks. Starting at the empty suffix, prepend unused types in enum order to partition each block. Subtract skipped child sizes $N(L,(t,)+s)$ and descend with the residual rank until complete.

Disjoint blocks give each unseen path one rank and probability $1/\sum_L N(L,())$. Empty blocks contribute none. Return the ordering and canonical set for direct issue under FR-2. `observe` is a no-op.

#### D1.3 — Adaptive Bayesian Bandit

**Observation and objective.** One path yields the set $S$ of distinct classes across **all** validated primary candidates, including duplicates and known classes. Learn from `candidates_exhausted` and `budget_exhausted`, including $\varnothing$ for no candidates. Crashes, environment interruptions and resource limits exclude the entire path from learning. Earlier successes still count and remain eligible for testing. API filters and verdicts never affect learning.

Fix the class alphabet $\mathcal C$ per context using the [six components](coverage_and_deduplication.md#fr-2--representation-deduplication). Fixed shape kind, five layouts, three Boolean features and four lazy-bit pairs give $K=|\mathcal C|=160$ labels, including potentially unreachable ones. Compute $U=\mathcal C\setminus\operatorname{seenClasses}(A)$ **before** path registration, counting the original as seen. The reward is

$$
R(S,U)=|S\cap U|.
$$

| Observed set | Already known | Reward |
| --- | --- | ---: |
| {A, B, C} | {A} | 2 |
| {A, B} | {A, B} | 0 |
| {C} | {A, B} | 1 |
| Empty | Any | 0 |

Count each class once per path. Discoveries, including those retained before interruptions, sum to the increase in distinct classes. Learn the **whole set** to rescore past observations against the current primary's unseen classes.

**Outcome distribution.** Group paths by context, length $L$ and final operation. A suffix $s$ can split by preceding unused type into children $(t,)+s$. For example, the `NARROW` group can split into `TRANSPOSE → NARROW` and `CLONE → NARROW`, each independently splittable. Depth $L$ identifies one path.

With backward budget $P$, the first complete tuple costs $L$ steps. Each additional tuple needs at least one new step. Each yields at most one validated group, giving the support bound

$$
M=\min(K,\max(0,P-L+1)),\qquad
\Omega=\{S\subseteq\mathcal C: |S|\le M\}.
$$

If $M=0$, only the empty set is possible, with probability and pooled evidence one and score zero. Otherwise set $\alpha_{\varnothing}=1$. Allocate one unit of prior mass across nonempty outcomes by truncated geometric size, uniformly within size $j$.

$$
w_j=\frac{2^{-j}}{1-2^{-M}},\qquad
\alpha_S=\frac{w_j}{\binom K j},\qquad j=|S|\in\{1,\ldots,M\}.
$$

Since $\sum_{j=1}^M 2^{-j}=1-2^{-M}$, total concentration is two. An unobserved node has probability $1/2$ of a nonempty outcome. For suffix $s$, let $n_{s,S}$ count completed searches yielding exactly $S$. Combining the Dirichlet prior and ordered categorical likelihood gives

$$
p(\boldsymbol\theta_s\mid D_s)\propto
\prod_{S\in\Omega}\theta_{s,S}^{\alpha_S-1+n_{s,S}},
\qquad
\boldsymbol\theta_s\mid D_s\sim
\operatorname{Dirichlet}(\boldsymbol\alpha+\boldsymbol n_s).
$$

Store positive counts by canonical set, including the empty set. Classes found together contribute **one** likelihood factor.

**Sampling expected gain without enumerating subsets.** Combine categories by reward. A sum of independent unit-rate Gamma variables is Gamma with summed shape. Normalizing the sums gives the [Dirichlet aggregation property](https://vannevar.ece.uw.edu/techsite/papers/documents/UWEETR-2010-0006.pdf).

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

Force a stop at depth $L$ with $Z_s=M_s$. Unobserved nodes have $M_s=Z_s=1$, so an available split has probability $1/2$ and unvisited children contribute one. A suffix with a single possible continuation may collapse to that child. For each learnable result increment one category at every suffix of the executed path and update evidence bottom-up. These factorizations share one observation. Each sampled tree uses one terminal distribution per path.

Evaluate log marginal likelihoods with `math.lgamma`. Sum log child evidences and combine weighted alternatives by subtracting their maximum in a two-term log-sum-exp. Sample splits from the resulting conditional probabilities. In fixed-depth runs, force splits until depth $1$, $\min(2,L)$ or $L$ respectively, then force a stop. Keep the same set prior and sampling rules.

**Numerical check.** For $K=M=1$ the two outcomes are the singleton and the empty set with prior `(1, 1)`. Take two terminal children, equal prior split odds and four observations per child. The marginal of an ordered binary sequence with $u$ successes and $v$ failures is $u!v!/(u+v+1)!$.

| Child observations | Pooled evidence | Split evidence | Posterior split probability |
| --- | --- | --- | --- |
| 4 successes in each | `1/9` | `1/25` | `9/34 ≈ 26.47%` |
| 4 successes in one, 4 failures in the other | `1/630` | `1/25` | `126/131 ≈ 96.18%` |

**Thompson sampling.** Repeat these steps after each committed observation.

1. For each allowed length $L$ and final operation $t$ with unseen paths, sample one uniformly via D1.2 using a separate stream per `(L, t)`. Enumerate all unseen permutations of its set ending in $t$, including the sample.
2. Starting at the final operation, draw posterior stop or split decisions, following each candidate's preceding operation on a split. Cache decisions per node for this round. Share one expected-gain draw per sampled leaf. Sample unvisited branches lazily from the prior.
3. Among maximum scores, find the first path in seeded order and the first path maximizing potential forward gain in that same order. With `coverage_guidance=True` select the gain winner. With `False` select the seeded winner, computing the alternative without affecting draws or state. This includes all-zero scores. Both use `guided=True` and return `TargetProposal(spec, path, guidance)` for direct issue.
4. Record both winners and the maximum-score tie size only when issuing a path. Count a **changed choice** only when guidance is enabled and winners differ. Report changes, their fraction of issued Bandit paths (N/A if none) and paths with maximum-score ties. With guidance disabled report zero changes and label differences counterfactual.

For 40 types and maximum length 5, the number of possible ordered paths is $\sum_{L=1}^5 40!/(40-L)!=81{,}215{,}200$. Each nonempty `(L, t)` block contributes at most $(L-1)!$ candidates, giving an upper bound of $40(1+1+2+6+24)=1{,}360$ scored orderings per round. The sampled candidate set approximates selection over the entire path space. No full suffix tree or list of all paths is required.

### D2 — Issuing paths (FR-2)

- Reject `next_path()` while `_pending` is set. Check budget and exhaustion before proposing. Issue explicit paths (Random and Bandit) directly, then discard the target.
- For guided set-only proposals issue the best unseen ordering, even at zero gain. Retain the set only while the next ordering has positive forward gain and the per-target cap permits. Later proposals may revisit sets with unseen orderings.
- `paths_for` enumerates permutations of a canonical set and discards seen paths. Rank by decreasing gain, breaking ties with a seeded shuffle of the canonical list. Fetch forward requirements once per round. For length $L$, scoring costs $O(L!\,L^2)$, sorting $O(L!\log(L!))$ and requirements $O(k^2)$. A set has at most 120 permutations. Partial failures can leave all six orderings of three types useful.
- Store the issued path in `_pending` and append any Bandit decision once. Charge committed paths plus the one reservation. Ranking and previews consume no budget. Return `None` when no further path can be issued.

### D3 — Committing results (FR-3)

1. Validate `_pending`, trace, payload, cost against `ctx.parameter_budget` and candidate count. At most `max(0, P - L + 1)` candidates can validate. Only the distinct class count is further capped by `K`. Invalid reports leave reservation, tracker and strategy unchanged. Snapshot `tracker.seen_classes()`.
2. Call `tracker.record_path(result)` once. Collect all observed classes from its ordered decisions. Their count outside the snapshot equals the sum of `is_new_class` flags. Retain all `is_new` candidates in order.
3. Clear `_pending`. Call `strategy.observe(ctx, obs)` once with the updated tracker, complete set, pre-commit gain and termination evidence. On normal completion Bandit increments one set count per suffix. Interruptions leave learning unchanged. On feedback failure wrap the cause and retained tuple in `ObservationError`, stop search and quarantine the strategy. Keep the path committed without repeating the report.
4. Return retained groups, including those before interruption. The engine saves one replay record per retained group and attempt evidence for all others. Handle `ObservationError.retained` identically, exposing the integration error separately.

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

**Research assumptions.** Conditional exchangeability within pooled suffix groups is approximate. Prefix interactions, sampling without replacement, configuration changes and censored crashes can violate it. The prior allows infeasible classes. Neither posterior nor numerical checks establish search superiority or causality.

**Ablations.** Compare [A1–A7](nabla_fuzz.md#rq3--search-strategy) on framework lines, confirmed and unique causes and CPU cost. Track classes per primary versus issued paths as a diagnostic. Match corpus, order, worker assignment, vocabulary, budgets, parameter policy and seeds. Reset learning between runs. In separate appendix sensitivity analyses vary empty-outcome prior mass and geometric decay, renormalizing each size law. Report yield, coverage, guidance effect, runtime, censored outcomes and early exhaustion across seeds.
