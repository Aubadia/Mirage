"""Deterministic distinct-order exploration and class-set feedback."""

from __future__ import annotations

import hashlib
import itertools
import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from mirage.contracts import (
    ContextKey,
    CoverageReport,
    CoverageRequirement,
    CoverageView,
    ExecutionResult,
    GuidanceDecision,
    Observation,
    Path,
    PathSpec,
    Phase,
    RepresentationClass,
    RepresentationState,
    TargetContext,
    TargetProposal,
    TargetStrategy,
    ValidatedCandidate,
    canonical,
    representation_class,
    seed_for,
)
from mirage.contracts import (
    TransformationType as T,
)
from mirage.mutation.bandit import (
    ALPHABET_SIZE,
    Node,
    Outcome,
    reward_bins,
    split_probability,
)
from mirage.mutation.coverage import CoverageTracker
from mirage.mutation.policy import policy, positive, valid_depth


def context_of(state: RepresentationState) -> ContextKey:
    """Construct the immutable pooling context from the original primary."""
    dtype = state.dtype
    name = str(dtype).removeprefix("torch.")
    family = (
        "complex"
        if dtype.is_complex
        else "floating"
        if dtype.is_floating_point
        else "integer"
        if name.startswith(("int", "uint"))
        else name
    )
    return (
        min(len(state.shape), 5),
        1 in state.shape,
        dtype.is_complex,
        0 in state.shape,
        family,
        state.device.type,
        representation_class(state)[0],
    )


def _rng(
    ctx: TargetContext, seed: int, purpose: str, *coordinates: object
) -> random.Random:
    return random.Random(
        seed_for(
            seed, ctx.seed, ctx.tracker.report().paths_attempted, purpose, coordinates
        )
    )


@lru_cache(maxsize=8192)
def _coordinate_bytes(purpose: str, coordinates: tuple[object, ...]) -> bytes:
    # Bandit coordinates are lengths, transformation enums and their tuples.
    # Only the canonical JSON tail is shared. No seed or random state is cached.
    return canonical((purpose, coordinates))[1:].encode()


def _round_rng(ctx: TargetContext, seed: int) -> Callable[..., random.Random]:
    """Factor the identical pre-issue fields out of one round of D1 streams."""
    header = canonical((seed, ctx.seed, ctx.tracker.report().paths_attempted))
    prefix = hashlib.sha256((header[:-1] + ",").encode())

    def stream(purpose: str, *coordinates: object) -> random.Random:
        state = prefix.copy()
        state.update(_coordinate_bytes(purpose, coordinates))
        return random.Random(int.from_bytes(state.digest(), "big"))

    return stream


@dataclass(frozen=True)
class _View:
    """Expose only queries. A strategy never receives the writable tracker."""

    __tracker: CoverageTracker
    __removed: dict[tuple[Path, int, Path], list[int]] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    def _full_rank(
        self, types: Path, length: int, suffix: Path, rank: int, removed: int
    ) -> int:
        """Lift an unseen rank into enum order by skipping saved path positions."""
        key = (types, length, suffix)
        holes = self.__removed.get(key)
        # Committed paths are only added, so an unchanged count implies the
        # exact same removed positions for this primary and suffix.
        if holes is None or len(holes) != removed:
            holes = []
            n = length - len(suffix)
            for row in self.report().per_path:
                if len(row.path) != length or row.path[n:] != suffix:
                    continue
                available = [op for op in types if op not in suffix]
                position = 0
                for op in reversed(row.path[:n]):
                    index = available.index(op)
                    position = position * len(available) + index
                    available.pop(index)
                holes.append(position)
            holes.sort()
            self.__removed[key] = holes
        for position in holes:
            if position > rank:
                break
            rank += 1
        return rank

    def is_seen(self, path: Path) -> bool:
        return self.__tracker.is_seen(path)

    def unseen_count(
        self, length: int, *, suffix: Path = (), target: PathSpec | None = None
    ) -> int:
        return self.__tracker.unseen_count(length, suffix=suffix, target=target)

    def requirements_of(self, path: Path) -> frozenset[CoverageRequirement]:
        return self.__tracker.requirements_of(path)

    def unattempted_requirements(
        self, phase: Phase = "forward"
    ) -> frozenset[CoverageRequirement]:
        return self.__tracker.unattempted_requirements(phase)

    def seen_classes(self) -> frozenset[RepresentationClass]:
        return self.__tracker.seen_classes()

    def report(self) -> CoverageReport:
        return self.__tracker.report()


def _unrank(
    tracker: CoverageView, types: Path, length: int, suffix: Path, rank: int, count: int
) -> Path:
    if isinstance(tracker, _View):
        total = math.perm(len(types) - len(suffix), length - len(suffix))
        if count < total:
            rank = tracker._full_rank(types, length, suffix, rank, total - count)
            count = total
    while len(suffix) < length:
        # In an untouched suffix block all children have the same size.
        # Decode the same rank in enum order without querying each child.
        remaining = length - len(suffix)
        if count == math.perm(len(types) - len(suffix), remaining):
            available = [t for t in types if t not in suffix]
            for _ in range(remaining):
                count //= len(available)
                index, rank = divmod(rank, count)
                suffix = (available.pop(index), *suffix)
            return suffix
        for value in types:
            if value in suffix:
                continue
            child = (value, *suffix)
            count = tracker.unseen_count(length, suffix=child)
            if rank < count:
                suffix = child
                break
            rank -= count
        else:
            raise ValueError("rank outside unseen block")
    return suffix


def rank_path(tracker: CoverageView, types: Path, maximum: int, rank: int) -> Path:
    """Bijection between unseen uniform integer ranks and forward paths."""
    if rank >= 0:
        for length in range(1, maximum + 1):
            count = tracker.unseen_count(length)
            if rank < count:
                return _unrank(tracker, tuple(sorted(types)), length, (), rank, count)
            rank -= count
    raise ValueError("unseen path rank out of bounds")


class RandomStrategy:
    """Draw one uniform order without constructing the permutation space."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def propose(self, ctx: TargetContext) -> TargetProposal | None:
        count = sum(ctx.tracker.unseen_count(i) for i in range(1, ctx.max_length + 1))
        if not count:
            return None
        rank = _rng(ctx, self.seed, "path-rank").randrange(count)
        path = rank_path(ctx.tracker, ctx.transforms, ctx.max_length, rank)
        return TargetProposal(PathSpec(path), path)

    def observe(self, ctx: TargetContext, obs: Observation) -> None:
        pass


class GreedyCoverageStrategy:
    """Choose a set by unseen forward nodes and pairs with admissible pruning."""

    def __init__(
        self, criterion: Literal["PAIRWISE", "EXHAUSTIVE"] = "PAIRWISE", seed: int = 0
    ) -> None:
        if criterion not in ("PAIRWISE", "EXHAUSTIVE"):
            raise ValueError("unknown greedy criterion")
        self.criterion = criterion
        self.seed = seed

    def propose(self, ctx: TargetContext) -> TargetProposal | None:
        types = list(ctx.transforms)
        _rng(ctx, self.seed, "combination-order").shuffle(types)
        missing = (
            ctx.tracker.unattempted_requirements()
            if self.criterion == "PAIRWISE"
            else frozenset()
        )
        nodes = {r[1] for r in missing if r[0] == "node"}
        pairs = {frozenset(r[1:]) for r in missing if r[0] == "pair"}
        best = -1
        winner = None
        neighbors = {t: {u for u in types if frozenset((t, u)) in pairs} for t in types}

        def visit(prefix: Path, start: int, h: int, gain: int) -> None:
            nonlocal best, winner
            # Depth-first combination order is the tie-breaker for a fixed size.
            if gain + h + h * len(prefix) + h * (h - 1) // 2 <= best:
                return
            if not h:
                spec = PathSpec(prefix)
                if ctx.tracker.unseen_count(len(prefix), target=spec):
                    best, winner = gain, TargetProposal(spec)
                return
            remaining = types[start:]
            scores = [
                int(t in nodes) + sum(u in neighbors[t] for u in prefix)
                for t in remaining
            ]
            if (
                gain
                + sum(sorted(scores, reverse=True)[:h])
                + min(len(pairs), h * (h - 1) // 2)
                <= best
            ):
                return
            for i in range(len(remaining) - h + 1):
                visit((*prefix, remaining[i]), start + i + 1, h - 1, gain + scores[i])
                if best >= gain + h + h * len(prefix) + h * (h - 1) // 2:
                    break

        for size in range(1, ctx.max_length + 1):
            if not ctx.tracker.unseen_count(size):
                continue
            if not nodes and not pairs:
                for path in itertools.combinations(types, size):
                    spec = PathSpec(path)
                    if ctx.tracker.unseen_count(size, target=spec):
                        return TargetProposal(spec)
            visit((), 0, size, 0)
        return winner

    def observe(self, ctx: TargetContext, obs: Observation) -> None:
        pass


def _gain(ctx: TargetContext) -> Callable[[Path], int]:
    missing = ctx.tracker.unattempted_requirements()
    return lambda path: len(ctx.tracker.requirements_of(path) & missing)


Bucket = tuple[ContextKey, int, Path, str]
History = tuple[Bucket, Path, tuple[RepresentationClass, ...], int]


def _bucket(ctx: TargetContext) -> Bucket:
    return ctx.context, ctx.parameter_budget, ctx.transforms, policy().fingerprint()


def _bound(budget: int, length: int) -> int:
    return min(ALPHABET_SIZE, max(0, budget - length + 1))


class BanditStrategy:
    """Pool class-set outcomes along suffixes, one sampled tree per proposal."""

    def __init__(
        self,
        seed: int = 0,
        *,
        suffix_depth: Literal[1, 2, "full", "adaptive"] = "adaptive",
        coverage_guidance: bool = True,
    ) -> None:
        if not valid_depth(suffix_depth) or type(coverage_guidance) is not bool:
            raise ValueError("invalid suffix depth or guidance")
        self.seed = seed
        self.suffix_depth = suffix_depth
        self.coverage_guidance = coverage_guidance
        self._roots: dict[Bucket, dict[tuple[int, T], Node]] = {}

    def propose(self, ctx: TargetContext) -> TargetProposal | None:
        stream = _round_rng(ctx, self.seed)
        roots = self._roots.get(_bucket(ctx), {})
        scores: dict[tuple[int, Path], float] = {}
        splits: dict[tuple[int, Path], bool] = {}
        seen = ctx.tracker.seen_classes()
        empty = Node()

        def score(path: Path) -> float:
            length = len(path)
            node = roots.get((length, path[-1]), empty)
            depth = 1
            while depth < length:
                identity = (length, path[-depth:])
                if identity not in splits:
                    mode = self.suffix_depth
                    splits[identity] = (
                        mode == "full"
                        or (isinstance(mode, int) and depth < mode)
                        or (
                            mode == "adaptive"
                            and stream("split", *identity).random() < node.split
                        )
                    )
                if not splits[identity]:
                    break
                depth += 1
                node = node.children.get(path[-depth], empty)
            key = (length, path[-depth:])
            if key not in scores:
                scores[key] = node.draw(
                    stream("dirichlet", *key),
                    _bound(ctx.parameter_budget, length),
                    seen,
                )
            return scores[key]

        winners: list[Path] = []
        best = -1.0
        for length in range(1, ctx.max_length + 1):
            for last in ctx.transforms:
                count = ctx.tracker.unseen_count(length, suffix=(last,))
                if not count:
                    continue
                rank = stream("suffix-rank", length, last).randrange(count)
                sampled = _unrank(
                    ctx.tracker, ctx.transforms, length, (last,), rank, count
                )
                # At depth one every ordering reaches exactly the same leaf.
                # Keep permutation order for seeded ties and both gain decisions.
                shared = score(sampled) if self.suffix_depth == 1 else None
                for prefix in itertools.permutations(sorted(sampled[:-1])):
                    path = (*prefix, last)
                    if ctx.tracker.is_seen(path):
                        continue
                    value = shared if shared is not None else score(path)
                    if value > best:
                        best = value
                        winners.clear()
                    if value == best:
                        winners.append(path)
        if not winners:
            return None
        stream("score-ties").shuffle(winners)
        seeded = winners[0]
        gain = max(winners, key=_gain(ctx)) if len(winners) > 1 else seeded
        winner = gain if self.coverage_guidance else seeded
        return TargetProposal(
            PathSpec(winner),
            winner,
            GuidanceDecision(winner, len(winners), seeded, gain),
        )

    def _learn(self, bucket: Bucket, path: Path, outcome: Outcome, n: int) -> None:
        length = len(path)
        root = self._roots.setdefault(bucket, {}).setdefault((length, path[-1]), Node())
        root.update(path[:-1], outcome, _bound(bucket[1], length), n)

    def observe(self, ctx: TargetContext, obs: Observation) -> None:
        if obs.interruption is None and obs.termination in (
            "budget_exhausted",
            "candidates_exhausted",
        ):
            self._learn(_bucket(ctx), obs.path, obs.classes, 1)

    def history(self) -> Iterator[History]:
        """Export sparse terminal counts only. Internal levels are derived exactly once."""

        def descend(bucket: Bucket, node: Node, path: Path) -> Iterator[History]:
            if not node.children:
                for outcome, n in sorted(
                    node.counts.items(), key=lambda pair: sorted(pair[0])
                ):
                    yield bucket, path, tuple(sorted(outcome)), n
            for t, child in sorted(node.children.items()):
                yield from descend(bucket, child, (t, *path))

        for bucket, roots in sorted(self._roots.items()):
            for (_, t), root in sorted(roots.items()):
                yield from descend(bucket, root, (t,))

    def restore(self, history: Sequence[History]) -> None:
        """Build a replacement tree from validated terminal counts."""
        fresh = BanditStrategy(
            self.seed,
            suffix_depth=self.suffix_depth,
            coverage_guidance=self.coverage_guidance,
        )
        for bucket, path, labels, n in history:
            context, budget, vocab, fingerprint = bucket
            if (
                not positive(n)
                or not positive(budget)
                or len(context) != 7
                or fingerprint != policy().fingerprint()
                or not set(path) <= set(vocab)
                or not 1 <= len(path) <= 5
                or len(path) != len(set(path))
                or len(set(labels)) != len(labels)
                or len(labels) > _bound(budget, len(path))
            ):
                raise ValueError("invalid posterior")
            fresh._learn(bucket, path, frozenset(labels), n)
        self._roots = fresh._roots


class ObservationError(RuntimeError):
    """A failed post-commit callback. The caller still owns these retained groups."""

    def __init__(self, retained: tuple[ValidatedCandidate, ...]) -> None:
        super().__init__("strategy feedback failed after coverage commit")
        self.retained = retained


class PathExplorer:
    """One reservation and one read-only view for a single primary."""

    def __init__(
        self,
        initial: RepresentationState,
        transforms: Sequence[T],
        strategy: TargetStrategy,
        seed: int,
        max_length: int = 3,
        paths_per_target: int | None = None,
        guided: bool = True,
        *,
        path_budget: int = 256,
        parameter_budget: int = 32,
    ) -> None:
        if (
            not all(positive(v) for v in (max_length, path_budget, parameter_budget))
            or max_length > 5
            or type(seed) is not int
            or type(guided) is not bool
            or isinstance(strategy, RandomStrategy)
            and guided
            or isinstance(strategy, (GreedyCoverageStrategy, BanditStrategy))
            and not guided
            or paths_per_target is not None
            and (
                not positive(paths_per_target)
                or isinstance(strategy, (RandomStrategy, BanditStrategy))
            )
        ):
            raise ValueError("invalid explorer settings")
        maximum = (
            0
            if 0 in initial.shape
            else 1
            if not initial.shape
            else min(max_length, len(transforms))
        )
        tracker = CoverageTracker(transforms, maximum)
        tracker.register_original(initial)
        self._tracker = tracker
        self.tracker: CoverageView = _View(tracker)
        self._ctx = TargetContext(
            initial,
            context_of(initial),
            seed,
            tuple(sorted(transforms)),
            maximum,
            parameter_budget,
            self.tracker,
        )
        self._strategy = strategy
        self._budget = path_budget
        self._guided = guided
        self._cap = paths_per_target
        self._active: PathSpec | None = None
        self._count = 0
        self._pending: Path | None = None
        self._guidance: list[GuidanceDecision] = []
        self._quarantined = False

    def _available(self) -> bool:
        return (
            not self._quarantined
            and self.tracker.report().paths_attempted + int(self._pending is not None)
            < self._budget
            and any(
                self.tracker.unseen_count(k) for k in range(1, self._ctx.max_length + 1)
            )
        )

    def _verify(self, spec: PathSpec) -> int:
        if not isinstance(spec, PathSpec):
            raise ValueError("invalid target specification")  # noqa: TRY004 - Explorer FR-2
        return self.tracker.unseen_count(len(spec.transformations), target=spec)

    def next_target(self) -> TargetProposal | None:
        """Preview a fresh proposal. No state or random stream is consumed."""
        if not self._available():
            return None
        proposal = self._strategy.propose(self._ctx)
        if not isinstance(proposal, TargetProposal) or not self._verify(proposal.spec):
            raise ValueError("premature exhaustion or unavailable proposal")
        if proposal.path is not None:
            p = proposal.path
            if (
                not isinstance(p, tuple)
                or not all(isinstance(t, T) for t in p)
                or tuple(sorted(p)) != proposal.spec.transformations
                or self.tracker.is_seen(p)
            ):
                raise ValueError("invalid proposed order")
        if proposal.guidance and proposal.guidance.path != proposal.path:
            raise ValueError("guidance does not match proposal")
        return proposal

    def paths_for(self, spec: PathSpec) -> tuple[Path, ...]:
        self._verify(spec)
        paths = [
            p
            for p in itertools.permutations(spec.transformations)
            if not self.tracker.is_seen(p)
        ]
        _rng(
            self._ctx, getattr(self._strategy, "seed", 0), "order", spec.transformations
        ).shuffle(paths)
        paths.sort(key=_gain(self._ctx), reverse=True)
        return tuple(paths)

    def next_path(self) -> Path | None:
        """Reserve one unseen order, retaining a delegated target only for positive gain."""
        if self._pending:
            raise ValueError("pending path has not been reported")
        if not self._available():
            return None
        if self._active and (self._cap is None or self._count < self._cap):
            remaining = self.paths_for(self._active)
            if remaining and _gain(self._ctx)(remaining[0]):
                self._pending = remaining[0]
                self._count += 1
                return self._pending
        proposal = self.next_target()
        if proposal is None:
            return None
        if proposal.path is not None:
            self._active = None
            self._count = 0
            self._pending = proposal.path
        else:
            self._active = proposal.spec
            self._count = 1
            self._pending = self.paths_for(self._active)[0]
        if proposal.guidance:
            self._guidance.append(proposal.guidance)
        return self._pending

    def issued_state(
        self,
    ) -> tuple[Path, PathSpec | None, int, GuidanceDecision | None]:
        if not self._pending:
            raise ValueError("missing issued path")
        return (
            self._pending,
            self._active,
            self._count,
            self._guidance[-1] if self._guidance else None,
        )

    def restore_issue(
        self,
        path: Path,
        active: PathSpec | None,
        count: int,
        decision: GuidanceDecision | None,
    ) -> None:
        """Restore a committed reservation without resampling its proposal."""
        if self._pending or not self._available() or self.tracker.is_seen(path):
            raise ValueError("unavailable journaled path")
        self.tracker.requirements_of(path)
        if (active and PathSpec(path) != active) or (
            decision and decision.path != path
        ):
            raise ValueError("inconsistent saved reservation")
        self._pending, self._active, self._count = path, active, count
        if decision:
            self._guidance.append(decision)

    def report(self, result: ExecutionResult) -> tuple[ValidatedCandidate, ...]:
        """Register the pending path once and deliver its observation to the strategy."""
        return self._register(result, failed_feedback=False)

    def restore_failed_feedback(
        self, result: ExecutionResult
    ) -> tuple[ValidatedCandidate, ...]:
        """Restore committed keys after a recorded feedback failure without calling observe."""
        return self._register(result, failed_feedback=True)

    def _register(
        self, result: ExecutionResult, *, failed_feedback: bool
    ) -> tuple[ValidatedCandidate, ...]:
        if (
            self._pending is None
            or not isinstance(result, ExecutionResult)
            or result.path != self._pending
            or type(result.branches_used) is not int
            or result.branches_used > self._ctx.parameter_budget
            or (
                result.termination == "budget_exhausted"
                and result.branches_used != self._ctx.parameter_budget
            )
            or len(result.candidates)
            > max(0, self._ctx.parameter_budget - len(result.path) + 1)
        ):
            raise ValueError("invalid pending report or branch count")
        seen = self.tracker.seen_classes()
        records = self._tracker.record_path(result)
        self._pending = None
        retained = tuple(
            c for c, r in zip(result.candidates, records, strict=True) if r.is_new
        )
        if failed_feedback:
            self._quarantined = True
            return retained
        classes = frozenset(r.representation_class for r in records)
        obs = Observation(
            result.path,
            classes,
            len(classes - seen),
            result.termination,
            result.interruption,
        )
        try:
            self._strategy.observe(self._ctx, obs)
        except Exception as exc:
            self._quarantined = True
            raise ObservationError(retained) from exc
        return retained

    def guidance_decisions(self) -> tuple[GuidanceDecision, ...]:
        return tuple(self._guidance)


__all__ = [
    "BanditStrategy",
    "GreedyCoverageStrategy",
    "ObservationError",
    "PathExplorer",
    "RandomStrategy",
    "TargetProposal",
    "context_of",
    "rank_path",
    "reward_bins",
    "split_probability",
]
