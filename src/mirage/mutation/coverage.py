"""One atomic writer per primary for measured phase coverage and novelty."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import get_args

import torch

from mirage.contracts import (
    CoverageReport,
    CoverageRequirement,
    ExecutionResult,
    FailureCategory,
    Path,
    PathSpec,
    PathStatistics,
    Phase,
    PhaseCoverage,
    RepresentationClass,
    RepresentationRecord,
    RepresentationState,
    TransformationType,
    representation_class,
    representation_hash,
    representation_key,
)
from mirage.mutation.state import inspect_tensor

_PHASES = (
    "backward",
    "prepare",
    "forward",
    "alias_reconstruction",
    "inspect",
    "validate",
)
_STOPS = {
    "resource_limit": "resource_limit",
    "environment": "environment",
    "crashed": "unexpected",
}
_NORMAL = {"budget_exhausted", "candidates_exhausted"}


def _requirements(path: Path) -> set[CoverageRequirement]:
    req: set[CoverageRequirement] = {("node", t) for t in path}
    req.update(("pair", a, b) for a, b in itertools.combinations(sorted(path), 2))
    req.update(("edge", a, b) for a, b in itertools.pairwise(path))
    return req


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


@dataclass
class _Visits:
    seen: set[CoverageRequirement] = field(default_factory=set)
    counts: Counter[str] = field(default_factory=Counter)

    def update(self, requirements: set[CoverageRequirement]) -> None:
        for requirement in requirements - self.seen:
            self.counts[requirement[0]] += 1
            self.seen.add(requirement)


@dataclass
class _Phase:
    attempted: _Visits = field(default_factory=_Visits)
    succeeded: _Visits = field(default_factory=_Visits)

    def snapshot(self, totals: Counter[str]) -> PhaseCoverage:
        counts = (totals, self.attempted.counts, self.succeeded.counts)
        return PhaseCoverage(
            *(count[kind] for kind in ("node", "pair", "edge") for count in counts)
        )


def _matches(t: torch.Tensor, s: RepresentationState) -> bool:
    """Verify the tensor against the recorded key without reading logical values."""
    if not isinstance(t, torch.Tensor) or not isinstance(s, RepresentationState):
        return False
    # Key serialization stringifies these fields. Reject string substitutes
    # before comparing the rest of the layout against the Registry snapshot.
    if (t.dtype, t.device, t.layout) != (s.dtype, s.device, s.layout):
        return False
    actual = inspect_tensor(t)
    return (
        representation_key(actual) == representation_key(s)
        and actual.requires_grad == s.requires_grad
        and actual.storage_nbytes == s.storage_nbytes
    )


def _validate(result: ExecutionResult, original_key: tuple) -> None:
    """Check structural invariants before any attempt can affect counters."""
    length = len(result.path)
    interrupted = result.termination in _STOPS
    _require(
        type(result.trace_complete) is bool
        and (interrupted or result.termination in _NORMAL and result.trace_complete),
        "invalid termination or incomplete normal trace",
    )
    _require(
        isinstance(result.attempts, tuple) and isinstance(result.candidates, tuple),
        "invalid trace containers",
    )
    if interrupted:
        _require(
            result.interruption is not None
            and result.interruption.category == _STOPS[result.termination],
            "missing or incompatible interruption",
        )
    else:
        _require(result.interruption is None, "unexpected interruption")
    _require(bool(result.attempts) or not result.trace_complete, "missing attempt")
    previous = ()
    used = 0
    successes = 0
    for i, attempt in enumerate(result.attempts):
        last = i == len(result.attempts) - 1
        partial = last and not result.trace_complete
        back = attempt.backward
        fwd = attempt.forward
        phases = attempt.phases
        _require(
            isinstance(back, tuple)
            and isinstance(fwd, tuple)
            and all(
                type(s.index) is int
                and (s.params is None or isinstance(s.params, Mapping))
                and (s.after is None or isinstance(s.after, RepresentationState))
                and (s.params is not None or s.after is None)
                for s in (*back, *fwd)
            )
            and all(s.params is not None for s in fwd),
            "invalid step metadata",
        )
        _require(
            (
                attempt.source_state is None
                or "prepare" in phases
                and isinstance(attempt.source_state, RepresentationState)
                and attempt.source_state.is_contiguous
            )
            and (
                attempt.candidate_state is None
                or "inspect" in phases
                and isinstance(attempt.candidate_state, RepresentationState)
            ),
            "invalid state phase",
        )
        _require(
            phases == _PHASES[: len(phases)] and (bool(phases) or partial),
            "invalid phase order",
        )
        _require(
            tuple(step.index for step in back)
            == tuple(reversed(range(length)))[: len(back)],
            "invalid backward indices",
        )
        _require(
            tuple(step.index for step in fwd) == tuple(range(length))[: len(fwd)],
            "invalid forward indices",
        )
        shared = attempt.shared_prefix
        _require(
            type(shared) is int
            and 0 <= shared <= len(back)
            and shared < length
            and previous[:shared] == back[:shared]
            and all(s.after is not None for s in back[:shared]),
            "invalid shared ancestry",
        )
        used += sum(step.params is not None for step in back[shared:])
        previous = back
        _require(
            all(
                step.params is not None and step.after is not None
                for step in back[:-1] + fwd[:-1]
            ),
            "incomplete prefix",
        )
        if "prepare" in phases or fwd:
            _require(
                len(back) == length
                and all(s.params is not None and s.after is not None for s in back),
                "incomplete preimage",
            )
        if fwd:
            _require(
                "forward" in phases and attempt.source_state is not None,
                "forward without prepared source",
            )
            _require(
                all(s.params == back[length - 1 - s.index].params for s in fwd),
                "parameter disagreement",
            )
        if "alias_reconstruction" in phases:
            _require(
                len(fwd) == length
                and all(s.after is not None for s in fwd)
                or (
                    len(fwd) == length
                    and attempt.failure is not None
                    and phases[-1] in ("inspect", "alias_reconstruction")
                ),
                "incomplete forward",
            )
        failure = attempt.failure
        if failure is not None:
            _require(
                failure.category in get_args(FailureCategory) and bool(failure.reason),
                "unknown failure",
            )
            _require(
                (partial and failure.phase is None)
                or (bool(phases) and failure.phase == phases[-1]),
                "wrong failure phase",
            )
            if failure.failed_step is not None:
                trace = back if failure.phase == "backward" else fwd
                _require(
                    type(failure.failed_step) is int
                    and failure.phase in ("backward", "forward")
                    and bool(trace)
                    and failure.failed_step == trace[-1].index,
                    "wrong failed step",
                )
            if failure.category == "no_candidates":
                _require(
                    bool(back)
                    and back[-1].params is None
                    and back[-1].after is None
                    and not fwd,
                    "empty choices charged",
                )
            if failure.category == "budget_exhausted":
                _require(
                    last
                    and failure.failed_step is None
                    and (
                        result.termination == "budget_exhausted"
                        or partial
                        and interrupted
                    )
                    and len(back) < length,
                    "bad partial budget stop",
                )
            if failure.category in _STOPS.values():
                _require(
                    last and failure == result.interruption, "nonterminal interruption"
                )
            continue
        _require(
            phases == _PHASES
            and attempt.candidate_state is not None
            and successes < len(result.candidates),
            "successful attempt missing candidate or validation",
        )
        candidate = result.candidates[successes]
        successes += 1
        _require(
            type(candidate.attempt_index) is int
            and candidate.attempt_index == i
            and candidate.state == attempt.candidate_state
            and candidate.params == tuple(s.params for s in fwd)
            and isinstance(candidate.references, Mapping)
            and isinstance(candidate.reference_states, Mapping)
            and candidate.references.keys()
            == candidate.reference_states.keys()
            == candidate.state.relationships.keys()
            and _matches(candidate.result_tensor, candidate.state)
            and all(
                isinstance(k, str)
                and _matches(t, candidate.reference_states[k])
                and candidate.state.relationships[k].same_object
                == (t is candidate.result_tensor)
                for k, t in candidate.references.items()
            )
            and fwd[-1].after is not None
            and representation_key(fwd[-1].after)
            == representation_key(candidate.state),
            "candidate does not match attempt",
        )
        _require(
            representation_key(candidate.state) != original_key,
            "candidate repeats original key",
        )
    if interrupted and result.trace_complete:
        _require(
            result.attempts[-1].failure == result.interruption,
            "missing terminal failure",
        )
    _require(successes == len(result.candidates), "unmatched candidate")
    _require(
        type(result.branches_used) is int and used == result.branches_used,
        "incorrect branch cost",
    )


class CoverageTracker:
    """Commit one path at a time, retaining the first occurrence of each primary key."""

    def __init__(
        self, transforms: Sequence[TransformationType], max_length: int
    ) -> None:
        if (
            not transforms
            or not all(isinstance(t, TransformationType) for t in transforms)
            or len(set(transforms)) != len(transforms)
            or type(max_length) is not int
            or not 0 <= max_length <= min(5, len(transforms))
        ):
            raise ValueError("invalid vocabulary or effective maximum")
        self._types = frozenset(transforms)
        self._maximum = max_length
        possible: set[CoverageRequirement] = set()
        if max_length:
            possible.update(("node", t) for t in transforms)
        if max_length >= 2:
            possible.update(
                ("pair", a, b) for a, b in itertools.combinations(sorted(transforms), 2)
            )
            possible.update(
                ("edge", a, b) for a, b in itertools.permutations(transforms, 2)
            )
        self._possible = frozenset(possible)
        self._totals: Counter[str] = Counter(r[0] for r in possible)
        self._phases = {p: _Phase() for p in ("construction", "forward")}
        self._paths_succeeded = 0
        self._branches_used = 0
        self._forward_calls = 0
        self._valid_candidates = 0
        self._rows: dict[Path, PathStatistics] = {}
        self._counts: Counter[tuple[int, Path]] = Counter()
        self._sets: Counter[Path] = Counter()
        self._keys: set[tuple] = set()
        self._classes: set[RepresentationClass] = set()
        self._original: tuple | None = None
        self._cached: CoverageReport | None = None

    def _check(self, path: Path) -> None:
        if (
            not isinstance(path, tuple)
            or not 1 <= len(path) <= self._maximum
            or not all(
                isinstance(t, TransformationType) and t in self._types for t in path
            )
            or len(set(path)) != len(path)
        ):
            raise ValueError("path not in search space")

    def is_seen(self, path: Path) -> bool:
        return path in self._rows

    def register_original(self, state: RepresentationState) -> None:
        if self._original is not None or not isinstance(state, RepresentationState):
            raise ValueError("register exactly one original state")
        self._original = representation_key(state)
        self._keys.add(self._original)
        self._classes.add(representation_class(state))

    def unseen_count(
        self, length: int, *, suffix: Path = (), target: PathSpec | None = None
    ) -> int:
        if (
            type(length) is not int
            or not 1 <= length <= self._maximum
            or not isinstance(suffix, tuple)
            or len(suffix) > length
        ):
            raise ValueError("invalid length or suffix")
        if target is not None:
            if (
                suffix
                or not isinstance(target, PathSpec)
                or len(target.transformations) != length
            ):
                raise ValueError("invalid target and suffix")
            self._check(target.transformations)
            return math.factorial(length) - self._sets[target.transformations]
        if suffix:
            self._check(suffix)
        return (
            math.perm(len(self._types) - len(suffix), length - len(suffix))
            - self._counts[length, suffix]
        )

    def requirements_of(self, path: Path) -> frozenset[CoverageRequirement]:
        self._check(path)
        return frozenset(_requirements(path))

    def seen_classes(self) -> frozenset[RepresentationClass]:
        return frozenset(self._classes)

    def unattempted_requirements(
        self, phase: Phase = "forward"
    ) -> frozenset[CoverageRequirement]:
        if phase not in self._phases:
            raise ValueError("unknown phase")
        current = self._phases[phase]
        return self._possible - current.attempted.seen

    def record_path(self, result: ExecutionResult) -> tuple[RepresentationRecord, ...]:
        """Validate the entire result and stage each novelty decision before committing."""
        if self._original is None or not isinstance(result, ExecutionResult):
            raise ValueError("missing original or malformed result")
        path = result.path
        self._check(path)
        if self.is_seen(path):
            raise ValueError("repeated path")
        try:
            _validate(result, self._original)
        except (TypeError, AttributeError, IndexError, KeyError, RuntimeError) as exc:
            raise ValueError("malformed result") from exc
        keys: set[tuple] = set()
        classes: set[RepresentationClass] = set()
        records = []
        for candidate in result.candidates:
            key = representation_key(candidate.state)
            label = representation_class(candidate.state)
            records.append(
                RepresentationRecord(
                    candidate.attempt_index,
                    key,
                    label,
                    key not in self._keys and key not in keys,
                    label not in self._classes and label not in classes,
                )
            )
            keys.add(key)
            classes.add(label)
        new = sum(r.is_new for r in records)
        stats = PathStatistics(
            path,
            result.termination,
            result.trace_complete,
            result.interruption,
            result.branches_used,
            sum(len(a.forward) for a in result.attempts),
            len(records),
            len(records) - new,
            new,
            sum(r.is_new_class for r in records),
        )
        # _validate checks that retries follow prefixes of the same index order
        # in each phase. The longest witnessed prefix contains every shorter
        # one's requirements. A validated candidate witnesses both full orders.
        backward = max((a.backward for a in result.attempts), key=len, default=())
        forward = max((a.forward for a in result.attempts), key=len, default=())
        for phase, trace in (("construction", backward), ("forward", forward)):
            if not trace:
                continue
            requirements = _requirements(tuple(path[s.index] for s in trace))
            self._phases[phase].attempted.update(requirements)
            if stats.valid_candidates:
                self._phases[phase].succeeded.update(requirements)
        self._paths_succeeded += int(stats.valid_candidates > 0)
        self._branches_used += stats.branches_used
        self._forward_calls += stats.forward_calls
        self._valid_candidates += stats.valid_candidates
        self._rows[path] = stats
        for start in range(len(path) + 1):
            self._counts[len(path), path[start:]] += 1
        self._sets[tuple(sorted(path))] += 1
        self._keys.update(keys)
        self._classes.update(classes)
        self._cached = None
        return tuple(records)

    def report(self) -> CoverageReport:
        if self._cached is None:
            original = int(self._original is not None)
            unique = len(self._keys) - original
            self._cached = CoverageReport(
                self._phases["construction"].snapshot(self._totals),
                self._phases["forward"].snapshot(self._totals),
                len(self._rows),
                self._paths_succeeded,
                self._branches_used,
                self._forward_calls,
                self._valid_candidates,
                self._valid_candidates - unique,
                unique,
                len(self._classes) - original,
                tuple(self._rows.values()),
            )
        return self._cached


__all__ = [
    "CoverageTracker",
    "representation_class",
    "representation_hash",
    "representation_key",
]
