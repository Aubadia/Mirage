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
class _Phase:
    possible: frozenset[CoverageRequirement]
    attempted: set[CoverageRequirement] = field(default_factory=set)
    succeeded: set[CoverageRequirement] = field(default_factory=set)

    def snapshot(self) -> PhaseCoverage:
        counts = [
            Counter(r[0] for r in s)
            for s in (self.possible, self.attempted, self.succeeded)
        ]
        return PhaseCoverage(
            *(count[kind] for kind in ("node", "pair", "edge") for count in counts)
        )


def _matches(t: torch.Tensor, s: RepresentationState) -> bool:
    """Check payload metadata without recomputing semantic validation or reading values."""
    return bool(
        isinstance(t, torch.Tensor)
        and isinstance(s, RepresentationState)
        and t.layout == s.layout
        and t.dtype == s.dtype
        and t.device == s.device
        and tuple(t.shape) == s.shape
        and t.stride() == s.stride
        and t.storage_offset() == s.storage_offset
        and t.is_conj() == s.is_conj
        and t.is_neg() == s.is_neg
        and t._is_view() == s.is_view
        and t.is_pinned() == s.is_pinned
        and t.requires_grad == s.requires_grad
        and t.untyped_storage().nbytes() == s.storage_nbytes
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
        self._phases = {
            p: _Phase(frozenset(possible)) for p in ("construction", "forward")
        }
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
        return current.possible - current.attempted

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
        visits = [
            (
                phase,
                _requirements(tuple(path[s.index] for s in trace)),
                a.failure is None,
            )
            for a in result.attempts
            for phase, trace in (("construction", a.backward), ("forward", a.forward))
        ]
        for phase, requirements, success in visits:
            self._phases[phase].attempted.update(requirements)
            if success:
                self._phases[phase].succeeded.update(requirements)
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
            rows = tuple(self._rows.values())
            self._cached = CoverageReport(
                self._phases["construction"].snapshot(),
                self._phases["forward"].snapshot(),
                len(rows),
                sum(r.valid_candidates > 0 for r in rows),
                sum(r.branches_used for r in rows),
                sum(r.forward_calls for r in rows),
                sum(r.valid_candidates for r in rows),
                sum(r.duplicate_keys for r in rows),
                sum(r.new_keys for r in rows),
                sum(r.new_classes for r in rows),
                rows,
            )
        return self._cached


__all__ = [
    "CoverageTracker",
    "representation_class",
    "representation_hash",
    "representation_key",
]
