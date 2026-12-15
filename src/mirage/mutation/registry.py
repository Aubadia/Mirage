"""Budgeted reverse DFS and forward execution. Each call returns one path report."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import torch

from mirage.contracts import (
    AttemptRecord,
    ExecutionPhase,
    ExecutionResult,
    FailureInfo,
    Path,
    PathParams,
    PathSpec,
    RepresentationState,
    StepRecord,
    Termination,
    ValidatedCandidate,
    representation_key,
)
from mirage.errors import infrastructure, memory_error
from mirage.mutation.groups import (
    AliasConflict,
    Inapplicable,
    ResourceLimit,
    copy_group,
    reconstruct,
)
from mirage.mutation.policy import policy, positive
from mirage.mutation.state import exact_equal, inspect_tensor, shares_storage
from mirage.mutation.transformations import TRANSFORMATIONS


# During item execution the Engine binds a durable sink. Registry never knows
# the tracker or item layout. Failures in storage must propagate out of search.
@dataclass(frozen=True)
class RegistryHooks:
    checkpoint: Callable[[int, AttemptRecord, ValidatedCandidate | None, int], None]
    progress: Callable[[str, int, int], None]


_HOOKS: ContextVar[RegistryHooks | None] = ContextVar("registry_hooks", default=None)


@contextmanager
def registry_hooks(hooks: RegistryHooks) -> Generator[None]:
    token = _HOOKS.set(hooks)
    try:
        yield
    finally:
        _HOOKS.reset(token)


def _check(
    t: torch.Tensor, path: Path, budget: int, refs: Mapping[str, torch.Tensor]
) -> None:
    if (
        not isinstance(t, torch.Tensor)
        or not isinstance(path, tuple)
        or not isinstance(refs, Mapping)
    ):
        raise TypeError("expected tensor, ordered tuple and mapping")
    PathSpec(path)
    if not positive(budget):
        raise ValueError("positive integer parameter budget required")
    if not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in refs.items()
    ):
        raise TypeError("expected named tensor references")
    if t.layout != torch.strided or t.is_nested or t.is_quantized or t.is_meta:
        raise ValueError("unsupported tensor")
    for peer in refs.values():
        if (
            peer.dtype != t.dtype
            or peer.layout != torch.strided
            or not shares_storage(t, peer)
        ):
            raise ValueError(
                "references must form one common storage, dtype and device"
            )


def prepare_source(preimage_tensor: torch.Tensor) -> torch.Tensor:
    """Make a contiguous source from a private working preimage."""
    if not isinstance(preimage_tensor, torch.Tensor):
        raise TypeError("tensor required")
    return preimage_tensor.contiguous()


def execute_forward(
    source_tensor: torch.Tensor, path: Path, params: PathParams
) -> torch.Tensor:
    """Apply each saved choice once in forward order without sampling."""
    _check(source_tensor, path, 1, {})
    if not isinstance(params, tuple) or any(not isinstance(p, Mapping) for p in params):
        raise TypeError("expected tuple of parameter mappings")
    if len(params) != len(path):
        raise ValueError("one parameter mapping per transformation required")
    current = source_tensor
    for op, p in zip(path, params, strict=True):
        current = TRANSFORMATIONS[op].apply(current, p)
    return current


def validate_result(
    original_tensor: torch.Tensor,
    result_tensor: torch.Tensor,
    *,
    original_state: RepresentationState,
    state: RepresentationState,
) -> bool:
    """Check the primary's semantics and novelty against the unmodified original."""
    if not all(
        isinstance(t, torch.Tensor) for t in (original_tensor, result_tensor)
    ) or not all(isinstance(s, RepresentationState) for s in (original_state, state)):
        raise TypeError("expected tensors and inspected states")
    return (
        original_tensor.requires_grad == result_tensor.requires_grad
        and original_state.requires_grad == state.requires_grad
        and representation_key(original_state) != representation_key(state)
        and exact_equal(original_tensor, result_tensor)
    )


def _check_snapshot(t: torch.Tensor) -> None:
    if (
        max(t.numel(), t.untyped_storage().nbytes() // t.element_size())
        > policy().preimage_limit
    ):
        raise ResourceLimit("working snapshot exceeds preimage limit")


def _private(t: torch.Tensor) -> torch.Tensor:
    _check_snapshot(t)
    return copy_group({0: t})[0]


@dataclass
class _Trace:
    backward: list[StepRecord] = field(default_factory=list)
    shared: int = 0
    forward: list[StepRecord] = field(default_factory=list)
    phases: list[ExecutionPhase] = field(default_factory=lambda: ["backward"])
    source: RepresentationState | None = None
    state: RepresentationState | None = None
    step: int | None = None
    alias_work: int = 0

    def params(self) -> PathParams:
        return tuple(s.params for s in reversed(self.backward) if s.params is not None)

    def freeze(self, failure: FailureInfo | None) -> AttemptRecord:
        return AttemptRecord(
            tuple(self.phases),
            tuple(self.backward),
            self.shared,
            tuple(self.forward),
            self.source,
            self.state,
            failure,
        )


class _Search:
    def __init__(self, path: Path, budget: int):
        self.path = path
        self.budget = budget
        self.used = 0
        self.attempts: list[AttemptRecord] = []
        self.candidates: list[ValidatedCandidate] = []
        self.trace = _Trace()
        self.termination: Termination = "candidates_exhausted"
        self.interruption: FailureInfo | None = None
        self.hooks = _HOOKS.get()
        self.publishing = False

    def progress(self, phase: str, number: int) -> None:
        if self.hooks:
            self.publishing = True
            self.hooks.progress(phase, len(self.attempts), number)
            self.publishing = False

    def finish(
        self,
        failure: FailureInfo | None = None,
        candidate: ValidatedCandidate | None = None,
    ) -> None:
        record = self.trace.freeze(failure)
        if self.hooks:
            self.publishing = True
            self.hooks.checkpoint(
                len(self.attempts), record, candidate, self.trace.alias_work
            )
            self.publishing = False
        self.attempts.append(record)
        if candidate is not None:
            self.candidates.append(candidate)

    def stop(self, exc: Exception) -> None:
        # A journal conflict, interrupted write or failed sync cannot be
        # reported through the same failed sink as a transformation crash.
        if self.publishing or (
            isinstance(exc, OSError) and not isinstance(exc, InterruptedError)
        ):
            raise exc
        if isinstance(exc, ResourceLimit) or memory_error(exc):
            self.termination = "resource_limit"
            category = "resource_limit"
        elif isinstance(exc, InterruptedError) or infrastructure(exc):
            self.termination = "environment"
            category = "environment"
        else:
            self.termination = "crashed"
            category = "unexpected"
        self.interruption = FailureInfo(
            self.trace.phases[-1],
            cast(Any, category),
            str(exc) or type(exc).__name__,
            self.trace.step,
            type(exc).__name__,
        )
        self.finish(self.interruption)

    def descend(
        self,
        t: torch.Tensor,
        index: int,
        ancestry: tuple[StepRecord, ...] = (),
        shared: int = 0,
    ) -> Iterator[torch.Tensor]:
        """The first child inherits its parent's uncharged prefix, siblings reuse all ancestors."""
        if self.used >= self.budget:
            self.termination = "budget_exhausted"
            self.trace = _Trace(list(ancestry), shared)
            self.finish(FailureInfo("backward", "budget_exhausted", "partial preimage"))
            return
        op = TRANSFORMATIONS[self.path[index]]
        self.trace = _Trace(
            [*ancestry, StepRecord(index, None, None)], shared, step=index
        )
        choices = op.candidate_params(t)
        if not choices:
            self.finish(
                FailureInfo("backward", "no_candidates", "no legal parameters", index)
            )
            return
        for ordinal, params in enumerate(choices):
            if self.used >= self.budget:
                self.termination = "budget_exhausted"
                return
            prefix = len(ancestry) if ordinal else shared
            self.trace = _Trace(
                [*ancestry, StepRecord(index, params, None)], prefix, step=index
            )
            self.used += 1
            self.progress("backward", self.used)
            try:
                x = op.construct_preimage(t, params)
            except Inapplicable as exc:
                self.finish(
                    FailureInfo(
                        "backward", "inapplicable", str(exc), index, type(exc).__name__
                    )
                )
                continue
            self.trace.backward[-1] = StepRecord(index, params, inspect_tensor(x))
            self.trace.step = None
            if index == 0:
                yield x
            else:
                yield from self.descend(
                    x, index - 1, tuple(self.trace.backward), prefix
                )

    def candidate(
        self,
        preimage: torch.Tensor,
        a: torch.Tensor,
        original: RepresentationState,
        refs: Mapping[str, torch.Tensor],
    ) -> ValidatedCandidate:
        trace = self.trace
        trace.phases.append("prepare")
        # The DFS operates on private storage. A noncontiguous leaf already
        # allocates an independent source during preparation. A contiguous
        # one can alias an ancestor and needs its own copy before preparation.
        if preimage.is_contiguous():
            source = prepare_source(_private(preimage))
        else:
            _check_snapshot(preimage)
            source = prepare_source(preimage)
        trace.source = inspect_tensor(source)
        trace.phases.append("forward")
        b = source
        params = trace.params()
        for index, op in enumerate(self.path):
            trace.step = index
            trace.forward.append(StepRecord(index, params[index], None))
            self.progress("forward", index)
            b = TRANSFORMATIONS[op].apply(b, params[index])
            trace.step = None
            if index + 1 < len(self.path) or any(v is not a for v in refs.values()):
                trace.forward[-1] = StepRecord(index, params[index], inspect_tensor(b))
        trace.phases.append("alias_reconstruction")

        def alias_tick(n: int) -> None:
            trace.alias_work = n
            self.progress("alias", n)

        b, new_refs, trace.alias_work = reconstruct(a, b, refs, progress=alias_tick)
        trace.phases.append("inspect")
        trace.state = inspect_tensor(b, references=new_refs)
        raw = trace.forward[-1]
        if raw.after is None:
            trace.forward[-1] = StepRecord(raw.index, raw.params, trace.state)
        elif representation_key(raw.after) != representation_key(trace.state):
            raise AliasConflict("reconstruction changed the primary representation")
        reference_states = {
            k: inspect_tensor(
                t, references={n: r for n, r in new_refs.items() if n != k}
            )
            for k, t in new_refs.items()
        }
        trace.phases.append("validate")
        if not validate_result(a, b, original_state=original, state=trace.state):
            raise Inapplicable("unchanged key or invalid primary values or flags")
        if original.relationships != trace.state.relationships or any(
            r.overlaps_memory == "undetermined" or r.shares_storage == "undetermined"
            for r in original.relationships.values()
        ):
            raise AliasConflict("unverified primary relationships")
        for k, t in refs.items():
            if t.requires_grad != new_refs[k].requires_grad or not exact_equal(
                t, new_refs[k]
            ):
                raise AliasConflict("peer values or gradient flags changed")
        return ValidatedCandidate(
            len(self.attempts),
            params,
            b,
            trace.state,
            MappingProxyType(new_refs),
            MappingProxyType(reference_states),
        )


def backward_construct(
    original_tensor: torch.Tensor, path: Path, *, parameter_budget: int
) -> Iterator[tuple[torch.Tensor, PathParams]]:
    """Yield complete private preimages in DFS order. An empty choice costs zero."""
    _check(original_tensor, path, parameter_budget, {})
    search = _Search(path, parameter_budget)
    for preimage in search.descend(_private(original_tensor), len(path) - 1):
        yield _private(preimage), search.trace.params()


def execute_path(
    original_tensor: torch.Tensor,
    path: Path,
    *,
    references: Mapping[str, torch.Tensor] | None = None,
    parameter_budget: int = 32,
) -> ExecutionResult:
    """Search one ordered path and retain independently validated groups in attempt order."""
    refs = references if references is not None else {}
    _check(original_tensor, path, parameter_budget, refs)
    search = _Search(path, parameter_budget)
    try:
        original = inspect_tensor(original_tensor, references=refs)
        with torch.no_grad():
            for preimage in search.descend(_private(original_tensor), len(path) - 1):
                try:
                    candidate = search.candidate(
                        preimage, original_tensor, original, refs
                    )
                except Inapplicable as exc:
                    phase = search.trace.phases[-1]
                    search.finish(
                        FailureInfo(
                            phase,
                            "alias_conflict"
                            if isinstance(exc, AliasConflict)
                            else "validation_failed"
                            if phase == "validate"
                            else "inapplicable",
                            str(exc),
                            search.trace.step,
                            type(exc).__name__,
                        )
                    )
                else:
                    search.finish(candidate=candidate)
    except Exception as exc:  # noqa: BLE001 - unexpected framework failures terminate this path with evidence
        search.stop(exc)
    return ExecutionResult(
        path,
        tuple(search.attempts),
        search.used,
        tuple(search.candidates),
        search.termination,
        True,
        search.interruption,
    )


__all__ = [
    "TRANSFORMATIONS",
    "RegistryHooks",
    "backward_construct",
    "exact_equal",
    "execute_forward",
    "execute_path",
    "prepare_source",
    "registry_hooks",
    "validate_result",
]
