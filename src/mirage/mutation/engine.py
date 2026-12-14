"""Per-primary search, first-key handoff and deterministic direct replay."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import astuple, dataclass, replace
from types import MappingProxyType
from typing import Any, cast

import torch

from mirage.analysis import coverage_summary
from mirage.contracts import (
    AttemptRecord,
    CoverageReport,
    ExecutionResult,
    FailureInfo,
    MutationConfig,
    MutationResult,
    Path,
    ReplayRecord,
    TargetStrategy,
    TensorPath,
    ValidatedCandidate,
    Variant,
    canonical,
    digest,
    representation_class,
    representation_key,
)
from mirage.contracts import (
    TransformationType as T,
)
from mirage.errors import InfrastructureError, infrastructure
from mirage.mutation.explorer import (
    BanditStrategy,
    GreedyCoverageStrategy,
    ObservationError,
    PathExplorer,
    RandomStrategy,
)
from mirage.mutation.groups import Descriptor, Inapplicable, copy_group, reconstruct
from mirage.mutation.policy import policy, validate_config
from mirage.mutation.registry import (
    RegistryHooks,
    execute_forward,
    execute_path,
    prepare_source,
    registry_hooks,
)
from mirage.mutation.state import (
    exact_equal,
    inspect_tensor,
    logical_digest,
    relationship,
    replay_signature,
    same_partition,
)
from mirage.mutation.transformations import TRANSFORMATIONS
from mirage.storage.events import SEARCH, SearchJournal
from mirage.storage.wire import pack, sha, unpack

Slots = Mapping[TensorPath, torch.Tensor]
Coordinates = tuple[Path, int]


def slot_group(inputs: Slots, primary: TensorPath) -> dict[TensorPath, torch.Tensor]:
    """Find a complete verified storage group. Raise Inapplicable on an unproven binding."""
    if (
        not isinstance(inputs, Mapping)
        or not isinstance(primary, tuple)
        or primary not in inputs
    ):
        raise ValueError("missing primary")
    a = inputs[primary]
    for slot, t in inputs.items():
        if not (
            isinstance(slot, tuple)
            and slot
            and all(type(k) in (str, int) for k in slot)
            and isinstance(t, torch.Tensor)
        ):
            raise ValueError("malformed tensor slot")
    if a.is_meta or a.is_quantized or a.is_nested or a.layout != torch.strided:
        raise Inapplicable("unsupported primary")
    group = {}
    for slot, t in inputs.items():
        if t.device != a.device:
            continue
        if t.is_nested or t.layout != torch.strided:
            raise Inapplicable("unverifiable storage")
        rel = relationship(a, t)
        if (
            rel.overlaps_memory == "undetermined"
            or rel.shares_storage == "undetermined"
        ):
            raise Inapplicable("unproven alias relation")
        if rel.shares_storage:
            if a.dtype != t.dtype:
                raise Inapplicable("mixed dtype storage group")
            group[slot] = t
        elif rel.overlaps_memory:
            raise Inapplicable("overlapping storage wrappers")
    for t in group.values():
        if t is a:
            continue
        for name, other in inputs.items():
            r = relationship(t, other)
            if r.overlaps_memory == "undetermined" or (
                name not in group and r.overlaps_memory
            ):
                raise Inapplicable("unproven peer relationship")
    return group


def _reference_map(group: Slots, primary: TensorPath) -> dict[str, torch.Tensor]:
    return {canonical(k): t for k, t in group.items() if k != primary}


def _group_digest(group: Slots) -> str:
    seen: dict[int, TensorPath] = {}
    values = []
    for path, t in group.items():
        original = seen.setdefault(id(t), path)
        values.append((path, original, logical_digest(t) if path == original else None))
    return digest(values).hex()


def _replay_record(
    group: Slots,
    primary: TensorPath,
    path: Path,
    c: ValidatedCandidate,
    source_hash: str,
) -> ReplayRecord:
    states = {
        k: c.state if k == primary else c.reference_states[canonical(k)] for k in group
    }
    peers = MappingProxyType(
        {name: Descriptor.of(t) for name, t in c.references.items()}
    )
    return ReplayRecord(
        primary,
        path,
        c.attempt_index,
        c.params,
        MappingProxyType(states),
        MappingProxyType(
            {
                "peers": peers,
                "original_sha256": source_hash,
                "storage": tuple((k, Descriptor.of(t)) for k, t in group.items()),
                "policy": policy().fingerprint(),
            }
        ),
    )


def replay_group(inputs: Slots, record: ReplayRecord) -> dict[TensorPath, torch.Tensor]:
    """Rebuild a selected attempt using saved arguments and view descriptors only."""
    group = slot_group(inputs, record.primary)
    a = group[record.primary]
    saved = record.reconstruction
    if (
        saved["policy"] != policy().fingerprint()
        or saved["original_sha256"] != _group_digest(group)
        or record.states.keys() != group.keys()
        or dict(cast(Any, saved["storage"]))
        != {k: Descriptor.of(t) for k, t in group.items()}
    ):
        raise ValueError("replay divergence in original inputs or search policy")
    refs = _reference_map(group, record.primary)
    with torch.no_grad():
        y = copy_group({0: a})[0]
        for kind, p in reversed(tuple(zip(record.path, record.params, strict=True))):
            y = TRANSFORMATIONS[kind].construct_preimage(y, p)
        source = prepare_source(copy_group({0: y})[0])
        raw = execute_forward(source, record.path, record.params)
        b, peers, _ = reconstruct(
            a, raw, refs, saved=cast(Mapping[str, Descriptor], saved["peers"])
        )
    new = {k: b if k == record.primary else peers[canonical(k)] for k in group}
    for slot, t in new.items():
        names = (
            peers
            if slot == record.primary
            else {k: v for k, v in peers.items() if k != canonical(slot)}
        )
        observed = inspect_tensor(t, references=names)
        if replay_signature(record.states[slot]) != replay_signature(
            observed
        ) or not exact_equal(group[slot], t):
            raise ValueError(f"replay divergence at {slot}: {observed}")
    if not same_partition(group, new) or representation_key(
        inspect_tensor(a)
    ) == representation_key(record.states[record.primary]):
        raise ValueError("replay divergence in aliases or primary key")
    return new


@dataclass(frozen=True)
class _Variants:
    """Materialize one retained group per request, directly from committed snapshots."""

    records: Mapping[Coordinates, ReplayRecord]
    attempts: Mapping[Path, tuple[AttemptRecord, ...]]
    sink: SearchJournal | None
    snapshots: Mapping[Coordinates, bytes]

    def __iter__(self) -> Iterator[Variant]:
        return self.remaining()

    def remaining(
        self, skip: Callable[[ReplayRecord], bool] | None = None
    ) -> Iterator[Variant]:
        numbers = {p: i for i, p in enumerate(self.attempts)}
        for (path, index), record in self.records.items():
            if skip and skip(record):
                continue
            if self.sink is not None:
                event = self.sink.load("attempt", str(numbers[path]), str(index))
                if not event or not isinstance(
                    event.get("candidate"), ValidatedCandidate
                ):
                    raise ValueError("missing retained candidate")
                candidate = event["candidate"]
            else:
                candidate = unpack(self.snapshots[path, index])
            if (
                candidate.attempt_index != index
                or candidate.params != record.params
                or candidate.state != record.states[record.primary]
            ):
                raise ValueError("incorrect replay snapshot")
            replacements = {
                k: candidate.result_tensor
                if k == record.primary
                else candidate.references[canonical(k)]
                for k in record.states
            }
            yield Variant(
                record.primary,
                MappingProxyType(replacements),
                self.attempts[path][index],
                record,
            )


def remaining_variants(
    result: MutationResult, skip: Callable[[ReplayRecord], bool]
) -> Iterator[Variant]:
    """Skip completed coordinates before loading the corresponding tensor artifacts."""
    if isinstance(result.variants, _Variants):
        yield from result.variants.remaining(skip)
    else:
        yield from (v for v in result.variants if not skip(v.replay))


def _strategy(config: MutationConfig, seed: int) -> TargetStrategy:
    if config.strategy == "random":
        return RandomStrategy(seed)
    if config.strategy == "greedy":
        return GreedyCoverageStrategy(seed=seed)
    return BanditStrategy(
        seed,
        suffix_depth=config.suffix_depth,
        coverage_guidance=config.coverage_guidance,
    )


def _sync(tensor: torch.Tensor, sink: SearchJournal | None, index: int) -> None:
    if not tensor.is_cuda:
        return
    try:
        torch.cuda.synchronize(tensor.device)
    except RuntimeError as exc:
        if sink:
            sink.commit(
                "sync_error",
                str(index),
                event="mutation_sync_error",
                error=repr(exc),
                summary={"infra_error": True},
            )
        raise InfrastructureError(f"mutation synchronization failed: {exc}") from exc


def _hooks(sink: SearchJournal, index: int) -> RegistryHooks:
    def checkpoint(
        attempt: int,
        trace: AttemptRecord,
        candidate: ValidatedCandidate | None,
        work: int,
    ) -> None:
        if candidate is not None:
            _sync(candidate.result_tensor, sink, index)
        sink.commit(
            "attempt",
            str(index),
            str(attempt),
            event="attempt",
            attempt=trace,
            candidate=candidate,
            alias_work=work,
        )

    def progress(phase: str, attempt: int, number: int) -> None:
        sink.journal.progress(
            "mutation",
            (*sink.coordinates, str(index), str(attempt), phase, str(number)),
        )

    return RegistryHooks(checkpoint, progress)


def _recover(
    sink: SearchJournal, index: int, path: Path, report: Mapping[str, Any] | None
) -> ExecutionResult:
    attempts = []
    candidates = []
    for event in sink.attempts(index):
        attempts.append(event["attempt"])
        if event["candidate"] is not None:
            candidates.append(event["candidate"])
    if report is not None:
        return ExecutionResult(
            path,
            tuple(attempts),
            report["branches_used"],
            tuple(candidates),
            report["termination"],
            report["trace_complete"],
            report["interruption"],
        )
    # No inference about unsaved branches or any never-entered step.
    cost = sum(
        sum(s.params is not None for s in a.backward[a.shared_prefix :])
        for a in attempts
    )
    interruption = FailureInfo(None, "environment", "worker stopped during path")
    termination = "environment"
    if (
        attempts
        and (last := attempts[-1].failure)
        and last.category in ("unexpected", "environment", "resource_limit")
    ):
        interruption = last
        termination = "crashed" if last.category == "unexpected" else last.category
    return ExecutionResult(
        path,
        tuple(attempts),
        cost,
        tuple(candidates),
        cast(Any, termination),
        False,
        interruption,
    )


def _config_key(config: MutationConfig) -> tuple:
    return astuple(replace(config, seed=0))


class Engine:
    """Worker-local strategies, independent trackers and budget per primary."""

    def __init__(self, *, strategy_seed: int = 42) -> None:
        if type(strategy_seed) is not int:
            raise ValueError("integer strategy seed required")
        self.seed = strategy_seed
        self._strategy: TargetStrategy | None = None
        self._config: tuple | None = None
        self._active = False
        self._quarantined = False
        self._last: CoverageReport | None = None

    def exploration_report(self) -> CoverageReport | None:
        return self._last

    def export_strategy_state(self) -> Mapping[str, object]:
        """Return an immutable snapshot only at a healthy primary boundary."""
        if self._active or self._quarantined:
            raise RuntimeError("strategy unavailable")
        history = (
            tuple(self._strategy.history())
            if isinstance(self._strategy, BanditStrategy)
            else ()
        )
        payload = (self.seed, policy().fingerprint(), self._config, history)
        return MappingProxyType({"data": payload, "sha256": digest(payload).hex()})

    def import_strategy_state(self, state: Mapping[str, object]) -> None:
        """Validate seed, policy and sparse history before installing a replacement."""
        if self._active or self._quarantined:
            raise RuntimeError("cannot import into a busy or quarantined engine")
        try:
            raw: Any = state["data"]
            seed, version, settings, history = raw
            if (
                digest(raw).hex() != state["sha256"]
                or seed != self.seed
                or version != policy().fingerprint()
            ):
                raise ValueError("strategy checksum or configuration mismatch")
            saved = tuple(settings) if settings is not None else None
            if self._config is not None and saved != self._config:
                raise ValueError("incompatible configuration")
            strategy = None
            if saved:
                config = MutationConfig(*saved)
                validate_config(config)
                strategy = _strategy(config, self.seed)
            if isinstance(strategy, BanditStrategy):
                rows = []
                for (context, budget, types, policy_id), order, outcomes, n in history:
                    labels = tuple(
                        (a, b, c, d, tuple(e), f) for a, b, c, d, e, f in outcomes
                    )
                    rows.append(
                        (
                            (tuple(context), budget, tuple(map(T, types)), policy_id),
                            tuple(map(T, order)),
                            labels,
                            n,
                        )
                    )
                strategy.restore(rows)
            elif history:
                raise ValueError("unexpected strategy history")
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid strategy snapshot") from exc
        self._strategy, self._config = strategy, saved

    def mutate(
        self, inputs: Slots, primary: TensorPath, config: MutationConfig
    ) -> MutationResult:
        """Explore and durably register all retained representations for this primary."""
        validate_config(config)
        if self._quarantined or self._active:
            raise RuntimeError("quarantined or active strategy")
        group = slot_group(inputs, primary)
        sink = SEARCH.get()
        if sink and (saved := sink.load("primary")) is not None:
            if saved["config"] != config or saved["strategy_seed"] != self.seed:
                raise ValueError("incompatible primary checkpoint")
            if saved["replay_records"] and next(
                iter(saved["replay_records"].values())
            ).reconstruction["original_sha256"] != _group_digest(group):
                raise ValueError("replay divergence in primary checkpoint")
            if saved["strategy_error"]:
                self._quarantined = True
            else:
                self.import_strategy_state(saved["strategy"])
            self._last = saved["report"]
            return MutationResult(
                _Variants(saved["replay_records"], saved["attempts"], sink, {}),
                saved["report"],
                saved["replay_records"],
                saved["duplicate_of"],
                saved["attempts"],
                saved["guidance"],
                saved["strategy_error"],
            )
        if self._config != _config_key(config):
            self._strategy = _strategy(config, self.seed)
            self._config = _config_key(config)
        self._active = True
        start = time.monotonic()
        try:
            result = self._explore(group, primary, config, sink)
        except BaseException:
            self._quarantined = True
            raise
        finally:
            self._active = False
        if sink:
            sink.commit(
                "primary",
                event="primary",
                summary={
                    **coverage_summary(
                        result.report, result.guidance, config.coverage_guidance
                    ),
                    "strategy_error": result.strategy_error,
                },
                config=config,
                strategy_seed=self.seed,
                report=result.report,
                strategy=None if self._quarantined else self.export_strategy_state(),
                replay_records=result.replay_records,
                duplicate_of=result.duplicate_of,
                attempts=result.attempts,
                guidance=result.guidance,
                strategy_error=result.strategy_error,
                elapsed=time.monotonic() - start,
            )
        self._last = result.report
        return result

    def _explore(
        self,
        group: Slots,
        primary: TensorPath,
        config: MutationConfig,
        sink: SearchJournal | None,
    ) -> MutationResult:
        refs = _reference_map(group, primary)
        a = group[primary]
        initial = inspect_tensor(a, references=refs)
        assert self._strategy is not None
        explorer = PathExplorer(
            initial,
            tuple(map(T, policy().transforms)),
            self._strategy,
            config.seed,
            config.max_length,
            config.paths_per_target,
            config.guided,
            path_budget=config.path_budget,
            parameter_budget=config.parameter_budget,
        )
        attempts: dict[Path, tuple[AttemptRecord, ...]] = {}
        replays: dict[Coordinates, ReplayRecord] = {}
        snapshots: dict[Coordinates, bytes] = {}
        source_hash = None
        first: dict[tuple, Coordinates] = {}
        duplicates: dict[Coordinates, Coordinates] = {}
        error = None
        for index in range(config.path_budget):
            old = sink.load("issue", str(index)) if sink else None
            report = None
            if sink and old:
                explorer.restore_issue(*old["reservation"])
                path = old["reservation"][0]
                report = sink.load("report", str(index))
                result = _recover(sink, index, path, report)
            else:
                path = explorer.next_path()
                if path is None:
                    break
                if sink:
                    sink.commit(
                        "issue",
                        str(index),
                        event="issue",
                        reservation=explorer.issued_state(),
                        summary={"reservation": sha(pack(explorer.issued_state()))},
                        primary_seed=config.seed,
                        strategy_seed=self.seed,
                        initial=initial,
                    )
                with registry_hooks(_hooks(sink, index)) if sink else nullcontext():
                    result = execute_path(
                        a,
                        path,
                        references=refs,
                        parameter_budget=config.parameter_budget,
                    )
                if sink and result.interruption:
                    failure = result.interruption
                    message = f"{failure.exception_type}: {failure.reason}"
                    if infrastructure(message):
                        # The attempt is already committed. The replacement process
                        # reconstructs the surviving trace and skips this path's update.
                        sink.commit(
                            "infra_error",
                            str(index),
                            event="mutation_infra_error",
                            error=message,
                            summary={"infra_error": True},
                        )
                        raise InfrastructureError(message)
                _sync(a, sink, index)
            attempts[path] = result.attempts
            if report and report.get("strategy_error"):
                retained = explorer.restore_failed_feedback(result)
                error = report["strategy_error"]
                self._quarantined = True
            else:
                try:
                    retained = explorer.report(result)
                except ObservationError as exc:
                    retained = exc.retained
                    error = f"{type(exc.__cause__).__name__}: {exc.__cause__}"
                    self._quarantined = True
            for c in result.candidates:
                coord = (path, c.attempt_index)
                key = representation_key(c.state)
                if key in first:
                    duplicates[coord] = first[key]
                else:
                    first[key] = coord
            for c in retained:
                if source_hash is None:
                    source_hash = _group_digest(group)
                replays[path, c.attempt_index] = _replay_record(
                    group, primary, path, c, source_hash
                )
                if not sink:
                    snapshots[path, c.attempt_index] = pack(c)
            if sink and not report:
                sink.commit(
                    "report",
                    str(index),
                    event="report",
                    path=path,
                    termination=result.termination,
                    branches_used=result.branches_used,
                    trace_complete=result.trace_complete,
                    interruption=result.interruption,
                    observed=tuple(
                        sorted(
                            {representation_class(c.state) for c in result.candidates}
                        )
                    ),
                    learnable=result.interruption is None and not error,
                    stats=explorer.tracker.report().per_path[-1],
                    strategy_error=error,
                )
            if error:
                break
        records = MappingProxyType(replays)
        traces = MappingProxyType(attempts)
        return MutationResult(
            _Variants(records, traces, sink, MappingProxyType(snapshots)),
            explorer.tracker.report(),
            records,
            MappingProxyType(duplicates),
            traces,
            explorer.guidance_decisions(),
            error,
        )


__all__ = ["Engine", "MutationConfig", "MutationResult", "replay_group", "slot_group"]
