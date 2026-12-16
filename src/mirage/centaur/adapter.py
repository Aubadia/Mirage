"""Centaur integration and sequential item recovery (Milestone FR-1/2)."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch

from mirage.centaur import CENTAUR_REVISION
from mirage.centaur.execution import (
    Capture,
    Case,
    CaseLog,
    CentaurBindings,
    IntegrationError,
    case_id,
    centaur,
    isolated,
    materialize,
    mutation_id,
    original,
    program_identity,
    slots,
    using_centaur,
    version,
)
from mirage.contracts import (
    Device,
    DeviceExecutionResult,
    MutationCase,
    MutationConfig,
    ReplayRecord,
    RunJournal,
    TensorPath,
    TestCase,
    TestResult,
    canonical,
    seed_for,
)
from mirage.errors import InfrastructureError, infrastructure
from mirage.mutation.engine import Engine, remaining_variants, slot_group
from mirage.mutation.groups import Inapplicable
from mirage.mutation.policy import policy, validate_config
from mirage.oracle.comparison import compare_case
from mirage.storage.events import bind_search
from mirage.storage.wire import copy_inputs, pack, packed_sha

__all__ = ["CentaurAdapter", "CentaurBindings", "using_centaur"]


def _record_once(
    journal: RunJournal | None, key: tuple[str, ...], data: Mapping[str, object]
) -> None:
    if journal is None:
        return
    saved = journal.load(key)
    if saved is None:
        journal.commit(key, data)
    elif pack(saved) != pack(data):
        raise ValueError(f"incompatible checkpoint at {key}")


def _co(log: CaseLog, *, entry: Mapping[str, Any] | None = None) -> TestResult:
    case = log.case
    base = original(case)
    terminal = log.read("comparisons", "co", "end")
    if terminal:
        return TestResult(
            case,
            terminal["oracle"],
            terminal["observations"],
            terminal["elapsed"],
            None,
            None,
        )
    if log.read("comparisons", "co", "start"):
        recovered = []
        for device in ("cpu", "cuda"):
            record = log.read("executions", "co", device, "0", "end")
            if record:
                recovered.append(record["observation"])
        if not log.read("comparisons", "co", "aborted"):
            log.save(
                "comparisons",
                "co",
                "aborted",
                event="co_aborted",
                summary={"known_attempts": len(recovered)},
            )
        return TestResult(case, None, tuple(recovered), 0.0, None, None)

    oracle = centaur().oracle
    observations: list[DeviceExecutionResult] = []
    claims: list[tuple[str, ...]] = []
    log.save("comparisons", "co", "start", event="co_start")
    start = time.monotonic()
    with isolated(base, entry):
        run = oracle.run

        def hooked_run(func: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
            device: Device = "cpu" if kwargs.get("cpu", True) else "cuda"
            cap = Capture(log, device, "co")
            result = cap.run(run, func, *args, **kwargs)
            assert cap.record is not None
            observations.append(cap.record)
            claims.append(cap.coords)
            return result

        # Centaur compares tuple outputs one at a time. Report the native loop's
        # real advances without persisting partial verdicts or repeating calls.
        compare_two = getattr(oracle, "compare_two", None) if log.journal else None
        completed = 0

        def hooked_compare(*args: Any, **kwargs: Any) -> Any:
            nonlocal completed
            assert log.journal is not None and compare_two is not None
            prefix = ("comparisons", log.cid, "co")
            if not completed:
                log.journal.progress("comparison", (*prefix, "compare"))
            result = compare_two(*args, **kwargs)
            completed += 1
            log.journal.progress("comparison", (*prefix, "output", str(completed)))
            return result

        try:
            oracle.run = hooked_run
            if compare_two is not None:
                oracle.compare_two = hooked_compare
            # Centaur's evaluation main passes 1e-2 explicitly to oracle_diff.
            result = oracle.oracle_diff(
                base.api, copy_inputs(base.input_dict), atol=1e-2, lib="torch"
            )
            if not observations:
                raise IntegrationError("no Centaur branch reached the worker binding")
        except Exception as exc:
            log.save(
                "comparisons",
                "co",
                "aborted",
                event="co_aborted",
                error=repr(exc),
                summary={
                    "integration_error": not infrastructure(exc),
                    "infra_error": infrastructure(exc),
                },
            )
            if isinstance(
                exc,
                (
                    OSError,
                    torch.OutOfMemoryError,
                    IntegrationError,
                    InfrastructureError,
                    MemoryError,
                ),
            ):
                raise
            raise IntegrationError(f"Centaur integration failed: {exc}") from exc
        finally:
            oracle.run = run
            if compare_two is not None:
                oracle.compare_two = compare_two
    duration = time.monotonic() - start
    log.save(
        "comparisons",
        "co",
        "end",
        event="co_end",
        oracle=result,
        observations=tuple(observations),
        elapsed=duration,
        summary={"category": result[0], "observations": claims},
    )
    return TestResult(case, result, tuple(observations), duration, None, None)


def _submit(log: CaseLog) -> None:
    if not log.read("executions", "case", "start"):
        case = log.case
        summary: dict[str, Any] = {
            "original": isinstance(case, TestCase),
            "corpus_id": original(case).corpus_id,
        }
        if isinstance(case, MutationCase):
            summary.update(
                device=case.device,
                primary=case.variant.primary,
                attempt_index=case.variant.replay.attempt_index,
            )
        log.save(
            "executions",
            "case",
            "start",
            event="case_start",
            program=program_identity(case),
            case=case,
            summary=summary,
        )


def _finish(log: CaseLog, result: TestResult, ro: bool) -> None:
    if log.read("executions", "case", "end"):
        return
    complete = result.oracle_result is not None and (
        not ro or result.representation_result is not None
    )
    log.save(
        "executions",
        "case",
        "end",
        event="case_end",
        summary={
            "completed": complete,
            "original": isinstance(log.case, TestCase),
            "co": result.oracle_result is not None,
            "ro": ro,
        },
        elapsed=result.duration,
    )


class CentaurAdapter:
    """One item owns one Engine. No hook or RNG binding survives a target call."""

    def __init__(self, engine: Engine, config: MutationConfig) -> None:
        validate_config(config)
        self.engine = engine
        self.config = config
        self.exclusions: list[dict[str, Any]] = []
        self.strategy_error: str | None = None
        self._latest: tuple[str, ...] | None = None
        self._pending_restore = False

    def _restore(self, journal: RunJournal | None) -> None:
        if not self._pending_restore or journal is None or self._latest is None:
            return
        saved = journal.load(self._latest)
        if not saved or not saved.get("strategy") or saved.get("strategy_error"):
            raise ValueError("missing healthy strategy at source boundary")
        self.engine.import_strategy_state(cast(Mapping[str, object], saved["strategy"]))
        self._pending_restore = False

    def generate(self, api: str) -> Iterator[TestCase]:
        """Consume a frozen index or unmodified recorded-seed Centaur inputs."""
        from mirage.centaur.corpus import frozen_cases, source_cases

        index = os.getenv("MIRAGE_CORPUS")
        if index is not None:
            if not index.strip():
                raise ValueError("MIRAGE_CORPUS requires a frozen index path")
            yield from frozen_cases(Path(index), api)
        else:
            yield from (case for case, _ in source_cases(api))

    def _exclude(
        self,
        case: TestCase,
        device: Device,
        slot: TensorPath,
        reason: str,
        journal: RunJournal | None,
        variant: str = "",
    ) -> None:
        data = {
            "reason": reason,
            "device": device,
            "slot": slot,
            "corpus_id": case.corpus_id,
            "mutation": bool(variant),
        }
        self.exclusions.append(data)
        _record_once(
            journal,
            (
                "exploration",
                case.corpus_id,
                device,
                canonical(slot),
                "exclusion",
                variant,
            ),
            {"event": "exclusion", "summary": data},
        )

    def mutate(self, case: TestCase, device: Device) -> Iterator[MutationCase]:
        """Explore all distinct eligible primaries on one available device."""
        yield from self._mutations(case, device, None)

    def _inputs(
        self, case: TestCase, device: Device, journal: RunJournal | None
    ) -> Mapping[TensorPath, torch.Tensor] | None:
        """Recover the exact device inputs, closing an abandoned preparation only once."""
        key = ("exploration", case.corpus_id, device, "materialization")
        done = (*key, "end")
        if journal and (saved := journal.load(done)) is not None:
            reason = cast(Mapping[str, Any], saved["summary"]).get("reason")
            if reason:
                self._exclude(case, device, (), reason, journal)
                return None
            return cast(Mapping[TensorPath, torch.Tensor], saved["inputs"])
        inputs = {}
        start = time.monotonic()
        interrupted = bool(journal and journal.load((*key, "start")))
        reason = None
        if interrupted:
            reason = "interrupted device materialization"
        else:
            if journal:
                journal.commit((*key, "start"), {"event": "materialization_start"})
            try:
                inputs = slots(materialize(case, device))
                if not inputs:
                    reason = "no tensor slots"
                elif any(
                    t.is_meta
                    or t.is_nested
                    or t.is_quantized
                    or t.layout != torch.strided
                    for t in inputs.values()
                ):
                    # An unsupported peer cannot be serialized as a verified alias group.
                    reason = "unsupported materialized tensor layout or dtype"
                if device == "cuda":
                    torch.cuda.synchronize()
            except (
                TypeError,
                ValueError,
                NotImplementedError,
                OverflowError,
                MemoryError,
                RuntimeError,
            ) as exc:
                if infrastructure(exc):
                    if journal:
                        journal.commit(
                            done,
                            {
                                "event": "materialization_end",
                                "inputs": None,
                                "summary": {
                                    "reason": repr(exc),
                                    "interrupted": True,
                                    "infra_error": True,
                                },
                                "elapsed": time.monotonic() - start,
                            },
                        )
                    raise InfrastructureError(str(exc)) from exc
                if (
                    isinstance(exc, RuntimeError)
                    and not isinstance(exc, NotImplementedError)
                    and not any(
                        term in str(exc).lower()
                        for term in (
                            "dtype",
                            "scalar type",
                            "not implemented for",
                            "unsupported type",
                            "cannot be converted",
                            "overflow",
                            "could not infer",
                        )
                    )
                ):
                    raise IntegrationError(
                        f"cannot materialize {case.corpus_id} for {device}: {exc}"
                    ) from exc
                reason = f"{type(exc).__name__}: {exc}"
        if journal:
            journal.commit(
                done,
                {
                    "event": "materialization_end",
                    "elapsed": None if interrupted else time.monotonic() - start,
                    "summary": {"reason": reason, "interrupted": interrupted},
                    "inputs": inputs if not reason else None,
                },
            )
            journal.progress("materialization", done)
        if reason:
            self._exclude(case, device, (), reason, journal)
            return None
        return inputs

    def _mutations(
        self, case: TestCase, device: Device, journal: RunJournal | None
    ) -> Iterator[MutationCase]:
        if (
            device not in ("cpu", "cuda")
            or device == "cuda"
            and not torch.cuda.is_available()
        ):
            raise ValueError("unknown or unavailable device")
        inputs = self._inputs(case, device, journal)
        if inputs is None:
            return
        visited = set()
        for primary, a in inputs.items():
            if id(a) in visited:
                continue
            visited.add(id(a))
            try:
                slot_group(inputs, primary)
            except Inapplicable as exc:
                self._exclude(case, device, primary, str(exc), journal)
                continue
            coordinates = ("exploration", case.corpus_id, device, canonical(primary))
            done_key = (*coordinates, "dispatched")
            if journal and journal.load(done_key):
                self._latest = (*coordinates, "primary")
                self._pending_restore = True
                continue
            self._restore(journal)
            primary_seed = seed_for(
                self.config.seed, case.api, case.corpus_id, device, primary
            )
            with bind_search(journal, case.corpus_id, device, canonical(primary)):
                result = self.engine.mutate(
                    inputs, primary, replace(self.config, seed=primary_seed)
                )

            def completed(record: ReplayRecord) -> bool:
                return (
                    journal is not None
                    and journal.load(
                        ("executions", mutation_id(case, device, record), "case", "end")
                    )
                    is not None
                )

            for variant in remaining_variants(result, completed):
                mutation = MutationCase(case, device, variant)
                state = variant.replay.states[primary]
                writes = (
                    case.api.endswith("_")
                    or case.api in policy().require_no_overlap
                    or case.input_dict.get("out") is not None
                )
                if case.api in policy().exclude_mutation or (
                    writes and state.has_internal_overlap is not False
                ):
                    self._exclude(
                        case,
                        device,
                        primary,
                        "API precondition or overlap policy",
                        journal,
                        case_id(mutation),
                    )
                    continue
                yield mutation
            if result.strategy_error:
                self.strategy_error = result.strategy_error
                return
            if journal:
                self._latest = (*coordinates, "primary")
                _record_once(journal, done_key, {"event": "dispatched"})

    def execute(self, case: Case) -> TestResult:
        """Execute Centaur exactly once and capture only the devices actually entered."""
        if not isinstance(case, (TestCase, MutationCase)):
            raise ValueError("invalid case")  # noqa: TRY004 - Milestone FR-1
        if isinstance(case, MutationCase) and (
            case.device not in ("cpu", "cuda")
            or case.variant.primary not in case.variant.replacements
        ):
            raise ValueError("invalid mutation binding")
        return _co(CaseLog(case, None))

    def run(
        self,
        api: str,
        *,
        mutation: bool = True,
        co: bool = True,
        ro: bool = True,
        cases: Iterable[TestCase] | None = None,
        journal: RunJournal | None = None,
    ) -> Iterator[TestResult]:
        """Run one corpus in source order and yield only newly committed results."""
        if (
            not api
            or not all(type(flag) is bool for flag in (mutation, co, ro))
            or not (co or ro)
            or ro
            and not mutation
        ):
            raise ValueError("invalid run flags")
        if not co:
            raise ValueError("RO-only is an offline projection of the full Mirage log")
        identity = {
            "event": "item",
            "api": api,
            "config": self.config,
            "seed": self.engine.seed,
            "build": str(torch.__version__),
            "version": version(),
            "centaur": CENTAUR_REVISION,
            "fingerprint": os.getenv("MIRAGE_ENV_FINGERPRINT"),
            "policy": policy().fingerprint(),
            "flags": (mutation, co, ro),
        }
        _record_once(journal, ("executions", "identity"), identity)
        source = self.generate(api) if cases is None else cases
        seen = set()
        expected = journal.load(("executions", "source_count")) if journal else None
        for index, case in enumerate(source):
            if expected and index >= cast(int, expected["count"]):
                raise ValueError("extra source beyond committed corpus")
            if (
                not isinstance(case, TestCase)
                or case.api != api
                or not case.corpus_id
                or case.corpus_id in seen
            ):
                raise ValueError("missing, duplicate or mismatched corpus identity")
            seen.add(case.corpus_id)

            def advance(phase: str, n: int, source_index: int = index) -> None:
                if journal:
                    journal.progress(
                        "materialization",
                        ("executions", "source", str(source_index), phase, str(n)),
                    )

            _record_once(
                journal,
                ("executions", "source", str(index)),
                {
                    "event": "source",
                    "corpus_id": case.corpus_id,
                    "sha256": packed_sha(case.input_dict, advance),
                },
            )
            if journal:
                journal.progress(
                    "materialization", ("executions", "source", str(index))
                )
            finished = ("executions", "source_done", str(index))
            if journal and (cursor := journal.load(finished)):
                self._latest = cast(tuple[str, ...] | None, cursor["last_primary"])
                self._pending_restore = self._latest is not None
                continue
            log = CaseLog(case, journal)
            done = log.read("executions", "case", "end")
            _submit(log)
            baseline = _co(log)
            if not done:
                _finish(log, baseline, False)
                yield baseline
            if not mutation:
                _record_once(
                    journal, finished, {"event": "source_done", "last_primary": None}
                )
                continue
            for device in ("cpu", "cuda"):
                if device == "cuda" and not torch.cuda.is_available():
                    self._exclude(case, "cuda", (), "CUDA unavailable", journal)
                    continue
                for variant in self._mutations(case, cast(Device, device), journal):
                    mutant = CaseLog(variant, journal)
                    if mutant.read("executions", "case", "end"):
                        continue
                    _submit(mutant)
                    start = time.monotonic()
                    result = _co(mutant)
                    if ro:
                        request, verdict, extra = compare_case(
                            mutant, variant, baseline.executions, result.executions
                        )
                        result = replace(
                            result,
                            executions=(*result.executions, *extra),
                            request=request,
                            representation_result=verdict,
                            duration=time.monotonic() - start,
                        )
                    _finish(mutant, result, ro)
                    yield result
                if self.strategy_error:
                    return
            _record_once(
                journal,
                finished,
                {"event": "source_done", "last_primary": self._latest},
            )
        self._restore(journal)
        _record_once(
            journal,
            ("executions", "source_count"),
            {"event": "source_count", "count": len(seen)},
        )
