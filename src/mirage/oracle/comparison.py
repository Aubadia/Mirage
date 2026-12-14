"""Collect matched forward observations and VJPs before comparing snapshots."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import torch

from mirage.centaur.execution import (
    Capture,
    CaseLog,
    apply_settings,
    case_id,
    isolated,
    materialize,
    slots,
    verify_replacements,
    version,
)
from mirage.contracts import (
    ComparisonRequest,
    DeviceExecutionResult,
    ExecutionPair,
    MutationCase,
    ReferenceKind,
    RepresentationResult,
    TensorPath,
    digest,
    representation_key,
)
from mirage.errors import InfrastructureError, infrastructure
from mirage.mutation.engine import Slots, slot_group
from mirage.mutation.groups import Inapplicable, ResourceLimit, reconstruct
from mirage.mutation.policy import policy
from mirage.mutation.state import inspect_tensor
from mirage.oracle import RepresentationOracle, tensor_leaves

_REFERENCE_FAILURES = (ValueError, ResourceLimit)


def _reference(case: MutationCase, inputs: Slots) -> tuple[Slots, ReferenceKind]:
    primary = case.variant.primary
    group = slot_group(inputs, primary)
    x = group[primary]
    mutant = representation_key(case.variant.replay.states[primary])
    if x.is_contiguous() and representation_key(inspect_tensor(x)) != mutant:
        return group, "contiguous"
    if not x.is_contiguous():
        # Try the contiguous layout with all peers constrained to the old partition.
        names = {str(i): slot for i, slot in enumerate(group) if slot != primary}
        refs = {k: group[slot] for k, slot in names.items()}
        try:
            contiguous = x.detach().contiguous().requires_grad_(x.requires_grad)
            y, peers, _ = reconstruct(x, contiguous, refs)
            result = {primary: y, **{slot: peers[k] for k, slot in names.items()}}
            verify_replacements(case, inputs, result)
            if representation_key(inspect_tensor(y)) != mutant:
                return result, "contiguous"
        except _REFERENCE_FAILURES:
            pass
    if representation_key(inspect_tensor(x)) != mutant:
        return group, "original"
    raise Inapplicable("neither a contiguous nor an original reference qualifies")


def _exclusion(case: MutationCase) -> str | None:
    api = case.original.api
    settings = policy()
    if api in settings.stochastic:
        return "random draws may be assigned in representation-dependent order"
    if api in settings.representation_dependent:
        return "representation-dependent operation"
    if api in settings.deny_ro or settings.allow_ro and api not in settings.allow_ro:
        return "operation excluded by comparison policy"
    if api.split(".")[-1] in {
        "empty",
        "empty_like",
        "new_empty",
        "empty_strided",
        "resize_",
        "resize_as_",
    }:
        return "uncontrolled uninitialized values"
    return None


def _trace(
    executions: tuple[DeviceExecutionResult, ...], case: MutationCase
) -> DeviceExecutionResult | None:
    return next(
        (e for e in executions if e.device == case.device and e.mode == "original"),
        None,
    )


def _forward(
    log: CaseLog,
    case: MutationCase,
    original: tuple[DeviceExecutionResult, ...],
    actual: tuple[DeviceExecutionResult, ...],
    saved_reference: Mapping[str, Any] | None = None,
) -> tuple[ExecutionPair, Slots | None, list[DeviceExecutionResult]]:
    observed = _trace(actual, case)
    prior = _trace(original, case)
    reason = _exclusion(case)
    if reason or not observed or not observed.reached_api or observed.return_code != 0:
        return (
            ExecutionPair(None, observed, None, reason or "missing or failed mutant"),
            None,
            [],
        )
    try:
        material = materialize(case.original, case.device)
        values = slots(material)
        if saved_reference is not None:
            reference = saved_reference["reference"]
            kind = saved_reference["pair"].reference_kind
            if reference is None:
                return (
                    ExecutionPair(
                        None, observed, None, saved_reference["pair"].skip_reason
                    ),
                    None,
                    [],
                )
            verify_replacements(case, values, reference)
        else:
            reference, kind = _reference(case, values)
    except (Inapplicable, ResourceLimit) as exc:
        return ExecutionPair(None, observed, None, str(exc)), None, []
    primary = case.variant.primary
    original_key = representation_key(inspect_tensor(values[primary]))
    same_as_original = original_key == representation_key(
        inspect_tensor(reference[primary])
    )
    if same_as_original and saved_reference is None:
        original_log = CaseLog(case.original, log.journal)
        if prior is None and original_log.read(
            "executions", "co", case.device, "0", "start"
        ):
            return (
                ExecutionPair(None, observed, kind, "interrupted original reference"),
                None,
                [],
            )
        if prior and (not prior.reached_api or prior.return_code != 0):
            return (
                ExecutionPair(prior, observed, kind, "original reference failed"),
                None,
                [],
            )
        if prior and any(
            prior.environment.get(k) != observed.environment.get(k)
            for k in ("arguments", "inner_arguments")
        ):
            return (
                ExecutionPair(prior, observed, kind, "arguments changed at API entry"),
                None,
                [],
            )
    if (
        prior
        and prior.reached_api
        and prior.return_code == 0
        and primary in prior.input_states
        and representation_key(prior.input_states[primary])
        == representation_key(inspect_tensor(reference[primary]))
        and prior.rng == observed.rng
        and prior.environment == observed.environment
    ):
        return ExecutionPair(prior, observed, kind, None), reference, []
    # Never redispatch an extra original-mode call after its start was committed.
    saved = log.read("executions", "reference", case.device, "0", "end")
    if saved:
        extra = saved["observation"]
    elif log.read("executions", "reference", case.device, "0", "start"):
        return ExecutionPair(None, observed, kind, "interrupted reference"), None, []
    else:
        cap = Capture(log, case.device, "reference", override=reference)
        cap.execute_extra(cast(Mapping[str, Any], observed.rng["entry"]))
        extra = cap.record
        assert extra is not None
    return ExecutionPair(extra, observed, kind, None), reference, [extra]


def _outputs(raw: Any) -> dict[TensorPath, torch.Tensor]:
    return {
        k: t
        for k, t in tensor_leaves(raw).items()
        if t.requires_grad and (t.is_floating_point() or t.is_complex())
    }


def _upstream_seed(case: MutationCase, path: TensorPath) -> int:
    v = case.variant
    seed = digest(
        [
            "upstream",
            case.original.api,
            case.original.corpus_id,
            case.device,
            v.primary,
            v.replay.path,
            v.replay.attempt_index,
            path,
        ]
    )
    return int.from_bytes(seed[:8], "big")


def _upstreams(
    case: MutationCase, ref: Capture, mut: Capture, saved: Slots | None = None
) -> dict[TensorPath, torch.Tensor]:
    left, right = _outputs(ref.raw), _outputs(mut.raw)
    if saved is not None and (
        not saved or tuple(saved) != tuple(left) or tuple(saved) != tuple(right)
    ):
        raise ValueError("replay divergence in upstream output paths")
    if not left or left.keys() != right.keys():
        raise Inapplicable("no aligned differentiable output paths")
    upstream = {}
    for k, t in left.items():
        if (t.dtype, t.device, t.shape) != (
            right[k].dtype,
            right[k].device,
            right[k].shape,
        ):
            raise Inapplicable(
                "differentiable outputs differ in dtype, device or shape"
            )
        if saved is not None:
            v = saved[k]
            if not isinstance(v, torch.Tensor) or (v.dtype, v.device, v.shape) != (
                t.dtype,
                t.device,
                t.shape,
            ):
                raise ValueError(f"replay divergence in upstream signature at {k}")
            upstream[k] = v
            continue
        gen = torch.Generator(device=t.device).manual_seed(_upstream_seed(case, k))
        upstream[k] = torch.randn(
            t.shape, dtype=t.dtype, device=t.device, generator=gen
        )
    return upstream


def _vjp(cap: Capture, upstream: Slots) -> DeviceExecutionResult:
    assert cap.record is not None
    outputs = _outputs(cap.raw)
    inputs = {
        k: t
        for k, t in cap.variables.items()
        if t.requires_grad and cap.canonical[k] == k
    }
    if not inputs:
        raise Inapplicable("no eligible input")
    # Backward implementations may write to grad_outputs. Each receives a
    # private copy so neither its peer nor the replay vector can be changed.
    vector = tuple(v.detach().clone() for v in upstream.values())
    key = (*cap.coords, "vjp")
    info = {"device": cap.device, "role": cap.role}
    cap.log.save("executions", *key, "start", event="vjp_start", summary=info)
    cap.log.save("executions", *key, "entered", event="vjp_entered", summary=info)
    start = time.monotonic()
    try:
        grads = torch.autograd.grad(
            tuple(outputs[k] for k in upstream),
            tuple(inputs.values()),
            grad_outputs=vector,
            allow_unused=True,
            materialize_grads=False,
        )
        frozen = {
            k: g.detach().clone() if g is not None else None
            for k, g in zip(inputs, grads, strict=True)
        }
        if cap.device == "cuda":
            torch.cuda.synchronize()
        result = replace(cap.record, input_grads=frozen, vjp_attempted=True)
    except (RuntimeError, ValueError, MemoryError) as exc:
        if infrastructure(exc):
            # Keep the last good forward and avoid reading from the failed device.
            cap.log.save(
                "executions",
                *key,
                "end",
                event="vjp_end",
                elapsed=time.monotonic() - start,
                error=repr(exc),
                summary={**info, "completed": False, "infra_error": True},
            )
            raise InfrastructureError(str(exc)) from exc
        result = replace(cap.record, exception_message=str(exc), vjp_attempted=True)
    cap.log.save(
        "executions",
        *key,
        "end",
        event="vjp_end",
        observation=result,
        elapsed=time.monotonic() - start,
        summary={**info, "completed": result.input_grads is not None},
    )
    return result


def gradients(
    log: CaseLog,
    case: MutationCase,
    forward: ExecutionPair,
    reference: Slots | None,
    *,
    saved_upstream: Slots | None = None,
) -> tuple[ExecutionPair, Slots | None, list[DeviceExecutionResult]]:
    """Use two fresh graphs once, or recover the saved result without reconstructing graphs."""
    kind = forward.reference_kind

    def skipped(reason: str) -> ExecutionPair:
        return ExecutionPair(None, None, kind, reason)

    if (
        forward.skip_reason
        or reference is None
        or not forward.mutated
        or not forward.reference
    ):
        return skipped(forward.skip_reason or "no qualified pair"), None, []
    if forward.reference.return_code != 0 or not forward.reference.reached_api:
        return skipped("reference did not complete"), None, []
    if (
        forward.mutated.environment != forward.reference.environment
        or forward.mutated.rng != forward.reference.rng
    ):
        return skipped("unmatched execution settings"), None, []
    if case.original.input_dict.get("out") is not None:
        return skipped("out= autograd unsupported"), None, []
    if not any(
        s.dtype.is_complex or s.dtype.is_floating_point
        for s in forward.mutated.input_states.values()
    ):
        return skipped("no eligible input"), None, []
    roles = ("gradient_reference", "gradient_mutant")
    if log.read("executions", "gradient", "start"):
        data = log.read("executions", "gradient", "upstream")
        saved = [
            log.read("executions", role, case.device, "0", "vjp", "end")
            for role in roles
        ]
        left, right = (r.get("observation") if r else None for r in saved)
        reason = next((r["error"] for r in saved if r and r.get("error")), None)
        if not reason and not (data and left and right):
            reason = "gradient execution interrupted, graph unavailable"
        existing = []
        for role, observation in zip(roles, (left, right), strict=True):
            if observation is not None:
                existing.append(observation)
            elif event := log.read("executions", role, case.device, "0", "end"):
                existing.append(event["observation"])
        return (
            ExecutionPair(left, right, kind, reason),
            data["upstream"] if data else None,
            existing,
        )

    log.save("executions", "gradient", "start", event="gradient_start")
    ref = Capture(log, case.device, roles[0], override=reference)
    mut = Capture(log, case.device, roles[1])
    observed = []
    for cap in (ref, mut):
        cap.execute_extra(cast(Mapping[str, Any], forward.mutated.rng["entry"]))
        assert cap.record is not None
        observed.append(cap.record)
        if cap.record.return_code != 0 or not cap.record.reached_api:
            return (
                skipped(cap.record.exception_message or "gradient forward failed"),
                None,
                observed,
            )
    try:
        if (
            ref.rng != mut.rng
            or ref.environment != mut.environment
            or any(
                ref.environment.get(k) != forward.mutated.environment.get(k)
                for k in ("arguments", "inner_arguments")
            )
        ):
            return (
                skipped("gradient inputs, RNG or execution settings diverged"),
                None,
                observed,
            )
        upstream = _upstreams(case, ref, mut, saved_upstream)
        log.save(
            "executions",
            "gradient",
            "upstream",
            event="upstream",
            upstream=upstream,
            seeds={k: _upstream_seed(case, k) for k in upstream},
        )
        for i, cap in enumerate((ref, mut)):
            with isolated(case.original, cap.rng["vjp"]):
                apply_settings(cap.environment["vjp"])
                observed[i] = _vjp(cap, upstream)
    except Inapplicable as exc:
        return skipped(str(exc)), None, observed
    reason = next(
        (o.exception_message for o in observed if o.input_grads is None), None
    )
    return ExecutionPair(observed[0], observed[1], kind, reason), upstream, observed


def compare_case(
    log: CaseLog,
    case: MutationCase,
    original: tuple[DeviceExecutionResult, ...],
    actual: tuple[DeviceExecutionResult, ...],
    *,
    saved_upstream: Slots | None = None,
) -> tuple[
    ComparisonRequest | None,
    RepresentationResult | None,
    tuple[DeviceExecutionResult, ...],
]:
    """Keep forward evidence durable while VJPs are pending. Commit RO decisions jointly."""
    saved = log.read("comparisons", "ro", "end")
    if saved:
        return saved["request"], saved["verdict"], saved["extra"]
    if log.read("comparisons", "ro", "start"):
        if not log.read("comparisons", "ro", "aborted"):
            log.save(
                "comparisons",
                "ro",
                "aborted",
                event="ro_aborted",
                summary={"device": case.device},
            )
        return None, None, ()
    fwd = log.read("comparisons", "ro", "forward")
    if fwd:
        pair, reference, extra = fwd["pair"], fwd["reference"], fwd["extra"]
    else:
        pair, reference, extra = _forward(log, case, original, actual)
        log.save(
            "comparisons",
            "ro",
            "forward",
            event="forward_pair",
            reference_id=(
                ("executions", log.cid, "reference", case.device, "0")
                if extra
                else ("executions", case_id(case.original), "co", case.device, "0")
            )
            if pair.reference
            else None,
            mutant_id=("executions", log.cid, "co", case.device, "0")
            if pair.mutated
            else None,
            pair=pair,
            reference=reference,
            extra=extra,
        )
    backward, upstream, gradient_calls = gradients(
        log, case, pair, reference, saved_upstream=saved_upstream
    )
    request = ComparisonRequest(
        case.original.api,
        version(),
        case.device,
        case.variant.primary,
        pair,
        backward,
        upstream,
    )
    additional = (*extra, *gradient_calls)
    log.save("comparisons", "ro", "start", event="ro_start", request=request)
    start = time.monotonic()
    verdict = RepresentationOracle().compare(request)
    log.save(
        "comparisons",
        "ro",
        "end",
        event="ro_end",
        verdict=verdict,
        request=request,
        extra=additional,
        vjp_ids=tuple(
            ("executions", log.cid, role, case.device, "0", "vjp")
            for role in ("gradient_reference", "gradient_mutant")
            if log.read("executions", role, case.device, "0", "vjp", "entered")
        ),
        elapsed=time.monotonic() - start,
        summary={
            "device": case.device,
            "reference": pair.reference_kind,
            "forward": verdict.forward.status,
            "backward": verdict.backward.status,
            "forward_reason": verdict.forward.reason,
            "backward_reason": verdict.backward.reason,
        },
    )
    return request, verdict, additional
