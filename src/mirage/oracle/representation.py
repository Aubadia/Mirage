"""The Representation Oracle is a pure consumer of captured observations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch

from mirage.contracts import (
    TORCH_VERSIONS,
    ComparisonRequest,
    ComparisonResult,
    DeviceExecutionResult,
    ExecutionPair,
    Mode,
    RepresentationResult,
    TensorPath,
)
from mirage.errors import infrastructure
from mirage.mutation.groups import Inapplicable, copy_group
from mirage.mutation.state import same_partition

# Freeze 2.15.0 defaults by name. The worker verifies these against its own
# build at preflight. Integer and boolean comparisons always use (0, 0).
TOLERANCES = MappingProxyType(
    {
        "float16": (1e-3, 1e-5),
        "bfloat16": (1.6e-2, 1e-5),
        "float32": (1.3e-6, 1e-5),
        "float64": (1e-7, 1e-7),
        "complex32": (1e-3, 1e-5),
        "complex64": (1.3e-6, 1e-5),
        "complex128": (1e-7, 1e-7),
        **dict.fromkeys(
            ("quint8", "quint2x4", "quint4x2", "qint8", "qint32"), (1.3e-6, 1e-5)
        ),
    }
)


def gradient_inputs(
    inputs: Mapping[TensorPath, torch.Tensor],
) -> tuple[dict[TensorPath, torch.Tensor], dict[TensorPath, TensorPath]]:
    """Bind all eligible input objects as independent leaves on shared gradient-free storage."""
    cloned = copy_group(inputs, gradients=True)
    if not same_partition(inputs, cloned):
        raise Inapplicable("cannot preserve gradient group")
    seen: dict[int, TensorPath] = {}
    return cloned, {k: seen.setdefault(id(t), k) for k, t in inputs.items()}


def tensor_leaves(output: Any, path: TensorPath = ()) -> dict[TensorPath, torch.Tensor]:
    """Traverse input or output structures in deterministic slot order."""
    if isinstance(output, torch.Tensor):
        return {path: output}
    leaves = {}
    if isinstance(output, Mapping):
        if not all(type(k) in (str, int) for k in output):
            raise Inapplicable("unsupported mapping key")
        entries = (
            (k, output[k]) for k in sorted(output, key=lambda v: (type(v).__name__, v))
        )
    elif isinstance(output, (tuple, list)):
        entries = enumerate(output)
    else:
        return {}
    for name, child in entries:
        leaves.update(tensor_leaves(child, (*path, name)))
    return leaves


def _skip(reason: str) -> ComparisonResult:
    return ComparisonResult(
        "skipped", reason, MappingProxyType({}), MappingProxyType({})
    )


def _eligible(result: DeviceExecutionResult) -> set[TensorPath]:
    return {
        slot
        for slot, state in result.input_states.items()
        if state.requires_grad
        and (state.dtype.is_complex or state.dtype.is_floating_point)
        and result.canonical_slots.get(slot) == slot
    }


def _incompatible(
    req: ComparisonRequest,
    left: DeviceExecutionResult,
    right: DeviceExecutionResult,
    mode: Mode,
) -> str | None:
    for trace in (left, right):
        if (
            trace.torch_version != req.torch_version
            or trace.device != req.device
            or trace.mode != mode
        ):
            return "wrong build, device or execution mode"
        if not trace.reached_api or trace.return_code != 0 or trace.exception_message:
            return "missing or failed target execution"
        if (
            req.primary not in trace.input_states
            or trace.input_states.keys() != trace.canonical_slots.keys()
        ):
            return "incomplete slot evidence"
        if not trace.environment or not trace.rng:
            return "missing execution settings"
    if left.environment != right.environment or left.rng != right.rng:
        return "different build, settings or RNG"
    if left.canonical_slots != right.canonical_slots:
        return "input identities differ"
    for slot, a in left.input_states.items():
        b = right.input_states[slot]
        if (a.device, a.dtype, a.shape, a.requires_grad, a.relationships) != (
            b.device,
            b.dtype,
            b.shape,
            b.requires_grad,
            b.relationships,
        ):
            return "input semantics or aliases differ"
        if any(
            r.shares_storage == "undetermined" or r.overlaps_memory == "undetermined"
            for r in a.relationships.values()
        ):
            return "unverified alias relationship"
    return None


def _supported(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.layout == torch.strided and not (
            value.is_meta or value.is_nested or value.is_quantized
        )
    if isinstance(value, Mapping):
        return all(type(k) in (str, int) and _supported(v) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return all(_supported(v) for v in value)
    return isinstance(
        value,
        (
            str,
            bytes,
            int,
            float,
            complex,
            torch.dtype,
            torch.device,
            torch.layout,
            type(None),
        ),
    )


class _Comparison:
    def __init__(self) -> None:
        self.tolerances: dict[TensorPath, tuple[float, float]] = {}
        self.differences: dict[TensorPath, str] = {}

    def compare(self, path: TensorPath, expected: Any, actual: Any) -> None:
        if not path and (not _supported(expected) or not _supported(actual)):
            raise Inapplicable("unsupported observation")
        if type(expected) is not type(actual):
            self.differences[path] = (
                f"type {type(actual).__name__} differs from {type(expected).__name__}"
            )
        elif isinstance(expected, torch.Tensor):
            if (
                expected.layout != torch.strided
                or actual.layout != torch.strided
                or expected.is_meta
                or actual.is_meta
            ):
                raise Inapplicable("unsupported output layout")
            if (expected.dtype, expected.shape, expected.device) != (
                actual.dtype,
                actual.shape,
                actual.device,
            ):
                self.differences[path] = "tensor dtype, shape or device differs"
                return
            tol = TOLERANCES.get(str(expected.dtype).removeprefix("torch."), (0.0, 0.0))
            self.tolerances[path] = tol
            try:
                torch.testing.assert_close(
                    actual.detach().resolve_conj().resolve_neg(),
                    expected.detach().resolve_conj().resolve_neg(),
                    rtol=tol[0],
                    atol=tol[1],
                    equal_nan=True,
                    check_stride=False,
                )
            except AssertionError as exc:
                self.differences[path] = str(exc)
            except (RuntimeError, TypeError, ValueError) as exc:
                if infrastructure(exc):
                    raise
                raise Inapplicable(f"unsupported comparison: {exc}") from exc
        elif isinstance(expected, Mapping):
            if any(type(k) not in (int, str) for k in (*expected, *actual)):
                raise Inapplicable("unsupported output key")
            if expected.keys() != actual.keys():
                self.differences[path] = "different mapping keys"
            else:
                for k in expected:
                    self.compare((*path, k), expected[k], actual[k])
        elif isinstance(expected, (tuple, list)):
            if len(actual) != len(expected):
                self.differences[path] = "different sequence lengths"
            else:
                for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
                    self.compare((*path, i), e, a)
        elif isinstance(
            expected,
            (
                str,
                bytes,
                int,
                float,
                complex,
                bool,
                torch.dtype,
                torch.device,
                torch.layout,
                type(None),
            ),
        ):
            if actual != expected and not (
                isinstance(expected, float)
                and math.isnan(expected)
                and math.isnan(actual)
            ):
                self.differences[path] = f"{actual!r} differs from {expected!r}"
        else:
            raise Inapplicable(f"unsupported observation {type(expected).__name__}")

    def result(self) -> ComparisonResult:
        return ComparisonResult(
            "mismatch" if self.differences else "pass",
            "observations differ"
            if self.differences
            else "corresponding logical observations agree",
            MappingProxyType(self.tolerances),
            MappingProxyType(self.differences),
        )


def _decision(
    req: ComparisonRequest, pair: ExecutionPair, mode: Mode
) -> ComparisonResult:
    if pair.skip_reason:
        return _skip(pair.skip_reason)
    left, right = pair.reference, pair.mutated
    if not left or not right or pair.reference_kind is None:
        return _skip("missing reference or mutant")
    if problem := _incompatible(req, left, right, mode):
        return _skip(problem)
    comparison = _Comparison()
    try:
        if mode == "original":
            comparison.compare((), left.output, right.output)
        else:
            if (
                not req.upstream
                or not left.vjp_attempted
                or not right.vjp_attempted
                or left.input_grads is None
                or right.input_grads is None
            ):
                return _skip("missing VJP or upstream tensors")
            slots = _eligible(left)
            if (
                not slots
                or slots != _eligible(right)
                or slots != left.input_grads.keys()
                or slots != right.input_grads.keys()
            ):
                return _skip("missing or inconsistent gradient slots")
            for slot, value in left.input_grads.items():
                if not _supported(value) or not _supported(right.input_grads[slot]):
                    return _skip("unsupported gradient observation")
                comparison.compare(slot, value, right.input_grads[slot])
    except Inapplicable as exc:
        return _skip(str(exc))
    return comparison.result()


class RepresentationOracle:
    """Compare the supplied snapshots without ever calling the target program."""

    def compare(self, request: ComparisonRequest) -> RepresentationResult:
        """Return two independent verdicts. A malformed request raises ValueError."""
        if (
            not isinstance(request, ComparisonRequest)
            or request.device not in ("cpu", "cuda")
            or request.torch_version not in TORCH_VERSIONS
            or not request.api
            or not isinstance(request.primary, tuple)
            or not request.primary
        ):
            raise ValueError("invalid comparison request")
        for pair in (request.forward, request.backward):
            if not isinstance(pair, ExecutionPair) or pair.reference_kind not in (
                None,
                "contiguous",
                "original",
            ):
                raise ValueError("invalid comparison pair")
        return RepresentationResult(
            request.device,
            _decision(request, request.forward, "original"),
            _decision(request, request.backward, "gradient"),
        )
