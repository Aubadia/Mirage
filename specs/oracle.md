# Oracle

Review draft. An **oracle** decides whether observations satisfy an expected
property. A tensor's **representation** describes how its values are stored
and interpreted. The Representation Oracle (RO) checks whether changing
representation preserves a function's values and derivatives when its
contract requires that invariance.

## Observations

The **reference** is an observed execution on equivalent input. The
**mutant** uses the same logical values with a different representation.
The **adapter** connects the testing tool to Mirage and records what
actually reached the target function (API). A **slot** is the path to an
input or output within its argument or result structure.

Automatic differentiation (AD) computes derivatives by following the
operations of a program. Forward mode propagates changes from inputs to
outputs. Reverse mode propagates sensitivities from outputs to inputs.
The **Jacobian** collects the partial derivatives of each output element
with respect to each input element. One block belongs to one output slot
and one input slot. A **snapshot** is an immutable copy of the observed
values and metadata.

## FR-1 — Comparison interface

Use [tensor paths](representation_mutation_engine.md#fr-1--mutation-interface)
and [representation states](tensor_representation_state_model.md#fr-1--representation-state-inspection).
A coordinate identifies an output slot, an optional input slot for a
derivative and, when needed, the real or imaginary component. Absolute and
relative tolerances are the fixed and magnitude-dependent error allowances.

```python
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Mode = Literal["direct", "reverse", "forward"]
Coordinate = tuple[TensorPath, TensorPath | None, str]


@dataclass(frozen=True)
class DeviceExecutionResult:
    """One observation or failed attempt. Each ID links to actual calls."""

    execution_id: str
    mode: Mode
    device: Device
    build: str
    reached_api: bool
    input_states: Mapping[TensorPath, RepresentationState]
    canonical_slots: Mapping[TensorPath, TensorPath]
    observations: Mapping[Coordinate, object]
    error: str | None


@dataclass(frozen=True)
class ComparisonRequest:
    """One eligible pair or the reason a requested comparison is unavailable."""

    api: str
    device: Device
    primary: TensorPath
    kind: Literal["value", "jacobian"]
    mode: Mode
    reference: DeviceExecutionResult | None
    mutated: DeviceExecutionResult | None
    reference_kind: Literal["contiguous", "original"] | None
    skip_reason: str | None


@dataclass(frozen=True)
class RepresentationResult:
    """One decision with its reason and effective (rtol, atol) by coordinate."""

    status: Literal["pass", "mismatch", "skipped"]
    reason: str
    tolerances: Mapping[Coordinate, tuple[float, float]]
    differences: Mapping[Coordinate, str]


class RepresentationOracle:
    def compare(self, request: ComparisonRequest) -> RepresentationResult:
        """Compare supplied snapshots without invoking the target or AD.

        Require matching modes and a supported kind. Raise ValueError for
        malformed requests, including a direct-mode Jacobian. Missing or
        inapplicable evidence returns skipped with a reason.
        """
        ...
```

The adapter saves the program and source identity, settings, initial random
state, observation structure, slot maps and contributing call IDs alongside
each snapshot. A slot map points every occurrence of the same object to its
first slot. Preserve repeated arguments and independent variables sharing
memory. Never differentiate through their construction. Capture a legitimate
`None` return explicitly. A missing snapshot means no observation.

## FR-2 — Pair selection and execution

1. Prefer an already observed contiguous reference (adjacent elements in
   standard logical order). Otherwise use a qualified original with a
   different [key](coverage_and_deduplication.md#fr-2--representation-deduplication).
   Record which was used. Never invoke the API for a missing reference.
2. Require the same program, exact framework build, device, mode, derivative
   order, non-tensor arguments, logical values, shapes, element types,
   required sharing, gradient policy, random choices and settings. Check the
   actual inputs to **every contributing call**, including calls inside
   derivative computation. Require a verified representation change at the
   target. Skip representation-dependent semantics, invalid domains,
   uncontrolled randomness, lost representations and incomplete executions.
3. **RO-Value** compares output against output within each of direct, reverse
   and forward modes. **RO-Jacobian** compares first derivatives within each
   of reverse and forward modes. Retain all five decisions independently.
   A pending operation stays pending. A terminal failure skips only the
   comparisons lacking evidence. Keep exceptions and crashes for review.
4. Align blocks by output slot and input slot in logical index order, using
   the producer's actual ordering. Reverse mode may enumerate outputs first
   and forward mode inputs first. Never zip two unlabelled lists across modes.
   For complex values require matching component semantics. Skip ambiguous
   coordinates, missing blocks and empty derivative sets. Preserve observed
   unused inputs separately from zero derivatives. Where a producer has
   already converted absence to zero, make no claim about usage.

Save the tool's original classification separately. Additional reproduction
or numerical analysis is a separate investigation with its own cost. The
oracle adds **zero target calls and zero derivative calculations**.

## FR-3 — Numerical decisions

The adapter validates input equality exactly. For comparable observations
require matching structure, leaf type, shape and element type before any
numeric comparison. An unexpected structural difference is a mismatch.
Ignore output strides and offsets. Compare integers and Booleans exactly.
For real values use the tool's finite-value comparison with the mutant as
actual and the reference as expected. Compare complex components separately.
For NablaFuzz tensors use its [comparison function](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L152-L246)
with no type conversion. Record the absolute tolerance `atol = 0.1` and
relative tolerance `rtol = 0.001` on both sides of the experiment. A finite
element agrees when its absolute error is at most
`atol + rtol * abs(reference)`. Preserve native scalar rules in native results.

Classify elements before applying finite tolerances. NaN denotes an undefined
numeric result and Inf denotes infinity. Track non-finite counts even on a pass.

| Corresponding elements | Decision |
| --- | --- |
| Both finite | Pass within tolerance, otherwise mismatch |
| One finite, one NaN or Inf | High-priority mismatch |
| Two NaNs, or infinities with the same sign | Agreement at this position |
| NaN versus infinity, or opposite infinities | Mismatch |

Different non-finite positions must be detected even when counts agree.
A matching NaN cannot mask a finite error elsewhere. Report coordinates and
difference categories. Pass only when every required observation agrees.

## FR-4 — Review and attribution

A **suspect** is an unexplained, applicable discrepancy awaiting verification.
A **false positive** is a reported discrepancy shown to be expected behavior.
Record raw differences, precondition failures, unsupported cases, unstable
results, unresolved evidence and confirmed defects separately. Unknown
backend support needs review. Never infer overflow from a non-finite value
alone. Repeat under matched conditions and, where applicable, check an
analytic derivative, a higher-precision computation or independent numerical
differences. Record the evidence and cost of each decision. A filter pass
alone cannot confirm a defect.

A **signature** groups similar symptoms by API, element type, representation
properties, affected coordinates and error pattern. Keep the first occurrence,
representative evidence, counts and every detecting mode and check.
Preserve a separate representative for a
different signature. Only merge confirmed findings on evidence of a shared
cause. One API can have several causes and one cause can span APIs. Keep
known rediscoveries separate from new defects. Audit a reproducible sample of
passes, exclusions and grouped repeats for missed distinctions.

## Example and acceptance criteria

For a real input `[1, 2]`, squaring produces `[1, 4]` and a diagonal Jacobian
with entries 2 and 4. Compare a contiguous input with the same values taken
at every second position in another storage. Both modes must agree at both
coordinates. In a test fixture, change only the mutant derivative at the
second coordinate from 4 to 8 in **both** modes. Each side's AD modes agree
internally. RO-Value passes and both RO-Jacobian comparisons flag the change.
Count one symptom with two sources. This fixture tests the comparator.

| Requirement | Check |
| --- | --- |
| FR-1–2 | Missing observations, mixed builds and lost input sharing give reasoned skips. A reverse result survives an unsupported forward mode. A value mismatch survives matching Jacobians. |
| FR-2 | For outputs `(x+2y, 3x+4y)`, map reverse blocks `[1,2,3,4]` and forward blocks `[1,3,2,4]` to the same coordinates. Detect a changed block within its mode. |
| FR-3 | Test the tolerance boundary, finite versus infinity, opposite infinities, moved NaNs, matching NaNs with another differing element, changed structure and equal values at different strides. |
| FR-4 | Repeated occurrences of one verified issue count once. Two independent failures of one API remain separate. Filtered and unresolved cases stay visible. |
