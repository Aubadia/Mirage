# Oracle

Review draft. A **representation** is how a tensor stores and interprets
values. The **Representation Oracle (RO)** checks whether a change in
representation preserves outputs and derivatives when the function requires it.

## Observations

- The **reference** and **mutant** are observed executions with identical
  logical inputs and different representations.
- The **adapter** records what reached the target function (API). A **slot**
  locates an input or output. A **snapshot** freezes values and metadata.
- **Automatic differentiation (AD)** propagates changes from inputs to
  outputs in forward mode and sensitivities in the opposite direction in
  reverse mode. A **Jacobian** contains the partial derivatives of outputs
  with respect to inputs, with one block per output and input slot pair.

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
    reference_kind: Literal["contiguous", "original", "variant"] | None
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
        malformed requests, including a direct-mode Jacobian. Ineligible pairs
        return skipped with a reason. Apply FR-3 to partial Jacobians.
        """
        ...
```

Save the program, source ID, settings, initial random state, observation
structure, slot maps and call IDs with each snapshot. Map repeated objects
to their first slot. Keep distinct variables independent even when they
share storage. Never differentiate through construction. Record an actual
`None` return explicitly to distinguish it from a missing observation.

## FR-2 — Pair selection and execution

1. At search end, freeze and record the ordered list of candidate IDs
   for the same source in that batch, including undispatched candidates.
   Choose among eligible observations of the original and other variants
   of the same source with a different [key](coverage_and_deduplication.md#fr-2--representation-deduplication)
   from the mutant. Prefer contiguous references (adjacent elements in
   logical order), then the original within each priority level. Break
   remaining ties by the frozen, reproducible order, independent of dispatch
   and completion order. Before selecting a reference, wait for a result
   or terminal status from every candidate that could still change the
   selection, even if not yet dispatched. Record the selected
   execution ID and reference kind (`contiguous`, otherwise
   `original` or `variant`). Skip if none qualify.
2. Require the same program, exact framework build, device, mode, derivative
   order, non-tensor arguments, logical values, shapes, element types,
   required sharing, gradient policy, random choices and settings. Check the
   actual inputs to **every contributing call**, including calls inside
   derivative computation. Require a verified representation change at the
   target. Skip representation-dependent semantics, invalid domains,
   uncontrolled randomness, lost representations and incomplete executions.
   Missing Jacobian blocks alone do not invalidate a completed execution.
3. Keep five independent decisions. **RO-Value** compares outputs within
   direct, reverse and forward modes. **RO-Jacobian** compares first
   derivatives within reverse and forward modes. Wait for pending results.
   On terminal failure retain exceptions and crashes, skipping only checks
   without evidence.
4. Align blocks by slot pair and logical index. Reverse mode may list
   outputs first and forward mode inputs first. Record required blocks
   that are missing, ambiguous or have incompatible complex components
   as unavailable. Never fill missing blocks with zeros.
   Distinguish unused inputs from zero derivatives only when the producer
   preserves that distinction.

Reference selection settles the pair. Computing the verdict supplies a
result. For statistics, a check becomes final only at its first durable,
recoverable verdict commit. Record the item's [cumulative work time](parallel_execution.md#fr-2--own-each-item-once)
and target call count at that commit, carrying both across restarts. Count
each target call at entry, including interrupted calls.

Apply the two reporting limits independently using the original commit
values, even for reports first produced later.

- At time `T`, require verified cumulative work time `<= T`. If timing
  evidence cannot establish eligibility, mark the time result unavailable.
- At call limit `N`, require a count `<= N`. Entry to call `N+1` seals
  the result for `N`. If there is no next call, seal only after execution
  ends, all required checks have been inventoried and every supported
  verdict has been durably committed. Before sealing, label reports
  provisional and retain each original snapshot. A verdict first committed
  on recovery at the same unsealed count qualifies even if a provisional
  report omitted it. Reporting never triggers sealing.

Without a qualifying commit, report the check as unavailable and exclude
it from that denominator. Never backfill a past time cutoff or a sealed
call limit. Retain late verdicts in the final record.
[Recovery](parallel_execution.md#fr-5--resume-with-two-checkpoints)
must complete supported decisions. Neither selection nor recovery may
add target calls or extend budgets.

The RO never invokes the API or computes derivatives, even for a missing
reference. Keep native classifications separate and charge reproduction
and numerical investigation independently.

## FR-3 — Numerical decisions

Check [pair eligibility](#fr-2--pair-selection-and-execution) first.
An ineligible pair is `skipped` even if some observations differ. For each
mutant and check within a mode, count each `pass` or `mismatch` once in the
comparison denominator. Exclude `skipped` decisions.

- For ten eligible NablaFuzz direct observations per side, compare all ten
  in call order by matching index, with equal inputs and controlled draws at each
  index. RO-Value returns one `mismatch` if any pair differs under the rules
  below, otherwise one `pass`. If a normal native early exit leaves fewer
  than ten eligible aligned pairs, mark direct RO-Value `skipped`. Keep
  native labels and independently supported decisions. Never add calls
  to complete the ten pairs.
- For an eligible RO-Jacobian pair, compare all available aligned blocks.
  Any mismatch gives `mismatch` even when other required blocks are
  unavailable. Retain all unavailable block records regardless of verdict.
  Otherwise return `skipped` for an empty derivative set or any unavailable
  required block, and `pass` only for complete agreement.

Check input equality exactly. For outputs and derivatives, flag mismatched
structure, leaf type, shape or element type. Ignore output strides and offsets.
Compare integers and Booleans exactly and complex components separately.

For finite reals use the tool's comparison against the reference. For
[NablaFuzz tensors](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L152-L246),
avoid type conversion and record `atol = 0.1` and `rtol = 0.001` on both
sides. Preserve native scalar rules in native results.

Classify each element before applying tolerances. Count NaNs (undefined
values) and infinities (Inf) even on passes.

| Corresponding elements | Decision |
| --- | --- |
| Both finite | Pass when `abs(mutant - reference) <= atol + rtol * abs(reference)`, otherwise mismatch |
| One finite, one NaN or Inf | High-priority mismatch |
| Two NaNs, or infinities with the same sign | Agreement at this position |
| NaN versus infinity, or opposite infinities | Mismatch |

Report differing coordinates and categories. Only pass if every required
element agrees, even when non-finite counts match.

## FR-4 — Review and attribution

A **suspect** is an unexplained, applicable discrepancy awaiting verification.
A **false positive** is a reported discrepancy shown to be expected behavior.
Track raw differences, precondition failures, unsupported cases, instability,
unresolved evidence and confirmed defects separately. Review unknown backend
support. Non-finite values alone cannot establish overflow.

Reproduce under matched conditions. Where applicable, verify analytically,
at higher precision or by independent numerical differences. Record evidence
and cost per decision. Passing a filter cannot confirm a defect.

A **signature** groups symptoms by API, element type, representation
properties, coordinates and error pattern. Keep one representative per
signature, first occurrence, counts and all detecting modes and checks.
Merge findings only for a verified shared cause, even across APIs. Separate
rediscoveries from new defects. Audit a reproducible sample of passes,
exclusions and grouped repeats.

## Example and acceptance criteria

Square `[1, 2]` as a contiguous tensor and as a stride-two view.
Both AD modes should return `[1, 4]` with diagonal Jacobian entries 2 and 4.
In the comparator fixture, change only the mutant's second diagonal entry from 4
to 8 in both captured Jacobians. RO-Value passes. Both RO-Jacobian checks
flag one symptom with two detection sources.

| Requirement | Check |
| --- | --- |
| FR-1–2 | Missing executions, mixed builds and lost input sharing give reasoned skips. A reverse result survives an unsupported forward mode. A value mismatch survives matching Jacobians. |
| FR-2 | For outputs `(x+2y, 3x+4y)`, map reverse blocks `[1,2,3,4]` and forward blocks `[1,3,2,4]` to the same coordinates. Detect a changed block within its mode. |
| FR-3 | Test the tolerance boundary, finite versus infinity, opposite infinities, moved NaNs, matching NaNs with another differing element, changed structure and equal values at different strides. |
| FR-4 | Repeated occurrences of one verified issue count once. Two independent failures of one API remain separate. Filtered and unresolved cases stay visible. |
