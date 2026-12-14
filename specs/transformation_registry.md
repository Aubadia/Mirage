# Transformation Registry

Given an original primary tensor `A` and an ordered path, construct the first valid result `B` with equal logical values and a different [representation key](coverage_and_deduplication.md#fr-2--representation-deduplication). Reconstruct related inputs together. Never modify the caller's tensors or path. See the [construction example](architecture.md#3-how-one-path-preserves-values) for the roles of `A`, `C`, `C′` and `B`.

## Requirements

### FR-1 — Execute path

```python
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

# Shared Path, TransformationType and RepresentationState come from the State Model.
Params = Mapping[str, object]
PathParams = tuple[Params, ...]
PathOutcome = Literal["succeeded", "failed", "crashed"]
ExecutionPhase = Literal[
    "backward", "prepare", "forward", "alias_reconstruction", "inspect", "validate"
]
FailureCategory = Literal[
    "inapplicable", "no_candidates", "alias_conflict", "validation_failed",
    "candidates_exhausted", "budget_exhausted", "resource_limit",
    "environment", "unexpected"
]


@dataclass(frozen=True)
class FailureInfo:
    """Evidence for an unsuccessful attempt or path."""

    phase: ExecutionPhase
    category: FailureCategory
    reason: str
    failed_step: int | None = None
    exception_type: str | None = None


@dataclass(frozen=True)
class StepRecord:
    """One reached operation, indexed in forward order, in its actual phase."""

    index: int
    params: Params | None
    after: RepresentationState | None


@dataclass(frozen=True)
class AttemptRecord:
    """One terminal DFS branch, including any shared backward ancestry."""

    phases: tuple[ExecutionPhase, ...]
    backward: tuple[StepRecord, ...]
    shared_prefix: int
    forward: tuple[StepRecord, ...]
    source_state: RepresentationState | None
    candidate_state: RepresentationState | None
    failure: FailureInfo | None


@dataclass(frozen=True)
class ExecutionResult:
    """One path decision, after all internal parameter retries."""

    path: Path
    outcome: PathOutcome
    attempts: tuple[AttemptRecord, ...]
    branches_used: int
    failure: FailureInfo | None
    result_tensor: torch.Tensor | None
    state: RepresentationState | None
    params: PathParams | None
    references: Mapping[str, torch.Tensor]
    reference_states: Mapping[str, RepresentationState]


def execute_path(
    original_tensor: torch.Tensor,
    path: Path,
    *,
    references: Mapping[str, torch.Tensor] | None = None,
    parameter_budget: int = 32,
) -> ExecutionResult:
    """Search one eligible input group and return the first valid candidate or evidence.

    references names every other input position in the primary's storage
    group, including repeated occurrences of the primary. Omit for a singleton.
    The caller preflights the group and enforces its configured path length.

    Raise TypeError for malformed argument types. Raise ValueError before
    execution for an invalid path (empty, repeated, unknown or longer than
    five), incomplete declared group metadata or a nonpositive budget.
    Represent execution outcomes in the result.
    """
    ...
```

The engine checks input eligibility and path validity before issue. Configuration and caller errors propagate as such. Every issued legal path has exactly one result. The Registry has no access to the tracker. A key already found by another path still qualifies if it differs from `A`.

| Outcome | Required evidence |
| --- | --- |
| `succeeded` | A final successful attempt, `result_tensor`, its inspected `state`, concrete `params` in forward order and replacement references and states under the original names. Both failure fields for the final attempt and result are `None`. |
| `failed` | A documented rejection or search limit. Include terminal `failure`, all attempts and their individual reasons. No accepted tensor, state or params. Both reference mappings are empty. |
| `crashed` | An unexpected error in any execution phase. Record exception type, phase, reason and any known index and observations. Use the same empty result fields as for `failed`. Preserve partial evidence even for interrupted execution. |

`failed_step` is a zero-based **forward path index** only for a known failing operation in backward or forward execution. It is `None` for other phases or missing evidence. Classify an exception by the operation and its documented preconditions. An unexpected `ValueError` can be a crash. A known unsupported device or shape can produce a normal rejection. A crash alone cannot establish a framework defect.

An infeasible candidate, incompatible alias mapping or rejected result permits another branch. End the path on an unexpected error, interruption, or resource limit. Use `failed` with `environment` or `resource_limit` for known external interruptions or safety limits. Keep such outcomes separate from ordinary search failures in strategy feedback. The engine records preflight exclusions separately from issued paths.

### FR-2 — Backward construction

Traverse the path in reverse. At index `i`, the desired output is the tensor constructed by the suffix starting at `i + 1`, or `A` at the last index. Each operation chooses parameters for its own backward and forward actions together.

```python
class Transformation(Protocol):
    @property
    def transformation_type(self) -> TransformationType:
        """Return the stable operation identifier."""
        ...

    def candidate_params(self, output_tensor: torch.Tensor) -> list[Params]:
        """Return the finite ordered choices for this output, empty if inapplicable."""
        ...

    def construct_preimage(self, output_tensor: torch.Tensor, params: Params) -> torch.Tensor:
        """Build one preimage. Reject infeasible constraints with ValueError."""
        ...

    def apply(self, input_tensor: torch.Tensor, params: Params) -> torch.Tensor:
        """Apply the recorded forward choice. Reject incompatible parameters with ValueError."""
        ...


def backward_construct(
    original_tensor: torch.Tensor, path: Path, *, parameter_budget: int
) -> Iterator[tuple[torch.Tensor, PathParams]]:
    """Yield complete preimages and forward-ordered parameters in DFS order.

    Resume at the next choice when a yielded candidate is rejected.
    Stop on exhaustion or the branch limit, retaining the reason in the
    execution trace. Input errors follow execute_path.
    """
    ...
```

The iterator and the other phase helpers are internal to one execution. They share a path-local trace and budget counter. Each transformation supplies a fixed ordered candidate list for the current desired output. Use stable dimension order, normalized parameters and deterministic fill values. Deduplicate identical parameter choices, retaining their first occurrence. Record the candidate policy and its order with the experiment. The table below specifies construction rules, and the finite parameter lists must be fixed across compared strategies.

### FR-3 — Source preparation

```python
def prepare_source(preimage_tensor: torch.Tensor) -> torch.Tensor:
    """Return C.contiguous() on the private working input.

    Raise TypeError if the input is not a tensor.
    """
    ...
```

The preimage may already be contiguous. An unchanged object is allowed here. Start with private reconstruction data so that an identity operation cannot expose the original storage to writes. A work copy must preserve the characteristics used by the construction. Check the final representation independently.

### FR-4 — Forward execution

```python
def execute_forward(
    source_tensor: torch.Tensor, path: Path, params: PathParams
) -> torch.Tensor:
    """Return B by applying each operation once in path order to C′.

    Require one parameter mapping per step. Raise TypeError for invalid
    types or ValueError for mismatched lengths or known inapplicability.
    """
    ...
```

The forward step at index `i` uses `params[i]`. No parameter regeneration is allowed. Record the actual output at each step, including view and lazy flags. After the last step, finalize the input group for the API boundary. The Registry obtains the final state from the State Model once and reuses it for validation and reporting. If the final forward output is already the finished candidate, reuse that snapshot for the last step too. When group reconstruction changes the object, keep the raw step output state separate from the final snapshot.

### FR-5 — Validate the result tensor

```python
def validate_result(
    original_tensor: torch.Tensor,
    result_tensor: torch.Tensor,
    *,
    original_state: RepresentationState,
    state: RepresentationState,
) -> bool:
    """Compare the primary using current states for the supplied tensors.

    Return True for equal logical values, equal requires_grad and a
    different representation_key. Raise TypeError for wrong argument types.
    Group validation is also required before accepting the path.
    """
    ...
```

Use the same pure `representation_key` as Coverage. Compare these properties without numerical tolerances for every group member.

- Require the same shape, dtype, device and `requires_grad`. Preserve original inputs, including their gradients and aliases.
- Compare logical elements after resolving lazy conjugate and negative bits on temporary values. Retain the untouched flags in the state. Integers and booleans must match exactly.
- Compare finite floating values exactly, including the sign of zero. Infinities must have the same sign. NaNs match only at corresponding positions, regardless of payload. For complex values apply all rules independently to the real and imaginary components.
- Require a different key only for the primary. Validate the group's full alias partition and identity relationships. Unknown required properties cannot establish success.

## Design

### Search and execution trace (FR-1 to FR-5)

1. Snapshot the group and initialize a depth-first search at the last index. A backward step starts when its operation is consulted for candidates. An empty list records `no_candidates` with `params=None` and costs no branch. Each actual call to `construct_preimage` costs exactly one branch, including rejected calls.
2. Descend on each legal choice. At a complete preimage run preparation, forward execution, joint reconstruction, inspection and validation. Finish processing a candidate whose final backward choice spends the last available unit. Save and return immediately on success.
3. On a recoverable failure, record one terminal branch and backtrack to the nearest untried choice. Reuse the still-valid backward ancestry. Exhaustion of the finite lists yields `candidates_exhausted`. If an untried choice remains but no unit remains, return `budget_exhausted`. Neither proves that the transformation sequence is impossible. The path-level failure carries the last reached phase and a reason for stopping. The attempt retains the causal failure.
4. Append phases in actual order. A backward trace runs from index `L - 1` downwards, a forward trace from 0 upwards. Include the entered failing step with no `after` state if no observation exists. Record preparation, group and validation failures without adding transformation indices. A candidate's final state is the same snapshot used by `ExecutionResult.state` on success.
5. `shared_prefix` counts initial backward records inherited from the immediately preceding branch, zero for the first branch. Inherited records must be identical and successful. Count only newly tried parameters toward `branches_used`. Forward runs always start from their own prepared source. Missing trace evidence remains missing. Coverage never infers visits from the reported failure index.

If the limit interrupts a partial preimage, close the attempt with `budget_exhausted` and `failed_step=None`. On `(NARROW, TRANSPOSE)` with a budget of one, a successful first backward choice for `TRANSPOSE` consumes the last unit. When `NARROW` would require another choice, record only `TRANSPOSE`, one branch and no forward calls. Do not enter the next operation after the limit. Exhaustion takes precedence only if the explored candidate lists already prove there is no untried work.

On `(NARROW, TRANSPOSE)` a single transpose preimage and two narrow choices cost three branches. The second attempt may reuse the first backward record, `TRANSPOSE` at index 1. A rejected forward run never becomes the prefix of a later forward run.

### Joint reconstruction (FR-1, FR-4, FR-5)

The engine supplies all named occurrences in a same-device, same-dtype strided storage group. It excludes mixed-dtype groups and unproven relationships before search. Detect overlap across storage wrappers as well. If overlapping wrappers cannot be reconstructed with their original sharing identities, record the case as inapplicable.

1. Bind every occurrence of one object to one replacement. For a single distinct object, retain the forward result, allowing internal overlap changes where the API permits them.
2. For multiple objects, fix the primary's candidate shape, stride, offset and representation. For each logical index, map its old storage position to the new position. Maintain both directions. Reject any split or merge of positions. Use the [State Model byte partition](tensor_representation_state_model.md#preserving-relationships-fr-1) for verification.
3. Place the other views in stable name order. For each logical index `i` their new element position must have the form `offset + dot(i, stride)`. Existing mappings give equalities and distinct positions must stay distinct. For a storage limit of `S` elements, keep an empty view's original descriptor if its offset is in `[0, S]`, otherwise reject that placement. For nonempty views, try the original descriptor first if it fits. Then enumerate offsets and strides on nonsingleton axes in `[0, S)` in lexicographic order, skipping duplicates and positions outside the storage. Preserve singleton strides. Prune by bounds and known equalities. Backtrack across peers on conflicts. Record the storage and work limits and report a resource limit if interrupted.
4. Build a fresh backing store large enough for all chosen descriptors, preserving required pinning, view flags and lazy bits. Use consistent physical values for each occupied cell, accounting for the logical transforms on every view. Reject conflicting writes. Recreate the primary with its observed representation intact and the other members as required. Prepare independent input gradients as specified at the [Oracle boundary](architecture.md#oracle-boundary-and-replay).
5. Inspect the actual replacements, verify unchanged primary layout through reconstruction, and recheck all logical values and byte equivalences. If no descriptor works within the supported domain, reject this branch. Save slot identities, group storage data or reconstruction instructions, descriptors and flags for direct replay.

The alias search uses the experiment’s recorded storage and work limits. The parameter counter charges only backward choices. Record both costs in experiment evidence.

### Direct replay (FR-1, FR-4, FR-5)

The engine saves the primary slot, original storage group, `result.params` and final group descriptors. Preserve enough data to reconstruct parameters such as `other` without live Python references. Starting with the saved group, apply `construct_preimage` in descending index order with `result.params[i]`, then prepare the source. A saved prepared source can replace those two steps. Run `execute_forward` once, restore peer views from their saved descriptors and revalidate the resulting group. Do not call `candidate_params` or retry a different mapping on a mismatch. Report the mismatch with the observed states and keep the original record intact.

### Transformation table

Each row describes one operation. `Y` is its desired logical output during backward construction. `X` is the actual input when replaying that operation forward. Store every argument, including inverse shapes, chosen extents, fill values and memory formats. Store reconstructible metadata for tensor arguments such as `other`. Use zero fill for unused cells. Reject invalid ranks, dimensions, devices, dtypes or inconsistent overlapping assignments before accepting a branch.

| # | TransformationType | Forward operation | Construct a preimage of Y |
| --- | --- | --- | --- |
| 1 | `CLONE` | `torch.clone(X, memory_format=memory_format)` | Use Y. |
| 2 | `CONTIGUOUS` | `X.contiguous(memory_format=memory_format)` | Use Y. |
| 3 | `VIEW` | `X.view(shape)` | `Y.reshape(input_shape)` |
| 4 | `VIEW_AS` | `X.view_as(other)` | `Y.reshape(input_shape)` |
| 5 | `RESHAPE` | `torch.reshape(X, shape)` | `Y.reshape(input_shape)` |
| 6 | `RESHAPE_AS` | `X.reshape_as(other)` | `Y.reshape(input_shape)` |
| 7 | `FLATTEN` | `torch.flatten(X, start_dim, end_dim)` | `torch.unflatten(Y, start_dim, sizes)` with the chosen factorization. |
| 8 | `RAVEL` | `torch.ravel(X)` | For rank-one Y, `Y.reshape(input_shape)`. |
| 9 | `UNFLATTEN` | `torch.unflatten(X, dim, sizes)` | `torch.flatten(Y, dim, dim + len(sizes) - 1)` with normalized dim. |
| 10 | `SQUEEZE` | `torch.squeeze(X, dim)` | `torch.unsqueeze(Y, dim)` for a single chosen axis. |
| 11 | `UNSQUEEZE` | `torch.unsqueeze(X, dim)` | `torch.squeeze(Y, dim)` requires `Y.size(dim) == 1`. |
| 12 | `TRANSPOSE` | `torch.transpose(X, dim0, dim1)` | `torch.transpose(Y, dim0, dim1)` |
| 13 | `T` | `torch.t(X)` | `torch.t(Y)` for rank at most two. |
| 14 | `PERMUTE` | `torch.permute(X, dims)` | `torch.permute(Y, inverse_dims)` using the inverse permutation of dims. |
| 15 | `MOVEDIM` | `torch.movedim(X, source, destination)` | `torch.movedim(Y, destination, source)` |
| 16 | `MOVEAXIS` | `torch.moveaxis(X, source, destination)` | `torch.moveaxis(Y, destination, source)` |
| 17 | `SWAPAXES` | `torch.swapaxes(X, axis0, axis1)` | `torch.swapaxes(Y, axis0, axis1)` |
| 18 | `SWAPDIMS` | `torch.swapdims(X, dim0, dim1)` | `torch.swapdims(Y, dim0, dim1)` |
| 19 | `EXPAND` | `X.expand(*sizes)` | Compress equal slices to singleton axes according to input_shape. |
| 20 | `EXPAND_AS` | `X.expand_as(other)` | As for EXPAND, with target shape from other. |
| 21 | `BROADCAST_TO` | `torch.broadcast_to(X, shape)` | As for EXPAND. |
| 22 | `AS_STRIDED` | `torch.as_strided(X, size, stride, storage_offset)` | Place Y into a bounded 1D buffer at the selected element offsets. Check all collisions. |
| 23 | `NARROW` | `torch.narrow(X, dim, start, length)` | Place Y into the selected interval of a larger tensor of the chosen input_shape. |
| 24 | `SELECT` | `torch.select(X, dim, index)` | Insert an axis of chosen extent and place Y at the selected index. |
| 25 | `DIAGONAL` | `torch.diagonal(X, offset, dim1, dim2)` | `torch.diag_embed(Y, offset, dim1, dim2)` |
| 26 | `UNFOLD` | `X.unfold(dimension, size, step)` | Reassemble windows in the chosen input_shape and check shared positions. |
| 27 | `REPEAT` | `X.repeat(*repeats)` | Extract the first block and verify every repeat. |
| 28 | `REPEAT_INTERLEAVE` | `torch.repeat_interleave(X, repeats, dim)` | Take one element per nonempty repeated group and verify each group. |
| 29 | `TILE` | `torch.tile(X, dims)` | Apply the REPEAT rule with normalized dimensions. |
| 30 | `FLIP` | `torch.flip(X, dims)` | `torch.flip(Y, dims)` |
| 31 | `ROLL` | `torch.roll(X, shifts, dims)` | Roll Y by the additive inverse of each shift on the same dimensions. |
| 32 | `CONJ` | `torch.conj(X)` | `torch.conj(Y)` |
| 33 | `CONJ_PHYSICAL` | `torch.conj_physical(X)` | `torch.conj_physical(Y)` |
| 34 | `RESOLVE_CONJ` | `torch.resolve_conj(X)` | `torch.conj(torch.conj_physical(Y))` with conjugate bit set. |
| 35 | `RESOLVE_NEG` | `torch.resolve_neg(X)` | Construct a lazy negative view of the physical negation of Y and verify its negative bit. |
| 36 | `REAL` | `torch.real(X)` | `torch.complex(Y, torch.zeros_like(Y))` |
| 37 | `IMAG` | `torch.imag(X)` | `torch.complex(torch.zeros_like(Y), Y)` |
| 38 | `VIEW_AS_REAL` | `torch.view_as_real(X)` | `torch.complex(Y[..., 0], Y[..., 1])` requires a final axis of size 2. |
| 39 | `VIEW_AS_COMPLEX` | `torch.view_as_complex(X)` | `torch.view_as_real(torch.resolve_conj(Y))` |
| 40 | `PIN_MEMORY` | `X.pin_memory()` | Use Y when pinning is supported. |

## Invariants and end-to-end example

- **INV-1 (FR-1 to FR-5).** Keep the original inputs and path unchanged across every retry.
- **INV-2 (FR-5).** A successful group satisfies exact logical equality and the required alias partition.
- **INV-3 (FR-5).** The validated primary key differs from the original key.
- **INV-4 (FR-2, FR-4).** Forward and replay use the selected backward parameters in forward order.

For `NARROW`, fix this example's candidate list to `dim=0`, `length=2`, `input_shape=(4, 3)` and successive starts 0, 1, 2. The original is a view, so start 0 changes only storage capacity. The second candidate changes the offset.

```python
a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
path = (TransformationType.NARROW,)
result = execute_path(a, path, parameter_budget=2)
assert result.outcome == "succeeded"
assert result.branches_used == 2
assert result.params[0]["start"] == 1
assert result.state.storage_offset == 3
assert torch.equal(a, result.result_tensor)
assert a.storage_offset() == 0
```

With budget 1 the result is `failed` with `budget_exhausted` and an attempt ending in `validation_failed`. With only start 0 available, it is `candidates_exhausted`. A known incompatible forward step at index 1 records indices 0 and 1 only. An inspection error after all forward steps retains the full forward trace. Replay uses start 1 directly and must restore the offset, values and view relationships without another search.

Additional FR-5 acceptance cases exercise the value check independently of the representation difference.

| Candidate compared with the original | Expected value check |
| --- | --- |
| Matching NaN positions, equal finite values and matching signed infinities | Pass |
| A displaced NaN, opposite infinity signs, or `+0.0` replacing `-0.0` | Fail |
| Equal real components containing NaNs but different imaginary components | Fail |
| A conjugate or negative view with identical resolved components | Pass, keeping the original lazy flags in the state |
| Different `requires_grad` with otherwise identical inputs | Reject the mutation even if values match |
