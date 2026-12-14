# Transformation Registry

Given an original primary tensor `A` and an ordered path, collect all validated candidates `B` within budget. Each has equal logical values and a different [representation key](coverage_and_deduplication.md#fr-2--representation-deduplication) from `A`. Reconstruct related inputs together. Never modify the caller's tensors or path. See the [construction example](architecture.md#3-how-one-path-preserves-values) for the roles of `A`, `C`, `C′` and `B`.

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
Termination = Literal[
    "candidates_exhausted",
    "budget_exhausted",
    "resource_limit",
    "environment",
    "crashed",
]
ExecutionPhase = Literal[
    "backward", "prepare", "forward", "alias_reconstruction", "inspect", "validate"
]
FailureCategory = Literal[
    "inapplicable",
    "no_candidates",
    "alias_conflict",
    "validation_failed",
    "candidates_exhausted",
    "budget_exhausted",
    "resource_limit",
    "environment",
    "unexpected",
]


@dataclass(frozen=True)
class FailureInfo:
    """Evidence for an unsuccessful attempt or path."""

    phase: ExecutionPhase | None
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
class ValidatedCandidate:
    """One independent, replayable group. The primary is result_tensor."""

    attempt_index: int
    params: PathParams
    result_tensor: torch.Tensor
    state: RepresentationState
    references: Mapping[str, torch.Tensor]
    reference_states: Mapping[str, RepresentationState]


@dataclass(frozen=True)
class ExecutionResult:
    """One path in DFS order. Yield and termination are independent."""

    path: Path
    attempts: tuple[AttemptRecord, ...]
    branches_used: int
    candidates: tuple[ValidatedCandidate, ...]
    termination: Termination
    trace_complete: bool
    interruption: FailureInfo | None

    @property
    def has_success(self) -> bool:
        """True if any branch produced a validated group, even before an interruption."""
        return bool(self.candidates)


def execute_path(
    original_tensor: torch.Tensor,
    path: Path,
    *,
    references: Mapping[str, torch.Tensor] | None = None,
    parameter_budget: int = 32,
) -> ExecutionResult:
    """Return every validated group within the path budget and its trace.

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

Each `ValidatedCandidate` names its successful attempt by a distinct, increasing, zero-based `attempt_index`. Store the complete parameter tuple in forward order, final primary and peer snapshots, and replacements under the original reference names. Reference maps are empty for a singleton. Every successful attempt has `failure=None` and exactly one candidate. Rejections carry their own `FailureInfo`. An empty candidate list is legal for **every** termination.

| `termination` | Evidence and interpretation |
| --- | --- |
| `candidates_exhausted` | No remaining choices in the ordered lists. Normal completion. |
| `budget_exhausted` | The next backward choice would exceed the limit, or the limit interrupts descent. Normal completion. |
| `resource_limit` | A recorded safety or resource limit stopped the search. |
| `environment` | External interruption such as a lost worker. |
| `crashed` | Unexpected error. Record the phase, exception type, reason and any known index. |

`interruption` is `None` on normal completion. Otherwise it gives the cause (category `resource_limit`, `environment` or `unexpected` respectively). Preserve the available trace, including incomplete attempts. Checkpoint validated groups and their direct replay data before trying another branch. A caller recovering an interrupted worker can report only the evidence that survived. Set `trace_complete=False` when some work may be missing. Only an interruption can have an incomplete trace, and only its unobserved phase may be `None`. Count the issued path even if no step survived. Report only witnessed work and complete validated groups.

`failed_step` is a zero-based **forward path index** only for a known failing operation in backward or forward execution. It is `None` for other phases or missing evidence. Classify an exception by the operation and its documented preconditions. An unexpected `ValueError` can be a crash. A known unsupported device or shape can produce a normal rejection. A crash alone cannot establish a framework defect.

An infeasible candidate, incompatible alias mapping or rejected result permits another branch. Stop immediately on interruption. Earlier independently replayable groups still go through deduplication and API eligibility checks. The [Explorer](path_explorer.md#fr-3--report-result) excludes the **entire** interrupted path from posterior updates.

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

    def construct_preimage(
        self, output_tensor: torch.Tensor, params: Params
    ) -> torch.Tensor:
        """Build one preimage. Reject infeasible constraints with ValueError."""
        ...

    def apply(self, input_tensor: torch.Tensor, params: Params) -> torch.Tensor:
        """Apply the recorded forward choice. Reject incompatible parameters with ValueError."""
        ...


def backward_construct(
    original_tensor: torch.Tensor, path: Path, *, parameter_budget: int
) -> Iterator[tuple[torch.Tensor, PathParams]]:
    """Yield complete preimages and forward-ordered parameters in DFS order.

    Resume at the next choice after either acceptance or rejection.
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
    Group validation is also required before accepting this candidate.
    """
    ...
```

Use the same pure `representation_key` as Coverage. Compare these properties without numerical tolerances for every group member.

- Require the same shape, dtype, device and `requires_grad`. Preserve original inputs, including their gradients and aliases.
- Compare logical elements after resolving lazy conjugate and negative bits on temporary values. Retain the untouched flags in the state. Integers and booleans must match exactly.
- Compare finite floating values exactly, including the sign of zero. Infinities must have the same sign. NaNs match only at corresponding positions, regardless of payload. For complex values apply all rules independently to the real and imaginary components.
- Require a different key only for the primary. Preserve object identities and storage relations. For groups with multiple distinct objects, validate the full byte partition. A single distinct object may change internal overlap if permitted by the API. Unknown required properties cannot establish success.

## Design

### Search and execution trace (FR-1 to FR-5)

1. Snapshot the group and initialize a depth-first search at the last index. A backward step starts when its operation is consulted for candidates. An empty list records `no_candidates` with `params=None` and costs no branch. Each actual call to `construct_preimage` costs exactly one branch, including rejected calls.
2. Descend on each legal choice. At a complete preimage run preparation, forward execution, joint reconstruction, inspection and validation, including when the last unit paid for that preimage. Accept at most one group per distinct complete parameter tuple. Save the first valid peer placement. Freeze the candidate and its reconstruction data so later branches and API calls cannot change them.
3. After **either** acceptance or recoverable rejection, close the attempt and resume at the nearest untried choice. Reuse the valid backward ancestry. Return all candidates together with the termination and attempts when the search ends. Neither normal stop proves that the transformation sequence is impossible.
4. Append phases in actual order. A backward trace runs from index `L - 1` downwards, a forward trace from 0 upwards. Include the entered failing step with no `after` state if no observation exists. Record preparation, group and validation failures without adding transformation indices. A successful attempt's `candidate_state` is the same snapshot as its `ValidatedCandidate.state`.
5. `shared_prefix` counts initial backward records inherited from the immediately preceding branch, zero for the first branch. Inherited records must be identical and successful. Count only newly tried parameters toward `branches_used`. Forward runs always start from their own prepared source. Missing trace evidence remains missing. Coverage never infers visits from the reported failure index.

If the limit interrupts a partial preimage, close the attempt with `budget_exhausted` and `failed_step=None`. On `(NARROW, TRANSPOSE)` with a budget of one, a successful first backward choice for `TRANSPOSE` consumes the last unit. When `NARROW` would require another choice, record only `TRANSPOSE`, one branch and no forward calls. Do not enter the next operation after the limit. Exhaustion takes precedence only if the explored candidate lists already prove there is no untried work.

On `(NARROW, TRANSPOSE)` a single transpose preimage and two narrow choices cost three branches. The second attempt may reuse the first backward record, `TRANSPOSE` at index 1. A rejected forward run never becomes the prefix of a later forward run.

### Joint reconstruction (FR-1, FR-4, FR-5)

The engine supplies all named occurrences in a same-device, same-dtype strided storage group. It excludes mixed-dtype groups and unproven relationships before search. Detect overlap across storage wrappers as well. If overlapping wrappers cannot be reconstructed with their original sharing identities, record the case as inapplicable.

1. Bind every occurrence of one object to one replacement. For a single distinct object, retain the forward result, allowing internal overlap changes where the API permits them.
2. For multiple objects, fix the primary's candidate shape, stride, offset and representation. For each logical index, map its old storage position to the new position. Maintain both directions. Reject any split or merge of positions. Use the [State Model byte partition](tensor_representation_state_model.md#preserving-relationships-fr-1) for verification.
3. Place the other views in stable name order. For each logical index `i` their new element position must have the form `offset + dot(i, stride)`. Existing mappings give equalities and distinct positions must stay distinct. For a storage limit of `S` elements, keep an empty view's original descriptor if its offset is in `[0, S]`, otherwise reject that placement. For nonempty views, try the original descriptor first if it fits. Then enumerate offsets and strides on nonsingleton axes in `[0, S)` in lexicographic order, skipping duplicates and positions outside the storage. Preserve singleton strides. Prune by bounds and known equalities. Backtrack across peers on conflicts. Record the storage and work limits and report a resource limit if interrupted.
4. Build a fresh backing store large enough for all chosen descriptors, preserving required pinning, view flags and lazy bits. Use consistent physical values for each occupied cell, accounting for the logical transforms on every view. Reject conflicting writes. Recreate the primary with its observed representation intact and the other members as required. Preserve the original gradient flags. The Adapter prepares separate variables for the gradient experiment at the [Oracle boundary](architecture.md#oracle-boundary-and-replay).
5. Inspect the actual replacements, verify unchanged primary layout through reconstruction, and recheck all logical values and byte equivalences. If no descriptor works within the supported domain, reject this branch. Save slot identities, group storage data or reconstruction instructions, descriptors and flags for direct replay.

The alias search uses the experiment’s recorded storage and work limits. The parameter counter charges only backward choices. Record both costs in experiment evidence.

### Direct replay (FR-1, FR-4, FR-5)

For each first-seen key the engine saves the primary slot, original group, path, `candidate.attempt_index`, `candidate.params` and final group descriptors. Preserve enough data to reconstruct parameters such as `other` without live Python references. Starting with the saved group, apply `construct_preimage` in descending index order with `candidate.params[i]`, then prepare the source. A saved prepared source can replace those two steps. Run `execute_forward` once, restore peer views from their saved descriptors and revalidate the resulting group. Do not call `candidate_params` or retry a different mapping on a mismatch. Report the mismatch with the observed states and keep the original record intact. Duplicate keys keep their attempt evidence and point to the first retained record.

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
- **INV-2 (FR-5).** A successful group satisfies exact logical equality, object identity relationships and the byte partition required for distinct views.
- **INV-3 (FR-5).** The validated primary key differs from the original key.
- **INV-4 (FR-2, FR-4).** Forward and replay use the selected backward parameters in forward order.

For `NARROW`, fix this example's candidate list to `dim=0`, `length=2`, `input_shape=(4, 3)` and successive starts 0, 1, 2. The original is a view, so start 0 changes only storage capacity. The other starts change the offset and share one new class.

```python
a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
path = (TransformationType.NARROW,)
result = execute_path(a, path, parameter_budget=3)
assert result.has_success and result.termination == "candidates_exhausted"
assert result.branches_used == len(result.attempts) == 3
assert [c.attempt_index for c in result.candidates] == [1, 2]
assert [c.params[0]["start"] for c in result.candidates] == [1, 2]
assert [c.state.storage_offset for c in result.candidates] == [3, 6]
assert all(torch.equal(a, c.result_tensor) for c in result.candidates)
assert a.storage_offset() == 0
```

Budget 1 gives no candidates, `budget_exhausted` and one `validation_failed` attempt. Budget 2 gives offset 3 and `budget_exhausted`. With only start 0 available the search exhausts its candidates. A crash inspecting start 2 retains offset 3 and the failed branch's full forward trace. A known incompatible forward step at index 1 of a longer path records indices 0 and 1 only. Replay of start 2 from a completed search must restore offset 6, values and view relationships without trying start 0 or 1.

Additional FR-5 acceptance cases exercise the value check independently of the representation difference.

| Candidate compared with the original | Expected value check |
| --- | --- |
| Matching NaN positions, equal finite values and matching signed infinities | Pass |
| A displaced NaN, opposite infinity signs, or `+0.0` replacing `-0.0` | Fail |
| Equal real components containing NaNs but different imaginary components | Fail |
| A conjugate or negative view with identical resolved components | Pass, keeping the original lazy flags in the state |
| Different `requires_grad` with otherwise identical inputs | Reject the mutation even if values match |
