# Transformation Registry

For primary tensor `A` and an ordered path, collect all validated candidates `B` within budget. Each preserves logical values and changes the [representation key](coverage_and_deduplication.md#fr-2--representation-deduplication). Reconstruct related inputs together. Keep the caller's tensors and path unchanged. See the [construction example](architecture.md#3-how-one-path-preserves-values) for `A`, `C`, `C′` and `B`.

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

The engine checks eligibility and path validity before issue. Propagate caller and configuration errors. Return one result per issued legal path. The Registry cannot access the tracker, so keys seen on other paths still qualify if different from `A`.

Each successful attempt has `failure=None` and one `ValidatedCandidate`. Use strictly increasing zero-based `attempt_index` values. Save complete parameters in forward order, final primary and peer snapshots, and replacements under original names. Singleton reference maps are empty. Each rejection has its own `FailureInfo`. Any termination permits zero candidates.

| `termination` | Evidence and interpretation |
| --- | --- |
| `candidates_exhausted` | No remaining choices in the ordered lists. Normal completion. |
| `budget_exhausted` | The next backward choice would exceed the limit, or the limit interrupts descent. Normal completion. |
| `resource_limit` | A recorded safety or resource limit stopped the search. |
| `environment` | External interruption such as a lost worker. |
| `crashed` | Unexpected error. Record the phase, exception type, reason and any known index. |

Normal completion sets `interruption` to `None`. For interrupted paths use the matching cause, `resource_limit` or `environment`, and `unexpected` for crashes.

- Checkpoint validated groups and replay data before the next branch. On interruption stop immediately. Keep surviving traces, including partial attempts. Set `trace_complete=False` for possible gaps. Only interruptions permit incomplete traces. Allow `phase=None` only for an interruption in an unobserved phase.
- Count the issued path even without surviving steps. Report only witnessed work. Send complete replayable groups through deduplication and API eligibility checks. The [Explorer](path_explorer.md#fr-3--report-result) excludes the entire interrupted path from learning.
- Set `failed_step` to the zero-based **forward path index** of a known failing backward or forward operation, otherwise `None`. Classify exceptions by documented preconditions. Unsupported devices or shapes can be normal rejections. An unexpected `ValueError` can be a crash. A crash alone cannot establish a defect.
- Retry infeasible candidates, incompatible alias mappings and rejected results on another available branch.

### FR-2 — Backward construction

Traverse backward from `A`. At index `i`, target the suffix result starting at `i + 1`, or `A` at the last index. Choose parameters once for both directions.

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

Internal helpers and the iterator share one execution's trace and budget. Fix finite, ordered candidate lists per transformation and desired output across strategies. Use stable dimension order, normalized parameters and deterministic fills. Keep the first occurrence of each parameter choice. Record the policy and order. See the construction table below.

### FR-3 — Source preparation

```python
def prepare_source(preimage_tensor: torch.Tensor) -> torch.Tensor:
    """Return C.contiguous() on the private working input.

    Raise TypeError if the input is not a tensor.
    """
    ...
```

A contiguous preimage may pass through unchanged. Use private reconstruction data preserving construction-relevant properties so identity operations cannot expose original storage to writes. Check the final representation independently.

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

Use `params[i]` at index `i` without regeneration. Record actual step outputs, including view and lazy flags. Finalize the API input group and inspect it once with the State Model for validation and reporting. Reuse the last step's snapshot only when its output and the final candidate are the same object. Otherwise retain both raw and final states.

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

Use Coverage's pure `representation_key`. Validate every group member exactly.

- Match shape, dtype, device and `requires_grad`. Preserve original inputs, gradients and aliases.
- Resolve lazy conjugate and negative bits on temporary values, retaining original flags in the state. Compare integers and booleans exactly.
- Match finite values exactly, including signed zero. Match infinities by sign and NaNs by position regardless of payload. Apply these rules separately to real and imaginary components.
- Only the primary must change key. Preserve identities and storage relations. Validate the full byte partition for distinct objects. A single object may change internal overlap only where the API permits. Unknown required properties preclude success.

## Design

### Search and execution trace (FR-1 to FR-5)

1. Snapshot the group. Search depth-first from the last index. Consulting an operation for candidates starts a backward step. An empty list records `no_candidates` with `params=None` at zero cost. Each `construct_preimage` call costs one branch, including rejections.
2. Descend on each legal choice. For every complete preimage, even on the final budget unit, run preparation, forward execution, joint reconstruction, inspection and validation. Accept at most one group per distinct parameter tuple. Freeze the first valid peer placement, candidate and reconstruction data.
3. After acceptance or recoverable rejection, close the attempt and resume at the nearest untried choice, reusing valid backward ancestry. Return all candidates, attempts and termination together. Neither normal stop proves infeasibility.
4. Trace phases in execution order, backward from `L - 1` and forward from 0. Include entered failing steps without an `after` state if unobserved. Preparation, group and validation failures have no transformation index. On success, `candidate_state` and `ValidatedCandidate.state` share one snapshot.
5. `shared_prefix` counts identical successful initial backward records inherited from the immediately preceding branch (zero on the first). Charge only new choices to `branches_used`. Each forward run starts from its own prepared source. Never infer missing visits from failure indices.

If the limit interrupts a partial preimage, close with `budget_exhausted` and `failed_step=None` before entering another operation. Candidate exhaustion takes precedence only if the explored lists prove no work remains.

For `(NARROW, TRANSPOSE)` with one unit, a successful backward `TRANSPOSE` leaves no budget for `NARROW`. Record only `TRANSPOSE`, one branch and no forward calls. With sufficient budget, one transpose and two narrow choices cost three branches. The second attempt may reuse the backward `TRANSPOSE` at index 1, never a rejected forward prefix.

### Joint reconstruction (FR-1, FR-4, FR-5)

The engine supplies all named occurrences in one strided storage group of the same dtype and device. Exclude mixed dtypes and unproven relationships before search. Detect overlap across storage wrappers. If reconstruction cannot preserve their sharing identities, mark the case inapplicable.

1. Bind repeated objects to one replacement. For a single distinct object keep the forward result, subject to API overlap rules.
2. For multiple objects, fix the primary's candidate shape, stride, offset and representation. Map old and new storage positions bidirectionally by logical index. Reject splits and merges. Verify the [State Model byte partition](tensor_representation_state_model.md#preserving-relationships-fr-1).
3. Place the other views in stable name order. For each logical index `i` their new element position must have the form `offset + dot(i, stride)`. Existing mappings give equalities and distinct positions must stay distinct. For a storage limit of `S` elements, keep an empty view's original descriptor if its offset is in `[0, S]`, otherwise reject that placement. For nonempty views, try the original descriptor first if it fits. Then enumerate offsets and strides on nonsingleton axes in `[0, S)` in lexicographic order, skipping duplicates and positions outside the storage. Preserve singleton strides. Prune by bounds and known equalities. Backtrack across peers on conflicts. Record the storage and work limits and report a resource limit if interrupted.
4. Allocate enough fresh storage for all descriptors. Preserve pinning, view and lazy flags, the primary representation and original gradient flags. Account for each view's logical transforms and reject conflicting physical writes. The Adapter prepares independent variables for native differentiation at the [Oracle boundary](architecture.md#oracle-boundary-and-replay).
5. Inspect replacements. Verify unchanged primary layout, logical values and byte equivalences. Reject the branch if no supported descriptor works. Save slot identities, storage or reconstruction instructions, descriptors and flags for replay.

Record alias search costs under the experiment's storage and work limits separately from backward choices. Only backward choices consume the parameter budget.

### Direct replay (FR-1, FR-4, FR-5)

For each new key save the primary slot, original group, path, `candidate.attempt_index`, `candidate.params` and final descriptors. Parameters such as `other` must be reconstructible without live Python references. Link duplicate attempts and their evidence to the first retained record.

1. Starting from the saved group, call `construct_preimage` with `candidate.params[i]` in descending index order, then prepare the source. A saved prepared source may replace both steps.
2. Run `execute_forward` once, restore peer views from saved descriptors and revalidate. Never call `candidate_params` or try alternative mappings. Report mismatches with observed states and preserve the original record.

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

For `NARROW`, use `dim=0`, `length=2`, `input_shape=(4, 3)` and starts 0, 1, 2 in order. The original is a view. Start 0 changes only storage capacity. Starts 1 and 2 change offsets and share one new class.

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

- Budget 1 yields no candidates, one `validation_failed` attempt and `budget_exhausted`. Budget 2 yields offset 3 and `budget_exhausted`. With only start 0 available, the search exhausts its candidates.
- A crash inspecting start 2 preserves offset 3 and the failed branch's full forward trace. A known incompatible forward step at index 1 of a longer path records only indices 0 and 1.
- Replay start 2 from a completed search directly. Restore offset 6, values and view relationships without trying starts 0 or 1.

FR-5 value checks are independent of representation change.

| Candidate compared with the original | Expected value check |
| --- | --- |
| Matching NaN positions, equal finite values and matching signed infinities | Pass |
| A displaced NaN, opposite infinity signs, or `+0.0` replacing `-0.0` | Fail |
| Equal real components containing NaNs but different imaginary components | Fail |
| A conjugate or negative view with identical resolved components | Pass, keeping the original lazy flags in the state |
| Different `requires_grad` with otherwise identical inputs | Reject the mutation even if values match |
