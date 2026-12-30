# Tensor Representation State Model

This model defines tensor states, relationships to named inputs and ordered transformation paths. The [Registry](transformation_registry.md) implements transformations. [Coverage](coverage_and_deduplication.md) defines representation identity.

## Requirements

### FR-1 — Representation state inspection

Snapshot a `torch.strided` tensor without changing values, storage, view flags, gradient history or aliases. Preserve every name, including repeated references.

```python
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch

Undetermined = Literal["undetermined"]


@dataclass(frozen=True)
class TensorRelationship:
    """Pairwise facts about the inspected tensor and one named reference."""

    same_object: bool
    shares_storage: bool | Undetermined
    overlaps_memory: bool | Undetermined


@dataclass(frozen=True)
class RepresentationState:
    """Snapshot for one tensor. Strides and storage_offset use element units."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    layout: torch.layout
    stride: tuple[int, ...]
    storage_offset: int
    storage_nbytes: int
    data_ptr_alignment: int | Undetermined
    storage_data_ptr_alignment: int | Undetermined
    is_contiguous: bool
    is_channels_last_contiguous: bool
    is_channels_last_3d_contiguous: bool
    is_pinned: bool
    is_view: bool
    has_internal_overlap: bool | Undetermined
    is_non_overlapping_and_dense: bool
    is_conj: bool
    is_neg: bool
    requires_grad: bool
    is_leaf: bool
    grad_fn_type: str | None
    relationships: Mapping[str, TensorRelationship] = field(default_factory=dict)


def inspect_tensor(
    t: torch.Tensor,
    *,
    references: Mapping[str, torch.Tensor] | None = None,
) -> RepresentationState:
    """Inspect t and compare it to each reference without mutating any input.

    Return a state with a read-only snapshot of the relationships. An absent
    references argument yields an empty mapping. Use "undetermined" only
    where the field type permits it.

    Raise TypeError for a non-tensor or ill-typed references mapping.
    Raise ValueError for unsupported layouts or unavailable required metadata.
    """
    ...
```

The engine inspects the original group. The Registry inspects and returns final candidate states at validation. Later changes to tensors or reference maps must leave snapshots intact.

### FR-2 — Transformation vocabulary

The 40 types map one-to-one to the [Registry transformation table](transformation_registry.md#transformation-table). Applicability depends on the current tensor and parameters. The Registry owns `candidate_params`, `construct_preimage` and `apply`.

```python
class TransformationType(str, Enum):
    """Stable names for paths, coverage and replay."""

    CLONE = "clone"
    CONTIGUOUS = "contiguous"
    VIEW = "view"
    VIEW_AS = "view_as"
    RESHAPE = "reshape"
    RESHAPE_AS = "reshape_as"
    FLATTEN = "flatten"
    RAVEL = "ravel"
    UNFLATTEN = "unflatten"
    SQUEEZE = "squeeze"
    UNSQUEEZE = "unsqueeze"
    TRANSPOSE = "transpose"
    T = "t"
    PERMUTE = "permute"
    MOVEDIM = "movedim"
    MOVEAXIS = "moveaxis"
    SWAPAXES = "swapaxes"
    SWAPDIMS = "swapdims"
    EXPAND = "expand"
    EXPAND_AS = "expand_as"
    BROADCAST_TO = "broadcast_to"
    AS_STRIDED = "as_strided"
    NARROW = "narrow"
    SELECT = "select"
    DIAGONAL = "diagonal"
    UNFOLD = "unfold"
    REPEAT = "repeat"
    REPEAT_INTERLEAVE = "repeat_interleave"
    TILE = "tile"
    FLIP = "flip"
    ROLL = "roll"
    CONJ = "conj"
    CONJ_PHYSICAL = "conj_physical"
    RESOLVE_CONJ = "resolve_conj"
    RESOLVE_NEG = "resolve_neg"
    REAL = "real"
    IMAG = "imag"
    VIEW_AS_REAL = "view_as_real"
    VIEW_AS_COMPLEX = "view_as_complex"
    PIN_MEMORY = "pin_memory"
```

### FR-3 — Target path specification

```python
@dataclass(frozen=True)
class PathSpec:
    """Exact unordered set of distinct transformations required in a path.

    Store a canonical tuple sorted by enum value. Reject an empty set,
    duplicates or more than five entries with ValueError. Reject non-enum
    entries with TypeError. The explorer checks input-specific limits.
    """

    transformations: tuple[TransformationType, ...]


Path = tuple[TransformationType, ...]
"""Nonempty forward order. Zero-based indices refer to this order in every phase."""
```

A path contains each target type exactly once and no others. Order distinguishes paths. Parameters belong to execution evidence. For `{NARROW, TRANSPOSE}`, only the two orderings qualify. Singletons, repetitions and an extra `CLONE` fail. The [Explorer](path_explorer.md) checks vocabulary and effective length before issue.

## Design

### Inspecting fields (FR-1)

Use `inspect_tensor(t, references=refs)`. Record Boolean values and retain all autograd metadata, including fields outside the [representation key](coverage_and_deduplication.md#fr-2--representation-deduplication).

| Field | Observation |
| --- | --- |
| `shape`, `stride` | `tuple(t.shape)`, `tuple(t.stride())` |
| `dtype`, `device`, `layout` | Corresponding tensor attributes |
| `storage_offset`, `storage_nbytes` | `t.storage_offset()`, `t.untyped_storage().nbytes()` |
| `data_ptr_alignment`, `storage_data_ptr_alignment` | Use `t.data_ptr()` and `t.untyped_storage().data_ptr()` respectively. For either address `a`, return `a & -a` for a known nonzero address, otherwise `"undetermined"`. |
| `is_contiguous` | `t.is_contiguous(memory_format=torch.contiguous_format)` |
| `is_channels_last_contiguous` | `t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last)` |
| `is_channels_last_3d_contiguous` | `t.ndim == 5 and t.is_contiguous(memory_format=torch.channels_last_3d)` |
| `is_pinned`, `is_view` | `t.is_pinned()`, `t._is_view()` |
| `has_internal_overlap` | Whether two different logical indices address a common byte, as defined below |
| `is_non_overlapping_and_dense` | `torch.ops.aten.is_non_overlapping_and_dense.default(t)` |
| `is_conj`, `is_neg` | `torch.is_conj(t)`, `torch.is_neg(t)` |
| `requires_grad`, `is_leaf` | `t.requires_grad`, `t.is_leaf` |
| `grad_fn_type` | `None if t.grad_fn is None else type(t.grad_fn).__name__` |

### Storage and overlap (FR-1)

For each tensor `t`, logical index `i` and intra-element byte `b`, the byte offset from its storage base is

$$
q_t(i,b) = \operatorname{element\_size}(t)
\left(o_t + \sum_d i_d\,s_{t,d}\right) + b,\qquad
0 \le b < \operatorname{element\_size}(t).
$$

Here $o_t$ is the storage offset and $s_t$ the stride vector. Within one device address space, compare offsets for a shared base and known byte addresses otherwise. Keep absolute addresses local to inspection.

| Relationship | Decision |
| --- | --- |
| `same_object` | `t is r` |
| `shares_storage` | Identity of the underlying untyped storage on the same device. A common Python storage object is sufficient evidence. Pointer equality alone is insufficient, especially for empty tensors. |
| `overlaps_memory` | Nonempty intersection of addressed byte sets. Empty tensors address no bytes. Two disjoint slices can share storage. |

Use fast proofs such as disjoint byte ranges or a repeated zero-stride dimension on a nonempty tensor. Intersecting bounds alone cannot prove overlap. Otherwise compare addressed bytes exactly within resource limits. Record inconclusive checks as `"undetermined"` and flag unsupported metadata. Record unproven required relations. The engine excludes such groups from mutation.

### Preserving relationships (FR-1)

Keep slot names stable. Preserve pairwise object identity, storage sharing and byte overlap. For multiple distinct objects sharing storage, also preserve the **partition of logical positions by byte address**.

Visit slots in name order, indices in row-major order, then bytes within elements. Number addresses on first encounter and reuse each number on later visits. Require identical sequences before and after reconstruction. Equivalently, stream both address mappings and reject any split or merge.

Bind repeated references to one replacement. A single distinct object may gain or lose internal overlap. Record the change and check API preconditions before comparison. Reconstruct only groups of one dtype and device. Inspection still detects cross-dtype overlap.

## Invariants and acceptance examples

- **INV-1 (FR-1).** All inspection is read-only. A tensor and all its references keep their original values, representation, alias relationships and gradient state.
- **INV-2 (FR-2, FR-3).** Every issued path is an exact permutation of its target. A different ordering has its own identity.

```python
x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
col = x[:, 1]
state = inspect_tensor(x, references={"again": x, "col": col})
assert state.relationships["again"] == TensorRelationship(True, True, True)
assert state.relationships["col"] == TensorRelationship(False, True, True)
assert state.stride == (3, 1)
assert state.grad_fn_type is None

b = x.t().contiguous().t()
new_col = b[:, 1]
assert b.stride() == (1, 2)
assert torch.equal(col, new_col)
```

Column offsets change from `(1, 4)` to `(2, 3)` while aliasing primary indices `(0, 1)` and `(1, 1)`. For all ones, `b[:, 0]` preserves values and all three pairwise flags but fails the partition check.

Also test `x[:, 0]` and `x[:, 1]` (shared storage without overlap), scalars (one element), empty slices (no overlap) and `x.view(torch.uint8)`. Float32 offset 1 overlaps byte offset 4. Inspect this pair but exclude it from joint reconstruction.
