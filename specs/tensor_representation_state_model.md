# Requirement & Design

## Purpose

The component aims to evaluate whether the path matches the target path conditions. It will be used to evaluate every freshly generated path. Input a path and `PathSpec`, the components will return the evaluation outcome.

Also, it will define the related data structures.

## Functional Requirements

### FR-1 — Representation State Inspection

The component must inspect an input tensor and return a structured description of its representation state.

- The description must include the properties supported by this component.
- If a property describe the relationship between tensors, the related tensors must be identified.
- Unsupported inputs must be reported. (Supported scope: `torch.strided`)

#### Interface

The purpose of `RepresentationState` is to describe a tensor’s features.

```python
from typing import Literal

Undetermined = Literal["undetermined"]

class TensorRelationship:
    same_object: bool
    shares_storage: bool | Undetermined
    overlaps_memory: bool | Undetermined

class RepresentationState:
	# Basic metadate
	shape: tuple[int, ...]
	dtype: torch.dtype
	device: torch.device
	layout: torch.layout
	
	# Memory arrangement
	stride: tuple[int, ...]
	storage_offset: int
	storage_nbytes: int
	data_ptr_alignment: int | Undetermined # the largest number of alignment bytes
	storage_data_ptr_alignment: int | Undetermined
	is_contiguous: bool
	is_channels_last_contiguous: bool
	is_channels_last_3d_contiguous: bool
	is_pinned: bool
	
	# View and overlap
	is_view: bool
	has_internal_overlap: bool | Undetermined
	is_non_overlapping_and_dense: bool
	
	# Lazy value transformations
	is_conj: bool
  is_neg: bool
  
  # Gradient related
  requires_grad: bool
  is_leaf: bool
  grad_fn_type: str | None
	
	# Relationships
	relationships: Mapping[str, TensorRelationship] = field(
        default_factory=dict
    )
```

```python
def inspect_tensor(
    t: torch.Tensor,
    *,
    references: Mapping[str, torch.Tensor] | None = None,
) -> "RepresentationState":
    """Inspect a tensor's representation state.

    Args:
        tensor: The tensor to inspect.
        references: Optional named tensors used to inspect relationships between
                                                        `tensor` and each reference tensor. (Names identify reference
                                                        tensors in the returned state.)

    Returns:
        A RepresentationState containing the supported properties of `tensor`.
        If references are provided, it also contains the supported relationships.
        Properties that cannot be determined are marked as undetermined.

    Raises:
        ValueError: If any input tensor falls outside the component's support scope.
        TypeError: If `tensor` is not a torch.Tensor, or `references` is neither
                                                       None nor a mapping from strings to torch.Tensor objects.
    """
    ...
```

Call `inspect_tensor(t, refs)` to get `t`'s representation state `state` :

The function will check each field, fill the result in `state` , and finally return it. The Inspect methods are as follows.

(Let `r`  be one of the references.)

| **Field** | **Inspect Method** | **Others** |
| --- | --- | --- |
| `shape` | `tuple(t.shape)` | turn `t.shape` into `tuple` and save |
| `dtype`  | `t.dtype` | save the return value directly |
| `device` | `t.device` | save the return value directly |
| `layout` | `t.layout` | save the return value directly |
| `stride` | `tuple(t.stride())` | save the return value directly |
| `storage_offset` | `t.storage_offset()` | save the return value directly |
| `storage_nbytes` | `t.untyped_storage().nbytes()` | save the return value directly |
| `data_ptr_alignment` | `address & -address`  | mark as undetermined if address is 0; otherwise, save the value directly |
| `storage_data_ptr_alignment` | `t.untyped_storage().data_ptr()` | get the return value A and save the value of A&-A ( the largest power of 2 that divides A) |
| `is_contiguous` | `t.is_contiguous(memory_format=torch.contiguous_format)` | save the return value directly |
| `is_channels_last_contiguous` | `t.is_contiguous(memory_format=torch.channels_last)` | if ( t.ndim ≠ 4 ) save `False` 
else save the return value |
| `is_channels_last_3d_contiguous` | `t.is_contiguous(memory_format=torch.channels_last_3d)` | if ( t.ndim ≠ 5 ) save `False` 
else save the return value |
| `is_pinned` | `t.is_pinned` | save the return value directly |
| `is_view` | `t._is_view()` | save the return value directly |
| `has_internal_overlap` | `_inspect_internal_overlap(t)` | calculate the storage spaces of `t` by its `shape`, `stride`,  `storage_offset`  and check if there exist any overlap itself |
| `is_non_overlapping_and_dense` | `torch.ops.aten.is_non_overlapping_and_dense.default(t)` | save the return value directly |
| `is_conj` | `torch.is_conj(t)` | save the return value directly |
| `is_neg` | `torch.is_neg(t)` | save the return value directly |
| `requires_grad` | `t.requires_grad` | save the return value directly |
| `is_leaf` | `t.is_leaf`  | save the return value directly |
| `grad_fn_type` | `type(t.grad_fn).__**name__**` | save the return value directly |
| `relationships[name].same_object` | `t is r` | save the value directly |
| `relationships[name].shares_storage` | `t.untyped_storage() is r.untyped_storage()` | use `untyped_storage()`to `t` and `r` and compare the two return values |
| `relationships[name].overlaps_memory` | `_inspect_memory_overlap(t, r)` | calculate the storage spaces of `t` and `r` by their `shape`, `stride`,  `storage_offset`  and check if there exist any overlap |

### FR-2 — Transformations Definition

The component must define the transformations to support. Only the transformations defined by us can join `pathSpec` and therefore join out path.

### Interface

`transformationType` are the transformations we support for now. There will be around 40 transformations.

```python
from enum import Enum


class TransformationType(str, Enum):
    TRANSPOSE = "transpose"
    PERMUTE = "permute"
    UNSQUEEZE = "unsqueeze"
    SQUEEZE = "squeeze"
    CONJ = "conj"
    RESHAPE = "reshape"
    REAL = "real"
    IMAG = "imag"
    NARROW = "narrow"
    SELECT = "select"
    EXPAND = "expand"
    CONTIGUOUS = "contiguous"
    CLONE = "clone"

    # Other supported transformations
```

```python
from typing import Protocol, Any
import torch


class Transformation(Protocol):
    @property
    def transformation_type(self) -> TransformationType:
        """
        Get the transformation's type.
        """
        ...

    def candidate_params(self, output_tensor: torch.Tensor) -> list[dict[str, Any]]:
        """
        Get the candidate params for backward construction.
        ( For now, a predefined set of candidate parameters for backward construction
        is hard-coded for each transformation. The parameter generation strategy may
        be extended in the future.)
        """
        ...

    def construct_preimage(
        self, output_tensor: torch.Tensor, params: dict[str, Any]
    ) -> torch.Tensor:
        """
        Execute a single step of backward construction.
        """
        ...

    def apply(self, input_tensor: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        """
        Execute a single step of forward execution.
        """
        ...
```

### FR-3 — Target Path Specification

The component must allow callers to specify the path spec, which should be a collection of required transformations. All the transformations in `PathSpec` must appear in the final path.

### Interface

```python
@dataclass(frozen=True)
class PathSpec:
    transformations: tuple[TransformationType, ...]
```

## Constraints & Invariants (Optional)

- **INV-1 — Input Preservation:** The input tensor must not be modified during any process.
- **INV-2 — Path Satisfaction:** The executed path must contain all transformations specified in the `PathSpec`.

## Summary

Send the tensor we want to check into the function `inspect_tensor` , and the components will create a `RepresentationState` called s. It will be send Coverage & Deduplication part to count the coverage.

Create a `PathSpec` called target, which contains any `TransformationType` we want it to be in the path. Each `TransformationType` represent a `Transformation`.

## Architecture Overview

This is the architecture of the whole engine, and this spec focus on the part “Tensor Representation State Model”.

```mermaid
flowchart TD
    engine["original_tensor,\nexpected list size"]

    subgraph Explorer["Path Explorer"]
        target["generate target"]
        search["generate Path"]
    end

    subgraph Registry["Transformation Registry"]
        execute["execute_path"]
        backward["Backward Construction<br/>A → C"]
        prepare["Source Preparation<br/>C → C'"]
        apply["Forward Execution<br/>C' → B"]
        verify["validate B"]
    end

    subgraph StateModel["Tensor Representation State Model"]
        inspect["inspect_tensor"]
        candidates["candidate_params"]
    end

    subgraph Coverage["Coverage & Deduplication"]
        cov["count coverage"]
        deduplicate["deduplication"]
    end

    collect["collect tensors, decide whether to continue"]
    final["return tensor list"]

    engine -->|"original_tensor"| inspect
    inspect -->|"RepresentationState"| deduplicate

    target -->|"PathSpec"| search

    search -->|"exploration record"| cov
    cov -->|"feedback"| target

    search -->|"Path"| execute
    engine -->|"original_tensor"| execute

    execute --> backward
    backward -->|"get params"| candidates
    candidates -->|"params"| backward

    backward -->|"preimage_tensor"| prepare
    prepare -->|"source_tensor"| apply
    apply -->|"result_tensor"| verify

    verify -->|"validated result_tensor"| collect

    collect --> deduplicate
    deduplicate -->collect

    collect -->|"keep exploring"| target
    collect -->|"reach the size: stop exploring"| final
```

## References (Optional)

https://docs.pytorch.org/docs/2.15/pytorch-api.html

https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/variable.cpp#L672