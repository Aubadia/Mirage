# Requirement & Design

## Purpose

The component aims to construct a tensor with the same logical values but a different representation, and the transformations are based on the input path.

## Functional Requirements

### FR-1 — Execute Path

```python
def execute_path(
    original_tensor: torch.Tensor,
    path: Path
) -> torch.Tensor:
    """
    Construct a tensor with the same logical values
    but a different representation from the original tensor.
    It will call `backward_construct`, `prepare_source`, `execute_forward`

    Args:
        original_tensor: The original tensor (A).
        path: The ordered sequence of transformations.

    Returns:
        The validated result tensor (B).

    Raises:
        ValueError: If no valid result tensor can be constructed
                    using the supported construction strategies.
        TypeError: If any argument has an unsupported type.
    """
    ...
```

### FR-2 — Backward Construction

Construct a preimage tensor by traversing the given path in reverse order.

Input `origin_tensor` , parameters the path needs, and `path` . Return `preimage_tensor`.

#### Interface

```python
from typing import Any

type PathParams = tuple[dict[str, Any], ...]

def backward_construct(
    original_tensor: torch.Tensor,
    path: Path
) -> tuple[torch.Tensor, PathParams]:
    """
    Construct a preimage tensor by traversing the given
    path in reverse order.

    Args:
        original_tensor: The original tensor (A).
        path: The ordered sequence of transformations.

    Returns:
        A tuple containing:
        - The constructed preimage tensor (C).
        - The selected transformation parameters, ordered
          according to the forward path.

    Raises:
        ValueError: If no valid preimage can be constructed
                    using the supported candidate parameters.
        TypeError: If any argument has an unsupported type.
    """
    ...
```

### FR-3 — Source Preparation

Adjust the representation of a preimage tensor to construct a source tensor on which the path is applicable and can produce a different representation.

 ( For now, we use `continuous()` only. )

Input `preimage_tensor` . Return `soure_tensor`.

#### Interface

```python
def prepare_source(
    preimage_tensor: torch.Tensor
) -> torch.Tensor:
    """
    Apply continuous() to `preimage_tensor`.

    Args:
        preimage_tensor: The preimage tensor (C).

    Returns:
        The prepared source tensor (C').

    Raises:
        TypeError: If the input is not a torch.Tensor.
    """
    ...
```

### FR-4 — Forward Execution

Execute the path on a source tensor to obtain the result tensor.

#### Interface

```python
def execute_forward(
    source_tensor: torch.Tensor,
    path: Path,
    params: PathParams
) -> torch.Tensor:
    """
    Execute the given path on the source tensor
    using the corresponding transformation parameters.

    Args:
        source_tensor: The prepared source tensor (C').
        path: The ordered sequence of transformations.
        params: The transformation parameters determined during backward construction.

    Returns:
        The result tensor (B).

    Raises:
        ValueError: If the path or its parameters are invalid or not applicable.
        TypeError: If any argument has an unsupported type.
    """
    ...
```

### FR-5 — Validate The Result Tensor

Check if the result tensor is logically equal to the original one but in a different representation state. 

Input `result_tensor` and `original_tensor`. Return outcome.

#### Interface

```python
def validate_result(
    original_tensor: torch.Tensor,
    result_tensor: torch.Tensor
) -> bool:
    """
    Validate the result tensor.
    Args:
        original_tensor: The original tensor (A).
        result_tensor: The resulting tensor (B).

    Returns:
        True if:
            1. Both tensors have the same shape, dtype, device, and logical element
		           values.
            2. Both tensors have different representations.
        False otherwise.

    Raises:
        TypeError: If any argument is not a torch.Tensor.
    """
    ...
```

### Note: Transformations Table

every `dict` that `candidate_params()` return should include Forward Params and Backward Params, `construct_preimage()` and `apply()` will get the params they need themselves.

The tensors that doesn’t match the reauire of the transformation should be rejected.

| # | TransformationType | Forward API | Forward Params | Backward Construction | Backward Params |
| --- | --- | --- | --- | --- | --- |
| 1 | `CLONE` | `torch.clone(C)` | `memory_format` | Use A as C. | — |
| 2 | `CONTIGUOUS` | `C.contiguous()` | `memory_format` | Use A As C. | `memory_format` |
| 3 | `VIEW` | `C.view(*shape)` | `shape` | `A.reshape(input_shape)` | `input_shape` |
| 4 | `VIEW_AS` | `C.view_as(other)` | `other` | `A.reshape(input_shape)` | `input_shape` |
| 5 | `RESHAPE` | `torch.reshape(C, shape)` | `shape` | `A.reshape(input_shape)` | `input_shape` |
| 6 | `RESHAPE_AS` | `C.reshape_as(other)` | `other` | `A.reshape(input_shape)` | `input_shape` |
| 7 | `FLATTEN` | `torch.flatten(C, start_dim, end_dim)` | `start_dim`, `end_dim` | `torch.unflatten(A, start_dim, sizes)` | `start_dim`, `end_dim`, `sizes` |
| 8 | `RAVEL` | `torch.ravel(C)` | — | `A.reshape(input_shape)` | `input_shape` |
| 9 | `UNFLATTEN` | `torch.unflatten(C, dim, sizes)` | `dim`, `sizes` | `torch.flatten(A, dim, dim + len(sizes) - 1)` | `dim`, `sizes` |
| 10 | `SQUEEZE` | `torch.squeeze(C, dim)`  | (`dim`) | `torch.unsqueeze(A, dim)` | `dim` or `dims` |
| 11 | `UNSQUEEZE` | `torch.unsqueeze(C, dim)` | `dim` | `torch.squeeze(A, dim)` 
demand the length of `dim` to be 1 | `dim` |
| 12 | `TRANSPOSE` | `torch.transpose(C, dim0, dim1)` | `dim0`, `dim1` | `torch.transpose(A, dim0, dim1)` | `dim0`, `dim1` |
| 13 | `T` | `torch.t(C)` | — | `torch.t(A)` | — |
| 14 | `PERMUTE` | `torch.permute(C, dims)` | `dims` | `torch.permute(A, inverse_dims)` | `inverse_dims` 
count from `dim` |
| 15 | `MOVEDIM` | `torch.movedim(C, source, destination)` | `source`, `destination` | `torch.movedim(A, destination, source)` | `source`, `destination` |
| 16 | `MOVEAXIS` | `torch.moveaxis(C, source, destination)` | `source`, `destination` | `torch.moveaxis(A, destination, source)` | `source`, `destination` |
| 17 | `SWAPAXES` | `torch.swapaxes(C, axis0, axis1)` | `axis0`, `axis1` | `torch.swapaxes(A, axis0, axis1)` | `axis0`, `axis1` |
| 18 | `SWAPDIMS` | `torch.swapdims(C, dim0, dim1)` | `dim0`, `dim1` | `torch.swapdims(A, dim0, dim1)` | `dim0`, `dim1` |
| 19 | `EXPAND` | `C.expand(*sizes)` | `sizes` | Compress dimensions with identical values to size 1. | `input_shape` |
| 20 | `EXPAND_AS` | `C.expand_as(other)` | `other` | same as `EXPAND` | `input_shape` |
| 21 | `BROADCAST_TO` | `torch.broadcast_to(C, shape)` | `shape` | same as `EXPAND` | `input_shape` |
| 22 | `AS_STRIDED` | `torch.as_strided(C, size, stride, storage_offset)` | `size`, `stride`, `storage_offset` | Create a 1D tensor and fill it with the values of A based on the given stride and storage offset. | `size`, `stride`, `storage_offset`, `fill_value` |
| 23 | `NARROW` | `torch.narrow(C, dim, start, length)` | `dim`, `start`, `length` | Create a larger tensor and place A in the region starting at `start` with the given `length` along `dim`. Fill the remaining positions with zeros. | `dim`, `start`, `length`, `fill_value` |
| 24 | `SELECT` | `torch.select(C, dim, index)` | `dim`, `index` | Insert a new dimension at `dim` with a size of at least `index + 1`. Place A at the specified `index` and fill the remaining positions with zeros. | `dim`, `index`, `fill_value` |
| 25 | `DIAGONAL` | `torch.diagonal(C, offset, dim1, dim2)` | `offset`, `dim1`, `dim2` | `torch.diag_embed(A, offset, dim1, dim2)` | `offset`, `dim1`, `dim2` |
| 26 | `UNFOLD` | `C.unfold(dimension, size, step)` | `dimension`, `size`, `step` | Place each sliding window of A back into its corresponding position based on `size` and `step` . | `dimension`, `size`, `step`, `fill_value` |
| 27 | `REPEAT` | `C.repeat(*repeats)` | `repeats` | Extract the first block of A based on `repeat` . | `repeats` |
| 28 | `REPEAT_INTERLEAVE` | `torch.repeat_interleave(C, repeats, dim)` | `repeats`, `dim` | Take one element from each repeated group based on `repeats` and `dim`. | `repeats`, `dim` |
| 29 | `TILE` | `torch.tile(C, dims)` | `dims` | same as `REPEAT` | `dims` |
| 30 | `FLIP` | `torch.flip(C, dims)` | `dims` | `torch.flip(A, dims)` | `dims` |
| 31 | `ROLL` | `torch.roll(C, shifts, dims)` | `shifts`, `dims` | `torch.roll(A, -shifts, dims)` | `shifts`, `dims` |
| 32 | `CONJ` | `torch.conj(C)` | — | `torch.conj(A)` | — |
| 33 | `CONJ_PHYSICAL` | `torch.conj_physical(C)` | — | `torch.conj_physical(A)` | — |
| 34 | `RESOLVE_CONJ` | `torch.resolve_conj(C)` | — | Apply `conj_physical()` followed by `conj()` to create a tensor with the same logical values as A but with the conjugate bit set to True. | — |
| 35 | `RESOLVE_NEG` | `torch.resolve_neg(C)` | — | Create a tensor with the same logical values as A but with the negative bit set to True. | — |
| 36 | `REAL` | `torch.real(C)` | — | `torch.complex(A, zeros_like(A))` | — |
| 37 | `IMAG` | `torch.imag(C)` | — | `torch.complex(zeros_like(A), A)` | — |
| 38 | `VIEW_AS_REAL` | `torch.view_as_real(C)` | — | `torch.complex(A[..., 0], A[..., 1])` 
demand the last `dim` of A should be 2 | — |
| 39 | `VIEW_AS_COMPLEX` | `torch.view_as_complex(C)` | — | `torch.view_as_real(torch.resolve_conj(A))` | — |
| 40 | `PIN_MEMORY` | `C.pin_memory()` | — | Use A as C. | — |

## Constraints & Invariants (Optional)

- **INV-1 — Input Preservation:** The input tensor and path must not be modified during any process.
- **INV-2 — Value Preservation:** The resulting tensor B must logically equal to the original tensor A.
- **INV-3 — Representation Difference:** The resulting tensor B must have a different representation from the original tensor A.
- **INV-4 — Parameter Consistency**: Forward execution must use the corresponding transformation parameters determined during backward construction.

## Summary

Call `execute_path()`:

1. **Backward Construction (A → C):** Construct a preimage tensor C by traversing the given path in reverse order.
2. **Source Preparation (C → C'):** Adjust the representation of C to construct a source tensor C' on which the path is applicable and can produce a different representation.
3. **Forward Execution (C' → B):** Execute the path on C' to obtain the resulting tensor B.
4. **Verify Result Tensor (B**): Check if tensor B is logically equal to A but in a different representation state. 

## Architecture Overview

This is the architecture of the whole engine, and this spec focus on the part “Transformation Registry”.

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

## End-to-End Example

```python
function execute_path(original_tensor, path):

    # Backward Construction (A → C)
    preimage_tensor, params = backward_construct( original_tensor, path )

    # Source Preparation (C → C')
    source_tensor = prepare_source(preimage_tensor)

    # Forward Execution (C' → B)
    result_tensor = execute_forward( source_tensor, path, params )

    # Result Validation
    if validate_result(original_tensor, result_tensor):
        return result_tensor

    raise ValueError("Failed to construct a valid tensor.")
```