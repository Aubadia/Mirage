"""Read-only tensor inspection and exact alias proofs (State Model FR-1)."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Hashable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TypeVar

import torch

from mirage.contracts import (
    RepresentationState,
    TensorRelationship,
    Undetermined,
    representation_key,
)
from mirage.errors import infrastructure
from mirage.mutation.policy import policy
from mirage.storage.wire import cpu_byte_view

K = TypeVar("K", bound=Hashable)
UNKNOWN: Undetermined = "undetermined"


def positions(
    shape: Sequence[int], stride: Sequence[int], offset: int
) -> Iterator[int]:
    """Yield element positions in logical row-major order without touching storage."""
    for idx in itertools.product(*(range(n) for n in shape)):
        yield offset + sum(i * s for i, s in zip(idx, stride, strict=True))


def offsets(t: torch.Tensor) -> Iterator[int]:
    return positions(t.shape, t.stride(), int(t.storage_offset()))


def _alignment(address: int) -> int | Undetermined:
    return address & -address if address else UNKNOWN


def _internal(t: torch.Tensor) -> bool | Undetermined:
    if t.numel() < 2:
        return False
    axes = sorted(
        (step, n) for step, n in zip(t.stride(), t.shape, strict=True) if n > 1
    )
    if axes[0][0] == 0:
        return True
    # A new slab lying past the span of every lower-stride axis cannot collide.
    span = 0
    for step, n in axes:
        if step <= span:
            break
        span += (n - 1) * step
    else:
        return False
    if t.numel() > policy().inspection_limit:
        return UNKNOWN
    return len(set(offsets(t))) < t.numel()


def shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Compare actual StorageImpl identity, never just data pointers."""
    if a.device != b.device:
        return False
    left, right = a.untyped_storage(), b.untyped_storage()
    return left is right or left._cdata == right._cdata


def _range(t: torch.Tensor, base: int) -> tuple[int, int]:
    start = base + t.element_size() * int(t.storage_offset())
    end = start + t.element_size() * (
        1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
    )
    return start, end


def overlaps(a: torch.Tensor, b: torch.Tensor) -> bool | Undetermined:
    """Decide byte overlap, including views with different element sizes."""
    if a.device != b.device or not a.numel() or not b.numel():
        return False
    if a is b:
        return True
    if shares_storage(a, b):
        left = right = 0
    else:
        left, right = a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()
        if not left or not right:
            return UNKNOWN
    lo, hi = _range(a, left)
    start, stop = _range(b, right)
    if hi <= start or stop <= lo:
        return False
    if lo == start:
        return True
    dense = torch.ops.aten.is_non_overlapping_and_dense.default
    if dense(a) and dense(b):
        return True
    if max(a.numel(), b.numel()) > policy().inspection_limit:
        return UNKNOWN
    if a.element_size() == b.element_size() and (left - right) % a.element_size() == 0:
        points = {left // a.element_size() + i for i in offsets(a)}
        return any(right // b.element_size() + i in points for i in offsets(b))
    # Map each byte of the narrower tensor to intersecting wider cells.
    if a.element_size() < b.element_size():
        a, b = b, a
        left, right = right, left
    cells = set(offsets(a))
    width = a.element_size()
    for i in offsets(b):
        address = right + i * b.element_size() - left
        if (
            address // width in cells
            or (address + b.element_size() - 1) // width in cells
        ):
            return True
    return False


def relationship(t: torch.Tensor, other: torch.Tensor) -> TensorRelationship:
    return TensorRelationship(t is other, shares_storage(t, other), overlaps(t, other))


def inspect_tensor(
    t: torch.Tensor, *, references: Mapping[str, torch.Tensor] | None = None
) -> RepresentationState:
    """Take an immutable snapshot without resolving lazy bits or changing the graph.

    Raise TypeError for malformed inputs and ValueError for unsupported metadata.
    """
    if not isinstance(t, torch.Tensor) or (
        references is not None and not isinstance(references, Mapping)
    ):
        raise TypeError("inspect_tensor expects a tensor and a named mapping")
    refs = references if references is not None else {}
    if not all(
        isinstance(k, str) and isinstance(r, torch.Tensor) for k, r in refs.items()
    ):
        raise TypeError("references must be named tensors")
    if any(x.layout != torch.strided or x.is_nested for x in (t, *refs.values())):
        raise ValueError("only ordinary strided tensors are supported")
    try:
        storage = t.untyped_storage()
        return RepresentationState(
            shape=tuple(t.shape),
            dtype=t.dtype,
            device=t.device,
            layout=t.layout,
            stride=tuple(t.stride()),
            storage_offset=int(t.storage_offset()),
            storage_nbytes=storage.nbytes(),
            data_ptr_alignment=_alignment(t.data_ptr()),
            storage_data_ptr_alignment=_alignment(storage.data_ptr()),
            is_contiguous=t.is_contiguous(memory_format=torch.contiguous_format),
            is_channels_last_contiguous=t.ndim == 4
            and t.is_contiguous(memory_format=torch.channels_last),
            is_channels_last_3d_contiguous=t.ndim == 5
            and t.is_contiguous(memory_format=torch.channels_last_3d),
            is_pinned=t.is_pinned(),
            is_view=t._is_view(),
            has_internal_overlap=_internal(t),
            is_non_overlapping_and_dense=bool(
                torch.ops.aten.is_non_overlapping_and_dense.default(t)
            ),
            is_conj=t.is_conj(),
            is_neg=t.is_neg(),
            requires_grad=t.requires_grad,
            is_leaf=t.is_leaf,
            grad_fn_type=None if t.grad_fn is None else type(t.grad_fn).__name__,
            relationships=MappingProxyType(
                {k: relationship(t, r) for k, r in refs.items()}
            ),
        )
    except (RuntimeError, AttributeError) as exc:
        if infrastructure(exc):
            raise
        raise ValueError("required tensor metadata unavailable") from exc


def same_partition[K: Hashable](
    original: Mapping[K, torch.Tensor], candidate: Mapping[K, torch.Tensor]
) -> bool:
    """Prove that the slot-to-byte equivalence relation is preserved in both directions.

    A storage group with only one distinct object may change internal overlap.
    Unproven relations never establish equivalence.
    """
    if original.keys() != candidate.keys():
        return False
    groups: dict[int, list[K]] = {}
    for k, a in original.items():
        b = candidate[k]
        if (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device):
            return False
        groups.setdefault(a.untyped_storage()._cdata, []).append(k)
    for i, j in itertools.combinations(original, 2):
        before = relationship(original[i], original[j])
        if before.overlaps_memory == UNKNOWN or before != relationship(
            candidate[i], candidate[j]
        ):
            return False
    for keys in groups.values():
        unique = list({id(original[k]): k for k in keys}.values())
        if len(unique) < 2:
            continue
        if len({original[k].dtype for k in unique}) != 1:
            return False
        # For a common dtype a bijection of element cells proves the byte bijection.
        if (
            all(original[k].stride() == candidate[k].stride() for k in unique)
            and len(
                {
                    original[k].storage_offset() - candidate[k].storage_offset()
                    for k in unique
                }
            )
            == 1
        ):
            continue
        if sum(original[k].numel() for k in unique) > policy().inspection_limit:
            return False
        forward: dict[int, int] = {}
        reverse: dict[int, int] = {}
        for k in unique:
            for old, new in zip(
                offsets(original[k]), offsets(candidate[k]), strict=True
            ):
                if (
                    forward.setdefault(old, new) != new
                    or reverse.setdefault(new, old) != old
                ):
                    return False
    return True


def replay_signature(state: RepresentationState) -> tuple:
    """Include reproducible input facts beyond novelty, independent of allocator addresses."""
    return (
        representation_key(state),
        state.requires_grad,
        tuple(sorted(state.relationships.items())),
        state.storage_nbytes,
    )


def logical_digest(t: torch.Tensor) -> str:
    """Hash logical entries, ignoring padding, storage offset, layout and lazy flags."""
    x = t.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
    # A zero- or one-element view can be contiguous with a non-unit stride.
    # Viewing its bytes still requires unit stride on the final dimension.
    if x.stride(-1) != 1:
        x = x.clone(memory_format=torch.contiguous_format)
    raw = x.view(torch.uint8).cpu()
    h = hashlib.sha256(str((tuple(t.shape), str(t.dtype), str(t.device))).encode())
    h.update(cpu_byte_view(raw))
    return h.hexdigest()


_BITS = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
    torch.complex64: torch.int64,
}


def exact_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Mutation equality is exact, including signed zeros and individual NaN components."""
    if (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device):
        return False
    if a is b:
        return True
    x, y = a, b
    bits = _BITS.get(x.dtype)
    # A mismatching corner rejects many large broadcast/repeat inverses
    # without materializing either input. A match never establishes equality.
    # Keep scalar reads off accelerators. Complex CPU negation can resolve
    # signed zeros differently in scalar and vector kernels, so resolve such
    # views at full size before selecting the corner.
    if (
        x.device.type == "cpu"
        and (bits is not None or x.dtype == torch.complex128)
        and x.numel() >= 65_536
    ):
        if x.is_complex():
            if x.is_neg():
                x = x.detach().resolve_conj().resolve_neg()
            if y.is_neg():
                y = y.detach().resolve_conj().resolve_neg()
        last = (-1,) * x.ndim
        if not exact_equal(x.detach()[last], y.detach()[last]):
            return False
    x, y = (t.detach().resolve_conj().resolve_neg() for t in (x, y))
    # A same-width bit view handles arbitrary strides without materializing
    # masks. A negative result still needs componentwise NaN and zero checks.
    if bits is not None and torch.equal(x.view(bits), y.view(bits)):
        return True
    if x.dtype == torch.complex128 and torch.equal(
        torch.view_as_real(x).view(torch.int64),
        torch.view_as_real(y).view(torch.int64),
    ):
        return True
    if x.is_complex():
        return exact_equal(x.real, y.real) and exact_equal(x.imag, y.imag)
    if not x.is_floating_point():
        return torch.equal(x, y)
    if x.element_size() == 1:
        x, y = x.float(), y.float()
    same = (x == y) | (x.isnan() & y.isnan())
    bad_zero = (x == 0) & (x.signbit() != y.signbit())
    return bool((same & ~bad_zero).all().item())
