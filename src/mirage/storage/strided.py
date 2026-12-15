"""Factor physical buffers into reusable byte strings and exact view coordinates."""

from __future__ import annotations

import math
from typing import Any

# Sparse views can be hundreds of MB long even for a few thousand values.
# Try the compact representation only for substantial, bounded allocations.
_MIN_BYTES = 8192
_MAX_BYTES = 1 << 30
_VIEW_ERRORS = (ImportError, TypeError, ValueError, OverflowError)


def disjoint_cells(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Prove disjoint element locations, conservatively rejecting overlap."""
    extent = 1
    for step, count in sorted(zip(strides, shape, strict=True)):
        if count > 1:
            if step < extent:
                return False
            extent += (count - 1) * step
    return True


def _cells(buf: memoryview | bytearray, desc: Any, width: int) -> Any:
    import numpy as np

    # Void scalars copy exact bits, even for lazy views, bfloat16, signed zero
    # and signaling NaNs. No numerical operation or tensor.numpy() is involved.
    return np.ndarray(
        desc.shape,
        dtype=f"V{width}",
        buffer=buf,
        offset=desc.offset * width,
        strides=tuple(s * width for s in desc.stride),
    )


def factor(raw: memoryview, desc: Any, width: int) -> bytes | None:
    """Return the occupied bytes in logical index order iff all holes are zero."""
    if not _MIN_BYTES <= len(raw) <= _MAX_BYTES or not math.prod(desc.shape):
        return None
    if not disjoint_cells(desc.shape, desc.stride):
        return None
    try:
        import numpy as np

        cells = _cells(raw, desc, width)
    except _VIEW_ERRORS:
        return None
    if cells.flags.c_contiguous and cells.nbytes == len(raw):
        return None
    dense = cells.tobytes()
    # Each selected byte occurs exactly once by the non-overlap proof. Equal
    # counts imply that every byte outside the view (including a tail) is zero.
    if len(dense) != len(raw) and np.count_nonzero(
        np.frombuffer(raw, np.uint8)
    ) != np.count_nonzero(np.frombuffer(dense, np.uint8)):
        return None
    return dense


def expand(data: bytes, nbytes: int, desc: Any, width: int) -> bytearray:
    """Restore a zero-padded backing allocation before binding any sibling views."""
    import numpy as np

    if (
        type(nbytes) is not int
        or not _MIN_BYTES <= nbytes <= _MAX_BYTES
        or not 0 < len(data) == math.prod(desc.shape) * width <= nbytes
        or not disjoint_cells(desc.shape, desc.stride)
    ):
        raise ValueError("invalid packed tensor allocation")
    raw = bytearray(nbytes)
    cells = _cells(raw, desc, width)
    cells[...] = np.frombuffer(data, dtype=cells.dtype).reshape(desc.shape)
    return raw
