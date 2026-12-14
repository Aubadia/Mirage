"""Classify observed infrastructure exceptions without inferring a CO verdict."""

from __future__ import annotations


class InfrastructureError(RuntimeError):
    """A resource failure or delayed device error requires a fresh worker."""


def memory_error(error: BaseException | str | None) -> bool:
    """Recognize an allocator failure even when Centaur has converted it to text."""
    if error is None:
        return False
    if isinstance(error, MemoryError):
        return True
    message = (type(error).__name__ + " " + str(error)).lower()
    return any(
        text in message
        for text in (
            "out of memory",
            "memoryerror",
            "can't allocate memory",
            "cannot allocate memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
        )
    )


def infrastructure(error: BaseException | str | None) -> bool:
    """Recognize process-fatal execution errors, including delayed CUDA failures."""
    if isinstance(error, InfrastructureError) or memory_error(error):
        return True
    message = str(error).lower()
    return "cuda error:" in message or "cuda runtime error" in message
