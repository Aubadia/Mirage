"""Public interface for representation comparisons."""

from .representation import (
    TOLERANCES,
    RepresentationOracle,
    gradient_inputs,
    tensor_leaves,
)

__all__ = ["TOLERANCES", "RepresentationOracle", "gradient_inputs", "tensor_leaves"]
