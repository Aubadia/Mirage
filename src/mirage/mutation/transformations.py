"""The 40 operation-specific inverse and forward rules from Registry FR-2/4."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from mirage.contracts import Params
from mirage.contracts import TransformationType as T
from mirage.mutation.groups import Inapplicable, ResourceLimit
from mirage.mutation.policy import policy
from mirage.mutation.state import exact_equal
from mirage.storage.strided import disjoint_cells

Shape = tuple[int, ...]
_RESHAPES = {T.VIEW, T.VIEW_AS, T.RESHAPE, T.RESHAPE_AS, T.RAVEL}
_SWAP = {T.TRANSPOSE, T.SWAPAXES, T.SWAPDIMS}
_EXPAND = {T.EXPAND, T.BROADCAST_TO, T.EXPAND_AS}
_REPEAT = {T.REPEAT, T.REPEAT_INTERLEAVE, T.TILE}
_REAL_DTYPES = {torch.float16, torch.float32, torch.float64}


def _check_size(n: int) -> None:
    if n > policy().preimage_limit:
        raise ResourceLimit("preimage allocation limit exceeded")


def _replace(shape: Shape, i: int, n: int) -> Shape:
    return (*shape[:i], n, *shape[i + 1 :])


def _factors(n: int) -> Iterator[tuple[int, int]]:
    if n == 0:
        yield (1, 0)
        return
    for v in range(1, math.isqrt(n) + 1):
        if n % v == 0:
            yield v, n // v
            if v * v != n:
                yield n // v, v


def _strides(shape: Shape) -> Shape:
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


def _choices(kind: T, y: torch.Tensor) -> Iterator[dict[str, Any]]:
    cfg = policy()
    shape = tuple(y.shape)
    rank = len(shape)
    dims = (
        tuple(reversed(range(rank))) if cfg.reverse_dimensions else tuple(range(rank))
    )
    insert = (
        tuple(reversed(range(rank + 1)))
        if cfg.reverse_dimensions
        else tuple(range(rank + 1))
    )
    if kind in (T.CLONE, T.CONTIGUOUS):
        if kind == T.CLONE:
            yield {"memory_format": "preserve_format"}
        yield {"memory_format": "contiguous_format"}
        if rank in (4, 5):
            yield {
                "memory_format": "channels_last" if rank == 4 else "channels_last_3d"
            }
    elif kind in _RESHAPES:
        if kind == T.RAVEL and rank != 1:
            return
        for source in ((y.numel(),), shape[::-1], shape, *((1, *shape), (*shape, 1))):
            yield {"input_shape": source, "shape": shape}
        for pair in _factors(y.numel()):
            yield {"input_shape": pair, "shape": shape}
    elif kind == T.FLATTEN:
        for d in dims:
            for sizes in _factors(shape[d]):
                yield {"start_dim": d, "end_dim": d + 1, "sizes": sizes}
    elif kind == T.UNFLATTEN:
        for d in dims:
            for end in range(d + 2, rank + 1):
                yield {"dim": d, "sizes": shape[d:end]}
    elif kind == T.SQUEEZE:
        for d in insert:
            yield {"dim": d}
    elif kind == T.UNSQUEEZE:
        for d in dims:
            if shape[d] == 1:
                yield {"dim": d}
    elif kind in _SWAP:
        for i, j in itertools.combinations(dims, 2):
            yield {"dim0": i, "dim1": j}
    elif kind == T.T:
        if rank <= 2:
            yield {}
    elif kind == T.PERMUTE:
        for order in itertools.chain((dims[::-1],), itertools.permutations(dims)):
            yield {
                "dims": order,
                "inverse_dims": tuple(order.index(i) for i in range(rank)),
            }
    elif kind in (T.MOVEDIM, T.MOVEAXIS):
        for src, dst in itertools.permutations(dims, 2):
            yield {"source": src, "destination": dst}
    elif kind in _EXPAND:
        for d in dims:
            if shape[d] > 1:
                yield {"input_shape": _replace(shape, d, 1), "shape": shape}
    elif kind == T.AS_STRIDED:
        contiguous = _strides(shape)
        for strides in itertools.chain(
            (contiguous, tuple(x * 2 for x in contiguous), _strides(shape[::-1])[::-1]),
            (_replace(contiguous, d, 0) for d in dims),
        ):
            for start in (0, 1):
                yield {
                    "size": shape,
                    "stride": strides,
                    "storage_offset": start,
                    "fill": 0,
                }
    elif kind == T.NARROW and dims:
        # One dimension per call, including the three-choice acceptance fixture.
        d = dims[0]
        for start in range(cfg.narrow_padding + 1):
            yield {
                "dim": d,
                "start": start,
                "length": shape[d],
                "input_shape": _replace(shape, d, shape[d] + cfg.narrow_padding),
                "fill": 0,
            }
    elif kind == T.SELECT:
        for d in insert:
            for index in range(cfg.select_extent):
                yield {
                    "dim": d,
                    "index": index,
                    "input_shape": (*shape[:d], cfg.select_extent, *shape[d:]),
                    "fill": 0,
                }
    elif kind == T.DIAGONAL and rank:
        for d1, d2 in itertools.permutations(insert, 2):
            for off in cfg.diagonal_offsets:
                yield {"dim1": d1, "dim2": d2, "offset": off}
    elif kind == T.UNFOLD and rank >= 2:
        for d in dims:
            if d == rank - 1 or not shape[d] or not shape[-1]:
                continue
            for step in (shape[-1], 1, shape[-1] + 1):
                yield {
                    "dimension": d,
                    "size": shape[-1],
                    "step": step,
                    "input_shape": _replace(
                        shape[:-1], d, (shape[d] - 1) * step + shape[-1]
                    ),
                    "fill": 0,
                }
    elif kind in _REPEAT:
        for d in dims:
            for count in (2, 3, shape[d]):
                if count > 1 and shape[d] and shape[d] % count == 0:
                    yield {
                        "dim": d,
                        "repeats": _replace((1,) * rank, d, count),
                        "input_shape": _replace(shape, d, shape[d] // count),
                    }
    elif kind == T.FLIP:
        for d in dims:
            yield {"dims": (d,)}
        if dims:
            yield {"dims": dims}
    elif kind == T.ROLL:
        for d in dims:
            for shift in cfg.shifts:
                yield {"dims": (d,), "shifts": (shift,)}
    elif (
        kind in (T.CONJ, T.CONJ_PHYSICAL, T.RESOLVE_CONJ, T.VIEW_AS_COMPLEX)
        and y.is_complex()
        or kind == T.RESOLVE_NEG
        and y.dtype != torch.bool
        or kind in (T.REAL, T.IMAG)
        and y.dtype in _REAL_DTYPES
        or kind == T.VIEW_AS_REAL
        and y.dtype in _REAL_DTYPES
        and rank
        and shape[-1] == 2
        or kind == T.PIN_MEMORY
        and y.device.type == "cpu"
        and torch.cuda.is_available()
    ):
        yield {}


def _scatter_values(y: torch.Tensor) -> torch.Tensor:
    """Resolve lazy bits in the row-major order used for first assignment."""
    if not (y.is_neg() or y.is_conj()):
        return y
    # A strided copy resolving a lazy negative element by element can
    # change the sign of a complex zero. Flatten before resolving, exactly
    # as in the indexed gather. Verify any copy made by the reshape too.
    values = y.reshape(-1).resolve_conj().resolve_neg().reshape(y.shape)
    if not y.is_contiguous() and not exact_equal(values, y):
        raise Inapplicable("conflicting logical values at a shared position")
    return values


def _scatter(
    y: torch.Tensor, shape: Shape, size: Shape, stride: Shape, offset: int = 0
) -> torch.Tensor:
    """Fill a private buffer through unique physical indices, then check collisions."""
    _check_size(math.prod(shape))
    _check_size(y.numel())
    y = _scatter_values(y)
    base = y.new_zeros(shape)
    view = base.as_strided(size, stride, offset)
    # A broadcast axis repeats the slice at index zero. Write that first
    # occurrence only, then verify all other occurrences, including zero signs.
    unique = tuple(
        min(n, 1) if step == 0 else n for n, step in zip(size, stride, strict=True)
    )
    if tuple(y.shape) == size and (not y.numel() or disjoint_cells(unique, stride)):
        if unique == size:
            view.copy_(y)
        else:
            first = tuple(slice(n) for n in unique)
            view[first].copy_(y[first])
            if not exact_equal(view, y):
                raise Inapplicable("conflicting logical values at a shared position")
        return base
    # General collision patterns retain the stable first-assignment rule.
    indices = (
        torch.arange(base.numel(), device=y.device)
        .as_strided(size, stride, offset)
        .reshape(-1)
    )
    order = indices.argsort(stable=True)
    ordered = indices[order]
    keep = torch.ones_like(ordered, dtype=torch.bool)
    keep[1:] = ordered[1:] != ordered[:-1]
    base.view(-1)[ordered[keep]] = y.reshape(-1)[order[keep]]
    if not exact_equal(view, y):
        raise Inapplicable("conflicting logical values at a shared position")
    return base


def _inverse(kind: T, y: torch.Tensor, p: Mapping[str, Any]) -> torch.Tensor:
    if "input_shape" in p:
        _check_size(math.prod(p["input_shape"]))
    if kind in (T.CLONE, T.CONTIGUOUS, T.PIN_MEMORY):
        return y
    if kind in _RESHAPES:
        return y.reshape(p["input_shape"])
    if kind == T.FLATTEN:
        return y.unflatten(p["start_dim"], p["sizes"])
    if kind == T.UNFLATTEN:
        return y.flatten(p["dim"], p["dim"] + len(p["sizes"]) - 1)
    if kind == T.SQUEEZE:
        return y.unsqueeze(p["dim"])
    if kind == T.UNSQUEEZE:
        if y.size(p["dim"]) != 1:
            raise Inapplicable("unsqueeze requires singleton output axis")
        return y.squeeze(p["dim"])
    if kind in _SWAP:
        return y.transpose(p["dim0"], p["dim1"])
    if kind == T.T:
        return y.t()
    if kind == T.PERMUTE:
        return y.permute(p["inverse_dims"])
    if kind in (T.MOVEDIM, T.MOVEAXIS):
        return torch.movedim(y, p["destination"], p["source"])
    if kind in _EXPAND:
        x = y[tuple(slice(n) for n in p["input_shape"])]
        if not exact_equal(x.expand_as(y), y):
            raise Inapplicable("expanded slices differ")
        return x
    if kind == T.AS_STRIDED:
        n = p["storage_offset"] + (
            1 + sum((n - 1) * s for n, s in zip(p["size"], p["stride"], strict=True))
            if y.numel()
            else 0
        )
        return _scatter(y, (n,), p["size"], p["stride"], p["storage_offset"])
    if kind in (T.NARROW, T.SELECT):
        buf = y.new_zeros(p["input_shape"])
        region = (
            buf.narrow(p["dim"], p["start"], p["length"])
            if kind == T.NARROW
            else buf.select(p["dim"], p["index"])
        )
        region.copy_(y)
        return buf
    if kind == T.DIAGONAL:
        _check_size(math.prod(y.shape[:-1]) * (y.size(-1) + abs(p["offset"])) ** 2)
        return torch.diag_embed(y, p["offset"], p["dim1"], p["dim2"])
    if kind == T.UNFOLD:
        d = p["dimension"]
        _check_size(y.numel())
        base = y.new_zeros(p["input_shape"])
        step, width = p["step"], p["size"]
        if (
            not -base.ndim <= d < base.ndim
            or step <= 0
            or not 0 <= width <= base.size(d)
        ):
            raise Inapplicable("invalid unfold dimension, size or step")
        d %= base.ndim
        y = _scatter_values(y)
        windows = base.unfold(d, width, step)
        if windows.shape != y.shape:
            raise Inapplicable("inconsistent unfold shape")
        if step >= width or y.size(d) <= 1:
            windows.copy_(y)
        else:
            # For overlapping windows only the last step cells of a new
            # window have no earlier assignment. Both writes are disjoint.
            windows.select(d, 0).copy_(y.select(d, 0))
            count = y.size(d) - 1
            windows.narrow(d, 1, count)[..., -step:].copy_(
                y.narrow(d, 1, count)[..., -step:]
            )
            if not exact_equal(windows, y):
                raise Inapplicable("conflicting logical values at a shared position")
        return base
    if kind in _REPEAT:
        d = p["dim"]
        if kind == T.REPEAT_INTERLEAVE:
            x = y.index_select(
                d, torch.arange(0, y.size(d), p["repeats"][d], device=y.device)
            )
        else:
            x = y.narrow(d, 0, p["input_shape"][d])
        if not exact_equal(_apply(kind, x, p), y):
            raise Inapplicable("repeated blocks differ")
        return x
    if kind in (T.FLIP, T.CONJ, T.CONJ_PHYSICAL):
        return _apply(kind, y, p)
    if kind == T.ROLL:
        return torch.roll(y, tuple(-v for v in p["shifts"]), p["dims"])
    if kind == T.RESOLVE_CONJ:
        return torch.conj(torch.conj_physical(y))
    if kind == T.RESOLVE_NEG:
        value = torch.ops.aten._neg_view.default(torch.neg(y))
        if not value.is_neg():
            raise Inapplicable("negative bit unavailable")
        return value
    if kind == T.REAL:
        return torch.complex(y, torch.zeros_like(y))
    if kind == T.IMAG:
        return torch.complex(torch.zeros_like(y), y)
    if kind == T.VIEW_AS_REAL:
        return torch.complex(y[..., 0], y[..., 1])
    if kind == T.VIEW_AS_COMPLEX:
        return torch.view_as_real(y.resolve_conj())
    raise Inapplicable(f"no inverse for {kind}")


def _pin_memory(x: torch.Tensor) -> torch.Tensor:
    """Zero unused cells of a fresh pinned allocation for deterministic replay."""
    pinned = x.pin_memory()
    if pinned is x:
        return pinned
    storage = pinned.untyped_storage()
    if storage._cdata == x.untyped_storage()._cdata:
        return pinned
    width = pinned.element_size()
    cells = storage.nbytes() // width
    if cells == pinned.numel() and disjoint_cells(tuple(pinned.shape), pinned.stride()):
        return pinned
    # pin_memory preserves strides but only copies logical elements. A
    # subsequent AS_STRIDED can use an absolute offset into their gaps.
    used = torch.zeros(cells, dtype=torch.bool, device=pinned.device)
    used.as_strided(pinned.shape, pinned.stride(), pinned.storage_offset()).fill_(True)
    raw = torch.empty(0, dtype=torch.uint8, device=pinned.device).set_(
        storage, 0, (cells, width), (width, 1)
    )
    raw.masked_fill_(~used[:, None], 0)
    return pinned


def _apply(kind: T, x: torch.Tensor, p: Mapping[str, Any]) -> torch.Tensor:
    if kind == T.CLONE:
        return torch.clone(x, memory_format=getattr(torch, p["memory_format"]))
    if kind == T.CONTIGUOUS:
        return x.contiguous(memory_format=getattr(torch, p["memory_format"]))
    if kind == T.VIEW:
        return x.view(p["shape"])
    if kind == T.RESHAPE:
        return torch.reshape(x, p["shape"])
    if kind in (T.VIEW_AS, T.RESHAPE_AS, T.EXPAND_AS):
        other = x.new_empty(p["shape"])
        return getattr(x, kind.value)(other)
    if kind == T.FLATTEN:
        return torch.flatten(x, p["start_dim"], p["end_dim"])
    if kind == T.UNFLATTEN:
        return torch.unflatten(x, p["dim"], p["sizes"])
    if kind in (T.SQUEEZE, T.UNSQUEEZE):
        return getattr(torch, kind.value)(x, p["dim"])
    if kind in _SWAP:
        return getattr(torch, kind.value)(x, p["dim0"], p["dim1"])
    if kind in (T.PERMUTE, T.FLIP):
        return getattr(torch, kind.value)(x, p["dims"])
    if kind in (T.MOVEDIM, T.MOVEAXIS):
        return getattr(torch, kind.value)(x, p["source"], p["destination"])
    if kind == T.EXPAND:
        return x.expand(p["shape"])
    if kind == T.BROADCAST_TO:
        return torch.broadcast_to(x, p["shape"])
    if kind == T.AS_STRIDED:
        return torch.as_strided(x, p["size"], p["stride"], p["storage_offset"])
    if kind == T.NARROW:
        dim, start, length = p["dim"], p["start"], p["length"]
        size = x.size(dim)
        offset = start + size if start < 0 else start
        if offset < 0 or length < 0 or offset + length > size:
            raise Inapplicable("narrow interval outside input dimension")
        return torch.narrow(x, dim, start, length)
    if kind == T.SELECT:
        return torch.select(x, p["dim"], p["index"])
    if kind == T.DIAGONAL:
        return torch.diagonal(x, p["offset"], p["dim1"], p["dim2"])
    if kind == T.UNFOLD:
        return x.unfold(p["dimension"], p["size"], p["step"])
    if kind == T.REPEAT:
        return x.repeat(p["repeats"])
    if kind == T.TILE:
        return torch.tile(x, p["repeats"])
    if kind == T.REPEAT_INTERLEAVE:
        return torch.repeat_interleave(x, p["repeats"][p["dim"]], dim=p["dim"])
    if kind == T.ROLL:
        return torch.roll(x, p["shifts"], p["dims"])
    if kind == T.PIN_MEMORY:
        return _pin_memory(x)
    return getattr(torch, kind.value)(x)


def _checked(
    function: Any, kind: T, tensor: torch.Tensor, params: Params
) -> torch.Tensor:
    try:
        return function(kind, tensor, params)
    except (KeyError, IndexError) as exc:
        raise Inapplicable(f"invalid {kind.value} parameters: {exc}") from exc
    except RuntimeError as exc:
        # Only documented operation preconditions are ordinary rejections.
        reason = str(exc).lower()
        expected = (
            "view size is not compatible",
            "not implemented for",
            "not supported for",
            "storage size calculation overflowed",
            "out of bounds for storage",
            "stride divisible by 2",
            "last dimension with stride 1",
            "unresolved conjugated tensor",
            "storage_offset divisible by 2",
            "dimension out of range",
            "invalid for input of size",
            "unsupported dtype",
            "expected both inputs to be half",
            "cannot be applied to a tensor",
            "only supported for half",
            "only supports floating point",
        )
        if any(message in reason for message in expected):
            raise Inapplicable(str(exc)) from exc
        raise


@dataclass(frozen=True)
class Operation:
    transformation_type: T

    def candidate_params(self, output_tensor: torch.Tensor) -> list[Params]:
        """Enumerate stable distinct choices, with a policy cap before DFS."""
        options: list[Params] = []
        for p in _choices(self.transformation_type, output_tensor):
            if p not in options:
                options.append(MappingProxyType(p))
                if len(options) >= policy().candidate_limit:
                    break
        return options

    def construct_preimage(
        self, output_tensor: torch.Tensor, params: Params
    ) -> torch.Tensor:
        return _checked(_inverse, self.transformation_type, output_tensor, params)

    def apply(self, input_tensor: torch.Tensor, params: Params) -> torch.Tensor:
        return _checked(_apply, self.transformation_type, input_tensor, params)


TRANSFORMATIONS = {kind: Operation(kind) for kind in T}
