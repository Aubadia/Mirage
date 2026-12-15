"""Private storage, exact view relocation and reuse of recorded placements."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import TypeVar

import torch

from mirage.mutation.policy import policy
from mirage.mutation.state import offsets, positions, same_partition

K = TypeVar("K", bound=Hashable)


class Inapplicable(ValueError):
    """A documented precondition for this branch was not met."""


class AliasConflict(Inapplicable):
    """The requested view placements cannot coexist."""


class ResourceLimit(RuntimeError):
    """A bounded construction or proof could not be completed."""


@dataclass(frozen=True)
class Descriptor:
    """All properties needed to bind a tensor to gradient-free storage."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int
    view: bool
    conj: bool
    neg: bool
    grad: bool

    @classmethod
    def of(cls, t: torch.Tensor) -> Descriptor:
        return cls(
            tuple(t.shape),
            t.stride(),
            int(t.storage_offset()),
            t._is_view(),
            t.is_conj(),
            t.is_neg(),
            t.requires_grad,
        )

    def extent(self) -> int:
        if 0 in self.shape:
            return self.offset
        return (
            self.offset
            + 1
            + sum((n - 1) * s for n, s in zip(self.shape, self.stride, strict=True))
        )

    def bind(self, base: torch.Tensor) -> torch.Tensor:
        """Create an independent API variable. Never use another variable as its base."""
        if (
            (0 not in self.shape and self.extent() > base.numel())
            or self.offset < 0
            or any(s < 0 for s in self.stride)
        ):
            raise AliasConflict("descriptor outside storage")
        result = base.as_strided(self.shape, self.stride, self.offset)
        if self.conj:
            result = result.conj()
        if self.neg:
            result = torch.ops.aten._neg_view.default(result)
        if not self.view:
            result = result.detach()
        return result.requires_grad_(self.grad)


def physical(t: torch.Tensor) -> torch.Tensor:
    """A flat unflagged view of the backing allocation. Never write through it."""
    n = t.untyped_storage().nbytes() // t.element_size()
    return torch.empty(0, device=t.device, dtype=t.dtype).set_(
        t.untyped_storage(), 0, (n,), (1,)
    )


def allocate(t: torch.Tensor, n: int) -> torch.Tensor:
    return torch.zeros(n, device=t.device, dtype=t.dtype, pin_memory=t.is_pinned())


def _clone_storage(t: torch.Tensor) -> torch.Tensor:
    """Copy all bytes once, including padding invisible to the typed views."""
    storage = t.untyped_storage()
    size = storage.nbytes()
    tail = size % t.element_size()
    src = (
        torch.empty(0, device=t.device, dtype=torch.uint8).set_(
            storage, 0, (size,), (1,)
        )
        if tail
        else physical(t)
    )
    # Preserve page locking explicitly on pinned host allocations.
    copied = (
        torch.empty(
            src.shape, dtype=src.dtype, device=src.device, pin_memory=True
        ).copy_(src)
        if t.is_pinned()
        else src.clone()
    )
    return copied[:-tail].view(t.dtype) if tail else copied


def copy_group[K: Hashable](
    inputs: Mapping[K, torch.Tensor], *, gradients: bool = False
) -> dict[K, torch.Tensor]:
    """Clone storage once, retaining object identity, views, aliases and lazy flags."""
    bases: dict[int, torch.Tensor] = {}
    variables: dict[int, torch.Tensor] = {}
    out = {}
    for name, t in inputs.items():
        if id(t) not in variables:
            if t.layout != torch.strided or t.is_quantized or t.is_meta or t.is_nested:
                raise Inapplicable("need materialized, ordinary strided tensors")
            sid = t.untyped_storage()._cdata
            if sid not in bases:
                bases[sid] = _clone_storage(t)
            if t.dtype != bases[sid].dtype:
                raise Inapplicable("mixed dtype storage group")
            desc = Descriptor.of(t)
            if gradients:
                desc = replace(desc, grad=t.is_floating_point() or t.is_complex())
            variables[id(t)] = desc.bind(bases[sid])
        out[name] = variables[id(t)]
    return out


def _descriptors(
    t: torch.Tensor, known: dict[int, int], limit: int, charge: Callable[[], None]
) -> Iterator[Descriptor]:
    """Original first, then lexicographic affine placements with equality pruning."""
    desc = Descriptor.of(t)
    if desc.extent() <= limit:
        yield desc
    if not t.numel():
        return
    # If a known anchor and its neighbour are fixed, their difference fixes
    # that axis. Other equalities and the inverse map are checked on placement.
    axes = [d for d, n in enumerate(t.shape) if n > 1]
    fixed: dict[int, int] = {}
    anchor: tuple[tuple[int, ...], int] | None = None
    for idx, old in zip(
        itertools.product(*(range(n) for n in t.shape)), offsets(t), strict=True
    ):
        if old not in known:
            continue
        anchor = (idx, known[old])
        for d in axes:
            step = 1 if idx[d] + 1 < t.shape[d] else -1
            near = old + step * t.stride(d)
            if near in known:
                fixed[d] = (known[near] - known[old]) * step
        if len(fixed) == len(axes):
            break
    if any(s < 0 or s >= limit for s in fixed.values()):
        return
    offset = known.get(int(t.storage_offset()))
    if offset is None and anchor and len(fixed) == len(axes):
        idx, value = anchor
        offset = value - sum(idx[d] * fixed[d] for d in axes)
    stride = list(desc.stride)

    def recurse(pos: int, left: int) -> Iterator[tuple[int, ...]]:
        if pos == len(axes):
            yield tuple(stride)
            return
        d = axes[pos]
        maximum = left // (t.shape[d] - 1)
        for step in (fixed[d],) if d in fixed else range(maximum + 1):
            if step > maximum:
                continue
            charge()
            stride[d] = step
            yield from recurse(pos + 1, left - step * (t.shape[d] - 1))

    for start in (offset,) if offset is not None else range(limit):
        if not 0 <= start < limit:
            continue
        charge()
        for steps in recurse(0, limit - 1 - start):
            candidate = replace(desc, stride=steps, offset=start)
            if candidate != desc:
                yield candidate


def reconstruct(
    original: torch.Tensor,
    result: torch.Tensor,
    references: Mapping[str, torch.Tensor],
    *,
    saved: Mapping[str, Descriptor] | None = None,
    progress: Callable[[int], None] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    """Jointly place all peer views. A supplied placement disables descriptor search."""
    if result.requires_grad != original.requires_grad:
        if not result.is_leaf:
            raise AliasConflict("gradient flags changed during construction")
        result.requires_grad_(original.requires_grad)
    peers: dict[int, str] = {}
    for name, t in sorted(references.items()):
        if t is not original:
            peers.setdefault(id(t), name)
    if not peers:
        return result, {k: result for k in references}, 0
    settings = policy()
    limit = settings.alias_storage_limit
    work = 0
    chosen = {id(original): Descriptor.of(result)}
    if chosen[id(original)].extent() > limit or physical(result).numel() > limit:
        raise ResourceLimit("primary exceeds alias storage limit")
    if (
        sum(t.numel() for t in (original, *(references[n] for n in peers.values())))
        > settings.inspection_limit
    ):
        raise ResourceLimit("alias inspection limit exceeded")

    def charge() -> None:
        nonlocal work
        work += 1
        if work > settings.alias_work_limit:
            raise ResourceLimit("alias placement work limit exceeded")
        if progress and work % 1024 == 0:
            progress(work)

    def extend(
        t: torch.Tensor,
        desc: Descriptor,
        mapping: dict[int, int],
        inverse: dict[int, int],
    ) -> bool:
        for old, new in zip(
            offsets(t), positions(desc.shape, desc.stride, desc.offset), strict=True
        ):
            if (
                mapping.setdefault(old, new) != new
                or inverse.setdefault(new, old) != old
            ):
                return False
        return True

    forward: dict[int, int] = {}
    reverse: dict[int, int] = {}
    if not extend(original, chosen[id(original)], forward, reverse):
        raise AliasConflict("primary split or merged aliased positions")
    primary_cells = set(forward)
    names = list(peers.values())

    def solve(
        index: int, mapping: dict[int, int], inverse: dict[int, int]
    ) -> dict[int, int] | None:
        if index == len(names):
            return mapping
        name = names[index]
        t = references[name]
        options = (
            (saved[name],)
            if saved is not None
            else _descriptors(t, mapping, limit, charge)
        )
        for choice in options:
            charge()
            if choice.extent() > limit:
                continue
            fwd, rev = mapping.copy(), inverse.copy()
            if extend(t, choice, fwd, rev):
                chosen[id(t)] = choice
                valid = solve(index + 1, fwd, rev)
                if valid is not None:
                    return valid
        return None

    assignment = solve(0, forward, reverse)
    if assignment is None:
        raise AliasConflict("no compatible view placement")
    size = max(physical(result).numel(), *(d.extent() for d in chosen.values()))
    base = allocate(result, size)
    # Preserve physical bits for primary cells, fill peer-only cells from the
    # original allocation. The caller checks every peer's resolved values.
    base[: physical(result).numel()].copy_(physical(result))
    extra = [k for k in assignment if k not in primary_cells]
    if extra:
        base[[assignment[k] for k in extra]] = physical(original)[extra]
    objects = {ident: d.bind(base) for ident, d in chosen.items()}
    new = objects[id(original)]
    refs = {name: objects[id(t)] for name, t in references.items()}
    if not same_partition({None: original, **references}, {None: new, **refs}):
        raise AliasConflict("joint byte partition changed")
    return new, refs, work
