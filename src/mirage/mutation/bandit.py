"""Sparse class-set likelihoods and Bayesian suffix trees (Explorer D1.3)."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TypeVar

from mirage.contracts import RepresentationClass, TransformationType

K = TypeVar("K", bound=Hashable)
Outcome = frozenset[RepresentationClass]
ALPHABET_SIZE = 160


def _weight(j: int, bound: int) -> float:
    return 2.0 ** (-j) / (1.0 - 2.0 ** (-bound))


@lru_cache(maxsize=1024)
def _prior_bins(size: int, bound: int, unknown: int) -> tuple[float, ...]:
    # A size-j outcome hits a hypergeometric number of currently unseen labels.
    bins = [1.0] + [0.0] * min(bound, unknown)
    for j in range(1, bound + 1):
        mass = _weight(j, bound) / math.comb(size, j)
        for r in range(max(0, j - size + unknown), min(j, unknown) + 1):
            bins[r] += mass * math.comb(unknown, r) * math.comb(size - unknown, j - r)
    return tuple(bins)


def reward_bins[K: Hashable](
    size: int, bound: int, unseen: frozenset[K], counts: Mapping[frozenset[K], int]
) -> list[float]:
    """Re-score sparse observed outcomes with the current unseen set."""
    bins = list(_prior_bins(size, bound, len(unseen)))
    for outcome, n in counts.items():
        bins[len(outcome & unseen)] += n
    return bins


def _marginal[K: Hashable](
    size: int, bound: int, counts: Mapping[frozenset[K], int]
) -> float:
    if not bound or not counts:
        return 0.0
    total = math.lgamma(2) - math.lgamma(2 + sum(counts.values()))
    factors = []
    for outcome, n in counts.items():
        j = len(outcome)
        alpha = _weight(j, bound) / math.comb(size, j) if j else 1.0
        factors.append(math.lgamma(alpha + n) - math.lgamma(alpha))
    return total + math.fsum(factors)


def _combine(pooled: float, split: float) -> tuple[float, float]:
    top = max(pooled, split)
    norm = top + math.log(math.exp(pooled - top) + math.exp(split - top))
    return norm - math.log(2), math.exp(split - norm)


def split_probability[K: Hashable](
    size: int, bound: int, children: Sequence[Mapping[frozenset[K], int]]
) -> float:
    """Posterior split probability with terminal child distributions."""
    pooled: Counter[frozenset[K]] = Counter()
    for counts in children:
        pooled.update(counts)
    return _combine(
        _marginal(size, bound, pooled),
        math.fsum(_marginal(size, bound, c) for c in children),
    )[1]


@dataclass
class Node:
    """Store only visited outcomes and suffix extensions. Missing evidence has log weight zero."""

    counts: Counter[Outcome] = field(default_factory=Counter)
    children: dict[TransformationType, Node] = field(default_factory=dict)
    evidence: float = 0.0
    split: float = 0.5

    def update(
        self,
        remaining: tuple[TransformationType, ...],
        outcome: Outcome,
        bound: int,
        n: int = 1,
    ) -> None:
        self.counts[outcome] += n
        pooled = _marginal(ALPHABET_SIZE, bound, self.counts)
        if not remaining:
            self.evidence = pooled
            self.split = 0.0
            return
        child = self.children.setdefault(remaining[-1], Node())
        child.update(remaining[:-1], outcome, bound, n)
        self.evidence, self.split = _combine(
            pooled, math.fsum(c.evidence for c in self.children.values())
        )

    def draw(
        self, rng: random.Random, bound: int, seen: frozenset[RepresentationClass]
    ) -> float:
        """One shared Thompson score for a sampled leaf in the current round."""
        if not bound or len(seen) == ALPHABET_SIZE:
            return 0.0
        bins = list(_prior_bins(ALPHABET_SIZE, bound, ALPHABET_SIZE - len(seen)))
        for outcome, n in self.counts.items():
            bins[len(outcome - seen)] += n
        samples = [rng.gammavariate(beta, 1.0) if beta else 0.0 for beta in bins]
        return math.fsum(r * q for r, q in enumerate(samples)) / math.fsum(samples)
