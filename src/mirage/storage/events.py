"""Context-local journal bindings shared across Adapter, Engine and Registry."""

from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from mirage.contracts import RunJournal


@dataclass(frozen=True)
class SearchJournal:
    journal: RunJournal
    coordinates: tuple[str, ...]

    def load(self, *suffix: str) -> Mapping[str, Any] | None:
        return self.journal.load(("exploration", *self.coordinates, *suffix))

    def commit(self, *suffix: str, **record: object) -> None:
        key = ("exploration", *self.coordinates, *suffix)
        self.journal.commit(key, record)
        self.journal.progress("mutation", key)

    def attempts(self, index: int) -> Iterator[Mapping[str, Any]]:
        prefix = ("exploration", *self.coordinates, "attempt", str(index))
        # Some journal backends have a prefix index to avoid decoding unrelated
        # observations or materializing all previous groups on the GPU.
        indexed = getattr(self.journal, "prefix", None)
        entries = indexed(prefix) if indexed else self.journal.entries()
        for key, data in entries:
            if key[: len(prefix)] == prefix:
                yield data


SEARCH: ContextVar[SearchJournal | None] = ContextVar("search_journal", default=None)


@contextmanager
def bind_search(journal: RunJournal | None, *coordinates: str) -> Generator[None]:
    token = SEARCH.set(SearchJournal(journal, coordinates) if journal else None)
    try:
        yield
    finally:
        SEARCH.reset(token)
