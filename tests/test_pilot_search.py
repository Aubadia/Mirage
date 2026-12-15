"""Exact partial-block unranking in the pilot, Path Explorer FR-1/2/3."""

from itertools import permutations

import pytest

from mirage.contracts import TransformationType as T
from mirage.mutation import explorer
from mirage.mutation.coverage import CoverageTracker
from mirage.mutation.explorer import BanditStrategy, PathExplorer, rank_path
from mirage.mutation.registry import execute_path
from mirage.mutation.state import inspect_tensor
from tests.test_search import lost, matrix


def test_sparse_partial_rank_bijection(monkeypatch):
    """D1.2. Preserve forward paths after both clustered and sparse removals."""
    types = tuple(sorted((T.T, T.TRANSPOSE, T.EXPAND, T.NARROW, T.CLONE)))
    tracker = CoverageTracker(types, 5)
    tracker.register_original(inspect_tensor(matrix()))
    view = explorer._View(tracker)
    paths = [tuple(reversed(p)) for n in range(1, 6) for p in permutations(types, n)]
    calls = []
    original = tracker.unseen_count

    def counts(length, *, suffix=(), target=None):
        calls.append(suffix)
        return original(length, suffix=suffix, target=target)

    for removed in (paths[::7], paths[1::7], paths[2:50:7]):
        for p in removed:
            tracker.record_path(lost(p))
        remaining = [p for p in paths if not tracker.is_seen(p)]
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(tracker, "unseen_count", counts)
            assert [
                rank_path(view, types, 5, i) for i in range(len(remaining))
            ] == remaining
            assert all(not suffix for suffix in calls)
        with pytest.raises(ValueError):
            rank_path(view, types, 5, len(remaining))


def test_partial_suffix_query_bound(monkeypatch):
    """D1.3. A partially explored primary still needs only one count per block."""
    strategy = BanditStrategy(42, suffix_depth=1)
    x = matrix()
    trial = PathExplorer(
        inspect_tensor(x), tuple(T), strategy, 983, max_length=5, parameter_budget=5
    )
    for _ in range(8):
        p = trial.next_path()
        assert p
        trial.report(execute_path(x, p, parameter_budget=5))
    calls = []
    original = CoverageTracker.unseen_count

    def count(self, length, *, suffix=(), target=None):
        if suffix:
            calls.append((length, suffix))
        return original(self, length, suffix=suffix, target=target)

    monkeypatch.setattr(CoverageTracker, "unseen_count", count)
    assert trial.next_path()
    assert len(calls) == 200 and all(len(s) == 1 for _, s in calls)


@pytest.mark.parametrize("depth", [1, 2, "full", "adaptive"])
def test_partial_search_matches_enumerated_history(monkeypatch, depth):
    """FR-1–3 E2E. Compare rankings, posterior and both tie choices every round."""

    def run():
        x = matrix()
        strategy = BanditStrategy(42, suffix_depth=depth)
        trial = PathExplorer(
            inspect_tensor(x),
            (T.EXPAND, T.NARROW, T.TRANSPOSE, T.T, T.CLONE),
            strategy,
            101,
            max_length=5,
            parameter_budget=5,
            path_budget=40,
        )
        issued = []
        while (path := trial.next_path()) is not None:
            issued.append(path)
            trial.report(execute_path(x, path, parameter_budget=5))
        assert len(issued) == 40 and len(set(issued)) == 40
        return (
            issued,
            trial.guidance_decisions(),
            trial.tracker.report(),
            tuple(strategy.history()),
        )

    def slow(view, types, length, suffix, rank, count):
        available = [
            p
            for p in permutations(types, length)
            if p[-len(suffix) :] == suffix and not view.is_seen(p)
        ]
        assert len(available) == count
        return sorted(available, key=lambda p: p[::-1])[rank]

    fast = run()
    monkeypatch.setattr(explorer, "_unrank", slow)
    assert run() == fast
