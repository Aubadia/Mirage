"""Coverage and Deduplication FR-0–3, Path Explorer FR-0–3 and Milestone FR-1."""

from dataclasses import replace
from itertools import combinations, permutations
from math import factorial

import pytest
import torch

from mirage.contracts import (
    ExecutionResult,
    FailureInfo,
    PathSpec,
    TensorPath,
)
from mirage.contracts import (
    TransformationType as T,
)
from mirage.mutation.coverage import CoverageTracker
from mirage.mutation.engine import Engine, MutationConfig, replay_group
from mirage.mutation.explorer import (
    BanditStrategy,
    GreedyCoverageStrategy,
    ObservationError,
    PathExplorer,
    RandomStrategy,
    TargetProposal,
    rank_path,
    reward_bins,
    split_probability,
)
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.mutation.registry import TRANSFORMATIONS, execute_path
from mirage.mutation.state import inspect_tensor, same_partition


def matrix():
    return torch.arange(6, dtype=torch.float32).reshape(2, 3)


def lost(path):
    return ExecutionResult(
        path,
        (),
        0,
        (),
        "environment",
        False,
        FailureInfo(None, "environment", "lost process"),
    )


def test_coverage_reports_and_atomicity():
    """Coverage FR-0–3. Both phases, pre-commit validity and interrupted evidence."""
    a = matrix()
    tracker = CoverageTracker((T.NARROW, T.EXPAND, T.TRANSPOSE), 2)
    tracker.register_original(inspect_tensor(a))
    result = execute_path(a, (T.NARROW,))
    assert tracker.unseen_count(2, suffix=(T.NARROW,)) == 2
    assert tracker.unseen_count(2, target=PathSpec((T.EXPAND, T.NARROW))) == 2
    original = tracker.report()
    for bad in (
        replace(result, branches_used=4),
        replace(result, candidates=result.candidates[:1]),
        replace(result, attempts=result.attempts[::-1]),
        replace(result, trace_complete=False),
    ):
        with pytest.raises(ValueError):
            tracker.record_path(bad)
        assert tracker.report() == original
    decisions = tracker.record_path(result)
    assert [(d.is_new, d.is_new_class) for d in decisions] == [
        (True, True),
        (True, False),
    ]
    with pytest.raises(ValueError):
        tracker.record_path(result)
    tracker.record_path(execute_path(a, (T.NARROW, T.EXPAND)))
    tracker.record_path(lost((T.TRANSPOSE,)))
    report = tracker.report()
    assert (report.paths_attempted, report.paths_succeeded, report.forward_calls) == (
        3,
        1,
        3,
    )
    assert (
        report.construction.nodes_attempted == 2 and report.forward.nodes_attempted == 1
    )
    assert report.forward.nodes_succeeded == report.construction.nodes_succeeded == 1
    assert (
        report.forward.nodes_total == 3
        and report.forward.pairs_total == 3
        and report.forward.edges_total == 6
    )
    assert (
        not report.per_path[-1].trace_complete
        and report.per_path[-1].branches_used == 0
    )
    assert report.unique_representations == 2 and report.unique_classes == 1
    assert tracker.unseen_count(2, suffix=(T.EXPAND,)) == 1
    assert ("node", T.EXPAND) in tracker.unattempted_requirements()


def test_forward_failure_does_not_join_retries(monkeypatch):
    """Coverage FR-0, FR-3. Entered failing steps count only in their own phase."""
    a = matrix()
    path = (T.NARROW, T.TRANSPOSE, T.CLONE)
    kind = type(TRANSFORMATIONS[T.TRANSPOSE])
    apply = kind.apply

    def fail(self, x, params):
        if self.transformation_type == T.TRANSPOSE:
            raise RuntimeError("fixture at index 1")
        return apply(self, x, params)

    monkeypatch.setattr(kind, "apply", fail)
    tracker = CoverageTracker(path, 3)
    tracker.register_original(inspect_tensor(a))
    result = execute_path(a, path)
    tracker.record_path(result)
    report = tracker.report()
    assert (
        report.forward.nodes_attempted == 2
        and report.forward.edges_attempted == report.forward.pairs_attempted == 1
    )
    assert report.forward.nodes_succeeded == 0
    assert ("edge", T.NARROW, T.TRANSPOSE) not in tracker.unattempted_requirements()
    assert ("edge", T.TRANSPOSE, T.CLONE) in tracker.unattempted_requirements()
    assert ("edge", T.CLONE, T.TRANSPOSE) not in tracker.unattempted_requirements(
        "construction"
    )
    assert report.construction.nodes_attempted == 3


def test_uniform_unranking_exhaustive():
    """Explorer FR-1 D1.2. Every remaining permutation has precisely one rank."""
    types = (T.CLONE, T.NARROW)
    paths = [p for k in (1, 2) for p in permutations(types, k)]
    for n in range(5):
        for subset in combinations(paths, n):
            tracker = CoverageTracker(types, 2)
            tracker.register_original(inspect_tensor(matrix()))
            for path in subset:
                tracker.record_path(lost(path))
            total = sum(tracker.unseen_count(k) for k in (1, 2))
            assert total == 4 - n
            assert {rank_path(tracker, types, 2, i) for i in range(total)} == set(
                paths
            ) - set(subset)
    all_paths = CoverageTracker(tuple(T), 5)
    assert sum(all_paths.unseen_count(k) for k in range(1, 6)) == 81_215_200
    assert all_paths.report().forward.edges_total == 1560


def test_set_posterior():
    """Explorer FR-1 D1.3. Verify hypergeometric bins directly for every small subset."""
    alphabet = range(4)
    for bound in range(5):
        for n in range(5):
            for unseen in combinations(alphabet, n):
                expected = [1.0] + [0.0] * min(bound, n)
                for j in range(1, bound + 1):
                    sets = list(combinations(alphabet, j))
                    for subset in sets:
                        expected[len(set(subset) & set(unseen))] += (
                            2**-j / (1 - 2**-bound) / len(sets)
                        )
                assert reward_bins(4, bound, frozenset(unseen), {}) == pytest.approx(
                    expected
                )
    counts = {frozenset(): 1, frozenset({1, 2}): 1, frozenset({2, 3}): 1}
    bins = reward_bins(4, 2, frozenset({2, 3}), counts)
    assert bins == pytest.approx((43 / 18, 14 / 9, 19 / 18))
    assert sum(i * b for i, b in enumerate(bins)) / sum(bins) == pytest.approx(11 / 15)
    assert split_probability(1, 1, [{frozenset({1}): 4}] * 2) == pytest.approx(9 / 34)
    assert split_probability(
        1, 1, [{frozenset({1}): 4}, {frozenset(): 4}]
    ) == pytest.approx(126 / 131)


def test_greedy_matches_bruteforce():
    """Explorer FR-1 D1.1. Maximize forward node and pair gain, then smaller size."""
    a = matrix()
    kinds = (T.NARROW, T.EXPAND, T.CLONE, T.TRANSPOSE)
    exp = PathExplorer(
        inspect_tensor(a),
        kinds,
        GreedyCoverageStrategy(),
        42,
        paths_per_target=1,
        path_budget=12,
        parameter_budget=3,
    )
    for _ in range(12):
        proposal = exp.next_target()
        assert proposal and exp.next_target() == proposal
        unseen = exp.tracker.unattempted_requirements()

        def score(p, unseen=unseen):
            return sum(
                r[0] != "edge" for r in exp.tracker.requirements_of(p) & unseen
            ), -len(p)

        best = max(
            score(p)
            for k in (1, 2, 3)
            for p in permutations(kinds, k)
            if not exp.tracker.is_seen(p)
        )
        assert score(proposal.spec.transformations) == best
        path = exp.next_path()
        assert path and score(path) == best
        exp.report(execute_path(a, path, parameter_budget=3))
    assert exp.next_path() is None


@pytest.mark.parametrize(
    "strategy", [RandomStrategy(), GreedyCoverageStrategy(), BanditStrategy()]
)
def test_search_exhaustion_and_reservations(strategy):
    """Explorer FR-0–3 E2E. One pending path, no double reports, bounded length."""
    a = matrix()
    kinds = (T.TRANSPOSE, T.NARROW)
    exp = PathExplorer(
        inspect_tensor(a),
        kinds,
        strategy,
        21,
        guided=not isinstance(strategy, RandomStrategy),
    )
    assert not hasattr(exp.tracker, "record_path")
    paths = []
    while (path := exp.next_path()) is not None:
        assert path not in paths
        paths.append(path)
        with pytest.raises(ValueError):
            exp.next_path()
        with pytest.raises(ValueError):
            exp.report(lost((T.CLONE,)))
        assert exp.tracker.report().paths_attempted == len(paths) - 1
        exp.report(execute_path(a, path))
    assert len(paths) == sum(factorial(2) // factorial(2 - i) for i in (1, 2))
    assert len(exp.guidance_decisions()) == (
        4 if isinstance(strategy, BanditStrategy) else 0
    )
    empty = PathExplorer(inspect_tensor(torch.empty(0)), kinds, BanditStrategy(), 1)
    assert empty.next_path() is None and empty.tracker.report().forward.nodes_total == 0
    scalar = PathExplorer(inspect_tensor(torch.tensor(1)), kinds, BanditStrategy(), 1)
    assert scalar.tracker.report().forward.edges_total == 0
    for limit in (0, 6):
        with pytest.raises(ValueError):
            PathExplorer(inspect_tensor(a), kinds, strategy, 42, max_length=limit)


@pytest.mark.parametrize("depth", [1, 2, "full", "adaptive"])
def test_guidance_previews_and_shared_scores(depth):
    """Explorer FR-1, RQ3. Tie diagnostics consume no draws and share both winners."""
    a = matrix()
    decisions = []
    for guidance in (True, False):
        exp = PathExplorer(
            inspect_tensor(a),
            tuple(T)[:4],
            BanditStrategy(12, suffix_depth=depth, coverage_guidance=guidance),
            1,
            max_length=4,
            parameter_budget=1,
        )
        assert exp.next_target() == exp.next_target() and not exp.guidance_decisions()
        path = exp.next_path()
        (d,) = exp.guidance_decisions()
        assert path == (d.gain_winner if guidance else d.seeded_winner)
        decisions.append((d.seeded_winner, d.gain_winner, d.tied_for_best))
    assert decisions[0] == decisions[1]


def test_observation_error():
    """Explorer FR-3. A failed post-commit callback carries all new groups."""

    class Broken(GreedyCoverageStrategy):
        def observe(self, ctx, obs):
            raise RuntimeError("injected")

    a = matrix()
    exp = PathExplorer(inspect_tensor(a), (T.NARROW,), Broken(), 42)
    assert exp.next_path() == (T.NARROW,)
    with pytest.raises(ObservationError) as raised:
        exp.report(execute_path(a, (T.NARROW,)))
    assert len(raised.value.retained) == 2 and exp.tracker.report().paths_attempted == 1
    with pytest.raises(ValueError):
        exp.report(execute_path(a, (T.NARROW,)))


def test_engine_replay_and_state(monkeypatch):
    """Milestone FR-1, INV-2/3/10. Group replay never proposes or samples."""
    a = matrix()
    primary = ("args", 0)
    inputs: dict[TensorPath, torch.Tensor] = {
        primary: a,
        ("args", 1): a,
        ("kwargs", "y"): a[:, 1],
        ("args", 2): torch.ones(1),
    }
    engine = Engine()
    config = MutationConfig(path_budget=1, parameter_budget=3)
    assert engine.exploration_report() is None
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        result = engine.mutate(inputs, primary, config)
        assert result.report == engine.exploration_report()
        assert len(result.replay_records) == 2
        state = engine.export_strategy_state()
        other = Engine()
        other.import_strategy_state(state)
        assert other.export_strategy_state() == state
        with pytest.raises(ValueError):
            other.import_strategy_state({"broken": True})
        assert other.export_strategy_state() == state
        first, second = result.variants
        assert second.replay.attempt_index == 2 and first.replay.attempt_index == 1
        assert first.replacements[primary] is first.replacements[("args", 1)]
        assert ("args", 2) not in first.replacements

        def forbidden(*args, **kwargs):
            pytest.fail("replay cannot run search")

        monkeypatch.setattr(
            type(TRANSFORMATIONS[T.NARROW]), "candidate_params", forbidden
        )
        monkeypatch.setattr(BanditStrategy, "propose", forbidden)
        replay = replay_group(inputs, second.replay)
        assert replay[primary].storage_offset() == 6
        assert same_partition({k: inputs[k] for k in replay}, replay)
        assert torch.equal(replay[primary], a)
        empty = engine.mutate({primary: torch.empty(0)}, primary, config)
        assert not list(empty.variants) and engine.exploration_report() == empty.report
    assert a.storage_offset() == 0


def test_engine_quarantine(monkeypatch):
    """Milestone FR-1. Committed groups survive a strategy failure without reuse."""

    def fail(*args):
        raise ValueError("injected")

    monkeypatch.setattr(BanditStrategy, "observe", fail)
    engine = Engine()
    key = ("args", 0)
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        result = engine.mutate({key: matrix()}, key, MutationConfig())
        assert result.strategy_error and len(list(result.variants)) == 2
        with pytest.raises(RuntimeError):
            engine.export_strategy_state()
        with pytest.raises(RuntimeError):
            engine.mutate({key: matrix()}, key, MutationConfig())


def test_malformed_proposal():
    """Explorer FR-1. An explicit ordering must match its exact set."""

    class Wrong(GreedyCoverageStrategy):
        def propose(self, ctx):
            return TargetProposal(PathSpec((T.T,)), (T.CLONE,))

    exp = PathExplorer(inspect_tensor(matrix()), (T.T, T.CLONE), Wrong(), 42)
    with pytest.raises(ValueError):
        exp.next_path()
    assert exp.tracker.report().paths_attempted == 0


def test_interrupted_attempt_can_be_recovered(tmp_path, monkeypatch):
    """Parallel FR-6. Restore successful candidates from an open path once."""
    from mirage.storage.events import bind_search
    from mirage.storage.journal import FileJournal

    a = matrix()
    primary = ("args", 0)
    config = MutationConfig(path_budget=1)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    kind = type(TRANSFORMATIONS[T.NARROW])
    apply = kind.apply

    def terminate(self, x, p):
        if p.get("start") == 2:
            raise SystemExit
        return apply(self, x, p)

    with (
        using_policy(policy),
        FileJournal(tmp_path, "original") as journal,
        bind_search(journal, "fixture"),
        monkeypatch.context() as patch,
    ):
        patch.setattr(kind, "apply", terminate)
        with pytest.raises(SystemExit):
            Engine().mutate({primary: a}, primary, config)
    with (
        using_policy(policy),
        FileJournal(tmp_path, "recovery") as journal,
        bind_search(journal, "fixture"),
    ):
        e = Engine()
        recovered = e.mutate({primary: a}, primary, config)
        assert (
            recovered.report.paths_attempted == 1
            and recovered.report.paths_succeeded == 1
        )
        assert not recovered.report.per_path[0].trace_complete
        assert recovered.report.per_path[0].termination == "environment"
        assert len(list(recovered.variants)) == 1
        assert isinstance(e._strategy, BanditStrategy)
        assert not tuple(e._strategy.history())
        assert [r["event"] for _, r in journal.entries()].count("issue") == 1


def test_reject_malformed_success_atomically():
    """Coverage FR-1. No phase changes on late invalid indices, groups or payloads."""
    from typing import Any, cast

    x = matrix()
    valid = execute_path(x, (T.NARROW,))
    a = valid.attempts[-1]
    c = valid.candidates[-1]
    t = CoverageTracker((T.NARROW,), 1)
    t.register_original(inspect_tensor(x))
    original = (
        t.report(),
        t.unattempted_requirements("construction"),
        t.unattempted_requirements(),
    )
    last = replace(a, forward=(replace(a.forward[0], index=cast(Any, 0.0)),))
    for bad in (
        replace(valid, attempts=(*valid.attempts[:-1], last)),
        replace(
            valid,
            candidates=(valid.candidates[0], replace(c, result_tensor=cast(Any, None))),
        ),
        replace(valid, candidates=(valid.candidates[0], replace(c, result_tensor=x))),
        replace(
            valid,
            candidates=(
                valid.candidates[0],
                replace(
                    c, references={"p": x}, reference_states={"p": inspect_tensor(x)}
                ),
            ),
        ),
    ):
        with pytest.raises(ValueError):
            t.record_path(bad)
        assert original == (
            t.report(),
            t.unattempted_requirements("construction"),
            t.unattempted_requirements(),
        )
    assert len(t.record_path(valid)) == 2


def test_partial_preimage_recovery(tmp_path):
    """Parallel FR-6. A budget stop may survive a lost path report."""
    from mirage.mutation.engine import _recover
    from mirage.storage.events import SearchJournal
    from mirage.storage.journal import FileJournal

    x = matrix()
    path = (T.NARROW, T.TRANSPOSE)
    r = execute_path(x, path, parameter_budget=1)
    t = CoverageTracker(path, 2)
    t.register_original(inspect_tensor(x))
    with FileJournal(tmp_path, "a") as j:
        sink = SearchJournal(j, ("p",))
        sink.commit("attempt", "0", "0", attempt=r.attempts[0], candidate=None)
        interrupted = _recover(sink, 0, path, None)
        assert not t.record_path(interrupted)
        row = t.report().per_path[0]
        assert (
            row.branches_used == 1
            and not row.trace_complete
            and row.termination == "environment"
        )
        assert (
            t.report().construction.nodes_attempted == 1
            and t.report().forward.nodes_attempted == 0
        )


def test_no_reexecution_and_frozen_variants(monkeypatch, tmp_path):
    """Milestone FR-1. Expose saved candidate groups, never repeat the search to iterate."""
    from mirage.storage.events import bind_search
    from mirage.storage.journal import FileJournal

    x = matrix()
    initial = x.clone()
    key = ("args", 0)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    with using_policy(policy), FileJournal(tmp_path, "a") as j, bind_search(j, "p"):
        a = Engine().mutate({key: x}, key, MutationConfig())
        b = Engine().mutate({key: x}, key, MutationConfig())
    with using_policy(policy):
        plain = Engine().mutate({key: x}, key, MutationConfig())
        saved = next(iter(a.replay_records.values()))
        with pytest.raises(ValueError, match="divergence"):
            replay_group({key: (x + 42).view_as(x)}, saved)
    x.add_(123)

    def forbidden(*args):
        pytest.fail("enumeration re-executed a transformation")

    monkeypatch.setattr(type(TRANSFORMATIONS[T.NARROW]), "apply", forbidden)
    for result in (a, b, plain):
        first, second = result.variants
        assert torch.equal(first.replacements[key], initial)
        first.replacements[key].mul_(0)
        assert torch.equal(second.replacements[key], initial)
        assert torch.equal(next(iter(result.variants)).replacements[key], initial)
    assert torch.equal(x, initial + 123)


def test_no_materialization_for_zero_retained_keys(monkeypatch):
    """Milestone FR-1. Empty views and rejected inputs need no extra allocation."""
    key = ("args", 0)
    x = torch.ones(1).as_strided((0,), (1,), 8)

    def forbidden(*args):
        pytest.fail("unnecessary storage clone")

    monkeypatch.setattr("mirage.engine.copy_group", forbidden)
    result = Engine().mutate({key: x}, key, MutationConfig())
    assert not list(result.variants) and result.report.paths_attempted == 0


def test_forced_tie_shared_draws(monkeypatch):
    """Explorer FR-1. Fixed depth shares one score per active suffix, guidance breaks ties."""
    from mirage.mutation.bandit import Node

    calls = []

    def fixed(*args):
        calls.append(1)
        return 0.5

    monkeypatch.setattr(Node, "draw", fixed)
    x = torch.ones(2, 3, 4, 5)
    for depth, expected in ((1, 25), (2, 55), ("full", 170)):
        choices = []
        for guided in (True, False):
            calls.clear()
            exp = PathExplorer(
                inspect_tensor(x),
                tuple(T)[:5],
                BanditStrategy(12, suffix_depth=depth, coverage_guidance=guided),
                1,
                max_length=5,
            )
            path = exp.next_path()
            assert path
            (d,) = exp.guidance_decisions()
            assert d.tied_for_best == 170 and len(calls) == expected
            assert path == (d.gain_winner if guided else d.seeded_winner)
            choices.append((d.seeded_winner, d.gain_winner))
        assert choices[0] == choices[1]
        assert len(choices[0][1]) == 5


def test_failed_feedback_durable_before_primary(tmp_path, monkeypatch):
    """Parallel FR-6. A feedback failure survives a stop before the primary checkpoint."""
    from mirage.storage.events import bind_search
    from mirage.storage.journal import FileJournal

    a = matrix()
    key = ("args", 0)
    policy = replace(SearchPolicy(), transforms=("narrow",))

    def fail(*args):
        raise ValueError("feedback failure")

    def stop(phase, coords):
        if phase == "mutation" and coords[-2:] == ("report", "0"):
            raise SystemExit

    monkeypatch.setattr(BanditStrategy, "observe", fail)
    with (
        using_policy(policy),
        FileJournal(tmp_path, "one", notify=stop) as j,
        bind_search(j, "fixture"),
        pytest.raises(SystemExit),
    ):
        Engine().mutate({key: a}, key, MutationConfig())

    def forbidden(*args):
        pytest.fail("repeated quarantined feedback")

    monkeypatch.setattr(BanditStrategy, "observe", forbidden)
    with (
        using_policy(policy),
        FileJournal(tmp_path, "two") as j,
        bind_search(j, "fixture"),
    ):
        e = Engine()
        result = e.mutate({key: a}, key, MutationConfig())
        assert (
            len(list(result.variants)) == 2
            and result.strategy_error == "ValueError: feedback failure"
        )
        assert result.report.paths_attempted == 1
        with pytest.raises(RuntimeError):
            e.export_strategy_state()
        summary = [r["summary"] for r in j.events() if r["event"] == "primary"]
        assert (
            len(summary) == 1 and summary[0]["strategy_error"] == result.strategy_error
        )
        assert sum(r["event"] == "report" for r in j.events()) == 1


def test_duplicate_across_and_within_paths():
    """Milestone FR-1, INV-2. Several view constructions point to one immutable winner."""
    x = torch.ones(2, 3)
    key = ("args", 0)
    policy = replace(SearchPolicy(), transforms=("reshape", "view"))
    with using_policy(policy):
        result = Engine().mutate({key: x}, key, MutationConfig(path_budget=3))
        assert result.report.valid_candidates > 3
        assert len(result.replay_records) == result.report.unique_representations == 1
        (winner,) = result.replay_records
        assert (
            result.report.duplicate_keys
            == len(result.duplicate_of)
            == result.report.valid_candidates - 1
        )
        assert all(winner == other for other in result.duplicate_of.values())
        assert len({p for p, _ in result.duplicate_of}) > 1
        assert any(p == winner[0] for p, _ in result.duplicate_of)
        (v,) = result.variants
        assert torch.equal(v.replacements[key], x) and v.replacements[key]._is_view()
        assert not x._is_view()


def test_tie_changes_enabled_path_but_unique_maximum_does_not(monkeypatch):
    """Explorer D1.3 and RQ3. Isolate gain under the very same scored candidate sets."""
    from mirage.analysis import coverage_summary
    from mirage.mutation.bandit import Node

    initial = inspect_tensor(matrix())

    def choose(seed, enable, unique):
        calls = []

        def draw(*args):
            calls.append(1)
            return len(calls) / 10 if unique else 0.25

        monkeypatch.setattr(Node, "draw", draw)
        exp = PathExplorer(
            initial,
            (T.NARROW, T.T),
            BanditStrategy(seed, suffix_depth="full", coverage_guidance=enable),
            3,
        )
        p = exp.next_path()
        assert p and len(calls) == 4
        (decision,) = exp.guidance_decisions()
        exp.report(execute_path(matrix(), p))
        stats = coverage_summary(exp.tracker.report(), exp.guidance_decisions(), enable)
        assert stats["paths_attempted"] == 1
        return p, decision, stats["guidance"]

    for seed in range(16):
        left, d, stats = choose(seed, True, False)
        right, other, disabled = choose(seed, False, False)
        assert (d.seeded_winner, d.gain_winner) == (
            other.seeded_winner,
            other.gain_winner,
        )
        if left != right:
            assert d.tied_for_best == 4 and len(left) > len(right)
            assert stats["changes"] == 1 and stats["change_rate"] == 1
            assert disabled["counterfactual_changes"] == 1 and disabled["changes"] == 0
            break
    else:
        pytest.fail("fixture never changed the tied winner")
    left, d, _ = choose(12, True, True)
    right, other, _ = choose(12, False, True)
    assert d.tied_for_best == other.tied_for_best == 1 and left == right


@pytest.mark.parametrize("kind", ["oom", "device"])
def test_worker_resource_failure_keeps_completed_groups(tmp_path, monkeypatch, kind):
    """Parallel FR-5/6. Retire a failed worker while preserving prior groups without learning."""
    from mirage.analysis import summarize
    from mirage.storage.events import bind_search
    from mirage.storage.journal import FileJournal

    cls = type(TRANSFORMATIONS[T.NARROW])
    previous = cls.apply
    calls = []

    def failure(self, t, params):
        calls.append(params["start"])
        if params["start"] == 2:
            if kind == "oom":
                raise torch.OutOfMemoryError("fixture out of memory")
            raise RuntimeError("CUDA error: delayed fixture")
        return previous(self, t, params)

    monkeypatch.setattr(cls, "apply", failure)
    key = ("args", 0)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    coords = ("case", "cpu", '["args",0]')
    with using_policy(policy), FileJournal(tmp_path, "a") as j, bind_search(j, *coords):
        with pytest.raises(RuntimeError, match="fixture"):
            Engine().mutate({key: matrix()}, key, MutationConfig())
        assert summarize(j.events())["counts"]["infra_errors"] == 1
    with using_policy(policy), FileJournal(tmp_path, "b") as j, bind_search(j, *coords):
        e = Engine()
        r = e.mutate({key: matrix()}, key, MutationConfig())
        (v,) = r.variants
        assert v.replacements[key].storage_offset() == 3 and calls == [0, 1, 2]
        assert r.report.paths_attempted == 1 and r.report.paths_succeeded == 1
        assert isinstance(e._strategy, BanditStrategy) and not tuple(
            e._strategy.history()
        )
        assert r.report.per_path[0].termination == (
            "resource_limit" if kind == "oom" else "environment"
        )


@pytest.mark.parametrize(
    "field",
    [
        "is_contiguous",
        "is_channels_last_contiguous",
        "is_channels_last_3d_contiguous",
        "is_non_overlapping_and_dense",
        "has_internal_overlap",
    ],
)
def test_inconsistent_candidate_key_is_atomic(field):
    """Coverage FR-1/2. Consistent trace metadata cannot override the actual tensor."""
    x = matrix()
    valid = execute_path(x, (T.NARROW,))
    candidate, attempt = valid.candidates[-1], valid.attempts[-1]
    from typing import Any

    changes: dict[str, Any] = {field: not getattr(candidate.state, field)}
    state = replace(candidate.state, **changes)
    bad = replace(
        valid,
        attempts=(
            *valid.attempts[:-1],
            replace(
                attempt,
                candidate_state=state,
                forward=(replace(attempt.forward[0], after=state),),
            ),
        ),
        candidates=(*valid.candidates[:-1], replace(candidate, state=state)),
    )
    tracker = CoverageTracker((T.NARROW,), 1)
    tracker.register_original(inspect_tensor(x))
    before = tracker.report(), tracker.seen_classes()
    with pytest.raises(ValueError):
        tracker.record_path(bad)
    assert (tracker.report(), tracker.seen_classes()) == before
    assert tracker.unseen_count(1) == 1
    assert [row.is_new for row in tracker.record_path(valid)] == [True, True]


def test_premature_budget_stop_preserves_reservation():
    """Explorer FR-3 E2E. Reject an inconsistent budget before committing or learning."""
    x = matrix()
    strategy = BanditStrategy()
    explorer = PathExplorer(
        inspect_tensor(x), (T.NARROW,), strategy, 42, parameter_budget=2
    )
    path = explorer.next_path()
    assert path == (T.NARROW,)
    early = execute_path(x, path, parameter_budget=1)
    assert early.termination == "budget_exhausted"
    before = explorer.tracker.report()
    with pytest.raises(ValueError):
        explorer.report(early)
    assert explorer.tracker.report() == before and not tuple(strategy.history())
    with pytest.raises(ValueError):
        explorer.next_path()
    valid = execute_path(x, path, parameter_budget=2)
    assert valid.termination == "budget_exhausted"
    (kept,) = explorer.report(valid)
    assert kept.result_tensor.storage_offset() == 3
    assert torch.equal(kept.result_tensor, x) and torch.equal(x, matrix())
    assert explorer.tracker.report().paths_attempted == 1
    assert len(tuple(strategy.history())) == 1


def test_fast_search_rank_order():
    """Explorer FR-1 D1.2. Exact ranks before and after partial suffix exhaustion."""
    types = (T.TRANSPOSE, T.CLONE, T.NARROW, T.EXPAND, T.VIEW)
    ordered = [
        tuple(reversed(suffix_first))
        for length in range(1, 6)
        for suffix_first in permutations(sorted(types), length)
    ]
    tracker = CoverageTracker(types, 5)
    tracker.register_original(inspect_tensor(matrix()))
    for removed in ([], ordered[::3], ordered[1::3], ordered[2::3]):
        for path in removed:
            tracker.record_path(lost(path))
        expected = [path for path in ordered if not tracker.is_seen(path)]
        assert [
            rank_path(tracker, types, 5, i) for i in range(len(expected))
        ] == expected
        with pytest.raises(ValueError):
            rank_path(tracker, types, 5, len(expected))


def test_fast_search_uniform_block_queries(monkeypatch):
    """Explorer D1.2. No child queries when the full permutation block is unseen."""
    tracker = CoverageTracker(tuple(T), 5)
    query = tracker.unseen_count
    calls = []

    def count(length, *, suffix=(), target=None):
        calls.append(suffix)
        return query(length, suffix=suffix, target=target)

    monkeypatch.setattr(tracker, "unseen_count", count)
    assert rank_path(tracker, tuple(T), 5, 81_215_199) == tuple(sorted(T)[-5:])
    assert len(calls) == 5


def test_fast_search_bandit_block_queries(monkeypatch):
    """Explorer D1.3. A fresh round needs just one count per (length, last)."""
    query = CoverageTracker.unseen_count
    calls = []

    def count(tracker, length, *, suffix=(), target=None):
        if suffix:
            calls.append((length, suffix))
        return query(tracker, length, suffix=suffix, target=target)

    monkeypatch.setattr(CoverageTracker, "unseen_count", count)
    explorer = PathExplorer(
        inspect_tensor(matrix()), tuple(T), BanditStrategy(42), 7, max_length=5
    )
    assert explorer.next_path() is not None
    assert len(calls) == 200
    assert set(calls) == {(length, (op,)) for length in range(1, 6) for op in T}


@pytest.mark.parametrize("depth", [1, 2, "full", "adaptive"])
def test_fast_search_bandit_matches_enumeration(monkeypatch, depth):
    """Explorer FR-1–3 E2E. Preserve paths, tie decisions, outcomes and posterior."""
    from mirage.mutation import explorer

    def run():
        a = matrix()
        strategy = BanditStrategy(42, suffix_depth=depth)
        search = PathExplorer(
            inspect_tensor(a),
            (T.CLONE, T.NARROW, T.TRANSPOSE, T.T),
            strategy,
            7,
            max_length=4,
            path_budget=12,
            parameter_budget=4,
        )
        while (path := search.next_path()) is not None:
            search.report(execute_path(a, path, parameter_budget=4))
        assert search.tracker.report().paths_attempted == 12
        return (
            search.guidance_decisions(),
            search.tracker.report(),
            tuple(strategy.history()),
        )

    def exhaustive(tracker, types, length, suffix, rank, *args, **kwargs):
        available = [
            path
            for path in permutations(types, length)
            if path[-len(suffix) :] == suffix and not tracker.is_seen(path)
        ]
        return sorted(available, key=lambda path: path[::-1])[rank]

    actual = run()
    monkeypatch.setattr(explorer, "_unrank", exhaustive)
    assert actual == run()


def test_fast_search_incremental_reports():
    """Coverage FR-0–3. Independently fold witnessed traces after each commit."""
    a = matrix()
    kinds = (T.NARROW, T.CLONE, T.TRANSPOSE, T.EXPAND)
    tracker = CoverageTracker(kinds, 3)
    tracker.register_original(inspect_tensor(a))
    snapshots = []
    attempted: list[set[tuple]] = [set(), set()]
    succeeded: list[set[tuple]] = [set(), set()]
    for path in (
        (T.NARROW,),
        (T.NARROW, T.EXPAND),
        (T.CLONE, T.NARROW),
        (T.TRANSPOSE, T.NARROW, T.CLONE),
        (T.EXPAND,),
    ):
        result = lost(path) if path == (T.EXPAND,) else execute_path(a, path)
        before = tracker.report()
        with pytest.raises(ValueError):
            tracker.record_path(replace(result, branches_used=result.branches_used + 1))
        assert tracker.report() == before
        tracker.record_path(result)
        for attempt in result.attempts:
            for i, trace in enumerate((attempt.backward, attempt.forward)):
                if not trace:
                    continue
                req = tracker.requirements_of(tuple(path[step.index] for step in trace))
                attempted[i].update(req)
                if attempt.failure is None:
                    succeeded[i].update(req)
        report = tracker.report()
        snapshots.append(report)
        for i, phase in enumerate((report.construction, report.forward)):
            for kind, total in (("node", 4), ("pair", 6), ("edge", 12)):
                assert getattr(phase, kind + "s_total") == total
                for label, seen in (
                    ("attempted", attempted[i]),
                    ("succeeded", succeeded[i]),
                ):
                    assert getattr(phase, kind + "s_" + label) == sum(
                        r[0] == kind for r in seen
                    )
    for i, snapshot in enumerate(snapshots, start=1):
        rows = snapshot.per_path
        assert snapshot.paths_attempted == len(rows) == i
        assert snapshot.paths_succeeded == sum(r.valid_candidates > 0 for r in rows)
        for total, field in (
            ("branches_used", "branches_used"),
            ("forward_calls", "forward_calls"),
            ("valid_candidates", "valid_candidates"),
            ("duplicate_keys", "duplicate_keys"),
            ("unique_representations", "new_keys"),
            ("unique_classes", "new_classes"),
        ):
            assert getattr(snapshot, total) == sum(getattr(row, field) for row in rows)
