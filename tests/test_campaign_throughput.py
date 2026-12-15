"""Parallel INV-1/4 and Explorer D1. Identical results with less host work."""

import random
from dataclasses import replace
from functools import partial

import pytest
import torch

from mirage.contracts import TransformationType as T
from mirage.contracts import seed_for
from mirage.mutation import explorer
from mirage.mutation.explorer import BanditStrategy, PathExplorer
from mirage.mutation.registry import execute_path
from mirage.mutation.state import exact_equal, inspect_tensor
from mirage.storage.journal import FileJournal
from mirage.storage.wire import pack, unpack
from tests.test_search import matrix


def test_one_round_one_report(monkeypatch):
    """Explorer D1.3. Read the current pre-issue count once for all fresh suffixes."""
    strategy = BanditStrategy(42)
    trial = PathExplorer(inspect_tensor(matrix()), tuple(T), strategy, 17, max_length=5)
    calls = []
    old = explorer._View.report

    def report(self):
        calls.append(1)
        return old(self)

    monkeypatch.setattr(explorer._View, "report", report)
    assert strategy.propose(trial._ctx)
    assert len(calls) == 1


@pytest.mark.parametrize("seed", [-(1 << 250), 42])
def test_round_streams_use_entire_digest(seed):
    """Explorer D1. Preserve independent canonical UTF-8 streams, including long seeds."""
    trial = PathExplorer(
        inspect_tensor(matrix()), tuple(T), BanditStrategy(seed), 2**255 + 17
    )
    draw = explorer._round_rng(trial._ctx, seed)
    for purpose, coords in [
        ("suffix-rank", (2, T.T)),
        ("score-ties", ()),
        ("split", (3, (T.T, T.NARROW))),
        ("dirichlet", (5, tuple(T)[:5])),
        ('escaped "\\\u2603', (2, (T.CLONE, T.T))),
    ]:
        expected = random.Random(seed_for(seed, trial._ctx.seed, 0, purpose, coords))
        stream = draw(purpose, *coords)
        assert stream.getstate() == expected.getstate()
        assert [stream.random() for _ in range(4)] == [
            expected.random() for _ in range(4)
        ]
        assert draw(purpose, *coords).getstate() != stream.getstate()


@pytest.mark.parametrize("depth", [1, 2, "full", "adaptive"])
def test_round_history_matches_independent_seeds(depth, monkeypatch):
    """Explorer FR-1–3 E2E. Compare previews, learned choices, coverage and both ties."""

    def run():
        x = matrix()
        strategy = BanditStrategy(42, suffix_depth=depth)
        trial = PathExplorer(
            inspect_tensor(x),
            (T.TRANSPOSE, T.T, T.CLONE, T.NARROW, T.EXPAND),
            strategy,
            96,
            max_length=5,
            path_budget=18,
            parameter_budget=7,
        )
        issued = []
        while proposal := trial.next_target():
            assert proposal == trial.next_target()
            path = trial.next_path()
            assert path and path == proposal.path
            issued.append(path)
            trial.report(execute_path(x, path, parameter_budget=7))
        assert len(issued) == 18
        return (
            issued,
            trial.guidance_decisions(),
            trial.tracker.report(),
            tuple(strategy.history()),
        )

    actual = run()
    monkeypatch.setattr(
        explorer, "_round_rng", lambda ctx, seed: partial(explorer._rng, ctx, seed)
    )
    assert run() == actual


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ],
)
def test_strided_exact_positive_shortcut(dtype, monkeypatch):
    """Registry validation. A positive bitwise proof needs no extra masks or scalar reads."""
    x = (
        torch.tensor([0.0, -0.0, 1.0, float("nan"), 2.0, float("inf")], dtype=dtype)
        .reshape(3, 2)
        .t()
    )
    a = x.conj() if x.is_complex() else x._neg_view()
    b = a.resolve_neg().resolve_conj().contiguous().clone()
    assert exact_equal(a, b)
    monkeypatch.setattr(
        torch.Tensor, "isnan", lambda _: pytest.fail("unexpected fallback")
    )
    assert exact_equal(a, b)
    assert exact_equal(a[:0], b[:0])
    assert exact_equal(a[0, 1], b[0, 1])


def test_equality_must_check_zero_sign_and_nan_components():
    """Registry FR-1. Different NaN payloads can match. A signed-zero change cannot."""
    x = torch.tensor([0x7FC00001, 0, 0x7FC00001, 0x3F800000], dtype=torch.int32).view(
        torch.complex64
    )
    y = x.clone()
    y.view(torch.int32)[0] += 2
    assert exact_equal(x, y)
    y.imag[0] = -0.0
    assert not exact_equal(x, y)
    y.imag[0] = 0.0
    y.imag[1] = float("nan")
    assert not exact_equal(x, y)
    assert not exact_equal(x, y.real)
    assert not exact_equal(x, y[1:])


@pytest.mark.parametrize("mode", ["scalar", "view", "empty", "grad", "complex"])
def test_state_wire_is_bounded_and_complete(mode, tmp_path):
    """Parallel D4/FR-6. Keep every state field, relationships and historical records."""
    base = torch.arange(12.0).reshape(3, 4)
    x = {
        "scalar": base[1, 2],
        "view": base.t()[1:],
        "empty": base[:0],
        "grad": (base.clone().requires_grad_() * 2).t(),
        "complex": base.to(torch.complex64).conj(),
    }[mode]
    state = inspect_tensor(x, references={"other": base, "self": x})
    unknown = replace(
        state, data_ptr_alignment="undetermined", has_internal_overlap="undetermined"
    )
    record = {"event": "attempt", "after": state, "other": unknown}
    old = pack(record, compact=True)
    current = pack(record, streaming=True)
    assert unpack(old) == unpack(current) == record
    assert len(current) < len(old) * 0.55
    key = ("exploration", "attempt", "0")
    with FileJournal(tmp_path, "a", streaming=True) as writer:
        writer.commit(key, record)
    with FileJournal(tmp_path, "b") as writer:
        assert writer.load(key) == record
        writer.commit(key, record)
        with pytest.raises(ValueError, match="conflict"):
            writer.commit(
                key, {**record, "after": replace(state, is_view=not state.is_view)}
            )


@pytest.mark.parametrize("streaming", [False, True])
def test_decoded_relationships_are_readonly(streaming):
    """State FR-1 and Parallel FR-6. Recovered relationships remain immutable."""
    x = matrix()
    state = inspect_tensor(x, references={"self": x})
    restored = unpack(pack(state, streaming=streaming))
    assert restored == state
    with pytest.raises(TypeError):
        restored.relationships["self"] = state.relationships["self"]


def test_vocabulary_encoded_once_per_snapshot():
    """Parallel FR-6. Factor the exact enum vocabulary without conflating ordinary strings."""
    vocab = tuple(T)
    changed = tuple(reversed(vocab))
    data = tuple((i, tuple(iter(vocab)), tuple(vocab[: i % 5 + 1])) for i in range(128))
    mixed = (
        vocab,
        changed,
        vocab,
        tuple(t.value for t in vocab),
        (*vocab[:-1], vocab[-1].value),
        (),
        data,
    )
    payload = pack(mixed, streaming=True)
    restored = unpack(payload)
    assert restored == mixed
    assert all(type(k) is T for k in restored[0] + restored[1] + restored[2])
    assert all(type(k) is str for k in restored[3])
    assert type(restored[4][-1]) is str and type(restored[4][0]) is T
    assert all(type(k) is T for _, v, path in restored[-1] for k in v + path)
    assert pack(restored, streaming=True) == payload
    assert len(payload) < len(pack(mixed, compact=True)) * 0.2


def test_strategy_roundtrip_between_primaries(tmp_path):
    """E2E Parallel FR-6/INV-4. Resume learning from the same full snapshot, with an unchanged digest."""
    from mirage.contracts import MutationConfig
    from mirage.mutation.engine import Engine
    from mirage.storage.events import bind_search

    primary = ("args", 0)
    seed = 42
    config = MutationConfig(seed=309, path_budget=18, parameter_budget=5, max_length=5)
    a = Engine(strategy_seed=seed)
    x = matrix()
    with (
        FileJournal(tmp_path, "first", streaming=True) as journal,
        bind_search(journal, "item", "cpu", "0"),
    ):
        a.mutate({primary: x}, primary, config)
    saved = a.export_strategy_state()
    with FileJournal(tmp_path, "next") as journal:
        resumed = Engine(strategy_seed=seed)
        with bind_search(journal, "item", "cpu", "0"):
            resumed.mutate({primary: x}, primary, config)
        assert resumed.export_strategy_state() == saved
    new = replace(config, seed=423)
    left = a.mutate({primary: x}, primary, new)
    right = resumed.mutate({primary: x}, primary, new)
    assert tuple(left.attempts) == tuple(right.attempts)
    assert left.report == right.report and left.guidance == right.guidance
    assert a.export_strategy_state() == resumed.export_strategy_state()
