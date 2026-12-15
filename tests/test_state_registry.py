"""Tensor Representation State Model FR-1–3 and Transformation Registry FR-1–5."""

from dataclasses import replace
from itertools import product
from operator import setitem
from typing import Any, cast

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from mirage.contracts import PathSpec, TensorRelationship
from mirage.contracts import TransformationType as T
from mirage.mutation.coverage import (
    representation_class,
    representation_hash,
    representation_key,
)
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.mutation.registry import (
    TRANSFORMATIONS,
    backward_construct,
    exact_equal,
    execute_forward,
    execute_path,
    prepare_source,
    validate_result,
)
from mirage.mutation.state import inspect_tensor, same_partition


def test_readonly_state_and_byte_relationships():
    """State FR-1, INV-1. Storage, identity and byte overlap are independent."""
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    col = x[:, 1]
    refs = {
        "again": col,
        "other": x[:, 0],
        "empty": x[0:0],
        "copy": col.clone(),
        "raw": x.view(torch.uint8)[:, 4:5],
    }
    before = x.clone()
    s = inspect_tensor(col, references=refs)
    refs.clear()
    assert s.stride == (3,) and s.storage_offset == 1
    assert s.storage_nbytes == 24 and s.is_view and not s.is_contiguous
    assert s.data_ptr_alignment == 4 and s.is_leaf and s.grad_fn_type is None
    assert s.relationships == {
        "again": TensorRelationship(True, True, True),
        "other": TensorRelationship(False, True, False),
        "empty": TensorRelationship(False, True, False),
        "copy": TensorRelationship(False, False, False),
        "raw": TensorRelationship(False, True, True),
    }
    with pytest.raises(TypeError):
        setitem(cast(Any, s.relationships), "bad", None)
    assert torch.equal(before, x)
    assert inspect_tensor(x[:, 0:1].expand(2, 4)).has_internal_overlap is True
    assert inspect_tensor(x[:, 0]).has_internal_overlap is False
    assert inspect_tensor(x[0:0]).has_internal_overlap is False
    assert inspect_tensor(torch.tensor(0.0)).shape == ()
    with pytest.raises(ValueError):
        inspect_tensor(x.to_sparse())
    with pytest.raises(TypeError):
        inspect_tensor(x, references={"bad": cast(Any, None)})


@given(st.integers(0, 4), st.integers(0, 4), st.integers(0, 5), st.integers(0, 5))
def test_internal_overlap(rows, cols, a, b):
    """State FR-1. Compare small arbitrary strides with exact address sets."""
    tensor = torch.empty(40).as_strided((rows, cols), (a, b))
    offsets = {i * a + j * b for i, j in product(range(rows), range(cols))}
    assert inspect_tensor(tensor).has_internal_overlap == (len(offsets) < rows * cols)


def test_partition_stronger_than_pairwise_and_gradient_snapshot():
    """State FR-1. Same flags and all ones still require the correct shared column."""
    a = torch.ones(2, 3, requires_grad=True)
    b = a.t().contiguous().t()
    original = {"x": a, "y": a[:, 1]}
    assert same_partition(original, {"x": b, "y": b[:, 1]})
    assert not same_partition(original, {"x": b, "y": b[:, 0]})
    state = inspect_tensor(b)
    assert state.requires_grad and not state.is_leaf and state.grad_fn_type
    assert a.grad is None and a.is_leaf
    assert inspect_tensor(
        torch.empty(1, 2, 3, 4).contiguous(memory_format=torch.channels_last)
    ).is_channels_last_contiguous
    assert inspect_tensor(
        torch.empty(1, 2, 3, 4, 5).contiguous(memory_format=torch.channels_last_3d)
    ).is_channels_last_3d_contiguous


def test_vocabulary_and_path_spec():
    """State FR-2–3. Canonical exact distinct sets, lengths 1 through 5."""
    assert len(T) == len(TRANSFORMATIONS) == 40
    assert set(T) == set(TRANSFORMATIONS)
    assert PathSpec((T.TRANSPOSE, T.NARROW)).transformations == (T.NARROW, T.TRANSPOSE)
    for bad in ((), (T.T, T.T), tuple(T)[:6]):
        with pytest.raises(ValueError):
            PathSpec(bad)
    with pytest.raises(TypeError):
        PathSpec(cast(Any, ("t",)))
    with pytest.raises(ValueError):
        execute_path(torch.ones(2), (T.T, T.T))


@pytest.mark.parametrize("kind", list(T))
def test_all_inverse_forward_pairs(kind):
    """Registry FR-2–4. A legal deterministic tuple must restore the desired values."""
    if kind == T.PIN_MEMORY and not torch.cuda.is_available():
        pytest.skip("Pinned memory needs a supported accelerator")
    a = torch.ones((2, 2))
    if kind in (T.CONJ, T.CONJ_PHYSICAL, T.RESOLVE_CONJ, T.VIEW_AS_COMPLEX):
        a = torch.complex(a, 2 * a)
    if kind == T.UNSQUEEZE:
        a = a.unsqueeze(1)
    if kind == T.RAVEL:
        a = a.reshape(-1)
    op = TRANSFORMATIONS[kind]
    assert op.transformation_type == kind
    choices = op.candidate_params(a)
    assert choices and choices == op.candidate_params(a)
    c, params = next(backward_construct(a, (kind,), parameter_budget=32))
    assert params[0] in choices
    b = execute_forward(prepare_source(c), (kind,), params)
    assert exact_equal(a, b)
    assert b.shape == a.shape and b.dtype == a.dtype
    if kind == T.PIN_MEMORY:
        assert b.is_pinned()


@pytest.mark.parametrize(
    ("budget", "offsets", "stop"),
    [
        (1, [], "budget_exhausted"),
        (2, [3], "budget_exhausted"),
        (3, [3, 6], "candidates_exhausted"),
    ],
)
def test_narrow_dfs_and_snapshot(budget, offsets, stop):
    """Registry FR-1–5 E2E. Complete last branch, never retain the original key."""
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    before = a.clone()
    result = execute_path(a, (T.NARROW,), parameter_budget=budget)
    assert result.has_success == bool(offsets) and result.termination == stop
    assert result.branches_used == len(result.attempts) == budget
    assert [c.state.storage_offset for c in result.candidates] == offsets
    assert [c.params[0]["start"] for c in result.candidates] == list(range(1, budget))
    assert [c.attempt_index for c in result.candidates] == list(range(1, budget))
    assert result.attempts[0].failure is not None
    assert result.attempts[0].failure.category == "validation_failed"
    for candidate in result.candidates:
        assert (
            candidate.state is result.attempts[candidate.attempt_index].candidate_state
        )
        assert torch.equal(candidate.result_tensor, a)
        assert candidate.result_tensor.untyped_storage() is not a.untyped_storage()
    if len(offsets) == 2:
        result.candidates[1].result_tensor.zero_()
        assert torch.equal(result.candidates[0].result_tensor, a)
    assert torch.equal(a, before) and a.storage_offset() == 0


def test_shared_ancestry_budget_and_phase_order():
    """Registry FR-1–4. One backward call is shared by two complete tuples."""
    a = torch.arange(6).reshape(2, 3)
    path = (T.NARROW, T.TRANSPOSE)
    partial = execute_path(a, path, parameter_budget=1)
    assert partial.termination == "budget_exhausted" and not partial.has_success
    assert [s.index for s in partial.attempts[0].backward] == [1]
    assert not partial.attempts[0].forward
    result = execute_path(a, path, parameter_budget=3)
    assert result.branches_used == 3 and len(result.attempts) == 2
    assert [a.shared_prefix for a in result.attempts] == [0, 1]
    assert result.attempts[0].backward[0] == result.attempts[1].backward[0]
    for attempt in result.attempts:
        assert [s.index for s in attempt.backward] == [1, 0]
        assert [s.index for s in attempt.forward] == [0, 1]
        assert attempt.source_state is not None and attempt.source_state.is_contiguous
    empty = execute_path(a, (T.UNSQUEEZE,))
    assert (
        empty.branches_used == 0
        and empty.attempts[0].failure is not None
        and empty.attempts[0].failure.category == "no_candidates"
    )


def test_alias_reconstruction():
    """Registry FR-1/4/5. Rebind repeated objects and distinct shared views."""
    a = torch.arange(6, dtype=torch.float64).reshape(2, 3).requires_grad_()
    peer = a[:, 1]
    result = execute_path(
        a, (T.TRANSPOSE,), references={"x2": a, "p": peer, "p2": peer}
    )
    (c,) = result.candidates
    assert c.state.stride == (1, 2) and c.state.requires_grad
    assert c.references["x2"] is c.result_tensor
    assert c.references["p"] is c.references["p2"]
    assert torch.equal(c.references["p"], peer)
    assert same_partition(
        {"x": a, "p": peer}, {"x": c.result_tensor, "p": c.references["p"]}
    )
    assert a.stride() == (3, 1) and a.grad is None
    with pytest.raises(ValueError):
        execute_path(
            a, (T.TRANSPOSE,), references={"bad": a.detach().view(torch.uint8)}
        )


def test_alias_resource_limit():
    """Registry FR-1. Interrupted alias reconstruction has its own termination."""
    a = torch.ones(2, 3)
    with using_policy(replace(SearchPolicy(), alias_storage_limit=2)):
        result = execute_path(a, (T.TRANSPOSE,), references={"col": a[:, 1]})
    assert result.termination == "resource_limit" and not result.has_success
    assert result.interruption is not None
    assert result.interruption.phase == "alias_reconstruction"


def test_exact_values_and_fingerprint():
    """Registry FR-5, Coverage FR-2. No tolerance, sign and component-wise NaNs."""
    nan = float("nan")
    a = torch.tensor([0.0, nan, float("inf")])
    assert exact_equal(a, a.clone())
    for b in (
        [-0.0, nan, float("inf")],
        [0.0, nan, -float("inf")],
        [nan, 0.0, float("inf")],
    ):
        assert not exact_equal(a, torch.tensor(b))
    assert not exact_equal(torch.tensor(complex(nan, 1)), torch.tensor(complex(nan, 2)))
    c = torch.tensor(complex(1, 2))
    assert exact_equal(c, torch.conj(c.conj_physical()))
    state = inspect_tensor(a)
    changed = replace(state, is_leaf=False, grad_fn_type="leaf", storage_nbytes=100)
    assert representation_key(state) == representation_key(changed)
    assert representation_hash(state) == representation_hash(changed)
    assert representation_class(state) == representation_class(changed)
    assert representation_class(
        replace(state, storage_offset=3)
    ) == representation_class(replace(state, storage_offset=6))
    assert not validate_result(
        a,
        a.detach().requires_grad_(),
        original_state=state,
        state=replace(state, requires_grad=True, is_view=True),
    )


def test_crash_preserves_first_branch(monkeypatch):
    """Registry FR-1. A crash after one success preserves that candidate and trace."""
    original = type(TRANSFORMATIONS[T.NARROW]).apply

    def crashing(self, tensor, params):
        if params.get("start") == 2:
            raise RuntimeError("injected")
        return original(self, tensor, params)

    monkeypatch.setattr(type(TRANSFORMATIONS[T.NARROW]), "apply", crashing)
    result = execute_path(torch.arange(6).reshape(2, 3), (T.NARROW,))
    assert result.termination == "crashed" and result.has_success
    assert (
        result.interruption is not None
        and result.interruption.phase == "forward"
        and result.interruption.failed_step == 0
    )
    assert result.candidates[0].state.storage_offset == 3
    assert result.attempts[-1].forward[-1].after is None


def test_interrupted_operation_vs_storage_error(monkeypatch):
    """Registry FR-1. Keep earlier evidence on interruption and propagate sink failures."""
    from mirage.mutation.registry import RegistryHooks, registry_hooks

    cls = type(TRANSFORMATIONS[T.NARROW])
    original = cls.apply

    def interrupt(self, x, params):
        if params["start"] == 2:
            raise InterruptedError("fixture stop")
        return original(self, x, params)

    monkeypatch.setattr(cls, "apply", interrupt)
    x = torch.arange(6).reshape(2, 3)
    result = execute_path(x, (T.NARROW,))
    assert result.termination == "environment" and result.has_success
    assert len(result.candidates) == 1 and result.candidates[0].attempt_index == 1
    assert result.interruption is not None and result.interruption.failed_step == 0

    def conflict(*args):
        raise ValueError("checkpoint conflict")

    with (
        pytest.raises(ValueError, match="checkpoint conflict"),
        registry_hooks(RegistryHooks(conflict, lambda *args: None)),
    ):
        execute_path(x, (T.NARROW,))

    def disk(*args):
        raise InterruptedError("disk")

    with (
        pytest.raises(InterruptedError, match="disk"),
        registry_hooks(RegistryHooks(disk, lambda *args: None)),
    ):
        execute_path(x, (T.NARROW,))


@pytest.mark.parametrize(
    "mode",
    [
        "transposed",
        "bool",
        "int",
        "complex",
        "scalar",
        "signed",
        "channels",
        "empty",
        "expanded",
        "negative",
    ],
)
def test_small_layout_matrix(mode):
    """Registry FR-1–5. Unsupported shapes are ordinary failures, valid paths preserve exact values."""
    x = torch.arange(6.0).reshape(2, 3)
    x = {
        "transposed": x.t(),
        "bool": x.bool(),
        "int": x.to(torch.int32),
        "complex": torch.complex(x, x + 1).conj(),
        "scalar": torch.tensor(5.0),
        "signed": torch.tensor([[0.0, -0.0, float("nan")], [1.0, 2.0, float("inf")]]),
        "channels": torch.ones(2, 3, 2, 2).contiguous(
            memory_format=torch.channels_last
        ),
        "empty": torch.empty(3, 0),
        "expanded": x[:, :1].expand(2, 3),
        "negative": torch._neg_view(x),
    }[mode]
    old = x.clone()
    prior = inspect_tensor(x)
    for op in T:
        r = execute_path(x, (op,), parameter_budget=3)
        assert r.termination != "crashed", (op, r.interruption)
        assert (
            r.branches_used <= 3 and inspect_tensor(x) == prior and exact_equal(x, old)
        )
        for candidate in r.candidates:
            t = candidate.result_tensor
            assert exact_equal(t, x) and representation_key(
                inspect_tensor(t)
            ) != representation_key(prior)
            assert t.requires_grad == x.requires_grad
            assert (
                not inspect_tensor(t, references={"x": x})
                .relationships["x"]
                .shares_storage
            )


@pytest.mark.parametrize("n", [0, 1])
def test_logical_digest_degenerate_stride(n):
    """Milestone FR-1/2. Degenerate dimensions permit arbitrary strides at the API boundary."""
    from mirage.mutation.state import logical_digest

    data = torch.tensor([2.0])
    old = logical_digest(data[:n])
    for step in (0, 2, 5):
        view = data.as_strided((n,), (step,))
        assert logical_digest(view) == old


@pytest.mark.parametrize(("start", "length"), [(0, 5), (0, -1), (3, 1), (-4, 1)])
def test_invalid_narrow_interval(start, length):
    """Registry FR-4. Known invalid intervals raise ValueError before replay."""
    x = torch.arange(3)
    with pytest.raises(ValueError):
        execute_forward(x, (T.NARROW,), ({"dim": 0, "start": start, "length": length},))
    assert torch.equal(x, torch.arange(3))


@pytest.mark.parametrize(("start", "length"), [(0, 3), (-1, 1), (3, 0)])
def test_valid_narrow_boundary(start, length):
    """Registry FR-4. Keep legal negative starts and empty boundary intervals."""
    x = torch.arange(3)
    y = execute_forward(x, (T.NARROW,), ({"dim": 0, "start": start, "length": length},))
    assert torch.equal(y, x.narrow(0, start, length))
    assert y.untyped_storage() is x.untyped_storage()
