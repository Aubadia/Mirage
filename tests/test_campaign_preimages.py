"""Registry FR-1–5. Prove common preimages without a tensor-sized index sort."""

from itertools import product
from typing import cast

import pytest
import torch

from mirage.contracts import TransformationType as T
from mirage.mutation.groups import Inapplicable, ResourceLimit
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.mutation.registry import execute_path
from mirage.mutation.state import exact_equal
from mirage.mutation.transformations import TRANSFORMATIONS


def _verify(base, y, alias):
    """Reference solution in logical order, including padding and NaN bits."""
    seen = set()
    truth = torch.zeros_like(base).view(-1)
    for idx in product(*(range(n) for n in y.shape)):
        address = alias.storage_offset() + sum(
            i * s for i, s in zip(idx, alias.stride(), strict=True)
        )
        if address not in seen:
            truth[address] = y[idx]
            seen.add(address)
    assert exact_equal(alias, y)
    assert torch.equal(base.view(-1).view(torch.uint8), truth.view(torch.uint8))


def _no_sort(*args, **kwargs):
    pytest.fail("unexpected full-buffer index sort")


@pytest.mark.parametrize("kind", [T.AS_STRIDED, T.UNFOLD])
@pytest.mark.parametrize("shape", [(4, 3), (2, 3, 4), (1, 3, 1, 2), (2, 0, 3)])
def test_preimages_match_first_assignment(kind, shape, monkeypatch):
    """FR-2/4. All generated disjoint, overlapping and broadcast windows, including holes."""
    op = TRANSFORMATIONS[kind]
    y = torch.ones(shape).transpose(0, 1)
    y = y._neg_view()
    orig = y.clone()
    monkeypatch.setattr(torch.Tensor, "argsort", _no_sort)
    for params in op.candidate_params(y):
        base = op.construct_preimage(y, params)
        _verify(base, y, op.apply(base, params))
        assert exact_equal(orig, y)
        assert y.is_neg()


@pytest.mark.parametrize("kind", [T.AS_STRIDED, T.UNFOLD])
def test_preimage_conflicting_cells(kind, monkeypatch):
    """FR-4. Signed zero conflicts, matching NaNs keep the first bit pattern."""
    values = (
        torch.tensor([0, 0x7FC00001, 0x7FC00002, 0], dtype=torch.int32)
        .view(torch.float32)
        .reshape(2, 2)
    )
    op = TRANSFORMATIONS[kind]
    if kind == T.AS_STRIDED:
        values = values.t().contiguous()
        values[0, 0] = values[1, 0] = 0.0
        values.view(torch.int32)[:, 1] = torch.tensor([0x7FC00001, 0x7FC00002])
        params = {"size": (2, 2), "stride": (0, 1), "storage_offset": 1, "fill": 0}
        conflict = (1, 0)
    else:
        params = {"dimension": 0, "size": 2, "step": 1, "input_shape": (3,), "fill": 0}
        values[0, 1] = values[1, 0] = 0.0
        conflict = (1, 0)
    monkeypatch.setattr(torch.Tensor, "argsort", _no_sort)
    base = op.construct_preimage(values, params)
    _verify(base, values, op.apply(base, params))
    values[conflict] = -0.0
    with pytest.raises(Inapplicable, match="conflicting"):
        op.construct_preimage(values, params)
    if kind == T.UNFOLD:
        values.view(torch.int32)[0, 1] = 0x7FC00001
        values.view(torch.int32)[1, 0] = 0x7FC00002
        base = op.construct_preimage(values, params)
        _verify(base, values, op.apply(base, params))


def test_irregular_overlapping_strides_and_limits():
    """FR-4/5. General overlapping maps still honor conflicts and per-operation bounds."""
    op = TRANSFORMATIONS[T.AS_STRIDED]
    params = {"size": (2, 2), "stride": (1, 1), "storage_offset": 2, "fill": 0}
    y = torch.tensor([[1, 2], [2, 3]])
    base = op.construct_preimage(y, params)
    _verify(base, y, op.apply(base, params))
    y[1, 0] = 5
    with pytest.raises(Inapplicable, match="conflicting"):
        op.construct_preimage(y, params)
    with using_policy(SearchPolicy(preimage_limit=3)), pytest.raises(ResourceLimit):
        op.construct_preimage(y, params)


@pytest.mark.parametrize("kind", [T.AS_STRIDED, T.UNFOLD])
def test_path_attempts_preserve_charged_order(kind, monkeypatch):
    """E2E FR-1–5. Distinct values fail only at colliding positions, in DFS order."""
    x = torch.arange(24).view(2, 3, 4).transpose(0, 1)
    choices = TRANSFORMATIONS[kind].candidate_params(x)
    monkeypatch.setattr(torch.Tensor, "argsort", _no_sort)
    result = execute_path(x, (kind,), parameter_budget=32)
    assert result.termination == "candidates_exhausted"
    assert result.branches_used == len(choices)
    assert [a.backward[0].params for a in result.attempts] == choices
    for trace, p in zip(result.attempts, choices, strict=True):
        overlap = (
            0 in cast(tuple[int, ...], p["stride"])
            if kind == T.AS_STRIDED
            else cast(int, p["step"]) < cast(int, p["size"])
        )
        if overlap:
            assert trace.failure and trace.failure.phase == "backward"
            assert trace.failure.category == "inapplicable" and not trace.forward
        else:
            assert trace.forward[0].after is not None
    assert result.candidates
    assert all(exact_equal(v.result_tensor, x) for v in result.candidates)


@pytest.mark.parametrize("axis,step", [(0, 1), (1, 1), (1, 2), (2, 3), (2, 4)])
def test_unfold_multiaxis_positions(axis, step, monkeypatch):
    """FR-4. Preserve non-constant windows and zero-filled gaps on any axis."""
    original = torch.arange(6 * 7 * 8).reshape(6, 7, 8).to(torch.complex64)
    y = torch.complex(original.real, original.real).conj().unfold(axis, 3, step)
    params = {
        "dimension": axis,
        "size": 3,
        "step": step,
        "input_shape": tuple(original.shape),
        "fill": 0,
    }
    op = TRANSFORMATIONS[T.UNFOLD]
    monkeypatch.setattr(torch.Tensor, "argsort", _no_sort)
    base = op.construct_preimage(y, params)
    _verify(base, y, op.apply(base, params))


@pytest.mark.parametrize(
    "axis,step,width",
    [(-1, 1, 4), (-2, 1, 3), (-1, 2, 4), (0, 0, 2), (1, 1, -1), (0, 1, 8), (2, 1, 3)],
)
def test_supplied_unfold_axis_and_bounds(axis, step, width):
    """Registry FR-2/4. A supplied axis is relative to the base, including negative axes."""
    base = torch.arange(30).reshape(5, 6)
    op = TRANSFORMATIONS[T.UNFOLD]
    params = {
        "dimension": axis,
        "size": width,
        "step": step,
        "input_shape": tuple(base.shape),
        "fill": 0,
    }
    if step <= 0 or width < 0 or width > 5 or axis == 2:
        with pytest.raises(ValueError):
            op.construct_preimage(torch.ones((5, 6, 2)), params)
    else:
        y = base.unfold(axis, width, step)
        actual = op.construct_preimage(y, params)
        _verify(actual, y, op.apply(actual, params))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("kind", [T.AS_STRIDED, T.UNFOLD])
def test_lazy_complex_signed_zero_in_strided_preimage(kind, dtype, monkeypatch):
    """FR-2/4. Materializing into holes must preserve each resolved component."""
    x = torch.arange(1, 37).to(dtype).reshape(36, 1)
    y = torch.neg(x)._neg_view()
    expected = y.resolve_conj().resolve_neg()
    op = TRANSFORMATIONS[kind]
    if kind == T.AS_STRIDED:
        params = {"size": (36, 1), "stride": (2, 2), "storage_offset": 1, "fill": 0}
    else:
        params = {"dimension": 0, "size": 1, "step": 2, "input_shape": (71,), "fill": 0}
    monkeypatch.setattr(torch.Tensor, "argsort", _no_sort)
    base = op.construct_preimage(y, params)
    actual = op.apply(base, params)
    assert torch.equal(actual.imag.signbit(), expected.imag.signbit())
    assert exact_equal(expected, actual)
    assert y.is_neg() and not base.is_neg()
    assert torch.equal(x.real.reshape(-1), torch.arange(1, 37))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("kind", [T.AS_STRIDED, T.UNFOLD])
def test_ordered_path_resolving_negative_complex_values(kind, dtype):
    """FR-1/4/5. Replay the gapped branches including their zero signs and order."""
    from mirage.mutation.registry import execute_forward, prepare_source

    x = torch.arange(1, 37).to(dtype).reshape(36, 1)
    saved = x.clone()
    path = (kind, T.T, T.RESOLVE_NEG) if kind == T.AS_STRIDED else (kind, T.RESOLVE_NEG)
    result = execute_path(x, path)
    hits = [
        c
        for c in result.candidates
        if c.params[0].get("stride") == (72, 2) or c.params[0].get("step") == 2
    ]
    assert [c.attempt_index for c in hits] == ([2, 3] if kind == T.AS_STRIDED else [1])
    for c in hits:
        trace = result.attempts[c.attempt_index]
        assert [s.index for s in trace.forward] == list(range(len(path)))
        assert trace.failure is None and c.state.stride != x.stride()
        assert exact_equal(x, c.result_tensor)
        preimage = x.clone()
        for op, arg in reversed(list(zip(path, c.params, strict=True))):
            preimage = TRANSFORMATIONS[op].construct_preimage(preimage, arg)
        replayed = execute_forward(prepare_source(preimage), path, c.params)
        assert exact_equal(c.result_tensor, replayed)
        assert replayed.stride() == c.state.stride
    assert exact_equal(x, saved) and not x.is_neg()


@pytest.mark.parametrize("fresh", [False, True])
def test_pin_preserves_existing_storage_and_zeros_new_holes(fresh, monkeypatch):
    """FR-2/4. Backend copies only logical entries. Zero gaps only on new storage."""
    x = torch.tensor([1.0, 83.0, -0.0])
    view = x[::2]

    def pin(t):
        if not fresh:
            return t
        dst = torch.full((3,), 42.0)[::2]
        return dst.copy_(t)

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    out = TRANSFORMATIONS[T.PIN_MEMORY].apply(view, {})
    assert exact_equal(out, view) and out.stride() == (2,)
    assert out.as_strided((3,), (1,), 0)[1].item() == (0.0 if fresh else 83.0)
    assert x[1].item() == 83.0


@pytest.mark.parametrize("native", [False, True])
def test_pin_padding_on_select_and_absolute_offset_replay(native, monkeypatch):
    """FR-4/5. Replay reads an absolute offset between two pinned values."""
    from mirage.mutation.registry import execute_forward

    if native and not torch.cuda.is_available():
        pytest.skip("native pinning requires CUDA")
    if not native:

        def pin(t):
            return torch.ones(3, dtype=t.dtype)[::2].copy_(t)

        monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    x = torch.zeros((2, 2), dtype=torch.bool)
    path = (T.SELECT, T.PIN_MEMORY, T.AS_STRIDED, T.FLATTEN, T.BROADCAST_TO)
    params = (
        {"dim": 1, "index": 0},
        {},
        {"size": (1, 1), "stride": (1, 1), "storage_offset": 1},
        {"start_dim": 0, "end_dim": 1},
        {"shape": (18,)},
    )
    y = execute_forward(x, path, params)
    assert y.shape == (18,) and y.stride() == (0,) and y.storage_offset() == 1
    assert not y.any() and not x.any()
    if native:
        assert y.is_pinned()


@pytest.mark.parametrize("kind", [T.AS_STRIDED, T.UNFOLD])
def test_transposed_lazy_values_preserve_first_assignment(kind):
    """FR-2/4. Match row-major first assignment including its logical value check."""
    x = torch.arange(1, 37).to(torch.complex64).reshape(12, 3).t()
    y = torch.neg(x)._neg_view()
    op = TRANSFORMATIONS[kind]
    params = op.candidate_params(y)[0]
    # A reference gather follows the original logical enumeration. A backend
    # may change zero signs while materializing a non-contiguous negative view.
    values = y.reshape(-1)[torch.arange(y.numel())].reshape(y.shape)
    if exact_equal(values, y):
        base = op.construct_preimage(y, params)
        assert exact_equal(op.apply(base, params), values)
    else:
        with pytest.raises(Inapplicable):
            op.construct_preimage(y, params)
    assert y.is_neg() and not y.is_contiguous()


def test_pin_does_not_clear_alias_storage(monkeypatch):
    """FR-4/5. A new tensor object may retain the caller's backing allocation."""
    data = torch.tensor([4.0, -7.0, -0.0])
    x = data[::2]
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t.detach())
    out = TRANSFORMATIONS[T.PIN_MEMORY].apply(x, {})
    assert out is not x and out.untyped_storage()._cdata == x.untyped_storage()._cdata
    assert out.stride() == (2,) and exact_equal(out, x)
    assert data[1].item() == -7.0
