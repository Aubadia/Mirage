"""Parallel FR-3: portable immutable inputs independent of search RNG."""

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from mirage.centaur.adapter import CentaurBindings, using_centaur
from mirage.centaur.corpus import freeze_corpus, frozen_cases
from mirage.storage.wire import pack, unpack


def test_typed_alias_roundtrip():
    """FR-3, Milestone INV-10. Preserve views, lazy bits and repeated objects."""
    x = torch.tensor([1 + 2j, 3 + 4j])
    y = x.conj()[1:]
    saved = pack({"x": x, "y": y, "again": x, "z": torch.empty(0)})
    out = unpack(saved)
    assert out["x"] is out["again"] and out["y"].is_conj()
    assert out["y"].untyped_storage() is out["x"].untyped_storage()
    assert out["y"].storage_offset() == 1 and out["y"].item() == 3 - 4j
    assert out["z"].numel() == 0


def test_numpy_array_roundtrip():
    """FR-3. Portable numeric values preserve sharing and nonstandard strides."""
    np = pytest.importorskip("numpy")
    x = np.arange(10, dtype=np.int32)
    data = unpack(pack([x, x[::-2], x, np.dtype("float32"), np.float64(2), np.int32]))
    assert data[0] is data[2] and np.shares_memory(data[0], data[1])
    assert np.array_equal(data[1], x[::-2]) and data[1].strides == x[::-2].strides
    assert (
        data[3] == np.dtype("float32")
        and isinstance(data[4], np.float64)
        and data[5] is np.int32
    )


def test_sequential_seeded_concretization(tmp_path):
    """FR-3 E2E. Sample only after complete in-order preparation, preserve signature and seed."""
    np = pytest.importorskip("numpy")
    api = "torch.matmul"
    src = tmp_path / "input"
    src.mkdir()
    (src / f"{api}.jsonl").write_text(
        "".join(
            json.dumps({"abstract": [1, 2, 3], "seed": s, "suffix": 1}) + "\n"
            for s in (73, 74, 75)
        )
    )
    calls = []

    def concrete(abstract, sig, rng):
        calls.append(sig)
        return {"x": rng.uniform(size=(2, 3))}

    bindings = CentaurBindings(
        None,
        SimpleNamespace(get_signature=lambda api, lib, suffix: {"suffix": suffix}),
        SimpleNamespace(concretize_input=concrete),
    )
    with using_centaur(bindings):
        index = freeze_corpus([api], src, tmp_path / "frozen")
        cases = list(frozen_cases(index, api, indices=[0, 2]))
    assert calls == [{"suffix": 1}] * 3
    assert len({c.corpus_id for c in cases}) == 2
    assert np.array_equal(
        cases[1].input_dict["x"], np.random.default_rng(75).uniform(size=(2, 3))
    )


def test_repeated_portable_freezing():
    """Parallel FR-3. Each load, branch copy and replay keeps one NumPy buffer."""
    np = pytest.importorskip("numpy")
    x = np.arange(9, dtype="int32")
    data = [x[:4], x[1:], x[::-2], x[:4]]
    for _ in range(3):
        data = unpack(pack(data))
        assert all(np.shares_memory(data[0], y) for y in data[1:])
        assert np.array_equal(data[2], x[::-2]) and data[2].strides == (-8,)
    data[0][2] = 11
    assert data[1][1] == data[2][-2] == data[3][2] == 11


def test_empty_offset_roundtrip():
    """Parallel FR-3. Empty views may carry an offset past the last address."""
    empty = torch.ones(1).as_strided((0,), (1,), 8)
    restored = unpack(pack(empty))
    assert (
        restored.storage_offset() == 8 and restored.numel() == 0 and restored._is_view()
    )


def test_portable_gate_inputs():
    """Milestone D1. Gate both workers on the same serialized concrete fixture."""
    np = pytest.importorskip("numpy")
    from mirage.cluster import environment
    from mirage.storage.wire import sha

    case, fingerprint = environment._fixture()
    assert case.api == "torch.matmul" and case.input_dict["out"] is None
    assert fingerprint == sha(pack(case))
    assert np.array_equal(
        case.input_dict["input"], np.arange(6, dtype="float32").reshape(2, 3)
    )
    assert np.array_equal(
        case.input_dict["other"], np.arange(6, dtype="float32").reshape(3, 2)
    )
    cast(Any, case.input_dict["input"])[0, 0] = 42
    second, check = environment._fixture()
    assert check == fingerprint and cast(Any, second.input_dict["input"])[0, 0] == 0


@pytest.mark.parametrize("kind", ["torch", "numpy", "mixed"])
def test_reject_overlapping_external_wrappers(kind):
    """Parallel FR-3. Sharing not reconstructible from object roots must never disappear."""
    buf = bytearray(64)
    if kind != "torch":
        np = pytest.importorskip("numpy")

    def array(offset, backend):
        if backend == "torch":
            return torch.frombuffer(buf, dtype=torch.float32, count=8, offset=offset)
        return np.frombuffer(buf, dtype="float32", count=8, offset=offset)

    x = array(0, "torch" if kind == "mixed" else kind)
    y = array(4, kind)
    with pytest.raises(ValueError, match="overlap"):
        pack((x, y))
    separate = array(32, kind)
    a, b = unpack(pack((x, separate)))
    assert len(a) == len(b) == 8


def test_storage_aware_repeated_references_are_still_valid():
    """Parallel FR-3. Shared typed storage and disjoint wrappers remain portable."""
    raw = torch.arange(10, dtype=torch.int32)
    first = raw[2:6]
    saved = unpack(pack((first, raw[3:5], first, raw.view(torch.uint8))))
    assert saved[0] is saved[2]
    assert all(t.untyped_storage() is saved[0].untyped_storage() for t in saved)
    saved[0][1] = 300
    assert saved[1][0] == 300


def test_portable_partial_typed_storage():
    """Parallel FR-3. A typed view need not cover the final byte of its allocation."""
    raw = torch.arange(9, dtype=torch.uint8)
    view = raw[:8].view(torch.float32)[1:]
    restored, alias, again = unpack(pack((view, raw, view)))
    assert restored is again and restored.dtype == view.dtype
    assert restored.storage_offset() == 1 and restored.stride() == view.stride()
    assert restored.untyped_storage() is alias.untyped_storage()
    assert restored.untyped_storage().nbytes() == 9
    assert torch.equal(alias, raw) and torch.equal(restored, view)


def test_freeze_partial_typed_storage(tmp_path):
    """Parallel FR-3 E2E. Frozen concrete input loads with exact bytes and shape."""
    pytest.importorskip("numpy")
    api = "torch.neg"
    (tmp_path / f"{api}.jsonl").write_text('{"abstract": [], "seed": 1}\n')
    raw = torch.arange(9, dtype=torch.uint8)
    x = raw[:8].view(torch.float32)
    bindings = CentaurBindings(
        None,
        SimpleNamespace(get_signature=lambda *args, **kwargs: {}),
        SimpleNamespace(concretize_input=lambda *args: {"input": x}),
    )
    with using_centaur(bindings):
        index = freeze_corpus([api], tmp_path, tmp_path / "frozen")
    (case,) = frozen_cases(index, api)
    assert case.api == api and pack(case.input_dict) == pack({"input": x})


def test_recorded_dtype_bool_roundtrip():
    """Parallel FR-3. Centaur dtype metadata distinguishes bool from a truth value."""
    np = pytest.importorskip("numpy")
    values = unpack(pack([bool, False, np.bool_, np.dtype(bool)]))
    assert values[0] is bool and values[1] is False
    assert values[2] is np.bool_ and values[3] == np.dtype(bool)


def test_recorded_dtype_rejects_unrelated_types():
    """Parallel FR-3. Portable metadata does not admit arbitrary class objects."""
    with pytest.raises(TypeError):
        pack(dict)


def test_recorded_dtype_freeze_and_replay(tmp_path):
    """Parallel FR-3 E2E. Freeze the recorded linspace dtype, seed and signature."""
    np = pytest.importorskip("numpy")
    api = "torch.linspace"
    (tmp_path / f"{api}_torch_inputs.pkl").touch()
    abstract = {"dtype": [[bool], [12], [bool, bool]]}
    bindings = CentaurBindings(
        SimpleNamespace(read_pkl=lambda path: [(api, abstract, 43, 0)]),
        SimpleNamespace(get_signature=lambda *a, **kw: {"dtype": "dtype"}),
        SimpleNamespace(
            concretize_input=lambda row, sig, rng: {
                "dtype": np.dtype(row["dtype"][0][0])
            }
        ),
    )
    with using_centaur(bindings):
        index = freeze_corpus([api], tmp_path, tmp_path / "frozen")
    row = json.loads(index.read_bytes())["apis"][api][0]
    assert row["seed"] == 43 and row["suffix"] == 0
    (case,) = frozen_cases(index, api)
    assert case.corpus_id == row["id"] and case.input_dict["dtype"] == np.dtype(bool)
    artifact = index.parent / row["file"]
    _, source = unpack(artifact.read_bytes())
    assert source["abstract"] == abstract and source["signature"] == {"dtype": "dtype"}
    artifact.write_bytes(artifact.read_bytes() + b" ")
    with pytest.raises(OSError, match="corrupt case"):
        list(frozen_cases(index, api))
