"""Registry FR-1/3 and Parallel D4/5. Bound work on large strided inputs."""

import random

import pytest
import torch

from mirage.contracts import TransformationType as T
from mirage.mutation import groups, registry
from mirage.mutation.state import exact_equal, inspect_tensor
from mirage.storage import compact
from mirage.storage.journal import FileJournal


def test_equal_complex_storage_single_pass(monkeypatch):
    """Registry FR-1. Compare both components in one pass, then fall back on different bits."""
    x = (
        torch.tensor([1 + 2j, float("nan") + 0j, -1 + 4j, 0j], dtype=torch.complex128)
        .reshape(2, 2)
        .t()
        .conj()
    )
    y = x.resolve_conj().contiguous()
    original = torch.equal
    calls = []

    def record(a, b):
        calls.append((a.dtype, a.numel()))
        return original(a, b)

    monkeypatch.setattr(torch, "equal", record)
    assert exact_equal(x, y)
    assert calls == [(torch.int64, 8)]
    y.imag[-1, -1] = 0.0
    assert not exact_equal(x, y)
    y = x.resolve_conj().contiguous()
    y.view(torch.int64)[1, 0] ^= 1
    assert exact_equal(x, y)


@pytest.mark.parametrize("conjugate", [False, True])
def test_group_copy_has_exact_alias_bytes_without_zero_pass(monkeypatch, conjugate):
    """Registry FR-1/3. Clone each backing storage once without changing flags, holes or links."""
    base = torch.arange(64.0).to(torch.complex64)
    a = base[2::3]
    if conjugate:
        a = a.conj()
    b = base[2:].reshape(2, 31)._neg_view()
    meta = inspect_tensor(a, references={"b": b})
    monkeypatch.setattr(groups, "allocate", lambda *args: pytest.fail("redundant fill"))
    result = groups.copy_group({"a": a, "b": b, "again": a})
    u = result["a"]
    assert result["again"] is u
    assert u.is_conj() == conjugate and result["b"].is_neg()
    assert u.storage_offset() == 2 and u.stride() == (3,)
    assert (
        inspect_tensor(u, references={"b": result["b"]}).relationships
        == meta.relationships
    )
    assert torch.equal(groups.physical(u), base)
    result["b"][0, 0] = 100
    assert u[0] == -100 and a[0] == 2


def test_noncontiguous_leaf_copies_only_its_prepared_source(monkeypatch):
    """FR-3 E2E. The inverse is private already, and a noncontiguous preparation allocates."""
    x = torch.arange(12).reshape(3, 4)
    original = registry.copy_group
    copies = []

    def track(group):
        copies.append(next(iter(group.values())).stride())
        return original(group)

    monkeypatch.setattr(registry, "copy_group", track)
    result = registry.execute_path(x, (T.T,), parameter_budget=1)
    assert len(result.candidates) == 1 and copies == [x.stride()]
    v = result.candidates[0].result_tensor
    assert exact_equal(x, v) and v.stride() == (1, 3)
    v.zero_()
    assert torch.equal(x, torch.arange(12).reshape(3, 4))


def test_v3_compares_every_byte_before_reusing_digest(tmp_path, monkeypatch):
    """FR-6/7. A differing interior byte must yield an independent, verified artifact."""
    initial = random.Random(42).randbytes(2**20 + 32)
    changed = bytearray(initial)
    changed[18791] ^= 8
    altered = bytes(changed)
    old = compact.sha
    calls = []

    def count(data):
        if len(data) == len(initial):
            calls.append(old(data))
        return old(data)

    monkeypatch.setattr(compact, "sha", count)
    records = [initial, bytes(bytearray(initial)), altered, bytes(bytearray(altered))]
    with FileJournal(tmp_path, "test", streaming=True) as j:
        for index, payload in enumerate(records):
            j.commit(("exploration", str(index)), {"event": "attempt", "data": payload})
        assert calls == [old(initial), old(altered)]
    with FileJournal(tmp_path, "replay", readonly=True) as r:
        assert [record["data"] for _, record in r.entries()] == records
        assert len(r._blobs.locations) == 2


@pytest.mark.parametrize("n", [1, 9, 11])
def test_odd_storage_group_copy(n):
    """Registry FR-3. Preserve a partial final element even if no typed view reaches it."""
    raw = torch.arange(n, dtype=torch.uint8)
    x = raw[: n - n % 4].view(torch.float32)
    y = x[1:]
    copied = groups.copy_group({"x": x, "same": x, "view": y})
    a, b = copied["x"], copied["view"]
    assert a is copied["same"] and a.dtype == x.dtype and a.stride() == x.stride()
    assert b.storage_offset() == y.storage_offset()
    assert (
        a.untyped_storage()._cdata
        == b.untyped_storage()._cdata
        != raw.untyped_storage()._cdata
    )
    assert a.untyped_storage().nbytes() == n
    recovered = torch.empty(0, dtype=torch.uint8).set_(
        a.untyped_storage(), 0, (n,), (1,)
    )
    assert torch.equal(recovered, raw)
    recovered[-1] = 255
    assert raw[-1] == n - 1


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
def test_large_different_last_element_needs_no_full_nan_mask(dtype, monkeypatch):
    """Registry FR-1. One unequal logical component is sufficient for rejection."""
    x = torch.ones((256, 256), dtype=dtype).t()._neg_view()
    y = x.resolve_neg().contiguous()
    y[-1, -1] = 2
    isnan = torch.Tensor.isnan
    checked = []

    def observed(t):
        checked.append(t.numel())
        return isnan(t)

    monkeypatch.setattr(torch.Tensor, "isnan", observed)
    assert not exact_equal(x, y)
    assert max(checked, default=0) <= 1
    assert x.is_neg() and x.stride() == (1, 256)


@pytest.mark.parametrize("length", [65535, 65536, 65537])
def test_last_element_never_proves_large_equality(length):
    """Registry FR-1. Check the whole tensor after a matching end, including NaNs."""
    x = torch.zeros(length * 2, dtype=torch.float32)[1::2]
    y = x.clone()
    x.view(torch.int32)[-1] = 0x7FC00001
    y.view(torch.int32)[-1] = 0x7FC00002
    assert exact_equal(x, y)
    middle = length // 2
    for value in (-0.0, 1.0, float("nan"), float("inf")):
        y[middle] = value
        assert not exact_equal(x, y)
    y[middle] = 0.0
    assert exact_equal(x, y)


def test_complex_nan_does_not_mask_difference_in_other_component():
    """Registry FR-1. Compare lazy complex components independently at any index."""
    x = torch.zeros(65536, dtype=torch.complex128)
    x.real[-1] = float("nan")
    x = x.conj()
    y = x.resolve_conj().clone()
    assert exact_equal(x, y)
    y.imag[-1] = 0.0
    assert not exact_equal(x, y)
    y.imag[-1] = -0.0
    y.imag[77] = 1
    assert not exact_equal(x, y)
    assert x.is_conj() and x.imag[77].item() == 0


def test_large_expansion_rejects_conflicts_and_replays_valid_slice(monkeypatch):
    """Registry FR-1/4/5 E2E. Preserve attempt order, full validation and replay."""
    x = torch.ones((256, 256), dtype=torch.float64)
    x[-1, -1] = -2
    isnan = torch.Tensor.isnan
    check = []

    def observe(t):
        check.append(t.numel())
        return isnan(t)

    monkeypatch.setattr(torch.Tensor, "isnan", observe)
    failed = registry.execute_path(x, (T.EXPAND,))
    assert not failed.candidates and len(failed.attempts) == 2
    for attempt in failed.attempts:
        assert attempt.failure and attempt.failure.phase == "backward"
        assert not attempt.forward
    assert max(check, default=0) <= 1
    x[-1, -1] = 1
    x[128, 64] = 3
    assert not registry.execute_path(x, (T.EXPAND,)).candidates
    x[128, 64] = 1
    valid = registry.execute_path(x, (T.EXPAND,))
    assert [c.attempt_index for c in valid.candidates] == [0, 1]
    for c in valid.candidates:
        op = registry.TRANSFORMATIONS[T.EXPAND]
        preimage = op.construct_preimage(x.clone(), c.params[0])
        y = registry.execute_forward(
            registry.prepare_source(preimage), (T.EXPAND,), c.params
        )
        assert y.stride() == c.state.stride and 0 in y.stride()
        assert exact_equal(y, c.result_tensor) and exact_equal(y, x)
    assert torch.equal(x, torch.ones_like(x))


@pytest.mark.parametrize(
    "dtype,bits,payload",
    [
        (torch.complex64, torch.int32, 0x7FC00001),
        (torch.complex128, torch.int64, 0x7FF8000000000001),
    ],
)
def test_large_complex_distinct_nan_payloads_at_last_element(dtype, bits, payload):
    """Registry FR-1. A matching NaN component still requires exact imaginary values."""
    x = torch.zeros((256, 256), dtype=dtype).t()
    x.real.view(bits)[-1, -1] = payload
    x = x.conj()
    y = x.resolve_conj().contiguous()
    y.real.view(bits)[-1, -1] = payload + 1
    assert x.real[-1, -1].isnan() and y.real[-1, -1].isnan()
    assert exact_equal(x, y)
    y.imag[-1, -1] = 0.0
    assert not exact_equal(x, y)
    y.imag[-1, -1] = -0.0
    y.imag[128, 51] = 1.0
    assert not exact_equal(x, y)
    assert x.is_conj() and x.imag[128, 51].item() == 0.0


def _high_entropy_words(size):
    """Leave seven pseudorandom bytes and bias only the eighth, like an exponent."""
    data = bytearray(random.Random(42).randbytes(size))
    data[7::8] = b"\x3f" * (size // 8)
    return bytes(data)


@pytest.mark.parametrize(
    "size,streaming,pack",
    [
        (2**20 - 8, True, False),
        (2**20, True, True),
        (2**20 + 1, True, False),
        (2**20 + 8, True, True),
        (2**20, False, False),
    ],
)
def test_large_word_buffer_policy(tmp_path, size, streaming, pack):
    """Parallel FR-6/7. Bound scratch space and retain the legacy buffer layout."""
    raw = _high_entropy_words(size)
    key = ("executions", "sample")
    digest = compact.sha(raw)
    with FileJournal(tmp_path, "write", compact=True, streaming=streaming) as j:
        j.commit(key, {"event": "sample", "data": raw})
        where = j._blobs.locations[digest]
        saved = (tmp_path / where).read_bytes()
        if pack:
            assert len(saved) < 0.94 * len(raw)
            assert compact.sha(saved) != digest
        else:
            assert saved == raw
        assert where == "outputs/" + compact.sha(saved)
    with FileJournal(tmp_path, "read", readonly=True) as j:
        restored = j.load(key)
        assert restored is not None and restored["data"] == raw


def test_word_buffer_ignores_misleading_sample(tmp_path):
    """Parallel FR-6. Sampled regularity cannot justify storing a larger buffer."""
    raw = bytearray(random.Random(7).randbytes(2**20))
    for start in (0, len(raw) // 2, len(raw) - 4096):
        raw[start + 7 : start + 4096 : 8] = b"\x40" * 512
    raw = bytes(raw)
    with FileJournal(tmp_path, "sample", streaming=True) as journal:
        journal.commit(("executions", "data"), {"event": "observation", "data": raw})
        ref = journal._blobs.locations[compact.sha(raw)]
        assert (tmp_path / ref).read_bytes() == raw


def test_large_word_storage_restart_and_replay(tmp_path):
    """Parallel FR-5/6/7 E2E. Restore upstream bits, aliases and digests after handoff."""
    data = bytearray(_high_entropy_words(2**20))
    bits = torch.frombuffer(data, dtype=torch.int64)
    bits[:4] = torch.tensor([0, -(2**63), 0x7FF8000000000001, 0x7FF0000000000001])
    tensor = bits.view(torch.float64).reshape(256, 512)
    view = tensor[3:, 5:].t()
    key = ("executions", "pair", "upstream")
    entry = {"event": "upstream", "upstream": (tensor, view, tensor), "seed": 42}
    with FileJournal(tmp_path, "first", streaming=True) as writer:
        writer.commit(key, entry)
        location = writer._blobs.locations[compact.sha(bytes(data))]
        assert (tmp_path / location).stat().st_size < 0.94 * len(data)
    with FileJournal(tmp_path, "resume", streaming=True) as writer:
        writer.commit(key, entry)
        writer.commit(("executions", "vjp"), {"event": "vjp_end", "grad": tensor})
        assert len(writer._blobs.locations) == 1
        writer.finalize({"status": "completed"})
    with FileJournal(tmp_path, "replay", readonly=True) as reader:
        assert reader.finalized()
        original = reader.load(key)
        assert original is not None
        x, y, z = original["upstream"]
        assert x is z and x is not tensor and original["seed"] == 42
        assert torch.equal(x.view(torch.int64).flatten(), bits)
        assert (
            y.storage_offset() == view.storage_offset() and y.stride() == view.stride()
        )
        assert y.untyped_storage()._cdata == x.untyped_storage()._cdata
        y[0, 0] = 42
        assert x[3, 5].item() == 42 and tensor[3, 5].item() != 42
        restored = reader.load(("executions", "vjp"))
        assert restored is not None
        grad = restored["grad"]
        assert torch.equal(grad.view(torch.int64).flatten(), bits)
    path = tmp_path / location
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(OSError), FileJournal(tmp_path, "corrupt", readonly=True):
        pytest.fail("truncated physical upstream accepted")


@pytest.mark.parametrize("damage", ["lower", "extra", "truncated", "length"])
def test_word_buffer_validates_full_logical_content(tmp_path, damage):
    """Parallel FR-7. Reject malformed frames even with a matching physical SHA."""
    data = _high_entropy_words(2**20)
    digest = compact.sha(data)
    with FileJournal(tmp_path, "first", streaming=True) as j:
        j.commit(("executions", "data"), {"event": "device_end", "data": data})
        path = tmp_path / j._blobs.locations[digest]
        stored = path.read_bytes()
        assert len(stored) < 0.94 * len(data)
    if damage == "lower":
        broken = stored[:128] + bytes([stored[128] ^ 1]) + stored[129:]
    elif damage == "extra":
        broken = stored + b"\0"
    elif damage == "truncated":
        broken = stored[:-1]
    else:
        broken = stored[:4] + b"\xff" * 4 + stored[8:]
    blobs = compact.Blobs(tmp_path)
    blobs.locations[digest] = "outputs/" + compact.sha(broken)
    with pytest.raises(OSError):
        blobs.read(digest, {}, lambda _: broken)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex128])
def test_early_rejection_does_not_materialize_large_lazy_values(dtype, monkeypatch):
    """Registry FR-1. Resolve only a scalar when a large CPU corner already differs."""
    x = torch.zeros((256, 256), dtype=dtype).t()
    x = x.conj() if x.is_complex() else x._neg_view()
    y = x.resolve_conj().resolve_neg().contiguous()
    # Opposite signs of zero are a real mismatch, including in the real component.
    y.real[-1, -1].neg_()
    sizes = []
    original = torch.Tensor.resolve_neg

    def record(t):
        sizes.append(t.numel())
        return original(t)

    monkeypatch.setattr(torch.Tensor, "resolve_neg", record)
    assert not exact_equal(x, y)
    assert max(sizes, default=0) <= 1
    assert (x.is_conj() if x.is_complex() else x.is_neg()) and x.stride() == (1, 256)
    y.real[-1, -1].neg_()
    assert exact_equal(x, y)
    y.real[1, 1].neg_()
    assert not exact_equal(x, y)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("conjugated", [True, False])
def test_complex_negative_corner_must_match_full_resolve(dtype, conjugated):
    """Registry FR-1. A scalar complex negative may have different zero signs."""
    x = torch.zeros(65536, dtype=dtype)._neg_view()
    if conjugated:
        x = x.conj()
    y = x.resolve_conj().resolve_neg().clone()
    assert exact_equal(x, y) and exact_equal(y, x)
    y.real[-1].neg_()
    assert not exact_equal(x, y)
    y.real[-1].neg_()
    y.imag[-1].neg_()
    assert not exact_equal(y, x)
    y.imag[-1].neg_()
    y.real[481].neg_()
    assert not exact_equal(x, y)
    assert x.is_neg() and x.is_conj() == conjugated


@pytest.mark.parametrize("raw", [True, False])
def test_earlier_buffer_encodings_remain_readable(tmp_path, raw):
    """Parallel FR-6/7. A raw digest overrides in-band tags and zlib stays readable."""
    import zlib

    plain = b"\x00B8\x01" + _high_entropy_words(2**20)
    stored = plain if raw else zlib.compress(plain, 1)
    digest = compact.sha(plain)
    path = "replay/" + compact.sha(stored)
    blobs = compact.Blobs(tmp_path)
    blobs.locations[digest] = path

    def read_file(requested):
        assert requested == path
        return stored

    assert blobs.read(digest, {}, read_file) == plain


def test_word_planes_must_earn_their_space(tmp_path):
    """Parallel D4. Count the entire frame and preserve odd float bit patterns."""
    raw = bytearray(_high_entropy_words(2**20))
    raw[:32] = bytes.fromhex(
        "0000000000000080 010000000000f07f 020000000000f87f 0000000000000000"
    )
    data = bytes(raw)
    with FileJournal(tmp_path, "writer", streaming=True) as j:
        j.commit(("executions", "array"), {"event": "device_end", "data": data})
        location = j._blobs.locations[compact.sha(data)]
        assert 16 * (tmp_path / location).stat().st_size < 15 * len(data)
    with FileJournal(tmp_path, "verified", readonly=True) as reader:
        entry = reader.load(("executions", "array"))
        assert entry is not None and entry["data"] == data
