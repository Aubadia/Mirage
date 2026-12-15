"""Milestone FR-1/2 and Architecture acceptance fixtures. No external corpus."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from mirage.centaur.adapter import CentaurAdapter, CentaurBindings, using_centaur
from mirage.contracts import (
    ComparisonRequest,
    DeviceExecutionResult,
    ExecutionPair,
    Mode,
    MutationCase,
    MutationConfig,
    TensorPath,
    TorchVersion,
)
from mirage.contracts import (
    TestCase as Case,
)
from mirage.mutation.engine import Engine
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.mutation.state import inspect_tensor, same_partition
from mirage.oracle import RepresentationOracle, gradient_inputs
from mirage.storage.journal import FileJournal

X = ("args", 0)
W = ("args", 1)


def record(
    output, mode: Mode = "original", grads=None, version: TorchVersion = "2.15.0"
):
    a = torch.ones(2, requires_grad=mode == "gradient")
    return DeviceExecutionResult(
        version,
        "cpu",
        mode,
        True,
        {X: inspect_tensor(a)},
        {X: X},
        output,
        grads,
        {"build": version},
        {"seed": 1},
        0,
        None,
        grads is not None,
    )


def compare(left, right, lg=None, rg=None):
    f = ExecutionPair(record(left), record(right), "contiguous", None)
    b = ExecutionPair(
        record(left, "gradient", lg), record(right, "gradient", rg), "original", None
    )
    req = ComparisonRequest("torch.abs", "2.15.0", "cpu", X, f, b, {(): torch.ones(2)})
    return RepresentationOracle().compare(req)


def test_missing_observations_and_mixed_build():
    """FR-2, INV-11/16. Missing traces preserve requested device. Builds never mix."""
    missing = ExecutionPair(None, None, None, "lost")
    req = ComparisonRequest("torch.abs", "2.15.0", "cuda", X, missing, missing, None)
    r = RepresentationOracle().compare(req)
    assert r.device == "cuda" and r.forward.status == r.backward.status == "skipped"
    assert r.forward.reason and r.backward.reason
    pair = ExecutionPair(record(None), record(None, version="2.7.1"), "original", None)
    assert (
        RepresentationOracle()
        .compare(replace(req, device="cpu", forward=pair))
        .forward.status
        == "skipped"
    )
    mismatch = replace(pair, mutated=replace(record(None), rng={"seed": 2}))
    assert (
        RepresentationOracle()
        .compare(replace(req, device="cpu", forward=mismatch))
        .forward.status
        == "skipped"
    )


def test_comparison_with_tolerance_and_structure():
    """FR-2, INV-13. Strides and equal NaNs pass. Shape, type and values matter."""
    a = torch.tensor([[1.0, float("nan")], [0.0, 2.0]])
    b = a.t().contiguous().t()
    r = compare({"x": (a, None)}, {"x": (b, None)})
    assert r.forward.status == "pass" and r.backward.status == "skipped"
    assert r.forward.tolerances[("x", 0)] == (1.3e-6, 1e-5)
    assert compare(a, a + 1e-6).forward.status == "pass"
    for other in (a + 1e-3, a.double(), a.flatten(), (a,)):
        assert compare(a, other).forward.status == "mismatch"
    assert compare(1, True).forward.status == "mismatch"
    assert compare(None, None).forward.status == "pass"
    assert compare(object(), object()).forward.status == "skipped"


def test_independent_vjp_decisions():
    """FR-2, INV-13–16. Unused is different from zero or missing."""
    a = torch.ones(2)
    assert compare(a, a, {X: None}, {X: None}).backward.status == "pass"
    assert compare(a, a, {X: None}, {X: torch.zeros(2)}).backward.status == "mismatch"
    assert compare(a, a, {X: None}, {}).backward.status == "skipped"
    result = compare(a, a, {X: a}, {X: a * 2})
    assert result.forward.status == "pass" and result.backward.status == "mismatch"
    assert result.backward.differences and result.backward.reason
    assert compare(a, a + 1, {X: a}, {X: a}).backward.status == "pass"


def test_gradient_input_identity_and_independence():
    """Architecture VJP example, FR-2 INV-14. Distinct shared variables are leaves."""
    a = torch.arange(1.0, 5.0, requires_grad=True)
    inputs: dict[TensorPath, torch.Tensor] = {
        X: a,
        W: a[1:3],
        ("kwargs", "again"): a,
        ("kwargs", "index"): torch.tensor(1),
    }
    prepared, canonical = gradient_inputs(inputs)
    x, y = prepared[X], prepared[W]
    assert x is prepared[("kwargs", "again")] and canonical[("kwargs", "again")] == X
    assert x is not a and x.is_leaf and y.is_leaf and y._is_view()
    assert not prepared[("kwargs", "index")].requires_grad
    assert same_partition({X: a, W: inputs[W]}, {X: x, W: y})
    dx, dy = torch.autograd.grad(x.sum() + y.sum(), (x, y))
    assert torch.equal(dx, torch.ones(4)) and torch.equal(dy, torch.ones(2))
    (repeated,) = torch.autograd.grad(
        x.sum() + prepared[("kwargs", "again")].sum(), (x,)
    )
    assert torch.equal(repeated, torch.full((4,), 2.0))
    assert a.grad is None


@pytest.fixture
def centaur():
    """Small in-process analogue of Centaur's bindings and early return."""
    calls = []
    utils = SimpleNamespace()

    def get_input(api, input_dict, cpu=True, lib="torch"):
        return {
            "args": [v.clone().reshape(v.shape) for v in input_dict.values()],
            "kwargs": {},
            "inner": {},
        }

    def matmul(x, w):
        calls.append(
            (x.storage_offset(), w.storage_offset(), x.requires_grad, w.requires_grad)
        )
        return x @ w

    utils.get_input = get_input
    utils.get_func = lambda api, lib="torch": matmul

    def run_api(api, input_dict, cpu=True, lib="torch"):
        func = utils.get_func(api, lib=lib)
        material = utils.get_input(api, input_dict, cpu=cpu, lib=lib)
        torch.use_deterministic_algorithms(True)
        raw = func(*material["args"], **material["kwargs"])
        return {"result": raw.detach().tolist()}

    oracle = SimpleNamespace(run_api=run_api)

    def run(func, *args, **kwargs):
        try:
            return {
                "return_code": 0,
                "output": func(*args, **kwargs),
                "exception_message": "",
            }
        except Exception as exc:  # noqa: BLE001 - reproduce Centaur worker error conversion.
            return {"return_code": 1, "output": None, "exception_message": str(exc)}

    oracle.run = run

    def oracle_diff(api, input_dict, atol=1e-8, lib="torch"):
        assert atol == 0.01
        result = oracle.run(oracle.run_api, api, input_dict, cpu=True, lib=lib)
        if result["return_code"]:
            return ("cpu_excp", result["exception_message"])
        return ("nominal", "")

    oracle.oracle_diff = oracle_diff
    with using_centaur(CentaurBindings(oracle, utils, SimpleNamespace())):
        yield oracle, utils, calls


def fixture_case():
    return Case(
        "torch.matmul",
        "sample-1",
        {"x": torch.arange(6.0).reshape(2, 3), "w": torch.arange(9.0).reshape(3, 3)},
    )


def test_adapter_native_capture_and_cleanup(centaur):
    """FR-1 INV-5–8. Capture before conversion and preserve early returns and flags."""
    oracle, utils, calls = centaur
    original = oracle.run_api, utils.get_input, utils.get_func, oracle.run
    before = torch.random.get_rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    a = CentaurAdapter(Engine(), MutationConfig())
    case = fixture_case()
    result = a.execute(case)
    assert result.oracle_result == ("nominal", "") and len(result.executions) == 1
    (execution,) = result.executions
    assert execution.reached_api and execution.device == "cpu"
    assert isinstance(execution.output, torch.Tensor)
    x, w = case.input_dict.values()
    assert isinstance(x, torch.Tensor) and isinstance(w, torch.Tensor)
    assert torch.equal(execution.output, torch.matmul(x, w))
    assert result.request is result.representation_result is None
    bad = replace(case, input_dict={"x": torch.ones(2, 3), "w": torch.ones(2, 3)})
    fail = a.execute(bad)
    assert isinstance(fail.oracle_result, tuple)
    assert fail.oracle_result[0] == "cpu_excp" and len(fail.executions) == 1
    assert fail.executions[0].exception_message and fail.executions[0].reached_api
    assert (oracle.run_api, utils.get_input, utils.get_func, oracle.run) == original
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert len(calls) == 2


def test_adapter_end_to_end_and_restart(centaur, tmp_path, monkeypatch):
    """FR-1/2 E2E. Synthetic CPU branch, both primaries, no repeat on resume."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, _, calls = centaur
    case = fixture_case()
    config = MutationConfig(path_budget=1, parameter_budget=3)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    with using_policy(policy), FileJournal(tmp_path, "one") as journal:
        adapter = CentaurAdapter(Engine(), config)
        results = list(adapter.run(case.api, cases=[case], journal=journal))
        assert len(results) == 5
        assert [cast(MutationCase, r.case).variant.primary for r in results[1:]] == [
            X,
            X,
            W,
            W,
        ]
        assert [
            cast(MutationCase, r.case).variant.replay.attempt_index for r in results[1:]
        ] == [
            1,
            2,
            1,
            2,
        ]
        for result in results[1:]:
            assert isinstance(result.case, MutationCase)
            assert (
                result.representation_result is not None and result.request is not None
            )
            assert result.representation_result.forward.status == "pass"
            assert result.representation_result.backward.status == "pass"
            assert result.request.forward.reference_kind == "contiguous"
            ref = result.request.backward.reference
            assert ref is not None
            assert ref.input_grads is not None and set(ref.input_grads) == {X, W}
            assert result.request.upstream is not None
            v = result.request.upstream[()]
            dx, dw = ref.input_grads[X], ref.input_grads[W]
            assert dx is not None and dw is not None
            assert torch.equal(dx, v @ cast(torch.Tensor, case.input_dict["w"]).T)
            assert torch.equal(dw, cast(torch.Tensor, case.input_dict["x"]).T @ v)
        assert [x for x in calls if not x[2]] == [
            (0, 0, False, False),
            (3, 0, False, False),
            (6, 0, False, False),
            (0, 3, False, False),
            (0, 6, False, False),
        ]
        assert len(calls) == 13
    with using_policy(policy), FileJournal(tmp_path, "two") as journal:
        assert not list(
            CentaurAdapter(Engine(), config).run(
                case.api, cases=[case], journal=journal
            )
        )
        assert len(calls) == 13
        with pytest.raises(ValueError):
            list(
                CentaurAdapter(Engine(), replace(config, seed=3)).run(
                    case.api, cases=[case], journal=journal
                )
            )


def test_vjp_interruption_preserves_forward(centaur, tmp_path, monkeypatch):
    """Milestone FR-1/2, Parallel FR-6. No target retry after a lost graph."""
    _, _, calls = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    config = MutationConfig(path_budget=1, parameter_budget=2)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    with (
        using_policy(policy),
        FileJournal(tmp_path, "first") as journal,
        monkeypatch.context() as patch,
    ):

        def die(*args, **kwargs):
            raise SystemExit("crash")

        patch.setattr(torch.autograd, "grad", die)
        with pytest.raises(SystemExit):
            list(
                CentaurAdapter(Engine(), config).run(
                    case.api, cases=[case], journal=journal
                )
            )
    n = len(calls)
    with using_policy(policy), FileJournal(tmp_path, "second") as journal:
        results = list(
            CentaurAdapter(Engine(), config).run(
                case.api, cases=[case], journal=journal
            )
        )
    assert len(results) == 2
    assert results[0].representation_result is not None
    assert results[0].representation_result.forward.status == "pass"
    assert results[0].representation_result.backward.status == "skipped"
    assert len(calls) == n + 3


def test_replay_recorded_group_not_search(centaur, tmp_path, monkeypatch):
    """FR-1/2 INV-10. Recreate one invocation with its saved placement and cotangents."""
    from mirage.analysis import summarize
    from mirage.centaur.execution import case_id
    from mirage.centaur.replay import replay_case
    from mirage.contracts import TransformationType as T
    from mirage.mutation.registry import TRANSFORMATIONS

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = fixture_case()
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "replay") as journal,
    ):
        results = list(
            CentaurAdapter(Engine(), MutationConfig()).run(
                original.api, cases=[original], journal=journal
            )
        )

        def forbidden(*args, **kwargs):
            pytest.fail("unexpected search or upstream sampling during replay")

        monkeypatch.setattr(
            type(TRANSFORMATIONS[T.NARROW]), "candidate_params", forbidden
        )
        monkeypatch.setattr(torch, "randn", forbidden)
        counts = summarize(journal.events())["counts"]
        replay = replay_case(journal, case_id(results[2].case), original)
        assert replay["status"] == "matched" and replay["attempt"] == 2
        assert counts == summarize(journal.events())["counts"]
        assert (counts["cases"], counts["device_executions"], counts["vjp_calls"]) == (
            5,
            13,
            8,
        )


def test_unsupported_observations_are_not_mismatches():
    """FR-2 INV-16. Unsupported on only one side is still a reason to skip."""
    from mirage.storage.wire import Unsupported

    x = torch.ones(2)
    for a, b in (
        (Unsupported("sparse"), x),
        (x, Unsupported("custom")),
        (object(), False),
    ):
        r = compare({"data": a}, {"data": b})
        assert r.forward.status == "skipped" and r.forward.reason


@pytest.mark.parametrize("failure", [False, True])
def test_gradient_rng_and_flags_on_exit(centaur, monkeypatch, failure):
    """FR-2 INV-6/11. Matched VJPs use identical RNG/flags even after the forward scope ends."""
    _, utils, _ = centaur
    calls = []

    class RandomBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            return x + w[:2]

        @staticmethod
        def backward(ctx, *gradients):
            g = gradients[0]
            noise = torch.rand_like(g)
            calls.append((noise, torch.are_deterministic_algorithms_enabled()))
            if failure:
                raise RuntimeError("gradient fixture")
            return noise, None

    monkeypatch.setattr(utils, "get_func", lambda *args, **kwargs: RandomBackward.apply)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    before = torch.random.get_rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        case = fixture_case()
        with torch.no_grad():
            results = list(
                CentaurAdapter(
                    Engine(), MutationConfig(path_budget=1, parameter_budget=2)
                ).run(case.api, cases=[case])
            )
    assert len(calls) == 4 and all(item[1] for item in calls)
    assert torch.equal(calls[0][0], calls[1][0]) and torch.equal(
        calls[2][0], calls[3][0]
    )
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    for result in results[1:]:
        assert result.representation_result is not None
        assert result.representation_result.backward.status == (
            "skipped" if failure else "pass"
        )


def test_unrelated_argument_change(centaur, monkeypatch):
    """FR-2 INV-11. The saved source cannot stand in for actual call-boundary values."""
    _, utils, _ = centaur
    orig = utils.get_input
    count = 0

    def material(*args, **kwargs):
        nonlocal count
        result = orig(*args, **kwargs)
        count += 1
        if count == 1:
            result["args"][1].add_(5)
        return result

    monkeypatch.setattr(utils, "get_input", material)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        case = fixture_case()
        iterator = CentaurAdapter(
            Engine(), MutationConfig(path_budget=1, parameter_budget=2)
        ).run(case.api, cases=[case])
        baseline = next(iterator)
        x = next(iterator)
    assert (
        x.representation_result is not None
        and x.representation_result.forward.status == "skipped"
    )
    assert x.representation_result.backward.status == "skipped"
    assert (
        baseline.executions[0].environment["arguments"]
        != x.executions[0].environment["arguments"]
    )


def test_invalid_source_does_not_cancel_item(centaur, monkeypatch):
    """FR-1 INV-7/8. Preserve a native exception and process later inputs in order."""
    _, utils, _ = centaur
    orig = utils.get_input

    def get_input(api, input_dict, **kw):
        if "bad" in input_dict:
            raise ValueError("unsupported dtype in row")
        return orig(api, input_dict, **kw)

    monkeypatch.setattr(utils, "get_input", get_input)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    bad = replace(case, corpus_id="invalid", input_dict={"bad": True})
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        a = CentaurAdapter(Engine(), MutationConfig(path_budget=1, parameter_budget=2))
        results = list(a.run(case.api, cases=[bad, case]))
    assert len(results) == 4 and results[0].oracle_result == (
        "cpu_excp",
        "unsupported dtype in row",
    )
    assert not results[0].executions[0].reached_api and results[1].case == case
    assert any("unsupported dtype" in x["reason"] for x in a.exclusions)


def test_lost_original_is_not_retried(centaur, monkeypatch, tmp_path):
    """Parallel FR-6. A missing original is not permission to reissue it as an RO reference."""
    _, utils, calls = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    policy = replace(SearchPolicy(), transforms=("narrow",))
    config = MutationConfig(path_budget=1, parameter_budget=2)
    with (
        using_policy(policy),
        FileJournal(tmp_path, "a") as j,
        monkeypatch.context() as patch,
    ):

        def stop(x, w):
            calls.append((0, 0, False, False))
            raise SystemExit(1)

        patch.setattr(utils, "get_func", lambda *args, **kwargs: stop)
        with pytest.raises(SystemExit):
            list(
                CentaurAdapter(Engine(), config).run(case.api, cases=[case], journal=j)
            )
    with using_policy(policy), FileJournal(tmp_path, "b") as j:
        results = list(
            CentaurAdapter(Engine(), config).run(case.api, cases=[case], journal=j)
        )
        assert len(results) == 3 and results[0].oracle_result is None
        assert calls.count((0, 0, False, False)) == 1
        for result in results[1:]:
            assert result.representation_result is not None
            assert result.representation_result.forward.status == "skipped"
            assert result.representation_result.backward.status == "skipped"


def test_completed_sources_skip_search_and_materialization(
    centaur, monkeypatch, tmp_path
):
    """Parallel FR-6. A durable source cursor resumes with the last strategy exactly once."""
    _, utils, _ = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    policy = replace(SearchPolicy(), transforms=("narrow",))
    config = MutationConfig(path_budget=1, parameter_budget=2)
    with using_policy(policy), FileJournal(tmp_path, "a") as j:
        e = Engine()
        list(CentaurAdapter(e, config).run(case.api, cases=[case], journal=j))
        snapshot = e.export_strategy_state()

    def forbidden(*args, **kwargs):
        pytest.fail("completed source was rematerialized")

    monkeypatch.setattr(utils, "get_input", forbidden)
    monkeypatch.setattr(Engine, "mutate", forbidden)
    with using_policy(policy), FileJournal(tmp_path, "b") as j:
        e = Engine()
        assert not list(
            CentaurAdapter(e, config).run(case.api, cases=[case], journal=j)
        )
        assert e.export_strategy_state() == snapshot


def test_uncontrolled_random_fill_skipped(centaur, monkeypatch):
    """FR-2 INV-16. Preserve-format random fills may assign RNG draws in stride order."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = replace(fixture_case(), api="torch.rand_like")
    with using_policy(replace(SearchPolicy(), transforms=("transpose",))):
        results = list(
            CentaurAdapter(Engine(), MutationConfig(path_budget=1)).run(
                case.api, cases=[case]
            )
        )
    assert len(results) == 3
    for entry in results[1:]:
        assert entry.representation_result is not None
        assert entry.representation_result.forward.status == "skipped"
        assert entry.representation_result.backward.status == "skipped"
        assert len(entry.executions) == 1


def test_delayed_device_error_retains_reachability_and_raw_status(
    centaur, tmp_path, monkeypatch
):
    """Parallel FR-5/6. A simulated async fault has no inferred CO classification."""
    from mirage.analysis import summarize
    from mirage.centaur.adapter import _submit
    from mirage.centaur.execution import Capture, CaseLog

    oracle, _, _ = centaur
    case = fixture_case()

    def delayed():
        raise RuntimeError("CUDA error: delayed fixture")

    monkeypatch.setattr(torch.cuda, "synchronize", delayed)
    with FileJournal(tmp_path, "fixture") as j:
        log = CaseLog(case, j)
        _submit(log)
        cap = Capture(log, "cuda", "co")
        with pytest.raises(RuntimeError, match="delayed fixture"):
            cap.run(
                oracle.run,
                oracle.run_api,
                case.api,
                case.input_dict,
                cpu=False,
                lib="torch",
            )
        saved = log.read("executions", "co", "cuda", "0", "end")
        assert saved and saved["observation"].reached_api
        assert (
            saved["observation"].return_code is None
            and saved["centaur_return_code"] == 0
        )
        assert saved["summary"]["sync_error"] and saved["summary"]["infra_error"]
        summary = summarize(j.events())
        assert (
            summary["counts"]["device_executions"] == 1
            and summary["counts"]["infra_errors"] == 1
        )
        assert not summary["co"] and not summary["counts"]["suspects"]


@pytest.mark.parametrize(
    "message",
    [
        "DefaultCPUAllocator: can't allocate memory",
        "CUDA out of memory",
        "MemoryError",
        "CUDA error: device-side assert triggered",
    ],
)
def test_native_resource_error_stays_infra(centaur, tmp_path, monkeypatch, message):
    """Parallel FR-5. Centaur's unchanged result is retained without a framework finding."""
    from mirage.analysis import summarize

    _, utils, _ = centaur

    def fail(x, w):
        raise RuntimeError(message)

    monkeypatch.setattr(utils, "get_func", lambda *args, **kw: fail)
    case = fixture_case()
    with FileJournal(tmp_path, "cpu") as j:
        (response,) = CentaurAdapter(Engine(), MutationConfig()).run(
            case.api, cases=[case], mutation=False, co=True, ro=False, journal=j
        )
        assert response.oracle_result == ("cpu_excp", message)
        summary = summarize(j.events())
        assert (
            summary["counts"]["infra_errors"] == 1
            and summary["counts"]["suspects"] == 0
        )
        assert (
            summary["co"] == {"cpu_excp": 1} and summary["counts"]["co_attempts"] == 1
        )


def test_exact_milestone_counters_with_stubbed_second_device(
    centaur, tmp_path, monkeypatch
):
    """Milestone E2E. Three submissions, six CO branches, four gradient forwards and VJPs."""
    from mirage.analysis import summarize

    oracle, _, calls = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def cpu_then_second(api, data, atol, lib):
        for cpu in (True, False):
            native = oracle.run(oracle.run_api, api, data, cpu=cpu, lib=lib)
            assert not native["return_code"]
        return "nominal", ""

    monkeypatch.setattr(oracle, "oracle_diff", cpu_then_second)

    # A zero-length primary models the second search returning no retained groups.
    class XOnly(Engine):
        def mutate(self, inputs, primary, config):
            if primary == W:
                return super().mutate({W: torch.empty(0)}, W, config)
            return super().mutate(inputs, primary, config)

    case = fixture_case()
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "fixture") as j,
    ):
        results = list(
            CentaurAdapter(XOnly(), MutationConfig(path_budget=1)).run(
                case.api, cases=[case], journal=j
            )
        )
        assert len(results) == 3
        report = summarize(j.events())
        counts = report["counts"]
        assert [
            counts[k]
            for k in (
                "cases",
                "device_executions",
                "co_evaluations",
                "ro_forward",
                "ro_backward",
                "vjp_calls",
            )
        ] == [3, 10, 3, 2, 2, 4]
        assert counts["co_attempts"] == 6 and counts["gradient_forwards"] == 4
        assert [c[0] for c in calls if not c[2]] == [0, 0, 3, 0, 6, 0]
        assert [p["paths_attempted"] for p in report["primaries"]] == [1, 0]
        assert report["primaries"][0]["mutation_yield"] == 2
        assert report["primaries"][1]["forward"]["nodes_attempted_ratio"] is None


def test_dtype_tolerance_gate():
    """Milestone FR-2. The frozen tolerance table must match either installed release."""
    from torch.testing._comparison import default_tolerances

    from mirage.oracle import TOLERANCES

    for name, tolerance in TOLERANCES.items():
        if hasattr(torch, name):
            assert default_tolerances(getattr(torch, name)) == tolerance
    assert compare(
        torch.tensor([1], dtype=torch.int64), torch.tensor([2], dtype=torch.int64)
    ).forward.tolerances[()] == (0.0, 0.0)


@pytest.mark.parametrize("before_commit", [True, False])
def test_materialization_interruption(centaur, tmp_path, monkeypatch, before_commit):
    """Parallel FR-6. Restore durable device slots or exclude a lost materialization once."""
    from mirage.analysis import summarize
    from mirage.centaur import adapter as module

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    config = MutationConfig(path_budget=1, parameter_budget=2)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    _, _, calls = centaur

    def stop(*args, **kwargs):
        raise SystemExit

    with (
        using_policy(policy),
        FileJournal(tmp_path, "a") as j,
        monkeypatch.context() as patch,
    ):
        if before_commit:
            patch.setattr(module, "materialize", stop)
        else:
            patch.setattr(Engine, "mutate", stop)
        with pytest.raises(SystemExit):
            list(
                CentaurAdapter(Engine(), config).run(case.api, cases=[case], journal=j)
            )
    assert len(calls) == 1

    def forbidden(*args, **kwargs):
        pytest.fail("retried device materialization")

    monkeypatch.setattr(module, "materialize", forbidden)
    with using_policy(policy), FileJournal(tmp_path, "b") as j:
        a = CentaurAdapter(Engine(), config)
        results = list(a.run(case.api, cases=[case], journal=j))
        events = [e["event"] for e in j.events()]
        assert (
            events.count("materialization_start")
            == events.count("materialization_end")
            == 1
        )
        summary = summarize(j.events())
        if before_commit:
            assert not results and len(calls) == 1
            assert summary["counts"]["interrupted_materializations"] == 1
            assert any("interrupted" in e["reason"] for e in a.exclusions)
        else:
            assert len(results) == 2 and len(calls) == 7
            assert all(
                r.representation_result
                and r.representation_result.backward.status == "pass"
                for r in results
            )


def test_vjp_oom_retains_failure_and_forward(centaur, monkeypatch, tmp_path):
    """Parallel FR-5/6. Keep raw VJP resource evidence without serializing failed tensors."""
    from mirage.analysis import summarize

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, _, calls = centaur
    case = fixture_case()
    config = MutationConfig(path_budget=1, parameter_budget=2)
    policy = replace(SearchPolicy(), transforms=("narrow",))

    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("out of memory in VJP fixture")

    with (
        using_policy(policy),
        FileJournal(tmp_path, "a") as j,
        monkeypatch.context() as patch,
    ):
        patch.setattr(torch.autograd, "grad", fail)
        with pytest.raises(RuntimeError, match="VJP fixture"):
            list(
                CentaurAdapter(Engine(), config).run(case.api, cases=[case], journal=j)
            )
        (failure,) = [data for _, data in j.entries() if data["event"] == "vjp_end"]
        assert failure["summary"]["infra_error"] and "VJP fixture" in str(
            failure["error"]
        )
        assert not failure.get("observation")
    count = len(calls)
    with using_policy(policy), FileJournal(tmp_path, "b") as j:
        results = list(
            CentaurAdapter(Engine(), config).run(case.api, cases=[case], journal=j)
        )
        verdict = results[0].representation_result
        assert (
            verdict
            and verdict.forward.status == "pass"
            and verdict.backward.status == "skipped"
        )
        assert "memory" in verdict.backward.reason
        assert len(calls) == count + 3
        counts = summarize(j.events())["counts"]
        assert counts["vjp_calls"] == 3 and counts["infra_errors"] == 1
        assert not counts["interrupted_calls"] and not counts["suspects"]


def test_materialization_dtype_failure_is_not_worker_failure(
    centaur, monkeypatch, tmp_path
):
    """Milestone FR-1 INV-7. Preserve a row-local unsupported scalar type and continue."""
    _, utils, _ = centaur
    orig = utils.get_input

    def get_input(api, input_dict, **kw):
        if "bad" in input_dict:
            raise RuntimeError("Could not infer dtype of fixture")
        return orig(api, input_dict, **kw)

    monkeypatch.setattr(utils, "get_input", get_input)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    bad = replace(case, corpus_id="unsupported", input_dict={"bad": True})
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "a") as j,
    ):
        a = CentaurAdapter(Engine(), MutationConfig(path_budget=1, parameter_budget=2))
        results = list(a.run(case.api, cases=[bad, case], journal=j))
        assert len(results) == 4 and results[1].case == case
        assert any("infer dtype" in e["reason"] for e in a.exclusions)


def test_reference_execution_ids_and_upstream_seed(centaur, tmp_path, monkeypatch):
    """Parallel FR-5 D2. Reused forward and VJP evidence points to the actual calls."""
    from mirage.centaur.execution import case_id
    from mirage.contracts import digest

    case = fixture_case()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "a") as j,
    ):
        results = list(
            CentaurAdapter(
                Engine(), MutationConfig(path_budget=1, parameter_budget=2)
            ).run(case.api, cases=[case], journal=j)
        )
        for row in results[1:]:
            assert isinstance(row.case, MutationCase)
            cid = case_id(row.case)
            fwd = j.load(("comparisons", cid, "ro", "forward"))
            assert fwd and fwd["reference_id"] == (
                "executions",
                case_id(case),
                "co",
                "cpu",
                "0",
            )
            assert fwd["mutant_id"] == ("executions", cid, "co", "cpu", "0")
            for call in ("reference_id", "mutant_id"):
                assert j.load((*fwd[call], "end"))
            variant = row.case.variant
            seed = int.from_bytes(
                digest(
                    [
                        "upstream",
                        case.api,
                        case.corpus_id,
                        "cpu",
                        variant.primary,
                        variant.replay.path,
                        variant.replay.attempt_index,
                        (),
                    ]
                )[:8],
                "big",
            )
            upstream = j.load(("executions", cid, "gradient", "upstream"))
            assert upstream and upstream["seeds"] == {(): seed}
            ro = j.load(("comparisons", cid, "ro", "end"))
            assert ro and len(ro["vjp_ids"]) == 2
            for key in ro["vjp_ids"]:
                assert key[-1] == "vjp" and j.load((*key, "end"))


def test_compatibility_recovery_probe_with_fixture(centaur, tmp_path, monkeypatch):
    """Parallel D6 functional gate. Controlled graph loss, continuation, direct triage."""
    from mirage.cluster import environment

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    config = MutationConfig(path_budget=1, parameter_budget=3)
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        controls = list(CentaurAdapter(Engine(), config).run(case.api, cases=[case]))
        result = environment._check_recovery(case, config, controls, tmp_path)
    assert result["saved_forward"] == "pass" and result["lost_graph"] == "skipped"
    assert result["replay"] == "matched" and result["resumed_cases"] == 4
    assert result["device_executions"] == 13 and result["vjp_calls"] == 6
    assert not list(tmp_path.iterdir())


def test_recorded_program_boundary_and_replay_validation(
    centaur, tmp_path, monkeypatch
):
    """Architecture §1, Milestone INV-5/10. Validate build/probe and reject a different callable."""
    from mirage.centaur.execution import CENTAUR_REVISION, Capture, CaseLog, case_id
    from mirage.centaur.replay import replay_case

    _, utils, calls = centaur
    case = fixture_case()
    cap = Capture(CaseLog(case, None), "cpu", "co")
    material = cap.build(utils.get_input(case.api, case.input_dict))
    arguments = tuple(material["args"])
    observed = cap.probe(utils.get_func(case.api), arguments, {})
    assert cap.traced and torch.equal(observed, arguments[0] @ arguments[1])
    with pytest.raises(ValueError, match="slot identity"):
        cap.probe(utils.get_func(case.api), (arguments[0].clone(), arguments[1]), {})
    assert len(calls) == 1
    with FileJournal(tmp_path, "record") as j:
        (result,) = CentaurAdapter(Engine(), MutationConfig()).run(
            case.api, mutation=False, ro=False, cases=[case], journal=j
        )
        cid = case_id(result.case)
        key = ("executions", cid, "case", "start")
        row = j.load(key)
        assert row
        p = row["program"]
        assert p["api"] == case.api and p["centaur"] == CENTAUR_REVISION
        assert (
            p["build"] == "utils.new_api_utils.get_input"
            and p["probe"] == "utils.new_api_utils.run_api"
        )
        load = j.load
        monkeypatch.setattr(
            j,
            "load",
            lambda k: (
                {**row, "program": {**p, "probe": "other"}} if k == key else load(k)
            ),
        )
        with pytest.raises(ValueError, match="program"):
            replay_case(j, cid, case)
        assert len(calls) == 2


@pytest.mark.parametrize("invalid", ["path", "shape", "dtype", "empty"])
def test_replay_validates_upstreams_before_vjp(centaur, monkeypatch, tmp_path, invalid):
    """Milestone INV-10/14. An incompatible saved VJP vector cannot be regenerated or broadcast."""
    from typing import Any

    from mirage.centaur.execution import case_id
    from mirage.centaur.replay import replay_case

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "record") as j,
    ):
        results = list(
            CentaurAdapter(
                Engine(), MutationConfig(path_budget=1, parameter_budget=2)
            ).run(case.api, cases=[case], journal=j)
        )
        cid = case_id(results[1].case)
        key = ("comparisons", cid, "ro", "end")
        saved = cast(Any, j.load(key))
        original = saved["request"]
        upstream = {
            "path": {("extra",): original.upstream[()]},
            "shape": {(): torch.ones(1)},
            "dtype": {(): original.upstream[()].double()},
            "empty": {},
        }[invalid]
        load = j.load
        monkeypatch.setattr(
            j,
            "load",
            lambda k: (
                {**saved, "request": replace(original, upstream=upstream)}
                if k == key
                else load(k)
            ),
        )

        def forbidden(*args, **kwargs):
            pytest.fail("invalid upstream reached the VJP")

        monkeypatch.setattr(torch.autograd, "grad", forbidden)
        monkeypatch.setattr(torch, "randn", forbidden)
        with pytest.raises(ValueError, match="upstream"):
            replay_case(j, cid, case)


def test_mutating_backward_does_not_contaminate_pair(centaur, tmp_path, monkeypatch):
    """Milestone FR-2 INV-14. A custom backward must never mutate the recorded cotangent."""
    _, utils, _ = centaur
    before = []

    class Mutates(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            return x + w[:2]

        @staticmethod
        def backward(ctx, *args):
            v = args[0]
            before.append(v.clone())
            v.add_(2)
            return v, None

    monkeypatch.setattr(utils, "get_func", lambda *a, **k: Mutates.apply)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "a") as j,
    ):
        results = list(
            CentaurAdapter(
                Engine(), MutationConfig(path_budget=1, parameter_budget=2)
            ).run(case.api, cases=[case], journal=j)
        )
        assert len(before) == 4
        for i, r in enumerate(results[1:]):
            assert r.request and r.request.upstream
            v = r.request.upstream[()]
            assert torch.equal(before[2 * i], v) and torch.equal(before[2 * i + 1], v)
            assert (
                r.representation_result
                and r.representation_result.backward.status == "pass"
            )


def test_ineligible_gradient_group_skips_only_backward(centaur, monkeypatch, tmp_path):
    """Milestone FR-2 INV-16. Unsupported gradient layout retains the original-mode result."""
    from mirage.analysis import summarize
    from mirage.mutation.groups import Inapplicable

    def ineligible(*args):
        raise Inapplicable("unsupported shared gradient layout")

    monkeypatch.setattr("mirage.execution.gradient_inputs", ineligible)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "a") as j,
    ):
        results = list(
            CentaurAdapter(
                Engine(), MutationConfig(path_budget=1, parameter_budget=2)
            ).run(case.api, cases=[case], journal=j)
        )
        assert len(results) == 3
        for r in results[1:]:
            assert (
                r.representation_result
                and r.representation_result.forward.status == "pass"
            )
            assert r.representation_result.backward.status == "skipped"
            assert "shared gradient layout" in r.representation_result.backward.reason
        stats = summarize(j.events())
        assert (
            stats["counts"]["integration_errors"] == 0
            and stats["counts"]["vjp_calls"] == 0
        )


def test_complex_vjp_unmutated_argument(centaur, monkeypatch):
    """Milestone FR-2 INV-13–15. Complex gradients include the independent peer operand."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    x = torch.arange(6.0).view(2, 3) * (1 + 2j)
    w = torch.arange(9.0).view(3, 3) * (2 - 3j)
    case = replace(fixture_case(), input_dict={"x": x, "w": w})
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        results = list(
            CentaurAdapter(
                Engine(), MutationConfig(path_budget=1, parameter_budget=2)
            ).run(case.api, cases=[case])
        )
    assert len(results) == 3
    for r in results[1:]:
        assert r.request and r.request.upstream
        v = r.request.upstream[()]
        assert v.is_complex()
        for branch in (r.request.backward.reference, r.request.backward.mutated):
            assert branch and branch.input_grads
            torch.testing.assert_close(branch.input_grads[X], v @ w.mH)
            torch.testing.assert_close(branch.input_grads[W], x.mH @ v)
        assert (
            r.representation_result
            and r.representation_result.backward.status == "pass"
        )


def test_materialization_resource_failure_has_evidence(centaur, monkeypatch, tmp_path):
    """Parallel FR-5/6. A fatal materialization preserves the error without a second attempt."""
    from mirage.analysis import summarize
    from mirage.centaur import adapter

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []

    def fail(*args):
        calls.append(1)
        raise torch.OutOfMemoryError("out of memory building input")

    monkeypatch.setattr(adapter, "materialize", fail)
    case = fixture_case()
    with (
        FileJournal(tmp_path, "a") as j,
        pytest.raises(RuntimeError, match="memory building input"),
    ):
        list(
            CentaurAdapter(Engine(), MutationConfig()).run(
                case.api, cases=[case], journal=j
            )
        )
    with FileJournal(tmp_path, "b") as j:
        assert not list(
            CentaurAdapter(Engine(), MutationConfig()).run(
                case.api, cases=[case], journal=j
            )
        )
        stats = summarize(j.events())
        assert (
            stats["counts"]["infra_errors"]
            == stats["counts"]["interrupted_materializations"]
            == 1
        )
        assert len(calls) == 1 and any(
            "memory building input" in k for k in stats["exclusions"]
        )


@pytest.mark.parametrize("shared", [False, True])
def test_noncontiguous_reference_and_fallback(centaur, tmp_path, monkeypatch, shared):
    """Milestone FR-2 INV-11. Prefer contiguous, preserve a shared expanded byte partition."""
    from mirage.centaur.execution import case_id
    from mirage.centaur.replay import replay_case

    _, utils, _ = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def material(api, input_dict, **kwargs):
        return {"args": [input_dict["x"], input_dict["w"]], "kwargs": {}, "inner": {}}

    monkeypatch.setattr(utils, "get_input", material)
    base = torch.arange(3.0)
    x = base.expand(2, 3) if shared else torch.arange(6.0).view(3, 2).t()
    case = replace(fixture_case(), input_dict={"x": x, "w": base[:, None]})
    policy = replace(SearchPolicy(), transforms=("as_strided" if shared else "narrow",))
    with using_policy(policy), FileJournal(tmp_path, "record") as j:
        results = list(
            CentaurAdapter(Engine(), MutationConfig(path_budget=1)).run(
                case.api, cases=[case], journal=j
            )
        )
        variants = [
            r
            for r in results
            if isinstance(r.case, MutationCase) and r.case.variant.primary == X
        ]
        assert variants
        r = variants[0]
        assert r.request and r.request.forward.reference and r.representation_result
        assert r.request.forward.reference_kind == (
            "original" if shared else "contiguous"
        )
        assert r.request.forward.reference.input_states[X].is_contiguous != shared
        assert (
            r.representation_result.forward.status
            == r.representation_result.backward.status
            == "pass"
        )
        cid = case_id(r.case)
        assert (
            bool(j.load(("executions", cid, "reference", "cpu", "0", "end"))) != shared
        )
        assert replay_case(j, cid, case)["status"] == "matched"


def test_nested_call_preserves_inner_primaries(centaur, tmp_path, monkeypatch):
    """Milestone FR-1 INV-3–6. Collect inputs from a factory and its inner call in order."""
    oracle, utils, _ = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def material(api, inputs, **kwargs):
        return {
            "args": [inputs["x"]],
            "kwargs": {},
            "inner": {"args": [inputs["w"]], "kwargs": {}},
        }

    def factory(x):
        return lambda w: x @ w

    def run_api(api, data, **kw):
        fn = utils.get_func(api, lib=kw["lib"])
        us = utils.get_input(api, data, **kw)
        group = fn(*us["args"])
        value = group(*us["inner"]["args"])
        return {"result": value.detach().tolist()}

    monkeypatch.setattr(oracle, "run_api", run_api)
    monkeypatch.setattr(utils, "get_input", material)
    monkeypatch.setattr(utils, "get_func", lambda *args, **kwargs: factory)
    case = fixture_case()
    inner = ("inner", "args", 0)
    with (
        using_policy(replace(SearchPolicy(), transforms=("narrow",))),
        FileJournal(tmp_path, "record") as j,
    ):
        results = list(
            CentaurAdapter(
                Engine(), MutationConfig(path_budget=1, parameter_budget=2)
            ).run(case.api, cases=[case], journal=j)
        )
        assert [
            r.case.variant.primary for r in results if isinstance(r.case, MutationCase)
        ] == [X, inner]
        for result in results[1:]:
            v = result.representation_result
            assert v and v.forward.status == v.backward.status == "pass"
            assert result.request and result.request.backward.mutated
            trace = result.request.backward.mutated
            assert trace.input_grads and set(trace.input_grads) == {X, inner}
            assert trace.rng["inner"] and trace.environment["inner_arguments"]


def test_no_ro_verdict_after_comparison_interrupted(centaur, tmp_path, monkeypatch):
    """Parallel FR-6. After the comparison starts, missing verdicts remain missing."""
    from mirage.analysis import summarize

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    case = fixture_case()
    cfg = MutationConfig(path_budget=1, parameter_budget=2)
    policy = replace(SearchPolicy(), transforms=("narrow",))
    seen = []

    def crash(self, request):
        seen.append(request.primary)
        raise SystemExit

    with (
        using_policy(policy),
        FileJournal(tmp_path, "first") as j,
        monkeypatch.context() as m,
    ):
        m.setattr(RepresentationOracle, "compare", crash)
        with pytest.raises(SystemExit):
            list(CentaurAdapter(Engine(), cfg).run(case.api, cases=[case], journal=j))
    assert seen == [X]
    with using_policy(policy), FileJournal(tmp_path, "second") as j:
        lost, other = CentaurAdapter(Engine(), cfg).run(
            case.api, cases=[case], journal=j
        )
        assert lost.representation_result is None and other.representation_result
        c = summarize(j.events())["counts"]
        assert (
            c["incomplete"]
            == c["ro_aborted"]
            == c["ro_forward"]
            == c["ro_backward"]
            == 1
        )
        assert c["device_executions"] == 7 and c["vjp_calls"] == 4


@pytest.mark.parametrize("change", ["alias", "grad", "extent"])
def test_replay_reports_semantic_input_drift(centaur, monkeypatch, tmp_path, change):
    """Milestone INV-10/11. Data equality cannot hide changed gradient, storage or alias facts."""
    from mirage.centaur.execution import case_id
    from mirage.centaur.replay import replay_case

    _, utils, _ = centaur
    base = torch.arange(4.0).reshape(2, 2)
    case = replace(fixture_case(), input_dict={"x": base, "w": base.view(2, 2)})
    changed = False

    def get_input(api, input_dict, **kw):
        x, w = input_dict.values()
        if changed:
            if change == "alias":
                w = w.clone().view(2, 2)
            elif change == "grad":
                x.requires_grad_(True)
            else:
                backing = torch.arange(5.0)
                x, w = backing[:4].reshape(2, 2), backing[:4].reshape(2, 2)
        return {"args": [x, w], "kwargs": {}, "inner": {}}

    monkeypatch.setattr(utils, "get_input", get_input)
    with FileJournal(tmp_path, "one") as j:
        (r,) = CentaurAdapter(Engine(), MutationConfig()).run(
            case.api, cases=[case], mutation=False, ro=False, journal=j
        )
        assert replay_case(j, case_id(r.case), case)["status"] == "matched"
        changed = True
        evidence = replay_case(j, case_id(r.case), case)
        assert (
            evidence["status"] == "diverged"
            and "device observations" in evidence["differences"]
        )


@pytest.mark.parametrize("scenario", ["nominal", "oom", "lost_after_oom"])
def test_worker_frozen_input_to_analysis(centaur, monkeypatch, tmp_path, scenario):
    """Parallel FR-3–7. Recovered observations neither reissue a call nor retire a fresh worker."""
    import json
    import os
    import threading
    import time
    from dataclasses import asdict

    from mirage.analysis import analyze
    from mirage.centaur.execution import version
    from mirage.cluster import environment, worker
    from mirage.cluster.campaign import (
        PHASES,
        VERSIONS,
        CampaignConfig,
        Item,
        freeze_campaign,
    )
    from mirage.contracts import canonical
    from mirage.storage.wire import pack, sha

    def save(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path

    _, utils, calls = centaur
    base = fixture_case()
    source = {"suffix": 0, "index": 0, "api": base.api, "seed": 23}
    row_id = canonical([base.api, 0, 0, sha(pack(source))])
    data = pack((replace(base, corpus_id=row_id), source))
    (tmp_path / "row.json").write_bytes(data)
    row = {
        "index": 0,
        "file": "row.json",
        "primaries": 2,
        "tensor_list": False,
        "id": row_id,
        "sha256": sha(data),
    }
    apis = tmp_path / "apis.txt"
    apis.write_text(base.api + "\n")
    config = CampaignConfig(
        "synthetic",
        apis,
        (),
        save("index.json", {"apis": {base.api: [row]}}),
        save("policy.json", asdict(replace(SearchPolicy(), transforms=("narrow",)))),
        {
            v: save(
                f"{v}.json",
                {
                    "version": v,
                    "build": v,
                    "fingerprint": "sample-" + v,
                    "python": "fixture",
                    "availability": {base.api: True},
                },
            )
            for v in VERSIONS
        },
        1,
        1,
        1,
        16,
        5,
        60,
        {k: 600 for k in PHASES},
        "B1",
        tmp_path,
        pilot=True,
        path_budget=1,
        parameter_budget=3,
    )
    root = freeze_campaign(config)
    item = Item(version(), "mirage" if scenario == "nominal" else "centaur", base.api)
    folder = root / "items" / item.item_id()
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("MIRAGE_ATTEMPT", "first")
    monkeypatch.setattr(
        environment,
        "verify_environment",
        lambda env: {"bytes": 40 * 2**30, "uuid": "dummy"},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda *args: None
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(worker, "_limits", lambda: None)

    def offline_signals(config):
        return SimpleNamespace(
            start=time.monotonic(),
            stop=threading.Event(),
            done=threading.Event(),
            begin=lambda: None,
            send=lambda *args: None,
            sample=lambda: None,
            monitor=SimpleNamespace(peaks={}, heartbeat_gap=0.5),
            pss_peak_kib=32,
            device_peak_mib=0,
            thread=SimpleNamespace(join=lambda **kwargs: None),
            pipe=os.open(os.devnull, os.O_WRONLY),
        )

    monkeypatch.setattr(worker, "Signals", offline_signals)
    if scenario != "nominal":

        def oom(*args):
            calls.append("attempt")
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

        monkeypatch.setattr(utils, "get_func", lambda *args, **kwargs: oom)
        if scenario == "lost_after_oom":

            class LostWorker(BaseException):
                pass

            commit = FileJournal.commit

            def lose_after_native_return(self, key, record):
                commit(self, key, record)
                if record["event"] == "co_end":
                    raise LostWorker

            with monkeypatch.context() as fault:
                fault.setattr(FileJournal, "commit", lose_after_native_return)
                with pytest.raises(LostWorker):
                    worker.worker(root, item)
        else:
            assert worker.worker(root, item) == 71
        assert not (folder / "DONE").exists()
        assert calls == ["attempt"]
        monkeypatch.setenv("MIRAGE_ATTEMPT", "replacement")
    assert worker.worker(root, item) == 0
    with FileJournal(folder, "test", readonly=True) as j:
        assert j.finalized()
    report = analyze(root)["items"][item.item_id()]
    counts = report["counts"]
    assert report["status"] == "completed"
    assert counts["suspects"] == 0 and counts["originals"] == 1
    assert report["cases"][0]["corpus_id"] == row_id
    if scenario == "nominal":
        assert counts["mutations"] == counts["ro_forward"] == counts["ro_backward"] == 4
        assert counts["completed"] == counts["co_completed"] == 5
        assert counts["device_executions"] == len(calls) == 13
        assert counts["vjp_calls"] == 8 and len(report["primaries"]) == 2
    else:
        assert calls == ["attempt"] and report["co"] == {"cpu_excp": 1}
        assert (
            counts["completed"]
            == counts["infra_errors"]
            == counts["device_executions"]
            == 1
        )


def test_scatter_policy():
    """Milestone FR-2 INV-12. Absolute storage coordinates depend on layout."""
    excluded = SearchPolicy().representation_dependent
    assert "torch.as_strided_scatter" in excluded
    assert "torch.matmul" not in excluded


def test_scatter_offset(centaur, monkeypatch, tmp_path):
    """Milestone FR-1/2 E2E. Keep CO evidence but skip both RO modes for scatter."""
    from mirage.analysis import summarize
    from mirage.contracts import TransformationType as T

    _, utils, _ = centaur
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    api = "torch.as_strided_scatter"
    case = Case(
        api, "scatter", {"input": torch.arange(3.0), "src": torch.tensor([42.0])}
    )

    def get_input(api, input_dict, **kwargs):
        x = input_dict["input"].clone().reshape(3)
        return {"args": [x, input_dict["src"], (1,), (1,), 0], "kwargs": {}}

    utils.get_input = get_input
    utils.get_func = lambda api, lib: torch.as_strided_scatter
    adapter = CentaurAdapter(
        Engine(), MutationConfig(path_budget=1, parameter_budget=3)
    )
    with (
        using_policy(SearchPolicy(transforms=("narrow",))),
        FileJournal(tmp_path, "scatter") as journal,
    ):
        original, *mutants = adapter.run(api, cases=[case], journal=journal)
        counts = summarize(journal.events())["counts"]
    assert torch.equal(
        cast(torch.Tensor, original.executions[0].output),
        torch.tensor([42.0, 1.0, 2.0]),
    )
    offsets = []
    for result in mutants:
        assert isinstance(result.case, MutationCase)
        variant = result.case.variant
        if variant.primary != X:
            continue
        assert variant.replay.path == (T.NARROW,)
        obs = result.executions[0]
        assert obs.reached_api and obs.return_code == 0
        offsets.append(obs.input_states[X].storage_offset)
        assert torch.equal(variant.replacements[X], torch.arange(3.0))
        assert torch.equal(cast(torch.Tensor, obs.output), torch.arange(3.0))
        verdict = result.representation_result
        assert (
            verdict and verdict.forward.status == verdict.backward.status == "skipped"
        )
        assert verdict.forward.reason and verdict.backward.reason
    assert offsets == [1, 2] and torch.equal(
        cast(torch.Tensor, case.input_dict["input"]), torch.arange(3.0)
    )
    assert counts["co_evaluations"] == 1 + len(mutants)
    assert counts["gradient_forwards"] == counts["vjp_calls"] == counts["suspects"] == 0
