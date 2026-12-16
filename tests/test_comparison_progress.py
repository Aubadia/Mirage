"""Parallel FR-6 and Milestone FR-1. Observe the pinned CO loop without reissuing work."""

from typing import Any

import pytest

from mirage.centaur.adapter import CentaurAdapter
from mirage.centaur.execution import IntegrationError, case_id
from mirage.cluster.campaign import PHASES
from mirage.cluster.scheduler import ProgressMonitor
from mirage.contracts import MutationConfig
from mirage.mutation.engine import Engine
from mirage.storage.journal import FileJournal
from tests.test_milestone import centaur as centaur  # noqa: PLC0414
from tests.test_milestone import fixture_case


@pytest.mark.parametrize("scenario", ["all", "mismatch", "exception", "no_outputs"])
def test_centaur_output_progress(centaur, tmp_path, scenario):
    """FR-6, INV-6. Only completed native comparisons advance, with no extra verdict."""
    oracle, _, calls = centaur
    case = fixture_case()
    root = ("comparisons", case_id(case), "co")
    monitor = ProgressMonitor(60, {str(p): 600 for p in PHASES}, now=0)
    now = 0
    completions: list[tuple[int, tuple[str, ...]]] = []
    observations = []
    results = []
    original_run = oracle.run

    def progress(phase: str, key: tuple[str, ...]) -> None:
        monitor.progress(phase, key, now=now)
        if phase == "comparison" and key[:4] == (*root, "output"):
            completions.append((now, key))

    def compare_two(left, right, *, rtol, atol):
        nonlocal now
        now += 10
        monitor.heartbeat(now=now)
        observations.append((monitor.phase, monitor.expired(now=now), rtol, atol))
        if scenario == "exception" and len(observations) == 2:
            raise RuntimeError("comparison interrupted")
        result = (left == right, 0.0, (), None, None)
        results.append(result)
        return result

    def oracle_diff(api, input_dict, atol=1e-8, lib="torch"):
        run = oracle.run(oracle.run_api, api, input_dict, cpu=True, lib=lib)
        assert run["return_code"] == 0
        out = run["output"]["result"]
        for i in range(0 if scenario == "no_outputs" else 66):
            left = out[i % 2]
            right = out[0] if scenario == "mismatch" and i == 1 else left
            result = oracle.compare_two(left, right, rtol=1e-7, atol=atol)
            assert result is results[-1]
            if not result[0]:
                return ("inconsistent", i)
        return ("nominal", "")

    oracle.compare_two = compare_two
    oracle.oracle_diff = oracle_diff

    def run(journal: FileJournal) -> list[Any]:
        return list(
            CentaurAdapter(Engine(), MutationConfig()).run(
                case.api, cases=[case], mutation=False, ro=False, journal=journal
            )
        )

    with FileJournal(tmp_path, "first", streaming=True, notify=progress) as journal:
        if scenario == "exception":
            with pytest.raises(IntegrationError, match="comparison interrupted"):
                run(journal)
        else:
            (result,) = run(journal)
            expected = (
                ("inconsistent", 1) if scenario == "mismatch" else ("nominal", "")
            )
            assert result.oracle_result == expected
            assert len(result.executions) == 1 and result.executions[0].reached_api
        events = [e["event"] for e in journal.events() if e["key"][0] == "comparisons"]
        assert events == [
            "co_start",
            "co_aborted" if scenario == "exception" else "co_end",
        ]
    assert oracle.run is original_run and oracle.compare_two is compare_two
    assert len(calls) == 1
    count = {"all": 66, "mismatch": 2, "exception": 1, "no_outputs": 0}[scenario]
    assert completions == [
        (10 * i, (*root, "output", str(i))) for i in range(1, count + 1)
    ]
    assert observations == [("comparison", None, 1e-7, 0.01)] * (
        count + (scenario == "exception")
    )
    if scenario == "all":
        assert now == 660 and monitor.peaks["comparison"] == 10
    # Reading a completed or aborted CO after restart must never repeat the target.
    with FileJournal(tmp_path, "resume", streaming=True, notify=progress) as resumed:
        recovered = run(resumed)
        if scenario == "exception":
            assert len(recovered) == 1 and recovered[0].oracle_result is None
        else:
            assert not recovered
    assert len(calls) == 1 and len(results) == len(completions) == count
    assert oracle.run is original_run and oracle.compare_two is compare_two


def test_centaur_stalled_output(centaur, tmp_path):
    """FR-6. A live worker cannot excuse a single stalled native comparison."""
    oracle, _, calls = centaur
    case = fixture_case()
    monitor = ProgressMonitor(60, {str(p): 600 for p in PHASES}, now=0)
    now = 0
    expired = []

    def compare_two(*args, **kwargs):
        nonlocal now
        for _ in range(120):
            now += 5
            monitor.heartbeat(now=now)
            expired.append(monitor.expired(now=now))
        raise RuntimeError("unfinished comparison")

    def oracle_diff(api, input_dict, **kwargs):
        result = oracle.run(oracle.run_api, api, input_dict, cpu=True, lib="torch")
        assert result["return_code"] == 0
        return oracle.compare_two(1, 1)

    oracle.compare_two = compare_two
    oracle.oracle_diff = oracle_diff
    with FileJournal(
        tmp_path, "stall", notify=lambda p, k: monitor.progress(p, k, now=now)
    ) as journal:
        with pytest.raises(IntegrationError, match="unfinished comparison"):
            list(
                CentaurAdapter(Engine(), MutationConfig()).run(
                    case.api, cases=[case], mutation=False, ro=False, journal=journal
                )
            )
        assert not any(e["event"] == "co_end" for e in journal.events())
    assert len(calls) == 1 and oracle.compare_two is compare_two
    assert expired == [None] * 119 + ["comparison"]
