"""Parallel Execution FR-1–7 and Milestone RQ1–3, with local fixtures only."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from mirage.analysis import attribution, matched_prefix, ratio
from mirage.cluster.campaign import (
    CONFIGURATIONS,
    PHASES,
    VERSIONS,
    CampaignConfig,
    build_manifest,
    freeze_campaign,
    read_campaign,
    select_cases,
)
from mirage.cluster.placement import fit_cost, pilot_apis, simulate
from mirage.cluster.scheduler import ProgressMonitor, check_allocation
from mirage.mutation.policy import SearchPolicy
from mirage.storage.journal import FileJournal


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def config(tmp_path):
    """One checksummed synthetic source row per API with distinct worker fingerprints."""
    api = "torch.matmul"
    api_list = tmp_path / "apis.txt"
    api_list.write_text(api + "\ntorch.manual_seed\n")
    data = write_json(tmp_path / "input.json", {"synthetic": True})
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    index = {
        "apis": {
            api: [
                {
                    "id": "s0",
                    "index": 0,
                    "file": data.name,
                    "sha256": sha,
                    "primaries": 2,
                    "tensor_list": False,
                }
            ]
        }
    }
    envs = {
        v: write_json(
            tmp_path / f"{v}.json",
            {
                "version": v,
                "build": v + "+cu",
                "fingerprint": "build-" + v,
                "python": sys.executable,
            },
        )
        for v in VERSIONS
    }
    return CampaignConfig(
        "pilot",
        api_list,
        ("torch.manual_seed",),
        write_json(tmp_path / "corpus.json", index),
        write_json(tmp_path / "policy.json", asdict(SearchPolicy())),
        envs,
        2,
        1,
        1,
        16,
        5,
        60,
        {p: 600 for p in PHASES},
        "B1",
        tmp_path,
        pilot=True,
        max_cases_per_api=20,
    )


def test_matrix_and_validation(config):
    """FR-1/2. Immutable settings, exactly two baseline and fourteen search items."""
    rows = build_manifest(config)
    assert rows == build_manifest(config)
    assert len({item.item_id() for item, _ in rows}) == len(rows) == 16
    assert [item.configuration for item, _ in rows].count("centaur") == 2
    assert {item.configuration for item, _ in rows} == set(CONFIGURATIONS)
    assert rows[0][1] == 0 and rows[1][1] == 1
    assert rows[-1][0].configuration == "centaur"
    assert {item.api for item, _ in rows} == {"torch.matmul"}
    for invalid in (
        {"pilot": False},
        {"versions": ("2.7.1",)},
        {"nodes": 0},
        {"heartbeat_interval_seconds": 60},
        {"name": "../../escape"},
        {"max_length": 6},
        {"progress_timeout_seconds": {}},
        {"path_budget": -1},
    ):
        with pytest.raises(ValueError):
            build_manifest(replace(config, **invalid))
    config.api_list.write_text("torch.matmul\ntorch.matmul")
    with pytest.raises(ValueError):
        build_manifest(config)


def test_ordered_samples(config):
    """FR-3. Rank by the prescribed SHA-256 encoding and restore source order."""
    cfg = replace(config, max_cases_per_api=3)
    api = "torch.matmul"

    def rank(i):
        return hashlib.sha256(f'[0,"torch.matmul",{i}]'.encode()).digest()

    assert select_cases(api, 10, cfg) == sorted(sorted(range(10), key=rank)[:3])
    assert select_cases(api, 2, cfg) == [0, 1]
    assert not select_cases(api, 0, cfg)
    with pytest.raises(ValueError):
        select_cases(api, -1, cfg)
    profiles = {
        f"torch.op{i}": [{"primaries": i % 4, "tensor_list": i % 5 == 0}]
        * ((i % 11) + 1)
        for i in range(100)
    }
    assert len(set(pilot_apis(profiles, 0))) == 32
    assert pilot_apis(profiles, 0) == pilot_apis(
        dict(reversed(list(profiles.items()))), 0
    )


def test_campaign_freeze_and_corruption(config):
    """FR-1/2/3/7 E2E. Only a frozen verified manifest can be resumed."""
    root = freeze_campaign(config)
    assert root == config.output_root / config.name
    assert len((root / "manifest.jsonl").read_text().splitlines()) == 16
    frozen = read_campaign(root)
    assert frozen.name == config.name and frozen.pilot
    with pytest.raises((FileExistsError, ValueError)):
        freeze_campaign(config)
    (root / "search_policy.json").write_text("{}")
    with pytest.raises((ValueError, IOError)):
        read_campaign(root)


def test_corpus_checksums(config):
    """FR-3. A modified artifact is not a new source record."""
    (config.output_root / "input.json").write_text("changed")
    with pytest.raises((ValueError, IOError)):
        freeze_campaign(config)


def test_nonnegative_model_and_simulator():
    """FR-2. Identify full-rank models only and handle windows longer than 48 h."""
    rows = [(10, 10, 24), (10, 20, 44), (20, 30, 65), (20, 50, 105)]
    assert fit_cost(rows, baseline=False) == pytest.approx((3, 0.1, 2))
    assert fit_cost([(20, 5, 2), (20, 10, 3), (20, 20, 4)], baseline=False) is None
    assert fit_cost([(10, 5, 4), (20, 15, 5)], baseline=True) == pytest.approx(
        (3, 0.1, 0)
    )
    makespan, imbalance = simulate([[200000, 2, 3], [200000]], 1)
    assert imbalance is not None and makespan == 200005 and imbalance > 1


def test_progress_and_allocation():
    """FR-4/6. Liveness does not reset the operation clock or vice versa."""
    deadlines: dict[str, float] = {phase: 100.0 for phase in PHASES}
    deadlines["mutation"] = 20
    m = ProgressMonitor(60, deadlines, now=0)
    m.progress("mutation", ("step", "0"), now=1)
    m.heartbeat(now=15)
    m.progress("mutation", ("step", "0"), now=16)
    assert m.expired(now=22) == "mutation"
    m = ProgressMonitor(60, deadlines, now=0)
    m.progress("materialization", ("case", "3"), now=50)
    assert m.expired(now=61) == "heartbeat"
    assert check_allocation(2, 1, 5, 16, 40, 4) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        check_allocation(4, 1, 4, 16, 80, 4)
    with pytest.raises(ValueError):
        check_allocation(4, 1, 5, 16, 64, 4)


def test_journal_idempotence_recovery_and_fencing(tmp_path):
    """FR-4/6/7. Single writer, torn tails and corrupted committed prefix."""
    key = ("exploration", "path", "0")
    first = FileJournal(tmp_path, "a")
    with first:
        first.commit(key, {"path": [1], "event": "issue"})
        first.commit(key, {"path": [1], "event": "issue"})
        assert len(list(first.entries())) == 1
        with pytest.raises(ValueError):
            first.commit(key, {"path": [2]})
        with pytest.raises(RuntimeError), FileJournal(tmp_path, "b"):
            pytest.fail("second writer acquired an active claim")
    with (tmp_path / "exploration.jsonl").open("ab") as stream:
        stream.write(b'{"partial":')
    with FileJournal(tmp_path, "b") as second:
        assert second.load(key) == {"path": [1], "event": "issue"}
        assert second.load(("unknown",)) is None
        with pytest.raises(RuntimeError):
            first.commit(("case", "1"), {"event": "submit"})
        second.commit(("executions", "2"), {"v": "saved"})
        assert [k for k, _ in second.entries()] == [key, ("executions", "2")]
    (tmp_path / "exploration.jsonl").write_bytes(b"broken")
    with pytest.raises(IOError), FileJournal(tmp_path, "c"):
        pytest.fail("unverified prefix")


def test_rq_budgets_and_attribution():
    """Milestone RQ1/RQ2. Truncate at unknown cost and never split live comparisons."""
    assert matched_prefix(
        [(2, True)] * 3, [(2, True), (2, True), (1, True), (2, True)]
    ) == (4, 2, 2)
    assert matched_prefix([(2, True)] * 2, [(2, True), (1, True)]) == (2, 1, 1)
    assert matched_prefix([(2, True)], [(1, True), (2, True)]) is None
    assert matched_prefix(
        [(1, False), (1, True), (None, False), (2, True)], [(2, True)] * 2
    ) == (2, 2, 1)
    assert attribution({"co", "forward", "backward"}) == "CO and RO"
    assert attribution({"backward"}) == "RO backward only"
    assert ratio(0, 0) is None and ratio(2, 1) == 2


def test_cli_no_launch_and_no_torch_in_supervisor():
    """FR-4 D1. Help and launcher imports do not initialize PyTorch or submit work."""
    out = subprocess.run(
        [sys.executable, "-m", "mirage", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for name in (
        "prepare",
        "preflight",
        "manifest",
        "pilot",
        "run",
        "resume",
        "replay",
        "analyze",
    ):
        assert name in out.stdout
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import mirage.scheduler, mirage.cli, sys; assert 'torch' not in sys.modules",
        ],
        check=True,
    )
    script = Path(__file__).parents[1] / "scripts" / "nano4.sbatch"
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert "#SBATCH --account=ACD115198" in script.read_text()
    assert "#SBATCH --partition=8gpus" in script.read_text()


def test_pilot_worker_count():
    """Parallel validation. Exclude divergences and unsafe memory, break ties by W."""
    from mirage.cluster.pilot import choose_workers

    assert (
        choose_workers(
            {1: (True, 3.0), 2: (True, 6.0), 4: (True, 6.0), 8: (False, 20.0)}
        )
        == 2
    )
    with pytest.raises(ValueError):
        choose_workers({1: (False, 3.0)})


def test_infra_does_not_become_a_finding():
    """Parallel INV-6. Keep raw classifications and costs, exclude OOM suspects."""
    from mirage.analysis import summarize

    def entry(e, **data):
        return {
            "event": e,
            "key": ("executions", "id", "co", "cuda", "0", e),
            "summary": data,
        }

    result = summarize(
        [
            entry("case_start", original=True, corpus_id="source"),
            entry("co_start"),
            entry("device_start"),
            entry("device_entered", device="cuda", role="co", mode="original"),
            entry("device_end", mode="original", role="co", infra_error=True),
            entry("co_end", category="gpu_excp"),
            entry("case_end", completed=True),
        ]
    )
    assert (
        result["co"] == {"gpu_excp": 1} and result["counts"]["device_executions"] == 1
    )
    assert result["counts"]["infra_errors"] == 1 and not result["counts"]["suspects"]
    assert result["cases"][0]["sources"] == []


def test_analysis_budget_union_and_projection(config, tmp_path):
    """Milestone RQ1/2, Parallel FR-7 E2E. Published per-API example and evidence unions."""
    from mirage.analysis import analyze
    from mirage.cli import dispatch
    from mirage.storage.journal import file_sha

    matrix = {
        "torch.a": ([2, 2, 2], [2, 2, 1, 2]),
        "torch.b": ([2, 2], [2, 1]),
        "torch.c": ([2], [1, 2]),
    }
    row = json.loads(config.corpus_index.read_bytes())["apis"]["torch.matmul"][0]
    config.api_list.write_text("\n".join(matrix))
    write_json(
        config.corpus_index,
        {
            "apis": {
                api: [{**row, "index": i, "id": str(i)} for i in range(len(costs[0]))]
                for api, costs in matrix.items()
            }
        },
    )
    root = freeze_campaign(config)
    confirmations = []
    for api, costs in matrix.items():
        for group, charges in zip(("centaur", "mirage"), costs, strict=True):
            name = f"2.15.0/{group}/{api}"
            with FileJournal(root / "items" / name, "fixture") as j:
                for i, n in enumerate(charges):
                    cid = str(i)

                    def log(*parts, event, j=j, cid=cid, **data):
                        j.commit(
                            ("executions", cid, *parts),
                            {"event": event, "summary": data},
                        )

                    log(
                        "case",
                        "start",
                        event="case_start",
                        original=group == "centaur" or i == 0,
                        corpus_id=cid,
                    )
                    log("co", "start", event="co_start")
                    for device in ("cpu", "cuda")[:n]:
                        log(
                            "co",
                            device,
                            "0",
                            "entered",
                            event="device_entered",
                            device=device,
                            role="co",
                            mode="original",
                        )
                        log(
                            "co",
                            device,
                            "0",
                            "end",
                            event="device_end",
                            mode="original",
                            role="co",
                        )
                    log("co", "end", event="co_end", category="inconsistent")
                    if group == "mirage" and i > 0:
                        log(
                            "ro",
                            "end",
                            event="ro_end",
                            device="cpu",
                            reference="contiguous",
                            forward="mismatch",
                            backward="mismatch",
                        )
                    log("case", "end", event="case_end", completed=True)
                    for source, bug in (
                        ("co", "shared" if i == 0 else "tail"),
                        ("forward", "shared"),
                        ("backward", "only-grad"),
                        ("co", "replay"),
                    ):
                        if bug == "tail" and (api != "torch.a" or i != 2):
                            continue
                        confirmations.append(
                            {
                                "item": name,
                                "case_id": cid,
                                "bug": bug,
                                "source": source,
                                "historical": bug == "shared",
                                "confirmed": True,
                                "reproduced": True,
                                "replay_only": bug == "replay",
                            }
                        )
                j.finalize(
                    {
                        "status": "completed",
                        "item": name,
                        "campaign": file_sha(root / "campaign.json"),
                        "elapsed": 2,
                    }
                )
    notes = tmp_path / "confirmed.jsonl"
    notes.write_text("\n".join(json.dumps(c) for c in confirmations))
    report = analyze(root, notes)
    old, new = map(report["releases"].get, VERSIONS)
    assert new["rq1"]["matched_cost"] == 6 and new["rq1"]["excluded"] == ["torch.c"]
    assert new["rq1"]["bugs"] == {"centaur": ["shared"], "mirage": ["shared"]}
    assert old["rq1"]["matched_cost"] == 0 and old["rq1"]["bugs"]["mirage"] == []
    groups = new["configurations"]
    assert groups["mirage"]["unique_confirmed_bugs"] == 3
    assert groups["mirage"]["attribution"] == {
        "CO and RO": 1,
        "CO only": 1,
        "RO backward only": 1,
    }
    assert groups["mirage"]["historical"] == ["shared"]
    co, ro = groups["mirage-wo-ro"], groups["mirage-wo-co"]
    assert (
        co["counts"]["device_executions"] == 13 and co["counts"]["co_evaluations"] == 8
    )
    assert "ro_forward" not in co["counts"] and "co_evaluations" not in ro["counts"]
    assert ro["counts"]["ro_forward"] == ro["counts"]["ro_backward"] == 5
    for offline in (co, ro):
        assert (
            offline["additional_calls"] == 0 and offline["unique_confirmed_bugs"] == 2
        )
        assert not ({"elapsed", "throughput", "times"} & offline.keys())
    assert (
        report["incomplete"] and old["configurations"]["mirage"]["valid_rate"] is None
    )
    target = tmp_path / "report.json"
    assert (
        dispatch(
            [
                "analyze",
                str(root),
                "--confirmations",
                str(notes),
                "--output",
                str(target),
            ]
        )
        == 0
    )
    assert json.loads(target.read_bytes())["releases"] == report["releases"]
    assert dispatch(["status", str(root)]) == 0


def test_pilot_stage_constraints_and_placement(config):
    """Parallel FR-2/3, Validation. Match sampled counts and stage resources."""
    from mirage.cluster.placement import evaluate_placement

    for stage, opts in (
        ("sweep", {"nodes": 2}),
        ("functional", {"nodes": 1, "workers_per_gpu": 2}),
        ("four", {"nodes": 1}),
    ):
        with pytest.raises(ValueError):
            freeze_campaign(replace(config, name="wrong-" + stage, **opts), stage=stage)
    base = replace(config, name="cap", nodes=1, max_cases_per_api=1)
    payload = json.loads(config.corpus_index.read_bytes())
    row = payload["apis"]["torch.matmul"][0]
    payload["apis"]["torch.matmul"] = [
        {**row, "index": i, "id": str(i)} for i in range(3)
    ]
    write_json(config.corpus_index, payload)
    root = freeze_campaign(base, stage="sweep")
    rows = [
        json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()
    ]
    assert {row["weight"] for row in rows} == {1, 1025}
    assert json.loads((root / "campaign.json").read_bytes())["population"][
        "torch.matmul"
    ] == [3, 6]
    samples = {}
    profiles = {"torch.unsampled": [{"primaries": 6}] * 30}
    for i, (n, m) in enumerate(((6, 7), (7, 10), (8, 12), (10, 9), (18, 22), (19, 30))):
        api = f"torch.op{i}"
        profiles[api] = [{"primaries": 1}] * n
        for group in ("2.15.0/mirage", "2.7.1/centaur"):
            beta = 0 if group.endswith("centaur") else 2
            samples[f"{group}/{api}"] = {
                "n": n,
                "m": m,
                "seconds": 3 + 0.1 * n + beta * m,
                "completed": True,
                "prefix": (10, 12, 4 + beta * 12) if n > 10 else None,
            }
    result = evaluate_placement(
        samples, profiles, ("2.15.0/mirage", "2.7.1/centaur"), 256, 1
    )
    assert result["coefficients"]["2.15.0/mirage"] == pytest.approx((3, 0.1, 2))
    assert "torch.unsampled" in result["outside_sample"]["2.15.0/mirage"]
    assert len(result["held_out"]["predictions"]) == 12
    assert not result["errors"]
    samples["2.15.0/mirage/torch.op4"]["prefix"] = None
    fallback = evaluate_placement(
        samples, profiles, ("2.15.0/mirage", "2.7.1/centaur"), 256, 1
    )
    assert (
        fallback["errors"]
        and fallback["placement"] == "B1"
        and fallback["held_out"]["B2"] is None
    )


def _mock_stage(config, stage, *, different=False, stop=False):
    """Build a journal fixture with measurements only, never execute a target."""
    from mirage.cluster.campaign import manifest_rows
    from mirage.storage.journal import file_sha

    root = freeze_campaign(config, stage=stage)
    for item, _ in manifest_rows(root):
        name = item.item_id()
        history = [{"startup_seconds": 0.01, "host": "first", "job": "1"}]
        with FileJournal(root / "items" / name, "fixture") as j:
            j.commit(
                ("executions", "worker", "1"),
                {"event": "worker", "summary": history[0]},
            )
            if stop:
                j.commit(
                    ("executions", "supervisor", "1"),
                    {"event": "external", "summary": {"host": "first", "attempt": "1"}},
                )
                history.append({"startup_seconds": 0.01, "host": "second", "job": "2"})
                j.commit(
                    ("executions", "worker", "2"),
                    {"event": "worker", "summary": history[1]},
                )
            j.commit(
                ("executions", "example", "case", "start"),
                {
                    "event": "case_start",
                    "summary": {"original": True, "corpus_id": "s0"},
                },
            )
            j.commit(
                ("comparisons", "example", "co", "end"),
                {
                    "event": "co_end",
                    "summary": {"category": "inconsistent" if different else "nominal"},
                },
            )
            j.commit(
                ("executions", "example", "case", "end"),
                {"event": "case_end", "summary": {"completed": True}},
            )
            j.finalize(
                {
                    "item": name,
                    "campaign": file_sha(root / "campaign.json"),
                    "status": "completed",
                    "history": history,
                    "counts": {"originals": 1, "completed": 1, "incomplete": 0},
                    "restarts": 0,
                    "times": {},
                    "latency": {},
                    "elapsed": 2,
                    "prefix_seconds": None,
                    "resources": {
                        "device_bytes": 40 * 2**30,
                        "device_peak_mib": 2048,
                        "pss_peak_kib": 2048,
                    },
                    "phase_gaps": {"mutation": 250, "checkpoint": 0.1},
                    "heartbeat_gap": 3,
                }
            )
    return root


def test_pilot_decision_and_formal_admission(config, tmp_path):
    """Parallel validation E2E. Physical sweeps, held-out fallback and distinct recovery evidence."""
    from mirage.cli import dispatch
    from mirage.cluster.pilot import pilot_report

    for path in config.environments.values():
        env = json.loads(path.read_bytes())
        env.update(
            availability={"torch.matmul": True},
            bytes=40 * 2**30,
            driver="fixture",
            gpu="fixture",
            capability=[9, 0],
            preflight={"status": "passed"},
        )
        write_json(path, env)
    base = replace(config, nodes=1)
    one = _mock_stage(replace(base, name="w1"), "sweep")
    two = _mock_stage(
        replace(base, name="w2", workers_per_gpu=2), "sweep", different=True
    )
    node = _mock_stage(replace(base, name="node"), "node")
    functional = _mock_stage(replace(base, name="functional"), "functional")
    settings = pilot_report([one, two], node, None, 4)
    assert (
        settings["workers_per_gpu"] == 1
        and settings["placement"] == "B1"
        and not settings["accepted"]
    )
    assert not settings["concurrency"][2][0]
    assert settings["progress_timeout_seconds"]["mutation"] == 750
    model = write_json(tmp_path / "timing.json", settings)
    four_cfg = replace(base, nodes=4, name="four", pilot_evidence=model)
    four = _mock_stage(four_cfg, "four")
    check = _mock_stage(replace(four_cfg, name="recovery"), "recovery", stop=True)
    with pytest.raises(ValueError):
        pilot_report([one, two], node, check, 4)
    pending = pilot_report([one, two], node, four, 4)
    assert not pending["accepted"] and pending["missing_checks"]
    observed = pilot_report(
        [one, two], node, four, 4, functional=functional, recovery=check
    )
    assert observed["accepted"] and observed["gpus_per_node"] == 1
    assert observed["infeasible"].keys() == {"4", "8"}
    approved = write_json(tmp_path / "verified.json", observed)
    formal = replace(
        config,
        name="formal-test",
        pilot=False,
        max_cases_per_api=None,
        pilot_evidence=approved,
        progress_timeout_seconds=observed["progress_timeout_seconds"],
    )
    assert len(build_manifest(formal)) == 16
    for key, value in (
        ("seed", 1),
        ("path_budget", 1),
        ("parameter_budget", 2),
        ("paths_per_target", 1),
        ("gpus_per_node", 4),
        ("headroom_gib", 0),
        ("accepted", False),
    ):
        write_json(approved, {**observed, key: value})
        with pytest.raises(ValueError):
            build_manifest(formal)
    write_json(approved, observed)
    cfg = write_json(tmp_path / "config.json", base.as_dict())
    assert (
        dispatch(
            [
                "manifest",
                str(cfg),
                "--formal",
                "--evidence",
                str(approved),
                "--name",
                "full",
                "--nodes",
                "4",
            ]
        )
        == 0
    )
    full = read_campaign(tmp_path / "full")
    assert (
        not full.pilot
        and full.nodes == 4
        and full.progress_timeout_seconds["mutation"] == 750
    )
    assert not full.max_cases_per_api and len(build_manifest(full)) == 16


def test_measured_pilot_window_and_overhead(config):
    """Parallel D6. Keep overhead outside item models and predict it exactly once."""
    from mirage.cluster.pilot import pilot_report
    from mirage.storage.journal import file_sha

    base = replace(config, nodes=1)
    sweep = _mock_stage(replace(base, name="sweep-one"), "sweep")
    node = _mock_stage(replace(base, name="first"), "node")
    for folder in (sweep, node):
        window = folder / "submissions"
        window.mkdir()
        write_json(
            window / "example.json",
            {
                "campaign": file_sha(folder / "campaign.json"),
                "job": "1",
                "node": 0,
                "started": 10,
                "ended": 50,
                "outcome": "finished",
                "launcher_seconds": 3,
                "shutdown_seconds": 2,
                "elapsed": 40,
            },
        )
    report = pilot_report([sweep], node, None, 4, available_cpus=2)
    assert report["node"]["elapsed"] == 40 and report["launcher_shutdown_seconds"] == 5
    assert report["concurrency"][1] == (True, 16 / 40)
    model = write_json(config.output_root / "model.json", report)
    root = freeze_campaign(
        replace(base, name="predicted", nodes=4, pilot_evidence=model), stage="four"
    )
    estimate = json.loads((root / "campaign.json").read_bytes())["estimate"]
    assert estimate["total_seconds"] == estimate["makespan"] + 5
    assert estimate["launcher_shutdown_seconds"] == 5


def test_pilot_rejects_wrong_corpus_id(config):
    """Parallel FR-3/7. Counts alone cannot validate the sequence of verified source IDs."""
    from mirage.cluster.campaign import manifest_rows
    from mirage.cluster.pilot import _measure
    from mirage.storage.journal import file_sha

    root = freeze_campaign(replace(config, nodes=1), stage="sweep")
    item = next(manifest_rows(root))[0].item_id()
    with FileJournal(root / "items" / item, "sample") as j:
        j.commit(
            ("executions", "example", "case", "start"),
            {
                "event": "case_start",
                "summary": {"original": True, "corpus_id": "different"},
            },
        )
        j.commit(
            ("executions", "example", "case", "end"),
            {"event": "case_end", "summary": {"completed": True}},
        )
        j.finalize(
            {
                "campaign": file_sha(root / "campaign.json"),
                "item": item,
                "status": "completed",
                "history": [{"startup_seconds": 0.1, "host": "test"}],
                "counts": {"originals": 1, "completed": 1, "incomplete": 0},
                "times": {},
                "resources": {
                    "device_bytes": 40 * 2**30,
                    "device_peak_mib": 1024,
                    "pss_peak_kib": 1024,
                },
                "phase_gaps": {},
                "heartbeat_gap": 1,
                "latency": {},
                "elapsed": 1,
                "prefix_seconds": None,
            }
        )
    assert any("corpus" in e and item in e for e in _measure(root, "sweep", 2).errors)


@pytest.mark.parametrize("key", ["fixture_sha256", "tolerances"])
def test_cross_build_compatibility_inputs_match(config, key):
    """Milestone D1 INV-7. Both build gates must share portable values and tolerance inputs."""
    for v, path in config.environments.items():
        env = json.loads(path.read_bytes())
        env["preflight"] = {"status": "passed", key: v}
        write_json(path, env)
    with pytest.raises(ValueError, match=key):
        build_manifest(config)


def test_manifest_checks_pinned_centaur_contents(config):
    """Parallel FR-1/3. One revision label cannot excuse differing loaded Centaur files."""
    for v, path in config.environments.items():
        record = json.loads(path.read_bytes())
        write_json(
            path, {**record, "centaur_revision": "same", "centaur_files": "files-" + v}
        )
    with pytest.raises(ValueError, match="centaur_files"):
        build_manifest(config)


@pytest.mark.parametrize("field", ["availability", "isolation_prefix", "preflight"])
def test_pilot_binds_complete_environment_record(config, tmp_path, field):
    """Parallel FR-1/5. A changed gate or launcher cannot reuse previously measured evidence."""
    from mirage.cluster.pilot import pilot_report

    base = replace(config, nodes=1)
    one = _mock_stage(replace(base, name="control"), "sweep")
    report = pilot_report([one], None, None, 4, available_cpus=2)
    measured = write_json(tmp_path / "pilot.json", report)
    checked = replace(base, pilot_evidence=measured)
    assert len(build_manifest(checked)) == 16
    path = config.environments["2.7.1"]
    env = json.loads(path.read_bytes())
    env[field] = {
        "availability": {"torch.matmul": False},
        "isolation_prefix": ["new-site-runtime"],
        "preflight": {"status": "failed"},
    }[field]
    write_json(path, env)
    with pytest.raises(ValueError, match="evidence"):
        build_manifest(checked)


@pytest.mark.parametrize(
    ("durations", "expected"),
    [
        ((), None),
        ((None, None), None),
        ((0.5, None), None),
        ((0.0, 0.0), 0.0),
        ((0.5, 0.25), 0.75),
    ],
)
def test_rq2_gradient_time(config, durations, expected):
    """Milestone RQ2 and Parallel FR-7. Distinguish missing timings from measured zero."""
    from mirage.analysis import analyze

    root = freeze_campaign(config)
    if durations:
        with FileJournal(
            root / "items/2.15.0/mirage/torch.matmul", "fixture"
        ) as journal:
            for suffix, elapsed in zip(((), ("vjp",)), durations, strict=True):
                kind = "vjp" if suffix else "device"
                for stage in ("entered", "end"):
                    journal.commit(
                        (
                            "executions",
                            "example",
                            "gradient_reference",
                            "cpu",
                            "0",
                            *suffix,
                            stage,
                        ),
                        {
                            "event": f"{kind}_{stage}",
                            "summary": {
                                "mode": "gradient",
                                "role": "gradient_reference",
                                "device": "cpu",
                            },
                            "elapsed": elapsed if stage == "end" else None,
                        },
                    )
    releases = analyze(root)["releases"]
    assert releases["2.15.0"]["rq2_gradient_seconds"] == expected
    assert releases["2.7.1"]["rq2_gradient_seconds"] is None


def _pilot_review_timing(root, seconds):
    """Give otherwise equivalent fixtures deterministic throughput."""
    from mirage.storage.journal import file_sha

    directory = root / "submissions"
    directory.mkdir()
    write_json(
        directory / "measured.json",
        {
            "campaign": file_sha(root / "campaign.json"),
            "job": "1",
            "node": 0,
            "started": 10,
            "ended": 10 + seconds,
            "outcome": "finished",
            "launcher_seconds": 1,
            "shutdown_seconds": 1,
        },
    )


@pytest.mark.parametrize("cpus,winner", [(2, 1), (3, 2)])
def test_pilot_review_cpu_limit(config, cpus, winner):
    """Parallel FR-4, Pilot. Enforce W*T+1 even for completed, faster sweeps."""
    from mirage.cluster.pilot import pilot_report

    base = replace(config, nodes=1)
    one = _mock_stage(replace(base, name="w1"), "sweep")
    two = _mock_stage(replace(base, name="w2", workers_per_gpu=2), "sweep")
    _pilot_review_timing(one, 40)
    _pilot_review_timing(two, 20)
    report = pilot_report([one, two], None, None, 4, available_cpus=cpus)
    assert report["workers_per_gpu"] == winner
    assert report["concurrency"][2] == (cpus >= 3, 16 / 20)
    if cpus == 2:
        assert report["infeasible"]["2"] == "CPUs"


def test_pilot_review_cpu_control(config):
    """Parallel FR-4. One CPU cannot host both the control and supervisor."""
    from mirage.cluster.pilot import pilot_report

    control = _mock_stage(replace(config, nodes=1), "sweep")
    with pytest.raises(ValueError):
        pilot_report([control], None, None, 4, available_cpus=1)


@pytest.mark.parametrize("with_node", [False, True])
def test_pilot_review_deadlines(config, monkeypatch, with_node):
    """Parallel FR-1/6 E2E. Carry verified gaps into the next frozen stage."""
    from mirage.cli import dispatch
    from mirage.cluster.pilot import pilot_report

    base = replace(config, nodes=1)
    control = _mock_stage(replace(base, name="w1"), "sweep")
    node = _mock_stage(replace(base, name="node"), "node") if with_node else None
    finalize = FileJournal.finalize

    def longer_gap(journal, summary):
        finalize(
            journal,
            {
                **summary,
                "phase_gaps": {"gradient_execution": 310, "mutation": 10},
                "heartbeat_gap": 25,
            },
        )

    monkeypatch.setattr(FileJournal, "finalize", longer_gap)
    functional = _mock_stage(replace(base, name="functional"), "functional")
    report = pilot_report(
        [control], node, None, 4, functional=functional, available_cpus=2
    )
    evidence = write_json(config.output_root / "report.json", report)
    cfg = write_json(config.output_root / "cfg.json", base.as_dict())
    stage = "four" if with_node else "node"
    assert (
        dispatch(
            [
                "pilot",
                str(cfg),
                "--stage",
                stage,
                "--name",
                "next",
                "--evidence",
                str(evidence),
            ]
        )
        == 0
    )
    frozen = read_campaign(config.output_root / "next")
    assert frozen.progress_timeout_seconds["gradient_execution"] == 930
    assert frozen.progress_timeout_seconds["mutation"] == 750
    assert frozen.progress_timeout_seconds["checkpoint"] == 600
    assert frozen.heartbeat_timeout_seconds == 75
    assert not report["accepted"]


def test_pilot_review_incomplete_case(config, monkeypatch):
    """Parallel FR-6/7. Match durable completions to submitted identities."""
    from mirage.cluster.pilot import pilot_report

    finalize = FileJournal.finalize

    def incomplete(journal, summary):
        journal.commit(
            ("executions", "unfinished", "case", "start"),
            {"event": "case_start", "summary": {"original": False, "corpus_id": "s0"}},
        )
        finalize(journal, summary)

    monkeypatch.setattr(FileJournal, "finalize", incomplete)
    control = _mock_stage(replace(config, nodes=1), "sweep")
    with pytest.raises(ValueError, match="control"):
        pilot_report([control], None, None, 4)


def test_pilot_review_missing_timing(config, monkeypatch):
    """Parallel FR-2, Pilot. An API unsupported everywhere has no calibration."""
    from mirage.cluster.pilot import pilot_report

    data = json.loads(config.corpus_index.read_bytes())
    data["apis"]["torch.mm"] = data["apis"]["torch.matmul"]
    write_json(config.corpus_index, data)
    config.api_list.write_text("torch.matmul\ntorch.mm\n")
    for path in config.environments.values():
        env = json.loads(path.read_bytes())
        write_json(
            path, {**env, "availability": {"torch.matmul": True, "torch.mm": False}}
        )
    finalize = FileJournal.finalize

    commit = FileJournal.commit

    def supported_events(journal, key, record):
        if journal.root.name != "torch.mm" or record["event"] in ("worker", "final"):
            commit(journal, key, record)

    monkeypatch.setattr(FileJournal, "commit", supported_events)

    def unsupported(journal, summary):
        if summary["item"].endswith("/torch.mm"):
            summary = {
                **summary,
                "status": "unsupported",
                "counts": {"device_executions": 0},
            }
        finalize(journal, summary)

    monkeypatch.setattr(FileJournal, "finalize", unsupported)
    base = replace(config, nodes=1)
    control = _mock_stage(replace(base, name="w1"), "sweep")
    node = _mock_stage(replace(base, name="node"), "node")
    report = pilot_report([control], node, None, 4, available_cpus=2)
    assert report["placement"] == "B1"
    assert len(report["node"]["unsupported"]) == 16
    assert set(report["b1_seconds_per_weight"].values()) == {None}
    evidence = write_json(config.output_root / "report.json", report)
    four = freeze_campaign(
        replace(base, name="four", nodes=4, pilot_evidence=evidence), stage="four"
    )
    assert json.loads((four / "campaign.json").read_bytes())["estimate"] is None


@pytest.mark.parametrize(
    "fault",
    ["producer", "settings", "checksums", "policy_file", "policy_digest", "stage"],
)
def test_frozen_configuration_is_complete(config, fault):
    """Parallel FR-1/7. A valid outer checksum cannot select another implementation."""
    from mirage.cli import dispatch
    from mirage.storage.journal import file_sha

    root = freeze_campaign(config)
    record = root / "campaign.json"
    data = json.loads(record.read_bytes())
    if fault == "producer":
        data["created_by"] = "other-campaign"
    elif fault == "settings":
        del data["settings"]["parameter_budget"]
    elif fault == "checksums":
        del data["checksums"]["manifest.jsonl"]
    elif fault == "policy_file":
        data["settings"]["search_policy"] = str(config.search_policy)
    elif fault == "policy_digest":
        data["policy"] = "different"
    else:
        data["stage"] = "obsolete"
    write_json(record, data)
    (root / "campaign.sha256").write_text(file_sha(record))
    with pytest.raises((ValueError, OSError)):
        read_campaign(root)
    with pytest.raises(SystemExit) as exc:
        dispatch(["status", str(root)])
    assert exc.value.code == 2


def test_resolve_policy_before_freeze(config):
    """Parallel FR-1. Editable shorthand must become an explicit, bound policy."""
    write_json(config.search_policy, {"candidate_limit": 11})
    root = freeze_campaign(config)
    frozen = read_campaign(root)
    expected = SearchPolicy(candidate_limit=11)
    assert json.loads(frozen.search_policy.read_bytes()) == json.loads(
        json.dumps(asdict(expected))
    )
    assert json.loads((root / "campaign.json").read_bytes())["policy"] == (
        expected.fingerprint()
    )


@pytest.mark.parametrize("fault", ["index", "workers", "missing", "sources"])
def test_reject_stale_provenance(config, fault):
    """Parallel FR-1/3. Even two matching workers must use the pinned implementation."""
    from mirage.centaur.execution import CENTAUR_REVISION

    index = json.loads(config.corpus_index.read_bytes())
    if fault != "missing":
        index["centaur"] = "old" if fault == "index" else CENTAUR_REVISION
    write_json(config.corpus_index, index)
    for path in config.environments.values():
        record = json.loads(path.read_bytes())
        record["centaur_revision"] = "old" if fault == "workers" else CENTAUR_REVISION
        if fault == "sources":
            record["mirage_files"] = "old"
        write_json(path, record)
    with pytest.raises(ValueError, match="Mirage" if fault == "sources" else "Centaur"):
        freeze_campaign(config)
    assert not config.root.exists()


def test_reject_stale_launcher_before_claim(config, monkeypatch):
    """Parallel FR-4/7 E2E. Historical status works, a different launcher cannot resume."""
    from mirage.cli import dispatch
    from mirage.cluster import scheduler
    from mirage.storage.journal import file_sha

    root = freeze_campaign(config)
    record = root / "campaign.json"
    data = json.loads(record.read_bytes())
    for version in VERSIONS:
        name = f"environments/{version}.json"
        path = root / name
        env = json.loads(path.read_bytes())
        write_json(path, {**env, "mirage_files": "previous checkout"})
        data["checksums"][name] = file_sha(path)
    write_json(record, data)
    (root / "campaign.sha256").write_text(file_sha(record))
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "8")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    monkeypatch.setattr(scheduler, "_signals", lambda: None)
    monkeypatch.setattr(
        scheduler, "_run_steps", lambda *args: pytest.fail("started stale steps")
    )
    assert dispatch(["status", str(root)]) == 0
    with pytest.raises(ValueError, match="Mirage"):
        scheduler.launch_node(root)
    assert not (root / "submissions").exists()


def test_incomplete_pilot_evidence_has_no_template_fallback(config):
    """Parallel FR-1/6. Missing measured settings cannot inherit provisional values."""
    from mirage.cli import dispatch
    from mirage.cluster.pilot import pilot_report

    base = replace(config, name="control", nodes=1)
    sweep = _mock_stage(base, "sweep")
    report = pilot_report([sweep], None, None, 4, available_cpus=2)
    del report["workers_per_gpu"]
    path = write_json(config.output_root / "evidence.json", report)
    cfg = write_json(config.output_root / "editable.json", config.as_dict())
    with pytest.raises(SystemExit) as exc:
        dispatch(["pilot", str(cfg), "--stage", "node", "--evidence", str(path)])
    assert exc.value.code == 2 and not config.root.exists()


@pytest.mark.parametrize("field", ["workers_per_gpu", "headroom_gib", "policy"])
def test_incomplete_evidence_in_config(config, field):
    """Parallel FR-1/4. File and command-line evidence have the same contract."""
    from mirage.cluster.pilot import pilot_report

    base = replace(config, name="control", nodes=1)
    sweep = _mock_stage(base, "sweep")
    report = pilot_report([sweep], None, None, 4, available_cpus=2)
    del report[field]
    evidence = write_json(config.output_root / "partial.json", report)
    with pytest.raises(ValueError, match="evidence"):
        build_manifest(replace(config, pilot_evidence=evidence))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "position", "node"])
def test_queues_cannot_drop_a_configuration(config, fault):
    """Parallel FR-2/7 E2E. A rehashed partial matrix cannot drive status or dispatch."""
    from mirage.cli import dispatch
    from mirage.storage.journal import file_sha

    root = freeze_campaign(config)
    path = root / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1]["item"] = rows[0]["item"]
    elif fault == "position":
        rows[0]["position"] = 8
    else:
        rows[0]["node"] = config.nodes
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    meta = root / "campaign.json"
    data = json.loads(meta.read_bytes())
    data["checksums"][path.name] = file_sha(path)
    write_json(meta, data)
    (root / "campaign.sha256").write_text(file_sha(meta))
    with pytest.raises(SystemExit) as exc:
        dispatch(["status", str(root)])
    assert exc.value.code == 2


def test_srun_uses_controller_package(config, tmp_path):
    """Parallel FR-4. Inspect the exact GPU-step interpreter without launching Slurm."""
    import os

    from mirage.cluster.scheduler import srun_command

    (tmp_path / "mirage.py").write_text("raise SystemExit(91)")
    command = srun_command(config, tmp_path, 0)
    start = next(i for i, arg in enumerate(command[1:], 1) if not arg.startswith("--"))
    proc = subprocess.run(
        [*command[start : command.index("_gpu") + 1], "--help"],
        cwd=tmp_path,
        check=False,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and "usage: mirage _gpu" in proc.stdout


def _republish(root, data):
    """Recompute the outer digest to exercise the metadata invariants."""
    from mirage.storage.journal import file_sha

    record = write_json(root / "campaign.json", data)
    (root / "campaign.sha256").write_text(file_sha(record))


@pytest.mark.parametrize("fault", ["drop", "wrong_id", "bool", "wrong_api"])
def test_selected_rows_bound_to_frozen_index(config, fault):
    """Parallel FR-1/3/7. Never complete a case list shortened after selection."""
    root = freeze_campaign(config)
    data = json.loads((root / "campaign.json").read_bytes())
    api = "torch.matmul"
    if fault == "drop":
        data["selected"][api] = []
        data["selected_ids"][api] = []
    elif fault == "wrong_id":
        data["selected_ids"][api] = ["different"]
    elif fault == "bool":
        data["selected"][api] = [False]
    else:
        data["selected"]["torch.mm"] = []
        data["selected_ids"]["torch.mm"] = []
    _republish(root, data)
    with pytest.raises(ValueError, match="select"):
        read_campaign(root)


@pytest.mark.parametrize("weight", [None, False, -1, float("inf")])
def test_queue_weights_are_required(config, weight):
    """Parallel FR-2. Detect invalid placement metadata before the first claim."""
    from mirage.cluster.campaign import manifest_rows
    from mirage.storage.journal import file_sha

    root = freeze_campaign(config)
    path = root / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if weight is None:
        del rows[-1]["weight"]
    else:
        rows[-1]["weight"] = weight
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = json.loads((root / "campaign.json").read_bytes())
    data["checksums"][path.name] = file_sha(path)
    _republish(root, data)
    with pytest.raises(ValueError):
        next(manifest_rows(root))


def test_evidence_stage_and_values(config):
    """Parallel FR-1/4. A supplied report must apply to the intended stage."""
    from mirage.cluster.pilot import pilot_report

    base = replace(config, name="control", nodes=1)
    control = _mock_stage(base, "sweep")
    report = pilot_report([control], None, None, 4, available_cpus=2)
    path = write_json(config.output_root / "sweep.json", report)
    checked = replace(config, nodes=4, pilot_evidence=path)
    with pytest.raises(ValueError, match="node"):
        freeze_campaign(checked, stage="four")
    assert not checked.root.exists()
    for key, value in (
        ("workers_per_gpu", None),
        ("workers_per_gpu", True),
        ("progress_timeout_seconds", {}),
        ("gpu_memory_gib", -1),
    ):
        write_json(path, {**report, key: value})
        with pytest.raises(ValueError):
            build_manifest(checked)


def test_revalidate_accepted_formal_settings(config):
    """Parallel FR-1/7 E2E. Rehashing a new setting cannot replace pilot acceptance."""
    from mirage.cluster.pilot import pilot_report

    for path in config.environments.values():
        env = json.loads(path.read_bytes())
        env.update(
            availability={"torch.matmul": True},
            bytes=40 * 2**30,
            preflight={"status": "passed"},
        )
        write_json(path, env)
    base = replace(config, nodes=1)
    one = _mock_stage(replace(base, name="control"), "sweep")
    functional = _mock_stage(replace(base, name="function"), "functional")
    node = _mock_stage(replace(base, name="node"), "node")
    model = pilot_report([one], node, None, 4, functional=functional, available_cpus=2)
    measured = write_json(config.output_root / "model.json", model)
    multi = replace(base, nodes=4, pilot_evidence=measured)
    four = _mock_stage(replace(multi, name="four"), "four")
    recovery = _mock_stage(replace(multi, name="stop"), "recovery", stop=True)
    report = pilot_report(
        [one], node, four, 4, functional=functional, recovery=recovery, available_cpus=2
    )
    assert report["accepted"]
    formal = replace(
        multi,
        name="formal",
        pilot=False,
        max_cases_per_api=None,
        pilot_evidence=write_json(config.output_root / "report.json", report),
        progress_timeout_seconds=report["progress_timeout_seconds"],
    )
    root = freeze_campaign(formal)
    assert not read_campaign(root).pilot
    original = (root / "campaign.json").read_bytes()
    for field, value in (
        ("workers_per_gpu", 2),
        ("heartbeat_timeout_seconds", 1234),
        ("progress_timeout_seconds", {p: 1234 for p in PHASES}),
    ):
        data = json.loads(original)
        data["settings"][field] = value
        _republish(root, data)
        with pytest.raises(ValueError, match="formal"):
            read_campaign(root)


@pytest.mark.parametrize("fault", [None, "failed", "unverified"])
def test_pinned_pilot_requires_passed_gates(config, fault):
    """Parallel FR-1/5. A preserved failure record cannot authorize a real pilot."""
    from mirage.centaur import CENTAUR_REVISION
    from mirage.cluster.provenance import PACKAGE, source_digest

    index = json.loads(config.corpus_index.read_bytes())
    write_json(config.corpus_index, {**index, "centaur": CENTAUR_REVISION})
    code = source_digest(PACKAGE)
    for path in config.environments.values():
        env = json.loads(path.read_bytes())
        env.update(
            centaur_revision=CENTAUR_REVISION,
            mirage_files=code,
            preflight={"status": "failed" if fault == "failed" else "passed"},
            availability={} if fault == "unverified" else {"torch.matmul": False},
        )
        write_json(path, env)
    if fault:
        with pytest.raises(ValueError, match="preflight|availability"):
            freeze_campaign(config)
        assert not config.root.exists()
    else:
        # Both versions can legitimately lack support. Keep their entire matrix.
        assert len(build_manifest(config)) == 16


def test_frozen_policy_cannot_inherit_defaults(config):
    """Parallel FR-1/7 E2E. Only an editable template may omit policy fields."""
    from mirage.cli import dispatch
    from mirage.storage.journal import file_sha

    root = freeze_campaign(config)
    path = root / "search_policy.json"
    data = json.loads((root / "campaign.json").read_bytes())
    policy = json.loads(path.read_bytes())
    del policy["candidate_limit"]
    write_json(path, policy)
    data["checksums"][path.name] = file_sha(path)
    _republish(root, data)
    with pytest.raises(SystemExit) as exc:
        dispatch(["status", str(root)])
    assert exc.value.code == 2


@pytest.mark.parametrize("field,value", [("index", False), ("index", 0.0), ("id", 1)])
def test_source_identity_types(config, field, value):
    """Parallel FR-3. The selected index is an integer and the ID is a string."""
    index = json.loads(config.corpus_index.read_bytes())
    index["apis"]["torch.matmul"][0][field] = value
    write_json(config.corpus_index, index)
    with pytest.raises(ValueError, match="metadata"):
        freeze_campaign(config)
    assert not config.root.exists()
