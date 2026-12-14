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
