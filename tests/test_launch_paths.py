"""Architecture and Parallel FR-1/4. Exercise the public CLI and batch boundaries."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mirage.cli import dispatch
from mirage.cluster.sandbox import invocation

REPO = Path(__file__).resolve().parents[1]


def test_portable_template_and_exact_options(tmp_path):
    """FR-1. Resolve defaults beside the template and reject abbreviated selectors."""
    target = tmp_path / "study"
    assert dispatch(["init", str(target)]) == 0
    settings = json.loads((target / "campaign.json").read_bytes())
    assert settings["output_root"] == str(target.resolve() / "runs")
    assert settings["pilot"] and settings["max_cases_per_api"] == 20
    with pytest.raises(SystemExit) as exc:
        dispatch(["init", str(tmp_path / "wrong"), "--output-r", str(target)])
    assert exc.value.code == 2
    assert not (tmp_path / "wrong").exists()


def _batch(tmp_path, *args, source=True, python=sys.executable):
    """Run only argument handling or template creation, without any Slurm steps."""
    (tmp_path / ".bashrc").write_text("")
    if source:
        (tmp_path / "src").symlink_to(REPO / "src", target_is_directory=True)
    (tmp_path / "mirage.py").write_text("raise SystemExit(91)")
    return subprocess.run(
        ["bash", str(REPO / "scripts/nano4.sbatch"), *args],
        check=False,
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "SLURM_SUBMIT_DIR": str(tmp_path),
            **({"MIRAGE_LAUNCHER_PYTHON": python} if python is not None else {}),
            "PYTHONPATH": str(tmp_path),
            "PATH": os.environ["PATH"],
        },
        text=True,
        capture_output=True,
    )


def test_batch_uses_checkout(tmp_path):
    """FR-4 E2E. A stale module in the submission directory must never win."""
    target = tmp_path / "test setup"
    proc = _batch(tmp_path, "--cli", "init", str(target))
    assert proc.returncode == 0, proc.stderr
    assert (target / "apis.txt").read_text() == "torch.matmul\n"
    assert (target / "campaign.json").is_file()


@pytest.mark.parametrize(
    "args,source",
    [
        (["/queue", "ignored"], True),
        (["--cli", "resume", "/queue"], True),
        (["--cli", "_worker"], True),
        (["--cli", "init", "setup"], False),
    ],
)
def test_batch_rejects_unknown_routes(tmp_path, args, source):
    """FR-4. Invalid arguments or missing source must fail before launching Python."""
    proc = _batch(tmp_path, *args, source=source)
    assert proc.returncode == 2 and proc.stderr
    assert not (tmp_path / "setup").exists()


def test_worker_uses_only_selected_code(tmp_path, monkeypatch):
    """FR-4. The isolated command omits cwd and inherited package overrides."""
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "mirage.py").write_text("raise SystemExit(91)")
    cmd, env = invocation(
        {
            "python": sys.executable,
            "centaur_root": str(tmp_path),
            "isolation_prefix": ["env"],
        },
        tmp_path,
        ["--help"],
        gpu=False,
    )
    proc = subprocess.run(
        cmd, check=False, env=env, cwd=tmp_path, text=True, capture_output=True
    )
    assert proc.returncode == 0 and "usage: mirage" in proc.stdout


def test_release_and_strategy_selection():
    """Parallel matrix. Keep research controls distinct and reject unknown labels."""
    from typing import get_args

    from mirage.analysis import PROJECTIONS
    from mirage.cluster.campaign import CONFIGURATIONS, VERSIONS, Item
    from mirage.contracts import TorchVersion

    assert VERSIONS == get_args(TorchVersion)
    assert CONFIGURATIONS["centaur"] is None
    assert {
        key: (cfg.strategy, cfg.guided, cfg.suffix_depth, cfg.coverage_guidance)
        for key, cfg in CONFIGURATIONS.items()
        if cfg is not None
    } == {
        "mirage": ("bandit", True, "adaptive", True),
        "mirage-random": ("random", False, "adaptive", True),
        "mirage-greedy": ("greedy", True, "adaptive", True),
        "mirage-bandit-1": ("bandit", True, 1, True),
        "mirage-bandit-2": ("bandit", True, 2, True),
        "mirage-bandit-full": ("bandit", True, "full", True),
        "mirage-wo-coverage": ("bandit", True, "adaptive", False),
    }
    assert set(PROJECTIONS) == {"mirage-wo-co", "mirage-wo-ro"}
    for name in (*PROJECTIONS, "mirage-v1"):
        with pytest.raises(ValueError):
            Item.parse(f"2.7.1/{name}/torch.matmul")


def test_centaur_revision_is_shared():
    """Parallel FR-3. The setup script and both Python stacks read a single pin."""
    from mirage.centaur.execution import CENTAUR_REVISION

    pin = REPO / "src/mirage/centaur/REVISION"
    expected = "2d72c5bc7b095d456c606210f4d2156e40a0799f"
    assert pin.read_text().strip() == CENTAUR_REVISION == expected
    setup = (REPO / "scripts/setup-workers.sh").read_text()
    assert str(pin.relative_to(REPO)) in setup
    assert CENTAUR_REVISION not in setup


def test_retired_entry_points_absent():
    """Architecture. An empty module or cache directory must not expose an old route."""
    from importlib.util import find_spec

    for module in ("mirage.mirage", "mirage.generator", "mirage.runtime"):
        assert find_spec(module) is None


def test_centaur_binding_observes_checkout_change(tmp_path, monkeypatch):
    """Parallel FR-1/5. A cached checkout cannot satisfy another selection."""
    from contextvars import Context
    from types import SimpleNamespace

    from mirage.centaur import execution

    oracle = tmp_path / "eval/oracle.py"
    oracle.parent.mkdir()
    oracle.touch()
    monkeypatch.setattr(
        execution.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(oracle)),
    )
    monkeypatch.setenv("MIRAGE_CENTAUR_ROOT", str(tmp_path))
    context = Context()
    assert context.run(execution.centaur).oracle.__file__ == str(oracle)
    monkeypatch.setenv("MIRAGE_CENTAUR_ROOT", str(tmp_path / "missing"))
    with pytest.raises((RuntimeError, FileNotFoundError)):
        context.run(execution.centaur)


def test_explicit_corpus_location(tmp_path, monkeypatch):
    """Parallel FR-3. A recorded source directory overrides checkout defaults."""
    from types import SimpleNamespace

    from mirage.centaur.adapter import CentaurBindings, using_centaur
    from mirage.centaur.corpus import source_cases

    monkeypatch.delenv("MIRAGE_CENTAUR_ROOT", raising=False)
    monkeypatch.setenv("MIRAGE_CENTAUR_INPUTS", str(tmp_path))
    (tmp_path / "torch.add.jsonl").write_text('{"abstract": [], "seed": 93}\n')
    bindings = CentaurBindings(
        None,
        SimpleNamespace(get_signature=lambda *args, **kwargs: {}),
        SimpleNamespace(concretize_input=lambda *args: {"x": 1}),
    )
    with using_centaur(bindings):
        [(case, source)] = source_cases("torch.add")
    assert source["seed"] == 93 and case.input_dict == {"x": 1}


def test_empty_corpus_selection_cannot_change_source(monkeypatch):
    """Milestone FR-1. An explicitly empty index cannot select recorded inputs."""
    from mirage.centaur import corpus
    from mirage.centaur.adapter import CentaurAdapter
    from mirage.contracts import MutationConfig
    from mirage.mutation.engine import Engine

    monkeypatch.setenv("MIRAGE_CORPUS", "")
    monkeypatch.setattr(
        corpus, "source_cases", lambda api: pytest.fail("changed corpus source")
    )
    with pytest.raises(ValueError, match="MIRAGE_CORPUS"):
        list(CentaurAdapter(Engine(), MutationConfig()).generate("torch.add"))


def test_no_ambiguous_command_names(tmp_path):
    """Parallel FR-1. A partial option must not trigger a formal freeze."""
    from mirage.cli import _parser

    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["manifest", str(tmp_path / "input.json"), "--form"])
    assert exc.value.code == 2


@pytest.mark.parametrize("selector", [None, "", "local-python"])
def test_launcher_python_selection(tmp_path, selector):
    """Parallel FR-4. Only absence enables the default. Execute the path checked."""
    local = tmp_path / ".venv/bin/python"
    local.parent.mkdir(parents=True)
    local.symlink_to(sys.executable)
    (tmp_path / "local-python").symlink_to(sys.executable)
    proc = _batch(tmp_path, "--cli", "init", "setup", python=selector)
    assert proc.returncode == (2 if selector == "" else 0), proc.stderr
    assert (tmp_path / "setup/campaign.json").exists() == (selector != "")


def test_retargeted_checkout_is_not_cached(tmp_path, monkeypatch):
    """Parallel FR-1/5. A stable symlink name does not prove checkout identity."""
    from types import SimpleNamespace

    from mirage.centaur import execution

    checkout = tmp_path / "selected"
    first = tmp_path / "first"
    oracle = first / "eval/oracle.py"
    oracle.parent.mkdir(parents=True)
    oracle.touch()
    checkout.symlink_to(first, target_is_directory=True)
    monkeypatch.setattr(
        execution.importlib,
        "import_module",
        lambda name: SimpleNamespace(__file__=str(oracle)),
    )
    monkeypatch.setenv("MIRAGE_CENTAUR_ROOT", str(checkout))
    assert execution.centaur().oracle.__file__ == str(oracle)
    checkout.unlink()
    checkout.symlink_to(tmp_path / "missing", target_is_directory=True)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        execution.centaur()


def test_worker_uses_verified_centaur_root(monkeypatch, tmp_path):
    """Parallel FR-5/7. Bind the checked checkout before any worker or replay call."""
    import torch

    from mirage.centaur.execution import version
    from mirage.cluster import environment
    from mirage.contracts import digest

    selected = tmp_path / "frozen"
    selected.mkdir()
    inherited = str(tmp_path / "old")
    monkeypatch.setenv("MIRAGE_CENTAUR_ROOT", inherited)
    monkeypatch.delenv("MIRAGE_ENV_FINGERPRINT", raising=False)
    monkeypatch.setattr(environment, "cuda_device", lambda: {"uuid": "sample"})
    identity = {"source": str(selected)}
    monkeypatch.setattr(
        environment, "_identity", lambda root, device: {"source": str(root)}
    )
    env = {
        "centaur_root": str(selected),
        "version": version(),
        "build": str(torch.__version__),
        "fingerprint": digest(identity).hex(),
        "preflight": {"status": "passed"},
    }
    with pytest.raises(RuntimeError):
        environment.verify_environment({**env, "fingerprint": "stale"})
    assert os.environ["MIRAGE_CENTAUR_ROOT"] == inherited
    environment.verify_environment(env)
    assert os.environ["MIRAGE_CENTAUR_ROOT"] == str(selected)


def test_build_cache_tracks_mirage_sources():
    """Parallel FR-1/5. A worker source or revision edit must invalidate the wheel."""
    import tomllib

    project = REPO / "pyproject.toml"
    data = tomllib.loads(project.read_text())
    keys = data["tool"].get("uv", {}).get("cache-keys", [])
    watched = {path for key in keys if "file" in key for path in REPO.glob(key["file"])}
    package = REPO / "src/mirage"
    required = {
        project,
        REPO / data["project"]["readme"],
        package / "centaur/REVISION",
        *package.rglob("*.py"),
    }
    assert required <= watched
