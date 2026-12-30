"""AGENTS.md Git Commits, Spec-Anchored Development and Decision Log."""

import os
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/repository_checks.py"


@pytest.mark.parametrize(
    "subject", ["feat: Add inputs", "fix(cli): Handle errors", "revert: Undo change"]
)
def test_subject(subject):
    assert runpy.run_path(str(SCRIPT))["valid_subject"](subject)


@pytest.mark.parametrize(
    "subject",
    ["unknown: Add", "fix(): Add", "docs:  ", "feat:no space", "fix: Fix issues"],
)
def test_bad_subject(subject):
    assert not runpy.run_path(str(SCRIPT))["valid_subject"](subject)


def test_hooks_and_ci(tmp_path, monkeypatch):
    """Exercise real commits in a disposable repository without inherited Git state."""
    for key in os.environ.copy():
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def run(*args, error=None):
        result = subprocess.run(args, check=False, capture_output=True, text=True)
        if error:
            assert result.returncode and error in result.stderr, result
        else:
            assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def stage(name, data="text"):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
        run("git", "add", "-f", name)

    run("git", "init", "-q")
    run("git", "config", "user.name", "Fixture")
    run("git", "config", "user.email", "fixture@example.org")
    run("git", "config", "core.hooksPath", ".githooks")
    shutil.copytree(ROOT / ".githooks", ".githooks")
    Path("scripts").mkdir()
    shutil.copy(SCRIPT, "scripts")
    stage("AGENTS.md", "[Example](specs/example.md)")
    stage("specs/example.md")
    stage(".env.example")
    run("git", "commit", "-m", "docs: Add example")
    base = run("git", "rev-parse", "HEAD")
    commit = ("git", "commit", "-m", "docs: Update example")
    for bad in (
        "specs/Bad.md",
        "specs/upper.MD",
        "specs/sub/name.md",
        ".env.local",
        "run/executions.jsonl",
        "docs/decisions/bad.md",
    ):
        stage(bad)
        run(*commit, error=bad)
        run("git", "rm", "-f", bad)
    stage("specs/example.md", "[Other](other.md#requirements)")
    run(*commit, error="specs/other.md")
    run("git", "rm", "-f", "specs/example.md")
    Path("specs").mkdir(exist_ok=True)
    Path("specs/example.md").write_text("unstaged")
    run(*commit, error="specs/example.md")
    run("git", "add", "specs/example.md")
    run("git", "commit", "-m", "bad", error="subject")
    run(*commit)
    check = ("python3", "scripts/repository_checks.py", "range", base, "HEAD")
    run(*check, error="decision")
    stage("docs/decisions/example_decision.md", " ")
    run(*commit, error="example_decision.md")
    stage("docs/decisions/example_decision.md", "Why this changed")
    run(*commit)
    run(*check)
    run("git", "commit", "--no-verify", "--allow-empty", "-m", "bad")
    run(*check, error="subject")
    stage(".env")
    run("git", "commit", "--no-verify", "-m", "test: Exercise bypass")
    run(*check, error=".env")
    run("git", "rm", ".env")
    run(*commit)
    run(*check, error=".env")
