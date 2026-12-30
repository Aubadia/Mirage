"""Run identical repository rules against the Git index or a committed tree."""

import re
import subprocess
import sys
from pathlib import Path

TYPES = "feat|fix|perf|refactor|test|docs|style|build|ci|chore|revert"
SUBJECT = re.compile(rf"(?:{TYPES})(?:\([^()\s]+\))?: (\S.*)")
SPEC = re.compile(r"specs/[a-z][a-z0-9]*(?:_[a-z0-9]+)*\.md")
DECISION = re.compile(r"docs/decisions/[^/\s]+_decision\.md")
OUTPUTS = {
    "manifest.jsonl",
    "exploration.jsonl",
    "executions.jsonl",
    "comparisons.jsonl",
}


def valid_subject(subject: str) -> bool:
    match = SUBJECT.fullmatch(subject.strip())
    return bool(
        match
        and match[1].lower().rstrip(".")
        not in {"update code", "fix issues", "make improvements"}
    )


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args]).decode("utf-8", "surrogateescape")


def check_tree(ref: str, history: str = "") -> list[str]:
    """An empty ref reads the index, including staged deletions and partial edits."""
    names = git("ls-tree", "-rz", "--name-only", ref) if ref else git("ls-files", "-z")
    paths = set(names.split("\0"))
    errors = []
    # Deleting an output in a later commit leaves it in the submitted history.
    for path in sorted(paths.union(history.split("\0"))):
        name = Path(path).name
        if (
            name in OUTPUTS
            or (name == ".env" or name.startswith(".env."))
            and name not in {".env.example", ".env.template"}
        ):
            errors.append(f"Remove generated output or local environment file: {path}")
    for path in sorted(paths):
        if (
            path.startswith("specs/")
            and path.lower().endswith(".md")
            and not SPEC.fullmatch(path)
        ):
            errors.append(f"Expected specs/component_name.md: {path}")
        if (
            path.startswith("docs/decisions/")
            and path.lower().endswith(".md")
            and (
                not DECISION.fullmatch(path) or not git("show", f"{ref}:{path}").strip()
            )
        ):
            errors.append(
                f"Expected nonempty docs/decisions/TaskName_decision.md: {path}"
            )
    for doc in ["AGENTS.md", *sorted(p for p in paths if SPEC.fullmatch(p))]:
        content = git("show", f"{ref}:{doc}")
        if not content.strip():
            errors.append(f"Empty document: {doc}")
        for link in re.findall(r"\]\(((?:specs/)?[\w.-]+\.md)(?:#[^)]*)?\)", content):
            if doc == "AGENTS.md" and not link.startswith("specs/"):
                continue
            target = str(Path(doc).parent / link)
            if target not in paths:
                errors.append(f"Missing referenced specification in {doc}: {target}")
    return errors


def check_range(base: str, head: str) -> list[str]:
    if not base or not base.strip("0"):
        return check_tree(head)
    revisions = f"{base}..{head}"
    history = git(
        "log",
        "--format=",
        "--name-only",
        "-z",
        "--no-renames",
        "--diff-merges=first-parent",
        "--diff-filter=AMT",
        revisions,
    )
    errors = check_tree(head, history)
    for line in git("log", "--no-merges", "--format=%h %s", revisions).splitlines():
        commit, _, subject = line.partition(" ")
        if not valid_subject(subject):
            errors.append(f"Invalid commit subject at {commit}: {subject}")
    changes = git(
        "diff", "--no-renames", "--name-only", "-z", "--diff-filter=AM", base, head
    ).split("\0")
    if not any(DECISION.fullmatch(path) for path in changes) and git(
        "diff", "--name-only", "-z", base, head
    ):
        errors.append("Add or update the task decision log in docs/decisions/")
    return errors


def main(args: list[str]) -> None:
    if args == ["staged"]:
        errors = check_tree("")
    elif len(args) == 2 and args[0] == "message":
        subject = Path(args[1]).read_text().partition("\n")[0]
        if subject.startswith("Merge ") and not subprocess.call(
            ["git", "rev-parse", "-q", "--verify", "MERGE_HEAD"],
            stdout=subprocess.DEVNULL,
        ):
            return
        errors = (
            []
            if valid_subject(subject)
            else [
                f"Invalid subject. Use type(scope): description or type: description ({TYPES})"
            ]
        )
    elif len(args) == 3 and args[0] == "range":
        errors = check_range(args[1], args[2])
    else:
        raise SystemExit("Expected staged, message FILE or range BASE HEAD")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main(sys.argv[1:])
