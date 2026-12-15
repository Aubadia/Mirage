"""Shared code identity for the torch-free controller and both worker stacks."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from mirage.centaur import CENTAUR_REVISION
from mirage.contracts import digest
from mirage.storage.journal import file_sha

PACKAGE = Path(__file__).resolve().parents[1]


def source_digest(folder: Path) -> str:
    """Hash relative Python paths and contents using the preflight encoding."""
    return digest(
        [
            (p.relative_to(folder).as_posix(), file_sha(p))
            for p in sorted(folder.rglob("*.py"))
            if "__pycache__" not in p.parts
        ]
    ).hex()


def verify_sources(environments: Iterable[Mapping[str, Any]]) -> None:
    """Reject a changed source tree before assigning work to a frozen worker."""
    actual = source_digest(PACKAGE)
    for env in environments:
        if "centaur_revision" in env and env["centaur_revision"] != CENTAUR_REVISION:
            raise ValueError("worker does not use the pinned Centaur revision")
        if ("centaur_revision" in env or "mirage_files" in env) and env.get(
            "mirage_files"
        ) != actual:
            raise ValueError("Mirage sources differ from preflight")
