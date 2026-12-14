"""Separate Slurm submission, queue, launcher and item times (Parallel D6)."""

from __future__ import annotations

import json
import os
import socket
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mirage.storage.journal import atomic_json


def _epoch(name: str) -> int | None:
    value = os.environ.get(name, "")
    return (
        int(value) if value.isascii() and value.isdigit() and int(value) > 0 else None
    )


@contextmanager
def submission(root: Path, campaign: str, node: int) -> Generator[dict[str, Any]]:
    """Persist a launch before the first step. A missing end is an unknown duration."""
    directory = root / "submissions"
    directory.mkdir(exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}.json"
    submitted = _epoch("SLURM_JOB_SUBMIT_TIME") or _epoch("MIRAGE_SUBMITTED_AT")
    allocated = _epoch("SLURM_JOB_START_TIME")
    start = time.monotonic()
    row: dict[str, Any] = {
        "campaign": campaign,
        "job": os.environ["SLURM_JOB_ID"],
        "node": node,
        "host": socket.gethostname(),
        "submitted": submitted,
        "allocated": allocated,
        "queue_delay_seconds": allocated - submitted
        if allocated and submitted and submitted <= allocated
        else None,
        "started": time.time(),
        "ended": None,
        "elapsed": None,
        "outcome": "unfinished",
        "launcher_seconds": None,
        "shutdown_seconds": None,
    }
    atomic_json(path, row)
    try:
        yield row
    finally:
        if row["outcome"] == "unfinished":
            row["outcome"] = "failed"
        row["ended"] = time.time()
        row["elapsed"] = time.monotonic() - start
        atomic_json(path, row)


def submission_times(root: Path, campaign: str) -> dict[str, Any]:
    """Use the union of concurrent node intervals, keeping resubmission gaps separate."""
    rows = [json.loads(p.read_bytes()) for p in (root / "submissions").glob("*.json")]
    if any(r["campaign"] != campaign for r in rows):
        raise ValueError("submission belongs to another campaign")
    rows.sort(key=lambda r: (r["started"], r["node"], r["job"]))
    span = None
    active = None
    if rows and all(r["ended"] is not None for r in rows):
        active = 0.0
        end = rows[0]["started"]
        for r in rows:
            active += max(0.0, r["ended"] - max(r["started"], end))
            end = max(r["ended"], end)
        span = end - rows[0]["started"]
    overhead = None
    if rows and all(
        r["launcher_seconds"] is not None and r["shutdown_seconds"] is not None
        for r in rows
    ):
        overhead = max(r["launcher_seconds"] + r["shutdown_seconds"] for r in rows)
    return {
        "submissions": rows,
        "campaign_elapsed_seconds": span,
        "active_wall_seconds": active,
        "launcher_shutdown_seconds": overhead,
    }
