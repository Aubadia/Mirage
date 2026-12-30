"""Append-only item history with fenced writers and a checksummed commit chain."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import socket
import tempfile
import time
import uuid
import zlib
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Self

from mirage.contracts import canonical
from mirage.storage.wire import pack, sha, unpack

Key = tuple[str, ...]
LOGS = ("exploration", "executions", "comparisons")


def file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stage(path: Path, data: bytes) -> Path:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".staging-", delete=False
    ) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        return Path(f.name)


def atomic_write(path: Path, data: bytes) -> None:
    """Publish a complete file on the destination filesystem before acknowledging it."""
    staged = _stage(path, data)
    staged.replace(path)
    sync_dir(path.parent)


def atomic_json(path: Path, value: object) -> None:
    atomic_write(path, (canonical(value) + "\n").encode())


@contextmanager
def locked(file: Path) -> Generator[None]:
    with file.open("a+b") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


class FileJournal:
    """A writer lease lasts for the entire item. Publication rechecks its generation.

    The filesystem releases the lease on process death. No timestamp can revoke a
    live writer. A separate mutex protects generation changes and commit publication.
    """

    def __init__(
        self,
        root: Path,
        owner: str,
        *,
        notify: Callable[[str, Key], None] | None = None,
        readonly: bool = False,
        restore_device: bool = False,
    ):
        self.root = Path(root)
        self.owner = owner
        self.generation = uuid.uuid4().hex
        self._notify = notify
        self._readonly = readonly
        self._cpu = readonly and not restore_device
        self._lease: BinaryIO | None = None
        self._index: dict[Key, dict[str, Any]] = {}
        self._offsets = {log: 0 for log in LOGS}
        self._verified: set[str] = set()
        self._head = ""
        self._faulted = False
        self.elapsed = 0.0
        self._lock = self.root / ".publish"
        self._claim = self.root / "claim"
        self._checkpoints = self.root / "checkpoints"

    def __enter__(self) -> Self:
        if self._readonly:
            self._restore()
            return self
        if self._lease:
            raise RuntimeError("writer already open")
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("replay", "outputs", "checkpoints"):
            (self.root / sub).mkdir(exist_ok=True)
        self._lease = (self.root / ".lease").open("a+b")
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lease.close()
            self._lease = None
            raise RuntimeError("item already claimed") from exc
        try:
            with locked(self._lock):
                if (self.root / "DONE").exists():
                    raise RuntimeError("item already finalized")
                self._restore()
                for name, offset in self._offsets.items():
                    with (self.root / f"{name}.jsonl").open("a+b") as log:
                        if log.tell() != offset:
                            log.truncate(offset)
                            os.fsync(log.fileno())
                atomic_json(
                    self._claim,
                    {
                        "owner": self.owner,
                        "generation": self.generation,
                        "job": os.getenv("SLURM_JOB_ID"),
                        "node_task": os.getenv("SLURM_ARRAY_TASK_ID"),
                        "host": socket.gethostname(),
                        "pid": os.getpid(),
                    },
                )
                sync_dir(self.root)
        except BaseException:
            self._lease.close()
            self._lease = None
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        if self._lease is not None:
            try:
                with locked(self._lock):
                    if (
                        self._claim.exists()
                        and json.loads(self._claim.read_bytes()).get("generation")
                        == self.generation
                    ):
                        self._claim.unlink()
                        sync_dir(self.root)
            finally:
                self._lease.close()
                self._lease = None

    def _fence(self) -> None:
        if self._lease is None or self._faulted or not self._claim.exists():
            raise RuntimeError("no healthy writer lease")
        if (
            json.loads(self._claim.read_bytes())["generation"] != self.generation
            or (self.root / "DONE").exists()
        ):
            raise RuntimeError("stale writer")

    def _artifact(self, name: str) -> Path:
        parts = name.split("/")
        if (
            len(parts) != 2
            or parts[0] not in ("replay", "outputs")
            or len(parts[1]) != 64
            or any(s not in "abcdef0123456789" for s in parts[1])
        ):
            raise OSError("invalid artifact reference")
        return self.root / name

    def _verify_file(self, name: str) -> None:
        if name not in self._verified:
            if file_sha(self._artifact(name)) != name.split("/")[1]:
                raise OSError(f"corrupted artifact {name}")
            self._verified.add(name)

    def _read(self, name: str) -> bytes:
        data = self._artifact(name).read_bytes()
        if sha(data) != name.split("/")[1]:
            raise OSError(f"corrupt artifact {name}")
        return data

    def _restore(self) -> None:
        self._index.clear()
        self._verified.clear()
        self._offsets = dict.fromkeys(LOGS, 0)
        self._head = ""
        self._faulted = False
        head = self._checkpoints / "HEAD"
        if not head.exists():
            if (self.root / "DONE").exists() or any(self._checkpoints.glob("*.json")):
                raise OSError("missing checkpoint head for existing commit history")
            return
        try:
            latest = json.loads(head.read_bytes())
            count = latest["sequence"]
            if type(count) is not int or count < 1:
                raise OSError("invalid checkpoint sequence")
            # The immutable mirror is written only AFTER HEAD is durable. A
            # later mirror is evidence of rollback, unless a writer advanced
            # while a read-only consumer was reading HEAD.
            if (self._checkpoints / f"{count + 1:012}.json").exists():
                if self._readonly and latest != json.loads(head.read_bytes()):
                    latest = json.loads(head.read_bytes())
                    count = latest["sequence"]
                else:
                    raise OSError("stale checkpoint head")
            with ExitStack() as files:
                logs: dict[str, BinaryIO] = {}
                # Progress is earned by verifying the next block, including its
                # referenced artifacts. A stuck read still expires on the storage clock.
                for first in range(1, count + 1, 32):
                    last = min(first + 31, count)
                    key = ("verify", str(first), str(last))
                    start_time = time.monotonic()
                    self.progress("checkpoint", ("enter", *key))
                    for seq in range(first, last + 1):
                        self._verify_segment(seq, count, latest, files, logs)
                    if last == count and self._head != latest["hash"]:
                        raise OSError("invalid checkpoint head")
                    self.elapsed += time.monotonic() - start_time
                    self.progress("checkpoint", ("exit", *key))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise OSError("invalid committed history") from exc

    def _verify_segment(
        self,
        seq: int,
        count: int,
        latest: dict[str, Any],
        files: ExitStack,
        logs: dict[str, BinaryIO],
    ) -> None:
        archive = self._checkpoints / f"{seq:012}.json"
        if seq == count and not archive.exists():
            raw = canonical(latest["manifest"]).encode()
            if sha(raw) != latest["hash"]:
                raise OSError("damaged latest manifest")
            if not self._readonly:
                atomic_write(archive, raw)
        else:
            raw = archive.read_bytes()
        manifest = json.loads(raw)
        if manifest["sequence"] != seq or manifest["previous"] != self._head:
            raise OSError("broken commit chain")
        name = manifest["log"]
        start = self._offsets[name]
        stop = manifest["offsets"][name]
        if stop <= start or {**self._offsets, name: stop} != manifest["offsets"]:
            raise OSError("inconsistent commit offsets")
        if name not in logs:
            logs[name] = files.enter_context((self.root / f"{name}.jsonl").open("rb"))
        stream = logs[name]
        stream.seek(start)
        line = stream.read(stop - start)
        if sha(line) != manifest["checksum"] or not line.endswith(b"\n"):
            raise OSError("damaged committed prefix")
        entry = json.loads(line)
        key = tuple(entry["key"])
        if (
            entry["sequence"] != seq
            or key in self._index
            or manifest["generation"] != entry["generation"]
        ):
            raise OSError("duplicate or inconsistent event")
        for ref in manifest["artifacts"]:
            self._verify_file(ref)
        if entry["payload"] not in manifest["artifacts"]:
            raise OSError("missing record payload")
        self._index[key] = entry
        self._offsets[name] = stop
        self._head = sha(raw)

    def load(self, key: Key) -> Mapping[str, Any] | None:
        entry = self._index.get(key)
        if entry is None:
            return None
        try:
            return unpack(
                zlib.decompress(self._read(entry["payload"])),
                self._read,
                cpu=self._cpu,
            )
        except (KeyError, TypeError, ValueError, IndexError, zlib.error) as exc:
            raise OSError("unreadable committed evidence") from exc

    def entries(self) -> Iterator[tuple[Key, Mapping[str, Any]]]:
        return self.prefix(())

    def prefix(self, prefix: Key) -> Iterator[tuple[Key, Mapping[str, Any]]]:
        keys = tuple(k for k in self._index if k[: len(prefix)] == prefix)
        return ((k, record) for k in keys if (record := self.load(k)) is not None)

    def events(self) -> Iterator[dict[str, Any]]:
        """Read verified event metadata without importing torch or loading tensor data."""
        return iter(tuple(dict(row) for row in self._index.values()))

    def published_summary(self, key: Key) -> Mapping[str, Any] | None:
        """Return metadata for this writer's own commits, excluding recovered history."""
        row = self._index.get(key)
        if row and row["generation"] == self.generation:
            return dict(row["summary"])
        return None

    def progress(self, phase: str, key: Key) -> None:
        if self._notify:
            self._notify(phase, key)

    def commit(self, key: Key, record: Mapping[str, object]) -> None:
        if self._lease is None or self._faulted:
            raise RuntimeError("inactive writer")
        if not key or not all(isinstance(v, str) for v in key):
            raise ValueError("expected tuple of string IDs")
        if previous := self._index.get(key):
            # Check idempotence without staging artifacts or pausing the work clock.
            category = "replay" if key[0] == "exploration" else "outputs"
            encoded = pack(record, lambda data: f"{category}/{sha(data)}")
            if (
                previous["payload"]
                != f"{category}/{sha(zlib.compress(encoded, level=1))}"
            ):
                raise ValueError(f"conflicting commit {key!r}")
            self._fence()
            return
        start = time.monotonic()
        self.progress("checkpoint", ("enter", *key))
        try:
            self._publish(key, record, start)
        except OSError:
            self._faulted = True
            raise
        self.elapsed += time.monotonic() - start
        self.progress("checkpoint", ("exit", *key))

    def _publish(self, key: Key, record: Mapping[str, object], start: float) -> None:
        staged: dict[str, Path] = {}
        artifacts: set[str] = set()
        log = key[0] if key[0] in LOGS else "executions"
        category = "replay" if log == "exploration" else "outputs"

        def put(data: bytes) -> str:
            name = f"{category}/{sha(data)}"
            if name not in artifacts:
                artifacts.add(name)
                path = self._artifact(name)
                if path.exists():
                    self._verify_file(name)
                else:
                    staged[name] = _stage(path, data)
            return name

        payload = put(zlib.compress(pack(record, put), level=1))
        seq = len(self._index) + 1
        event = {
            "sequence": seq,
            "key": key,
            "generation": self.generation,
            "owner": self.owner,
            "time": time.time(),
            "event": record.get("event", key[0]),
            "payload": payload,
            "elapsed": record.get("elapsed"),
            "summary": record.get("summary", {}),
        }
        with locked(self._lock):
            self._fence()
            for name, temporary in staged.items():
                temporary.replace(self._artifact(name))
                self._verified.add(name)
            if staged:
                sync_dir(self.root / category)
            event["checkpoint_seconds"] = time.monotonic() - start
            line = (canonical(event) + "\n").encode()
            with (self.root / f"{log}.jsonl").open("ab") as stream:
                if stream.tell() != self._offsets[log]:
                    raise OSError("log tail changed under lease")
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            offsets = {**self._offsets, log: self._offsets[log] + len(line)}
            manifest = {
                "sequence": seq,
                "previous": self._head,
                "generation": self.generation,
                "log": log,
                "checksum": sha(line),
                "offsets": offsets,
                "artifacts": sorted(artifacts),
            }
            raw = canonical(manifest).encode()
            # HEAD is the sole commit point. It carries the newest manifest
            # so recovery can finish an interrupted archive write without retry.
            atomic_json(
                self._checkpoints / "HEAD",
                {"sequence": seq, "hash": sha(raw), "manifest": manifest},
            )
            atomic_write(self._checkpoints / f"{seq:012}.json", raw)
            self._index[key] = event
            self._head = sha(raw)
            self._offsets = offsets

    def finalize(self, summary: Mapping[str, Any]) -> None:
        """Publish the final status only after every referenced artifact is durable."""
        self.commit(
            ("executions", "final"), {"event": "final", "summary": dict(summary)}
        )
        with locked(self._lock):
            self._fence()
            self._restore()
            atomic_json(self.root / "item.json", summary)
            atomic_json(
                self.root / "DONE",
                {"commit": self._head, "summary": file_sha(self.root / "item.json")},
            )

    def verify_binding(self, item: str, campaign: str) -> None:
        """Reject a history copied from another item, campaign or release."""
        for key in (("executions", "binding"), ("executions", "final")):
            entry = self._index.get(key)
            if entry is not None:
                meta = entry["summary"]
                if meta.get("item") != item or meta.get("campaign") != campaign:
                    raise ValueError(
                        f"journal binding differs from requested item {item}"
                    )

    def finalized(self) -> bool:
        marker = self.root / "DONE"
        if not marker.exists():
            return False
        done = json.loads(marker.read_bytes())
        if self._head and done.get("commit") != self._head and self._readonly:
            self._restore()
        if not self._head or done != {
            "commit": self._head,
            "summary": file_sha(self.root / "item.json"),
        }:
            raise OSError("corrupt completion marker")
        final = self._index.get(("executions", "final"))
        if not final or final["summary"] != json.loads(
            (self.root / "item.json").read_bytes()
        ):
            raise OSError("completion summary differs from committed evidence")
        return True
