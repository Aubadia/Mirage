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
from mirage.storage import compact as layout
from mirage.storage.stream import Blocks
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
def locked(fd: BinaryIO) -> Generator[None]:
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _opened_size(path: Path) -> int:
    # Directory metadata on a different node may lag the committed frames.
    # Open the file even if a cached directory entry advertises zero bytes.
    try:
        with path.open("rb") as stream:
            return os.fstat(stream.fileno()).st_size
    except FileNotFoundError:
        return 0


def _append(stream: BinaryIO, offset: int, data: bytes) -> None:
    if stream.seek(0, os.SEEK_END) != offset:
        raise OSError("log tail changed under lease")
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


class ItemFinalized(RuntimeError):
    """The previous lease holder completed the item during handoff."""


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
        compact: bool = False,
        streaming: bool = False,
        lease_timeout: float = 0.0,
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
        self._lease_timeout = lease_timeout
        self._files = ExitStack()
        self._logs: dict[str, BinaryIO] = {}
        self._compact = compact or streaming
        self._blocks = Blocks(self.root) if streaming else None
        self._blobs = layout.Blobs(self.root)
        self._history: BinaryIO
        self._pages: int
        self._checkpoint_fd: int
        self._anchor: tuple[str, str] | None = None
        self._claim = self.root / "claim"
        self._claim_fd: int
        self._claimed_inode: os.stat_result
        self._binding: tuple[str, str] | None = None
        self._checkpoints = self.root / "checkpoints"
        self._mirror = self._checkpoints / "history"

    def __enter__(self) -> Self:
        if self._readonly:
            self._restore()
            return self
        if self._lease:
            raise RuntimeError("writer already open")
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("replay", "outputs", "checkpoints"):
            (self.root / sub).mkdir(exist_ok=True)
        self._lease = self._files.enter_context((self.root / ".lease").open("a+b"))
        try:
            deadline = time.monotonic() + self._lease_timeout
            while True:
                try:
                    fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    # A sandbox wrapper can exit just before the kernel releases
                    # the child's lease. Never revoke or steal an active claim.
                    if time.monotonic() >= deadline:
                        raise RuntimeError("item already claimed") from exc
                    time.sleep(0.05)
            # No other writer can claim this item until the lease is released.
            # Keep the publication lock from claim through cleanup as well,
            # checking the on-disk generation after staging every commit.
            mutex = self._files.enter_context((self.root / ".publish").open("a+b"))
            self._files.enter_context(locked(mutex))
            if (self.root / "DONE").exists():
                raise ItemFinalized("item already finalized")
            self._recover_files()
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
            self._claim_fd = os.open(self._claim, os.O_RDONLY)
            self._files.callback(os.close, self._claim_fd)
            self._claimed_inode = os.fstat(self._claim_fd)
            sync_dir(self.root)
        except BaseException:
            self._files.close()
            self._lease = None
            raise
        return self

    def _recover_files(self) -> None:
        """Restore under both locks before a new generation can publish."""
        self._anchor = None
        self._checkpoint_fd = os.open(self._checkpoints, os.O_RDONLY)
        self._files.callback(os.close, self._checkpoint_fd)
        pages = self._checkpoints / "heads"
        if pages.exists():
            # A writer can die after writing a valid page but before its
            # sync. Never repair the mirror ahead of that publication.
            with pages.open("r+b") as stream:
                os.fsync(stream.fileno())
        os.fsync(self._checkpoint_fd)
        self._restore()
        for name, offset in self._offsets.items():
            log = self._files.enter_context((self.root / f"{name}.jsonl").open("a+b"))
            self._logs[name] = log
            if log.tell() != offset:
                log.truncate(offset)
                log.seek(offset)
                os.fsync(log.fileno())
        if self._compact:
            self._pages = os.open(pages, os.O_RDWR | os.O_CREAT, 0o600)
            self._files.callback(os.close, self._pages)
            self._history = self._files.enter_context(self._mirror.open("a+b"))
            # A complete last frame may only be in the previous writer's
            # dirty page cache. It must survive before we advance HEAD.
            os.fsync(self._history.fileno())
            os.fsync(self._checkpoint_fd)

    def __exit__(self, *exc: object) -> None:
        self._blobs.recent = None
        if self._lease is not None:
            try:
                if (
                    self._claim.exists()
                    and json.loads(self._claim.read_bytes()).get("generation")
                    == self.generation
                ):
                    self._claim.unlink()
                    sync_dir(self.root)
            finally:
                self._files.close()
                self._lease = None

    def _fence(self) -> None:
        if self._lease is None or self._faulted:
            raise RuntimeError("no healthy writer lease")
        try:
            # Check the current directory entry as well as its contents. An
            # open descriptor alone cannot reveal a lease replaced by rename.
            current = self._claim.stat()
            if not os.path.samestat(current, self._claimed_inode):
                raise RuntimeError("stale writer")
            generation = json.loads(os.pread(self._claim_fd, current.st_size, 0))[
                "generation"
            ]
        except FileNotFoundError as exc:
            raise RuntimeError("no healthy writer lease") from exc
        if generation != self.generation or (self.root / "DONE").exists():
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

    def _payload(self, name: str) -> bytes:
        if self._blocks is not None:
            return self._blocks.read(name, self._logs)
        return layout.decode_payload(self._read(name))

    def _read(self, name: str) -> bytes:
        if self._compact:
            return self._blobs.read(name.split("/")[1], self._logs, self._read_file)
        return self._read_file(name)

    def _read_file(self, name: str) -> bytes:
        data = self._artifact(name).read_bytes()
        if sha(data) != name.split("/")[1]:
            raise OSError(f"corrupt artifact {name}")
        return data

    def _restore(self) -> None:
        self._index.clear()
        self._verified.clear()
        self._blobs.locations.clear()
        self._blobs.recent = None
        self._offsets = dict.fromkeys(LOGS, 0)
        self._head = ""
        self._faulted = False
        head = self._checkpoints / "HEAD"
        if not head.exists():
            evidence = (
                (self.root / "DONE").exists()
                or any(self._checkpoints.glob("*.json"))
                or _opened_size(self._mirror)
                or _opened_size(self._checkpoints / "heads")
            )
            if not evidence:
                # Re-entering the same writer after a failed first publication
                # must start from a fresh compression dictionary.
                if self._blocks is not None:
                    self._blocks = Blocks(self.root)
                return
            # A concurrent reader can cross the first atomic publication.
            if not self._readonly or not head.exists():
                raise OSError("missing checkpoint head for existing commit history")
        try:
            latest = layout.read_head(self._checkpoints)
            count = latest["sequence"]
            # Both kinds of mirror follow a durable commit point.
            # A read-only scan may cross a concurrent commit. Pin a newer head
            # if so, and check the mirror length observed before that read.
            mirror_size = _opened_size(self._mirror)
            if (
                mirror_size > count * layout.FRAME.size
                or (self._checkpoints / f"{count + 1:012}.json").exists()
            ):
                if not self._readonly:
                    raise OSError("stale checkpoint head")
                later = layout.read_head(self._checkpoints)
                if (
                    later["sequence"] <= count
                    or mirror_size > later["sequence"] * layout.FRAME.size
                ):
                    raise OSError("stale checkpoint head")
                latest = later
                count = latest["sequence"]
            version = latest["manifest"].get("format", 1)
            if version not in (1, layout.FORMAT, layout.STREAM):
                raise OSError("unsupported journal format")
            self._blocks = Blocks(self.root) if version == layout.STREAM else None
            self._compact = version != 1
            if mirror_size and not self._compact:
                raise OSError("mixed checkpoint formats")
            with ExitStack() as files:
                logs: dict[str, BinaryIO] = {}
                history = None
                # Reopen after pinning the final head. _verify_frame requires
                # every preceding frame and permits only a torn last one.
                if self._compact and (mirror_size or count > 1):
                    history = files.enter_context(self._mirror.open("rb"))
                # Progress is earned by verifying the next block, including its
                # referenced artifacts. A stuck read still expires on the storage clock.
                for first in range(1, count + 1, 32):
                    last = min(first + 31, count)
                    key = ("verify", str(first), str(last))
                    start_time = time.monotonic()
                    self.progress("checkpoint", ("enter", *key))
                    for seq in range(first, last + 1):
                        if self._compact:
                            self._verify_frame(seq, latest, history, files, logs)
                        else:
                            self._verify_segment(seq, count, latest, files, logs)
                    if last == count and self._head != latest["hash"]:
                        raise OSError("invalid checkpoint head")
                    self.elapsed += time.monotonic() - start_time
                    self.progress("checkpoint", ("exit", *key))
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            raise OSError("invalid committed history") from exc

    def _verify_frame(
        self,
        seq: int,
        latest: dict[str, Any],
        history: BinaryIO | None,
        files: ExitStack,
        logs: dict[str, BinaryIO],
    ) -> None:
        frame = history.read(layout.FRAME.size) if history else b""
        repair = len(frame) != layout.FRAME.size
        if repair:
            if seq != latest["sequence"]:
                raise OSError("truncated checkpoint index")
            last = latest["manifest"]
            name = last["log"]
            size = last["offsets"][name] - self._offsets[name]
            digest = latest["hash"]
        else:
            tag, size, checksum = layout.FRAME.unpack(frame)
            name, digest = LOGS[tag], checksum.hex()
        start = self._offsets[name]
        if size <= 0 or size > latest["manifest"]["offsets"][name] - start:
            raise OSError("invalid frame length")
        if name not in logs:
            logs[name] = files.enter_context((self.root / f"{name}.jsonl").open("rb"))
        line = logs[name].read(size)
        if len(line) != size or not line.endswith(b"\n"):
            raise OSError("truncated committed record")
        entry = (
            self._blocks.decode(name, seq, line) if self._blocks else json.loads(line)
        )
        offsets = {**self._offsets, name: start + size}
        manifest = layout.manifest(
            entry, name, line, self._head, offsets, streaming=self._blocks is not None
        )
        if sha(canonical(manifest).encode()) != digest:
            raise OSError("corrupt checkpoint chain")
        key = tuple(entry["key"])
        if entry["sequence"] != seq or key in self._index:
            raise OSError("duplicate or inconsistent event")
        for ref in manifest["artifacts"]:
            self._verify_file(ref)
        self._blobs.register(entry.pop("blobs"), name, start, line)
        if self._blocks:
            self._blocks.register(entry["payload"], name, start, line)
        elif entry["payload"].split("/")[1] not in self._blobs.locations:
            raise OSError("missing record payload")
        self._index[key] = entry
        self._head = digest
        self._offsets = offsets
        if repair and not self._readonly:
            # Never rewrite a verified frame. Only the newest mirror can be
            # absent when a worker exits between publishing HEAD and ack.
            data = layout.FRAME.pack(LOGS.index(name), size, bytes.fromhex(digest))
            with self._mirror.open("a+b") as stream:
                pos = (seq - 1) * layout.FRAME.size
                stream.truncate(pos)
                stream.seek(pos)
                _append(stream, pos, data)
            sync_dir(self._checkpoints)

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
                self._payload(entry["payload"]),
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
            encoded = pack(
                record,
                lambda data: f"{category}/{sha(data)}",
                compact=self._compact,
                streaming=self._blocks is not None,
            )
            # Compare the wire bytes, independent of any compression preset
            # used by the previous writer. The bytes still include every
            # content reference, so changed tensors or metadata conflict.
            if self._payload(previous["payload"]) != encoded:
                raise ValueError(f"conflicting commit {key!r}")
            self._fence()
            return
        start = time.monotonic()
        self.progress("checkpoint", ("enter", *key))
        try:
            self._publish(key, record, start)
        except BaseException as exc:
            # Only the streaming format can advance a compression dictionary
            # before publication. Older writers may retry a failed fence check.
            if isinstance(exc, OSError) or self._blocks is not None:
                self._faulted = True
            raise
        self.elapsed += time.monotonic() - start
        self.progress("checkpoint", ("exit", *key))

    def _publish(self, key: Key, record: Mapping[str, object], start: float) -> None:
        staged: dict[str, Path] = {}
        artifacts: set[str] = set()
        additions: dict[str, str] = {}
        log = key[0] if key[0] in LOGS else "executions"
        category = "replay" if log == "exploration" else "outputs"

        def stage(name: str, data: bytes) -> None:
            if name not in staged and name not in self._verified:
                staged[name] = _stage(self._artifact(name), data)

        def put(data: bytes, *, payload: bool = False) -> str:
            if self._compact:
                return self._blobs.prepare(
                    category,
                    data,
                    additions,
                    stage,
                    payload=payload,
                    streaming=self._blocks is not None,
                )
            name = f"{category}/{sha(data)}"
            if name not in artifacts:
                artifacts.add(name)
                path = self._artifact(name)
                if path.exists():
                    self._verify_file(name)
                else:
                    staged[name] = _stage(path, data)
            return name

        data = pack(
            record, put, compact=self._compact, streaming=self._blocks is not None
        )

        def encode_payload() -> bytes:
            if (
                self._compact
                and log == "exploration"
                and record.get("event") in ("issue", "attempt")
            ):
                return layout.compress_trace(data)
            return zlib.compress(data, level=1)

        payload = (
            f"{category}/{sha(data)}"
            if self._blocks
            else put(encode_payload(), payload=True)
        )
        seq = len(self._index) + 1
        event: dict[str, Any] = {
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
        if self._compact:
            event["blobs"] = additions
        self._fence()
        for name, temporary in staged.items():
            temporary.replace(self._artifact(name))
            self._verified.add(name)
        if staged:
            sync_dir(self.root / category)
        event["checkpoint_seconds"] = time.monotonic() - start
        line = (
            self._blocks.encode(log, event, data)
            if self._blocks
            else (canonical(event) + "\n").encode()
        )
        start_offset = self._offsets[log]
        _append(self._logs[log], start_offset, line)
        offsets = {**self._offsets, log: start_offset + len(line)}
        if self._compact:
            manifest = layout.manifest(
                event,
                log,
                line,
                self._head,
                offsets,
                streaming=self._blocks is not None,
            )
        else:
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
        digest = sha(raw)
        self._publish_head(key, manifest, digest)
        if self._compact:
            frame = layout.FRAME.pack(LOGS.index(log), len(line), bytes.fromhex(digest))
            _append(self._history, (seq - 1) * layout.FRAME.size, frame)
            self._blobs.register(event.pop("blobs"), log, start_offset, line)
            if self._blocks:
                self._blocks.register(payload, log, start_offset, line)
        else:
            atomic_write(self._checkpoints / f"{seq:012}.json", raw)
        self._index[key] = event
        self._head = digest
        self._offsets = offsets

    def _publish_head(self, key: Key, manifest: dict[str, Any], digest: str) -> None:
        seq, log = manifest["sequence"], manifest["log"]
        head = {"sequence": seq, "hash": digest, "manifest": manifest}
        # On a new lease, a v2 log switch, a wide manifest or finalization,
        # rebase by rename. Between rebases publish into the inactive page.
        # Either way, sync the commit point before appending its mirror.
        if (
            self._compact
            and self._anchor is not None
            and (self._blocks is not None or self._anchor[0] == log)
            and key != ("executions", "final")
            and layout.write_page(self._pages, self._anchor[1], head)
        ):
            os.fsync(self._checkpoint_fd)
        else:
            atomic_json(self._checkpoints / "HEAD", head)
            self._anchor = (log, digest)

    def finalize(self, summary: Mapping[str, Any]) -> None:
        """Publish the final status only after every referenced artifact is durable."""
        self.commit(
            ("executions", "final"), {"event": "final", "summary": dict(summary)}
        )
        self._fence()
        self._restore()
        # Progress callbacks can update the caller's live timing counters
        # during verification. Publish exactly the committed final snapshot.
        committed = self._index[("executions", "final")]["summary"]
        atomic_json(self.root / "item.json", committed)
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
        self._binding = item, campaign

    def frozen_buffers(self) -> Iterator[Path]:
        """Yield verified buffer paths only from a bound, finalized v3 reader."""
        if not (self._readonly and self._binding and self._blocks and self.finalized()):
            return
        # A wrapper can exit while its child is still closing the writer.
        # Hold the lease through the last link and skip a busy item entirely.
        try:
            lease = (self.root / ".lease").open("r+b")
        except OSError:
            return
        with lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return
            for name in self._verified:
                yield self._artifact(name)

    def finalized(self) -> bool:
        marker = self.root / "DONE"
        if not marker.exists():
            return False
        done = json.loads(marker.read_bytes())
        if self._readonly and done.get("commit") != self._head:
            self._restore()
        if self._binding is not None:
            # The first verified view may even have been empty before DONE.
            self.verify_binding(*self._binding)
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
