"""Optional physical deduplication of verified, finalized campaign buffers."""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import uuid
from collections.abc import Iterable
from pathlib import Path

# Avoid paying for extra metadata operations on small files.
_MIN_SIZE = 256 * 1024


def _directory(path: Path) -> bool:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()


def _share(path: Path, index: Path) -> bool:
    """Reuse only an independently verified physical file with this exact SHA."""
    with path.open("rb") as source:
        original = os.fstat(source.fileno())
        if not os.path.samestat(original, path.lstat()) or not stat.S_ISREG(
            original.st_mode
        ):
            return False
        if original.st_size < _MIN_SIZE or original.st_uid != os.getuid():
            return False
        if original.st_nlink == 1:
            os.fchmod(source.fileno(), 0o400)
        elif original.st_mode & 0o222:
            return False
        try:
            os.link(path, index, follow_symlinks=False)
            return False
        except FileExistsError:
            pass
        if os.path.samestat(original, index.lstat()):
            return False

    # Pin the candidate inode before checking it. An unavailable or corrupt
    # cache entry is never used to repair a journal or to replace good bytes.
    tmp = path.with_name(".staging-" + uuid.uuid4().hex)
    os.link(index, tmp, follow_symlinks=False)
    try:
        candidate = tmp.lstat()
        if (
            not stat.S_ISREG(candidate.st_mode)
            or candidate.st_mode & 0o222
            or candidate.st_size != original.st_size
            or candidate.st_uid != original.st_uid
        ):
            return False
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != path.name:
                return False
        os.replace(tmp, path)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def coalesce(paths: Iterable[Path], pool: Path) -> None:
    """Share frozen physical bytes after worker exit, retaining each item's paths.

    The supervisor supplies only verified v3 buffers. The index is disposable
    and workers do not mount it. Each replacement is atomic and byte-identical,
    so an interrupted pass or a filesystem without links leaves usable items.
    """
    shards: set[Path] = set()
    changed: set[Path] = set()
    for path in paths:
        with contextlib.suppress(OSError):
            if path.lstat().st_size < _MIN_SIZE:
                continue
            shard = pool / path.name[:2]
            if shard not in shards:
                if not _directory(pool) or not _directory(shard):
                    continue
                shards.add(shard)
            if _share(path, shard / path.name):
                changed.add(path.parent)
    for folder in changed:
        with contextlib.suppress(OSError):
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
