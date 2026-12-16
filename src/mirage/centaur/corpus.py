"""Centaur recorded-seed preparation and verified, ordered portable corpus access."""

from __future__ import annotations

import copy
import importlib
import json
import os
import platform
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from mirage.centaur import CENTAUR_REVISION, DEFAULT_INPUTS
from mirage.contracts import TestCase, canonical, digest
from mirage.storage.journal import atomic_json, atomic_write, file_sha
from mirage.storage.wire import pack, read_verified, sha


def validate_api(api: str) -> None:
    if not isinstance(api, str) or not re.fullmatch(
        r"torch(?:\.[A-Za-z_]\w*)+", api, re.ASCII
    ):
        raise ValueError(f"invalid API name {api!r}")


def read_apis(path: Path, excluded: Sequence[str] = ()) -> list[str]:
    names = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for api in (*names, *excluded):
        validate_api(api)
    if len(names) != len(set(names)):
        raise ValueError("duplicate API name")
    return [api for api in names if api not in excluded]


def _rows(api: str, directory: Path) -> Iterator[tuple[object, int, int]]:
    if (source := directory / f"{api}.jsonl").is_file():
        with source.open() as stream:
            for line in stream:
                row = json.loads(line)
                yield row["abstract"], row["seed"], row.get("suffix", 0)
    else:
        # Only the isolated preparation command opens trusted Centaur pickle
        # inputs. Portable campaign files never depend on Python pickle.
        source = directory / f"{api}_torch_inputs.pkl"
        if not source.is_file():
            raise FileNotFoundError(source)
        from mirage.centaur.execution import centaur

        for _, abstract, seed, suffix in centaur().oracle.read_pkl(str(source)):
            yield abstract, int(seed), int(suffix)


def source_cases(
    api: str, directory: Path | None = None
) -> Iterator[tuple[TestCase, dict[str, Any]]]:
    """Concretize each original in source order using Centaur's own signature rules."""
    from mirage.centaur.execution import centaur

    validate_api(api)
    if directory is None:
        inputs = os.getenv("MIRAGE_CENTAUR_INPUTS")
        if inputs is not None and not inputs.strip():
            raise ValueError(
                "MIRAGE_CENTAUR_INPUTS requires a recorded input directory"
            )
        directory = (
            Path(inputs)
            if inputs is not None
            else Path(os.environ["MIRAGE_CENTAUR_ROOT"]) / DEFAULT_INPUTS
        )
    np = importlib.import_module("numpy")
    modules = centaur()
    for index, (abstract, seed, suffix) in enumerate(_rows(api, directory)):
        try:
            signature = modules.utils.get_signature(api, lib="torch", suffix=suffix)
        except Exception as exc:
            raise ValueError(f"unsupported signature {api}, variant {suffix}") from exc
        try:
            values = modules.generator.concretize_input(
                copy.deepcopy(abstract), signature, np.random.default_rng(seed)
            )
        except Exception as exc:
            raise RuntimeError(
                f"concretization failed for {api}, source row {index}"
            ) from exc
        source = {
            "api": api,
            "index": index,
            "suffix": suffix,
            "seed": seed,
            "abstract": abstract,
            "signature": signature,
        }
        row_id = canonical([api, suffix, index, sha(pack(source))])
        yield TestCase(api, row_id, values), source


def _profile(case: TestCase) -> dict[str, Any]:
    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    seen: dict[int, int] = {}
    storages: dict[int, int] = {}
    tensors = []

    def visit(x: Any, path: tuple, sequence: bool) -> None:
        if isinstance(x, (np.ndarray, torch.Tensor)):
            if isinstance(x, np.ndarray):
                base = x
                while isinstance(base.base, np.ndarray):
                    base = base.base
                storage = id(base)
                eligible = x.dtype.kind in ("f", "c")
            else:
                storage = x.untyped_storage()._cdata
                eligible = x.is_floating_point() or x.is_complex()
            tensors.append(
                {
                    "path": path,
                    "object": seen.setdefault(id(x), len(seen)),
                    "storage": storages.setdefault(storage, len(storages)),
                    "sequence": sequence,
                    "shape": tuple(x.shape),
                    "rank": x.ndim,
                    "dtype": str(x.dtype),
                    "gradient": eligible,
                }
            )
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                visit(v, (*path, i), True)
        elif isinstance(x, Mapping):
            for name, v in x.items():
                visit(v, (*path, name), sequence)

    visit(case.input_dict, (), False)
    return {
        "primaries": len(seen),
        "tensor_list": any(t["sequence"] for t in tensors),
        "tensors": tensors,
    }


def freeze_corpus(apis: Iterable[str], directory: Path, output: Path) -> Path:
    """Freeze all source rows before selection. No target calls occur here."""
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    table: dict[str, list[dict[str, Any]]] = {}
    for api in apis:
        if api in table:
            raise ValueError("duplicate source API")
        validate_api(api)
        (output / api).mkdir()
        table[api] = []
        for case, metadata in source_cases(api, directory):
            data = pack((case, metadata))
            name = f"{api}/{metadata['index']:09}.json"
            atomic_write(output / name, data)
            table[api].append(
                {
                    "id": case.corpus_id,
                    "index": metadata["index"],
                    "suffix": metadata["suffix"],
                    "seed": metadata["seed"],
                    "file": name,
                    "sha256": sha(data),
                    **_profile(case),
                }
            )
    index = output / "index.json"
    atomic_json(
        index,
        {
            "apis": table,
            "centaur": CENTAUR_REVISION,
            "python": platform.python_version(),
            "torch": str(importlib.import_module("torch").__version__),
            "numpy": importlib.import_module("numpy").__version__,
            "seconds": time.monotonic() - start,
            "identity": digest(table).hex(),
        },
    )
    return index


def artifact(index: Path, row: Mapping[str, Any]) -> Path:
    path = index.parent / row["file"]
    if file_sha(path) != row["sha256"]:
        raise OSError(f"input checksum mismatch for {row['id']}")
    return path


def frozen_cases(
    index: Path,
    api: str,
    indices: Sequence[int] | None = None,
    *,
    progress: Callable[[tuple[str, ...]], None] | None = None,
) -> Iterator[TestCase]:
    """Load each selected row once, preserving its portable identity and source order."""
    data = json.loads(index.read_bytes())
    if "centaur" in data and data["centaur"] != CENTAUR_REVISION:
        raise ValueError("frozen cases use a different Centaur revision")
    table = data["apis"]
    if api not in table:
        raise ValueError(f"unknown API {api}")
    rows = table[api]
    last = -1
    for i in range(len(rows)) if indices is None else indices:
        if type(i) is not int or not last < i < len(rows):
            raise ValueError("invalid ordered source indices")
        row = rows[i]
        path = index.parent / row["file"]

        def advance(phase: str, n: int, source_index: int = i) -> None:
            if progress:
                progress(("corpus", api, str(source_index), phase, str(n)))

        case, source = read_verified(path, row["sha256"], progress=advance)
        if (
            not isinstance(case, TestCase)
            or case.api != api
            or case.corpus_id != row["id"]
            or row["index"] != i
            or case.corpus_id
            != canonical([api, source["suffix"], i, sha(pack(source))])
        ):
            raise OSError("frozen case has conflicting identity")
        last = i
        yield case
