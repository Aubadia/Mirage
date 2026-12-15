"""Worker fingerprints and the explicit on-cluster compatibility gate."""

from __future__ import annotations

import importlib
import os
import platform
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import torch

from mirage.centaur import CENTAUR_REVISION
from mirage.centaur.execution import (
    centaur,
    isolated,
    settings,
    version,
)
from mirage.cluster.provenance import PACKAGE, source_digest
from mirage.contracts import MutationCase, MutationConfig, TestCase, TestResult, digest
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.oracle import TOLERANCES
from mirage.storage.journal import FileJournal, atomic_json, file_sha
from mirage.storage.wire import pack, sha, unpack

_UNAVAILABLE = (ImportError, ValueError, AttributeError)


def pinned_checkout(folder: Path) -> None:
    """Refuse a different revision or modifications of tracked Centaur files."""

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(folder), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != CENTAUR_REVISION or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError(f"expected clean Centaur checkout {CENTAUR_REVISION}")


def _driver() -> str:
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=15,
        )
        .splitlines()[0]
        .strip()
    )


def cuda_device() -> dict[str, Any]:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.cuda.current_device() != 0
    ):
        raise RuntimeError(
            "a worker requires exactly one allocated device visible as cuda:0"
        )
    gpu = torch.cuda.get_device_properties(0)
    physical = str(gpu.uuid)
    if re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", physical):
        physical = "GPU-" + physical
    return {
        "gpu": gpu.name,
        "bytes": gpu.total_memory,
        "uuid": physical,
        "driver": _driver(),
        "capability": list(torch.cuda.get_device_capability(0)),
    }


def _identity(root: Path, device: dict[str, Any]) -> dict[str, Any]:
    packages = sorted(
        (d.metadata["Name"], d.version)
        for d in distributions()
        if d.metadata.get("Name")
    )
    lock = Path(sys.prefix) / "mirage-requirements.txt"
    flags = settings()
    # This identity is what produces the fingerprint used by later calls.
    flags.pop("fingerprint")
    return {
        "version": version(),
        "build": str(torch.__version__),
        "python_version": platform.python_version(),
        "dependencies": digest(packages).hex(),
        "installed_packages": packages,
        "dependency_lock_sha256": file_sha(lock) if lock.exists() else None,
        "numpy": importlib.import_module("numpy").__version__,
        "cuda": torch.version.cuda,
        "driver": device["driver"],
        "gpu": device["gpu"],
        "bytes": device["bytes"],
        "capability": device["capability"],
        "centaur_revision": CENTAUR_REVISION,
        "centaur_files": digest(
            [
                *(
                    source_digest(root / name)
                    for name in ("utils", "eval", "generator")
                ),
                file_sha(root / "signatures.json"),
                file_sha(root / "requirements.txt"),
            ]
        ).hex(),
        "mirage_files": source_digest(PACKAGE),
        "settings": flags,
    }


def verify_environment(env: dict[str, Any]) -> dict[str, Any]:
    """Check the actual build and code before imports of checkpoints or replay data."""
    device = cuda_device()
    current = _identity(Path(env["centaur_root"]), device)
    if (
        digest(current).hex() != env["fingerprint"]
        or env["build"] != str(torch.__version__)
        or env["version"] != version()
        or env.get("preflight", {}).get("status") != "passed"
    ):
        raise RuntimeError("worker fingerprint or compatibility gate mismatch")
    # An item and a replay both use the exact checkout just fingerprinted.
    os.environ["MIRAGE_CENTAUR_ROOT"] = env["centaur_root"]
    os.environ["MIRAGE_ENV_FINGERPRINT"] = env["fingerprint"]
    return device


def _filesystem(directory: Path) -> None:
    """Exercise mutual exclusion and recovery on the selected shared filesystem."""
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)
        with FileJournal(path, "preflight", streaming=True) as journal:
            journal.commit(("executions", "probe"), {"event": "probe"})
            try:
                with FileJournal(path, "other"):
                    raise OSError("shared filesystem allowed a second writer")
            except RuntimeError as exc:
                if "already claimed" not in str(exc):
                    raise
        with FileJournal(path, "read", readonly=True) as reader:
            if reader.load(("executions", "probe")) != {"event": "probe"}:
                raise OSError("shared journal recovery failed")


class _LostGraph(BaseException):
    """Stop only this temporary preflight iteration after the forward is durable."""


def _check_recovery(
    case: TestCase, config: MutationConfig, control: list[TestResult], directory: Path
) -> dict[str, Any]:
    """Exercise the real journal and replay path with a deterministic lost graph."""
    from mirage.analysis import summarize
    from mirage.centaur.adapter import CentaurAdapter
    from mirage.centaur.execution import case_id
    from mirage.centaur.replay import replay_case
    from mirage.mutation.engine import Engine

    def interrupt(phase: str, key: tuple[str, ...]) -> None:
        if phase == "gradient_execution" and key[-2:] == ("gradient", "upstream"):
            raise _LostGraph

    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)
        try:
            with FileJournal(path, "fixture", notify=interrupt, streaming=True) as j:
                list(
                    CentaurAdapter(Engine(), config).run(
                        case.api, cases=[case], journal=j
                    )
                )
        except _LostGraph:
            pass
        else:
            raise RuntimeError("no pending VJP for the restart check")
        with FileJournal(path, "resume") as j:
            restored = list(
                CentaurAdapter(Engine(), config).run(case.api, cases=[case], journal=j)
            )
            if len(restored) < 2 or len(restored) + 1 != len(control):
                raise RuntimeError("lost or repeated cases after restart")
            for i, (current, old) in enumerate(zip(restored, control[1:], strict=True)):
                r = current.representation_result
                if (
                    not r
                    or not old.representation_result
                    or case_id(current.case) != case_id(old.case)
                    or pack(current.oracle_result) != pack(old.oracle_result)
                    or r.forward != old.representation_result.forward
                    or (
                        r.backward.status != "skipped"
                        if i == 0
                        else r.backward != old.representation_result.backward
                    )
                ):
                    raise RuntimeError("divergent sequential and resumed observations")
            counts = summarize(j.events())["counts"]
            if counts["device_executions"] != sum(
                len(x.executions) for x in control
            ) or counts["vjp_calls"] != 2 * (len(restored) - 1):
                raise RuntimeError("unexpected target call or VJP after restart")
        with FileJournal(path, "triage", readonly=True, restore_device=True) as j:
            replay = replay_case(j, case_id(restored[1].case), case)
        if replay["status"] != "matched":
            raise RuntimeError(f"preflight replay diverged: {replay['differences']}")
        result = restored[0].representation_result
        assert result is not None
        return {
            "saved_forward": result.forward.status,
            "lost_graph": result.backward.status,
            "resumed_cases": len(restored),
            "replay": replay["status"],
            "device_executions": counts["device_executions"],
            "vjp_calls": counts["vjp_calls"],
        }


def _fixture() -> tuple[TestCase, str]:
    """Round-trip the same portable NumPy inputs in each isolated worker."""
    np = importlib.import_module("numpy")
    case = TestCase(
        "torch.matmul",
        "preflight",
        {
            "input": np.arange(6, dtype="float32").reshape(2, 3),
            "other": np.arange(6, dtype="float32").reshape(3, 2),
            "out": None,
        },
    )
    data = pack(case)
    frozen = unpack(data)
    if pack(frozen) != data:
        raise RuntimeError("non-portable compatibility fixture")
    return frozen, sha(data)


def _gate(directory: Path) -> dict[str, Any]:
    from mirage.centaur.adapter import CentaurAdapter
    from mirage.centaur.execution import materialize, slots
    from mirage.contracts import TransformationType as T
    from mirage.mutation.engine import Engine, replay_group
    from mirage.mutation.registry import (
        TRANSFORMATIONS,
        backward_construct,
        execute_forward,
        prepare_source,
    )
    from mirage.mutation.state import exact_equal, inspect_tensor

    comparison = importlib.import_module("torch.testing._comparison")
    differences = {}
    for name, tolerance in TOLERANCES.items():
        if hasattr(torch, name):
            actual = comparison.default_tolerances(getattr(torch, name))
            if tuple(actual) != tolerance:
                differences[name] = actual
    if differences:
        raise RuntimeError(f"tolerance inputs differ: {differences}")
    availability = {}
    for device in ("cpu", "cuda"):
        x = torch.ones(2, 2, device=device)
        if (
            not inspect_tensor(x, references={"column": x[:, 1]})
            .relationships["column"]
            .overlaps_memory
        ):
            raise RuntimeError("alias inspection failed")
        for kind in TRANSFORMATIONS:
            t = x
            if kind in (T.CONJ, T.CONJ_PHYSICAL, T.RESOLVE_CONJ, T.VIEW_AS_COMPLEX):
                t = torch.complex(x, 2 * x)
            elif kind == T.UNSQUEEZE:
                t = x.unsqueeze(0)
            elif kind == T.RAVEL:
                t = x.flatten()
            key = f"{device}/{kind.value}"
            try:
                c, params = next(backward_construct(t, (kind,), parameter_budget=32))
                b = execute_forward(prepare_source(c), (kind,), params)
                if not exact_equal(t, b):
                    raise RuntimeError(f"round trip failed for {key}")
                availability[key] = "ok"
            except (StopIteration, ValueError, NotImplementedError) as exc:
                availability[key] = f"unavailable: {exc!r}"
    torch.cuda.synchronize()
    modules = centaur()
    case, fixture_sha256 = _fixture()
    api = case.api
    config = MutationConfig(path_budget=1, parameter_budget=3)
    checks = []
    for current in (
        case,
        replace(
            case,
            corpus_id="invalid-shape",
            input_dict={
                **case.input_dict,
                "other": importlib.import_module("numpy").ones((2, 2), dtype="float32"),
            },
        ),
    ):
        with isolated(current):
            expected = modules.oracle.oracle_diff(
                api, dict(current.input_dict), atol=1e-2, lib="torch"
            )
        actual = CentaurAdapter(Engine(), config).execute(current)
        if (
            pack(expected) != pack(actual.oracle_result)
            or not actual.executions
            or not all(e.reached_api for e in actual.executions)
        ):
            raise RuntimeError("Centaur pass-through divergence")
        if current is case:
            if expected[0] != "nominal" or [e.device for e in actual.executions] != [
                "cpu",
                "cuda",
            ]:
                raise RuntimeError("incomplete preflight baseline")
            for obs in actual.executions:
                if not isinstance(obs.output, torch.Tensor) or not torch.equal(
                    obs.output,
                    (
                        torch.arange(6.0).reshape(2, 3)
                        @ torch.arange(6.0).reshape(3, 2)
                    ).to(obs.device),
                ):
                    raise RuntimeError("native output capture differs")
        checks.append(
            {
                "case": current.corpus_id,
                "category": expected[0],
                "devices": [e.device for e in actual.executions],
            }
        )
    tested = set()
    with using_policy(replace(SearchPolicy(), transforms=("narrow",))):
        control = list(CentaurAdapter(Engine(), config).run(api, cases=[case]))
        for response in control:
            if not isinstance(response.case, MutationCase):
                continue
            if (
                not response.representation_result
                or response.representation_result.forward.status != "pass"
                or response.representation_result.backward.status != "pass"
            ):
                raise RuntimeError("same-device fixture failed")
            tested.add(response.case.device)
            replay_group(
                slots(materialize(case, response.case.device)),
                response.case.variant.replay,
            )
        recovery = _check_recovery(case, config, control, directory)
    if tested != {"cpu", "cuda"}:
        raise RuntimeError("mutation and replay not witnessed on both devices")
    return {
        "status": "passed",
        "passthrough": checks,
        "fixture_sha256": fixture_sha256,
        "recovery": recovery,
        "operations": availability,
        "tolerances": dict(TOLERANCES),
    }


def preflight(
    centaur_root: Path,
    output: Path,
    *,
    api_list: Path | None = None,
    library_roots: tuple[str, ...] = (),
    isolation_prefix: tuple[str, ...] = (),
    checkout_verified: bool = False,
    gpu_memory_gib: float = 16.0,
) -> None:
    """Run only on the assigned GPU, explicitly and separately for each environment."""
    from mirage.centaur.corpus import read_apis

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["MIRAGE_CENTAUR_ROOT"] = str(centaur_root.resolve())
    torch.set_num_threads(1)
    env: dict[str, Any] = {
        "python": sys.executable,
        "centaur_root": str(centaur_root.resolve()),
        "library_roots": library_roots,
        "isolation_prefix": isolation_prefix,
    }
    try:
        from mirage.cluster.scheduler import check_allocation

        if not checkout_verified:
            pinned_checkout(centaur_root)
        device = cuda_device()
        fraction = check_allocation(
            1, 1, 2, gpu_memory_gib, device["bytes"] / 2**30, 2.0
        )
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        env["preflight_memory_gib"] = gpu_memory_gib
        identity = _identity(centaur_root, device)
        env.update(
            identity, fingerprint=digest(identity).hex(), gpu_uuid=device["uuid"]
        )
        _filesystem(output.parent)
        env["preflight"] = _gate(output.parent)
        availability = {}
        for api in read_apis(api_list or centaur_root / "torch_apis.txt"):
            try:
                centaur().utils.get_func(api, lib="torch")
            except _UNAVAILABLE:
                availability[api] = False
            else:
                availability[api] = True
        env["availability"] = availability
    except Exception as exc:
        env["preflight"] = {"status": "failed", "error": repr(exc)}
        raise
    finally:
        atomic_json(output, env)
