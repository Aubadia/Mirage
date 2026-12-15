"""Scoped Centaur call-boundary capture and independent execution RNG streams."""

from __future__ import annotations

import importlib
import os
import random
import sys
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, cast

import torch

from mirage.centaur import CENTAUR_REVISION
from mirage.contracts import (
    TORCH_VERSIONS,
    Device,
    DeviceExecutionResult,
    Mode,
    MutationCase,
    ReplayRecord,
    RepresentationState,
    RunJournal,
    TensorPath,
    TestCase,
    TorchVersion,
    canonical,
    digest,
    representation_key,
)
from mirage.errors import InfrastructureError, infrastructure
from mirage.mutation.engine import Slots, slot_group
from mirage.mutation.groups import Inapplicable, copy_group
from mirage.mutation.state import (
    exact_equal,
    inspect_tensor,
    logical_digest,
    same_partition,
)
from mirage.oracle import gradient_inputs, tensor_leaves
from mirage.storage.wire import Unsupported, copy_inputs, cpu_byte_view, pack, sha

Case = TestCase | MutationCase
_LOCK = RLock()


@dataclass(frozen=True)
class CentaurBindings:
    oracle: Any
    utils: Any
    generator: Any


_BINDINGS: ContextVar[CentaurBindings | None] = ContextVar(
    "centaur_bindings", default=None
)


@contextmanager
def using_centaur(modules: CentaurBindings) -> Generator[None]:
    """Bind real Centaur modules or a hermetic interface fixture for this worker."""
    token = _BINDINGS.set(modules)
    try:
        yield
    finally:
        _BINDINGS.reset(token)


def centaur() -> CentaurBindings:
    """Use an explicit fixture or the bindings for the currently selected checkout."""
    bound = _BINDINGS.get()
    if bound is not None:
        return bound
    root = os.environ.get("MIRAGE_CENTAUR_ROOT")
    if not root:
        raise RuntimeError("set MIRAGE_CENTAUR_ROOT to the pinned Centaur checkout")
    return _checkout(Path(root).resolve(strict=True))


@lru_cache(maxsize=1)
def _checkout(directory: Path) -> CentaurBindings:
    # Keep fixture overrides separate. Changing roots must repeat the origin
    # checks, including when Python already cached a previous checkout's modules.
    if not (directory / "eval/oracle.py").is_file():
        raise FileNotFoundError(directory / "eval/oracle.py")
    sys.path.insert(0, str(directory))
    try:
        modules = [
            importlib.import_module(name)
            for name in (
                "eval.oracle",
                "utils.new_api_utils",
                "generator.input_generators",
            )
        ]
        if not all(
            Path(str(m.__file__)).resolve().is_relative_to(directory) for m in modules
        ):
            raise RuntimeError("Centaur imports resolved outside the selected checkout")
        return CentaurBindings(*modules)
    finally:
        sys.path.pop(0)


def version() -> TorchVersion:
    value = str(torch.__version__).split("+")[0]
    if value not in TORCH_VERSIONS:
        raise RuntimeError(f"unsupported PyTorch release {value}")
    return value


def original(case: Case) -> TestCase:
    return case.original if isinstance(case, MutationCase) else case


def mutation_id(base: TestCase, device: Device, record: ReplayRecord) -> str:
    """Build an identity before loading a retained replacement tensor."""
    return canonical(
        (
            base.api,
            base.corpus_id,
            "mutation",
            device,
            record.primary,
            record.path,
            record.attempt_index,
            representation_key(record.states[record.primary]),
        )
    )


def program_identity(case: Case) -> dict[str, str]:
    """Select the fixed Centaur program and exact recorded signature variant for replay."""
    base = original(case)
    return {
        "api": base.api,
        "corpus_id": base.corpus_id,
        "centaur": CENTAUR_REVISION,
        "build": "utils.new_api_utils.get_input",
        "probe": "utils.new_api_utils.run_api",
        "oracle": "eval.oracle.oracle_diff",
    }


def case_id(case: Case) -> str:
    if isinstance(case, MutationCase):
        return mutation_id(case.original, case.device, case.variant.replay)
    return canonical((case.api, case.corpus_id, "original"))


def rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "cpu": cpu_byte_view(torch.get_rng_state()).tobytes(),
    }
    if torch.cuda.is_available():
        state["cuda"] = cpu_byte_view(torch.cuda.get_rng_state()).tobytes()
    if "numpy" in sys.modules:
        np = importlib.import_module("numpy")
        name, keys, index, gauss, cached = np.random.get_state()
        state["numpy"] = (name, keys.tobytes(), index, gauss, cached)
    return state


def set_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(torch.frombuffer(bytearray(state["cpu"]), dtype=torch.uint8))
    if "cuda" in state:
        torch.cuda.set_rng_state(
            torch.frombuffer(bytearray(state["cuda"]), dtype=torch.uint8)
        )
    if "numpy" in state:
        np = importlib.import_module("numpy")
        name, raw, *rest = state["numpy"]
        np.random.set_state((name, np.frombuffer(raw, dtype=np.uint32), *rest))


def settings() -> dict[str, Any]:
    return {
        "build": str(torch.__version__),
        "fingerprint": os.environ.get("MIRAGE_ENV_FINGERPRINT", str(torch.__version__)),
        "cuda": torch.version.cuda,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "fill_uninitialized": cast(
            Any, torch.utils.deterministic
        ).fill_uninitialized_memory,
        "float32_precision": torch.get_float32_matmul_precision(),
        "grad_enabled": torch.is_grad_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
        "threads": torch.get_num_threads(),
    }


def apply_settings(flags: Mapping[str, Any]) -> None:
    """Apply numeric execution settings captured in the same verified build."""
    torch.use_deterministic_algorithms(
        flags["deterministic"], warn_only=flags["warn_only"]
    )
    cast(Any, torch.utils.deterministic).fill_uninitialized_memory = flags[
        "fill_uninitialized"
    ]
    torch.set_grad_enabled(flags["grad_enabled"])
    if torch.get_float32_matmul_precision() != flags["float32_precision"]:
        torch.set_float32_matmul_precision(flags["float32_precision"])
    if str(torch.get_default_dtype()) != flags["default_dtype"]:
        torch.set_default_dtype(getattr(torch, flags["default_dtype"].split(".")[-1]))
    if torch.get_num_threads() != flags["threads"]:
        torch.set_num_threads(flags["threads"])


@contextmanager
def isolated(case: TestCase, entry: Mapping[str, Any] | None = None) -> Generator[None]:
    """Restore all caller settings after hooks, exceptions, and partially consumed runs."""
    with _LOCK:
        saved = rng_state()
        flags = settings()
        try:
            if entry is not None:
                set_rng(entry)
            else:
                raw = digest(["exec-rng", case.api, case.corpus_id])
                random.seed(int.from_bytes(raw, "big"))
                if "numpy" in saved:
                    importlib.import_module("numpy").random.seed(
                        int.from_bytes(raw[:4], "big")
                    )
                torch.manual_seed(int.from_bytes(raw[:8], "big"))
            yield
        finally:
            set_rng(saved)
            apply_settings(flags)


def slots(data: Mapping[str, Any]) -> dict[TensorPath, torch.Tensor]:
    """Visit args, kwargs and inner calls in their recorded order."""
    result = {}
    for field in ("args", "kwargs", "inner"):
        if field in data:
            result.update(tensor_leaves(data[field], (field,)))
    return result


def _bind(
    value: Any, replacements: Mapping[TensorPath, object], path: TensorPath = ()
) -> Any:
    if isinstance(value, torch.Tensor):
        return replacements.get(path, value)
    if isinstance(value, dict):
        return {k: _bind(child, replacements, (*path, k)) for k, child in value.items()}
    if isinstance(value, list):
        return [_bind(child, replacements, (*path, i)) for i, child in enumerate(value)]
    if type(value) is tuple:
        return tuple(
            _bind(child, replacements, (*path, i)) for i, child in enumerate(value)
        )
    return value


def _argument_digest(args: tuple, kwargs: dict) -> str:
    """Fingerprint logical values and non-tensor arguments actually passed to the API."""
    data = {"args": args, "kwargs": kwargs}
    memo: dict[int, str] = {}
    values = {}
    for k, t in slots(data).items():
        if id(t) not in memo:
            memo[id(t)] = logical_digest(t)
        values[k] = ("tensor", memo[id(t)])
    return sha(pack(_bind(data, values)))


def inspect_slots(inputs: Slots) -> dict[TensorPath, RepresentationState]:
    return {
        k: inspect_tensor(
            t, references={canonical(p): u for p, u in inputs.items() if p != k}
        )
        for k, t in inputs.items()
    }


def materialize(case: TestCase, device: Device) -> dict[str, Any]:
    with isolated(case):
        return centaur().utils.get_input(
            case.api, copy_inputs(case.input_dict), cpu=device == "cpu", lib="torch"
        )


def verify_replacements(case: MutationCase, inputs: Slots, group: Slots) -> None:
    primary = case.variant.primary
    subset = slot_group(inputs, primary)
    if not same_partition(subset, group) or any(
        not exact_equal(t, group[k]) or t.requires_grad != group[k].requires_grad
        for k, t in subset.items()
    ):
        raise ValueError("replacement changed logical inputs or aliases")


def _snapshot(value: Any) -> Any:
    """Copy native results at target return, before Centaur's NumPy conversion."""
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_nested or value.is_meta:
            return Unsupported(str(value.layout))
        return value.detach().clone()
    if isinstance(value, list):
        return [_snapshot(x) for x in value]
    if type(value) is tuple:
        return tuple(_snapshot(x) for x in value)
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, tuple) and type(value).__module__ == "torch.return_types":
        return type(value)(tuple(_snapshot(v) for v in value))
    if isinstance(
        value,
        (
            torch.Size,
            torch.device,
            torch.dtype,
            torch.layout,
            type(None),
            int,
            float,
            bool,
            complex,
            str,
            bytes,
        ),
    ):
        return value
    return Unsupported(type(value).__qualname__)


class CaseLog:
    """One case's logical IDs are stable across processes and submissions."""

    def __init__(self, case: Case, journal: RunJournal | None):
        self.case = case
        self.cid = case_id(case)
        self.journal = journal

    def read(self, stream: str, *parts: str) -> Mapping[str, Any] | None:
        return self.journal.load((stream, self.cid, *parts)) if self.journal else None

    def save(
        self,
        stream: str,
        *parts: str,
        event: str,
        summary: Mapping[str, Any] | None = None,
        **data: Any,
    ) -> None:
        if self.journal:
            key = (stream, self.cid, *parts)
            self.journal.commit(
                key, {"event": event, "summary": dict(summary or {}), **data}
            )
            phase = (
                "comparison"
                if stream == "comparisons"
                else "gradient_execution"
                if parts[0].startswith("gradient")
                else "original_execution"
            )
            self.journal.progress(phase, key)


class IntegrationError(RuntimeError):
    """A failure of the Adapter rather than Centaur's target."""


class _Inner:
    """Preserve Centaur's callable-return and .cuda() sequence."""

    def __init__(self, module: Any, capture: Capture):
        self.module = module
        self.capture = capture

    def cuda(self) -> _Inner:
        self.module = self.module.cuda()
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.capture.probe(self.module, args, kwargs, inner=True)


class Capture:
    """Scope a single actual device branch and keep live graphs inside the worker."""

    def __init__(
        self, log: CaseLog, device: Device, role: str, *, override: Slots | None = None
    ):
        self.log = log
        self.device = device
        self.role = role
        self.mode: Mode = "gradient" if role.startswith("gradient") else "original"
        self.override = override
        self.variables: dict[TensorPath, torch.Tensor] = {}
        self.canonical: dict[TensorPath, TensorPath] = {}
        self.input_states: dict[TensorPath, RepresentationState] = {}
        self.traced = False
        self.output: Any = None
        self.raw: Any = None
        self.error: Exception | None = None
        self.gradient_ineligible: Inapplicable | None = None
        self.entry = rng_state()
        self.rng: dict[str, Any] = {}
        self.environment: dict[str, Any] = {}
        self.record: DeviceExecutionResult | None = None
        self.summary: dict[str, Any] = {
            "role": role,
            "device": device,
            "mode": self.mode,
        }
        self.coords = (role, device, "0")
        self.material: dict[str, Any] = {}

    def _save(self, name: str, **data: Any) -> None:
        self.log.save(
            "executions",
            *self.coords,
            name,
            event="device_" + name,
            summary={**self.summary, "reached": self.traced},
            **data,
        )

    def build(self, material: dict[str, Any]) -> dict[str, Any]:
        """Build the API arguments from Centaur materialization and verify group injection."""
        if (
            not isinstance(material, dict)
            or not isinstance(material.get("args"), (tuple, list))
            or not isinstance(material.get("kwargs"), dict)
        ):
            raise TypeError("invalid materialized program arguments")
        inputs = slots(material)
        case = self.log.case
        replacements = self.override
        injected = isinstance(case, MutationCase) and case.device == self.device
        if injected:
            assert isinstance(case, MutationCase)
            if replacements is None:
                replacements = case.variant.replacements
            verify_replacements(case, inputs, replacements)
            replacements = copy_group(replacements)
            if self.override is None:
                for slot, expected in case.variant.replay.states.items():
                    if representation_key(
                        inspect_tensor(replacements[slot])
                    ) != representation_key(expected):
                        raise ValueError("representation changed before injection")
            inputs.update(replacements)
        if self.mode == "gradient":
            try:
                inputs, self.canonical = gradient_inputs(inputs)
            except Inapplicable as exc:
                self.gradient_ineligible = exc
                raise
        else:
            seen: dict[int, TensorPath] = {}
            self.canonical = {k: seen.setdefault(id(t), k) for k, t in inputs.items()}
        self.variables = inputs
        self.material = (
            _bind(material, inputs) if injected or self.mode == "gradient" else material
        )
        return self.material

    def probe(
        self,
        func: Callable[..., Any],
        args: tuple,
        kwargs: dict,
        *,
        inner: bool = False,
    ) -> Any:
        """Verify the actual slots and capture native results at the target invocation."""
        try:
            observed: dict[TensorPath, torch.Tensor] = slots(
                {"args": args, "kwargs": kwargs}
            )
            expected = {
                k: t for k, t in self.variables.items() if (k[0] == "inner") == inner
            }
            if inner:
                observed = {
                    cast(TensorPath, ("inner", *k)): t for k, t in observed.items()
                }
            if expected.keys() != observed.keys() or any(
                t is not observed[k] for k, t in expected.items()
            ):
                raise ValueError("slot identity changed at target invocation")
            states = inspect_slots(self.variables)
            case = self.log.case
            if (
                isinstance(case, MutationCase)
                and case.device == self.device
                and self.override is None
            ):
                for slot, s in case.variant.replay.states.items():
                    if representation_key(states[slot]) != representation_key(
                        s
                    ) or not exact_equal(
                        self.variables[slot], case.variant.replacements[slot]
                    ):
                        raise ValueError("validated mutation lost at invocation")
            if not inner:
                self.environment = settings()
                self.environment.update(
                    api=original(case).api,
                    arguments=_argument_digest(args, kwargs),
                )
                self.rng = {"entry": self.entry, "target": rng_state()}
                self.input_states = states
            else:
                self.environment["inner_arguments"] = _argument_digest(args, kwargs)
                self.rng["inner"] = rng_state()
                self.input_states.update(
                    {k: s for k, s in states.items() if k[0] == "inner"}
                )
            self.traced = True
            self._save(
                "inner" if inner else "target",
                states=states,
                canonical_slots=self.canonical,
                rng=self.rng,
                environment=self.environment,
            )
        except Exception as exc:
            self.error = exc
            raise
        value = func(*args, **kwargs)
        if callable(value) and not inner:
            if self.material.get("inner"):
                self.traced = False
            return _Inner(value, self)
        try:
            self.raw = value
            self.output = _snapshot(value)
        except Exception as exc:
            self.error = exc
            raise
        return value

    def run(
        self, run: Callable, func: Callable, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        utils = centaur().utils
        get_input, get_func = utils.get_input, utils.get_func

        def hooked_input(*a: Any, **kw: Any) -> Any:
            material = get_input(*a, **kw)
            try:
                return self.build(material)
            except Exception as exc:
                if exc is not self.gradient_ineligible:
                    self.error = exc
                raise

        def hooked_func(*a: Any, **kw: Any) -> Callable:
            target = get_func(*a, **kw)
            return lambda *pos, **named: self.probe(target, pos, named)

        self._save("start", rng=self.entry)
        start = time.monotonic()
        try:
            utils.get_input, utils.get_func = hooked_input, hooked_func
            self._save("entered")
            result = run(func, *args, **kwargs)
        finally:
            utils.get_input, utils.get_func = get_input, get_func
        delayed = None
        if self.device == "cuda":
            try:
                torch.cuda.synchronize()
            except RuntimeError as exc:
                # Do not touch the failed CUDA context again to serialize its
                # output. Entry evidence and the native return code survive.
                delayed = exc
        if self.mode == "gradient" and delayed is None:
            self.rng["vjp"] = rng_state()
            self.environment["vjp"] = settings()
        elapsed = time.monotonic() - start
        self.record = DeviceExecutionResult(
            version(),
            self.device,
            self.mode,
            self.traced,
            self.input_states,
            self.canonical,
            self.output if delayed is None else None,
            None,
            self.environment,
            self.rng,
            result["return_code"] if delayed is None else None,
            f"CUDA synchronization: {delayed}"
            if delayed
            else result["exception_message"] or None,
            False,
        )
        message = result["exception_message"] or ""
        self.summary.update(
            return_code=self.record.return_code,
            sync_error=delayed is not None,
            infra_error=delayed is not None
            or infrastructure(message)
            or infrastructure(self.error),
            integration_error=self.error is not None and not infrastructure(self.error),
        )
        self._save(
            "end",
            observation=self.record,
            elapsed=elapsed,
            centaur_return_code=result["return_code"],
            centaur_exception_message=message,
        )
        if delayed:
            raise InfrastructureError(
                f"CUDA synchronization failed: {delayed}"
            ) from delayed
        if self.error and infrastructure(self.error):
            raise InfrastructureError(str(self.error)) from self.error
        if self.error:
            raise IntegrationError(
                f"{self.role} binding failure: {self.error}"
            ) from self.error
        return result

    def execute_extra(self, entry: Mapping[str, Any]) -> None:
        case = original(self.log.case)
        oracle = centaur().oracle
        with isolated(case, entry):
            if self.mode == "gradient":
                torch.set_grad_enabled(True)
            self.entry = rng_state()
            self.run(
                oracle.run,
                oracle.run_api,
                case.api,
                copy_inputs(case.input_dict),
                cpu=self.device == "cpu",
                lib="torch",
            )
