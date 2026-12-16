"""Entry point of a single isolated item. Start liveness before importing torch."""

from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path

from mirage.cluster.campaign import CampaignConfig, Item, item_binding, read_campaign
from mirage.cluster.scheduler import ProgressMonitor, check_allocation
from mirage.contracts import TestCase, canonical
from mirage.errors import InfrastructureError, infrastructure
from mirage.storage.journal import FileJournal, Key

_SAMPLING_ERRORS = (OSError, ValueError, subprocess.SubprocessError)


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Slurm's cgroup enforces the node limits. Bound open descriptors in each worker.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(
        resource.RLIMIT_NOFILE, (min(4096, soft) if soft > 0 else 4096, hard)
    )


class _Drain(BaseException):
    """Leave at a committed boundary before starting another path or target."""


class Signals:
    """Small, independent heartbeat and actual-progress messages for the supervisor."""

    def __init__(self, config: CampaignConfig):
        self.config = config
        self.stop = threading.Event()
        self.done = threading.Event()
        self.stop_file = (
            Path(os.environ["MIRAGE_STOP_FILE"])
            if "MIRAGE_STOP_FILE" in os.environ
            else None
        )
        self.start = time.monotonic()
        self.monitor = ProgressMonitor(
            config.heartbeat_timeout_seconds,
            {str(k): v for k, v in config.progress_timeout_seconds.items()},
            now=self.start,
        )
        self.pipe = os.dup(1)
        # Keep framework diagnostic output separate from the control pipe.
        os.dup2(2, 1)
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.gpu_uuid = ""
        self.device_peak_mib = 0.0
        self.pss_peak_kib = 0
        self.lock = threading.Lock()

    def send(self, phase: str, key: Key) -> None:
        if self.stop_file is not None and self.stop_file.exists():
            self.stop.set()
        with self.lock:
            if phase == "heartbeat":
                self.monitor.heartbeat(now=time.monotonic())
            else:
                self.monitor.progress(phase, key, now=time.monotonic())
            os.write(self.pipe, b"mirage:" + canonical((phase, key)).encode() + b"\n")

    def _heartbeat(self) -> None:
        while not self.done.is_set():
            self.send("heartbeat", ())
            self.done.wait(self.config.heartbeat_interval_seconds)

    def sample(self) -> None:
        """Sample PSS and device-wide memory independently, including short pilot items."""
        try:
            with Path("/proc/self/smaps_rollup").open() as stream:
                for line in stream:
                    if line.startswith("Pss:"):
                        self.pss_peak_kib = max(self.pss_peak_kib, int(line.split()[1]))
        except OSError:
            pass
        try:
            if self.gpu_uuid:
                value = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        self.gpu_uuid,
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                )
                self.device_peak_mib = max(self.device_peak_mib, float(value.strip()))
        except _SAMPLING_ERRORS:
            pass

    def _resources(self) -> None:
        while not self.done.is_set():
            self.sample()
            self.done.wait(1.0)

    def begin(self) -> None:
        signal.signal(signal.SIGUSR1, lambda *_: self.stop.set())
        self.thread.start()
        if self.config.pilot:
            threading.Thread(target=self._resources, daemon=True).start()


def _stream(
    index: Path,
    api: str,
    indices: Sequence[int],
    start: float,
    save_prefix: Callable[[float], None],
    progress: Callable[[Key], None] | None = None,
) -> Iterator[TestCase]:
    """Sample after the tenth complete source, before reading the eleventh."""
    from mirage.centaur.corpus import frozen_cases

    stream = (
        frozen_cases(index, api, indices, progress=progress)
        if progress
        else frozen_cases(index, api, indices)
    )
    for i, case in enumerate(stream, start=1):
        yield case
        if i == 10 and len(indices) > i:
            save_prefix(time.monotonic() - start)


def _run(config: CampaignConfig, item: Item, signals: Signals) -> int:
    import torch

    from mirage.analysis import summarize
    from mirage.centaur.adapter import CentaurAdapter, using_centaur
    from mirage.centaur.execution import centaur
    from mirage.cluster.environment import verify_environment
    from mirage.mutation.engine import Engine
    from mirage.mutation.policy import SearchPolicy, using_policy

    torch.set_num_threads(config.threads_per_worker)
    env = json.loads(config.environments[item.torch_version].read_bytes())
    device = verify_environment(env)
    signals.gpu_uuid = device["uuid"]
    if config.pilot:
        signals.sample()
    headroom = config.headroom(item.api, env.get("headroom_gib", 2.0))
    fraction = check_allocation(
        config.workers_per_gpu,
        config.threads_per_worker,
        int(os.environ["SLURM_CPUS_PER_TASK"]),
        config.gpu_memory_gib,
        device["bytes"] / 2**30,
        headroom,
    )
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    prep = time.monotonic() - signals.start
    attempt = os.environ["MIRAGE_ATTEMPT"]
    policy = SearchPolicy.from_mapping(json.loads(config.search_policy.read_bytes()))
    meta = json.loads((config.root / "campaign.json").read_bytes())
    indices = meta["selected"][item.api]
    identity = item_binding(config, item, meta, env["fingerprint"])
    if identity["policy"] != policy.fingerprint():
        raise ValueError("frozen search policy does not match the campaign")
    directory = config.root / "items" / item.item_id()

    retire_after_co = False

    def progress(phase: str, key: Key) -> None:
        nonlocal retire_after_co
        signals.send(phase, key)
        # Centaur may convert an allocator failure to a native return. Preserve
        # that verdict before retiring this process, without charging a fresh
        # worker for the same exception when it reads the saved observation.
        if phase in ("original_execution", "gradient_execution") and key[-1:] == (
            "end",
        ):
            summary = journal.published_summary(key)
            if summary and summary.get("infra_error"):
                if summary.get("role") != "co":
                    raise InfrastructureError("resource failure during RO execution")
                retire_after_co = True
        if retire_after_co and phase == "comparison" and key[-2:] == ("co", "end"):
            raise InfrastructureError("resource failure during Centaur execution")
        if (
            signals.stop.is_set()
            and phase == "mutation"
            and key
            and (key[-1] == "primary" or len(key) >= 2 and key[-2] == "report")
        ):
            raise _Drain()

    with (
        using_policy(policy),
        FileJournal(directory, attempt, notify=progress, streaming=True) as journal,
    ):
        prior_checkpoint = sum(
            e.get("checkpoint_seconds", 0.0) for e in journal.events()
        )
        journal.commit(
            ("executions", "binding"), {"event": "binding", "summary": identity}
        )
        journal.commit(
            ("executions", "worker", attempt),
            {
                "event": "worker",
                "summary": {
                    "pid": os.getpid(),
                    "job": os.getenv("SLURM_JOB_ID"),
                    "array_task": os.getenv("SLURM_ARRAY_TASK_ID"),
                    "step": os.getenv("SLURM_STEP_ID"),
                    "attempt": attempt,
                    "started": time.time() - prep,
                    "host": os.uname().nodename,
                    "gpu_uuid": device["uuid"],
                    "startup_seconds": prep,
                    "fraction": fraction,
                    **({"tier": config.tiers.kind(item.api)} if config.tiers else {}),
                },
            },
        )
        if signals.stop.is_set():
            return 75
        engine = Engine(strategy_seed=config.seed)
        adapter = CentaurAdapter(engine, config.mutation_config(item.configuration))
        search = item.configuration != "centaur"
        prefix = None
        status = "completed"
        prefix_start = time.monotonic()
        if item.api not in env.get("availability", {}):
            raise ValueError(f"missing preflight availability for {item.api}")
        if env["availability"][item.api] is False:
            status = "unsupported"
        else:

            def save_prefix(seconds: float) -> None:
                nonlocal prefix
                prefix = seconds

            # Resolve the verified checkout once per nonempty item. The binding
            # stays local to this run, including all CO and RO calls.
            cases = _stream(
                config.corpus_index,
                item.api,
                indices,
                signals.start,
                save_prefix,
                lambda key: signals.send("materialization", key),
            )
            with using_centaur(centaur()) if indices else nullcontext():
                for _ in adapter.run(
                    item.api,
                    mutation=search,
                    co=True,
                    ro=search,
                    cases=cases,
                    journal=journal,
                ):
                    if signals.stop.is_set():
                        return 75
            if adapter.strategy_error:
                status = "integration_error"
        if config.pilot:
            signals.sample()
        elapsed = time.monotonic() - signals.start
        events = list(journal.events())
        interruptions = [
            e
            for e in events
            if e["event"] in ("crash", "timeout", "external", "infra_error")
        ]
        totals = summarize(events)
        if (
            totals["counts"]["incomplete"]
            or totals["counts"].get("integration_errors")
            or totals["counts"].get("interrupted_materializations")
        ):
            status = "integration_error"
        history = [e["summary"] for e in events if e["event"] == "worker"]
        durations = [
            float(e["elapsed"])
            for e in events
            if e["event"] == "case_end" and e.get("elapsed") is not None
        ]
        journal.finalize(
            {
                **identity,
                "status": status,
                "elapsed": elapsed + sum(e["elapsed"] or 0 for e in interruptions),
                "last_worker_seconds": elapsed,
                "prefix_seconds": prefix,
                "history": history,
                "execution_seconds": time.monotonic() - prefix_start,
                "restarts": sum(e["event"] == "restart" for e in events),
                "remaining": "unprocessed search or incomplete comparisons"
                if status == "integration_error"
                else None,
                "strategy_error": adapter.strategy_error,
                "resources": {
                    "allocator_peak": torch.cuda.max_memory_allocated(),
                    "reserved_peak": torch.cuda.max_memory_reserved(),
                    "device_peak_mib": signals.device_peak_mib,
                    "pss_peak_kib": signals.pss_peak_kib,
                    "device_bytes": device["bytes"],
                },
                "latency": {
                    "maximum": max(durations, default=None),
                    "mean": sum(durations) / len(durations) if durations else None,
                },
                "phase_gaps": dict(signals.monitor.peaks),
                "heartbeat_gap": signals.monitor.heartbeat_gap,
                "counts": totals["counts"],
                "times": {
                    **totals["times"],
                    "checkpoint": prior_checkpoint + journal.elapsed,
                },
            }
        )
    return 0


def worker(root: Path, item: Item) -> int:
    """A fresh worker never imports strategy state before verifying its runtime."""
    config = read_campaign(root).for_api(item.api)
    signals = Signals(config)
    signals.begin()
    _limits()
    try:
        return _run(config, item, signals)
    except _Drain:
        return 75
    except Exception as exc:  # noqa: BLE001 - return a diagnostic exit status to the supervisor
        traceback.print_exc(file=sys.stderr)
        if infrastructure(exc):
            return 71
        return 70
    finally:
        signals.done.set()
        signals.thread.join(timeout=2.0)
        os.close(signals.pipe)
