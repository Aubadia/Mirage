"""Slurm node coordinator, GPU slots, process supervision. Never import torch here."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from mirage.cluster.campaign import (
    CampaignConfig,
    Item,
    item_binding,
    manifest_rows,
    read_campaign,
)
from mirage.cluster.provenance import PACKAGE, verify_sources
from mirage.cluster.resources import enough_space
from mirage.cluster.timing import submission
from mirage.storage.buffers import coalesce
from mirage.storage.journal import (
    FileJournal,
    ItemFinalized,
    Key,
    atomic_json,
    atomic_write,
    file_sha,
)

_STOP = threading.Event()


class ProgressMonitor:
    """Liveness and last genuine work progress use separate monotonic deadlines."""

    def __init__(
        self, heartbeat_timeout: float, deadlines: Mapping[str, float], *, now: float
    ):
        self.timeout = heartbeat_timeout
        self.deadlines = deadlines
        self.alive = now
        self.since = now
        self.phase = "materialization"
        self.key: Key = ()
        self.checkpoint: float | None = None
        self.checkpoint_key: Key = ()
        self.peaks: dict[str, float] = {}
        self.heartbeat_gap = 0.0
        self.stop_file: Path | None = None

    def heartbeat(self, *, now: float) -> None:
        self.heartbeat_gap = max(self.heartbeat_gap, now - self.alive)
        self.alive = now

    def progress(self, phase: str, key: Key, *, now: float) -> None:
        if phase not in self.deadlines:
            raise ValueError("unknown progress phase")
        if phase == "checkpoint":
            if key[0] == "enter" and self.checkpoint is None:
                self.checkpoint = now
                self.checkpoint_key = key[1:]
            elif (
                key[0] == "exit"
                and self.checkpoint is not None
                and self.checkpoint_key == key[1:]
            ):
                gap = now - self.checkpoint
                self.peaks[phase] = max(self.peaks.get(phase, 0.0), gap)
                self.since += gap
                self.checkpoint = None
            return
        if phase != self.phase or key != self.key:
            self.peaks[self.phase] = max(
                self.peaks.get(self.phase, 0.0), now - self.since
            )
            self.phase, self.key, self.since = phase, key, now

    def expired(self, *, now: float) -> str | None:
        if now - self.alive >= self.timeout:
            return "heartbeat"
        if self.checkpoint is not None:
            return (
                "checkpoint"
                if now - self.checkpoint >= self.deadlines["checkpoint"]
                else None
            )
        return self.phase if now - self.since >= self.deadlines[self.phase] else None


def check_allocation(
    workers: int,
    threads: int,
    cpus: int,
    limit_gib: float,
    device_gib: float,
    headroom_gib: float,
) -> float:
    """Validate host and GPU capacity before applying the per-worker allocator fraction."""
    if (
        min(workers, threads, device_gib, limit_gib) <= 0
        or headroom_gib < 0
        or cpus < workers * threads + 1
        or workers * limit_gib + headroom_gib > device_gib
        or not all(math.isfinite(x) for x in (limit_gib, device_gib, headroom_gib))
    ):
        raise ValueError("insufficient CPU allocation or GPU memory headroom")
    return limit_gib / device_gib


def _stop_process(proc: subprocess.Popen, grace: float = 5.0) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _signals() -> None:
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: _STOP.set())


def worker_invocation(
    config: CampaignConfig, item: Item, work: Path
) -> tuple[list[str], dict[str, str]]:
    """Select a pinned environment with an explicit read-only input allowlist.

    Linux workers use bubblewrap or a site-supplied equivalent launcher. The supervisor
    never forwards the parent environment or mounts a login home into the sandbox.
    """
    env = json.loads(config.environments[item.torch_version].read_bytes())
    directory = config.root / "items" / item.item_id()
    from mirage.cluster.sandbox import invocation

    return invocation(
        env,
        work,
        ["_worker", str(config.root), item.item_id()],
        threads=config.threads_per_worker,
        root=config.root,
        directory=directory,
        item=item,
    )


def _monitor(proc: subprocess.Popen, clock: ProgressMonitor) -> tuple[int, str | None]:
    """Read worker progress on a private pipe. A timer cannot acknowledge work."""
    if proc.stdout is None:
        raise RuntimeError("missing supervision pipe")
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    # Poll wakes as soon as the worker has data. Blind sleeps can block a
    # writer behind a full pipe even when CPUs and the GPU are idle.
    ready = select.poll()
    ready.register(fd, select.POLLIN)
    pending = b""
    warning = None
    while proc.poll() is None:
        now = time.monotonic()
        if timeout := clock.expired(now=now):
            _stop_process(proc)
            return proc.returncode, timeout
        try:
            block = os.read(fd, 65536)
        except BlockingIOError:
            block = b""
        if block:
            pending += block
            *lines, pending = pending.split(b"\n")
            for message in lines:
                if not message.startswith(b"mirage:"):
                    continue
                phase, key = json.loads(message[7:])
                if phase == "heartbeat":
                    clock.heartbeat(now=now)
                else:
                    clock.progress(phase, tuple(key), now=now)
        if _STOP.is_set():
            if warning is None:
                warning = now
                if clock.stop_file is None:
                    raise RuntimeError("missing worker stop channel")
                atomic_write(clock.stop_file, b"stop")
            elif now - warning > 45:
                _stop_process(proc)
                return proc.returncode, "external"
        if timeout := clock.expired(now=now):
            _stop_process(proc)
            return proc.returncode, timeout
        if not block:
            ready.poll(50)
    return proc.returncode, None


def _complete(
    directory: Path, item: Item, campaign: str, *, pool: Path | None = None
) -> bool:
    if not (directory / "DONE").exists():
        return False
    with FileJournal(directory, "check", readonly=True) as journal:
        journal.verify_binding(item.item_id(), campaign)
        if pool is not None:
            coalesce(journal.frozen_buffers(), pool)
        return journal.finalized()


def _close_interrupted(journal: FileJournal, reason: str | None = None) -> None:
    """Close abandoned calls from committed metadata. No torch import or inferred verdict."""
    calls = {}
    comparisons = {}
    dispositions = {}
    for row in journal.events():
        event, key = row["event"], tuple(row["key"][:-1])
        if event in ("device_start", "vjp_start"):
            calls[key] = {
                "attempt": row["owner"],
                "cost": None,
                "reached_api": True if event == "vjp_start" else None,
                **row["summary"],
            }
        elif event in ("device_entered", "vjp_entered") and key in calls:
            calls[key]["cost"] = 1
        elif event == "device_target" and key in calls:
            calls[key]["reached_api"] = True
        elif event in ("device_end", "vjp_end", "interrupted_call"):
            calls.pop(key, None)
        elif event in ("co_start", "ro_start"):
            comparisons[key] = row["owner"]
        elif event in ("co_end", "ro_end", "co_aborted", "ro_aborted"):
            comparisons.pop(key, None)
        elif event in (
            "crash",
            "timeout",
            "infra_error",
            "external",
            "integration_error",
        ):
            dispositions[row["summary"].get("attempt")] = event
    for key, data in calls.items():
        why = dispositions.get(data["attempt"], reason or "external")
        journal.commit(
            (*key, "interrupted"),
            {
                "event": "interrupted_call",
                "summary": {**data, "reason": why},
            },
        )
    for key, attempt in comparisons.items():
        journal.commit(
            (*key, "aborted"),
            {
                "event": key[-1] + "_aborted",
                "summary": {
                    "attempt": attempt,
                    "reason": dispositions.get(attempt, reason or "external"),
                },
            },
        )


def _supervise(
    config: CampaignConfig,
    item: Item,
    directory: Path,
    *,
    guarded_queue: Path | None = None,
    fresh: bool = False,
) -> None:
    campaign = file_sha(config.root / "campaign.json")
    if _complete(directory, item, campaign):
        return
    with FileJournal(directory, "reconcile", streaming=True) as journal:
        journal.verify_binding(item.item_id(), campaign)
        if saved := journal.load(("executions", "final")):
            journal.finalize(saved["summary"])
            return
        _close_interrupted(journal)
        restarts = sum(e["event"] == "restart" for e in journal.events())
    while not _STOP.is_set():
        attempt = uuid.uuid4().hex
        now = time.monotonic()
        monitor = ProgressMonitor(
            config.heartbeat_timeout_seconds,
            {str(k): v for k, v in config.progress_timeout_seconds.items()},
            now=now,
        )
        with tempfile.TemporaryDirectory(prefix="mirage-worker-") as tmp:
            command, environment = worker_invocation(config, item, Path(tmp))
            environment["MIRAGE_ATTEMPT"] = attempt
            monitor.stop_file = Path(environment["MIRAGE_STOP_FILE"])
            with subprocess.Popen(
                command,
                cwd=tmp,
                env=environment,
                stdout=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            ) as proc:
                try:
                    code, expired = _monitor(proc, monitor)
                finally:
                    if proc.poll() is None:
                        _stop_process(proc)
        # Only the supervisor of a freshly exited worker may deduplicate.
        # Status checks and previously finalized items stay read-only.
        if _complete(directory, item, campaign, pool=config.root / ".buffers"):
            return
        external = _STOP.is_set() or expired == "external" or code == 75
        reason = (
            "external"
            if external
            else "timeout"
            if expired
            else "infra_error"
            if code == 71
            else "integration_error"
            if code == 70
            else "crash"
        )
        # An unplanned replacement on the assistant would reopen an old
        # history. Charge the normal restart, but leave it to a new submission.
        halt = (
            not external
            and guarded_queue is not None
            and (fresh or reason in ("infra_error", "timeout", "integration_error"))
        )
        if halt and guarded_queue is not None:
            atomic_json(
                guarded_queue / "FAILED", {"item": item.item_id(), "reason": reason}
            )
            atomic_write(guarded_queue / "STOP", b"stop")
        with FileJournal(
            directory, "supervisor", streaming=True, lease_timeout=10.0
        ) as journal:
            journal.verify_binding(item.item_id(), campaign)
            if saved := journal.load(("executions", "final")):
                journal.finalize(saved["summary"])
                return
            info = {
                "return_code": code,
                "clock": expired,
                "phase": monitor.phase,
                "key": monitor.key,
                "attempt": attempt,
                "checkpoint": monitor.checkpoint_key
                if monitor.checkpoint is not None
                else (),
                "gap": time.monotonic()
                - (
                    monitor.alive
                    if expired == "heartbeat"
                    else monitor.checkpoint
                    if monitor.checkpoint is not None
                    else monitor.since
                ),
                "job": os.getenv("SLURM_JOB_ID"),
                "host": os.uname().nodename,
            }
            journal.commit(
                ("executions", "supervisor", attempt),
                {"event": reason, "summary": info, "elapsed": time.monotonic() - now},
            )
            _close_interrupted(journal, reason)
            if external:
                return
            if code == 70 or restarts >= config.max_restarts:
                from mirage.analysis import summarize

                events = list(journal.events())
                totals = summarize(events)
                meta = json.loads((config.root / "campaign.json").read_bytes())
                env = json.loads(config.environments[item.torch_version].read_bytes())
                binding = item_binding(config, item, meta, env["fingerprint"])
                finished = sum(e["event"] == "source_done" for e in events)
                journal.finalize(
                    {
                        "status": "integration_error" if code == 70 else "poisoned",
                        "restarts": restarts,
                        **binding,
                        "history": [
                            e["summary"] for e in events if e["event"] == "worker"
                        ],
                        "counts": totals["counts"],
                        "times": totals["times"],
                        "elapsed": sum(
                            e["elapsed"] or 0
                            for e in events
                            if tuple(e["key"][:2]) == ("executions", "supervisor")
                        ),
                        "remaining": {
                            "unfinished_sources": meta["selected_ids"][item.api][
                                finished:
                            ],
                            "incomplete_cases": [
                                c["id"] for c in totals["cases"] if not c["completed"]
                            ],
                        },
                        "last_operation": info,
                    }
                )
                return
            restarts += 1
            journal.commit(
                ("executions", "restart", attempt),
                {"event": "restart", "summary": {"count": restarts}},
            )
            if halt:
                return


def supervise(
    config: CampaignConfig,
    item: Item,
    *,
    fresh: bool = False,
    guarded_queue: Path | None = None,
) -> None:
    """Fence overlapping Slurm submissions, including the replacement-process interval."""
    directory = config.root / "items" / item.item_id()
    # An assistant may create a new history, never enter a pre-existing one.
    directory.mkdir(parents=True, exist_ok=not fresh)
    with (directory / ".supervision").open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            _supervise(
                config.for_api(item.api),
                item,
                directory,
                guarded_queue=guarded_queue,
                fresh=fresh,
            )
        except ItemFinalized:
            # The previous child may have completed after the check but
            # before releasing its lease. Validate that exact binding and DONE.
            if not _complete(directory, item, file_sha(config.root / "campaign.json")):
                raise


def _serve_slot(
    config: CampaignConfig, queue: Path, gpu: int, slot: int, *, large: bool = False
) -> None:
    label = f"{gpu:04}-{slot:04}" + (".large" if large else "")
    request = queue / f"{label}.ready"
    answer = queue / f"{label}.task"
    while not _STOP.is_set() and not (queue / "STOP").exists():
        atomic_write(request, b"ready")
        while not answer.exists():
            if _STOP.wait(0.05):
                return
        job = answer.read_text()
        answer.unlink()
        if not job or _STOP.is_set() or (queue / "STOP").exists():
            return
        item = Item.parse(job)
        if config.tiers and (config.tiers.kind(item.api) == "large") != large:
            raise ValueError("item dispatched to the wrong tier")
        if gpu == config.gpus_per_node:
            if not large or item.api not in json.loads((queue / "TRACK").read_bytes()):
                raise ValueError("unqualified assistance request")
            supervise(config, item, fresh=True, guarded_queue=queue)
        elif (queue / "TRACK").exists():
            supervise(config, item, guarded_queue=queue)
        else:
            supervise(config, item)


def gpu_step(root: Path, queue: Path, gpu: int) -> None:
    """Run exactly W independent process slots on this step's sole visible GPU."""
    config = read_campaign(root)
    verify_sources(json.loads(p.read_bytes()) for p in config.environments.values())
    _signals()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    cpus = int(os.getenv("SLURM_CPUS_PER_TASK", "0"))
    helper = _helper_step(config, queue, gpu)
    if (
        not (0 <= gpu < config.gpus_per_node or helper)
        or not visible
        or "," in visible
        or cpus < config.workers_per_gpu * config.threads_per_worker + 1
    ):
        raise ValueError(
            "expected one visible Slurm GPU and the manifest CPU allocation"
        )

    def check_memory(*, large: bool = False) -> int:
        # Device capacity alone can hide resident allocations on a newly
        # assigned GPU. Check once before any of this step's workers starts.
        record = (queue / "TRACK").exists() or helper
        query = [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free" if record else "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ]
        free = subprocess.check_output(query, text=True, timeout=15).splitlines()
        if len(free) > 1:
            # CUDA ordinals can be remapped. A wider NVML listing requires
            # the step's physical GPU identity, never the queue slot number.
            physical = (
                visible
                if visible.startswith("GPU-")
                else os.environ.get("SLURM_STEP_GPUS", "")
            )
            if physical and "," not in physical:
                free = subprocess.check_output(
                    [*query, "-i", physical], text=True, timeout=15
                ).splitlines()
        plan = config.tiers
        margin = (
            (plan.large_headroom_gib if large else plan.ordinary_headroom_gib)
            if plan
            else json.loads(config.pilot_evidence.read_bytes())["headroom_gib"]
            if config.pilot_evidence
            else max(
                json.loads(p.read_bytes()).get("headroom_gib", 2.0)
                for p in config.environments.values()
            )
        )
        amount = (
            plan.large_limit_gib
            if plan and large
            else config.workers_per_gpu * config.gpu_memory_gib
        )
        required = 1024 * (amount + margin)
        if len(free) != 1:
            raise ValueError("unverifiable device")
        uid, _, amount_mib = free[0].rpartition(",")
        if int(amount_mib) < required:
            raise ValueError("insufficient free GPU memory or unverifiable headroom")
        path = queue / f"gpu-{gpu}.json"
        if record and plan and not path.exists():
            step = os.environ.get("SLURM_STEP_ID")
            host = _host_gib(config, queue, gpu)
            if (
                not step
                or not uid.startswith("GPU-")
                or int(os.getenv("SLURM_MEM_PER_NODE", "0")) < host * 1024
            ):
                raise ValueError("missing step, UUID or host reservation")
            if helper:
                previous = json.loads((queue / "ASSIST").read_bytes())["initial"]
                if (
                    len(previous) != 4
                    or uid not in {d["gpu_uuid"] for d in previous[1:]}
                    or uid == previous[0]["gpu_uuid"]
                    or step in {d["step"] for d in previous}
                ):
                    raise ValueError(
                        "assistant did not receive a released ordinary device"
                    )
            atomic_json(
                path,
                {
                    "step": step,
                    "gpu_uuid": uid,
                    "free_mib": int(amount_mib),
                    "cpus": cpus,
                    "host_gib": host,
                    "at": time.time(),
                },
            )
        return int(amount_mib)

    # An empty reply ends the large lane only after its last child, item lease,
    # and post-completion deduplication have all finished.
    exclusive = bool(config.tiers and gpu == 0 and (queue / "LARGE").exists())
    with ThreadPoolExecutor(max_workers=config.workers_per_gpu) as executor:

        def serve(*, large: bool = False) -> None:
            if large:
                pending = {
                    executor.submit(_serve_slot, config, queue, gpu, 0, large=True)
                }
            else:
                pending = {
                    executor.submit(_serve_slot, config, queue, gpu, i)
                    for i in range(config.workers_per_gpu)
                }
            while pending:
                if (queue / "STOP").exists():
                    _STOP.set()
                done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for task in done:
                    task.result()

        try:
            if helper:
                if not _STOP.is_set() and not (queue / "STOP").exists():
                    check_memory(large=True)
                    serve(large=True)
                return
            if exclusive:
                check_memory(large=True)
                serve(large=True)
                if _STOP.is_set() or (queue / "STOP").exists():
                    return
            if config.pilot or config.tiers:
                free = check_memory()
                if exclusive:
                    atomic_json(
                        queue / "transition.json",
                        {
                            "step": os.getenv("SLURM_STEP_ID"),
                            "free_mib": free,
                            "at": time.time(),
                        },
                    )
            serve()
        finally:
            _STOP.set()


def _helper_step(config: CampaignConfig, queue: Path, gpu: int) -> bool:
    return bool(
        config.tiers
        and gpu == config.gpus_per_node == 4
        and (queue / "ASSIST").is_file()
    )


def _host_gib(config: CampaignConfig, queue: Path, gpu: int) -> int:
    plan = config.tiers
    if plan is None:
        raise ValueError("missing tier plan")
    if _helper_step(config, queue, gpu):
        return 3 * plan.ordinary_host_gib
    designated = gpu == 0 and (config.gpus_per_node == 4 or (queue / "LARGE").exists())
    return plan.large_host_gib if designated else plan.ordinary_host_gib


def srun_command(config: CampaignConfig, queue: Path, gpu: int) -> list[str]:
    """Request one independent step without inheriting the entire node allocation."""
    cpus = config.workers_per_gpu * config.threads_per_worker + 1
    if not 0 <= gpu < config.gpus_per_node and not _helper_step(config, queue, gpu):
        raise ValueError("invalid GPU step")
    memory = []
    node_mib = int(os.environ.get("SLURM_MEM_PER_NODE", "0"))
    if config.tiers:
        plan = config.tiers
        mixed = config.gpus_per_node == 4
        share = 1024 * _host_gib(config, queue, gpu)
        minimum = (
            1024
            * (plan.large_host_gib + 3 * plan.ordinary_host_gib + plan.reserve_host_gib)
            if mixed
            else share
        )
        if node_mib < minimum:
            raise ValueError("insufficient host memory for the frozen tier plan")
        memory = [f"--mem={share}M"]
    elif node_mib > 0:
        # Slurm interprets --mem=0 as all memory, never round a share down to zero.
        share = node_mib // config.gpus_per_node
        if not share:
            raise ValueError("insufficient node memory for GPU steps")
        memory = [f"--mem={share}M"]
    return [
        "srun",
        "--exclusive",
        "--exact",
        "--nodes=1",
        "--ntasks=1",
        "--gpus-per-node=1",
        "--gpus-per-task=1",
        *memory,
        f"--cpus-per-task={cpus}",
        "env",
        f"PYTHONPATH={PACKAGE.parent}",
        "PYTHONNOUSERSITE=1",
        "PYTHONSAFEPATH=1",
        sys.executable,
        "-m",
        "mirage",
        "_gpu",
        str(config.root),
        str(queue),
        str(gpu),
    ]


def launch_node(root: Path) -> None:
    """Run the frozen queue for this array index. Never resample on resubmission."""
    config = read_campaign(root)
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("run and resume require an allocated Slurm node")
    node = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    if not 0 <= node < config.nodes:
        raise ValueError("array index outside manifest")
    cpus = config.gpus_per_node * (
        config.workers_per_gpu * config.threads_per_worker + 1
    )
    if config.tiers and config.gpus_per_node == 4:
        cpus = max(cpus, 40)
    if (
        int(os.getenv("SLURM_CPUS_ON_NODE", "0")) < cpus
        or int(os.getenv("SLURM_GPUS_ON_NODE", "0")) < config.gpus_per_node
    ):
        raise ValueError("Slurm resources below frozen allocation")
    campaign = file_sha(config.root / "campaign.json")
    jobs = deque()
    assisted = bool(_eligible(config))
    for item, n in manifest_rows(root):
        if n != node:
            continue
        if not _complete(root / "items" / item.item_id(), item, campaign):
            jobs.append(item.item_id())
        elif assisted and config.tiers and config.tiers.kind(item.api) == "ordinary":
            _released(root, item.item_id(), campaign)
    if not jobs:
        return
    verify_sources(json.loads(p.read_bytes()) for p in config.environments.values())
    _signals()
    with submission(root, campaign, node) as stats:
        _run_steps(config, jobs, stats)
        stats["outcome"] = "stopped" if _STOP.is_set() else "finished"


def _eligible(config: CampaignConfig) -> frozenset[str]:
    if not config.tiers or config.gpus_per_node != 4:
        return frozenset()
    if config.pilot_evidence:
        proof = json.loads(config.pilot_evidence.read_bytes()).get("assistance")
        return frozenset(proof["eligible"]) if proof else frozenset()
    if (
        config.pilot
        and json.loads((config.root / "campaign.json").read_bytes())["stage"]
        == "pressure"
    ):
        return config.tiers.assistance_candidates
    return frozenset()


def _released(root: Path, name: str, campaign: str) -> None:
    # The supervisor has already checked the full journal. Verify its seal
    # and both leases without scanning every observation a second time.
    folder = root / "items" / name
    try:
        with (
            (folder / ".supervision").open("r+b") as supervisor,
            (folder / ".lease").open("r+b") as writer,
        ):
            for lease in (supervisor, writer):
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            done = json.loads((folder / "DONE").read_bytes())
            path = folder / "item.json"
            summary = json.loads(path.read_bytes())
            if (
                not done.get("commit")
                or file_sha(path) != done.get("summary")
                or summary.get("campaign") != campaign
                or summary.get("item") != name
                or summary.get("status") not in ("completed", "unsupported")
                or summary.get("counts", {}).get("infra_errors")
            ):
                raise RuntimeError("invalid ordinary completion before assistance")
    except (OSError, ValueError) as exc:
        raise RuntimeError("ordinary step has not released its committed work") from exc


def _run_steps(config: CampaignConfig, jobs: deque[str], stats: dict[str, Any]) -> None:
    def reserve() -> bool:
        if config.tiers:
            free = shutil.disk_usage(config.root).free
            if not enough_space(config, free):
                stats["low_space_bytes"] = free
                _STOP.set()
                return False
        return True

    if not reserve():
        return
    large = deque()
    if config.tiers:
        large = deque(
            i for i in jobs if config.tiers.kind(Item.parse(i).api) == "large"
        )
        jobs = deque(
            i for i in jobs if config.tiers.kind(Item.parse(i).api) == "ordinary"
        )
    eligible = _eligible(config) if large else frozenset()
    ordinary = tuple(jobs) if eligible else ()
    handoff: dict[str, Any] | None = None
    launch = time.monotonic()
    released = None
    with tempfile.TemporaryDirectory(
        dir=os.getenv("SLURM_TMPDIR"), prefix="mirage-queue-"
    ) as tmp:
        queue = Path(tmp)
        if large:
            atomic_write(queue / "LARGE", b"1")
        if eligible:
            atomic_json(queue / "TRACK", sorted(eligible))

        def stopping() -> bool:
            if (queue / "STOP").exists():
                _STOP.set()
            return _STOP.is_set()

        steps = []
        try:
            for gpu in range(config.gpus_per_node):
                steps.append(
                    subprocess.Popen(
                        srun_command(config, queue, gpu), start_new_session=True
                    )
                )
            signaled = False
            while any(p.poll() is None for p in steps):
                if any(p.poll() not in (None, 0) for p in steps):
                    raise RuntimeError("GPU step failed")
                if stopping() and not signaled:
                    signaled = True
                    # The srun client and a container wrapper are not the worker.
                    # Use the shared per-node queue to signal all of its slot owners.
                    atomic_write(queue / "STOP", b"stop")
                if (
                    eligible
                    and not jobs
                    and large
                    and handoff is None
                    and not _STOP.is_set()
                    and steps[0].poll() is None
                    and all(p.poll() == 0 for p in steps[1:4])
                    and (queue / "gpu-0.json").exists()
                    and reserve()
                ):
                    # Exit of all ordinary srun clients releases their host
                    # allocations. Never reuse an existing step's 160 GiB.
                    token = file_sha(config.root / "campaign.json")
                    for name in ordinary:
                        if stopping():
                            break
                        _released(config.root, name, token)
                    if stopping():
                        continue
                    initial = [
                        json.loads((queue / f"gpu-{i}.json").read_bytes())
                        for i in range(4)
                    ]
                    if any(
                        len({d[k] for d in initial}) != 4 for k in ("step", "gpu_uuid")
                    ):
                        raise RuntimeError("non-exclusive initial GPU steps")
                    if (
                        not _STOP.is_set()
                        and reserve()
                        and any(
                            Item.parse(i).api in eligible
                            and not (config.root / "items" / i).exists()
                            for i in large
                        )
                    ):
                        handoff = {
                            "initial": initial,
                            "drained": time.time(),
                            "items": [],
                        }
                        stats["assistance"] = handoff
                        atomic_json(queue / "ASSIST", handoff)
                        steps.append(
                            subprocess.Popen(
                                srun_command(config, queue, 4), start_new_session=True
                            )
                        )
                    else:
                        eligible = frozenset()
                requests = sorted(queue.glob("*.ready"))
                checked = False
                for request in requests:
                    exclusive = request.name.endswith(".large.ready")
                    helper = (
                        request.name == "0004-0000.large.ready" and handoff is not None
                    )
                    if (
                        exclusive
                        and not helper
                        and request.name != "0000-0000.large.ready"
                    ):
                        raise ValueError("unexpected large GPU request")
                    pending = large if exclusive else jobs
                    if (
                        helper
                        and pending
                        and not _STOP.is_set()
                        and (
                            Item.parse(pending[0]).api not in eligible
                            or (config.root / "items" / pending[0]).exists()
                        )
                    ):
                        # Leave this request ready for the next head. A
                        # previously opened history belongs to the main step.
                        continue
                    if pending and not checked and not stopping():
                        checked = reserve()
                    name = pending.popleft() if pending and not stopping() else ""
                    if name and helper and handoff is not None:
                        handoff["items"].append({"item": name, "at": time.time()})
                    request.unlink()
                    if name and stats["launcher_seconds"] is None:
                        stats["launcher_seconds"] = time.monotonic() - launch
                    elif not name:
                        released = time.monotonic()
                    atomic_write(request.with_suffix(".task"), name.encode())
                time.sleep(0.05)
            if handoff is not None and (queue / "gpu-4.json").exists():
                handoff["device"] = json.loads((queue / "gpu-4.json").read_bytes())
            if (queue / "transition.json").exists():
                stats["transition"] = json.loads(
                    (queue / "transition.json").read_bytes()
                )
            if any(p.wait() for p in steps):
                raise RuntimeError("GPU step terminated abnormally")
            if (queue / "FAILED").exists():
                stats["failure"] = json.loads((queue / "FAILED").read_bytes())
                raise RuntimeError("assisted submission drained after a worker failure")
        finally:
            for step in steps:
                if step.poll() is None:
                    _stop_process(step)
    if config.tiers and (jobs or large) and not _STOP.is_set():
        raise RuntimeError("GPU steps exited with undispatched work")
    if released is not None and not jobs and not _STOP.is_set():
        stats["shutdown_seconds"] = time.monotonic() - released
