"""Least-privilege Linux sandbox shared by workers and separately requested tools."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from mirage.centaur import DEFAULT_INPUTS
from mirage.cluster.campaign import Item, read_campaign
from mirage.cluster.provenance import PACKAGE
from mirage.storage.journal import sync_dir

CENTAUR_FILES = (
    "utils",
    "generator",
    "eval",
    "signatures.json",
    "torch_apis.txt",
    "requirements.txt",
    "map_tf_api_to_raw_ops.csv",
)


def invocation(
    env: dict[str, Any],
    work: Path,
    args: list[str],
    *,
    threads: int = 1,
    root: Path | None = None,
    directory: Path | None = None,
    item: Item | None = None,
    reads: tuple[Path, ...] = (),
    gpu: bool = True,
    inputs: Path | None = None,
    apis: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Mount runtime files read-only and allow writes only to scratch and the owned item."""
    code = PACKAGE.parent
    python = Path(env["python"])
    centaur = Path(env["centaur_root"])
    keep = (
        "PATH",
        "LANG",
        "LC_ALL",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "LD_LIBRARY_PATH",
        "SLURM_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_STEP_ID",
        "SLURM_CPUS_PER_TASK",
    )
    clean = {k: os.environ[k] for k in keep if k in os.environ}
    clean.update(
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(code),
        MIRAGE_CENTAUR_ROOT=str(centaur),
        HOME=str(work),
        TMPDIR=str(work),
        TF_FORCE_GPU_ALLOW_GROWTH="true",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        MIRAGE_STOP_FILE=str(work / "STOP"),
        PYTHONUNBUFFERED="1",
    )
    if not gpu:
        clean.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none")
    cmd = [str(python), "-m", "mirage", *args]
    if env.get("isolation_prefix"):
        # Sites can provide an approved container launcher with equivalent mounts.
        prefix = [
            s.format(
                campaign=root,
                item=directory,
                inputs=inputs or "",
                apis=apis or "",
                output=work,
                work=work,
                src=code,
                centaur=centaur,
                python=python,
            )
            for s in env["isolation_prefix"]
        ]
        return [*prefix, *cmd], clean
    bwrap = [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-net",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/dev/shm",
    ]
    readonly = [
        Path(p)
        for p in (
            "/usr",
            "/bin",
            "/lib",
            "/lib64",
            "/sys",
            "/etc/ld.so.cache",
            "/etc/localtime",
            "/etc/alternatives",
            "/etc/OpenCL",
            "/etc/nvidia",
        )
    ]
    readonly.extend(
        (
            code / "mirage",
            python.parent.parent,
            python.resolve().parent.parent,
            *(centaur / name for name in CENTAUR_FILES),
        )
    )
    if root:
        if item is None:
            raise ValueError("an isolated campaign invocation requires one item")
        # read_campaign verifies the exact common metadata. The payloads for
        # other APIs and other workers' journals stay outside this mount set.
        common = (
            "campaign.json",
            "campaign.sha256",
            "apis.txt",
            "manifest.jsonl",
            "environments",
            "corpus/index.json",
            "pilot.json",
            "search_policy.json",
        )
        readonly.extend(root / name for name in common)
        readonly.append(root / "corpus" / item.api)
        if directory is None:
            readonly.append(root / "items" / item.item_id())
    readonly.extend(reads)
    readonly.extend(Path(p) for p in env.get("library_roots", []))
    for path in dict.fromkeys(readonly):
        if path.exists():
            bwrap.extend(("--ro-bind", str(path), str(path)))
    for device in Path("/dev").glob("nvidia*") if gpu else ():
        bwrap.extend(("--dev-bind", str(device), str(device)))
    for path in (directory, work) if directory else (work,):
        bwrap.extend(("--bind", str(path), str(path)))
    return [*bwrap, "--chdir", str(work), "--", *cmd], clean


def auxiliary(args: argparse.Namespace) -> None:
    """Launch preparation, compatibility checks or explicit triage in a fresh process."""
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    root = None
    inputs = None
    item = None
    apis = None
    reads = []
    threads = 1
    argv = ["--_isolated", args.command]
    if args.command == "replay":
        root = args.root.resolve()
        config = read_campaign(root)
        item = Item.parse(args.item)
        env = json.loads(config.environments[item.torch_version].read_bytes())
        threads = config.threads_per_worker
        argv.extend([str(root), "--item", args.item, "--case-id", args.case_id])
    else:
        from mirage.cluster.environment import pinned_checkout

        checkout = args.centaur_root.resolve()
        pinned_checkout(checkout)
        apis = (args.apis or checkout / "torch_apis.txt").resolve()
        argv.extend(["--centaur-root", str(checkout), "--apis", str(apis)])
        reads.append(apis)
        prefix = []
        if args.isolation_prefix:
            file = args.isolation_prefix.resolve()
            prefix = json.loads(file.read_bytes())
            if (
                not isinstance(prefix, list)
                or not prefix
                or not all(isinstance(s, str) for s in prefix)
            ):
                raise ValueError("site launcher must be a nonempty JSON argv array")
            reads.append(file)
            argv.extend(["--isolation-prefix", str(file)])
        roots = [str(Path(p).resolve()) for p in args.library_root]
        for folder in roots:
            argv.extend(["--library-root", folder])
        env = {
            "python": sys.executable,
            "centaur_root": str(checkout),
            "isolation_prefix": prefix,
            "library_roots": roots,
        }
        if args.command == "prepare":
            inputs = (args.inputs or checkout / DEFAULT_INPUTS).resolve()
            reads.append(inputs)
            argv.extend(["--inputs", str(inputs)])
        else:
            argv.extend(["--gpu-memory-gib", str(args.gpu_memory_gib)])
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".mirage-stage-"
    ) as stage:
        work = Path(stage)
        staged = work / "result"
        argv.extend(["--output", str(staged)])
        cmd, clean = invocation(
            env,
            work,
            argv,
            threads=threads,
            root=root,
            item=item,
            reads=tuple(reads),
            gpu=args.command != "prepare",
            inputs=inputs,
            apis=apis,
        )
        proc = subprocess.run(
            cmd, env=clean, cwd=work, stdin=subprocess.DEVNULL, check=False
        )
        # Preserve the failed compatibility gate as evidence. Partial corpus
        # preparations must never look like complete portable inputs.
        if not proc.returncode or args.command == "preflight" and staged.is_file():
            if output.exists():
                raise FileExistsError(output)
            staged.replace(output)
            sync_dir(output.parent)
        if proc.returncode:
            raise RuntimeError(
                f"isolated {args.command} exited with status {proc.returncode}"
            )
    print(output / "index.json" if args.command == "prepare" else output)
