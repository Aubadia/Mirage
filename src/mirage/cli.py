"""User-facing preparation, launch and analysis. No implicit experiment execution."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mirage.centaur import DEFAULT_INPUTS
from mirage.cluster.campaign import (
    EXCLUSIONS,
    PHASES,
    PILOT_STAGES,
    VERSIONS,
    CampaignConfig,
    Item,
    build_manifest,
    freeze_campaign,
    manifest_rows,
    measured_settings,
    read_campaign,
)
from mirage.contracts import canonical
from mirage.mutation.policy import SearchPolicy
from mirage.storage.journal import FileJournal, atomic_json, file_sha


class _Parser(argparse.ArgumentParser):
    """Require complete option names on the command and every subcommand."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, allow_abbrev=False, **kwargs)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="mirage",
        description="Test tensor representation invariance within a PyTorch build.",
    )
    parser.add_argument("--_isolated", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command")
    init = commands.add_parser(
        "init", help="write editable campaign and search-policy templates"
    )
    init.add_argument("directory", type=Path)
    init.add_argument(
        "--apis", type=Path, help="source API list, defaults to a single matmul example"
    )
    init.add_argument(
        "--output-root", type=Path, help="campaign storage, defaults to DIRECTORY/runs"
    )
    for name, description in (
        ("prepare", "freeze Centaur inputs without calling the target"),
        ("preflight", "verify a pinned environment on one allocated GPU"),
    ):
        p = commands.add_parser(name, help=description)
        p.add_argument("--centaur-root", type=Path, required=True)
        p.add_argument("--apis", type=Path)
        p.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            p.add_argument(
                "--inputs",
                type=Path,
                help="directory of trusted Centaur recorded-seed inputs",
            )
        else:
            p.add_argument("--gpu-memory-gib", type=float, default=16.0)
        p.add_argument(
            "--library-root",
            action="append",
            default=[],
            help="additional read-only library tree in workers",
        )
        p.add_argument(
            "--isolation-prefix",
            type=Path,
            help="JSON argv array for a site-managed sandbox launcher",
        )
    for name, description in (
        ("pilot", "freeze a pilot sample without launching it"),
        ("manifest", "freeze the supplied campaign without launching it"),
    ):
        p = commands.add_parser(name, help=description)
        p.add_argument("config", type=Path)
        p.add_argument("--name", help="new campaign name")
        p.add_argument(
            "--evidence", type=Path, help="apply settings from a measured pilot report"
        )
        p.add_argument("--nodes", type=int)
        p.add_argument("--gpus-per-node", type=int)
        if name == "pilot":
            p.add_argument("--workers-per-gpu", type=int)
            p.add_argument(
                "--stage",
                choices=PILOT_STAGES,
                default="node",
                help="sample and allocation to freeze (default: node)",
            )
        else:
            p.add_argument(
                "--formal",
                action="store_true",
                help="require accepted pilot evidence, include every source record",
            )
            p.add_argument(
                "--check-only",
                action="store_true",
                help="check the inputs and count items without writing",
            )
    evidence = commands.add_parser(
        "pilot-report",
        help="compare real pilot measurements and resolve scheduling evidence",
    )
    evidence.add_argument("--sweep", nargs="+", type=Path, required=True)
    evidence.add_argument("--node", type=Path)
    evidence.add_argument("--capacity", type=Path)
    evidence.add_argument("--capacity-replays", type=Path)
    evidence.add_argument(
        "--pressure",
        type=Path,
        help="completed one-node assistance pressure diagnostic",
    )
    evidence.add_argument(
        "--reference-sources",
        type=Path,
        help="original pilot's verified mirage package directory",
    )
    evidence.add_argument(
        "--pressure-sources",
        type=Path,
        help="verified package from the pressure run, paired with --current-config",
    )
    evidence.add_argument(
        "--current-config",
        type=Path,
        help="new preflight settings for a reporting-only change after pressure",
    )
    evidence.add_argument("--functional", type=Path)
    evidence.add_argument("--recovery", type=Path)
    evidence.add_argument(
        "--storage", type=Path, help="verified full-input storage diagnostic history"
    )
    evidence.add_argument(
        "--available-cpus", type=int, help="CPUs per GPU available for the sweep"
    )
    evidence.add_argument("--four", type=Path)
    evidence.add_argument("--output", type=Path, required=True)
    evidence.add_argument("--headroom-gib", type=float, required=True)
    for name, description in (
        ("run", "launch a frozen node queue in Slurm"),
        ("resume", "resume a frozen node queue in Slurm"),
        ("status", "inspect completion markers without launching work"),
        ("analyze", "aggregate durable records and compute RQ projections"),
        ("replay", "reproduce a selected observation in its exact worker environment"),
        ("_worker", "internal isolated item process"),
        ("_gpu", "internal GPU step"),
    ):
        p = commands.add_parser(name, help=description)
        p.add_argument("root", type=Path)
        if name == "_worker":
            p.add_argument("item")
        elif name == "_gpu":
            p.add_argument("queue", type=Path)
            p.add_argument("gpu", type=int)
        elif name == "analyze":
            p.add_argument("--confirmations", type=Path)
            p.add_argument("--output", type=Path)
        elif name == "replay":
            p.add_argument("--item", required=True)
            p.add_argument("--case-id", required=True)
            p.add_argument("--output", type=Path, required=True)
    return parser


def _init(folder: Path, output_root: Path | None, api_list: Path | None = None) -> None:
    from mirage.centaur.corpus import read_apis

    names = read_apis(api_list) if api_list else ["torch.matmul"]
    if not names:
        raise ValueError("empty API list")
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / n for n in ("campaign.json", "search_policy.json", "apis.txt")]
    if any(p.exists() for p in paths):
        raise FileExistsError("refusing to overwrite an existing template")
    settings = CampaignConfig(
        "pilot-w1",
        Path("apis.txt"),
        EXCLUSIONS,
        Path("corpus/index.json"),
        Path("search_policy.json"),
        {v: Path("environments") / f"{v}.json" for v in VERSIONS},
        1,
        1,
        1,
        16,
        5,
        60,
        {p: 600 for p in PHASES},
        "B1",
        (output_root or folder / "runs").resolve(),
        pilot=True,
        max_cases_per_api=20,
    )
    for path, data in zip(
        paths[:2], (settings.as_dict(), asdict(SearchPolicy())), strict=True
    ):
        path.write_text(json.dumps(data, indent=2) + "\n")
    paths[2].write_text("\n".join(names) + "\n")


def _show(result: Any, output: Path | None = None) -> None:
    if output:
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output, result)
        print(output)
    else:
        print(canonical(result))


def _configured(args: argparse.Namespace) -> CampaignConfig:
    """Apply explicit stage settings and measured resources before validation."""
    data = json.loads(args.config.read_bytes())
    if args.command == "pilot":
        data["nodes"] = 4 if args.stage in ("four", "recovery") else 1
        if args.stage in ("capacity", "functional", "sweep"):
            data["gpus_per_node"] = 1
        if args.stage in ("capacity", "functional"):
            data["workers_per_gpu"] = 1
    elif args.formal:
        data.update(pilot=False, max_cases_per_api=None)
    if args.evidence:
        data["pilot_evidence"] = str(args.evidence.resolve())
        report = json.loads(args.evidence.read_bytes())
        data.update(measured_settings(report))
    if args.command == "pilot" and args.stage == "storage":
        # The failed node model describes four GPUs and a capped sample.
        data.update(gpus_per_node=1, max_cases_per_api=None)
    for field in ("name", "nodes", "gpus_per_node", "workers_per_gpu"):
        if (value := getattr(args, field, None)) is not None:
            data[field] = value
    return CampaignConfig.resolve(data, args.config.parent)


def dispatch(argv: list[str]) -> int:
    """No arguments print usage. Only run/resume dispatch a manifest."""
    parser = _parser()
    args = parser.parse_args(argv)
    command = args.command
    if not command:
        parser.print_help()
        return 0
    try:
        if command in ("prepare", "preflight", "replay"):
            if not args._isolated:
                from mirage.cluster.sandbox import auxiliary

                auxiliary(args)
                return 0
            from mirage.cluster.worker import _limits

            _limits()
        if command == "init":
            _init(args.directory, args.output_root, args.apis)
            print(args.directory / "campaign.json")
        elif command == "preflight":
            from mirage.cluster.environment import preflight

            prefix = (
                tuple(json.loads(args.isolation_prefix.read_text()))
                if args.isolation_prefix
                else ()
            )
            preflight(
                args.centaur_root.resolve(),
                args.output.resolve(),
                api_list=args.apis,
                library_roots=tuple(args.library_root),
                isolation_prefix=prefix,
                checkout_verified=True,
                gpu_memory_gib=args.gpu_memory_gib,
            )
        elif command == "prepare":
            from mirage.centaur.corpus import freeze_corpus, read_apis

            root = args.centaur_root.resolve()
            os.environ["MIRAGE_CENTAUR_ROOT"] = str(root)
            freeze_corpus(
                read_apis(args.apis or root / "torch_apis.txt", EXCLUSIONS),
                args.inputs or root / DEFAULT_INPUTS,
                args.output.resolve(),
            )
        elif command in ("pilot", "manifest"):
            config = _configured(args)
            if command == "manifest" and args.check_only:
                _show({"items": len(build_manifest(config)), "nodes": config.nodes})
            else:
                root = freeze_campaign(config, stage=getattr(args, "stage", None))
                _show(
                    {
                        "root": str(root),
                        "items": sum(1 for _ in manifest_rows(root)),
                        "nodes": config.nodes,
                    }
                )
        elif command == "pilot-report":
            from mirage.cluster.pilot import pilot_report

            _show(
                pilot_report(
                    args.sweep,
                    args.node,
                    args.four,
                    args.headroom_gib,
                    functional=args.functional,
                    capacity=args.capacity,
                    capacity_replays=args.capacity_replays,
                    recovery=args.recovery,
                    storage=args.storage,
                    pressure=args.pressure,
                    reference_sources=args.reference_sources,
                    pressure_sources=args.pressure_sources,
                    current_config=args.current_config,
                    available_cpus=args.available_cpus,
                ),
                args.output,
            )
        elif command in ("run", "resume"):
            from mirage.cluster.scheduler import launch_node

            launch_node(args.root.resolve())
        elif command == "_gpu":
            from mirage.cluster.scheduler import gpu_step

            gpu_step(args.root.resolve(), args.queue, args.gpu)
        elif command == "_worker":
            from mirage.cluster.worker import worker

            return worker(args.root.resolve(), Item.parse(args.item))
        elif command == "status":
            config = read_campaign(args.root)
            binding = file_sha(config.root / "campaign.json")
            counts: dict[str, int] = {}
            for item, _ in manifest_rows(config.root):
                directory = config.root / "items" / item.item_id()
                with FileJournal(directory, "status", readonly=True) as journal:
                    journal.verify_binding(item.item_id(), binding)
                    status = (
                        json.loads((directory / "item.json").read_bytes())["status"]
                        if journal.finalized()
                        else "unfinished"
                    )
                counts[status] = counts.get(status, 0) + 1
            _show(counts)
        elif command == "analyze":
            from mirage.analysis import analyze

            _show(analyze(args.root.resolve(), args.confirmations), args.output)
        elif command == "replay":
            from mirage.centaur.replay import replay

            atomic_json(
                args.output,
                replay(args.root.resolve(), Item.parse(args.item), args.case_id),
            )
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    return 0
