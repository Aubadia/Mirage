"""Explicit triage of a single saved case, outside campaign execution counters."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch

from mirage.centaur.adapter import _co
from mirage.centaur.corpus import frozen_cases
from mirage.centaur.execution import (
    CaseLog,
    case_id,
    materialize,
    original,
    program_identity,
    slots,
    version,
)
from mirage.cluster.campaign import Item, read_campaign
from mirage.cluster.environment import verify_environment
from mirage.contracts import (
    ComparisonRequest,
    DeviceExecutionResult,
    MutationCase,
    RunJournal,
    TestCase,
)
from mirage.mutation.engine import replay_group
from mirage.mutation.policy import SearchPolicy, using_policy
from mirage.mutation.state import replay_signature
from mirage.oracle import RepresentationOracle
from mirage.oracle.comparison import _forward, gradients
from mirage.storage.journal import FileJournal, file_sha
from mirage.storage.wire import pack, sha


def _evidence(r: DeviceExecutionResult) -> bytes:
    return pack(
        (
            r.torch_version,
            r.device,
            r.mode,
            r.reached_api,
            r.rng,
            r.environment,
            r.canonical_slots,
            {k: replay_signature(s) for k, s in r.input_states.items()},
            r.vjp_attempted,
            r.output,
            r.input_grads,
            r.return_code,
            r.exception_message,
        ),
        put=sha,
    )


def replay_case(journal: RunJournal, cid: str, source: TestCase) -> dict[str, Any]:
    """Select replay evidence directly. All writes are to a separate triage result."""
    start = time.monotonic()
    submitted = journal.load(("executions", cid, "case", "start"))
    if not submitted:
        raise ValueError("unknown case ID")
    case = submitted["case"]
    if not isinstance(case, (TestCase, MutationCase)):
        raise TypeError("invalid saved test case")
    if submitted.get("program") != program_identity(case):
        raise ValueError("replay program does not match the pinned Centaur callable")
    if case_id(case) != cid or pack(original(case), put=sha) != pack(source, put=sha):
        raise ValueError("pinned input differs from the recorded source")
    saved = journal.load(("comparisons", cid, "co", "end"))
    observations = saved["observations"] if saved else ()
    if not isinstance(observations, tuple) or not all(
        isinstance(r, DeviceExecutionResult) for r in observations
    ):
        raise ValueError("invalid device observations")
    entry = observations[0].rng.get("entry") if observations else None
    # Compare typed snapshots with content-addressed bytes. Do not retain an
    # entire prior GPU output while allocating fresh native results.
    expected_oracle = pack(saved["oracle"], put=sha) if saved else None
    prior = tuple(map(_evidence, observations))
    del observations, saved
    attempt = None
    if isinstance(case, MutationCase):
        inputs = slots(materialize(source, case.device))
        group = replay_group(inputs, case.variant.replay)
        attempt = case.variant.replay.attempt_index
        case = replace(case, variant=replace(case.variant, replacements=group))
    ro = journal.load(("comparisons", cid, "ro", "end"))
    if ro:
        saved_vector = journal.load(("executions", cid, "gradient", "upstream"))
        vector = cast(ComparisonRequest, ro["request"]).upstream
        if (
            (vector is None) != (saved_vector is None)
            or saved_vector
            and (not vector or pack(vector) != pack(saved_vector["upstream"]))
        ):
            raise ValueError("replay divergence in the saved upstream tensors")
    log = CaseLog(case, None)
    actual = _co(log, entry=entry)
    differences = []
    if expected_oracle is not None:
        if pack(actual.oracle_result, put=sha) != expected_oracle:
            differences.append("Centaur classification or observations")
        if tuple(map(_evidence, actual.executions)) != prior:
            differences.append("device observations")
    outcomes = {}
    if isinstance(case, MutationCase) and ro:
        recorded = cast(ComparisonRequest, ro["request"])
        forward = journal.load(("comparisons", cid, "ro", "forward"))
        if not forward:
            raise ValueError("missing saved reference")
        pair, reference, _ = _forward(log, case, (), actual.executions, forward)
        if recorded.upstream:
            backward, _, _ = gradients(
                log, case, pair, reference, saved_upstream=recorded.upstream
            )
        else:
            backward = replace(recorded.backward, reference=None, mutated=None)
        result = RepresentationOracle().compare(
            ComparisonRequest(
                source.api,
                version(),
                case.device,
                case.variant.primary,
                pair,
                backward,
                recorded.upstream,
            )
        )
        outcomes = {
            "forward": result.forward.status,
            "backward": result.backward.status,
        }
        for mode in outcomes:
            if outcomes[mode] != getattr(ro["verdict"], mode).status:
                differences.append(f"RO {mode} verdict")
        for mode, old, new in (
            ("forward", recorded.forward, pair),
            ("backward", recorded.backward, backward),
        ):
            for attr in ("reference", "mutated"):
                expected, observed = getattr(old, attr), getattr(new, attr)
                if (expected is None) != (observed is None) or (
                    expected and observed and _evidence(expected) != _evidence(observed)
                ):
                    differences.append(f"{mode} {attr} observation")
    if not isinstance(actual.oracle_result, tuple) or not actual.oracle_result:
        raise ValueError("missing replay classification")
    return {
        "case_id": cid,
        "attempt": attempt,
        "status": "diverged"
        if differences
        else "matched"
        if expected_oracle is not None
        else "no_completed_baseline",
        "co": actual.oracle_result[0],
        "ro": outcomes,
        "differences": differences,
        "elapsed": time.monotonic() - start,
    }


def replay(root: Path, item: Item, cid: str) -> dict[str, Any]:
    """Verify runtime, input and campaign fingerprints. Never open the journal for writing."""
    cfg = read_campaign(root).for_api(item.api)
    env = json.loads(cfg.environments[item.torch_version].read_bytes())
    torch.set_num_threads(cfg.threads_per_worker)
    from mirage.cluster.scheduler import check_allocation

    device = verify_environment(env)
    margin = cfg.headroom(item.api)
    if (
        cfg.tiers
        and torch.cuda.mem_get_info()[0] < (cfg.gpu_memory_gib + margin) * 2**30
    ):
        raise ValueError("insufficient GPU memory for replay")
    fraction = check_allocation(
        1,
        cfg.threads_per_worker,
        cfg.threads_per_worker + 1,
        cfg.gpu_memory_gib,
        device["bytes"] / 2**30,
        margin,
    )
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    policy = SearchPolicy.from_mapping(json.loads(cfg.search_policy.read_bytes()))
    with (
        using_policy(policy),
        FileJournal(
            root / "items" / item.item_id(),
            "replay",
            readonly=True,
            restore_device=True,
        ) as journal,
    ):
        journal.verify_binding(item.item_id(), file_sha(root / "campaign.json"))
        identity = journal.load(("executions", "binding"))
        summary = identity.get("summary") if identity else None
        if not isinstance(summary, dict) or summary.get("campaign") != file_sha(
            root / "campaign.json"
        ):
            raise ValueError("incompatible replay checkpoint")
        ids = json.loads((root / "campaign.json").read_bytes())["selected_ids"][
            item.api
        ]
        api, source_id, *_ = json.loads(cid)
        if api != item.api or source_id not in ids:
            raise ValueError("source not selected for item")
        table = json.loads(cfg.corpus_index.read_bytes())["apis"][api]
        i = next(row["index"] for row in table if row["id"] == source_id)
        source = next(frozen_cases(cfg.corpus_index, api, [i]))
        if cfg.tiers and (
            summary.get("tier") != cfg.tiers.kind(api)
            or summary.get("tier_digest") != cfg.tiers.fingerprint()
        ):
            raise ValueError("incompatible resource tier on replay")
        return {
            "campaign": file_sha(root / "campaign.json"),
            "item": item.item_id(),
            **replay_case(journal, cid, source),
        }
