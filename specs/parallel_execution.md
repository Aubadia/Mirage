# Parallel Execution

## Summary

Run the same frozen Centaur corpus on **PyTorch 2.7.1** and **PyTorch 2.15.0** on Nano4. For each API run Centaur and the seven Mirage strategies once per release. Schedule items concurrently. Inside one item, use the sequential [`CentaurAdapter.run` contract](milestone.md#adapter-interface) with a private Engine, strategy and journal. Resume from shared storage after interruption.

The [Milestone](milestone.md) owns test selection within a case, Oracle behavior, replay and RQ1–RQ3. This specification owns campaign preparation, resource selection, scheduling, progress, durable evidence and recovery. Only pilot runs sample the corpus.

## Terms

| Term | Meaning |
| --- | --- |
| Campaign | A frozen configuration, corpus index, two environment records, placement manifest and outputs. Pilot runs have separate identities. |
| Item | One `(torch_version, configuration, api)` with fixed search seed 42 where applicable. The unit of isolation, placement and recovery. |
| Node task | A Slurm array task assigned one node and a fixed queue of items. |
| GPU step | One `srun` step assigned one GPU and its host CPUs. |
| Slot | One of `workers_per_gpu` concurrent item processes supervised within a step. A slot serves one item at a time. |
| Case | An original input or one eligible mutation. A case may involve several device executions, comparisons and VJP calls. |
| Device execution | One actual device-specific forward attempt under the [Milestone counting rules](milestone.md#evaluation-metrics). An early CPU exit can leave CUDA unattempted. |
| Commit | A durable, uniquely identified record with complete referenced evidence. Progress messages do not establish completion. |

## Configurations

Use the following matrix **separately in each environment**. The configuration name determines the flags. Unused settings have no effect. All Mirage configurations use the same vocabulary, branch policy, limits, original order and Oracle modes.

| Configuration | Strategy | `guided` | `suffix_depth` | Bandit `coverage_guidance` | Observations |
| --- | --- | --- | --- | --- | --- |
| `centaur` | No mutation | — | — | — | CO on originals |
| `mirage-random` | Uniform Random | False | — | — | CO and RO |
| `mirage-greedy` | Greedy PAIRWISE | True | — | — | CO and RO |
| `mirage-bandit-1` | Bandit | True | 1 | True | CO and RO |
| `mirage-bandit-2` | Bandit | True | 2 capped at path length | True | CO and RO |
| `mirage-bandit-full` | Bandit | True | `full` | True | CO and RO |
| `mirage-wo-coverage` | Bandit | True | `adaptive` | False | CO and RO |
| `mirage` | Bandit | True | `adaptive` | True | CO and RO |

For $A$ included APIs the formal manifest has $2\times8\times A=16A$ items. The baseline runs once per API per build, with no search. `mirage-wo-coverage` disables only the forward-gain tie-breaker. Every Mirage run records actual coverage and both RO verdicts.

Compute **Mirage w/o RO** and **Mirage w/o CO** offline by filtering the corresponding `mirage` item's traces. They have no manifest entries, extra calls, runtime or throughput. Use [per-release, per-API CO budgets](milestone.md#rq1-and-rq2--mutation-and-oracle-configurations) for RQ1. Retain separate source flags for RQ2. Use the seven actual search runs for RQ3. Keep version-specific counts, skips, budgets and confirmed-bug unions separate.

## Requirements

### FR-1 — Campaign configuration

Before launch, freeze the resolved values, including pilot decisions, content checksums and exact environment identities. A change to a frozen setting or input requires a new campaign. A resubmission uses the same manifest. Keep process and submission IDs in execution metadata.

```python
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path as FilePath
from typing import Literal

# TorchVersion, MutationConfig and RunJournal are defined in Milestone FR-1.
ProgressPhase = Literal[
    "materialization",
    "mutation",
    "original_execution",
    "gradient_execution",
    "comparison",
    "checkpoint",
]


@dataclass(frozen=True)
class CampaignConfig:
    """Resolved configuration. File references are frozen with their checksums."""

    name: str
    api_list: FilePath
    excluded_apis: tuple[str, ...]
    corpus_index: FilePath
    search_policy: FilePath
    environments: Mapping[TorchVersion, FilePath]
    nodes: int
    gpus_per_node: int
    workers_per_gpu: int
    gpu_memory_gib: float
    heartbeat_interval_seconds: float
    heartbeat_timeout_seconds: float
    progress_timeout_seconds: Mapping[ProgressPhase, float]
    placement: Literal["B1", "B2"]
    output_root: FilePath
    pilot_evidence: FilePath | None = None
    versions: tuple[TorchVersion, ...] = ("2.7.1", "2.15.0")
    seed: int = 42
    sampling_seed: int = 0
    pilot: bool = False
    max_cases_per_api: int | None = None
    max_length: int = 5
    path_budget: int = 256
    parameter_budget: int = 32
    paths_per_target: int | None = None
    threads_per_worker: int = 1
    max_restarts: int = 10
    tiers: TierPlan | None = None
```

Require both releases, the eight configurations and search seed 42 in a formal campaign. Require distinct environment fingerprints, a path-safe campaign name, a shared output root, positive capacities and timeouts, all six phases, heartbeat interval below its timeout and a nonnegative restart limit. Freeze copies of the mappings. Validate mutation settings under [FR-1 of the Milestone](milestone.md#mutation-interface). Reject a formal case cap or missing pilot evidence before launch. Pilot runs may omit prior evidence and use a limited API list and provisional resource and placement settings. Record these choices in the pilot manifest.

The checksummed `search_policy` freezes the transformation vocabulary, ordered candidate rules, deterministic fills and [Registry alias search](transformation_registry.md#joint-reconstruction-fr-1-fr-4-fr-5) storage and work limits. Apply one policy to all searches. Validate the policy and its digest at startup and on recovery. An unavailable operation in one build must be recorded explicitly.

### FR-2 — Manifest and placement

```python
@dataclass(frozen=True)
class Item:
    """The campaign supplies the fixed seed and exact build for this release."""

    torch_version: TorchVersion
    configuration: str
    api: str

    def item_id(self) -> str:
        """Return '<torch_version>/<configuration>/<api>' using validated components."""
        ...


def build_manifest(config: CampaignConfig) -> list[tuple[Item, int]]:
    """Assign each included item once to a zero-based node by frozen LPT order.

    Raise ValueError for duplicate APIs, unsafe names, invalid settings or
    mismatched corpus, environment or scheduling evidence. Missing files raise
    FileNotFoundError. Return the ordered manifest without launching processes.
    """
    ...
```

Resolve the target list and exclusions once for both releases. Default exclusions for APIs that change global settings are `torch.manual_seed`, `torch.set_default_device`, `torch.set_default_dtype`, `torch.set_default_tensor_type`, `torch.set_flush_denormal`, `torch.set_grad_enabled` and `torch.set_num_threads`. Ignore exclusions absent from the list. Reject duplicate names and path separators. Record API availability separately for each release. Keep an unavailable API's item with an explicit unsupported outcome and zero calls. Never silently shrink the other release's corpus or label an unavailable API as a pass.

Use the [pilot cost model](#placement-and-wall-time) to sort by decreasing estimated work. Break ties by `item_id()`. In that order assign each item to the node with the least accumulated estimated work, breaking ties by node index. Save each weight, node index and position in its queue. This is longest processing time first (LPT). Preserve each queue across submissions. Slots may finish in different orders. Analysis uses the recorded order within each item.

### FR-3 — Case sampling

Prepare the common corpus once with the pinned, unmodified Centaur input generator. For every API, read each original record in stable signature and source order. Preserve its corpus ID, original index, signature variant, abstract data and original concretization seed when provided. Follow [Centaur's recorded-seed replay](https://github.com/ncsu-swat/centaur/blob/2d72c5bc7b095d456c606210f4d2156e40a0799f/eval/oracle.py#L361-L371). If starting from abstract inputs, record the generation settings and concrete choices. Never replace a source seed with the search seed.

Freeze portable concrete inputs **before** device-specific `get_input()`. Preserve nested structure, dtypes, shapes, exact value bytes and required sharing information. Hash the serialized data and metadata. Save the preparation environment and per-case checksums with the corpus index. Verify checksums on load and materialized logical inputs and relationships at the API boundary. An input artifact mismatch invalidates the run. Version-specific unsupported cases remain visible. All items and restarts read the same artifacts.

```python
def select_cases(api: str, corpus_size: int, config: CampaignConfig) -> list[int]:
    """Return distinct source indices in increasing order, possibly empty.

    Return all indices for a formal run or an uncapped pilot. For a capped
    pilot rank i by SHA-256 of [sampling_seed, api, i], breaking ties by i.
    Keep the lowest min(corpus_size, max_cases_per_api) ranks, then sort by i.
    Raise ValueError for negative size, a nonpositive cap or a formal cap.
    """
    ...
```

Use [D2](#d2--hash-ordering) for encoding. Save the selected IDs once per API. All pilot configurations, versions and worker counts use identical samples when compared. A change of sampling seed can yield the same subset. In formal runs include **every** source record, including records that later prove inapplicable.

### FR-4 — Node launcher and slots

Each node task reads its frozen queue and starts one GPU step per assigned GPU. Each step requests one task, one GPU and `workers_per_gpu × threads_per_worker + 1` CPUs. Check the allocation against the manifest. Reject a step if total allocator limits plus the measured headroom exceed device capacity. Respect [Slurm GPU visibility](https://slurm.schedmd.com/gres.html) and verify that each item process sees its assigned device as `cuda:0`. Record the physical GPU UUID separately.

Each step supervises `workers_per_gpu` slots. A free slot claims the next unfinished item in the node queue and starts a new process in its pinned environment. Resolve simultaneous requests by GPU and slot index. Set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before importing numerical libraries. Set `torch.set_num_threads(threads_per_worker)` at startup. Check the runtime build against the manifest before loading any checkpoint.

Use an atomic claim on shared storage per item, including the owning Slurm job, node task and attempt identity. A node-local queue is a cache. Permit one active writer and reject stale owners on publication. Reclaim a stale claim only after establishing that the former owner has stopped. Release the claim after durable completion or a clean stop. Repeated or overlapping submissions must never publish competing histories.

### FR-5 — Item execution

The item process calls [`CentaurAdapter.run`](milestone.md#adapter-interface) once for the selected ordered corpus or its resumption. Pass the campaign journal and the appropriate flags. `run` owns the original, CPU mutations, CUDA mutations, reference selection and both RO modes. Respect Centaur's early exits. Use a fresh Engine per item with no cross-item learning. Only a compatible restart restores its state. The [Path Explorer](path_explorer.md) still uses distinct transformations within a path. Each path can return multiple groups. Test every eligible new key, with no variant count cap.

- Record all reached operations, including attempts on the device opposite to the injected mutation. Track test cases, device executions, CO evaluations, RO forward and backward evaluations and VJP calls separately. Record the role of each call so RQ1 can isolate Centaur's own branches. Reused observations reference an existing execution ID.
- Apply [D2](#d2--hash-ordering) without changing corpus values or search history. Match reference and mutant RNG and settings within each pair. Preserve the actual states seen at target entry and restore hooks and RNG on exit.
- Synchronize CUDA work in the responsible process before marking that phase successful. Include mutation, original and gradient execution as applicable. Record the last evidenced phase, target reachability and any delayed error. An error at synchronization does not prove which kernel failed.
- Classify a known CPU or GPU out-of-memory failure as `infra_error`, retaining the raw exception and any Centaur result. Isolate fatal CUDA errors in a fresh process before continuing. Consult [FR-6](#fr-6--crash-recovery) for incomplete work.

The configured GPU memory fraction is `gpu_memory_gib × 2**30 / visible_device_bytes`. Apply it using `torch.cuda.set_per_process_memory_fraction`. This limits the PyTorch caching allocator ([2.7.1](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/cuda/memory.py#L165-L187), [2.15.0](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.set_per_process_memory_fraction.html)). It reserves no exclusive capacity. Check aggregate peaks including contexts and non-allocator use, leaving measured headroom.

### FR-6 — Crash recovery

**Two independent monitors.** A heartbeat reports process liveness. A separate progress clock measures time since the last meaningful event in the current phase. Only a real advance resets that clock. For a nested checkpoint, account for storage time separately and resume the preceding work clock. A timer tick, polling the same operation or starting another write of unchanged data cannot keep stalled work alive.

| Phase | Examples of progress |
| --- | --- |
| `materialization` | Verified a case, materialized a device group |
| `mutation` | Advanced a backward branch or alias search, saved a candidate, committed a path or primary |
| `original_execution` | Entered a device branch, reached the API, captured its output or terminal exception |
| `gradient_execution` | Completed a forward, persisted cotangents, finished a VJP |
| `comparison` | Finished a comparison or recorded a reasoned skip |
| `checkpoint` | Durably wrote an artifact or published a commit |

A missed heartbeat deadline **or** an expired phase deadline triggers `timeout`, even when the other monitor is healthy. Record the triggering clock and last operation. Stop the process group before recovery. A fatal signal or unexpected worker exit requires the supervisor to inspect the journal. Treat a controlled Slurm stop as a scheduling event.

**Durability.** Use the shared [item directory](#d5--files) and the Milestone `RunJournal`. Before entering a potentially fatal operation, persist its identity, replay inputs and a start record. A start records intent. Charge a device or VJP call only with evidence of entry. Record phase and branch transitions separately. Use the following commit points.

| Boundary | Evidence to commit | Recovery action |
| --- | --- | --- |
| In-progress primary | Issued paths, their immutable decisions, attempts and [validated groups](transformation_registry.md#fr-1--execute-path) before backtracking | Resolve an interrupted path once using surviving evidence. Preserve validated candidates. Charge the path and omit its posterior update. |
| Completed primary with a healthy strategy | Entire `MutationResult`, first-seen groups, replay descriptors, duplicate links, coverage, guidance and matching exported strategy state | Restore the completed search and enumerate its remaining groups directly, including when zero variants survived. |
| Strategy feedback error | Retained groups, report and `strategy_error` without a strategy snapshot | Drain eligible saved groups, mark the remaining search incomplete and finalize as `integration_error`. Never resume learning. |
| Device execution | Actual inputs, outputs, status, cost and role for a completed or interrupted device attempt | Load the frozen observation, including the original reference. Never issue that call again. |
| VJP or Oracle decision | Each VJP outcome, the CO return and the pair of RO decisions have separate commit points | Keep the original forward pair through gradient work. Use [Milestone comparison timing](milestone.md#observation-and-comparison-interface) to commit the two RO decisions together once both modes resolve. |
| Test case | Final references to all applicable execution, skip and comparison records | Advance the case cursor. A case is complete only after its required evidence is durable. |

Full search snapshots occur at **primary boundaries**. While a primary is open, journal the evidence above without serializing the full tracker after every path. Restore the last completed primary's strategy snapshot or start empty. Within the unfinished primary reconstruct tracker sets, ordering state and learning from its committed events in order, using each observation once. Do not add another report to the recorded history. Recompute only unfinished bookkeeping and proceed with unseen paths. If evidence is insufficient for a consistent continuation, record the unobserved tail as incomplete. Never fabricate a posterior, drop surviving groups or redispatch the failed operation.

**No automatic retry.** When an operation has a durable start and no terminal record, inspect any surviving commits, then close the interrupted operation exactly once as `crash`, `timeout`, `infra_error` or a documented external interruption. Record unknown reachability or costs as unknown. If the original is missing, preserve independent comparisons and skip those requiring absent observations. A lost autograd graph cannot be recovered by rerunning the target. A completed forward observation survives a backward crash. Finalize unissued RO comparisons from the saved observations and terminal skip reasons. An interrupted comparison itself has no inferred verdict. Continue with the next eligible work in a fresh process. Reproduction is a separate triage activity outside campaign costs.

The supervisor records its own evidence separately from Centaur's return. A signal following a branch-start event does not authorize inventing a `cpu_crash` or `gpu_crash` verdict. A storage failure can interrupt a checkpoint after the test completed. Verify the committed artifact set before classifying the outstanding operation. If the missing evidence prevents safe recovery, mark the item incomplete.

Allow up to `max_restarts` replacement processes for unexpected worker failures. When the next restart would exceed this count, mark the item `poisoned` with the last durable records and remaining work. At a Slurm time warning stop claiming items, drain to a safe commit boundary if possible and release ownership. An unfinished item has no `DONE` marker. Subsequent submissions resume the same shared history on any compatible node. Planned resubmissions do not consume the crash restart budget.

### FR-7 — Outputs and resumption

Publish [typed records](#d4--records) and immutable artifacts under the shared campaign root. Acknowledging an execution or checkpoint requires durable artifact writes followed by an atomic commit of the record and its references. Identical commit IDs are idempotent. Conflicting contents are an integration error. Progress, a partial JSONL line or an unreferenced file is insufficient for recovery.

Before resuming, verify the campaign, corpus, item, seed, parameter policy, build and environment fingerprints. Restore only the verified committed prefix. Never load another configuration's or release's snapshot. A final `DONE` marker is published atomically after all referenced files and `item.json` are validated. Skip already finalized items. Distinguish `completed`, `unsupported`, `poisoned` and `integration_error` in the final status. A terminal marker identifies a finalized history, including any diagnosed missing work. Disclose incomplete records and exclusions in analysis.

## Invariants

- **INV-1 — Item determinism.** Given the same initial inputs, build, configuration and committed observations, search choices and logical order are reproducible. Record timing, resource failures and nondeterminism separately. Check equivalence in the pilot.
- **INV-2 — Isolation.** No worker state, learning, mutable input, RNG stream or journal is shared between items. The frozen corpus is read-only.
- **INV-3 — Shared cases.** Both releases and all configurations receive identical selected IDs, checksums and order, including IDs later reported unsupported.
- **INV-4 — Sequential equivalence.** Without interruptions each item has the same search and observation semantics as sequential `CentaurAdapter.run` in its own environment.
- **INV-5 — Crash recovery.** Each logical operation has at most one terminal commit. Preserve committed evidence, count only actual work and never retry a crashed test automatically. Interrupted searches may change subsequent learning.
- **INV-6 — Infrastructure failures.** Infrastructure errors, unsupported cases, timeouts, interruptions and poisoned items never count as confirmed bugs. Reproduce and review target failures separately.
- **INV-7 — Fixed resources.** Freeze the same slot count, CPU threads, memory policy, hardware class and timeout policy for both releases and every formal configuration of an API. With the approved tier plan apply the same classification rule to the complete population. Placement and resource class never enter a research seed.

## Design

### D1 — Process layout

FR-2 and FR-4 use one node task per queue. Launchers and supervisors never import PyTorch. They select a worker environment by item, so even consecutive items in one slot can use different releases.

```text
Slurm array
  node task i                         reads manifest queue i
    GPU step 0                        owns one visible GPU
      slot 0 → one fresh process      one item, sequential Adapter
      ...
      slot W-1 → one fresh process
    ...
    GPU step G-1                      owns a different GPU
```

With 24 nodes, 8 GPUs per node and $W=4$, at most 768 items run concurrently across **both** releases combined. Actual concurrency depends on allocation, available work and the [pilot](#pilot).

### D2 — Hash ordering

FR-3 and FR-5 use SHA-256 over UTF-8 JSON with `separators=(",", ":")` and `ensure_ascii=True`. Encode ordered paths and tensor slots as arrays of stable scalar values. Treat digests as unsigned big-endian integers. Never use Python's process-local `hash()`.

| Purpose | Digest input | Use |
| --- | --- | --- |
| Pilot case selection | `[sampling_seed, api, original_index]` | Rank only, independent of search |
| Search | `[42, api, corpus_id, device, primary]` | Full integer as `primary_seed` under [Explorer D1](path_explorer.md#d1--proposal-and-randomness-fr-0-fr-1) |
| API execution | `["exec-rng", api, corpus_id]` | Same starting state for the original and its mutations |
| Upstream gradient | `["upstream", api, corpus_id, device, primary, path, attempt_index, output_path]` | Dedicated generator, identical saved values for both sides of a pair |

Keep worker position, restart count, release, configuration and reference/mutant role out of these coordinates. Equal seeds do not guarantee equal draws across builds. In a formal run pass 42 to the Mirage strategy once. The recorded source seed drives Centaur concretization. Neither pilot sampling nor execution advances a search RNG.

For execution use the full digest for Python, the first four bytes for a legacy NumPy seed and the first eight for [PyTorch](https://docs.pytorch.org/docs/2.15/generated/torch.manual_seed.html), including the dedicated upstream generator. Snapshot and restore caller states. Set the execution state before each original-mode `oracle_diff()` invocation, preserving Centaur's own state transitions between branches. For extra references and gradient pairs restore matching device-specific entry states. Verify the actual states at the API boundary. If a match is impossible, record a reasoned RO skip. Store the actual upstream tensors for replay.

### D3 — Item loop

FR-5 and FR-6 use the same entry point for a new item and a replacement process. Verify the environment, acquire the committed journal and open the ordered frozen cases. Resolve the [configuration table](#configurations) and shared limits into `MutationConfig`. The Centaur row leaves the Engine unused.

```python
engine = Engine(strategy_seed=config.seed)
adapter = CentaurAdapter(engine, mutation_config)
search = item.configuration != "centaur"
for result in adapter.run(
    item.api,
    mutation=search,
    co=True,
    ro=search,
    cases=frozen_cases,
    journal=journal,
):
    notify_supervisor(case_id(result.case))  # The Adapter has committed the result.
```

The Adapter consumes the original, then CPU and CUDA mutations in [Milestone order](milestone.md#d2--execution-and-replay-fr-1-fr-2). It registers progress and commit points during execution, including events before the first yield. A notification carries only the [case ID](#d4--records). Losing it cannot cause another execution. Rebuild summaries from verified records after the iterator finishes or recovery stops.

### D4 — Records

FR-6 and FR-7 scope each `RunJournal` to a campaign and item. For each event record the logical ID, event type, sequence number, attempt owner, timestamps, elapsed duration and referenced artifact checksums. Encode structured ID components as canonical JSON strings for the journal's tuple keys.

- **Case identity.** Use the source `corpus_id` and kind. An original has no mutation coordinates. A mutation adds injection device, primary, ordered path, validated attempt index and representation key. Two retained groups from one path have different identities. Keep the ordinal as scheduling evidence only.
- **Execution identity.** Extend the case with mode, role, actual device and invocation index. Distinguish each CO device branch, an extra RO reference in original mode, a gradient reference and a gradient mutant. A VJP references its own forward. A reused reference points to the original ID. Charge each observed call once.
- **Comparison identity.** Use the case and `CO`, `RO forward` or `RO backward` with the requested device for RO, even if both observations are absent. Link the execution IDs, original Centaur return or RO status, reasons, effective tolerances and differences. Record an aborted CO call separately. Preserve both RO verdicts.

| File | Committed contents |
| --- | --- |
| `exploration.jsonl` | Primary and path events, seeds, decisions, attempts, branch costs and terminations, observed class sets and update eligibility, new keys, duplicates, coverage and guidance. Include a summary for every explored primary, even with zero variants. |
| `executions.jsonl` | Case submissions and completions, device and VJP starts and outcomes, actual input states, reachability, role, RNG, costs, exceptions and interruption evidence. Preserve exclusions and branches never entered without charging a call. |
| `comparisons.jsonl` | CO invocations and outcomes, RO decisions, requested pairs, replay links and attribution evidence. A skip records its reason. |
| `item.json` | Final status, remaining work, environment and corpus identities, placement, job and process history, physical devices, restart count, time by phase and measured totals. |

The records and their immutable artifacts reconstruct [Milestone results](milestone.md#observation-and-comparison-interface). For Milestone INV-10, persist the ordered path, concrete parameters, replayable group and associated observations, including results from interrupted searches. Keep a partial event as a partial event when no complete `TestResult` exists. Derive metrics from the committed history. A copied pointer, analysis projection or resubmission adds no execution.

### D5 — Files

FR-4, FR-6 and FR-7 use the shared `/work/asciibase64` filesystem visible from login and compute nodes. Keep every file needed to resume on that filesystem.

```text
<output_root>/<name>/
  campaign.json                 settings, exclusions, pilot decision and checksums
  search_policy.json            ordered construction rules and reconstruction limits
  environments/<version>.json   exact worker environment and preflight evidence
  corpus/                       immutable index and concrete inputs or verified links
  manifest.jsonl                item IDs, weights, nodes and queue positions
  items/<version>/<configuration>/<api>/
    claim                       current writer identity and generation
    exploration.jsonl
    executions.jsonl
    comparisons.jsonl
    replay/                     group reconstruction, RNG and upstream tensors
    outputs/                    immutable observations and diagnostics
    checkpoints/                committed positions, state snapshots and artifacts
    item.json
    DONE
```

Verify the shared filesystem's lock, sync and rename behavior on the cluster before use. Publish each commit in order.

1. Stage artifacts under unique temporary names on the destination filesystem. Flush and sync the files.
2. Acquire the same exclusive item lock used for claims. Verify the writer generation. Reject stale writers before modifying shared records. Hold the lock through publication.
3. Rename immutable artifacts into place and sync their directories. Append the event records and sync the affected logs.
4. Atomically publish a commit manifest containing the generation, sequence, previous commit, checksums, snapshot references and committed byte offsets for all three logs. Sync its directory before acknowledging.

On recovery verify the commit chain, ignore or truncate uncommitted tails under the lock and reject corruption inside the committed prefix. Missing `DONE` triggers reconciliation even when only finalization remains. Rebuild `item.json` and publish `DONE` with the final commit and summary checksums. Finalized `poisoned` and `integration_error` items remain incomplete for analysis. Machine-local environment copies, queue hints and heartbeat channels are disposable.

### D6 — Environment

FR-1 and FR-5 require two independently reproducible worker environments. Within each, run the **same unmodified Centaur revision** and the same Mirage code in process. Pin the exact PyTorch build including its CUDA suffix. Keep the two installations and import paths separate.

| Release | Preparation and compatibility checks |
| --- | --- |
| PyTorch 2.7.1 | Start from [Centaur's documented Python 3.12 environment](https://github.com/ncsu-swat/centaur/tree/2d72c5bc7b095d456c606210f4d2156e40a0799f) and [pinned dependencies](https://github.com/ncsu-swat/centaur/blob/2d72c5bc7b095d456c606210f4d2156e40a0799f/requirements.txt). Validate that the worker, Adapter and mutation code run with this stack. |
| PyTorch 2.15.0 | Start from the [Mirage project environment](../pyproject.toml) and resolve Centaur's remaining runtime needs separately. Verify the unchanged Centaur code in this environment. |

The current project requires Python 3.14 or later and pins torch 2.15.0. A normal project install cannot provide the 2.7.1 worker. Prepare and validate a compatible worker installation separately before formal runs. Record Python, NumPy, PyTorch, CUDA runtime, driver, GPU, dependency lock or image digest, code revisions, numerical settings and deviations between stacks. Keep hardware and execution policy matched. Report remaining environment differences alongside any cross-release comparison.

Run the [Milestone compatibility gate](milestone.md#d1--centaur-integration-fr-1-fr-2) on each stack. Exercise CPU and CUDA, both Oracle modes and direct replay. Ensure both builds read identical frozen values. A failed gate blocks formal claims for that build. Never substitute the other environment or compare outputs from different builds as an RO pair.

## Dependencies on other specifications

| Specification | Contract used by the campaign |
| --- | --- |
| [Milestone](milestone.md) | Adapter, Engine snapshots, journal callbacks, observations, RQ projections and counts |
| [Architecture](architecture.md) | Component ownership and shared contracts |
| [Path Explorer](path_explorer.md) | Ordered distinct paths, per-primary seeds and worker-local strategy learning |
| [Transformation Registry](transformation_registry.md) | Multi-result search, per-attempt evidence and group replay |
| [Coverage and Deduplication](coverage_and_deduplication.md) | Per-primary registration, novelty, coverage and cost accounting |

## Validation

### Pilot

Use pilot findings to select resources, deadlines and placement. Freeze the sampling rule, acceptance criteria and hardware before measuring. Discard pilot learning and use separate pilot outputs. Only the frozen input artifacts, measurements and scheduling decisions carry over.

**Sampling.** Profile all included APIs from the common corpus index during preparation. This requires no target API executions. For each API $a$, collect the number of originals $N_a$ and the sum $M_a$ of distinct potential primary tensors across those originals for **one** device. Count repeated references once per object and keep different views distinct. This is a scheduling estimate before device materialization. Preserve per-case counts, tensor list membership, sizes, dtype, rank, aliasing and potential gradient eligibility.

1. Form four API groups. Give first priority to APIs with a tensor list in any input. For the rest use the maximum primary count per record, grouped as zero, one or at least two.
2. Within each group sort by $N_a$ and API name. Split into lower and upper halves with the extra entry in the lower half. Take up to four APIs per half by increasing [D2](#d2--hash-ordering) rank of `[sampling_seed, "pilot-api", api]`, then API name. Fill shortfalls from the remaining APIs by the same rank up to 32 APIs or the available count.
3. Take up to 20 originals per selected API under FR-3. Save the strata, sampled IDs and checksums. With 32 APIs, the main pilot has 512 items and at most 10,240 original case submissions before mutations. Every sampled original follows the full search and Oracle policies.

**Stages.**

| Stage | Work and decision |
| --- | --- |
| Functional check | On one GPU with one slot, exercise each build's compatibility gate, sequential equivalence, failure injection, restart and replay. |
| Concurrency sweep | Use the first sampled API from each nonempty half, filling to eight by the same rank when possible. On one GPU run the same two-release matrix at $W=1,2,4,8$. Use the single-slot results as the control. |
| One node | Run the 32-API sample at the selected $W$. Validate CPU and GPU headroom, timeouts, import and checkpoint costs and the placement model. |
| Four nodes | Repeat the sampled matrix with the selected placement. Compare predicted and actual completion times. Force a wall-time stop and a cross-node resumption separately from timing. |
| Formal campaign | Freeze settings, placement and inputs. Start fresh with all included APIs and every source record. |

Skip a sweep point that exceeds available CPUs or memory. For each feasible point measure completed cases per second, latency, host proportional set size, allocator and whole-device peaks, longest progress gaps by phase, OOMs, timeouts and completion counts. Compare identities, proposals, keys, coverage and verdicts against the control in each release. Investigate divergence and reject settings that introduce failures, lose required memory headroom or change results through contention. Select one safe $W$ for both versions by highest combined throughput on the fixed workload, preferring fewer workers on a tie. If none passes, resolve the resource or integration issue and repeat the pilot.

Use successful, verified observations to set separate heartbeat and phase limits. For example, a long VJP is a gradient gap and cannot justify a longer materialization deadline. Report censored gaps separately and resolve any false timeout before freezing the settings. Checkpoint time has its own budget.

### Large-input scheduling and admission

For the 16-H200 milestone use the following approved extension to FR-1 through FR-7. The single-policy contract above continues to apply to campaigns without a tier plan. It cannot admit a tiered run. Preserve the original single-policy histories and their checksums. Reject mismatched or incomplete tier evidence, including an attempt to remove the plan during formal admission or resumption.

**FR-1–3.** Build a frozen `TierPlan` from the complete prepared index before any sampling. For each source sum the product of shape extents and dtype width for each distinct tensor object. A scalar has one element and any zero extent yields zero. Count two views with different object identities separately even when their storage is shared. Reject missing or inconsistent identity, dtype or shape metadata. An API enters the large tier if any source reaches 1 GiB. Retain zero-source APIs in the ordinary tier. An explicit promotion requires a recorded reason, measurement and approval. Never demote a qualifying API. Bind the threshold, full population, per-API maxima, triggering indices, classification, promotion evidence, resource settings and corpus fingerprint to the campaign and pilot checksums. Both builds and all eight configurations of each API stay in the same tier. Keep all work and learning for one item in one history.

The ordinary target is W=8 with 16 GiB per process. The large tier has W=1 and a candidate 134 GiB per process. This replaces the draft 128 GiB because the largest recorded unbind input and on-device output snapshot alone require 130.84 GiB. Keep one CPU thread per worker. Measure each tier's non-allocator margin, check the margin plus aggregate allocator limits against total and available device memory, and record actual physical UUIDs, host PSS and device peaks. Verify both environments anew for changed sources. Reject failed resource checks without silently changing tier, increasing limits or dropping cases.

**FR-2, FR-4–5.** Maintain a single formal manifest. Within each tier assign items independently by FR-2 LPT, with the same deterministic ties. Save the tier and queue positions. Use four nodes of four H200 GPUs, 40 CPUs and at least 1,600 GiB of host RAM per node. One single-GPU step per node reserves 1,024 GiB for large items, three ordinary steps reserve 160 GiB each, and 96 GiB remains for control and overhead. Reserve sufficient CPU slots for the later ordinary phase. The designated step starts large work, one item at a time, before switching to ordinary slots after the large queue empties, the previous process exits, its lease is released and device headroom is checked again. Never share a device with a running large item. Preserve the tier, logical node and queue order across physical host changes. No work stealing.

**After ordinary work drains (FR-2, FR-4–7, INV-7).** With verified assistance evidence, the same node controller may start one additional exclusive single-GPU large step only after all ordinary work on the node is complete, leases are released and all three ordinary steps exit successfully. Pool their 480 GiB without touching the designated reservation or overhead. Keep W=1, one worker thread, the large device limit, margin and deadlines on both steps. Verify CPU, host, physical GPU and disk headroom before dispatch. Record the drain, step identities, physical UUIDs, limits, times and assignments. Only a drained ordinary device may be reused. The assistant finishes without returning to ordinary work.

Dispatch only the next unclaimed queue head with no previous item history to the assistant. The designated step wins simultaneous requests and handles all resumptions and ineligible heads. Never skip, migrate or split an item. Stop new claims on a stop, resource failure or invalid evidence. Freeze one positive eligibility set for both releases and all strategies from the complete profiles and a short concurrent stress check in both builds. Require maximum-size measurements with memory margin and checkpoint writes. Exclude unqualified cases, inputs above 13 GiB and `torch.logical_or` and `torch.outer` from assistance. Keep them in the manifest. Include eight simultaneous large writers as an additional worst case in the storage budget.

**Pilot evidence.** Keep sampling seed 0 and a maximum of two originals per API across comparable histories. Use the ordinary population for functional and all feasible sweep points. Preserve the control and winner requirements above. Use the full population for the 32-API mixed stages. If either tier is absent, supplement that tier separately in hash order without replacing the primary sample. The one-node and four-node signatures must match. Complete a distinct recovery history with a witnessed stop and cross-host resumption of an unfinished item in each tier and matching observations. Verify step isolation and the transition to ordinary slots. Compute heartbeat and phase deadlines separately by tier with the existing floors and three-times rule. Keep censored intervals separate.

Before the mixed stages exercise the large tier on one device in each build. This independent capacity diagnostic uses the full Mirage strategy with CO and applicable RO. It is outside timing, learning transfer and research counts. Select the two distinct APIs with largest maxima and the API closest to the threshold from above, breaking ties by API name. For each use the first index attaining the maximum. Add a prespecified small, supported floating or complex primary from this tier in API and source order to witness mutation. Record the choices. Require completed calls, actual mutation and same-device comparison evidence where applicable, verified durable records and matching replays in both builds. A bare allocation check cannot qualify. No sweep above one worker is feasible for this tier. Preserve the full two-by-eight matrix in the ordinary, mixed and formal stages.

**FR-6–7.** Preserve the existing interrupted-call and restart rules. Verify the saved tier and effective limits in each worker and replay. Reserve 10% of the available bytes measured after corpus freeze. Use observed per-tier sizes, in-flight copies, retained outputs, replay and logs to estimate physical capacity before formal admission. Count verified shared files once, account for simultaneous writers separately and keep assumptions with the measurements. Missing evidence or an estimate exceeding the remaining space blocks admission. Stop new claims if free space falls below the reserve. Preserve each item's records and every original input. An OOM is an infrastructure failure.

**Full-input storage diagnostic (FR-1–3, FR-7).** If the one-node projection fails the storage check, the approved independent storage pilot may measure the ordinary API responsible for the peak extrapolation. Derive the API from the failed report. Use a new history, one GPU, the selected ordinary concurrency and limits, and the same policy, corpus, builds and environments. Exercise all saved originals in source order in each of the sixteen items. The two-original cap still applies to the comparable histories. Exclude the diagnostic from research results, placement fitting, worker selection and timing calibration.

Only a verified complete matrix bound to that node campaign qualifies. Reject missing, unsupported, interrupted, mismatched or incomplete observations and resource failures. Retain the initial projection and the measured filesystem blocks for each item before cross-item sharing. Replace only that API's extrapolated in-flight sizes, preserving at least the observed pre-sharing peaks. Recompute the maximum across all ordinary items. Keep the retained-data estimate, large-tier accounting, simultaneous writer counts, current-space check and 10% reserve. Missing or invalid supplementary evidence cannot reduce any estimate. An insufficient revised budget still blocks admission.

**Acceptance.** Test the one-byte boundaries, scalar and zero shapes, references and views, complete-index classification before sampling, both builds, all configurations, deterministic queues, mixed placement, insufficient resources, step switching, changed fingerprints, missing capacity or replay evidence, disk reserve, per-tier deadlines and controlled recovery. Validate through the existing CLI. Historical evidence can be read with its matching policy. Only a complete, accepted report for the same policy, sources, environments and corpus admits formal execution.

**Scheduling evidence across the change.** For this extension only, retain the original controls, capacity replays, one-node reference and any required storage diagnostic under their original identities. Bind their verified report, both source inventories, both new preflights and supplemental evidence to the assisted stages. Permit only reviewed differences in scheduling, placement estimates, resource accounting and evidence validation. Require unchanged research code, methods, corpus, dependencies, availability, compatibility outcomes and effective worker settings. Never rewrite the earlier evidence or override source checks on a worker. Run the planned four-node and recovery stages on the new sources. Require actual assistance, verified chronology and isolation, the original signature comparisons and both cross-host recovery witnesses. Reject missing or inconsistent evidence. Bind formal preparation, execution, replay and resumption to the new sources and complete decision.

### Placement and wall time

**B1 — Count-based placement.** For an included API use its full corpus counts and configured path budget $P$. Assign `centaur` weight $N_a$ and each Mirage configuration weight $N_a+2P M_a$. The factor two represents CPU and CUDA exploration. These weights describe relative work. They do not imply every path runs or produces exactly one mutation.

**B2 — Pilot-based placement.** Fit one model for each release $v$ and executed configuration $c$. For the sampled part of API $a$ use its actual sampled counts $n_a,m_a$ and the corresponding measured item elapsed time $t_{v,c,a}$ including initialization, search, all Oracle work and checkpointing. Use nonnegative least squares.

$$
t_{v,c,a}\approx\gamma_{v,c}+\alpha_{v,c}n_a+\beta_{v,c}m_a,
\qquad
\widehat t_{v,c,a}=\gamma_{v,c}+\alpha_{v,c}N_a+\beta_{v,c}M_a.
$$

Set $\beta_{v,c}=0$ for Centaur. When all sampled APIs have 20 originals, the intercept and per-original cost cannot be separated from totals alone. Collect an additional timing at 10 completed originals for every item with more than 10, including all their mutations. Use the matching prefix counts as additional fit data, keeping both rows together in validation. Score the full sampled items only.

Apply the second expression to **all** formal items, including APIs the pilot did not execute. For example, coefficients of 3 seconds per item, 0.1 seconds per original and 2 seconds per primary give $3+0.1(500)+2(1500)=3053$ seconds for 500 originals and 1,500 primaries. Record the coefficients, training data, residuals and APIs outside the sampled range. These are planning estimates. No offline projection has a time model.

**Choosing between B1 and B2.** Hold out one sampled API at a time across all configurations and both builds. Predict the held-out sampled workload from the other APIs using $n_a,m_a$. Assemble all held-out predictions. For B1 use the same sampled counts. For each alternative simulate FR-2 placement on four nodes with the same GPU count and chosen $W$. On each node dispatch the next queued item to the first free slot, breaking simultaneous ties by GPU and slot index. Use the actual held-out durations to score both schedules. Compare makespan and the ratio of maximum to mean node completion time. Use the same tie rules in simulation and launch.

Choose B2 only if all required fits are identifiable, held-out makespan improves and imbalance does not worsen. Refit on the full pilot and freeze the resulting weights. When samples are too small, counts have insufficient variation, measurements are missing or B2 fails validation, use B1 for **the whole manifest**. Do not mix seconds and uncalibrated counts in one placement. In either case retain pilot measurements and scheduling diagnostics.

For a tiered campaign fit and hold out separately by tier. Simulate both queues together, with the designated device becoming available to ordinary workers after draining the large queue. Both tiers must be identifiable and the combined simulation must meet the B2 criteria. Otherwise use B1 for the entire campaign. Retain the per-tier diagnostics and account for zero-weight startup costs separately.

For assisted time estimates retain the selected weights and node assignment. Simulate the same ordinary drain, assistant eligibility, launch delay, queue order and tie rules. Report measured times and forecast error separately from research equivalence and resource admission.

**Time planning.** Simulate the chosen queues for all $16A$ items. Add only launcher and shutdown overhead outside the measured item times. Use B2 seconds when validated. For B1 estimate planning seconds per weight unit separately for each build and configuration using total pilot time divided by total sampled B1 weight. Use this calibration only to estimate elapsed time. If data are missing or the denominator is zero, mark the estimate unavailable. Check the simulated makespan against the longest item and total predicted work divided by total slots. Compare estimates against the four-node run and disclose the uncertainty from unsampled APIs and long tails.

Treat **48 hours** as a submission window. Schedule additional windows when needed. Keep the manifest, order, search budgets and corpus fixed. Resume unfinished items through FR-6 and FR-7. Never reduce the formal corpus to fit a time estimate. Report actual elapsed time, queue delays and incomplete work separately.

### End-to-end example

For `torch.matmul` create sixteen items. The two `mirage` items read the same case bytes and start independent strategies with seed 42. On 2.7.1 a path yields two new keys. Commit both groups and the updated strategy before the first mutation runs. Suppose the first group has matching forward outputs and the process dies during a VJP. The new worker records the interrupted VJP, compares the saved outputs, commits one forward pass and one backward skip, and proceeds to the second group. It neither learns the path again nor repeats the first target call. The 2.15.0 item continues independently and may discover different groups. For each release use only its own measured logs to form the [RQ1 prefixes and RQ2 projections](milestone.md#rq1-and-rq2--mutation-and-oracle-configurations).

### Tests

| Requirement | Acceptance criterion |
| --- | --- |
| FR-1–2, INV-2 | One API yields 16 distinct IDs, including two Centaur items and no offline rows. Reject a missing build, mismatched version, changed search policy, duplicate API, formal cap, wrong seed or invalid settings. Verify all seven search configurations against Milestone RQ3. |
| FR-2, INV-7 | Repeated builds produce identical weights and queues. Test LPT ties, idle nodes, held-out predictions, unsampled APIs and fallback under rank deficiency. Schedule a workload over 48 hours without losing an item or original. |
| FR-3, INV-3 | For empty, short and capped corpora preserve source order and IDs. Verify checksums against one full sequential concretization, including a generator consuming RNG on unselected rows. Test identical samples across workers and builds. Detect a changed artifact. |
| FR-4, INV-2 | Exercise competing claims, a stale writer, a stop signal, device visibility, CPU limits and fresh process state when switching builds. |
| FR-5, INV-1, INV-4 | On each release compare standalone and parallel Adapter results for identical inputs under different safe slot assignments. Check early CPU exit, both mutation devices, multi-key paths, alias replay, same-device gradients, identical upstream values within a pair, and reused references. |
| FR-5–6, INV-5–6 | Inject OOM, asynchronous CUDA errors, a fatal signal, healthy heartbeats without progress and lost heartbeats. Retain only witnessed attempts. Never infer a CO result or a confirmed bug from a worker exit. |
| FR-6, INV-5 | Stop during a path after one validated group, after a zero-variant primary, between two groups and during a VJP. Check surviving groups, single registration, posterior inclusion rules, forward preservation, skipped backward and no repeated target call. |
| FR-6, INV-2, INV-5 | Fail `observe` after a committed path. Validate that all retained groups survive restart, no quarantined snapshot can be imported and no further search consumes it. |
| FR-6–7, INV-5 | Test a stale checkpoint, torn tail, orphan artifact, conflicting ID, failed sync, lost notification, missing `DONE` and restart on another node. Verify checksum errors and reject imports across versions. A restart beyond the cap finalizes `poisoned` with missing work identified. |
| FR-7, INV-3–6 | Reconstruct Milestone counts, per-API matched budgets and source attribution from records. Confirm version-local deduplication, no runtime fields for offline rows and N/A for zero denominators. |

## Parameter values

| Setting | Pilot | Formal |
| --- | --- | --- |
| PyTorch | 2.7.1 and 2.15.0 | Same two exact builds |
| Mirage search seed | 42 | 42 |
| Pilot sampling seed | 0 | Unused |
| APIs and originals | Up to 32 APIs, up to 20 originals each | All included APIs and all originals |
| Maximum length, path budget, parameter budget | 5, 256, 32 | Same |
| CPU threads per worker | 1 | 1 |
| GPU allocator limit per worker | Start at 16 GiB | Freeze the verified common limit |
| Workers per GPU | Sweep 1, 2, 4, 8 | One validated value |
| Heartbeat interval and timeout | Start at 5 s and 60 s | Verify liveness under load and freeze |
| Progress timeout per phase | Start at 600 s | For each phase use the larger of 600 s and three times its longest verified pilot gap across builds |
| Maximum unexpected restarts | 10 per item | 10 per item across submissions |
| Placement | B1, evaluate B2 | Freeze one validated policy |
| Submission window | Test graceful stop and restart | Up to 48 hours per submission, resume to completion |

## Deferred

Keep each API's learning order intact. Reconsider API sharding or cross-node work stealing only if measured imbalance warrants a separate design. Posterior sharing, inclusion of APIs that alter process-global state and automated bug triage remain outside this campaign.
