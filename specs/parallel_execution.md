# Parallel Execution

## Summary

The campaign runs every configuration, seed and target API on Nano4 at the same time, one item per process. Items are independent: each one has its own mutation engine, its own strategy and its own output directory, so its results do not depend on where or when it runs. Inside an item everything stays sequential, exactly as `CentaurAdapter.run()` defines it. A crashed item process is restarted from its last checkpoint, and the crashing execution is recorded instead of being lost.

## Scope

**In scope:** the campaign configuration, item manifest, test-case sampling, placement of items on nodes and GPUs, item execution, crash recovery, outputs and resumption.

**Out of scope:** mutation engine internals, oracle semantics, bug triage, result analysis, and the LLM program generator. This specification changes none of their behavior.

## Terms

| Term | Meaning |
| --- | --- |
| Campaign | One frozen experiment: a `CampaignConfig`, its manifest and its outputs. |
| Item | `(configuration, seed, api)`. The unit of scheduling, isolation and output. |
| Node task | One Slurm array task, which owns one whole node. |
| GPU step | One `srun` step that owns exactly one GPU. |
| Slot | One of `workers_per_gpu` lanes in a GPU step. A slot runs one item process at a time. |
| Item process | The Python process that executes one item. A crash replaces it with a new one. |
| Execution | One call to `CentaurAdapter.execute()`, which runs the CPU and GPU branches. |

## Configurations

Only these five configurations are executed. The [milestone](milestone.md) configurations Mirage w/o RO and Mirage w/o CO are computed offline from the Mirage records, because they share its mutation cases and executions.

| Configuration | Mutation | `strategy` | `guided` | Seeds |
| --- | --- | --- | --- | --- |
| `centaur` | No | — | — | `0` only |
| `mirage` | Yes | `bandit` | `True` | `0 … R-1` |
| `mirage-random` | Yes | `random` | `False` | `0 … R-1` |
| `mirage-greedy` | Yes | `greedy` | `True` | `0 … R-1` |
| `mirage-unguided` | Yes | `bandit` | `False` | `0 … R-1` |

`centaur` executes a fixed corpus without randomness, so one seed suffices. All other fields of `MutationConfig` are campaign-wide and identical across configurations.

## Requirements

### FR-1 — Campaign configuration

A campaign is defined by one configuration file that is frozen before the first item starts. Any change creates a new campaign.

```python
@dataclass(frozen=True)
class CampaignConfig:
    """Frozen settings of one campaign.

    Attributes:
        name: Campaign identifier; also the output directory name.
        api_list: Path to the target API list, one name per line.
        excluded_apis: APIs removed before the manifest is built.
        configurations: Configuration names to run (see Configurations).
        seeds: Number of seeds R for the Mirage configurations.
        sampling_seed: Seed of case sampling; independent of run seeds.
        max_cases_per_api: Cases sampled per API; None keeps all cases.
        mutation: Campaign-wide MutationConfig fields other than
            seed, strategy and guided.
        nodes: Number of Slurm array tasks.
        workers_per_gpu: W, the number of slots per GPU step.
        threads_per_worker: T, CPU threads per item process.
        gpu_memory_gib: GPU memory limit of each item process.
            workers_per_gpu * gpu_memory_gib must not exceed the
            memory of one GPU.
        idle_timeout_seconds: Longest time without a progress event
            before the item process is killed.
        max_restarts: Restarts allowed per item before it is poisoned.
        output_root: Shared file system directory for campaign outputs.
    """

    name: str
    api_list: Path
    excluded_apis: tuple[str, ...]
    configurations: tuple[str, ...]
    seeds: int
    sampling_seed: int
    max_cases_per_api: int | None
    mutation: Mapping[str, Any]
    nodes: int
    workers_per_gpu: int
    threads_per_worker: int
    gpu_memory_gib: float
    idle_timeout_seconds: float
    max_restarts: int
    output_root: Path
```

The campaign directory stores a copy of this file together with the environment record from D6.

### FR-2 — Manifest and placement

Build the list of items and assign each item to one node task.

```python
@dataclass(frozen=True)
class Item:
    configuration: str
    seed: int
    api: str

    def item_id(self) -> str:
        """Return "<configuration>/<seed>/<api>", used as the output path."""


def build_manifest(config: CampaignConfig) -> list[tuple[Item, int]]:
    """Return every item with its node index.

    Items are the product of APIs (minus exclusions) and the
    configuration/seed pairs from the Configurations table. Items are
    sorted by SHA-256 of item_id(), and the item at position i goes to
    node i % config.nodes.

    Excluded APIs absent from the list are ignored.

    Raises:
        ValueError: If the API list contains duplicates.
    """
```

Placement affects only throughput, never results (INV-1). The default exclusions are the APIs in Centaur's PyTorch list that change process-global state: `torch.manual_seed`, `torch.set_default_device`, `torch.set_default_dtype`, `torch.set_default_tensor_type`, `torch.set_flush_denormal`, `torch.set_grad_enabled` and `torch.set_num_threads`.

### FR-3 — Case sampling

Select the same test cases for an API in every configuration and seed.

```python
def select_cases(api: str, corpus_size: int, config: CampaignConfig) -> list[int]:
    """Return the corpus indices executed for api, in ascending order.

    Rank each index i in range(corpus_size) by SHA-256 of the JSON
    array [config.sampling_seed, api, i], and keep the
    config.max_cases_per_api lowest ranks, or all indices if the limit
    is None.
    """
```

A case is identified by its index in the order returned by `CentaurAdapter.generate(api)`.

### FR-4 — Node launcher and slots

A node task starts one GPU step per GPU. Each step runs `workers_per_gpu` slots. Slots repeatedly claim the next unfinished item of their node and run it in a new item process until the node's queue is empty.

- Slurm assigns GPU visibility. Each GPU step requests one GPU and `workers_per_gpu × threads_per_worker + 1` CPUs, so every item process sees exactly one device, named `cuda:0`.
- An item is unfinished when its shared output directory has no `DONE` marker (FR-7).
- A slot claims an item by atomically creating a claim file in the node's local queue directory. Steps on the same node never run the same item.
- The launcher sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `threads_per_worker` for every item process.
- When Slurm signals the end of the time limit, slots stop claiming items. An item that is still running is left without a `DONE` marker and runs again in the next submission.

### FR-5 — Item execution

The item process executes the same sequence as `CentaurAdapter.run(api)`, restricted to the cases from FR-3, and records every execution.

- Create one `Engine` and one `CentaurAdapter` per item. Never reuse them across items.
- For each selected case, execute the original, then the CPU mutation cases, then the GPU mutation cases, comparing each mutation case with the original as `run()` does. `centaur` executes only the originals.
- Before each execution, seed the Python, NumPy, CPU and CUDA RNGs with SHA-256 of `["exec-rng", api, case_index]`. The original and all mutation cases of one case therefore start from the same RNG state.
- After each execution, call `torch.cuda.synchronize()`, so a CUDA error is raised during the execution that caused it.
- At startup, call `torch.set_num_threads(threads_per_worker)` and limit the process to `gpu_memory_gib` with `torch.cuda.set_per_process_memory_fraction`. The limit is absolute, so out-of-memory behavior does not depend on `workers_per_gpu`.
- Classify an execution whose CPU or GPU exception is an out-of-memory error as `infra_error`.

### FR-6 — Crash recovery

A crash during an execution must cost only that execution, and a crash during mutation only the rest of that case and device. Otherwise, the recovered item must produce the same records as an uninterrupted run.

- After executing a case's original, save its `TestResult`, including outputs, to node-local storage. A restart reloads it for the Representation Oracle instead of executing the original again.
- Before each `CentaurAdapter.mutate(case, device)`, write a checkpoint holding the case index, the device and the strategy state.
- Append progress events and flush them before continuing: `mutate_started`, `execution_started`, `branch_started` and `execution_finished`. The `get_input()` hook emits `branch_started` with `cpu` or `gpu`, so a crash maps to Centaur's `cpu_crash` or `gpu_crash`.
- The slot treats the item process as crashed when it exits with a signal, exits nonzero without finishing, or emits no progress event for `idle_timeout_seconds`. A timed-out process group is killed.
- A CUDA error during `synchronize()` is recorded as `crash` for that execution, and the process then exits, because the CUDA context cannot be reused.
- On restart, the new process loads the last checkpoint, calls `mutate(case, device)` again, skips the mutation cases that already have an `execution_finished` event, and continues.
- If the last event was `execution_started` or `branch_started`, record that execution as `crash`, with the branch when known, or as `timeout` for an idle timeout. Otherwise, the crash happened inside mutation. Retry once. If it crashes at the same point again, record `mutation_crash` for that `(case, device)` and continue with the next device or case.
- After `max_restarts` restarts, mark the item `poisoned`, write its `DONE` marker, and report it.

### FR-7 — Outputs and resumption

Each item writes its working files to node-local storage and publishes them when it finishes.

- `records.jsonl`: one record per execution, in execution order (D4).
- `item.json`: final status, assignment, timings and restart count (D4).
- `outputs/`: saved outputs for records whose Centaur oracle result is not nominal or whose Representation Oracle result is `mismatch`.
- After copying the files to `<output_root>/<name>/items/<item_id>/`, create `DONE` atomically by renaming a temporary file.
- A resubmitted node task skips every item that has `DONE`. Partial working files from an interrupted run are discarded; the item restarts from its first case.

## Invariants

- **INV-1 — Item determinism.** The records of an item, excluding timings and assignment metadata, depend only on the item, the campaign configuration and the recorded environment. The node, GPU, slot, `workers_per_gpu` and execution order of other items have no effect. The exception is failures caused by load from other processes, such as an idle timeout or the host killing a process for lack of memory. These are infrastructure failures (INV-6).
- **INV-2 — Isolation.** No strategy state, tracker, engine or process is shared between items.
- **INV-3 — Shared cases.** Every configuration and seed of an API executes the same sampled cases.
- **INV-4 — Sequential equivalence.** For an item without crashes, the records match the results of `CentaurAdapter.run(api)` on the sampled cases with the same RNG seeding (FR-5), including the Representation Oracle result.
- **INV-5 — Crash recovery.** A recovered item has the same records as an uninterrupted run, except for the crashed execution and any `mutation_crash` skips. A fresh process may hold different process-local state from a long-running one. Such differences are reproduced in triage, not prevented here.
- **INV-6 — Infrastructure failures.** `crash`, `timeout`, `infra_error`, `mutation_crash` and `poisoned` are never counted as detected bugs. A crash is reported as a candidate only after triage reproduces it.
- **INV-7 — Fixed resources.** All configurations of a campaign run with the same `nodes`, `workers_per_gpu`, `threads_per_worker` and `gpu_memory_gib`.

# Design

## D1 — Process layout

**Related requirements:** FR-4

```text
sbatch --array=0..nodes-1                  node task (one whole node)
 └─ launcher                                no torch import
     ├─ writes local queue of unfinished items for this node
     └─ srun --exact --gpus-per-task=1 ×8   GPU step (Slurm sets visibility)
         └─ W slots                         supervise item processes
             └─ python -m mirage.parallel.item <item>   one item, sequential
```

With 24 nodes and W = 4, 768 items run at the same time. A GPU's W item processes share it by time-slicing. Their benefit is overlap: while one process runs Python or the CPU branch, another can use the GPU.

## D2 — Hash ordering

**Related requirements:** FR-2, FR-3

All hashes use SHA-256 over UTF-8 JSON with `separators=(",", ":")` and `ensure_ascii=True`. A digest is converted to an unsigned big-endian integer when it is used as a rank or a seed. Python's `hash()` is never used, because it differs between processes.

## D3 — Item loop

**Related requirements:** FR-5, FR-6

```python
resume = load_checkpoint()          # None, or the latest (case_index, device, state)

for case_index, case in selected(adapter.generate(api), cases):
    if resume and case_index < resume.case_index:
        continue                                            # case already complete
    original = load_or_execute_original(case_index, case)  # reuse saved result if finished
    if configuration == "centaur":
        continue
    for device in ("cpu", "cuda"):
        position = (case_index, DEVICES.index(device))
        if resume and position < resume.position:
            continue                                        # block already complete
        if resume and position == resume.position:
            engine.import_strategy_state(resume.state)      # state before this block
            resume = None
        else:
            save_checkpoint(case_index, device, engine.export_strategy_state())
        event("mutate_started", case_index, device)
        for variant, mutant in enumerate(adapter.mutate(case, device)):
            if finished(case_index, device, variant):
                continue
            result = execute(mutant, case_index, device, variant)
            result.representation_result = oracle.compare(
                api, original.executions.get(device), result.executions.get(device))
            write_record(result, case_index, device, variant)


def execute(test_case, *identity):
    seed_rngs(api, identity[0])                 # same seed for a case and its mutants
    event("execution_started", *identity)
    result = adapter.execute(test_case)         # get_input hook emits branch_started
    torch.cuda.synchronize()                    # CUDA error raised here → record, exit
    event("execution_finished", *identity)
    return result
```

Only the latest checkpoint is kept. For `centaur`, which has no checkpoints, a restart skips cases whose original already has a record.

Executions never change the strategy, so the strategy state at a checkpoint and the item seed fully determine the mutation cases generated after it. This is what lets a restart reproduce the same mutation cases. The engine creates a new tracker for each tensor, so only the strategy state needs a checkpoint.

## D4 — Records

**Related requirements:** FR-7

Each line of `records.jsonl`:

| Field | Content |
| --- | --- |
| `case`, `kind`, `device`, `variant` | Execution identity; `device` and `variant` are null for originals. |
| `status` | `ok`, `crash`, `timeout`, `infra_error` or `mutation_crash`. |
| `oracle_result`, `executions`, `representation_result` | From `TestResult`, without output tensors. |
| `replay` | The replay data that the milestone and engine specifications require. |

`item.json` holds the final status (`completed` or `poisoned`), node host name, GPU UUID, step and slot index, restart count, process IDs, and wall, initialization, mutation and execution times. The new Path Explorer specification requires recording the worker assignment; these fields satisfy it.

## D5 — Files

```text
<output_root>/<name>/
  campaign.json          frozen CampaignConfig
  environment.json       D6
  manifest.jsonl         items with node index
  items/<item_id>/       records.jsonl, item.json, outputs/, DONE
<node-local>/<name>/
  queue/, claims/        node queue and claim files
  work/<item_id>/        records.jsonl, progress.jsonl, checkpoint.json, original.pt
```

Progress and checkpoints stay on node-local storage, because they are written for every execution and are only needed on the same node.

## D6 — Environment

Run every item process in the same prepared environment, either a container image or a virtual environment unpacked to node-local storage at job start, so that hundreds of processes do not import Python packages from the shared file system at once. `environment.json` records Python, PyTorch, CUDA, driver and Centaur versions and the image or environment hash.

## Dependencies on other specifications

| Specification | Required change |
| --- | --- |
| [Milestone](milestone.md) | Add `max_cases_per_api` and case sampling. Specify that each `run(api)` uses its own `Engine`. `max_variants` will exceed `path_budget`, so `path_budget` limits the variants per tensor and device. |
| [Path Explorer](path_explorer.md) | Add `state() -> dict` and `load_state(state: dict) -> None` to `TargetStrategy`, returning and accepting a JSON-serializable snapshot of the learned state. Strategies without learned state return an empty dict. |
| Engine (milestone FR-1) | Add `export_strategy_state()` and `import_strategy_state(state)`, delegating to the strategy's `state()` and `load_state()`. |
| `CentaurAdapter.generate()` | Allow skipping unselected cases without concretizing them, or accept the cost of concretizing every case. |
| `MutationCase` | Carry the replay data required by milestone INV-10, at least the ordered path and its parameters, so that records can store it. |
| Execution environment | Centaur is upgraded from Python 3.12 and PyTorch 2.7.1 to Mirage's Python 3.14 and PyTorch 2.15, because the adapter hooks Centaur in process. Before the campaign, run Centaur's own oracle on a few APIs in this environment, and revalidate the corpus on PyTorch 2.15 so that inputs invalid on the new version are not counted. |

## Deferred

Each item below is added only when pilot measurements show the need.

| Deferred feature | Trigger |
| --- | --- |
| Splitting one API into shards | A few APIs dominate campaign time. |
| Cross-node dynamic queue | Node finishing times differ widely. |
| Fork server | Import time is a significant share of item time. |
| Bandit prior from a pilot, or posterior sharing | Cold start is a large share of item observations. |
| Global state snapshot and restore | Excluded global-state APIs need to be tested. |
| Automated triage | Manual reproduction of suspects becomes a bottleneck. |
| NUMA binding | Timing variance across slots is large. |

# Validation

## Tests

| Requirement | Test |
| --- | --- |
| FR-2 | The manifest is identical across runs; every item appears exactly once; nodes differ in size by at most one item. |
| FR-3, INV-3 | Selected indices are identical across configurations and seeds, and differ when `sampling_seed` changes. |
| FR-4 | Two steps on one node never run the same item; a stop signal ends claiming. |
| FR-6, INV-5 | With a fake adapter that kills itself with `SIGSEGV` at a chosen execution, records equal those of an uninterrupted run except for the `crash` record. The same holds for a crash inside mutation, a CUDA error and an idle timeout. |
| FR-6 | An item crashing more than `max_restarts` times is `poisoned` and has `DONE`. |
| FR-5 | An out-of-memory exception produces `infra_error`. |
| FR-7 | Killing the launcher before `DONE` leads to a full rerun of that item; an item with `DONE` is skipped. |
| INV-1, INV-4 | On a GPU, one item run twice in different slots with different `workers_per_gpu` yields identical records, equal to `CentaurAdapter.run(api)` on the same cases and seeds. |

## Pilot

1. **One item:** INV-1 and the crash tests on real PyTorch.
2. **One node:** measure throughput for W = 1, 2, 4 and 8, memory use (PSS), mean execution time, import share, and the Bandit warm-up share. Use them to set `workers_per_gpu`, `max_cases_per_api` and `idle_timeout_seconds`, and to decide on deferred features.
3. **Four nodes:** check the balance of static placement and the end-of-time-limit behavior.
4. **Full campaign** on `nodes` nodes with a frozen configuration.

# Parameter Values

Settings marked "Before pilot" also change results, so they are frozen at these values for the campaign. The others start at the pilot value and are fixed from pilot measurements.

| Setting | Pilot value | Final value | Fixed |
| --- | --- | --- | --- |
| `threads_per_worker` | 1 | 1 | Before pilot |
| `gpu_memory_gib` | 16 | 16, allowing up to 8 workers on a 141 GB H200 | Before pilot |
| `sampling_seed` | 0 | 0 | Before pilot |
| `max_restarts` | 10 | 10 | Before pilot |
| `workers_per_gpu` | Sweep 1, 2, 4, 8 | Value where throughput per node stops rising | After pilot |
| `idle_timeout_seconds` | 600 | max(600, 3 × the longest gap between progress events) | After pilot |
| `max_cases_per_api` | 20 | The largest of 500, 200, 100 and 50 whose estimated wall time below is at most 48 hours | After pilot |
| `seeds` (R) | 1 | 5 | Before campaign |

The campaign wall time is approximately

$$
T_{\text{wall}} \approx \frac{4R \sum_{a} N_a \cdot c_a}{\text{nodes} \times 8 \times W},
\qquad
c_a \approx 2 T_a \left(P\,t_{\text{path}} + V\,t_{\text{exec}}\right),
$$

where $N_a$ is the sampled case count, $T_a$ the tensor arguments per case, $P = 256$ the path budget, $V$ the retained variants per tensor and device, and $t_{\text{path}}$ and $t_{\text{exec}}$ the mean path and execution times measured in the pilot. The `centaur` items are negligible next to the Mirage items.
