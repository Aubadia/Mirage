# Mirage Milestone

## Purpose

Evaluate Mirage on **PyTorch 2.7.1** (the version pinned by Centaur) and **PyTorch 2.15.0**. Run [Centaur](https://arxiv.org/abs/2601.15493) and all seven Mirage search configurations on **each** release. Keep Centaur's source, corpus, input concretization and cross-device oracle unchanged. The [architecture](architecture.md) defines the components. [Parallel Execution](parallel_execution.md) defines scheduling, persistence and recovery.

Use one ordered, checksummed corpus for both releases. Analyze RQ1–RQ3 independently within each release. The two versions are experimental conditions. CO compares devices and RO compares representations **within** one build. A difference between release summaries alone cannot establish a regression.

| Question | Comparison | Primary observation |
| --- | --- | --- |
| RQ1 — Does representation mutation improve bug detection? | Centaur vs. CO observations from Mirage | Unique confirmed bugs on the full corpus and under matched per-API execution budgets |
| RQ2 — What does the Representation Oracle (RO) add? | Attribute CO, RO forward and RO backward findings on shared traces | Additional unique confirmed bugs, including backward-only findings, and incremental cost |
| RQ3 — How does search affect diversity and detection? | Seven matched search configurations | Distinct new representation classes per primary at a fixed path budget |

This specification and the related component changes require human review before implementation. Experiment results and compatibility checks must be recorded separately from the design.

## Requirements

### FR-1 — Baseline Adapter

Use Centaur's concrete cases in corpus order. For each case, run the original and then test **every eligible first-seen primary key** from CPU and CUDA exploration. Preserve Centaur's device ordering, early returns and result classification. Track integration errors separately from framework observations.

Each `(torch_version, configuration, api)` item has its own worker history. Use `seed=42` for every formal Mirage search. Freeze the input once, then materialize it in the target build. Do not transfer a live tensor, strategy state, tracker, execution or replay checkpoint between items. Compare corresponding input identities across versions and report unsupported or invalid cases on the affected side. Keep the other version's evidence.

#### Mutation interface

```python
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

TorchVersion = Literal["2.7.1", "2.15.0"]
TensorPath = tuple[str | int, ...]
Device = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class MutationConfig:
    """Milestone defaults. The two final settings apply only to Bandit."""

    seed: int = 42
    max_length: int = 5
    path_budget: int = 256
    parameter_budget: int = 32
    strategy: Literal["random", "greedy", "bandit"] = "bandit"
    guided: bool = True
    paths_per_target: int | None = None
    coverage_guidance: bool = True
    suffix_depth: Literal[1, 2, "full", "adaptive"] = "adaptive"


@dataclass(frozen=True)
class ReplayRecord:
    """Data for one retained group, scoped to the case, device and primary."""

    primary: TensorPath
    path: Path
    attempt_index: int
    params: PathParams
    states: Mapping[TensorPath, RepresentationState]
    reconstruction: Mapping[str, object]


@dataclass(frozen=True)
class Variant:
    """One complete replacement group with its successful attempt and replay data."""

    primary: TensorPath
    replacements: Mapping[TensorPath, torch.Tensor]
    attempt: AttemptRecord
    replay: ReplayRecord


@dataclass(frozen=True)
class MutationResult:
    """Completed search for a primary. Materialize groups one at a time."""

    variants: Iterable[Variant]
    report: CoverageReport
    replay_records: Mapping[tuple[Path, int], ReplayRecord]
    duplicate_of: Mapping[tuple[Path, int], tuple[Path, int]]
    attempts: Mapping[Path, tuple[AttemptRecord, ...]]
    guidance: tuple[GuidanceDecision, ...]
    strategy_error: str | None


class Engine:
    def __init__(self, *, strategy_seed: int = 42) -> None:
        """Bind the item seed. Start with empty worker-local learning state."""
        ...

    def export_strategy_state(self) -> Mapping[str, object]:
        """Return an immutable, serializable strategy snapshot at a primary boundary.

        Require no pending path. Raise RuntimeError for an unfinished search
        or a quarantined strategy.
        """
        ...

    def import_strategy_state(self, state: Mapping[str, object]) -> None:
        """Restore a compatible snapshot before the next primary.

        Raise ValueError without mutation for a corrupt or incompatible snapshot.
        Raise RuntimeError during an active search.
        """
        ...

    def mutate(
        self,
        inputs: Mapping[TensorPath, torch.Tensor],
        primary: TensorPath,
        config: MutationConfig,
    ) -> MutationResult:
        """Explore one eligible primary using all slots and an invocation-specific seed.

        Preserve inputs and return first-seen groups, search evidence and replay
        records, including an empty report when no path can be issued. Raise
        ValueError for invalid configuration, missing primary or malformed slots.
        Record branch failures and interruptions in the result. Raise RuntimeError
        for integration failures that prevent producing a consistent report.
        """
        ...

    def exploration_report(self) -> CoverageReport | None:
        """Return the last completed per-primary snapshot, or None before the first."""
        ...
```

Use the [Explorer settings](path_explorer.md#fr-0--search-space-and-budgets). Pass the milestone length 5 explicitly. The generic default is 3. Both accept 1 through 5, capped by vocabulary size, with effective length 1 for scalars and 0 for empty tensors. Require positive integer budgets and a positive `paths_per_target` when set. Reject unknown strategies or suffix modes. Random requires `guided=False`. Greedy (PAIRWISE) and Bandit require `guided=True`. Only Greedy delegates ordering and may use `paths_per_target`. Only the Bandit tie-breaker reads `coverage_guidance`.

**Slot and group identity.** Traverse the materialized positional, keyword and, where present, inner-call arguments. Save the path to every tensor, including repeated objects, e.g. `("args", 0)` and `("kwargs", "other")`. Encode paths as compact JSON arrays for the string names in the [State Model](tensor_representation_state_model.md#fr-1--representation-state-inspection) and Registry. Save the reversible mapping. Use a stable traversal order, with sequence positions in order and mapping keys in canonical order. Exclude ambiguous or unresolvable bindings with evidence.

Select each distinct eligible tensor object once as primary per case and device. Its first slot names it. Repeated occurrences bind to the same replacement. Distinct views sharing storage can each be primary in separate searches. Reconstruct the whole same-dtype, same-device storage group, preserving the [logical byte partition](tensor_representation_state_model.md#preserving-relationships-fr-1) whenever there are multiple distinct objects. A group containing only one object, even if repeated, may change internal overlap when the API permits it. Reject mixed dtypes, unproven alias relations or infeasible reconstructions. Preserve all unrelated arguments. Record exclusions separately from issued paths.

**Search and retention.** Start a fresh tracker and budgets for every primary and device. A worker's strategy may carry compatible observations across primaries as defined by the [Explorer](path_explorer.md#fr-1--generate-target). Construct each worker's `Engine(strategy_seed=config.seed)` once with the run-wide seed. The Adapter derives `primary_seed` from `[config.seed, case.api, case.corpus_id, device, primary]` using the [Explorer encoding](path_explorer.md#d1--proposal-and-randomness-fr-0-fr-1). It passes `dataclasses.replace(config, seed=primary_seed)` to `Engine.mutate`. The Engine forwards that invocation's `seed` to `PathExplorer` without reseeding the strategy. Save both seeds and their coordinates. The corpus ID identifies the exact source record, including signature variation and row.

1. Issue at most `path_budget` distinct ordered paths. For each, pass the same `parameter_budget` to the Explorer and [Registry](transformation_registry.md#search-and-execution-trace-fr-1-to-fr-5). Each one-step reverse construction costs one unit, including rejected calls. Shared ancestry costs once. Testing an empty parameter list costs zero.
2. Continue deterministic depth-first backtracking after **each** accepted or rejected branch. Finish a complete tuple that spent the last unit. Accept at most one validated group per tuple. Each `ExecutionResult` contains the attempts, ordered `ValidatedCandidate` records, branch cost and a termination reason independent of success.
3. [Commit the path once](path_explorer.md#d3--committing-results-fr-3). Test novelty per candidate in attempt order, using the Registry's inspected state. Save the first occurrence of each non-original key, including new keys in known classes. Map each later duplicate’s `(path, attempt_index)` to the first occurrence in `duplicate_of` and save its attempt evidence. Keep prior replayable groups on interruption. Exclude interrupted paths from model updates.
4. Expose the groups in path and attempt order via `variants`. Each `Variant` names the primary, binds **all** slots in its storage group and references the corresponding `(path, attempt_index)` record. An implementation may store snapshots outside memory and load them on demand. Reports and records are independent of iterator consumption. If feedback fails after commit, recover `ObservationError.retained`, set `strategy_error` and end exploration with the committed groups intact. Otherwise `strategy_error` is `None`. The Adapter checks API preconditions and schedules every qualifying group once. Log exclusions without changing discovery counts. There is no output count limit.

**Example.** Start with `torch.arange(6, dtype=torch.float32).reshape(2, 3)`. For a single `NARROW` path try dimension 0, length 2, preimage shape `(4, 3)` and starts in the order shown. Assume an API accepting all three layouts.

| Start | Storage offset | Key | Class | Sent for testing |
| ---: | ---: | --- | --- | --- |
| 0 | 0 | Original, rejected at validation | Original | No |
| 1 | 3 | New | New | Yes |
| 2 | 6 | New | Already observed at start 1 | Yes |

Three backward choices and three forward applications produce two valid groups, two new keys and one new class. A subsequent path repeating offset 3 with the same key adds execution evidence and one duplicate. Its class still belongs to that path's observation.

#### Adapter interface

```python
@dataclass(frozen=True)
class TestCase:
    """One concrete Centaur input with stable corpus identity."""

    api: str
    corpus_id: str
    input_dict: Mapping[str, object]


@dataclass(frozen=True)
class MutationCase:
    """Apply one replacement group only in the indicated device branch."""

    original: TestCase
    device: Device
    variant: Variant


class RunJournal(Protocol):
    """Storage for one item. The Adapter and Engine own their record formats."""

    def load(self, key: tuple[str, ...]) -> Mapping[str, object] | None:
        """Return a committed snapshot or None. Raise IOError for corrupt evidence."""
        ...

    def entries(self) -> Iterator[tuple[tuple[str, ...], Mapping[str, object]]]:
        """Read a snapshot of committed entries once in durable sequence order.

        Exclude uncommitted tails. Raise IOError for a corrupt committed prefix.
        """
        ...

    def commit(self, key: tuple[str, ...], record: Mapping[str, object]) -> None:
        """Durably publish a record and its referenced artifacts before returning.

        Identical repeats have no effect. Raise ValueError on conflicting content
        and IOError on storage failure. Never advance progress on a failed write.
        """
        ...

    def progress(self, phase: str, key: tuple[str, ...]) -> None:
        """Signal actual progress for a phase. This never commits work."""
        ...


class CentaurAdapter:
    def __init__(self, engine: Engine, config: MutationConfig) -> None:
        """Bind a worker's engine and configuration. Raise ValueError for invalid settings."""
        ...

    def generate(self, api: str) -> Iterator[TestCase]:
        """Load the original corpus and use Centaur's input concretization.

        Raise ValueError for an unsupported API, FileNotFoundError for a
        missing corpus or RuntimeError for a concretization failure.
        """
        ...

    def mutate(self, case: TestCase, device: Device) -> Iterator[MutationCase]:
        """Materialize inputs, explore each eligible primary and yield all eligible keys.

        Raise ValueError for an unknown or unavailable device. Record exclusions.
        Raise RuntimeError for materialization or engine integration errors.
        """
        ...

    def execute(self, case: TestCase | MutationCase) -> TestResult:
        """Run the original Centaur oracle and capture actual device attempts.

        Restore hooks on all exits. Raise ValueError for invalid bindings and
        RuntimeError for hook, injection or integration failures. Preserve
        Centaur's own outcomes, including ordinary target exceptions.
        """
        ...

    def run(
        self,
        api: str,
        *,
        mutation: bool = True,
        co: bool = True,
        ro: bool = True,
        cases: Iterable[TestCase] | None = None,
        journal: RunJournal | None = None,
    ) -> Iterator[TestResult]:
        """Yield original and mutation results in the selected order.

        Use generate(api) when cases is None. Otherwise consume the supplied
        frozen cases once, preserving their corpus IDs and order. A journal
        enables recovery and durable handoff before yielding a result.
        Raise ValueError for invalid flags, mismatched cases or incompatible
        checkpoints. Propagate corpus, storage and integration errors with evidence.
        """
        ...
```

The flags correspond to the [four logical Oracle rows](#rq1-and-rq2--mutation-and-oracle-configurations). The campaign calls `run` with `mutation=False, co=True, ro=False` for Centaur and all three flags true for each Mirage search strategy. The other two rows are projections of the full Mirage records. They create no jobs. During an actual run, `execute` uses `oracle_diff()` as the device runner. `run` handles same-device reference selection, gradient work and comparison. With RO disabled or no mutation, `request` and `representation_result` are `None`.

**Recovery contract.** Without a journal the same sequential flow applies. With one, `run` binds its callbacks in the worker's execution context and restores the previous bindings on exit. The Adapter commits original observations, device attempts and comparisons. The Engine binds the current primary and path to that context. It journals each Explorer issue before entering the Registry and each completed report before issuing the next path. The [Registry's existing checkpoint step](transformation_registry.md#fr-1--execute-path) uses the bound callbacks for attempts and validated groups **before backtracking**, even if `execute_path` never returns. These internal hooks leave the public search interfaces unchanged. Only the Explorer writes the tracker.

At a normal primary boundary, persist the complete `MutationResult` and matching Engine snapshot together **before** dispatching its variants. Materialize durable descriptors for the entire iterable. A zero-variant search also commits. On `ObservationError` commit the retained groups, report and `strategy_error` with no usable strategy snapshot. Finish testing those eligible groups, including after a restart. Quarantine the strategy, stop further search in the item and mark the unprocessed tail incomplete. Never load, export or continue learning from quarantined state.

The Engine uses `journal.entries()` to recover an open primary in order. The scheduler only supplies the journal and frozen inputs. It never calls the Oracle, edits a frozen `TestResult` or updates a tracker.

On resume, validate the item, exact build, corpus and configuration before importing the latest compatible primary snapshot. A quarantined primary permits only the remaining group dispatch and finalization described above. Restore outstanding groups directly from replay records. Return only newly finalized test results from the iterator. The journal remains authoritative for previously committed records and any interrupted attempts. See [crash recovery](parallel_execution.md#fr-6--crash-recovery) for commit ordering and the no-retry policy.

### FR-2 — Representation Oracle

For representation-independent operations, compare computational outputs and API input vector–Jacobian products (VJPs) on the same device under matched conditions. The Adapter establishes applicability and gathers execution evidence. RO only compares supplied observations. It must never invoke the target API.

#### Execution modes

| Mode | Inputs and observations | Use |
| --- | --- | --- |
| Original execution | Preserve Centaur's original gradient flags, settings and inputs except for the selected group injection. Capture raw forward outputs. | CO compares across devices. RO forward compares reference and variant on one device. |
| Gradient execution | Prepare isolated matched API inputs with gradients enabled for all eligible variables. Run one forward on each side and differentiate using the same cotangents. | RO backward compares corresponding API input VJPs. Keep the extra forward and differentiation costs separate. |

```mermaid
flowchart TD
    A["Validated case and mutation"] --> F["Original execution<br/>Preserve gradient flags"]
    A --> G["Gradient execution<br/>Enable eligible inputs"]
    F --> CO["CO<br/>CPU vs. CUDA"]
    F --> FO["RO forward<br/>Same-device outputs"]
    G --> R["Reference forward"]
    G --> V["Shared seeded<br/>upstream gradient"]
    G --> M["Mutant forward"]
    R --> RG["Reference input VJP"]
    M --> MG["Mutant input VJP"]
    V --> RG
    V --> MG
    RG --> BO["RO backward<br/>Same-device input gradients"]
    MG --> BO
    CO --> D["Reproduce and deduplicate findings"]
    FO --> D
    BO --> D
    classDef original fill:#e7f0ff,stroke:#285994,color:#102f50
    classDef gradient fill:#dff6ea,stroke:#267554,color:#0e4932
    classDef shared fill:#fff1d6,stroke:#a96814,color:#522e04
    class F,CO,FO original
    class G,R,M,RG,MG,BO gradient
    class V shared
```

The diagram shows observation dependencies. Persist original-mode evidence and any CO result before gradient work. The two gradient forwards supply the graphs for the VJPs. They do not add another RO forward evaluation.

#### Observation and comparison interface

```python
Mode = Literal["original", "gradient"]
Status = Literal["pass", "mismatch", "skipped"]
ReferenceKind = Literal["contiguous", "original"]


@dataclass(frozen=True)
class DeviceExecutionResult:
    """One attempted device execution. Save evidence even on error."""

    torch_version: TorchVersion
    device: Device
    mode: Mode
    reached_api: bool
    input_states: Mapping[TensorPath, RepresentationState]
    canonical_slots: Mapping[TensorPath, TensorPath]
    output: object
    input_grads: Mapping[TensorPath, torch.Tensor | None] | None
    environment: Mapping[str, object]
    rng: Mapping[str, object]
    return_code: int | None
    exception_message: str | None
    vjp_attempted: bool


@dataclass(frozen=True)
class ExecutionPair:
    """Reference and mutant for one mode. The Adapter supplies any exclusion reason."""

    reference: DeviceExecutionResult | None
    mutated: DeviceExecutionResult | None
    reference_kind: ReferenceKind | None
    skip_reason: str | None


@dataclass(frozen=True)
class ComparisonRequest:
    """A version and device are required even when both sides are missing."""

    api: str
    torch_version: TorchVersion
    device: Device
    primary: TensorPath
    forward: ExecutionPair
    backward: ExecutionPair
    upstream: Mapping[TensorPath, torch.Tensor] | None


@dataclass(frozen=True)
class ComparisonResult:
    """Evidence for one observation, including effective (rtol, atol) by tensor."""

    status: Status
    reason: str
    tolerances: Mapping[TensorPath, tuple[float, float]]
    differences: Mapping[TensorPath, str]


@dataclass(frozen=True)
class RepresentationResult:
    """Keep both decisions, including a backward mismatch on a forward pass."""

    device: Device
    forward: ComparisonResult
    backward: ComparisonResult


@dataclass(frozen=True)
class TestResult:
    """Centaur's unchanged return, actual executions and optional RO evidence."""

    case: TestCase | MutationCase
    oracle_result: object
    executions: tuple[DeviceExecutionResult, ...]
    duration: float
    request: ComparisonRequest | None
    representation_result: RepresentationResult | None


class RepresentationOracle:
    def compare(self, request: ComparisonRequest) -> RepresentationResult:
        """Compare the requested same-device snapshots independently by mode.

        Return pass, mismatch or skipped with reasons for each. Missing evidence
        yields skipped. Raise ValueError for a malformed request or unknown device.
        """
        ...
```

Use `DeviceExecutionResult` for a device attempt. The [Registry's `ExecutionResult`](transformation_registry.md#fr-1--execute-path) describes a path search. Store detached, immutable snapshots with the original structure and per-slot metadata. `canonical_slots` maps every input occurrence to the first slot of its object. An absent `input_grads` mapping means no completed VJP. An entry with value `None` records an unused variable. Preserve output position and type information, including a legitimate `None` return. A pair references existing execution records. Reusing a reference does not append another execution.

**Comparison timing.** Keep the original forward pair durable while gradient execution is pending. Once both modes have observations or a terminal reason for missing evidence, the Adapter calls `compare` once and commits both RO decisions together. A pending backward attempt is never a skip. After a gradient interruption, recover the forward pair, use any complete saved VJPs, and otherwise provide the backward interruption reason. Compare without repeating target calls. Reuse committed decisions without another evaluation.

#### Reference and eligibility

1. On the requested device, prefer an equivalent contiguous primary with a **different** key from the mutant. Reuse the original when it qualifies. If needed, construct a contiguous reference jointly with its peers and validate the complete input. When no suitable contiguous reference exists, use an eligible original with a different key. Label results `contiguous` or `original` and report them separately. If neither qualifies, record a skip with no reference kind.
2. Require both executions to match the requested PyTorch release and the item’s exact build recorded in `environment`. Match the program, API, non-tensor arguments, exact logical inputs, dtype, shape, device, required aliases, RNG and execution settings within the pair. Check the original gradient flags in original mode and the same eligibility mask in gradient mode. Require actual API reachability and the expected representations at the call. Keep extra reference runs outside Centaur's unchanged CO result and charge their cost.
3. Skip representation-dependent semantics, violated API preconditions, unverified relationships, uncontrolled nondeterminism, missing or unsuccessful runs and unsupported observations. Record the reason for each affected comparison. Preserve target exceptions and crashes for separate review. A hook failure is an integration error.

#### Gradient execution

- Reconstruct fresh inputs **before** the gradient forward. Make each distinct eligible floating or complex API tensor an independent differentiation variable, including unmutated arguments. Build sibling views on gradient-free shared storage before enabling gradients. Preserve layout, offset, lazy bits, view status, alias partition and repeated-object identities. Use one variable and one gradient entry at the canonical slot for a repeated object. Never differentiate through the mutation sequence or another API input's construction.
- Select corresponding differentiable tensor outputs in stable structural order. Require identical differentiable output paths, shapes, dtypes and devices. If these do not align, skip backward for the whole pair and record the disagreement. With a dedicated recorded seed, draw one random upstream tensor per selected output, using standard normal entries with matching dtype and device. Together they form **one** upstream vector. Pass exactly the same values to both sides, independent of search and API RNG. Save the tensors themselves for replay.
- Call `torch.autograd.grad` ([2.7.1](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/autograd/__init__.py#L364-L378), [2.15.0](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html)) once per side on the selected outputs and all unique eligible inputs, using `grad_outputs`, `allow_unused=True` and `materialize_grads=False`. Use the existing forward graph before releasing it. Freeze the gradients by canonical input slot and save the repeated-slot mapping. Compare every entry. Two unused gradients agree. An unused gradient and a zero tensor differ.
- Skip backward for no eligible input, no aligned differentiable outputs, unsupported autograd (including incompatible `out=` calls), required graph or mutation semantics that cannot be preserved, or failed gradient execution. Keep exact reasons and failed-call evidence. A single VJP observes one projection of the Jacobian. Agreement can miss differences in other directions.

#### Verdicts and numerical policy

Compare corresponding output structures, tensor paths, shapes, dtypes and logical values. Compare supported non-tensor leaves by type and value. Use `torch.testing.assert_close` with `equal_nan=True` and `check_stride=False` for tensor results and gradients. Freeze a single table of dtype tolerances from the [2.15.0 defaults](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/testing/_comparison.py#L96-L114) and supply both tolerances explicitly on both builds. Check against the [2.7.1 defaults](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/testing/_comparison.py#L54-L72) at preflight. For supported integer and Boolean values require exact equality. Resolve logical values on observation copies. Pass the mutant as `actual` and the reference as `expected`. Record effective `rtol` and `atol` for each compared tensor. Differences in stride or storage offset alone do not fail RO. Keep CO's numerical policy and the [Registry's exact validation](transformation_registry.md#fr-5--validate-the-result-tensor) unchanged.

For each mode independently, return `skipped` when inapplicable, `mismatch` for inequivalent comparable observations and `pass` for complete agreement. Preserve the device, reference selection, reason, compared paths and discrepancies. A missing gradient slot is incomplete evidence, distinct from a recorded unused gradient. Either mismatch generates a suspect, even if the other mode passes or is skipped. No skip or mismatch alone establishes a confirmed bug.

## Invariants

| ID | Required behavior |
| --- | --- |
| INV-1 | Preserve original tensors, shape, dtype, device, exact logical values and `requires_grad` during mutation. |
| INV-2 | Bound paths and backward choices. Retain each new key once per (case, device, primary), regardless of the number of keys found per path. |
| INV-3 | Each mutation selects one primary and replaces its complete storage group in one device branch. Leave all unrelated arguments intact. |
| INV-4 | Verify identity, required byte aliases and API preconditions. Log inapplicable cases. |
| INV-5 | The selected representation must reach the target API intact. |
| INV-6 | Isolate cases and restore hooks, state and RNG on every exit. |
| INV-7 | Keep Centaur source, original settings, oracle policy and uninjected device behavior unchanged. |
| INV-8 | Separate integration failures from framework findings. |
| INV-9 | The Adapter consumes public engine results and never edits search state. |
| INV-10 | Every confirmed finding has a reproducible case, group, observations and verdict. |
| INV-11 | Match PyTorch build, logical inputs, device, settings and gradient policy within each RO pair. |
| INV-12 | Apply RO only where representation invariance and observation preconditions hold. |
| INV-13 | Compare computational observations independently of output strides. Retain both verdicts. |
| INV-14 | Later calls and backtracking cannot change captured evidence. |
| INV-15 | Reuse existing matching executions within a mode and account for all additional work across modes. |
| INV-16 | Missing, unsupported and inapplicable comparisons yield reasoned skips and no RO finding. |

## Design

### D1 — Centaur integration (FR-1, FR-2)

Pin [Centaur revision `2d72c5b`](https://github.com/ncsu-swat/centaur/tree/2d72c5bc7b095d456c606210f4d2156e40a0799f). Save its full revision, corpus identity, signature variation, API and concrete input data. Use Centaur's `get_signature` and [`concretize_input`](https://github.com/ncsu-swat/centaur/blob/2d72c5bc7b095d456c606210f4d2156e40a0799f/generator/input_generators.py#L144-L160). Run cases in isolated workers with resource limits and no access to credentials or unrelated files.

1. Run each original via [`oracle_diff()`](https://github.com/ncsu-swat/centaur/blob/2d72c5bc7b095d456c606210f4d2156e40a0799f/eval/oracle.py#L187-L247). Capture each device actually entered. Preserve early returns, including absent CUDA work. Use Centaur’s `get_input()` to materialize the same device-specific slots for exploration and injection.
2. For each mutation install scoped hooks at the bindings used by the worker. After `get_input()` materializes the selected device's arguments, verify the original slots and inject the entire replacement group together. Check actual inputs at the target invocation, including inner calls. Preserve all other arguments and the other device branch. Record missing target reachability, including an early return before the selected branch.
3. [`run_api()`](https://github.com/ncsu-swat/centaur/blob/2d72c5bc7b095d456c606210f4d2156e40a0799f/utils/new_api_utils.py#L300-L351) converts outputs to NumPy. Capture native PyTorch observations at the call boundary **before conversion**. In original mode pass the value through to the original conversion and CO. In gradient mode retain live raw output tensors for VJPs, keeping the graph inside the worker. Only immutable observations cross the worker boundary.
4. Restore patched bindings, inputs and execution settings in `finally`, including on target and hook exceptions. Isolate concurrent runs. Preserve any recorded attempts and classify infrastructure failures separately. Process retained groups incrementally.

**Compatibility gate.** Centaur's [requirements](https://github.com/ncsu-swat/centaur/blob/2d72c5bc7b095d456c606210f4d2156e40a0799f/requirements.txt) pin PyTorch 2.7.1. Verify each [version-specific environment](parallel_execution.md#d6--environment) separately. In each, compare unmodified Centaur with the pass-through Adapter using identical frozen inputs on CPU and CUDA. Check imports, input materialization, reachability, outputs, exceptions, early exits and CO classification. Verify the mutation vocabulary, alias inspection, raw output capture, VJPs and tolerances in that build. Diagnose unsupported operations separately from integration errors.

A baseline discrepancy within one build blocks formal results for that build pending review. Keep other results labeled and mark the two-version campaign incomplete. Differences between releases are observations to investigate. Preserve failed cases and their original IDs. Record preflight evidence before claiming compatibility.

### D2 — Execution and replay (FR-1, FR-2)

Fix the original corpus order, CPU then CUDA mutation order, primary traversal and path/attempt ordering before running. Preserve the actual schedule and any incomplete comparisons. Reuse a captured reference only when its inputs, representation, execution mode, RNG and settings match the requested comparison. A consumed autograd graph cannot supply a fresh VJP. Additional reference calls must be explicit in the execution log.

Save the item ID, PyTorch release and exact environment fingerprint, original program or callable identity, input and slot data, device, primary, [group reconstruction](transformation_registry.md#direct-replay-fr-1-fr-4-fr-5), path, chosen attempt, concrete parameters and validated states. Include the original and gradient input flags, reference kind and descriptors, execution settings, environment, RNG, upstream tensors, reachability, observed outputs and gradients, exceptions, comparisons, timing and attribution. Link each duplicate to its first retained key. Preserve search evidence separately.

Replay requires the recorded build and environment. A deliberate run on another version is a separate experiment with its own identity. Replay uses the pinned corpus case and saved inputs, restores full groups, validates values, representation and aliases, and invokes the recorded program with the saved parameters and upstream tensors. Never rerun an LLM, explore paths, regenerate parameters or substitute another alias placement. Report replay divergence explicitly. A suspect becomes a confirmed finding only after reproduction and review exclude integration errors, invalid preconditions and expected numerical or nondeterministic behavior.

## Ablation study

### RQ1 and RQ2 — Mutation and oracle configurations

| Configuration | Mutation | CO findings | RO forward and backward findings |
| --- | --- | --- | --- |
| Centaur | No | Yes | No |
| Mirage w/o RO | Yes | Yes | No |
| Mirage w/o CO | Yes | No | Yes |
| Mirage | Yes | Yes | Yes |

For each PyTorch release run Centaur once per API and use that release's full Mirage traces for the three Mirage rows. Apply the two offline filters to the same case IDs and observed results. Do not schedule either `w/o` row or assign it runtime, throughput or an estimated time saving.

**RQ1 — Mutation.** Compare Centaur with the CO projection of Mirage. Use only actual attempts from the original `oracle_diff()` invocations, including target failures and terminal early returns. Exclude RO-only reference runs even in original mode, gradient forwards, VJPs, pilot work and triage. An unentered CUDA branch costs zero. Preserve incomplete attempts and their known costs. A lost CO result supplies no finding.

- **Fixed corpus.** Run the complete frozen corpus and every eligible mutation on the Mirage side. Report confirmed findings, actual device attempts, eligibility, exclusions and incomplete comparisons. Label partial runs explicitly. Report measured times only for configurations actually run.
- **Fixed execution budget.** For release $v$ and API $a$, let $C_{v,a}$ and $M_{v,a}$ be cumulative eligible device attempt counts at completed test-case boundaries in each ordered log. One case is one original or one mutation with all its CO branches resolved. Charge known failed attempts before the next completed boundary. Never cut a live comparison. Stop the comparable prefix at the first unknown cost. The matched budget is

$$
B_{v,a}=\max\big((C_{v,a}\cap M_{v,a})\setminus\{0\}\big).
$$

If the intersection has no positive count, mark both sides N/A for that API and give the reason. For each side take the longest completed prefix at $B_{v,a}$ in original execution order. No reordering or rerun is allowed. A later confirmation counts at its earliest qualifying observation. Exclude findings observed only during replay.

For each release let $A_v$ contain the APIs with a positive common budget. Report $\sum_{a\in A_v}B_{v,a}$ per side and the excluded API list. For side $x$, let $F_{v,a,x}(b)$ be its confirmed bug IDs observed within the prefix of cost $b$. Count each underlying defect once across APIs.

$$
\operatorname{UniqueBugs}_{v,x}
=\left|\bigcup_{a\in A_v}F_{v,a,x}(B_{v,a})\right|.
$$

| Example within one release | Centaur boundaries | Mirage CO boundaries | Budget per side |
| --- | --- | --- | ---: |
| API A | `{2, 4, 6}` | `{2, 4, 5, 7}` | 4 |
| API B | `{2, 4}` | `{2, 3}` | 2 |
| API C | `{2}` | `{1, 3}` | N/A |

The total matched cost is **6** per side. At API A, cutting at 6 would split a comparison. A bug found in both A and B counts once for that side. Compute the budgets and unions again from the other release's own logs. Do not pool releases or substitute a boundary from another API.

**RQ2 — Oracle contribution.** On the full corpus use all available full Mirage observations within the release, independently of the RQ1 prefix. Filter the sources for each offline row without new calls. Centaur uses its original cases. Report the actual extra gradient forwards, VJP calls and measured gradient time in the full Mirage run. These costs cannot reconstruct end-to-end runtime for an offline row.

Group evidence by confirmed underlying bug across all cases, devices, representations and observations. Count each bug once per configuration. Take the union of its source flags before assigning one exclusive category.

| Attribution | CO | RO forward | RO backward |
| --- | --- | --- | --- |
| CO only | Yes | No | No |
| RO forward only | No | Yes | No |
| RO backward only | No | No | Yes |
| RO forward and backward | No | Yes | Yes |
| CO and RO | Yes | Either or both | Either or both |

The last row requires at least one RO flag. Retain the exact flags. Report **Unique Confirmed Bugs** including both RO modes, separate historical rediscoveries and highlight backward-only findings. Centaur observes no input gradients. Interpret those findings as the benefit of added observations and report the extra gradient forwards, VJPs and time alongside them.

### RQ3 — Search strategy and coverage guidance

| Configuration | Strategy | Suffix depth | Coverage tie-breaker |
| --- | --- | --- | --- |
| Mirage-Random | Uniform Random | — | — |
| Mirage-Greedy | Greedy PAIRWISE | — | Yes |
| Mirage-Bandit-1 | Bayesian | 1 | Yes |
| Mirage-Bandit-2 | Bayesian | 2 capped at path length | Yes |
| Mirage-Bandit-Full | Bayesian | Full path | Yes |
| Mirage w/o Coverage Guidance | Bayesian | Adaptive | No |
| Mirage | Bayesian | Adaptive | Yes |

Use the [Explorer's selection and learning rules](path_explorer.md#d13--adaptive-bayesian-bandit). Each normally completed path contributes one observed set of classes. The reward is the number of distinct classes in that set unseen by this primary **before** registration. Empty outcomes and normal budget stops update the model. Interruptions consume path budget and preserve discoveries but never update the posterior.

The fixed-depth rows isolate suffix pooling. In the two adaptive rows, vary only `coverage_guidance`. Bandit always proposes an ordered path with `guided=True`. Omitting the forward-gain tie-breaker leaves candidate sampling, suffix decisions, posterior, seeded order, coverage measurement and deduplication rules unchanged. Compare the winners with and without gain on the **same** sampled scores each round. Report maximum-score ties, actual changes in chosen path and their rates per issued Bandit path. Label disabled-arm counterfactuals separately. This isolates coverage's use in Bandit selection. Greedy uses coverage directly for target selection as well as ordering.

Within each release hold the corpus, case and primary order, worker resources, devices, Oracle modes, vocabulary, budgets, parameter ordering and reconstruction limits fixed. Each item has one logical worker and starts with empty learning state. The formal campaign uses only **search seed 42**. Report new classes per primary against paths issued, early exhaustion, yield, guidance effects, coverage, costs and confirmed bugs. Different searches and builds may discover different mutations. Limit claims to the recorded seed. Multi-seed and prior sensitivity analyses are separate experiments.

## Evaluation metrics

Report raw counts and denominators per PyTorch version and configuration. **Every zero-denominator ratio is N/A.** Separate original and mutated cases, devices, modes, reference kinds, skips and interruptions. Keep evidence of failed attempts and missing measurements. Do not impute successful work or missed CUDA calls.

| Metric | Counting rule |
| --- | --- |
| Test Cases | Count each original or eligible mutation submitted once. Report completed, incomplete and excluded cases separately. A reference, second device or gradient run adds no new case. |
| Device Executions | Count actual device-specific forward attempts, including failures, extra references and gradient forwards. Count a reused trace once. Record target reachability separately. |
| CO Evaluations | Count actual `oracle_diff()` evaluations once per invocation, including early returns. Split completed outcomes by Centaur category and record aborted calls separately. |
| RO Forward Evaluations | One decision per requested same-device forward pair. Break down pass, mismatch and skipped. |
| RO Backward Evaluations | One decision per requested VJP pair with the same breakdown. A disabled comparison contributes no evaluation. |
| VJP Calls | Count actual `torch.autograd.grad` calls, including failed attempts. One successful pair normally costs two calls regardless of input count. |
| Valid case rate and throughput | Centaur non-invalid outcomes divided by completed CO outcomes. Report completed test cases per wall-clock second only for measured runs. Omit time and throughput fields for offline rows. |
| Testing time | Measure campaign elapsed time and shared corpus preparation once. For each executed item report elapsed time, exploration, original and gradient forwards, VJPs, comparison and checkpoint costs. Report triage replay separately. |
| Mutation and integration | Count generated cases, preflight exclusions, API rejections, integration failures and original nominal seeds that reveal anomalies through mutation. |
| Findings | Count distinct confirmed bugs, historical bugs rediscovered and source categories. Report suspects separately. |

For each primary and device report [`CoverageReport`](coverage_and_deduplication.md#fr-3--coverage-report), including zero-path runs. Use the matching phase and requirement total for each fraction.

| Phase | Node | Unordered pair | Directed edge |
| --- | --- | --- | --- |
| Construction | Attempted / total, succeeded / total | Attempted / total, succeeded / total | Attempted / total, succeeded / total |
| Forward | Attempted / total, succeeded / total | Attempted / total, succeeded / total | Attempted / total, succeeded / total |

These twelve ratios use the union of actual branch visits for attempted coverage and all validated branches for succeeded coverage. Never concatenate retries or reverse a construction trace to infer forward visits. Report paths attempted, path success rate, branches charged, forward transformation calls, valid candidates, duplicate keys, new keys and classes per path and in total, termination counts, guidance effects and exploration time. Label costs based on incomplete traces as observed lower bounds. Separate transformation calls from target API executions. Mutation yield `unique_representations / paths_attempted` can exceed one.

## End-to-end example

Run this fixture independently under both pinned PyTorch builds. For a single Centaur `torch.matmul(x, w)` case let `x` be the `(2, 3)` view above and `w` an independent `(3, 2)` floating tensor. Use a fixture where the CPU search for `x` proposes the single `NARROW` path with three choices. The other primary and CUDA searches yield no eligible mutations. Both CO branches complete for all cases. The original CPU execution provides the compatible contiguous reference for both forward comparisons.

```python
config = MutationConfig(seed=42, path_budget=1, parameter_budget=3)
engine = Engine(strategy_seed=config.seed)
adapter = CentaurAdapter(engine, config)
for result in adapter.run("torch.matmul"):
    if isinstance(result.case, MutationCase):
        variant = result.case.variant
        assert result.request is not None
        assert result.representation_result is not None
        assert result.request.primary == variant.primary
        assert result.representation_result.device == result.case.device
```

With RO enabled, submit offsets 3 and 6. For each pair, execute a fresh gradient reference and mutant. For the same saved upstream matrix `V` on both sides, compare `V @ w.T` for `x` and `x.T @ V` for **unmutated** `w`. This fixture uses real inputs. Its counts are three test cases, six original device executions, four gradient device executions, three CO evaluations, two RO forward evaluations, two RO backward evaluations and four VJP calls. The offline CO projection includes the six original device executions and three CO evaluations. It creates no new calls and has no independent runtime. Replaying offset 6 selects attempt 2 directly. If a reproduced discrepancy occurs only in the gradient of `w` and CO passes, it is one RO backward-only finding after confirmation.

## Acceptance criteria

These scenarios define the review baseline for later implementation and tests.

### Search, coverage and replay

| Requirement | Scenario and expected observation |
| --- | --- |
| FR-1, INV-1–2 | Generic maximum length 3 and milestone 5 both enforce the upper bound 5. Scalars cap at 1, empty tensors issue no paths. Reject 0 or 6 as configured lengths, nonpositive budgets and invalid target caps. No eligible slots yield no mutations. |
| FR-1, INV-2, INV-9 | One three-choice `NARROW` path produces offsets 3 and 6, two retained keys, one new class, one report and yield 2. The latest report is available without internal access, even after an empty search. |
| FR-1, INV-2, INV-14 | Duplicate a key within a path and on a second path. Preserve only the first group and its replay record. Count both duplicates and keep all attempts. A later branch cannot change the first snapshot. Retain the same key independently for a second primary. Start a fresh tracker on a second device. |
| FR-1, INV-2 | Empty reverse choices cost zero branches. Rejected constructions cost one. Two complete length-two tuples sharing one reverse choice cost three branches. A final unit completing a tuple permits validation. A truncated preimage grants no forward coverage. |
| FR-1, INV-2 | Fail at forward index 1 of a length-three path. Only the first two forward operations, their pair and directed edge count as attempted. Rejected branches grant no success. Repeated attempts never create transitions across branches. Verify all twelve ratios and N/A for zero totals. |
| FR-1, INV-2, INV-8 | Crash after the first validated group. Keep its success, novelty and replay evidence, record the crash separately and leave posterior counts unchanged. Repeat for environment and resource interruptions. Normal budget exhaustion learns the complete observed set, including empty. |
| FR-1, INV-8–9 | Loss of all step evidence charges one path, marks observed costs as lower bounds and leaves learning unchanged. An error during strategy feedback preserves the committed groups without a second report. |
| FR-1, INV-3–5 | Repeated references to a single object remain identical even when an allowed `EXPAND` introduces internal overlap. Distinct shared views preserve the per-element byte partition. Reject a split, merge or unknown alias. Replace only the selected device group. Preserve the other branch, independent inputs and actual representation at invocation. |
| FR-1, INV-6–9 | Verify pass-through equivalence, unchanged source, isolation and cleanup on return and exception. Hook or injection failures produce integration evidence. A failed CPU branch that prevents CUDA leaves no CUDA execution. |
| FR-1, INV-10 | Replay the saved group including peers and lazy flags with the exact concrete parameters. Verify stored states and aliases. No new proposal, parameter search or fallback mapping is permitted. |

### Oracle and experiments

| Requirement | Scenario and expected observation |
| --- | --- |
| FR-2, INV-11–12 | Prefer a qualified contiguous reference. When contiguity would break a shared view, accept a qualifying distinct original and label it separately. Skip when neither qualifies, settings differ, behavior depends on representation or randomness is uncontrolled. |
| FR-2, INV-11, INV-16 | When both traces are absent return the requested device and two reasoned skips. For unsupported `out=` autograd, no eligible input or no differentiable output, retain valid original forward observations and skip backward. |
| FR-2, INV-13 | Equal logical outputs with different strides or matching NaNs pass. Check values inside and outside the dtype-default tolerance, mismatched structure, shape and dtype, and unsupported observations. Record the tolerances and the reason for every verdict. |
| FR-2, INV-13–15 | Compare all eligible inputs, including complex and unchanged arguments. Repeated references use one variable. Sibling views receive independent API gradients as in the [architecture example](architecture.md#oracle-boundary-and-replay). Reuse saved cotangents exactly on replay. |
| FR-2, INV-13–16 | Equal forward outputs and different gradients give forward pass and backward mismatch. Two unused gradients agree. An unused gradient vs. a zero tensor mismatches. Absent evidence yields skipped. No verdict overwrites the other. |
| FR-1–2, INV-7, INV-11 | Run both builds on the same corpus IDs and checksums. Reject an incompatible checkpoint. Skip a mixed-build RO pair. Record a missing API only on its affected build. Verify identical tolerance inputs on both builds. |
| FR-1, INV-9–10 | Restore a primary with multiple groups and another with none. Check the next strategy proposal and all counters against uninterrupted execution. A crash during the VJP preserves forward evidence. Verify one forward verdict and one reasoned backward skip without a second target call. |
| RQ1, INV-7, INV-15 | Match costs separately for each API and build. Verify budgets 4, 2 and N/A in the example, a union with a shared bug, early exits and an incomplete pair. Check the six counters in the end-to-end example. |
| RQ2, INV-10, INV-15 | Reuse the same traces across Mirage rows. A confirmed bug found by all observations counts once under CO and RO. A backward-only bug contributes only to RO-enabled rows. Exclude disabled findings and disclose measured gradient cost. Both offline rows add zero executions and omit runtime and throughput. |
| RQ3, FR-1 | Check uniform ranks over all unseen paths in a small vocabulary, Greedy PAIRWISE against exhaustive scoring and fixed-depth stops at 1, 2 capped by length, and full path. Verify adaptive split probabilities `9/34` and `126/131` and reset learning between runs. |
| RQ3, FR-1 | Match the [set posterior](path_explorer.md#d13--adaptive-bayesian-bandit) against direct small-set enumeration, including empty outcomes, repeated classes, zero support for nonempty sets and changing unseen sets. Check the toy mean `11/15`. |
| RQ3, FR-1 | With identical candidate draws, force a tie where seeded and coverage winners differ. Only enabled guidance changes the choice. A unique maximum gives the same winner. Both modes record actual coverage and commit once. |
