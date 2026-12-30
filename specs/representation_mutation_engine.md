# Representation Mutation Engine

Review draft. The engine takes the inputs to one function under test (the
target API) and returns equal-valued inputs with different representations.
A representation describes how a tensor's elements are stored and
interpreted. The engine never invokes the target.

## Terms

- A **slot** names a tensor occurrence by its argument path. A **primary**
  is the one tensor selected for change. Its **storage group** includes
  every input sharing its backing memory. Two slots alias when they refer
  to the same object or share memory. A view interprets existing storage
  with a specified starting position (offset) and steps between elements
  (strides).
- A **path** is an ordered sequence of distinct transformations. An
  **attempt** records one branch of parameter choices. Reverse construction
  finds a starting tensor (the preimage) on which the forward operations
  produce the desired values. [Registry](transformation_registry.md#fr-1--execute-path)
  defines paths, parameters and attempt records.
- A [key](coverage_and_deduplication.md#fr-2--representation-deduplication)
  identifies a concrete representation. A class groups keys with common
  properties. The coverage tracker counts operations reached, successful
  candidates and discoveries separately.
- The **adapter** connects a testing tool to the engine. One **item** is
  an independent run of a configuration on one API with a fixed random
  seed. Its worker is the process executing it. Random samples paths
  uniformly. Greedy chooses uncovered pairs. Bandit learns from previously
  observed classes, pooling outcomes by the last steps (suffix) of a path.
  [Path Explorer](path_explorer.md) defines these strategies and the
  guidance records explaining how coverage affected a choice.

## FR-1 — Mutation interface

Snapshot means a copy of saved state that later work cannot change.
Quarantine means disabling further use of a strategy after a failed
update. The annotations use the [shared contracts](architecture.md#shared-contracts).
A tensor path is a slot name. A transformation path is a search decision.

```python
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import torch

TensorPath = tuple[str | int, ...]
Device = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class MutationConfig:
    """Engine defaults. The last two settings apply only to Bandit."""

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

Use the [Explorer settings](path_explorer.md#fr-0--search-space-and-budgets). Pass the experiment's maximum length explicitly. The Explorer default is 3. Both accept 1 through 5, capped by vocabulary size, with effective length 1 for scalars and 0 for empty tensors. Require positive integer budgets and a positive `paths_per_target` when set. Reject unknown strategies or suffix modes. Random requires `guided=False`. Greedy (PAIRWISE) and Bandit require `guided=True`. Only Greedy delegates ordering and may use `paths_per_target`. Only the Bandit tie-breaker reads `coverage_guidance`.

## FR-2 — Slot and group identity

The adapter records each path as a JSON array, an ordered list of strings and integers.

Traverse the materialized positional, keyword and, where present, inner-call arguments. Save the path to every tensor, including repeated objects, e.g. `("args", 0)` and `("kwargs", "other")`. Use compact JSON encoding for the string names in the [State Model](tensor_representation_state_model.md#fr-1--representation-state-inspection) and Registry. Save the reversible mapping. Use a stable traversal order, with sequence positions in order and mapping keys in canonical order. Exclude ambiguous or unresolvable bindings with evidence.

Select each distinct eligible tensor object once as primary per case and device. Its first slot names it. Repeated occurrences bind to the same replacement. Distinct views sharing storage can each be primary in separate searches. Reconstruct the whole same-dtype, same-device storage group, preserving the [logical byte partition](tensor_representation_state_model.md#preserving-relationships-fr-1) whenever there are multiple distinct objects. A group containing only one object, even if repeated, may change internal overlap when the API permits it. Reject mixed dtypes, unproven alias relations or infeasible reconstructions. Preserve all unrelated arguments. Record exclusions separately from issued paths.

## FR-3 — Search and retention

Start a fresh tracker and budgets for every primary and device. A worker's strategy may carry compatible observations across primaries as defined by the [Explorer](path_explorer.md#fr-1--generate-target). Construct each worker's `Engine(strategy_seed=config.seed)` once with the run-wide seed. The adapter derives `primary_seed` from `[config.seed, case.api, case.corpus_id, device, primary]` using the [Explorer encoding](path_explorer.md#d1--proposal-and-randomness-fr-0-fr-1). It passes `dataclasses.replace(config, seed=primary_seed)` to `Engine.mutate`. The Engine forwards that invocation's `seed` to `PathExplorer` without reseeding the strategy. Save both seeds and their coordinates. The corpus ID identifies the exact generated program and input, including its source and generation index.

1. Issue at most `path_budget` distinct ordered paths. For each, pass the same `parameter_budget` to the Explorer and [Registry](transformation_registry.md#search-and-execution-trace-fr-1-to-fr-5). Each one-step reverse construction costs one unit, including rejected calls. Shared ancestry costs once. Testing an empty parameter list costs zero.
2. Continue deterministic depth-first backtracking after **each** accepted or rejected branch. Finish a complete tuple that spent the last unit. Accept at most one validated group per tuple. Each `ExecutionResult` contains the attempts, ordered `ValidatedCandidate` records, branch cost and a termination reason independent of success.
3. [Commit the path once](path_explorer.md#d3--committing-results-fr-3). Test novelty per candidate in attempt order, using the Registry's inspected state. Save the first occurrence of each non-original key, including new keys in known classes. Map each later duplicate’s `(path, attempt_index)` to the first occurrence in `duplicate_of` and save its attempt evidence. Keep prior replayable groups on interruption. Exclude interrupted paths from model updates.
4. Expose the groups in path and attempt order via `variants`. Each `Variant` names the primary, binds **all** slots in its storage group and references the corresponding `(path, attempt_index)` record. An implementation may store snapshots outside memory and load them on demand. Reports and records are independent of iterator consumption. If feedback fails after commit, recover `ObservationError.retained`, set `strategy_error` and end exploration with the committed groups intact. Otherwise `strategy_error` is `None`. The adapter checks API preconditions and schedules every qualifying group once. Log exclusions without changing discovery counts. There is no output count limit.

## Example

Start with `torch.arange(6, dtype=torch.float32).reshape(2, 3)`. For a single `NARROW` path try dimension 0, length 2, preimage shape `(4, 3)` and starts in the order shown. Assume an API accepting all three layouts.

| Start | Storage offset | Key | Class | Sent for testing |
| ---: | ---: | --- | --- | --- |
| 0 | 0 | Original, rejected at validation | Original | No |
| 1 | 3 | New | New | Yes |
| 2 | 6 | New | Already observed at start 1 | Yes |

Three backward choices and three forward applications produce two valid groups, two new keys and one new class. A subsequent path repeating offset 3 with the same key adds execution evidence and one duplicate. Its class still belongs to that path's observation.

## FR-4 — Reconstruction and recovery

A **recipe** is the saved data for constructing one accepted group again.
Follow [direct replay](transformation_registry.md#direct-replay-fr-1-fr-4-fr-5).
Bind the record to the source, device, primary, path, attempt and key.
Keep the chosen parameters, backing storage or instructions for rebuilding
it, peer descriptors and flags for delayed sign or conjugation. Never search
for a different placement on failure. Recheck all values, states and aliases.

Before backtracking, preserve validated groups and their recipes in the
active recovery record. Finish a primary by committing its report, pending
recipes and matching strategy snapshot together, including a zero-result
search. On interruption use only surviving evidence, charge each issued
path once and exclude the interrupted path from learning. Restore the
previous snapshot and consume committed observations in order exactly once.
A failed strategy update leaves no usable new snapshot. Dispatch the saved
eligible groups, then mark the remaining search incomplete.

Yield is the number of new keys divided by paths issued. Report it as unavailable when no path runs.

The public result contains all attempts. Keep it available until the
adapter has processed the groups and committed their evidence. Permanent
success records may reference shared data and reduce the trace to costs,
coverage, duplicate links and replay instructions. Keep the actual branch
evidence for interrupted searches and selected reproductions.

## Acceptance criteria

| Requirement | Scenario and expected observation |
| --- | --- |
| FR-1 | Generic maximum length 3 and experiment length 5 both enforce the upper bound 5. Scalars cap at 1, empty tensors issue no paths. Reject 0 or 6 as configured lengths, nonpositive budgets and invalid target caps. No eligible slots yield no mutations. |
| FR-3 | One three-choice `NARROW` path produces offsets 3 and 6, two retained keys, one new class, one report and yield 2. The latest report is available without internal access, even after an empty search. |
| FR-3 | Duplicate a key within a path and on a second path. Preserve only the first group and its replay record. Count both duplicates and keep all attempts. A later branch cannot change the first snapshot. Retain the same key independently for a second primary. Start a fresh tracker on a second device. |
| FR-3 | Empty reverse choices cost zero branches. Rejected constructions cost one. Two complete length-two tuples sharing one reverse choice cost three branches. A final unit completing a tuple permits validation. A truncated preimage grants no forward coverage. |
| FR-3 | Fail at forward index 1 of a length-three path. Only the first two forward operations, their pair and directed edge count as attempted. Rejected branches grant no success. Repeated attempts never create transitions across branches. Verify all twelve [coverage ratios](coverage_and_deduplication.md#fr-3--coverage-report) and mark zero totals as unavailable. |
| FR-3 | Crash after the first validated group. Keep its success, novelty and replay evidence, record the crash separately and leave strategy counts unchanged. Repeat for environment and resource interruptions. Normal budget exhaustion learns the complete observed set, including empty. |
| FR-3 | Loss of all step evidence charges one path, marks observed costs as lower bounds and leaves learning unchanged. An error during strategy feedback preserves the committed groups without a second report. |
| FR-2 | Repeated references to a single object remain identical even when an allowed `EXPAND` introduces internal overlap. Distinct shared views preserve the per-element byte partition. Reject a split, merge or unknown alias. Preserve independent inputs and the actual representation at invocation. |
| FR-4 | Replay the saved group including peers and lazy flags with the exact concrete parameters. Verify stored states and aliases. No new proposal, parameter search or fallback mapping is permitted. |
| FR-4 | Recover both a zero-result primary and one with two pending groups. The next proposal matches uninterrupted search. Reject a changed configuration or a quarantined snapshot. |
