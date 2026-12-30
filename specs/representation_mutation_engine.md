# Representation Mutation Engine

Review draft. The engine changes a tensor's **representation** (how values
are stored and interpreted) while preserving its logical values. It never
calls the function under test (the target API).

## Terms

- A **slot** locates a tensor in the arguments. The **primary** is the
  tensor selected for change. Its **storage group** includes every input
  sharing its memory. Slots **alias** when they share an object or storage.
  A **view** specifies a starting offset and steps between elements (strides).
- A **path** orders distinct transformations. An **attempt** tries one
  branch of parameter choices. The [Registry](transformation_registry.md#fr-1--execute-path)
  works backward to find a starting tensor (preimage) that produces the
  desired values when the path runs forward.
- A [key](coverage_and_deduplication.md#fr-2--representation-deduplication)
  identifies a concrete representation. A class groups keys with common
  properties. The coverage tracker counts operations reached, successful
  candidates and discoveries separately.
- The **adapter** connects the engine to a testing tool. A **worker**
  runs one configuration, API and random seed (an **item**).
  [Path Explorer](path_explorer.md) defines Random (uniform sampling),
  Greedy (uncovered pairs) and Bandit (learning from paths with common
  final steps, or suffixes).

## FR-1 — Mutation interface

A **snapshot** is an immutable state copy. **Quarantine** disables a
strategy after a failed update. In the [shared contracts](architecture.md#shared-contracts),
`TensorPath` identifies a slot and `Path` orders transformations.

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

Apply [Explorer limits](path_explorer.md#fr-0--search-space-and-budgets).
Pass `max_length` explicitly (engine default 5, Explorer default 3).
Reject unknown strategies or suffix modes. Set `guided=False` for Random
and `guided=True` for Greedy (PAIRWISE) and Bandit. Only Greedy delegates
ordering and accepts a positive integer `paths_per_target`. Only Bandit
uses `coverage_guidance` to break ties.

## FR-2 — Slot and group identity

Record every tensor slot in positional, keyword and inner-call arguments,
including repeats. Visit sequences in order and mappings in canonical key
order. Save reversible paths as arrays of strings and integers, e.g.
`["args",0]` and `["kwargs","other"]`. Use compact JSON for [State Model](tensor_representation_state_model.md#fr-1--representation-state-inspection)
and Registry names.

Select each eligible object once per case and device, named by its first
slot. Distinct views can each be primary. Reconstruct the whole group
under the [sharing rules](tensor_representation_state_model.md#preserving-relationships-fr-1),
leaving unrelated arguments intact. Only a single distinct object may
change internal overlap, subject to API preconditions. Record ambiguous or
unresolved slots, mixed types or devices, uncertain aliases and infeasible
reconstructions as exclusions with evidence, separately from issued paths.

## FR-3 — Search and retention

Create `Engine(strategy_seed=config.seed)` once per worker. Reset tracker
and budgets per primary and device. Only [compatible strategy observations](path_explorer.md#fr-1--generate-target)
carry across primaries.

1. Derive `primary_seed` from `[config.seed, case.api, case.corpus_id, device, primary]`
   using [Explorer encoding](path_explorer.md#d1--proposal-and-randomness-fr-0-fr-1).
   The corpus ID identifies the exact program, input, source and draw.
   Save both seeds and coordinates. The adapter passes
   `dataclasses.replace(config, seed=primary_seed)` to `Engine.mutate`.
   Forward this seed to `PathExplorer` without reseeding the strategy.
2. Issue up to `path_budget` distinct paths. Give the Explorer and
   [Registry](transformation_registry.md#search-and-execution-trace-fr-1-to-fr-5)
   the same `parameter_budget` per path. Follow the Registry's depth-first
   search and branch accounting, including after success. Each `ExecutionResult`
   lists attempts, ordered `ValidatedCandidate` records, cost and termination reason.
3. [Commit each path once](path_explorer.md#d3--committing-results-fr-3).
   From inspected candidate states retain the first occurrence of every
   non-original key, even in known classes. Map later `(path, attempt_index)`
   pairs to the first in `duplicate_of` and keep their attempts.
4. Yield whole groups via `variants` in path and attempt order. Bind each
   `Variant` to its primary, all slots and `(path, attempt_index)`. Loading
   snapshots on demand must not affect reports or records. The adapter
   checks API preconditions and schedules every eligible group once
   without an output cap. Log exclusion reasons without changing discovery counts.
5. On feedback failure after commit, recover `ObservationError.retained`,
   set `strategy_error` and stop exploration. Otherwise leave it `None`.

## Example

Start with `torch.arange(6, dtype=torch.float32).reshape(2, 3)`. For a single `NARROW` path try dimension 0, length 2, preimage shape `(4, 3)` and starts in the order shown. Assume an API accepting all three layouts.

| Start | Storage offset | Key | Class | Sent for testing |
| ---: | ---: | --- | --- | --- |
| 0 | 0 | Original, rejected at validation | Original | No |
| 1 | 3 | New | New | Yes |
| 2 | 6 | New | Already observed at start 1 | Yes |

Three backward choices and three forward applications yield two keys in
one new class. Repeating the key at offset 3 on another path counts as a
duplicate and still contributes its class to that path.

## FR-4 — Reconstruction and recovery

A **recipe** reconstructs a validated group by [direct replay](transformation_registry.md#direct-replay-fr-1-fr-4-fr-5).
Bind it to the source, device, primary, path, attempt and key. Keep parameters,
storage or reconstruction instructions, peer descriptors and delayed sign
or conjugation flags. Recheck values, states and aliases without searching
for an alternative placement.

- Before backtracking, save each validated group and recipe. Commit the
  primary's report, pending recipes and strategy snapshot together, even
  for an empty result.
- On interruption, retain surviving evidence and charge each issued path
  once. Restore the previous snapshot and apply committed observations once
  in order, excluding interrupted paths from learning.
- A failed update produces no usable snapshot. Dispatch saved eligible
  groups and mark remaining work incomplete.

Yield is the number of new keys divided by paths issued. Report it as unavailable when no path runs.

The public result contains all attempts. Keep it available until the
adapter has processed the groups and committed their evidence. Permanent
success records may reference shared data and reduce the trace to costs,
coverage, duplicate links and replay instructions. Keep the actual branch
evidence for interrupted searches and selected reproductions.

## Acceptance criteria

| Requirement | Scenario and expected observation |
| --- | --- |
| FR-1 | Check both length defaults, scalar cap 1 and no paths for empty tensors. Reject lengths 0 and 6, nonpositive budgets and invalid target caps. No eligible slots yield no mutations. |
| FR-3 | Expect one report with yield 2 in the [example](#example). Expose the latest report even after an empty search. |
| FR-3 | Duplicate a key on the same and another path. Keep the first group and recipe unchanged, both duplicate links and all attempts. Retain the key independently for another primary or device. |
| FR-3 | Empty choices cost zero, rejected calls one. Two length-two tuples sharing one choice cost three. Validate a tuple completed on the final unit. An incomplete preimage earns no forward coverage. |
| FR-3 | Fail at forward index 1 of three. Count only the first two operations, their pair and directed edge as attempted. No success for rejected branches or transitions across retries. Check all twelve [coverage ratios](coverage_and_deduplication.md#fr-3--coverage-report), including unavailable zero totals. |
| FR-3 | Crash, environment or resource interruption after one validated group preserves success, novelty and replay evidence. Record the interruption without learning. Normal exhaustion learns even an empty set. |
| FR-3 | With no surviving steps, charge one path, mark costs as lower bounds and leave learning unchanged. Feedback errors preserve committed groups without a second report. |
| FR-2 | An allowed `EXPAND` preserves repeated object identity. Preserve distinct views' logical byte partition and independent inputs at invocation. Reject split, merged or unknown aliases. |
| FR-4 | Replay exact parameters, peers and lazy flags. Verify states and aliases without new proposals, search or fallback. |
| FR-4 | Recover an empty search and a search with two pending groups. Match the next uninterrupted proposal. Reject changed settings or quarantined snapshots. |
