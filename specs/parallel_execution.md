# Parallel Execution

Review draft. Divide [NablaFuzz](nabla_fuzz.md) testing on the host
processor (CPU) by target function, method or module (API). Each invocation
can run on a separate CPU. All tests and comparisons in this study use CPU
inputs. There is no graphics processor (GPU) stage.

## Units of work

- An **experiment** fixes the tool and library revisions, input database,
  API list, execution limits and study settings. A **configuration** selects
  a workflow, search policy and budget from the
  [comparison design](nabla_fuzz.md#fr-6--reproducible-comparisons).
- A **seed** initializes the random choices of one repetition. An **item**
  is one configuration, seed and API within an experiment. Its identity
  never includes the CPU number, process ID or range.
- A **source** contains the generated function and concrete inputs. A
  **mutant** changes how an input is stored (its representation) while
  preserving its logical values. A **case** tests one original or one
  mutant, including the automatic differentiation (AD) checks that compute and compare
  derivatives. A gradient collects the derivatives of a scalar with respect
  to its inputs. A second-order check differentiates a gradient function.
- A **worker** is an isolated process testing one item. A **checkpoint**
  is the saved state for resuming work. A **commit** makes one unit of
  progress durable, so that a restart can identify it exactly once.
  **Replay** reconstructs a selected case for verification outside the run.
- A **fingerprint** is a short identifier computed from content. Use it
  to check that workers read the same data. A **range supervisor** is the
  process that launches workers and collects their results for one range.

## FR-1 — Select a range from a fixed list

The proposed command-line interface extends `mirage` with `nabla-fuzz`.
It leaves the upstream scripts unchanged. Select one repetition per
invocation. In normal runs process each configuration assigned by the
experiment in recorded order, with a fresh worker per item.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--list-apis` | off | Freeze or read the list, print one-based index and API name for all entries, then exit before testing. |
| `--api-start I` | 1 | First API to include |
| `--api-end J` | Number of APIs | Last API to include |
| `--num K` | 1000 | Positive integer generation-attempt cap per API, independent of the representation search budget |
| `--seed S` | 42 | Nonnegative integer repetition seed |
| `--output DIR` | `results/nabla_fuzz` | Shared experiment root for the cooperating processes |

Read the sorted `torch.*` names returned by
[TorchDatabase.get_api_list](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L160-L177).
Save the numbered names, database identity and a content fingerprint
in `api_list.json`. Number the complete list before checking for inputs
or support. A failed or unsupported API keeps its position.

Validate `1 <= I <= J <= N` for a nonempty list of length `N`. A singleton
selects one API. Either bound can be omitted. Reject empty or duplicate
lists, non-integers, invalid limits and list mode combined with a range.
Print the offending setting and exit with an error before claiming work.
Never truncate an invalid range. Missing inputs are item outcomes.

Freeze the plan in `experiment.json` before running. Include the list
fingerprint, database snapshot, revisions, settings, allowed repetitions,
configuration names and order, sampling assignments and resource limits.
A new root defaults to a native CPU run for the selected seed. For a paired
study prepare the complete plan first. Listing alone fixes only the list.
Publish each shared file once using exclusive creation of the finished
file. Concurrent initializers must compare against the winner. Reject an
unknown configuration, unlisted seed, changed list or mismatched settings.
Changing only the partition does not change the experiment.

### Example with four CPUs

For a list of 1,094 APIs, the following invocations cover each index once.
Use a shared output root and allocate one CPU to each range.

```sh
mirage nabla-fuzz --list-apis || exit 1
mirage nabla-fuzz --api-start 1   --api-end 274  --seed 42 &
first=$!
mirage nabla-fuzz --api-start 275 --api-end 548  --seed 42 &
second=$!
mirage nabla-fuzz --api-start 549 --api-end 821  --seed 42 &
third=$!
mirage nabla-fuzz --api-start 822 --api-end 1094 --seed 42 &
fourth=$!
status=0
for pid in "$first" "$second" "$third" "$fourth"
do
    wait "$pid" || status=1
done
exit "$status"
```

For `n > 0` CPUs, start `m = min(n, N)` processes. Let `q, r = divmod(N, m)`
be the quotient and remainder. Give each of the first `r` processes
`q + 1` consecutive APIs and each remaining process `q`. Start the next
range at the preceding end plus one. This balances counts. Record elapsed
times to reveal unequal workloads. Check each process's exit status and
reconcile missing items before reporting completion.

## FR-2 — Own each item once

1. Claim every selected item before starting the range. Use exclusive
   per-item ownership on the shared filesystem, with the machine, process
   identity and launch token (a unique identifier for this launch). Claim
   in stable order. On a conflict release only this launch's claims and
   reject the range. Never rely on the directory name to detect overlap.
2. Reuse completed items without re-executing them. Locate existing
   progress by item across earlier range directories. Resume an unfinished
   item only after verifying the prior owner has stopped. Deny writes from
   obsolete owners. If ownership or filesystem guarantees are uncertain,
   stop and report the affected items.
3. Process APIs sequentially per range. Run one isolated child at a time
   with one CPU thread for PyTorch and its numerical libraries. Set thread
   limits before imports. Keep input material, working directory, temporary
   files and random states isolated. Restrict generated code to its own
   materials and resource limits. Keep database access in the trusted
   generator. Never expose credentials to generated programs.
4. A **primary** is the input tensor chosen for change. Start a fresh
   engine and adapter per item. Preserve the study's
   [source and primary order](nabla_fuzz.md#fr-6--reproducible-comparisons)
   and [feedback order](representation_mutation_engine.md#fr-3--search-and-retention)
   within it. Neither ownership nor the number of processes changes a
   seed or decision.
5. Apply the [recorded time limit](nabla_fuzz.md#end-to-end-comparison).
   On termination close out the active case as interrupted with the
   available evidence. Distinguish a process crash, timeout, infrastructure
   failure and an expected target exception. A time limit ends the item.
   Do not reset its budget on restart. Continue with independent items.
   Return a nonzero exit status for incomplete work or infrastructure
   failures. A recorded discrepancy alone does not fail the command.

## FR-3 — Keep NablaFuzz summaries and separate case counts

Each process writes its own range directory. Use a private working directory
for temporary scripts and the native filter. Only the range supervisor
publishes summary files. A **segment** is the part of an item's history
written by one launch. A later launch that inherits only part of an earlier
range writes a new segment referring to prior commits. Never let separate
processes update an old shared summary. Publish only one authoritative
sequence per item.

```text
results/nabla_fuzz/
  experiment.json
  api_list.json
  <configuration>/<seed>/<start>-<end>/
    log.txt  log.csv  time.csv
    temp.py  crash.log  test-run-crash.txt  test-run-timeout.txt
    run-crash/  run-timeout/
    <api>/
      cases.jsonl  progress.json  progress.previous.json
      grad-rev-fwd/  grad-nd/  status-rev/  status-fwd/
      value-rev/  value-fwd/  grad/  ro-value/  ro-jacobian/
      evidence/<case-id>/
        metadata.json  mutation.json  inputs.pt  observations.pt
```

Create optional files only when needed. Use the upstream
[summary rules](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L185-L265)
and [batch driver names](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L83-L144).

| Output | Contract |
| --- | --- |
| `log.txt` | Three lines per completed API. Write name, nonzero first-order counts and nonzero second-order counts. |
| `log.csv` | One headerless comma-separated row per completed API. Write name and both sets of 18 integer counts, including zeros, in [ResType order](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/constant/returntypes.py). Never add Mirage columns. |
| `time.csv` | API name and elapsed worker seconds per terminated item, including timeouts and crashes. Account separately for filtering and recovery. |
| `temp.py` | Replace the active program before risky execution. Record its case ID, order and fingerprint in progress. Invalidate it before moving on. Never attach a previous program to a crash. |
| Process failures | Write API names to the corresponding crash or timeout list. Keep the verified active program in `run-crash/` or `run-timeout/` when available. Save diagnostics in `crash.log`. Record missing evidence explicitly. |

Count one native label once. For a pair, count equal labels once,
merge `REV_STATUS` and `FWD_STATUS` into `STATUS`, otherwise count each
non-`SKIP` label. A standalone `SKIP` counts. Preserve the upstream
repeated status condition, so two distinct value failures stay separate.
For example, `(PASS, ND_GRAD)` contributes two counts for one case.
Keep the raw pair before counting. Never derive case totals, clean passes
or unique defects by summing classification columns. Partial items remain
visible separately from complete summaries.

## FR-4 — Retain compact results and reproducible exceptions

### One line per case

Use `cases.jsonl`, one structured JSON object per committed case. Write
one line for a success, including when both derivative orders pass.
Do not persist a program in `pass/` or `all/` for each success. Store
common metadata once. A compact identifier may refer to shared material
only when the reference remains resolvable after recovery and cleanup.

- Identify the item, stable case ID, source and generation index, original
  or mutant, reference ID, program, input and random-state references.
  Link second-order material separately under the parent case.
- Reference the primary, ordered transformation path, attempt, concrete
  parameters and reconstruction data. Keep the observed representation
  fingerprint and whether it survived at the target in each mode.
- Preserve raw first- and second-order labels, gates, applicable mode
  results, observation fingerprints, call counts, elapsed and CPU time,
  exclusions, failure reasons and representative ID when applicable.
  Keep the [Representation Oracle](oracle.md) decisions comparing outputs
  and derivative matrices across representations separate from native labels.
- Commit coverage and search costs once per primary, including zero-result
  searches. Record generation failures and exclusions without inventing a
  completed test. Link later filter and review outcomes by case ID without
  duplicating or silently changing a committed case.

Measure mean success-line size against a prototype goal of 256–512 bytes.
Report input storage, shared records, indexes, temporary files, checkpoints,
evidence, total bytes written and peak disk use separately. Preserve required
evidence even if the goal is missed.

### Filter before grouping

The [native filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L283)
reads every file without the `diff-` prefix in four gradient directories and
resets its summary files. Stage **all** applicable programs in a private
temporary tree, including duplicates, under `grad-rev-fwd/`, `grad-nd/`
and both counterparts under `grad/`. Keep unrelated files and metadata
outside those directories. Restore the correct inputs and the
[copying behavior](nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying)
for every filter call. Associate each filename with its case and order.
Keep the generated native program format, including its final input list.
A program that redraws values needs the saved reconstruction data.

Run the filter in isolation. Preserve `torch-filter.log`, the four
`filter-*.csv` summaries and per-candidate decisions, including timeout
and failure. The upstream script uses an in-process call. Record any added
filter time limit as a study setting on both sides. Publish the summaries
only for the corresponding completed filter batch. A retry uses a new
working directory and the same committed cases.
Keep raw labels even for filtered candidates. Remove redundant temporary
programs only after their decisions and replay references are durable.

### Representative evidence

Group recurring symptoms using the [review policy](oracle.md#fr-4--review-and-attribution).
Keep distinct signatures separate even for one API. Preserve counts, first
and last occurrence, case IDs and every detecting check. Assign groups in
stable case order, independent of worker completion order.

- Keep a representative `.py` per signature under the upstream
  [category names](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L108-L157).
  Use `grad/` for second order and `ro-value/` or `ro-jacobian/` for the
  additional checks. Link multiple detections to shared evidence.
- Store settings, program identity, input and random state, concrete
  transformations, original and changed argument states at entry, relevant
  attempt traces, values, derivatives and verdicts under `evidence/<case-id>/`.
  Use binary tensors only when necessary. Include a replay entry point
  through `NablaFuzzAdapter.replay` and verify it independently. A script
  alone cannot recover a changed memory layout or a regenerated input.
- Preserve a reproducible audit sample of successes, exclusions, filtered
  results and grouped repeats. Select by stable IDs under a recorded
  sampling rule established before the run. Keep full evidence for these
  samples and confirmed findings, including a minimized reproduction for
  each confirmed cause. Count replay and review costs separately.

## FR-5 — Resume with two checkpoints

Use `progress.json` and `progress.previous.json` for the newest and preceding
valid checkpoints per active item. A **journal** is the temporary sequence
of changes since the last checkpoint. Bound it by rotating at a recorded
size or work interval, including during a long search.

1. Before an irreversible step, identify the current source, case, path
   or filter job in the journal. Preserve each validated group and its
   [replay data](representation_mutation_engine.md#fr-4--reconstruction-and-recovery)
   before backtracking. Keep active search evidence until the adapter has
   processed the groups. Record incomplete traces explicitly.
2. Save the item and plan identity, next work position, spent budgets,
   pending groups, source and random states, search decisions, last valid
   learning snapshot, coverage, counts, committed file lengths and pending
   filter work. Restore learning only at a valid boundary. During a
   primary, retain the preceding snapshot and ordered committed decisions.
   Never feed an interrupted path back into learning.
3. Write and flush data first. Publish a complete commit record with the
   covered case IDs and file lengths. Write and verify a replacement
   checkpoint before atomically rotating the files. Keep a valid generation
   throughout rotation. Retain journal entries and referenced material
   needed by either generation. Reclaim older data only after verifying
   both recovery points. Stop safely if the next commit cannot fit.
4. Recover the newest verified checkpoint, falling back to the preceding
   one and durable journal commits. Ignore torn records and uncommitted
   tails. A complete-looking line alone proves no commit. Verify identities,
   required files and counts. Stop on ambiguity or loss of both recovery
   points. Never silently restart from an empty state.
5. Keep the last known evidence of an interrupted call. Do not count a
   pass or infer an exact call total. Mark observed costs as lower bounds.
   Resume remaining work only where the budget and state allow it.
   Regenerate summaries from committed records, so repeated merges never
   duplicate a row. At completion retire temporary recovery state after
   verifying replay references, counts and the final item status.

## Acceptance criteria

| Requirement | Scenario and observable result |
| --- | --- |
| FR-1 | On five names, default selects 1–5, start 3 selects 3–5, end 2 selects 1–2 and 4–4 selects one. List mode launches no tests. Reject 0, 6, reversed bounds, fractions, empty lists and changed snapshots. |
| FR-1–2 | Split five APIs over two CPUs as 1–3 and 4–5. The second API has no inputs. The third retains index 3. A concurrent claim for 3–4 fails before testing. More CPUs than APIs launch no empty ranges. |
| FR-2 | Compare a complete single-process run with the same work split over CPUs. Match case IDs, proposals, observations, counts and decisions when no resource limits intervene. Change the partition after interruption. Completed items remain counted once. |
| FR-3 | Check three lines, 37 fields and elapsed time against the upstream writer. A mixed label pair contributes two counts and one case. Two simultaneous crashes retain the correct programs. A failure before program creation cannot inherit stale evidence. |
| FR-4 | Two occurrences of one signature receive two filter decisions and one representative. A different signature on the same API gets its own evidence. Verify a sampled success, a changed layout and a second-order failure by replay. |
| FR-5 | Interrupt after a validated group, after data flush, during rotation and during filtering. Recover committed work once. Test a damaged current checkpoint, missing replay data and both checkpoints corrupt. Compare the next search decision and aggregate counts with an uninterrupted run where recovery is possible. |

Before scaling out, pilot all paths above. Compare phase times for generation,
search, native calls, comparison, filtering and persistence. Report CPU time,
peak memory, disk costs, measured throughput and incomplete items by range.
Reconcile results against every scheduled item, including APIs with no cases.
