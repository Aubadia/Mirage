# Parallel Execution

Review draft. Split [NablaFuzz](nabla_fuzz.md) tests across CPUs by
target function, method or module (API). All comparisons run on CPU.

## Units of work

- An **experiment** fixes the environment, database, APIs, limits and
  [configurations](nabla_fuzz.md#fr-6--reproducible-comparisons) (workflow,
  search policy and budget). A **seed** initializes one repetition.
- An **item** is one configuration, seed and API within an experiment.
  Its identity is independent of CPU, process and range.
- A **range supervisor** launches isolated processes (**workers**) to
  test items and collects results. Each **case** tests one generated
  program and input (a **source**) or one equal-valued change to its
  storage representation (a **mutant**). See [NablaFuzz terms](nabla_fuzz.md#terms-and-scope)
  for derivative checks.
- A **fingerprint** identifies content. A **commit** makes progress durable.
  A **checkpoint** saves state for recovery. **Replay** reconstructs a case
  for verification outside the run.

## FR-1 — Select a range from a fixed list

The proposed `mirage nabla-fuzz` command runs one repetition, processing
assigned configurations in recorded order. Upstream scripts stay unchanged.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--list-apis` | off | Freeze or read the list, print one-based index and API name for all entries, then exit before testing. |
| `--api-start I` | 1 | First API to include |
| `--api-end J` | Number of APIs | Last API to include |
| `--num K` | 1000 | Positive integer generation-attempt cap per API, independent of the representation search budget |
| `--seed S` | 42 | Nonnegative integer repetition seed |
| `--output DIR` | `results/nabla_fuzz` | Shared experiment root for the cooperating processes |

1. Save the sorted `torch.*` names from
   [TorchDatabase.get_api_list](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L160-L177),
   indices, database identity and fingerprint in `api_list.json`. Number
   all entries before checking support or inputs. Never renumber failures.
2. Require integer bounds `1 <= I <= J <= N` for `N` entries. Either
   bound may default. Reject empty lists, duplicates, invalid limits and
   listing with range arguments. Report the offending setting and exit
   before claiming work.
3. Freeze `experiment.json` before testing. Include the list fingerprint,
   database snapshot, revisions, settings, allowed seeds, configuration
   names and order, native dependencies and resource limits. A new root
   defaults to native CPU testing for the selected seed. Paired studies need
   a prepared plan. For the [formal evaluation](nabla_fuzz.md#search-configurations),
   schedule one native item before C1–C5 per API and seed. Bind all five
   to the same immutable committed source sequence, including a verified
   partial sequence after timeout. Record missing dependencies and stop
   dependent work if identity or completeness of the sequence is uncertain.
   Listing freezes only the list.
4. Publish each complete file once by exclusive creation. Concurrent
   initializers must match the published files. Reject unlisted seeds,
   unknown configurations and changed lists, database snapshots or settings.
   Allow repartitioning.

### Example with four CPUs

For 1,094 APIs, assign one CPU per range with a shared output root.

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

For `n > 0` CPUs set `m = min(n, N)` and `q, r = divmod(N, m)`. Assign
consecutive ranges of `q + 1` APIs to the first `r` processes and `q` to
the rest. Record elapsed times to expose uneven workloads. Check every exit
status and reconcile missing items.

## FR-2 — Own each item once

1. Before testing, claim every item exclusively in stable order on shared
   storage. Record machine, process and unique launch ID. On conflict,
   release only this launch's claims and reject the range.
2. Find prior progress by item across ranges. Skip completed items.
   Verify the prior owner stopped and prevent stale writes before resuming.
   If ownership or filesystem guarantees are uncertain, stop and report.
3. Run one fresh worker per item, sequentially within a range. Limit
   PyTorch and numerical libraries to one CPU thread before imports.
   Isolate inputs, working directory, temporary files and random states.
   Restrict generated code to its own materials and resource limits,
   without credentials. Only the trusted generator accesses the database.
4. A **primary** is the input tensor selected for change. Start a fresh
   engine and adapter per item. Preserve seeds, decisions,
   [source and primary order](nabla_fuzz.md#fr-6--reproducible-comparisons)
   and [feedback order](representation_mutation_engine.md#fr-3--search-and-retention)
   across partitions.
5. Enforce the [safety limits](nabla_fuzz.md#shared-native-stream) across
   restarts. Accumulate elapsed time per item as the union
   of actual work intervals across launches, including recovery and
   durable writes. Count overlapping work once. Exclude downtime and
   report it separately. Never reset the budget or infer missing time.
   Timeout ends the item. Mark interrupted cases with surviving
   evidence. Distinguish crashes, timeouts, infrastructure failures and
   expected exceptions. Continue independent items. Exit nonzero for
   incomplete work or infrastructure failures. A discrepancy alone does
   not fail the command.

## FR-3 — Keep NablaFuzz summaries and separate case counts

Each range has a private directory. Only its supervisor publishes summaries.
A **segment** records one launch's contribution to an item. After splitting
a previous range, link new segments to prior commits without editing old
summaries. Maintain one committed sequence per item.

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
| `log.txt` | Three lines per completed API. Name, then nonzero first- and second-order counts on separate lines. |
| `log.csv` | One headerless row per completed API. Name and 18 counts per order including zeros in [ResType order](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/constant/returntypes.py). No extra columns. |
| `time.csv` | API and elapsed worker seconds per terminated item, including crashes and timeouts. Report filtering and recovery separately. Include recovery in FR-2 elapsed time. |
| `temp.py` | Before execution replace the active program and record case ID, order and fingerprint in progress. Invalidate before advancing. |
| Process failures | List the API in the crash or timeout file. Save diagnostics in `crash.log` and the verified program in `run-crash/` or `run-timeout/`. Flag missing evidence. |

Preserve raw labels. Count single or identical labels once, including
`SKIP`. Merge `REV_STATUS` and `FWD_STATUS` into `STATUS`. Otherwise count
each non-`SKIP` label, including distinct value failures. `(PASS, ND_GRAD)`
counts twice for one case. Never sum columns to infer cases, clean passes
or defects. Report partial items separately.

## FR-4 — Retain compact results and reproducible exceptions

### One line per case

Write each committed case as one line in `cases.jsonl`, covering both
derivative orders. Keep shared data once with references valid after
recovery and cleanup. Omit per-success scripts in `pass/` and `all/`.

| Group | Fields or references |
| --- | --- |
| Identity | Item, stable case ID, source, generation index, original or mutant, reference ID, program, inputs, random state and separate second-order material |
| Mutation | Primary, ordered path, attempt, parameters, reconstruction data, observed representation fingerprint and survival per mode |
| Results | Raw labels and eligibility by order, mode results, observation fingerprints, separate [Representation Oracle](oracle.md) decisions, exclusions, failure reasons and representative ID |
| Cost | Calls, elapsed time and CPU time |

Commit coverage and search costs per primary, even with zero results.
Record generation failures and exclusions separately from completed tests.
Link later [reference decisions](oracle.md#fr-2--pair-selection-and-execution),
filter and review decisions by case ID without rewriting cases.

Target **256–512 bytes** per success on average without dropping evidence.
Report inputs, shared records, indexes, temporary files, checkpoints,
evidence, total writes and peak disk use separately.

### Filter before grouping

The [native filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L283)
resets summaries and reads every file except those prefixed `diff-`.

1. Stage **all** candidates, including duplicates, in private
   `grad-rev-fwd/`, `grad-nd/` and matching directories under `grad/`.
   Keep metadata and unrelated files elsewhere. Map filenames to case and
   order. Preserve native programs and their final input lists.
2. Isolate the filter because it runs generated code in-process.
   Restore inputs and [copying behavior](nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying)
   for every call. Document any added time limit for both sides.
   Retry the same committed cases in a fresh directory.
3. Retain raw labels, `torch-filter.log`, four `filter-*.csv` summaries and
   individual decisions, including timeouts and failures. Publish summaries
   only for completed batches. Remove redundant scripts only after committing
   decisions and replay references.

### Representative evidence

Apply the [review policy](oracle.md#fr-4--review-and-attribution) in stable
case order. For each distinct symptom pattern (signature), retain counts,
first and last occurrences, case IDs and detecting checks.

- Keep one `.py` per signature under the [native categories](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L108-L157),
  `grad/` for second order or `ro-value/` and `ro-jacobian/` for Mirage.
  Share evidence across detections.
- In `evidence/<case-id>/`, save settings, program identity, inputs, random
  state, transformations, both argument states at entry, relevant traces,
  values, derivatives and verdicts. Store binary tensors only as needed.
  Provide and independently verify `NablaFuzzAdapter.replay`.
- Keep full evidence for confirmed causes and a reproducible audit sample
  of successes, exclusions, filtered cases and grouped repeats. Predefine
  sampling by stable ID. Minimize each confirmed reproduction. Account for
  replay and review separately.

## FR-5 — Resume with two checkpoints

Keep the latest two valid checkpoints per active item in `progress.json`
and `progress.previous.json`. A **journal** records changes since the
last checkpoint. Rotate at a recorded size or work interval even mid-search.

1. Before irreversible work, journal the current source, case, path or
   filter job. Follow [engine recovery](representation_mutation_engine.md#fr-4--reconstruction-and-recovery)
   for validated groups, replay data and learning. Flag incomplete traces.
2. Save item and plan IDs, next position, spent budgets, pending groups, source
   and random states, search decisions, coverage, counts, committed lengths
   and filter backlog. Preserve work interval evidence, downtime, provisional
   snapshots and [sealed call limits](oracle.md#fr-2--pair-selection-and-execution).
   Preserve frozen candidate lists and pending selections.
   Keep durable selection evidence and required snapshots until the
   verdict commits.
   Keep the reference ID, verdict and [first commit time and call count](oracle.md#fr-2--pair-selection-and-execution)
   together by case, check and mode. Retain the preceding learning snapshot
   and ordered commits until the next valid primary boundary.
3. Flush data before committing case IDs and file lengths. Verify the new
   checkpoint before rotating atomically. Keep one valid generation during
   rotation and all material needed by either generation. Verify both before
   reclaiming older data. Stop safely if the next commit cannot fit.
4. Restore the newest valid checkpoint, falling back to the previous one.
   Apply subsequent durable journal commits. Ignore torn records and
   uncommitted data, even complete lines.
   Verify identities, files and counts. Stop on ambiguity or loss of both
   checkpoints.
5. On every recovery and at execution end, inventory all expected RO
   checks against committed verdicts, including cases with no recorded
   selection yet. Reuse each first commit unchanged and count it only
   once across crashes, recovery and replay. For each unfinished check
   with sufficient durable observations and selection evidence, restore
   the frozen order, apply
   [Oracle FR-2 and FR-3](oracle.md#fr-2--pair-selection-and-execution)
   and durably commit the result, including mismatches, even after budget
   expiry. Use the actual first commit time and call count. Keep
   unresolved candidates pending and identify missing evidence explicitly.
   Record reasoned skips for established ineligibility. Never infer missing
   observations, repeat target calls or extend execution limits.
6. Preserve interrupted calls as incomplete, with costs as lower bounds.
   Resume only within remaining budgets and valid state. Rebuild summaries
   from commits without duplicate rows. Verify replay references, counts
   and final status before retiring temporary state.

## Acceptance criteria

| Requirement | Scenario and observable result |
| --- | --- |
| FR-1 | For five APIs, verify default 1–5, start 3 → 3–5, end 2 → 1–2, singleton 4–4 and listing without tests. Reject 0, 6, reversed or fractional bounds, empty or changed lists and changed database snapshots. |
| FR-1–2 | Split 1–3 and 4–5. API 2 lacks inputs, API 3 keeps its index. Reject overlap 3–4 before testing. Excess CPUs get no empty ranges. |
| FR-2 | When no limits intervene, splitting preserves case IDs, proposals, observations, counts and decisions. Repartition after interruption without double counting. |
| FR-1–2 | Repartition after native completion. Verify five searches reference one unchanged native sequence per API and seed. Reject changed source identity. Preserve local budgets and count shared calls once in actual totals. |
| FR-3 | Compare three lines, 37 fields and elapsed time against the upstream writer. `(PASS, ND_GRAD)` counts twice for one case. Simultaneous crashes keep separate programs. Early failure cannot inherit a stale program. |
| FR-4 | Two hits on one signature yield two filter decisions and one representative. Keep a second signature separate on the same API. Replay a sampled success, changed layout and second-order failure. |
| FR-5 | Interrupt after validation or flush, during rotation or filtering. Corrupt the current checkpoint or both. Test missing replay data. Where recoverable, match uninterrupted counts and next decision. |
| FR-5 | Crash after committing all required observations and selection evidence but before committing the verdict. Recover a mismatch after the time cutoff and retain it once. Verify unavailable and no denominator entry at the earlier cutoff. Crash just after commit and repeat recovery and replay. Verify unchanged first commit values and counts. With insufficient observations or an unresolved higher priority, verify the recorded gap or pending selection and no invented verdict or target call. |

Pilot these scenarios before scaling. Time generation, search, native calls,
comparison, filtering and persistence. Report CPU time, peak memory, disk
cost, throughput and incomplete items by range. Reconcile all scheduled
items, including APIs without cases.
