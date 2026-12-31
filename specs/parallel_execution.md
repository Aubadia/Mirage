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

The proposed `mirage nabla-fuzz` command runs one repetition on one
assigned range. Upstream scripts stay unchanged.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--list-apis` | off | Freeze or read the list, print one-based index and API name for all entries, then exit before testing. |
| `--api-start I` | 1 | First API to include |
| `--api-end J` | Number of APIs | Last API to include |
| `--num K` | 1000 | Positive integer attempt cap per API for Native and per batch for Extended, independent of the representation search budget |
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
   a prepared plan. For the [formal evaluation](nabla_fuzz.md#formal-evaluation-plan),
   use seeds 42, 43 and 44, each with Native, C1–C5, A1–A6 and
   NablaFuzz-Extended per API. Freeze the dependency rules up front.
   Bind dependent items to the frozen choice without editing the plan.
   Formal runs require the default or explicit `--num 1000`. Reject
   other values before claiming work. Informal plans may freeze a
   different positive K. It fixes the batch length for that plan.
   Listing freezes only the list.
4. Publish each complete file once by exclusive creation. Concurrent
   initializers must match the published files. Reject unlisted seeds,
   unknown configurations and changed lists, database snapshots or settings.
5. Assign disjoint consecutive ranges covering the list per seed, one
   supervisor per participating node. Record assignments and check every
   exit status. Repartition unfinished work only after FR-2 handoff.
   Never draw work from another node's range.
6. Set `workers_per_node` in `experiment.json` to a positive integer
   (default 1). This caps concurrent items. Verify the
   [resource policy](execution_environments.md#fr-3--pair-executions-within-a-baseline)
   before claims. Reject invalid or infeasible settings with the requested
   limit and available capacity. Never silently reduce the cap. Concurrent
   seeds on one host must use disjoint physical cores, including supervisors.
   Verify each separate allocation against its own quotas.

### Example with four CPUs

With four allocated physical cores, reserve one for supervision and set
`workers_per_node` to 3 in the prepared plan. For a five-API list, run
the following on one node and assign 4–5 to another under the same plan.

```sh
mirage nabla-fuzz --list-apis || exit 1
mirage nabla-fuzz --api-start 1 --api-end 3 --seed 42
```

## FR-2 — Own each item once

1. Before testing, claim every item exclusively in stable order on shared
   storage. Record machine, process and unique launch ID. On conflict,
   release only this launch's claims and reject the range. Fence every
   commit and publication with the current ownership token so superseded
   launches cannot write. Hold claims through final publication and shutdown.
2. Find prior progress by item across ranges. Skip completed items.
   Verify the prior owner and descendants stopped before transfer.
   If ownership or filesystem guarantees are uncertain, stop and report.
3. Maintain a node-local ready queue of at most `workers_per_node` items.
   Whenever a slot is idle, refresh the queue from all ready pending
   items in the range, including resumable work. Fill free slots by
   API index then recorded configuration order.
   Mark the item running before dispatch. Reap the whole process tree
   before reusing a slot. Start a fresh worker process per item launch.
   Isolate inputs, working directory, temporary files and random states.
   Restrict generated code to its own materials and resource limits,
   without credentials. Only the trusted generator accesses the database.
4. A **primary** is the input tensor selected for change. Start a fresh
   engine and adapter per item. Preserve seeds, decisions,
   [source and primary order](nabla_fuzz.md#fr-6--reproducible-comparisons)
   and [feedback order](representation_mutation_engine.md#fr-3--search-and-retention)
   regardless of dispatch or completion order. Keep sampling, learning,
   candidate lists, native gates and [Oracle selection](oracle.md#fr-2--pair-selection-and-execution)
   local to each item. Restore only its own state on resume.
5. Enforce the [safety limits](nabla_fuzz.md#shared-native-stream) across
   restarts. Native and each Extended batch have 800 seconds
   including initialization and generation. Also enforce the
   [cumulative CPU limit](nabla_fuzz.md#rq5--equal-cpu-hour-efficiency)
   across Extended batches. Only a full batch of K attempts including
   failed and repeated draws with verified continuation, completed
   filtering, no timeout and remaining CPU permits a fresh 800 seconds.
   Preserve the current batch clock across launches. After main timeout
   finish required filtering and stop the item without another batch.
   Each search has the common predeclared safety timeout.
   Accumulate elapsed time per item as the union
   of actual work intervals across launches, including recovery and
   durable writes. Count overlapping work once. Exclude queue waits and
   downtime and report both separately. Never reset the budget or infer
   missing time.
   A main safety timeout stops generation or search and its associated
   testing. Still filter committed candidates under FR-4. Reporting
   cutoffs determine credit independently of both phases.
   Mark interrupted cases with surviving
   evidence. Distinguish crashes, timeouts, infrastructure failures and
   expected exceptions. Continue independent items. Exit nonzero for
   incomplete work or infrastructure failures. A discrepancy alone does
   not fail the command.
6. On allocation warning, stop dispatch immediately. Quiesce active items
   at safe boundaries, persist FR-5 state and confirm shutdown before
   releasing claims. Verify warning delivery to the supervisor when
   configured. [Slurm](https://slurm.schedmd.com/sbatch.html) sends no
   advance signal by default. Treat allocation expiry or a forced stop
   during draining as interruption. Recover under FR-5 with only verified
   remaining budgets. Allocation loss alone never implies item timeout.

### Readiness and shared cost

Generate the shared originals and execute them once per API and seed.
Release C1–C5 together only after verifying and sealing the ordered
[shared native stream](nabla_fuzz.md#shared-native-stream), including
committed observations and native filter decisions. Bind each search to
that immutable fingerprint. Accept a verified prefix after native timeout.
Record gaps and block only dependents if the sequence cannot be verified.
Ready searches can overlap each other and other APIs. Hold A1–A6 until
[selection](nabla_fuzz.md#selection-before-transfer) and verify the same
stream before release. Hold Extended until its CPU budget and start mode
are verified. Its batches belong to one item with one continuing ledger.
Never rerun originals to fill gaps.

Charge native work `B` once in native and search totals `B + sum(extra_i)`. Attribute
`B + extra_i` per configuration, including filtering and partial work.
Prefix only attributed counters as in [NablaFuzz reporting](nabla_fuzz.md#research-questions-and-required-reporting).
Preserve local clocks, calls and verdict commits. Account separately for
new Extended work, including the full cost of an independent start.

## FR-3 — Keep NablaFuzz summaries and separate case counts

Each range has a private directory. Only its supervisor rebuilds and
atomically publishes range summaries and failure lists from verified commits
in API index and case order. Workers never append to shared outputs.
A **segment** records one launch's contribution to an item. After splitting
a previous range, link new segments to prior commits without editing old
summaries. Maintain one committed sequence per item.

```text
results/nabla_fuzz/
  experiment.json
  api_list.json
  <configuration>/<seed>/<start>-<end>/
    log.txt  log.csv  time.csv
    crash.log  test-run-crash.txt  test-run-timeout.txt
    run-crash/  run-timeout/
    <api>/
      launches/<launch-id>/  # private logs and crash or timeout evidence
      cases.jsonl  progress.json  progress.previous.json
      grad-rev-fwd/  grad-nd/  status-rev/  status-fwd/
      value-rev/  value-fwd/  grad/  ro-value/  ro-jacobian/
      evidence/<case-id>/
        metadata.json  mutation.json  inputs.pt  observations.pt
```

Keep active `temp.py`, logs and failure captures in a private workspace per
item and launch. Archive required diagnostics under that launch and project
verified failure programs to the native range paths without collisions.
Share the read-only SIF and frozen corpus by reference across trusted
processes. Stage small transient files locally where available. Pack durable
records with indexed, verifiable references. Discard scratch only after
verifying all required recovery and replay material on durable storage.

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

For [line replay](nabla_fuzz.md#rq2--framework-line-coverage), inventory
every execution unit from the campaign journal and case records before
reading replay output. Include seed controls from the frozen list.
Identify each original and mutant execution by item, draw, case, order,
phase and occurrence, including repeated calls, duplicate filter jobs
and all child processes. Retain expected profiles, entry and completion
status, CPU consumed at first recoverable commit and verified replay material
for every unit, including unsampled successes. Preserve interrupted
entries and missing evidence as gaps. Verify references survive cleanup.

Target **256–512 bytes** per success on average without dropping evidence.
Report inputs, shared records, indexes, temporary files, checkpoints,
evidence, total writes and peak disk use separately.

### Filter before grouping

The [native filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L283)
resets summaries and reads every file except those prefixed `diff-`.

1. Initially stage **all** candidates, including duplicates, in private
   `grad-rev-fwd/`, `grad-nd/` and matching directories under `grad/`.
   Keep metadata and unrelated files elsewhere. Map filenames to case and
   order. Preserve native programs and their final input lists.
2. Isolate the filter because it runs generated code in-process.
   Restore inputs and [copying behavior](nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying)
   for every call. Predeclare any separate post-run filter limit for
   both sides. Report filter time and calls separately and include them
   in cumulative work and costs, in `B` for originals and `extra_i` for
   each search. Never backfill a past time cutoff or sealed call limit.
3. Retain raw labels, `torch-filter.log`, four `filter-*.csv` summaries and
   individual decisions, including timeouts and failures. Publish summaries
   only for completed batches. A missing required filter decision prevents
   sealing the affected native stream, blocking only dependent searches.
   Continue independent APIs. Incomplete costs defer [selection and transfer](nabla_fuzz.md#selection-before-transfer).
   Remove redundant scripts only after committing decisions and replay references.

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
  replay and review separately. Sampling full audit evidence never
  reduces the line replay inventory.

## FR-5 — Resume with two checkpoints

Keep the latest two valid checkpoints per active item in `progress.json`
and `progress.previous.json`. A **journal** records changes since the
last checkpoint. Rotate at a recorded size or work interval even mid-search.

1. Durably journal the current source, case, path or filter job before
   irreversible work. Follow [engine recovery](representation_mutation_engine.md#fr-4--reconstruction-and-recovery)
   for validated groups, replay data and learning. Flag incomplete traces.
2. Save item and plan IDs, next position, spent budgets, pending groups, source
   and random states, search decisions, coverage, counts, committed lengths
   and filter backlog. Preserve work interval evidence, downtime, provisional
   snapshots and [sealed call limits](oracle.md#fr-2--pair-selection-and-execution).
   Save cumulative consumed CPU at commits, including recovery costs.
   For Extended retain batch and draw positions, sampling state, start
   mode and prefix charges across launches. Never reset the item limit.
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
   Batching must preserve write-ahead ordering. A buffered result earns
   no credit. Use the actual first durable commit time and call count
   even for grouped writes. Preserve call-limit sealing at entry to the
   next call. Without a next call, seal only after execution ends, the
   inventory is complete and all supported verdicts are durable.
4. Restore the newest valid checkpoint, falling back to the previous one.
   Apply subsequent durable journal commits. Ignore torn records and
   uncommitted data, even complete lines.
   Verify identities, files and counts. Stop on ambiguity or loss of both
   checkpoints.
   Rebuild the ordered filter batch in a fresh workspace by case ID,
   derivative order and filter job ID, retaining duplicate occurrences.
   Reuse committed decisions. Execute a pending job only with proof of
   no target entry, valid saved state and sufficient remaining budget.
   Preserve each required native call within a job. Distinguish journaled
   dispatch intent from each actual target entry. Count verified entries
   once, including interrupted calls. Never reissue an entered call.
   If entry is uncertain, stop affected work and report the gap without
   guessing a count.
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
| FR-1–2 | Split 1–3 and 4–5. API 2 lacks inputs, API 3 keeps its index. Reject overlap 3–4 before testing. Excess nodes get no empty ranges. |
| FR-1–2 | Verify default one slot and explicit three. Reject zero, fractional or excess slots, overlapping cores and insufficient memory before claims. |
| FR-2 | Hold API 1 busy. Let API 2 seal first and dispatch two searches concurrently while API 1 runs. A blocked API occupies no slot. Reverse completion order. When no limits intervene, match one-slot draws, primaries, proposals, learning, case IDs, observations, counts and verdicts. |
| FR-2–3 | Interrupt several workers on warning. Verify no new starts, durable pause and shutdown before cross-node repartition. Reject stale writes. Match ordered summaries without duplicate rows. Force termination without warning and verify FR-5 recovery, no timeout attribution and no budget reset. |
| FR-1–2 | Repartition after native completion. Verify five tuning searches reference one unchanged native sequence per API and seed. Accept a verified timeout prefix. Reject an altered stream or missing filter decisions only for dependent searches. Preserve local budgets and count shared calls and CPU costs once in actual totals. |
| FR-3 | Compare three lines, 37 fields and elapsed time against the upstream writer. `(PASS, ND_GRAD)` counts twice for one case. Simultaneous crashes keep separate programs. Early failure cannot inherit a stale program. |
| FR-4 | Two hits on one signature yield two filter decisions and one representative. Keep a second signature separate on the same API. Replay a sampled success, changed layout and second-order failure for audit. Reconcile both filter occurrences and all successes, orders and children for line replay. Reject omission of an unsampled success. |
| FR-2, FR-4 | Commit a candidate at second 799. Stop main work at 800 and perform its first required filter under the separate filter policy. Release C1–C5 only after verifying and sealing the filtered prefix. Charge filtering once in native cost and preserve earlier cutoffs. |
| FR-4–5 | Recover one batch twice. Reuse A's committed decision. For B interrupted after two verified entries, retain both once, incomplete status and lower-bound costs. Never retry B. Run C once only with proven non-entry, valid state and remaining filter budget. Publish no incomplete summary. With only intent for B and uncertain entry, stop affected work without guessing. |
| FR-5 | Interrupt after validation or flush, during rotation or filtering. Corrupt the current checkpoint or both. Test missing replay data. Where recoverable, match uninterrupted counts and next decision. |
| FR-5 | Buffer a verdict across call N+1. Verify no credit at N. Lose the batch before flush and recover from durable evidence without repeating calls. |
| FR-5 | Crash after committing all required observations and selection evidence but before committing the verdict. Recover a mismatch after the time cutoff and retain it once. Verify unavailable and no denominator entry at the earlier cutoff. Crash just after commit and repeat recovery and replay. Verify unchanged first commit values and counts. With insufficient observations or an unresolved higher priority, verify the recorded gap or pending selection and no invented verdict or target call. |
| FR-1–2, FR-5 | Verify 39 logical items per API across three seeds. With two slots run at most two concurrently. Reject A1 before selection and a duplicate A7. Repartition Extended mid-batch and verify the same next draw, CPU balance and remaining safety time. |
| FR-1–2, FR-5 | Accept omitted or explicit `--num 1000` for formal runs. Accept 500 only in an informal plan. In a formal batch after 500 attempts and 799 work seconds, reject a batch change. Restart with one second left. Draw 501 needs two seconds, so time out, filter committed candidates and stop. With 1,000 timely attempts including failures and repeats, completed filters, verified continuation and CPU left, start draw 1,001 with a fresh 800 seconds and unchanged remaining CPU. |

### Scaling pilot

Use the same small, uneven workload in separate pilot roots. Fix node
count, range assignments, ordered inputs, seeds and configurations.
Hold resources constant and record them, varying only slots and their
placement. For example, on two 56-core sockets with 512 GB installed,
reserve one core for supervision and compare 28, 56, 84 and 111 slots
where quotas allow. Verify frozen source fingerprints, completed case IDs
and timeouts at each point. Claim equal-work speedup only for matched work.

Measure verified cases per elapsed hour from first supervisor start through
last summary publication. Divide throughput relative to 28 slots by
`slots / 28` for parallel efficiency. Report it as unavailable if the
baseline is missing or its throughput is zero. For example, 56 cases in
one hour at 28 slots and the same cases in half an hour at 56 slots give
56 and 112 cases/hour, 100% efficiency and 2× speedup. If one times out
and only 55 finish in that half hour, report 110 cases/hour and 98.2%
relative efficiency. Identify the missing case and omit equal-work speedup.

Over that same window, divide CPU seconds consumed by all supervisors and
worker trees, counting each process once, by allocated physical core-seconds
across nodes. Count SMT siblings as one core. Separately divide occupied
slot-seconds by total configured slot-seconds. With 112 cores allocated for an hour
and 28 slots each using one full core throughout, ignoring supervisor cost,
CPU utilization is 25% and slot occupancy is 100%. Waiting for I/O can lower
CPU utilization while all slots remain occupied.

Choose and freeze the formal policy from useful throughput, allocated and
consumed CPU-hours, utilization, occupancy, peak memory, I/O, checkpoint
overhead, timeouts and efficiency. Document infeasible points and tradeoffs.

Time generation, search, native calls, comparison, filtering and persistence.
Report costs, throughput and incomplete items by range. Reconcile all
scheduled items, including APIs without cases.
