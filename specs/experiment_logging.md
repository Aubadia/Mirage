# Experiment logging

Review draft for **every future Mirage experiment**, including pilots, baselines,
ablations, non-NablaFuzz workloads and failed launches. Each run must retain a
durable local history **and** deliver its monitoring data to Grafana. A gap in
either obligation must remain visible even when the research succeeds.

If Grafana does not fully meet Mirage’s experiment logging or observability
needs, the agent responsible for monitoring Mirage experiments may SSH
directly into `mirage-grafana` and make necessary changes to the monitoring
system, including ingestion, queries and dashboard panels.

## Current monitor capabilities

The following facts come from the coordinator's verification. Writers append
newline-delimited JSON to separate `~/mirage-events/*.jsonl` files on the monitor
via configurable transport. `ingest.py` runs about every 15 seconds and Grafana
Mirage refreshes about every 30 seconds. Neither interval guarantees delivery.

| Data | Key | Known content |
| --- | --- | --- |
| Items | `(run, config, seed, api)` | `status` (`running`, `done`, `crash`), `host`, `gpu`, `elapsed_s`, `n_paths`, `n_new` |
| Coverage | Item key plus `n_paths` | `n_classes` |
| Finding | `record_id` | Shared fields and `oracle`, `path`, `signature` |

`ingest.py` routes on `e["type"]` (`item`, `coverage`, `finding`), reads keys
with `e[c]` and other columns with `e.get(c)`, and stores the entire event
as JSON in `extra`, including mapped fields.
Item `gpu` is an integer device index or null for CPU.
Finding `path` is text. Serialize the ordered list before binding it.

`ts` is integer epoch seconds. Upserts accept incoming `ts >=` stored `ts`,
so an older payload replayed in the same second can overwrite a newer one.
Only items populate the run dropdown. The curve averages `n_classes` by
`n_paths` for `bandit`, `random`, `greedy` and `unguided` only.

## Proposed contract

Everything below requires human review. The trusted experiment controller
owns local recording. A trusted exporter derives monitor rows from that
history. Neither changes the [component interfaces](architecture.md#shared-contracts).

### FR-1 — Identify the work

Before acceptance, the trusted submitter must exclusively commit a globally
unique `run`, request ID, sanitized plan reference, submission time, access
scope and recovery location to a durable submission journal with independent
capacity under `/work/asciibase64/`. Reserve space for a failure record.
Apply FR-2 protections. If this fails, reject without dispatch. Resolve
submission retries by request ID.

After acceptance, create the run directory before dispatch. On failure,
commit the observed error code, time, attempt and stable failure event ID
in the submission journal. After storage recovery, reconcile accepted requests
against local and monitor history. Restore the same zero-item failure once
on each side. Without failure evidence report a gap.

Freeze a manifest with the workload inventory, real
baseline and configuration names, units, metric definitions, budgets and
references to code revisions, environment, data, settings, seeds and replay
material. Preserve native identifiers and [replay evidence](architecture.md#oracle-boundary-and-replay).
Reuse the run and logical unit only for verified continuation of the same
plan. Give independent repeats new runs, even with identical settings.

Assign each launch or resume a fresh attempt ID linked to its predecessor.
Record Slurm job, array task, restart and placement when applicable. Allocate
a unique writer ID by exclusive reservation across runs and restarts. Give
each writer a private local segment and a distinct monitor filename, including
after handoff. Never share an append stream. Identify each event by run,
writer and increasing sequence. Bind it to run or unit scope, attempt, observation time,
source commit or lifecycle transition and schema version. Preserve identifiers
on delivery retries. Persist a globally unique finding `record_id` per source
occurrence, check and mode across retries. Repeated symptoms may share a signature.

### FR-2 — Commit locally first

1. Preflight durable space, access, ownership and recovery guarantees under
   `/work/asciibase64/<run>/`. Retain the manifest, per-writer JSONL logs,
   export ledger and reconciliation reports there, separate from the monitor
   inbox. Keep them through delivery, review and required reproducibility
   retention. Never delete on upload or discard unresolved evidence.
2. Allowlist, validate and redact fields **before local logging and again
   before transmission**, including errors and references. Exclude credentials,
   raw environment dumps, private inputs and untrusted free text. Use safe
   reason codes and opaque evidence IDs. Configure destination and transport
   outside logs and source. Verify peer and access rights. Only the exporter
   receives delivery credentials. Deny generated programs access to logs,
   handles, network and secrets under [execution isolation](execution_environments.md#fr-4--isolate-generated-programs-and-retain-evidence).
3. Record run and unit starts before dispatch, committed progress at declared
   intervals, findings as committed, each attempt end and the run outcome.
   Include validation failures before any unit exists. Distinguish completion,
   crash, timeout, cancellation, interruption, resume, exclusion and unknown
   outcome. Preserve partial work, costs, reasons and missing evidence.
4. Append complete UTF-8 JSON objects with a final newline. Flush and sync
   data before atomically publishing and syncing committed lengths, sequence
   and source position, including directory changes. Export only committed
   records. On local failure stop affected dispatch safely, protect research
   checkpoints and signal infrastructure failure through an independent
   supervisor or job exit. Never fall back to home or remote-only logging.
   A remote outage leaves a durable backlog. Continue while local durability
   and existing resource limits permit.

### FR-3 — Make every run queryable

**Required monitor extension, currently unimplemented.** Add a run index
keyed by `run` and history keyed by `(run, writer, seq)`. Ingest each committed
transition and metric once, rejecting conflicting duplicates. Store source
order, scope, attempt, observed time, status, reason, native dimensions and
named measurements with units and availability. Assign stable unit IDs unique
within the run independently of item keys. Update the index only from ordered
supervisor transitions. In Grafana query this index for a new run selector
showing latest state, history, units and metrics even for runs without items.
Apply FR-6 access controls throughout.

Require this route from acceptance through reconciliation. During outages
queue and backfill all events. Delivery remains incomplete until readback and
panel verification. Neither `extra` nor the current dropdown supplies this route.

Also export compatible legacy rows. Require complete, unique item keys across
the frozen inventory. Send all colliding units, seedless or non-API work and
unsupported measurements through the extension without synthetic items.
Preserve real configuration names. Validate non-null keys, type, timestamp
and scalar columns. Distinguish measured zero from unknown or inapplicable
values. Record reasons in history and use null only where supported.
Never infer optionality from `e.get`.

- Project active work as `running`, verified successful completion as `done`
  and actual unit crashes as `crash`. A suspect can accompany completion.
  A failed case need not crash the unit. Show interruptions and other
  unsupported states in the run view and identify stale legacy snapshots.
- For [parallel items](parallel_execution.md#fr-2--own-each-item-once),
  `elapsed_s` measures the union of work intervals across attempts, including
  recovery and durable writes, excluding queue waits and downtime. Preserve
  lower bounds separately. Never substitute CPU, upload or wall-clock age.
- Proposed single-primary mapping from the [coverage report](coverage_and_deduplication.md#fr-3--coverage-report):
  `n_paths` counts attempted paths including failures, `n_new` counts cumulative
  unique representation keys and `n_classes` counts cumulative unique classes,
  both excluding baseline novelty. Preserve construction and forward evidence
  separately. Confirm receiver semantics before using this mapping. Otherwise
  keep named metrics in the extension without summing across primaries.
  Never rename a configuration to enter the curve.
- Link each finding to its committed check, actual ordered path, signature
  and evidence. Preserve [review status](oracle.md#fr-4--review-and-attribution)
  locally. A finding alone establishes no confirmed defect.

#### Illustrative JSONL

These proposed local events use short IDs. The manifest binds unit `u1` to
`(r7, random, 42, torch.square)`. Source IDs resolve to durable records.

```jsonl
{"v":1,"run":"r7","unit":"u1","attempt":"a1","writer":"w1","seq":1,"ts":1800000000,"event":"start","source":"s1"}
{"v":1,"run":"r7","unit":"u1","attempt":"a1","writer":"w1","seq":2,"ts":1800000002,"event":"interrupted","reason":"allocation_loss","source":"s2"}
{"v":1,"run":"r7","unit":"u1","attempt":"a2","previous":"a1","writer":"w2","seq":1,"ts":1800000010,"event":"resume","source":"s3"}
```

Current-route wire examples for the resumed attempt assume the proposed
counter mapping. The extra `source_ref` is an opaque audit reference.

```jsonl
{"type":"item","run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000011,"status":"running","host":"node2","gpu":0,"elapsed_s":3,"n_paths":2,"n_new":3}
{"type":"coverage","run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000011,"n_paths":2,"n_classes":2}
{"type":"finding","run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000012,"record_id":"r7-u1-c2-value","oracle":"RO-Value","path":"[\"transpose\"]","signature":"sig7","source_ref":"s7"}
{"type":"item","run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000013,"status":"done","host":"node2","gpu":0,"elapsed_s":5,"n_paths":2,"n_new":3}
```

### FR-4 — Deliver and recover in order

1. Serialize each projected key across all writers and attempts under one
   fenced owner. Verify prior shutdown and transfer durable state before
   takeover, including the last assigned second and unsent bytes per key.
   Reject superseded owners and stale source revisions. Persist
   source order, key, payload bytes, digest and last assigned timestamp
   before sending. Fence ledger updates and sends against the current token.
   Different payloads for a key require strictly increasing
   `ts`. Wait asynchronously for a later real epoch second on ties or clock
   rollback. Keep observation and research commit times unchanged. Stop
   affected export on ambiguous ownership, history or conflicting equal times.
2. Drain committed records asynchronously with bounded timeouts, backoff
   and durable retry state. Resume after job exit from the ledger. Retry an
   uncertain append with the same identity, bytes and timestamp after checking
   remote file integrity. Seal torn streams against further writes, preserve
   evidence and resend the whole uncertain record in a fresh reserved file.
   Reconcile preceding lines too. Duplicate delivery
   must converge by key and timestamp even if files ingest out of order.
   Keep attempt history locally even when a newer snapshot supersedes a row.
3. On Slurm warning stop dispatch, save state at safe boundaries and drain
   only within available time. Never depend on a warning or final flush.
   After interruption, at close and on later audit, reconcile the manifest,
   authoritative commits, scheduler and supervisor evidence against the
   local ledger, including units never dispatched. Ignore torn and uncommitted
   tails. Restore missing events once by stable source identity, marking
   reconstruction time and provenance.
   Recover an absent terminal event only from proof. With verified allocation
   loss record interruption for unfinished work. With silence alone report a
   gap. Never overwrite newer state with a late historical event.
4. Preserve [parallel recovery](parallel_execution.md#fr-5--resume-with-two-checkpoints)
   where applicable. Research journals, results and checkpoints retain authority
   over dispatch, budgets, filtering, summaries and first verdict credit.
   Account for logging costs under existing rules. Never repeat research,
   infer missing costs, reset limits or change verdicts to repair delivery.

#### CPU accounting

Before testing, freeze the [NablaFuzz accounting boundary](nabla_fuzz.md#rq5--equal-cpu-hour-efficiency)
and shared cost allocation. Count user plus system CPU in integer nanoseconds
once across all experiment processes and threads from startup through shutdown,
including all logging, shared services, failed and partial work and recovery.
Reconcile shares to measured totals. Renaming or deferring work cannot remove
its cost. Charge shared Native work `B` once in actual totals and attribute
`B + extra_i` per search. Incomplete experiment costs block selection.

Measure separately only independent delivery outside the experiment, such as
post-release backfill retries. Record every such interval once across the
freeze boundary. Never revise budgets, the blind table or its digest for
external delivery.

### FR-5 — Verify delivery

Publish a local per-run reconciliation report by unit and event with counts,
last verified positions, evidence references, backlog age, gaps and reasons.
Keep research outcome, local completeness and remote delivery independent.

| Stage | Required evidence |
| --- | --- |
| Local commit | Verified durable record and source binding |
| Monitor append | Trusted receipt or readback matching destination, complete line and digest. A send attempt alone remains uncertain. |
| Ingestion | Authorized readback matching expected key, timestamp and values. Check latest rows and every distinct coverage key and finding ID. Mark older replaced snapshots superseded, never infer their ingestion. |
| Grafana visibility | Dated observation of the intended run, filters, time range and expected panel result, including aggregation. Dropdown presence alone proves no metric. |

Match every committed event ID, source order and payload to authorized
history readback and the Grafana history view. Supersession applies only
to legacy snapshots. Missing transitions leave delivery incomplete.

Claim verified Grafana delivery only for reconciled projections with ingestion
and applicable display evidence. Report unsupported views, missing evidence
and undelivered data explicitly. Never claim full coverage while gaps remain.
Transport, authentication, receipts, readback access, remaining field
constraints, counter semantics and additional panels require verification.

### FR-6 — Protect blind selection

Follow [selection before transfer](nabla_fuzz.md#selection-before-transfer).
Record exposure by data lineage before publication and recheck on retry.

1. **Not applicable.** Independently verified unrelated runs follow normal
   local retention and Grafana delivery without waiting for a decision.
2. **Applicable without valid freeze.** Protect all related runs capable of
   revealing selection data regardless of name. Treat uncertain scope as
   restricted. Enforce the isolation below until the decision is verified.
3. **Valid freeze.** Only after checking the evidence below, authorize and
   audit release for the bound experiment and backfill under FR-4 and FR-5.

While restricted, give the selector only the deterministic post-recovery
C1–C5 table in fixed order. Allow configuration ID, endpoint C++ and Python
line counts and denominators, both pooled yields and their common eligible
primary denominator, additional CPU nanoseconds and predefined availability
flags. Combine passes and mismatches. Withhold verdict splits, findings,
labels, overlaps and traces. Expose no outcome-dependent formatting,
ordering, annotations, links or metadata.

Separate operator and selector identities and storage permissions. Deny
selectors access to raw logs, dashboards, data sources, exports, alerts,
full `extra` copies, caches and sync reports, including file sizes, timestamps,
retry counts and backlog patterns. Partition caches by authorization and
prevent outcome-dependent publication times visible to the selector.
Show true run status only to independent authorized operators.
Hold restricted results in a private durable queue until release. If isolation
cannot be proved, withhold affected exports and report the gap privately.

Retain the exact reviewed table and its digest. Verify a separate immutable
decision binding that digest, experiment version, decision maker, timestamp,
rationale and one `C*` with all parameters before release or other baseline
evaluation or access to its results. Missing, unavailable or inconsistent
selection keeps the gate closed. After authorization backfill restricted
history in source order,
verify delivery under FR-5 and publish full reports separately. Never retune.

## Acceptance examples

| Requirements | Scenario and expected evidence |
| --- | --- |
| FR-1–3 | Two array tasks start together. Distinct files and IDs survive restart. Reject a second owner for the same item. A credential in an error appears in neither copy. |
| FR-2–3 | Read back and locate a failed initialization with zero items, an interrupted run and a seedless non-API pilot at 18 cases/s in the new Grafana view. Two devices sharing one legacy key show two units and no legacy item. A compatible `C1` keeps its name without a legacy curve. |
| FR-2–4 | Full local disk stops affected work safely. A disconnected monitor leaves pending rows. After reconnect and a lost append receipt, duplicate retries yield one finding per record ID. |
| FR-3–4 | Running and crash arrive within second 100. Transfer ownership at clock 98. Fence the old writer and wait until at least 101 for crash. Replay running at 100 after restart and retain crash. Reject different bytes at the same key and timestamp. |
| FR-4 | Kill after a committed success before logging it. Two reconciliations produce one recovered completion and no target calls. Without completion proof, preserve the interruption or gap and remaining budget. |
| FR-5 | Two eligible rows in the same curve group at four paths have two and four classes. Verify mean three in Grafana. A successful append followed by absent rows remains unverified even after both refresh intervals. |
| FR-3–4 | Two paths yield three new keys in two classes. Expect `n_new=3`, then no increase on duplicate keys. Distinguish zero discoveries from unavailable counts. Work intervals [0,3], [2,4], [9,10] give five seconds. |
| FR-3–4 | Disconnect halfway through a finding. After restart ingest its complete retry twice and a second occurrence with the same signature. Expect two IDs and two rows. Reject a list bound directly to `path`. |
| FR-6 | Swap C1 and C5 mismatches with allowed fields fixed. Require byte-identical selector output and no observable alert or queue delta. Reject a mismatched decision digest. After valid freeze verify both original distributions in backfilled reports. |
| FR-1–3 | Reject an unwritable submission journal without dispatch. After acceptance inject `ENOSPC` on directory creation. Verify the independent failure record. Reconcile twice after recovery and find one identical failed run locally and in Grafana with zero items. Silence alone yields a gap. |
| FR-4, FR-6 | For `B=10` and `extra(C*)=2` CPU seconds, independent delivery attempts on both sides of freeze total one second. Report it once separately, retain `T=12` and the identical blind digest. Remove in-run logging costs and require selection unavailable. |
| FR-5 | A correct latest `done` and curve with an absent intermediate `interrupted` event fail delivery verification. Restore that event once and verify the full ordered history. |
| FR-6 | Deliver an unrelated pilot to both destinations. Rename a related study as a pilot and deny selector access, including cached `extra` and timing clues. Verify authorized backfill only after a matching freeze. |
