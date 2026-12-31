# Experiment logging

Review draft for **every future Mirage experiment**, including pilots, baselines,
ablations, non-NablaFuzz workloads and failed launches. Each run must retain a
durable local history **and** deliver its monitoring data to Grafana. A gap in
either obligation must remain visible even when the research succeeds.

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

`ts` is integer epoch seconds. Upserts accept incoming `ts >=` stored `ts`,
so an older payload replayed in the same second can overwrite a newer one.
Only items populate the run dropdown. The curve averages `n_classes` by
`n_paths` for `bandit`, `random`, `greedy` and `unguided` only.

## Proposed contract

Everything below requires human review. The trusted experiment controller
owns local recording. A trusted exporter derives monitor rows from that
history. Neither changes the [component interfaces](architecture.md#shared-contracts).

### FR-1 — Identify the work

Before launch, exclusively register a globally unique `run` under
`/work/asciibase64/`. Freeze a manifest with the workload inventory, real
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
writer and increasing sequence. Bind it to unit, attempt, observation time,
source commit or lifecycle transition and schema version. Preserve identifiers
on delivery retries. Persist a globally unique finding `record_id` per source
occurrence and check across retries. Repeated symptoms may share a signature.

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

### FR-3 — Map only supported observations

Freeze and validate a one-to-one mapping of logical units to item keys before
export. Use the real configuration, seed and API. For a seedless study,
non-API unit, repeated key across devices or unavailable field, keep the
native dimensions locally. Require a reviewed, reversible monitor mapping
or schema extension before sending affected rows. Never invent a seed,
placeholder API, GPU, zero count or extra item to populate a dropdown.
Omit optional fields only with verified receiver support. Record each blocked
projection with its reason and retain it for later delivery.

- Project active work as `running`, verified successful completion as `done`
  and actual unit crashes as `crash`. A suspect can accompany completion.
  A failed case need not crash the unit. Preserve unsupported transitions
  locally and flag potentially stale monitor state until representable.
- Use measured elapsed work under the experiment's accounting rules.
  Require matching scope, units and semantics for every counter, including
  `n_new`. Keep [construction and forward evidence](coverage_and_deduplication.md)
  separate. Never substitute draws, line coverage or finding counts for paths,
  or sum per-primary classes as distinct classes. Export coverage only for
  comparable path and class observations. Keep unsupported metrics and their
  units locally. Never rename a baseline to enter the curve.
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

Candidate item, coverage, finding and final item payloads for the resumed
attempt follow. Assume verified compatible counters and device metadata.
These illustrate field values only. Row routing, required fields, wire types
and acceptance by the receiver still need verification.

```jsonl
{"run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000011,"status":"running","host":"node2","gpu":"H200","elapsed_s":3,"n_paths":2,"n_new":1}
{"run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000011,"n_paths":2,"n_classes":2}
{"run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000012,"record_id":"r7-u1-c2-value","oracle":"RO-Value","path":["transpose"],"signature":"sig7"}
{"run":"r7","config":"random","seed":42,"api":"torch.square","ts":1800000013,"status":"done","host":"node2","gpu":"H200","elapsed_s":5,"n_paths":2,"n_new":1}
```

### FR-4 — Deliver and recover in order

1. Serialize each projected key across all writers and attempts under one
   fenced owner. Verify prior shutdown and transfer durable state before
   takeover. Reject superseded owners and stale source revisions. Persist
   source order, key, payload bytes, digest and last assigned timestamp
   before sending. Fence ledger updates and sends against the current token.
   Different payloads for a key require strictly increasing
   `ts`. Wait asynchronously for a later real epoch second on ties or clock
   rollback. Keep observation and research commit times unchanged. Stop
   affected export on ambiguous ownership, history or conflicting equal times.
2. Drain committed records asynchronously with bounded timeouts, backoff
   and durable retry state. Resume after job exit from the ledger. Retry an
   uncertain append with the same identity, bytes and timestamp after checking
   remote file integrity. Quarantine a torn tail and use a fresh reserved
   stream if necessary. Never append to a partial line. Duplicate delivery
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

Claim verified Grafana delivery only for reconciled projections with ingestion
and applicable display evidence. Report unsupported views, missing evidence
and undelivered data explicitly. Never claim full coverage while gaps remain.
Transport protocol, authentication, acknowledgments, readback access, field
optionality, counter definitions and additional panels remain unverified.
Universal display requires reviewed support for missing dimensions, outcomes,
metrics and configurations. Local retention alone leaves that obligation open.

## Acceptance examples

| Requirements | Scenario and expected evidence |
| --- | --- |
| FR-1–3 | Two array tasks start together. Distinct files and IDs survive restart. Reject a second owner for the same item. A credential in an error appears in neither copy. |
| FR-2–3 | A seedless throughput pilot records 18 cases/s locally. Report blocked mapping, with no fake API or coverage. A real `C1` item with compatible fields retains its name and can populate the dropdown without a curve. |
| FR-2–4 | Full local disk stops affected work safely. A disconnected monitor leaves pending rows. After reconnect and a lost append receipt, duplicate retries yield one finding per record ID. |
| FR-3–4 | Running and crash arrive within second 100. Assign crash at 101 or later. Replay running at 100 after restart and retain crash. Reject different bytes at the same key and timestamp. |
| FR-4 | Kill after a committed success before logging it. Two reconciliations produce one recovered completion and no target calls. Without completion proof, preserve the interruption or gap and remaining budget. |
| FR-5 | Two eligible rows in the same curve group at four paths have two and four classes. Verify mean three in Grafana. A successful append followed by absent rows remains unverified even after both refresh intervals. |
