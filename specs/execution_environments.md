# Execution Environments

Review draft. Run each baseline (comparison tool) with and without Mirage
in the same native runtime. The environment fixes what code and libraries
run together. The [components](architecture.md#shared-contracts) retain
their interfaces, search policies and comparison rules.

## FR-1 — Load one Mirage revision across runtimes

Daily development uses uv with the [root project](../pyproject.toml)
(Python `>=3.14`, `torch==2.15.0`) and [root lock](../uv.lock).
Each baseline declares its own native Python, framework build, system
libraries and locked dependencies under its upstream constraints.

Package the common Mirage execution modules and the selected baseline's
adapter from one project commit shared across the study. Copy them and all
Mirage modules they import into the native interpreter's `site-packages`.
Run that interpreter in isolated mode with dependencies from the native
locks alone. Exclude root project installation, development tooling, host
virtual environments and user import paths.

Verify the interpreter, module origins, permissions and limits at each
trusted generation and isolated case entry, including untouched upstream
controls, subprocesses, filters and replay. A parent's `-I` flag establishes
none of these properties for a child. Block any unverified entry.

Keep framework differences behind common capability checks and baseline
conventions in the adapter. Before testing, verify module origins and
versions, import the execution modules and exercise required operations
on the native build. Report the baseline, versions and missing capability.
Block incompatible runtimes. Record unsupported cases under the baseline's
exclusion rules. Never substitute a newer framework or weaken a check.

For [NablaFuzz FR-1](nabla_fuzz.md#fr-1--native-baseline-comparison),
use PyTorch 1.11.0 CPU and preserve the [upstream requirements](../baseline/NablaFuzz/requirements.txt),
including TensorFlow 2.9.1. Python 3.10 is an unverified candidate for this
baseline pending dependency resolution, execution checks and native parity.

## FR-2 — Freeze and verify the experiment image

1. Build one OCI image per native environment from a version-controlled
   Dockerfile, a [digest-pinned base](https://docs.docker.com/build/building/best-practices/)
   and locked system and Python packages. Development may mount selected
   source read-only. Formal runs embed fixed Mirage, adapter and baseline
   sources and forbid code overrides.
2. Verify the target platform's OCI manifest against its recorded digest.
   [Convert once](https://apptainer.org/docs/user/1.4/docker_and_oci.html)
   to an Apptainer SIF file. Hash the actual file with SHA-256 and retain
   it read-only for all workers, recovery and replay. Conversion metadata
   can change the bytes on a second build. Execution hosts need Apptainer
   and the retained file, independent of registry, Docker or scheduler.
3. Bind the build record to [experiment.json](parallel_execution.md#fr-1--select-a-range-from-a-fixed-list).
   Include source revisions and content hashes, Dockerfile and lock hashes,
   base and output digests, platform, conversion settings and version,
   SIF hash, Apptainer, Python, framework and library versions, hardware,
   numerical settings and limits. Predeclare hardware requirements,
   numerical settings and how to verify both in the plan.
   Keep the record and manifest with the durable experiment evidence.
4. Before claiming work, resuming or replaying, verify the file hash and effective
   environment against the frozen plan. Check the plan and source sequence
   identities before consuming evidence, combining results or replaying.
   On missing or conflicting evidence, report the discrepancy and stop
   affected work. Changed plan inputs require a new experiment root.
   Moving identical files, repartitioning or switching equivalent cores on
   the same verified hardware preserves item identity, commits and counts.

## FR-3 — Pair executions within a baseline

Use the same SIF, hardware, numerical settings and comparable resources
for **w/o Mirage** and **w/ Mirage** across all seeds and configurations.
Vary only planned experimental factors. Run generation, input materialization,
tensor operations, mutation, checks and replay in that native runtime.
Never transfer live tensors, pair Oracle observations across builds or
use another environment's evidence to fill gaps or resume work.

For [framework line coverage](nabla_fuzz.md#rq2--framework-line-coverage)
only, freeze a separate instrumented replay plan and image under FR-1–2
with the same source revisions and numerical settings. Verify parity and
isolation across all arms. Reconstruct from saved material and compare
against campaign records for validation only. Keep ordinary replay,
recovery and all campaign measurements in the original image.

Freeze the [slot cap](parallel_execution.md#fr-1--select-a-range-from-a-fixed-list),
core and NUMA placement rules, memory and process limits, supervisor
reserves and thread settings before formal comparisons. Dynamic dispatch,
repartitioning and equivalent core changes within that policy preserve the
plan. Changing the policy requires a new root.

Before claims, intersect the actual [Slurm allocation](https://slurm.schedmd.com/cpu_management.html)
with effective affinity and CPU limits. Count distinct physical cores once
across SMT siblings. Reserve at least one separate core for supervision and
one disjoint core per slot including descendants. Require the effective
memory quota to cover supervisor and shared overhead plus all concurrent
worker trees at their limits. Check process and storage quotas too.
Block insufficient or unverifiable capacity. Before imports, limit PyTorch
and numerical libraries to one thread. Verify effective bindings and thread
limits at each entry. Record allocation, socket, core, SMT and NUMA topology,
actual bindings, limits and peak memory by slot and node.

For NablaFuzz, first require [disabled-adapter parity](nabla_fuzz.md#fr-1--native-baseline-comparison)
with untouched upstream under FR-4 isolation. With identical records and
controlled draws, match native generation, argument mutations, inputs and
failure counts. Then use the same frozen successes and failures to match
native checks, gates for both derivative orders, labels and filters.
Block formal testing on any unexplained difference or unsafe control.

- Per API and seed, [generate and execute shared originals once](nabla_fuzz.md#fr-2--generation-and-native-execution).
  The committed native stream is the w/o result. Under [FR-6](nabla_fuzz.md#fr-6--reproducible-comparisons),
  C1–C5 and A1–A6 each read that same sealed sequence with independent search state.
  Accept a verified partial sequence after timeout. Never regenerate or
  rerun originals to supply missing observations. Keep
  [Extended sampling](nabla_fuzz.md#rq5--equal-cpu-hour-efficiency)
  separate from the shared corpus.
- The adapter calls the [Engine](representation_mutation_engine.md#fr-1--mutation-interface)
  for eligible groups, [rebuilds after copying](nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying)
  and verifies actual target inputs. Preserve native gates and filtering.
  The [Oracle](oracle.md#fr-2--pair-selection-and-execution) compares
  eligible snapshots without extra target calls.

For read-only reporting, mask findings in all five exploratory rows
before [selection](nabla_fuzz.md#selection-before-transfer). Freeze the
choice before releasing findings and their union, evaluating other
baselines, viewing their results or building
the transfer table. For transfer, verify each detection against its plan, corpus,
environment, frozen choice and source links. Reject misplaced evidence.
Merge only confirmed causes from selected results, retaining decisions and
all provenance. Different baselines may have different SIFs and corpora.

## FR-4 — Isolate generated programs and retain evidence

Follow [Parallel Execution FR-2](parallel_execution.md#fr-2--own-each-item-once)
and [repository safeguards](../AGENTS.md#research-correctness). Only the
trusted generator may access the database. Before any evaluation, interpret
records as data under a defined schema with allowed fields and values.
Reject unknown APIs, dtypes or formats and record the reason, native
attempt and cost. Trusted processes never execute unverified content.

Confine all required evaluation, including generation steps that evaluate
case data, to a separate restricted process with only one validated case's
material and runtime. Reject cases that cannot run safely. Deny database
and network access, credentials, inherited handles and unrelated files.
Enforce CPU, memory, process, storage and time limits before execution.

Launch Apptainer from an allowlisted host environment. Clear inherited
bind and environment overrides, use [a clean environment](https://apptainer.org/docs/user/1.4/environment_and_metadata.html)
and disable unrelated [default and site mounts](https://apptainer.org/docs/user/1.4/bind_paths_and_mounts.html),
including host home, working and temporary directories. Verify effective
access and limits. Stop if isolation cannot be established.

Give each item and launch private work, temporary and log paths. Keep
durable evidence outside disposable workers. Trusted batch preparation and
collection must keep cases mutually inaccessible. Bound reads and non-executing decoding
of returned data. Before [commit](parallel_execution.md#fr-4--retain-compact-results-and-reproducible-exceptions),
verify the structure and match both item and case IDs to the expected work.
Record reasons for malformed, oversized or misrouted returns and exclude
them from valid results.
Preserve item clocks, downtime accounting and [FR-5 recovery](parallel_execution.md#fr-5--resume-with-two-checkpoints),
including pending Oracle decisions and first commits.

## Example and acceptance criteria

With a prepared NablaFuzz plan, run one API at seed 42 through the proposed
`mirage nabla-fuzz` command. Check one native item and five tuning searches against
one SIF hash and one ordered corpus fingerprint. For an eligible mutant,
trace the copied group through entry verification to its Oracle verdict.
Discard worker directories and resume in another range. Recover the same
verdict once with its original time, call count and replay material.
Check the same image across seeds 43 and 44 with distinct native items.

- A host-only import, missing required operation or parity mismatch blocks
  formal execution even if the root development tests pass.
- Verify a generated case cannot read a sentinel in host home, an injected
  secret, another case in the batch, another item's log or the database.
  Reject an unsafe launch.
- Accept a matching, bounded return from an isolated control. An unknown
  dtype costs one failed draw without evaluation. Reject a filter child
  with database access and discard oversized, malformed or swapped replies.
- With selected causes `{a,b,c}` and `{b,e}` from distinct environments,
  report `{a,b,c,e}` after selection with both sources for `b`. Keep
  unselected-only `d` in the NablaFuzz union `{a,b,c,d}`. Reject a swapped
  corpus reference even when the cause matches.
- Resume on an equivalent core after repartitioning with unchanged first
  commits and counts. Reject incompatible or unverifiable hardware or
  numerical settings, changed locks and an altered SIF even with the
  original OCI digest. A verified file copy passes the image check.
