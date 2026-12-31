# Evaluate NablaFuzz numerical correctness under matched CPU budgets

## Owner direction

Revise the English review drafts and acceptance examples only. Retain
PyTorch 1.11.0 CPU, seeds 42–44, the native gates, frozen corpus and
C1–C5. Study additional confirmed numerical defects, framework lines,
search, mutation and RO contributions, and equal consumed CPU-hours.
Blind the human choice of one budget to findings. Reuse that row for A7
and offline attribution. Add six searches and one extended native stream
per API and seed. Keep representation properties descriptive.

## Inherited decisions

[FR-1–6](../../specs/nabla_fuzz.md) retain native parity, entry checks,
filtering and shared originals. [Oracle FR-2–4](../../specs/oracle.md)
govern commit credit and confirmation. Preserve [item recovery](../../specs/parallel_execution.md#fr-5--resume-with-two-checkpoints),
[environment isolation](../../specs/execution_environments.md) and
[Explorer strategies](../../specs/path_explorer.md). The owner direction
supersedes preselection disclosure of findings and the narrower search
study in the base drafts.

## Design judgments for review

- [The paper](https://arxiv.org/pdf/2302.04351) §V-B identifies GCOV
  and Coverage.py. Fig. 11 uses seed inputs and mutant counts. Table VI
  separates language totals, rates and time. Use 100-attempt intervals
  to preserve failed draws, and campaign-only hits for CPU curves so
  uncharged seed controls earn no efficiency credit. Require comparable
  line measurements before selection to avoid rewarding missing profiles.
- Bind one separate instrumented replay image to the frozen source and
  numerical settings. This keeps performance runs clean and requires a
  narrow clarification to Execution Environments FR-3. Separate replay
  validation from ordinary same-image replay and recovery.
- Resolve the prepared plan in phases so the selector sees only pooled
  verdict yields, lines and costs with completeness evidence. Parallel
  Execution preserves local budgets and gates dependent items. Path
  Explorer retains its algorithms and moves prior sensitivity to the
  appendix. The 39 items are logical work across all three seeds.
- Treat the common CPU budget as a ceiling. Native leaves the increment
  unused. Restrict equal-consumption claims to observed common prefixes.
  Charge Extended for the whole prefix even on reuse. Stop on a safety
  timeout to avoid evading the guard by launching another batch.
  Predeclare shared CPU attribution and record overrun separately to
  preserve physical totals without late credit.

## Verification

- Started clean in the independent nf-eval-rqs-9f9d worktree on
  ilsao/nf-eval-rqs-9f9d. Branch creation, HEAD and local
  ilsao/cluster-parallel-03f7 matched 61c86780e3e0d87db88b88dabbc939861c5ecc82,
  with sole parent c8e0b777d54f29af9b294499a388a1850f628bb1.
- Reviewed the draft diff against all five questions, unchanged C budgets,
  native gates and existing acceptance cases. Traced the proposed
  mirage nabla-fuzz default native plan, explicit dependencies, rejected
  selections, CPU recovery and reporting by inspection. The examples
  cover 3 + 15 + 18 + 3 items, offline unions and late filter commits.
- Checked 150 local links including anchors across specs and this log,
  correcting the Explorer proposal anchor. Git whitespace checks and
  python3 -B scripts/repository_checks.py staged passed. Only four
  specifications and this log changed. No implementation, unit or E2E
  tests, experiments, database access or artifact changes. Independent
  review and human approval of draft details remain pending.

## First review follow-up

The seven requested corrections retain the five questions, three seeds
and 39 items. They replace the impossible shared-prefix intersection
example and clarify blinding, generation endpoints, replay completeness,
Extended batch boundaries, verified tests and CPU cutoff credit.

### Decisions and checks

- Use one deterministic projection of the allowed fields. Measurement
  availability alone sets completeness so changing a diagnosis cannot
  change presentation. Union seed controls and sealed draw prefixes
  for selection. This preserves common Native hits and distinguishes
  timeout endpoints from unreached grid points.
- Enumerate execution occurrences before inspecting replay output so
  even a missing unsampled case is detectable. Separate line, case and
  cause commit times so pending filters delay only dependent evidence.
  Count applicable completed native cases across arms without relying
  on RO availability. Preserve the existing two-order case identity
  from Parallel Execution FR-4.
- Interpret the formal attempt cap as a fixed batch length for Extended.
  Only an eligible full batch renews the safety clock. An informal plan
  may freeze another positive length. Neither restart nor batch rollover
  renews the cumulative CPU budget.
- Started clean at 0ee9c67789e42a5f7c69523e898ea88f65e9b940 in the same
  task worktree. Reviewed the two specification diffs and examples
  against the seven requests, including default, explicit and invalid
  --num settings, recovery and late commits. No runtime checks or
  experiment artifacts were in scope. Further review remains pending.
- Checked all ten specs/*.md files and this log. Count each local inline
  Markdown link occurrence, including repeats and same-file fragments.
  The 153 occurrences cover 117 heading links, 15 source line ranges
  and 21 plain paths, with 80 distinct resolved path and fragment pairs.
  External URLs are excluded from these counts.
- Both Git whitespace checks and python3 -B scripts/repository_checks.py
  staged passed for the review follow-up.
