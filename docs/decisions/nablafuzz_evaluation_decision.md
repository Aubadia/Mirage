# Evaluate numerical correctness on shared NablaFuzz sources

## Owner decisions

- Use seeds 42–44 for every baseline. For every NablaFuzz API and seed,
  generate and execute one native stream (default 1,000 attempts), retain
  failures and timeouts and share all eligible frozen sources across the
  five specified budgets at length five. Keep learning independent.
- Reuse tuning results for evaluation, report all configurations and
  selection bias, then transfer one choice without retuning. Separate
  native, mutant and RO contributions, provenance and costs. Keep the
  union of confirmed causes distinct from the selected result.
- This replaces the independent runs, five repetitions, controlled and
  depth samples and strategy study in [FR-6](../../specs/nabla_fuzz.md#fr-6--reproducible-comparisons)
  at 8910fa6f. Only review drafts and this log change.

## Inherited constraints

Keep the [native build and fidelity check](native_baseline_comparison_decision.md),
FR-2 generation, derivative gates and filter, FR-4 entry checks and Guided
settings. [Oracle FR-2–4](../../specs/oracle.md) retain reference priority,
candidate waiting, numerical decisions, first durable commits, independent
limits and sealing. [Parallel Execution FR-2 and FR-5](../../specs/parallel_execution.md)
retain work intervals, downtime and mandatory recovery.

## Proposed design choices for review

- Keep the prior 800 seconds for native generation and execution. Freeze a
  separate common search timeout before testing because budgets differ.
  Parallel Execution FR-1 binds dependent items to the verified native
  prefix so a timeout cannot trigger replacement draws.
- **Superseded by the owner decision below.** The proposed automatic
  ranking by keys, cases, CPU time and ID no longer applies. Pooling favors
  prolific APIs. Keep per-seed and common-support breakdowns visible.
  Known partial work earns only observed credit. Unknown records or costs
  prevent selection to avoid rewarding missing measurements.
- Prefix local counters with full native work for attributed reports so
  each configuration bears the same preparation cost. Keep physical totals
  and first commit evidence intact. Use confirmed cause sets to expose
  overlap and marginal gains without relying on detection order.

## Verification

- Started clean on ilsao/nf-evaluation-3297 at the feat/NablaFuzz tip
  8910fa6f3ac79577b47424f085589b6c3bd58a69. Reviewed the staged scope
  against the owner decisions. No implementation or artifacts changed.
- Checked 111 local links across the nine specs and this log, the exact
  C1–C5 matrix and unchanged FR-3–5 and FR-5–6 fixtures and scheduler
  recovery text against the base. Searched specs for obsolete sampling,
  seeds, runtime comparisons and removed anchors. No conflicts remained.
- Traced the proposed mirage nabla-fuzz defaults, plan validation, native
  dependencies and partition recovery in Parallel Execution FR-1–2.
  Git whitespace and python3 -B scripts/repository_checks.py staged passed.
  Documentation only. No runtime tests, baseline runs or external updates.
  Independent review and approval of the proposed choices remain pending.

## Review follow-up from 2b34477a

The request clarifies direct early exits, common support and transfer
reporting. These details are design judgments applying the existing
ten-pair rule, fixed ranking population and separate discovery sets.

- Preserve native early exits. In torch_adtest.py lines 27–38 the first
  equality test permits matching NaNs. The second uses the default false
  in classes/torch_library.py lines 152–173 and 228–230 for floating
  tensors. Short runs cannot establish a direct RO verdict.
- Require an actual verdict in each configuration for descriptive
  overlap. Keeping skipped cases in the primary population prevents
  conditioning selection on successful execution.
- Pool only selected results for transfer so exploratory discoveries
  cannot inflate the chosen configuration's contribution.

Verified 111 local links, checked related terms across specs and compared
ranking, costs and existing acceptance cases byte for byte with 2b34477a.
Whitespace and staged repository checks passed. Native classification
was inspected read-only. No experiments or runtime tests ran.

## Owner decision after d0f49f72

Publish the five-way exploration before a human chooses. The owner
replaced automatic ranking so a modest coverage loss can justify a
substantial cost saving. Keep metrics and missing-data rules fixed.
An all-skipped configuration has zero yield and undefined verdict rates.
This imposes no individual eligibility cutoff.

Record the decision separately to preserve the original plan and show
which evidence informed the choice. Freeze one configuration before
evaluating or viewing results from any other baseline to prevent later
results influencing selection. Only then produce the transfer table.

Compared the settings, missing-data rules, attribution and cost reporting
with d0f49f72. All were unchanged. Checked 111 local links and searched
the specs for obsolete ranking instructions. Whitespace and staged
repository checks passed. This update is documentation only. No baseline
or experiment ran. Independent review is pending.

## FR-2 walkthrough after c09c0a12

The owner requested a short Mirage-only explanation after Filter. Keep
the native five steps intact. The CPU slice observation in
nablafuzz_baseline_spec_decision.md lines 70–75 explains why the adapter
rebuilds the group before differentiation and only observes target entry.
Checked Engine FR-1 and FR-4, adapter FR-3–6, torch_adtest.py lines 173–185
and helper_torch.py lines 114–124 and 240–326, including the filter bypass.
No policy or runtime change.

The existing unstaged line 3 removal of “Review draft. ” stays outside
the commit. Verified the same unstaged hunk, byte-identical original text
outside the insertion and 116 local links in the index. No baseline or
runtime tests ran. Independent review remains pending.
