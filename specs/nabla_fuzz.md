# NablaFuzz

Review draft. NablaFuzz is Mirage's first baseline (comparison tool).
Does changing how a tensor stores the same values expose defects that
NablaFuzz misses?

## Terms and scope

- A **source** is a generated program and concrete inputs for a PyTorch
  function, method or module (target **API**). A **corpus** is an ordered
  collection of sources. A **seed** initializes random choices.
- NablaFuzz mutates input descriptions during generation. A Mirage
  **mutant** preserves logical values while changing **representation**,
  such as strides (steps between elements), starting offset, memory
  sharing or flags that defer a sign change or conjugation.
- **Automatic differentiation (AD)** computes derivatives from inputs
  forward or outputs backward. A **Jacobian** is the output-by-input
  derivative matrix. A **gradient** collects a scalar's derivatives.
  Numerical differentiation estimates derivatives from nearby values.
- An **oracle** checks a property. NablaFuzz compares modes on one
  representation. Mirage's [Representation Oracle (RO)](oracle.md)
  compares representations within one mode. The **adapter** supplies
  observations to both. A **filter** checks for numerical explanations.

Keep the [imported PyTorch code](../baseline/NablaFuzz/README.md) at
[b65693b00229c34e4f193e7f25ef70bb7f17ae5c](https://github.com/ise-uiuc/NablaFuzz/tree/b65693b00229c34e4f193e7f25ef70bb7f17ae5c)
unchanged. See the [paper](https://arxiv.org/abs/2302.04351) and
[entry points](../docs/pseudocode_and_architecture/NablaFuzz/README.md).

## FR-1 — Native baseline comparison

Compare each baseline **w/o Mirage** and **w/ Mirage** in its own native
environment. Within each pair, keep the baseline revision, framework build,
Python, libraries, hardware and numerical settings identical.

For NablaFuzz, use **PyTorch 1.11.0 CPU** with [upstream dependencies](../baseline/NablaFuzz/requirements.txt)
for originals and mutants. The [batch driver](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L83-L144)
starts one process per API without forwarding the device option.

Before formal runs, verify that the adapter with Mirage disabled matches
untouched NablaFuzz on identical successful and failing cases. Require zero
unexplained differences in inputs, calls, outputs, derivatives, exceptions,
early exits, both orders' labels and filter decisions. Report unsupported
inputs and argument errors separately from derivative failures.

## FR-2 — Generation and native execution

1. **Generate.** For each sorted API, [sample a MongoDB record](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L158-L185),
   mutate its arguments and generate a program. Preserve the 1,024-element
   limit and float candidate policy. Count failures, repeated draws and
   distinct draws producing equivalent inputs separately.
2. **Freeze.** Identify each source by `corpus_id` (API, repetition, draw
   index and content fingerprint). Save the database snapshot ID, records,
   code, all arguments or verified reconstruction data, object sharing,
   module and random states. A seed alone cannot recover database samples.
   [Isolate generated programs](parallel_execution.md#fr-2--own-each-item-once).
3. **Test.** Follow [native order and early exits](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L24-L95).
   Check stability and NaNs (undefined values) over up to ten direct calls.
   Compare each AD mode's status and values to direct execution. Compare
   Jacobians if both pass. Run numerical checks for each still-passing mode.
4. **Differentiate again.** When both AD modes pass, the
   [second test](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L209-L265)
   [draws a new seed](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L821-L841)
   and tests the function returned by `Grad(fn, inputs)`. Link regenerated
   inputs to the parent case under a separate ID. Apply only mutations
   revalidated on these inputs. Record exclusions without coverage.
5. **Filter.** Apply the [native filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L265)
   to all reverse-versus-forward and AD-versus-numerical gradient candidates
   of both orders. Count NaNs, precision loss and instability before and after.
   The script always calls `Filter(fn, ...)`. Verify second-order findings
   separately on the actual gradient function.

### Mirage mutation and execution

**W/ Mirage only.** Native generation samples database records and calls
`api.mutate()`. Mirage changes representation while preserving logical
values. Reuse committed originals without resampling or rerunning them.
For each [configuration](#fr-6--reproducible-comparisons), the
[adapter](#fr-3--adapter-interface) calls the [Representation Mutation Engine](representation_mutation_engine.md#fr-1--mutation-interface)
once per frozen source, device and eligible primary. Pass all relevant
tensor slots to `Engine.mutate(inputs, primary, config)` and retain each
returned validated variant and its group recipe.

Native `clone().to(...)` can change strides, offsets or aliasing. Under
[FR-4](#fr-4--preserve-the-representation-through-input-copying), temporarily
override `helper_torch.CopyInputs` only for the isolated mutant. Keep native
handling for other inputs and restore bindings in `finally`. After each
applicable copy and type conversion, before enabling gradients or creating
a dual, replay the recipe on fresh storage for the whole group without
searching again. Preserve current values, numerical perturbations and sharing.

At every target API entry, including paths that bypass `CopyInputs`, verify
inputs without replacing them. Record lost or unverifiable representations,
keep native labels and [limit attribution](#fr-5--attribute-a-finding-to-the-checks-that-saw-it)
to verified changes. Submit only eligible observations to the RO without
extra target calls.

## FR-3 — Adapter interface

A **case** runs all applicable native checks on one original or mutant.
Its stable case ID covers both orders, including any separately identified
second-order program and inputs.
In the [engine](representation_mutation_engine.md#fr-1--mutation-interface),
a **slot** locates an argument tensor. The selected tensor (**primary**)
and all slots sharing its storage form a **group**. A **recipe** records
the operations, parameters and placement to rebuild it.
See [oracle types](oracle.md#fr-1--comparison-interface).

```python
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class TestCase:
    """One frozen source with program, environment and input references."""

    api: str
    corpus_id: str
    input_dict: Mapping[str, object]


@dataclass(frozen=True)
class MutationCase:
    """Apply exactly one validated group to a frozen source."""

    original: TestCase
    device: Device
    variant: Variant


@dataclass(frozen=True)
class TestResult:
    """Native results, observed calls and applicable representation decisions."""

    case: TestCase | MutationCase
    native_results: Mapping[str, object]
    executions: tuple[DeviceExecutionResult, ...]
    comparisons: tuple[tuple[ComparisonRequest, RepresentationResult], ...]
    duration: float


class NablaFuzzAdapter:
    def __init__(self, engine: Engine, config: MutationConfig) -> None:
        """Bind one API's engine. Raise ValueError for invalid limits."""
        ...

    def generate(self, api: str, *, num: int = 1000) -> Iterator[TestCase]:
        """Freeze generated sources in order. Record unsuccessful attempts.

        Raise ValueError for unknown APIs or invalid counts and OSError
        for unavailable source material.
        """
        ...

    def mutate(self, case: TestCase) -> Iterator[MutationCase]:
        """Yield every eligible new group once on CPU. Record exclusions.

        Raise ValueError for malformed cases and RuntimeError on engine failure.
        """
        ...

    def execute(self, case: TestCase | MutationCase) -> TestResult:
        """Invoke native checks, capture observations and preserve early exits.

        Retain target exceptions as evidence. Raise RuntimeError on adapter
        failure. Restore bindings and random state on all exits.
        """
        ...

    def run(self, api: str, *, mutation: bool, num: int = 1000,
            cases: Iterable[TestCase] | None = None) -> Iterator[TestResult]:
        """Use generate when cases is absent. Otherwise read frozen cases once.

        Commit results before yielding. Raise ValueError on a mismatched API
        or incompatible resume and OSError on a failed write.
        """
        ...

    def replay(self, evidence: Mapping[str, object]) -> TestResult:
        """Restore a saved case in the recorded build, outside campaign counts.

        Raise ValueError on incompatible evidence and OSError on missing
        artifacts. Report any difference from the recorded observations.
        """
        ...
```

The adapter orders execution and submits eligible pairs to the RO.
The scheduler assigns work and manages recovery. `mutation=False`
disables only Mirage changes. Keep native `mutate=True`, call order and
classifications. On integration failure retain the last verified evidence
separately from the target outcome.

## FR-4 — Preserve the representation through input copying

[CopyInputs](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L240-L345)
clones inputs, which can change strides, reset
offsets or split shared storage.

1. Capture arguments to the generated function and target after native
   preparation, including method receivers and module calls. Exclude
   ambiguous slots and groups that cannot be replaced together.
2. Within each configuration, search once per source, device and primary.
   Override `helper_torch.CopyInputs` only for the current mutant in its
   isolated process. Keep native copying for other inputs. Restore bindings
   in `finally` on every exit.
3. **After copying and type conversion, before enabling gradients**, apply
   the [recipe](representation_mutation_engine.md#fr-4--reconstruction-and-recovery)
   on fresh storage without gradient history. Preserve current values,
   including numerical perturbations. Restore offsets, strides, shared
   views (tensors interpreting existing storage), repeated objects and
   deferred flags, then enable native gradients.
4. Record the reconstructed state and **observe without modifying** each
   target call. Verify values, shape, element type, device, sharing and a
   changed [representation key](coverage_and_deduplication.md#fr-2--representation-deduplication)
   against the reference. Check actual directions and random draws where
   relevant. Equal seeds alone do not establish equality.

| Mode | Additional checks |
| --- | --- |
| Direct (`DirectInv`) | Rebuild each repeat independently with original gradient flags. |
| Reverse AD (`RevInv`) | Use fresh groups for separate value and Jacobian calls. Keep distinct variables independent, including unchanged inputs. |
| Forward AD (`FwdInv`) | A dual tensor pairs a value with a direction (tangent). Rebuild before `make_dual`. Preserve the tangent and verify the value's representation on every call. |
| Numerical (`NDCheck`) | Check layout after precision conversion. Preserve both perturbations and exclude unsupported overlap. |
| Second order and filtering | Recheck the actual program and inputs, including neighbors. |

The [stability filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L94-L127)
passes `tensor.clone() + delta` through `CopyInputs` for the value but
directly to `get_numerical_jacobian`. Inspect its calls too. If layout is
lost or unverified, keep the filter label but require independent evidence
of stability.

Record views introduced on either side. Credit only recipe changes visible
at entry. Record `representation_lost` per affected mode without substituting
a contiguous copy. Skip only unverifiable comparisons and record why.
Capture helper returns, including [Jacobians](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L2237-L2366),
before the driver reduces them to labels.

## FR-5 — Attribute a finding to the checks that saw it

Keep native labels by order, filter decisions and [RO results](oracle.md#fr-2--pair-selection-and-execution)
separate, even when review explains a discrepancy. **RO-Value** checks
outputs and **RO-Jacobian** checks first derivatives. Both reuse native
observations without extra calls, differentiation or second-order RO.

- Follow [reference selection](oracle.md#fr-2--pair-selection-and-execution)
  and record the actual reference ID and fallback. Count each native
  result once across shared references.
- Include lost representations in operating costs. Attribute a finding
  to mutation only if every contributing call preserved the change.
- Apply [numerical rules](oracle.md#fr-3--numerical-decisions) and
  [review](oracle.md#fr-4--review-and-attribution) by independent cause.
  Audit filtered cases, including finite discrepancies. Unreviewed
  discrepancies remain unresolved.

## FR-6 — Reproducible comparisons

Use **seeds 42, 43 and 44 for every baseline**. Before observing results,
freeze the [execution plan](parallel_execution.md#fr-1--select-a-range-from-a-fixed-list),
source and primary ordering rules, search settings, safety and reporting
limits, review criteria and audit sample. Isolate generation, execution
and search randomness. Pair within each baseline by API, seed and source.

### Shared native stream

For **every** listed NablaFuzz API and seed, generate and execute originals
once under FR-2. Use **1,000 generation attempts** in formal runs, including failed
and repeated draws. Keep the 800-second native safety timeout including
initialization and generation. Predeclare a common search safety timeout
per configuration item. Record actual attempts, failures, duplicates,
unfinished work and reasons. Never rerun to fill a quota of valid sources.

Report size, finiteness, element type, differentiability and mode support.
Separate large and unstable cases. Freeze the ordered FR-2 material and
committed observations, including
actual arguments, aliases, initial states, calls, labels and filter
decisions. This is the **w/o Mirage** result. For **w/ Mirage**, read
the same committed corpus in each configuration without regenerating or
executing originals again. Restore fresh inputs for each mutant. Reuse
only compatible observations under [Oracle FR-2](oracle.md#fr-2--pair-selection-and-execution).
Keep candidate lists local to that search. Record gaps without substituting
observations from another configuration.

Apply the native second-order gate independently to each case. Reuse the
frozen second-order program, inputs and random state where available.
If only a mutant qualifies, retain its native draw and result separately.
Keep unmatched evidence without mutation credit.

### Search configurations

Tune only on NablaFuzz. Schedule **three native items and fifteen
Mirage search items per API** for tuning. Each search processes every eligible source in
draw order regardless of native verdict, finishing eligible primaries
and feedback in fixed order. Use no source subsampling or distinct-source
cap. Start each item with fresh learning and the same initial search
state for a given API and seed. Match vocabulary, parameter policy and
resources. Record exclusions and interrupted searches.

Use [Guided](path_explorer.md) with `strategy=bandit`, `guided=true`,
`suffix_depth=adaptive`, `coverage_guidance=true` and `max_length=5`.
A path orders transformations. A branch choice tries one backward step.
The [engine limits](representation_mutation_engine.md#fr-3--search-and-retention)
apply independently of the number of cases produced.

| Configuration | Paths per primary | Branch choices per path |
| --- | ---: | ---: |
| C1 | 16 | 8 |
| C2 | 64 | 8 |
| C3 | 128 | 8 |
| C4 | 16 | 32 |
| C5 | 256 | 32 |

### Selection before transfer

Freeze the measures and data handling before testing. After mandatory
recovery, give the human selector a separate table in fixed C1, C2, C3,
C4, C5 order. Allow only the configuration ID, C++ and Python covered
line counts and denominators at the [generation endpoint](#rq2--framework-line-coverage),
the two yield counts and their common denominator, additional consumed
CPU nanoseconds and predefined completeness flags for these measures.
Pool counts across all scheduled APIs and seeds without averaging per-API
rates. Use the same frozen eligible primary list for both yield denominators.

- Count distinct changed primary keys verified at target entry under
  FR-4 with at least one eligible RO pass or mismatch. Count once per
  source ID, device, primary and observed key across paths and modes.
- Count mutant cases with at least one such verdict once per case ID
  even if multiple checks qualify.
- Report additional CPU time in integer nanoseconds through search,
  execution, comparison, filtering, logging and recovery, including partial work.

Derive completeness only from measurement availability. Combine passes
and mismatches. Generate the entire table deterministically from the
allowed fields alone. Forbid outcome-dependent ordering, formatting,
annotations, links and hidden metadata. Withhold verdict
breakdowns, labels, suspects, defect counts, overlaps and identifying
traces from the selector until the choice is frozen. Retain the exact
report reviewed. Release the full C1–C5 verdict breakdowns, findings,
intersections, union, yields and costs separately after freezing. If selection is unavailable,
report gaps and keep findings masked while a choice remains possible.

Credit only observed successes for interrupted items. Keep unvisited
primaries in the denominator. Show missing items and gaps separately,
never as passes. Report undefined rates for zero denominators. With no
eligible verdict anywhere, an unknown common corpus, missing item records,
incomparable or missing required line measurements or incomplete cost
measurements, report selection unavailable and defer dependent work.
A documented timeout with known costs is a record.

A human weighs both languages, valid tests and actual cost. There is no
default, fixed ranking, per-configuration threshold or tie-break.
Record the decision separately from the unchanged experiment plan.
Include the decision maker, timestamp, experiment version, results
reviewed, rationale and exactly one configuration ID (`C*`) with all
parameters. Freeze this record before starting any other baseline evaluation
or viewing its results. Until then, defer transfer and its table. After
freezing, use that choice unchanged across baselines without retuning or
replacement.

Use these same runs and seeds for evaluation. Label NablaFuzz estimates
as subject to selection bias. There is no independent validation run.

### Formal evaluation plan

Per API, schedule 39 logical items across seeds 42, 43 and 44.

| Phase | Items per API | Dependency |
| --- | ---: | --- |
| Native | 3 | One shared stream per seed |
| C1–C5 | 15 | Sealed stream for that API and seed |
| A1–A6 | 18 | Frozen `C*` and the same sealed stream |
| NablaFuzz-Extended | 3 | Frozen `C*` and measured budget for that API and seed |

Predeclare these dependencies and how to resolve parameters from the
decision record. A7 refers to `C*` directly. D1–D5 are reports. List
replay, appendix work and individual batches separately. The item count
determines neither concurrency nor resource needs. Follow [Parallel
Execution](parallel_execution.md#readiness-and-shared-cost) for ownership,
readiness, recovery and shared costs.

## Research questions and required reporting

Keep every API and seed in the main table. A configuration with eligible
primaries but only skipped checks contributes zero yield and no passes.
Its rates over eligible verdicts are undefined.
Include an API and seed in the descriptive common subset only when each
of C1–C5 has at least one RO `pass` or `mismatch` for that same pair.
This subset leaves the main table and yield denominators unchanged.
Report each seed, API strata, paired differences within
API and seed, medians and ranges across available seeds with sample counts,
and the union of confirmed root causes across APIs and seeds.
Report attempts, sources, targets reached, eligible primaries, constructed
groups, retained keys, verified arrivals and comparisons by mode. Separate
missing input, unsupported, skipped, timeout, crash and integration failures.

### RQ1 — Additional confirmed numerical defects

Which confirmed numerical root causes does Native + Mirage `C*` add over
Native on the same inputs? For each configuration form sets of confirmed
causes detected by native checks on originals (O), native checks on
verified mutants (M) and RO (R). Require FR-4 and FR-5 evidence for
attribution on the same logical inputs. Report all intersections and
exclusive regions, including zeros. The combined result is `O ∪ M ∪ R`.
Report `(M ∪ R) − O` separately from previously unknown defects.
Report unmatched cases separately. Exclude crashes, exceptions, timeouts,
unsupported inputs, integration failures, explained discrepancies and
unconfirmed suspects from numerical defect totals.

Apply applicable native filters before grouping, including duplicates.
Show raw and post-filter counts, suspects, review outcomes, first hits
and rediscoveries. Only verified common causes justify merging across
APIs, seeds, configurations or baselines. Preserve every detection's
baseline, configuration or shared native ID, seed, source, case, mode,
order, check and evidence. In the cross-baseline transfer table, merge
only confirmed causes from each baseline's selected configuration.
Separately report the NablaFuzz union across C1–C5, including causes
exclusive to unselected configurations.

### RQ2 — Framework line coverage

How many additional PyTorch lines does `C*` reach over Native? Follow
[the paper](https://arxiv.org/pdf/2302.04351) §V-B for C++ line coverage
with GCOV and Python line coverage with Coverage.py. Fig. 11 starts with
unmutated database inputs and advances by 100 mutants per API.
Table VI reports covered lines, rates and time.

For this study start every generation curve with the same frozen seed-only
hits. Advance by 100 generation **attempts** per API through 1,000,
counting failures and repeats. For each API and seed use identical draw
prefixes for Native, C1–C5 and A1–A7. At each point union the starting
hits with all completed, verifiable executions linked to those draws,
including applicable filters. Include shared Native hits once in every
combined arm. Reject any loss of Native lines at the same prefix. This
subset check does not apply to independent arms or equal CPU cutoffs.

For selection use each API and seed's actual sealed Native prefix as
the endpoint for every row, even between grid points. Union these endpoint
sets across all APIs and seeds per language. Keep known timeout prefixes
and each search's completed work without filling gaps or projecting to
unreached points. Mark unvisited work separately. An unknown prefix or
missing required replay blocks the affected comparison and any selection
using it. Exclude seed-only controls from campaign discoveries and all
[RQ5 CPU curves](#rq5--equal-cpu-hour-efficiency), including Extended.

For each language freeze the PyTorch 1.11.0 CPU source revision, included
source paths, build flags, tool versions, instrumentation, path mapping
and executable line inventory before measurement. Include unvisited
files. Exclude third-party code, harnesses, Mirage and measurement tools.
Keep the denominator N fixed across arms, APIs and seeds. Union hits by
repository-relative file and line number across workers and APIs within
each seed, then across seeds. Report counts, percentages and lines unique
to each side. For baseline b and treatment t covered lines report
`100(t − b)/b` percent relative gain (undefined at zero b) and
`100(t − b)/N` percentage points. Never average API percentages or
combine languages.

Replay saved cases in a separate instrumented environment under
[the same isolation rules](execution_environments.md#fr-4--isolate-generated-programs-and-retain-evidence).
Derive the full [replay inventory](parallel_execution.md#one-line-per-case)
from execution records independently of profiles and audit samples.
Replay every listed execution, including repeated occurrences in both
orders, filters and children. Record any unit that cannot be restored.
Use private output per worker, launch, execution unit and child. Reconcile
each expected occurrence with its profiles in both languages, including
zero-hit reports. Reject missing, duplicate or unexpected units or files.
Exclude setup and reconstruction. Verify source and case identity, RNG
states, call order, inputs, representations, outcomes and filter decisions
against the recorded run. Retain divergent, failed or missing measurements
as gaps. Report verified partial hits separately and withhold
affected comparisons. Never feed replay back into search, recompute
campaign defect counts or charge instrumentation to performance runs.

### RQ3 — Search strategy

How does search affect each language's lines, confirmed and unique root
causes and consumed CPU cost? Compare the following [strategies](path_explorer.md#d1--proposal-and-randomness-fr-0-fr-1)
at `C*`'s path and branch budgets with `max_length=5`. Match frozen sources,
primary and feedback order, seed, vocabulary, parameter policy, safety
limits, worker assignment and resources. Reset learning per item as for
C1–C5. Record interruptions and early exhaustion. Count a cause as
unique to a strategy only if absent from the other six on matched data.

| Row | Strategy | `guided` | `suffix_depth` | `coverage_guidance` |
| --- | --- | --- | --- | --- |
| A1 | Uniform Random | false | — | — |
| A2 | Greedy (PAIRWISE) | true | — | — |
| A3 | Bandit | true | 1 | false |
| A4 | Bandit | true | 2 | false |
| A5 | Bandit | true | full | false |
| A6 | Bandit | true | adaptive | false |
| A7 | Bandit (reuse `C*`) | true | adaptive | true |

Only Bandit uses the forward-gain tie-break. Compare A3–A6 for depth
and A6–A7 for guidance. Count changed choices only when enabled. Report
ties and counterfactual winners under [Explorer rules](path_explorer.md#d13--adaptive-bayesian-bandit).
Keep path construction and forward coverage, keys, classes per primary
versus issued paths and guidance effects as search diagnostics only.
Keep prior sensitivity in the appendix.

### RQ4 — Mutation and Representation Oracle contributions

Which detections can each check support? From saved `C*` evidence alone,
split R into RO-Value (V) and RO-Jacobian (J). Compute these views offline
without new API calls, search or independently timed runs.

| View | Confirmed causes |
| --- | --- |
| D1 | O |
| D2 | O ∪ M |
| D3 | D2 ∪ V |
| D4 | D2 ∪ J |
| D5 | D2 ∪ V ∪ J |

Report intersections and exclusive causes for O, M, V and J. Mutation
adds D2 − D1. Report D3 − D2 and D4 − D2 separately, their overlap,
D5 − D2 together and D5 − D4 and D5 − D3 conditional on the other check.
Keep mode and order breakdowns and rates of surviving copying, reaching
AD and qualifying for comparison. Distinguish unavailable from agreeing
checks. Preserve native labels when representation loss, unmatched inputs
or missing evidence prevents attribution. These views cannot predict
the execution or cost of disabling a check.

Within each API, element type and mode, report disagreements per verified
eligible comparison and sample sizes. Include nonstandard and zero strides,
offsets, overlapping views, deferred sign or conjugation, channels-last
storage (adjacent channel elements) and combinations. These groups overlap.
Report associations only. Do not ablate composition or representation families.

### RQ5 — Equal CPU-hour efficiency

What does more native sampling find for the same consumed CPU budget?
For each API and seed give Native, Native + Mirage `C*` and NablaFuzz-Extended
the same ceiling `T = B + extra(C*)`. B is the shared native cost and
extra is incremental search and mutant work. Native stops after its
standard stream at B. Show its unused budget. Only Extended spends
remaining CPU on more native draws. Never pool budgets across APIs,
seeds or configurations.

Measure user plus system CPU in integer nanoseconds for all processes
and threads, including supervisors, generators, workers, descendants
and filters. Count each interval of CPU service once. Freeze how shared
service costs are apportioned and reconcile shares to measured totals.
Include startup, sampling and database work, generation, materialization,
search, verification, all native orders, comparison, post-run filtering,
logging, checkpoints, recovery and shutdown, including failed and partial
work. Report offline review, confirmation, replay and analysis separately.
For Native and searches together actual cost is `B + sum(extra_i)`.
Attribute `B + extra_i` to each search. Add only newly incurred Extended
work to actual totals. Include all attempts even if unusable.

Extended uses FR-2 with Mirage disabled and the same snapshot, resources,
native filters and safety policy. Pass only the budget and native material.
Never use Mirage findings, cases or search feedback to choose inputs.
Each formal batch spans 1,000 attempts including failures and repeats.
Apply the 800-second main safety limit per batch and the separate filter
policy. Start the next batch and reset only its main safety clock after
a full batch with verified continuation, completed filtering, no timeout
and CPU remaining under T. A partial batch retains its position and
remaining time across launches. Keep a global draw index. Record batch
boundaries, sampled records, database cursor or equivalent continuation
evidence and all RNG states. Never restart a sequence for a later batch.

Reuse a sealed native prefix only with verified sampling continuity,
compatible state and complete calls, decisions and costs. Charge B in full
to Extended before continuing. A timed-out
prefix cannot start another batch to bypass its safety limit.
Without proof of continuity, start Extended
independently from draw one with the same seed and charge the entire run
against T. Keep its own evidence and pair by API and seed. Never splice
in the shared observations or repair the original corpus. Choose the
start mode before dispatch. On recovery restore the same mode, batch,
next draw, commits and spent budgets under [FR-5](parallel_execution.md#fr-5--resume-with-two-checkpoints).
Never restart to bypass a timeout or uncertain entry.

Stop new Extended work at T, safety timeout or exhaustion. Complete
required filtering and recovery, charging and reporting any overrun.
Record stop reasons, remaining budget and uncertain costs. Report
cumulative results at predeclared common CPU points through T.
For each point use the first recoverable campaign
commit with complete evidence for each measure independently. Include
commits exactly at the cutoff. Replay and review never move these times.

- **Lines.** Union verified replay hits at the corresponding execution
  unit's commit, even without a defect. Time filter units separately.
- **Verified tests.** In every arm count each stable case ID once on
  completion of all applicable native work, including required second
  order and filters, with at least one verifiable applicable native result.
  A native pass or numerical discrepancy qualifies. Respect native gates
  and documented inapplicability. Exclude skip-only cases, incomplete or
  failed executions and mutants with lost or unverifiable changes at
  required entries. Preserve their labels and costs. Extra checks,
  references and recovery add no cases. RO verdicts are neither required
  nor counted here. Keep the two selection yields separate.
- **Confirmed causes.** Count each cause at its earliest supported
  detection with all required observations, checks and filters committed.
  Later review may classify that evidence. Never backdate a late commit.

Keep terminal totals and actual spend visible. Mark early stops and
restrict matched consumption claims to comparable observed prefixes. Missing budgets,
uncertain cutoff evidence or incompatible conditions preclude the affected
comparison. Report lower bounds separately.

Keep full results and separate predefined target-call and
[work-time](parallel_execution.md#fr-2--own-each-item-once) limits.
For attributed reports prefix each search's local counters with B's
corresponding total, preserving original item counters and commits.
Count every call at entry including repeats, Jacobians, numerical
checks, gradient functions and filtering. Charge partial work. Apply
[first recoverable verdict and sealing rules](oracle.md#fr-2--pair-selection-and-execution)
independently to each limit. Keep provisional snapshots, sealed call
reports and late findings separate. Credit only evidence complete
by each cutoff. Mark uncertain credit unavailable.

Report sources reached, paths, new keys and classes, verified tests
and confirmed causes per consumed CPU-hour, bytes written and retained
and phase costs. Separate summed CPU service from item work time (union
of active intervals), elapsed wall time including waits and downtime,
allocated core-hours and target calls. Coverage alone cannot establish
detection. Show additional and unique confirmed causes against both
native arms at each comparable cutoff.

## Example and acceptance criteria

For `torch.square`, compare a double-precision CPU tensor `[1, 3, 5, 7, 9]` with
`torch.arange(12, dtype=torch.float64)[1:10:2]`. A clone may reduce stride
and offset from (2, 1) to (1, 0). Require (2, 1) at mutant entry, outputs
`[1, 9, 25, 49, 81]`, diagonal Jacobians `[2, 6, 10, 14, 18]` in both AD
modes and five passes. Replay without regeneration or search.

| Requirement | Evidence for acceptance |
| --- | --- |
| FR-1–2 | Verify originals and mutants use the same PyTorch 1.11.0 CPU build. With Mirage disabled, match native results on crashes, unstable repeats, NaNs, skips and numerical failures. Verify the two-pass gate, second program and four filter directories. |
| FR-3–4 | Check all ten fresh direct calls, derivative calls, perturbations and filter calls. Forced copying at entry records layout loss. Failed injection leaves bindings and the next case intact. |
| FR-4–5 | Test repeated inputs, shared views, deferred flags and multiple outputs. Retain valid reverse evidence for zero stride despite unavailable checks. Enabling RO adds no calls. |
| FR-2, FR-5 | Mismatched or one-sided second-order inputs retain native findings without mutation credit. |
| FR-4 | Layout loss only during a neighbor's numerical call preserves its filter label but invalidates stability evidence. |
| FR-5 | Apply the [comparator fixture](oracle.md#example-and-acceptance-criteria) after native checks. Preserve live numerical detections. |
| FR-5–6 | With aligned inputs and controlled draws, both direct runs return floating-point tensors with value 1.08 on calls 1–9. Call 10 returns 1.00 for the reference and 1.16 for the mutant. Record only index 10 as out of tolerance. Sorting each side independently would miss the mismatch. In a separate fixture, record differences beyond tolerance at indices 1 and 10. Expect one mismatch and one eligible comparison in each case. |
| FR-5–6 | In each AD mode, combine one out-of-tolerance block with a missing required block. Reverse block order and expect the same single mismatch, denominator one and retained gap. With only matching blocks and a gap, all blocks missing, or a mixed-build pair despite a differing block, expect skipped and no denominator entry. Complete agreement passes once. |
| FR-5 | With eligible noncontiguous source S and contiguous variants C1 and C2 in fixed order, verify reference ID C1 even if C2 finishes first. With the same candidates, if C1 loses its specified representation at target entry and C2 remains eligible, verify reference ID C2, reference kind `contiguous` and denominator one. Without a contiguous candidate, expect S over noncontiguous variant V, then V if S is ineligible. A contiguous S wins over C1. |
| FR-5–6 | Freeze noncontiguous S and contiguous C1 and C2 in that order at search end. Delay dispatch of C1 until S and C2 qualify. Keep the decision pending until C1 qualifies, then select C1. In a separate run, let C1 finish before C2 and verify the same ID. If C1 terminates without eligible evidence, select C2. Verify the recorded list, selected ID and finalization time in each run. |
| FR-5–6 | At a reporting cutoff in the full run, let C2 qualify while C1 is still undispatched. Report unavailable with no denominator entry. Test recovery from interruptions before and after finalization. Verify the frozen order, unchanged cutoff report and one eligible comparison in the full run, with no extra calls or budget extension. |
| FR-5–6 | Select the reference, then finish computing a mismatch at second 9. Commit at second 11. First report the 10-second cutoff afterward and expect unavailable with no denominator entry. At 11 seconds count one mismatch and one comparison. |
| FR-5–6 | Commit at exactly N target calls and count once at limit N. In a separate run compute at N but commit during call N+1. Expect unavailable at N and one eligible comparison at N+1, even after recovery. |
| FR-5–6 | After 9 seconds of work and 5 seconds of downtime, spend 0.5 seconds recovering and committing results on each side. Verify 9.5 seconds of work and 5 seconds reported separately. For an eligible RO verdict first committed at recovery end, expect unavailable at 9.25 seconds and one comparison at 9.5. Count overlapping writes once. With uncertain timing, verify unavailable time credit without changing call credit. |
| FR-5–6 | After the last call N, recover a mismatch at N with and without a provisional report before recovery. Seal after inventory and commit. Expect the same one mismatch and one comparison in both runs. Preserve the provisional snapshot showing unavailable. In a separate run, let N+1 enter before recovery and verify N stays sealed and excludes that mismatch. |
| FR-6 | For each API verify seeds 42–44, three native streams and 15 tuning searches with the exact table and length five. With 1,000 attempts and 137 eligible sources, all five searches receive the same 137 IDs, order, inputs, states and compatible evidence. Verify independent learning across configurations and stable decisions across uninterrupted CPU partitions. |
| FR-6 | Stop generation at attempt 73 on timeout. Keep the committed prefix without replenishment. Report no-input APIs, failed attempts and unvisited primaries. Reject incompatible observations without repeating original calls. |
| FR-6 | Two cases reaching one changed key for the same primary with five passes each yield one key and two cases. Show all five masked rows with no default choice even on ties. Release finding overlaps only after freezing. Missing costs or zero verdicts throughout prevent transfer. |
| FR-6 | With equal case counts and Python coverage, C1 covers 99 C++ lines for 10 CPU seconds and C2 covers 100 for 20. Allow a human to choose C1 for the savings after reviewing all five rows. Verify the separate decision record and unchanged plan. Block other baseline evaluation, result access and transfer before freezing. After freezing C1, reuse its row without rerunning and reject switching to C2 or retuning. |
| FR-6 | With O={a}, M={a,b}, R={b,c}, credit b to mutation and c to RO. Retain a cause d found only by another configuration in the union. Confirming b again on another baseline preserves both records and one cause. |
| FR-6 | With 10 native CPU seconds and five searches costing 2 seconds each, report 20 actual seconds and 12 attributed per configuration. A verdict committed after 2 search calls following 10 native calls first qualifies at attributed call 12. |
| FR-2, FR-5–6 | On both sides return floating tensors `[NaN]` on calls 1 and 2. Expect native `NAN` on call 2. With `[1.0]` then `[NaN]` on each side expect `RANDOM` instead. In both fixtures retain both labels, skip direct RO-Value with no denominator entry and stop at two calls per side. Preserve any independently supported decisions. |
| FR-6 | For API A at seed 42, C1–C4 each pass once and C5 has one eligible primary with only skips. Keep C5 at zero yield and zero passes in the main table and retain its primary in both yield denominators. Its mismatch rate among verdicts is undefined. Exclude A/42 from the common subset. At seed 43 with the same four passes and a C5 mismatch, include A/43 only. |
| FR-6 | With selected NablaFuzz causes {a,b,c}, unselected-only d and another baseline's selected {b,e}, report {a,b,c,e} for transfer and {a,b,c,d} for NablaFuzz exploration. Keep both sources for b and no selected credit for d. |
| FR-6, RQ1 | A crash, a filtered instability and an unresolved numerical mismatch add zero confirmed causes. Two verified independent numerical defects in one API add two even if both recur at seed 44. |
| FR-6, RQ2 | Of 100 executable C++ lines, Native hits 20 and the combined arm hits 25 at the same generation prefix. Require 20 shared, zero Native-only and five combined-only lines, a 25% relative gain and 5 percentage points. Reject 18 shared here but allow it for an independent arm. Count a line from two APIs once. Keep Python separate. |
| FR-6, RQ2 | Start with seed-only line x. Native also hits x at draw 1. A failed draw counts toward 100. Only C2 adds y at draw 101. At 100 all rows have one line. With a sealed endpoint of 101 the blind table shows C2 with two and the rest with one. In a separate fixture with no Native hits, campaign sets {x} and {y} give blind counts 1 and 2 respectively. In the first fixture at timeout after draw 73 retain the one-line endpoint and mark 100 unreached. Extended hitting only y has one CPU-curve line. |
| FR-6, RQ2 | Of two successes only one is sampled for audit. The other alone hits y. Require both replays and credit y. Omit the entire second case, lose a child profile or change a replay outcome. Each blocks affected comparisons and selection using that row. Preserve campaign verdicts and costs. |
| FR-6, RQ3 | Hold both languages, yields, CPU and completeness fixed. Swap defects and pass/mismatch distributions between C1 and C5. Expect byte-identical blind tables in C1–C5 order. Reject a reordered row, revealing note or result link. After freezing, require the full reports to show the swap. |
| FR-6, RQ3 | Freeze C2. Check A1–A7 use 64 paths and 8 branch choices, with six new searches per seed. Reject a new A7 launch, inherited learning or a selector report exposing mismatch counts. On a Bandit tie with distinct winners, A6 takes the seeded winner and A7 the gain winner. |
| FR-6, RQ4 | With O={a}, M={a,b}, V={b,c,d}, J={c,e}, expect D1–D5 sizes 1, 2, 4, 4, 5. Count c once jointly, d only for Value and e only for Jacobian. Verify unchanged call and cost records. |
| FR-6, RQ5 | With B=10 CPU seconds and `C*` adding 2, each ceiling is 12. Native leaves 2 unused. Verified continuation after 1,000 draws starts at 1,001 with 2 left. Without continuation proof start independently with 12. If each spends its allowance, actual Extended increments are 2 and 12 respectively. |
| FR-6, RQ5 | Recover after 11 CPU seconds with 1 left. Include a required filter commit at 12, exclude one at 12.1 and charge the excess. Stop on uncertain entry. Exhaustion at 11 gives no matched 12-second observation. |
| FR-6, RQ5 | An eligible original without RO counts once. Add a verified mutant with five RO verdicts and expect two tests, even after second-order checks and recovery. A gated second-order skip preserves an eligible first-order result. A skip-only case, missing required second order or lost mutant representation adds zero. |
| FR-6, RQ5 | Commit ordinary execution hitting L at 11.8 CPU seconds. Its required filter hits F and finishes at 11.9 but commits at 12.1. At T=12 count L, exclude F and count zero verified tests and confirmed causes. If the remaining evidence commits at exactly 12 count both lines, one test and one subsequently confirmed cause. A clean execution still contributes its lines. Later replay changes no cutoff. |
