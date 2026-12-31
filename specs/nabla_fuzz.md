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
in both runs. The [batch driver](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L83-L144)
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

## FR-3 — Adapter interface

A **case** runs all applicable native checks on one original or mutant.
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
2. Search once per source, device and primary. Override
   `helper_torch.CopyInputs` only for the current mutant in its isolated
   process. Keep native copying for other inputs. Restore bindings in
   `finally` on every exit.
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

Before observing results, freeze the [execution plan](parallel_execution.md#fr-1--select-a-range-from-a-fixed-list),
source order, sampling and search rules, review criteria, audit sample and
comparison budgets. Pair by API and seed over **five independent repetitions
(seeds 42, 43, 44, 45 and 46)**. Isolate generation, execution and search
randomness so mutants cannot affect later sources. Record IDs and pairing gaps.

### End-to-end comparison

Run both configurations independently on **every API** with identical
NablaFuzz generation, native checks, second-order draw rules and logging.

- **w/o Mirage** — Run NablaFuzz on the original sources.
- **w/ Mirage** — Also run NablaFuzz on [Guided](#search-configurations)
  mutants and apply both RO checks. Finish each source's eligible primaries
  in order using the shallow budget.

Both sides allow up to **1,000 attempts and 800 seconds per API and seed**,
including initialization and generation. Report unfinished work.
Time post-run filtering separately and include it in total cost.
Use a **pilot** (small trial) to measure source reach. If the limit
prevents useful comparison, preregister a separate equal-time study
and report it independently.

### Controlled comparison on identical sources

- **Select** up to the first **100 distinct sources** per API and seed
  from the same 1,000-attempt stream, regardless of verdict. Identify
  duplicates by program, arguments and initial state, ignoring draw indices.
  Report failures, duplicates, shortfalls, size, finiteness, element type,
  differentiability and mode support. Separate large and unstable cases.
- **Freeze** the first eligible second-order program, inputs and random
  state. Reuse them across all qualifying sides, strategies and budgets.
  Apply the native gate independently. Retain unmatched results without
  attributing them to representation.
- **Run** originals first. Cycle through sources in order, finishing one
  eligible primary's search and feedback per visit until exhausted. Match
  pilot safety limits per API, seed and configuration. Record incomplete searches.

Derive all five rows from **one run per strategy and budget**. They measure
findings and cannot establish independent runtimes.

| Included checks | What they measure |
| --- | --- |
| Native on originals | Baseline findings |
| Native on originals and mutants | Gain from mutation alone |
| Both native sets plus RO-Value | Gain from comparing outputs |
| Both native sets plus RO-Jacobian | Gain from comparing derivatives |
| Both native sets plus both RO checks | Shared, exclusive and missed findings |

### Search configurations

A **path** orders transformations. Each **branch choice** tries one
backward construction step. Set `max_length=5` explicitly. The
[engine budgets](representation_mutation_engine.md#fr-3--search-and-retention)
bound work. One path can yield multiple cases.

| Study | Sources | Paths per primary | Branch choices per path |
| --- | --- | ---: | ---: |
| Shallow | All admitted sources | 16 | 8 |
| Deep | Preselected 5% of controlled sources | 256 | 32 |

Sample without replacement per API and seed using a separate recorded
seed. Round 5% to the nearest integer, half up. Report realized fractions,
including zero. Reset learning and compare deep versus shallow on that
subset separately from main totals.

**Coverage** tracks transformations reached during construction and
application. A **suffix** is a path's final steps. [Guided](path_explorer.md)
uses Bandit to learn from shared suffixes and coverage to break ties.
**Random** samples unseen paths uniformly.

Use Guided on all APIs. Pair both strategies across all five seeds on
a sample fixed before testing. Group APIs by pilot input size and AD
support. Include every nonempty group. Record boundaries, sample sizes,
selection seeds and IDs. Match corpus, order, resources, vocabulary,
parameter policy and budgets. Reset learning between APIs, strategies and studies.

| Strategy | `strategy` | `guided` | `suffix_depth` | `coverage_guidance` |
| --- | --- | --- | --- | --- |
| Guided | `bandit` | true | `adaptive` | true |
| Random | `random` | false | unused | unused |

Defer Greedy, fixed suffix depths 1, 2 and full, and adaptive Bandit without
coverage guidance until a reproducible detection or cost difference warrants
a separate study.

## Research questions and required reporting

Report per-seed outcomes, paired differences, medians, ranges and distinct
confirmed causes across seeds. Show denominators for all APIs and the common
eligible subset. Count attempts, sources, targets reached, eligible primaries,
constructed groups, retained keys, verified arrivals and comparisons by mode.
Separate missing input, unsupported, skipped, timeout, crash and integration
failures.

1. **Effectiveness.** Which defects did each workflow find or miss?
   Separate shared and exclusive causes, rediscoveries and new defects
   (including zero). Show raw differences, post-filter counts, grouped
   suspects (unexplained discrepancies), review outcomes and first-hit times.
2. **Oracle contribution.** Show differences and intersections across the
   five controlled rows by mode and order. Report rates of surviving copying,
   reaching AD and qualifying for comparison. Distinguish unavailable from
   agreeing checks.
3. **Representation properties.** Within each API, element type and mode,
   report disagreements per verified eligible comparison and sample sizes.
   Include nonstandard and zero strides, offsets, overlapping views, deferred
   sign or conjugation, channels-last storage (adjacent channel elements)
   and combinations. These groups overlap. Report associations only.
4. **Efficiency.** Compare full runs and two predefined limits per API and
   seed, equal target calls and equal [elapsed work time](parallel_execution.md#fr-2--own-each-item-once).
   Follow execution order.
   Charge partial work and every actual call in repeats, Jacobians, numerical
   checks, gradient functions and filtering. Credit only evidence complete
   by the cutoff. For RO checks use the [first recoverable verdict commit](oracle.md#fr-2--pair-selection-and-execution)
   for each limit. Separate provisional snapshots from sealed call reports
   and retained findings from budgeted counts.
   Mark missing or uncertain pairs unavailable.

Report sources reached, paths, new keys and classes, coverage, verified
cases per CPU-hour, allocated and consumed CPU-hours, elapsed time, bytes
written and retained, and phase costs including generation, logging,
recovery, verification and review. Report the strategy sample separately.
Coverage alone cannot establish detection.

## Example and acceptance criteria

For `torch.square`, compare a double-precision CPU tensor `[1, 3, 5, 7, 9]` with
`torch.arange(12, dtype=torch.float64)[1:10:2]`. A clone may reduce stride
and offset from (2, 1) to (1, 0). Require (2, 1) at mutant entry, outputs
`[1, 9, 25, 49, 81]`, diagonal Jacobians `[2, 6, 10, 14, 18]` in both AD
modes and five passes. Replay without regeneration or search.

| Requirement | Evidence for acceptance |
| --- | --- |
| FR-1–2 | Verify both runs use the same PyTorch 1.11.0 CPU build. With Mirage disabled, match native results on crashes, unstable repeats, NaNs, skips and numerical failures. Verify the two-pass gate, second program and four filter directories. |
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
| FR-6 | Select five of 100 sources for depth. Verify both budgets, stable order, seeds, calls and initial learning state across uninterrupted CPU partitions. Report no-input APIs and timeouts separately. |
