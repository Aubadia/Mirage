# NablaFuzz

Review draft for Mirage's first baseline, the testing tool against which we
measure improvements. The question is whether changing how a tensor stores
the same values exposes defects that checks of automatic differentiation
already in NablaFuzz miss. The commands and interfaces below specify future
behavior. They do not describe an installed integration.

## Terms and scope

- A target **API** is the PyTorch function, method or module invocation under
  test. A **source** is a generated program with concrete inputs. A **corpus**
  is an ordered collection of sources. A **seed** sets the initial state of
  a random generator. Saving a seed alone cannot recover database samples.
- A tensor's **representation** includes strides (steps between elements),
  storage offset (where the first element starts), shared memory and flags
  that defer a sign change or complex conjugation. A **mutant** here keeps
  the source's logical values and changes representation. NablaFuzz's own
  mutation changes the input description *before* the source exists.
- **Automatic differentiation (AD)** follows program operations to compute
  derivatives, starting from inputs in forward mode or outputs in reverse
  mode. A **Jacobian** is the matrix of partial derivatives of outputs with
  respect to inputs. Numerical differentiation estimates derivatives using
  nearby input values. A **gradient** collects the derivatives of a scalar
  with respect to its inputs. Second-order testing differentiates a gradient
  function.
- An **oracle** judges results against an expected property. The native oracle
  compares execution modes for one representation. The [Representation Oracle
  (RO)](oracle.md) compares the same mode across two representations. The
  **adapter** connects NablaFuzz to Mirage and supplies observations to both.
  A **filter** reviews a candidate discrepancy for possible numerical
  explanations. A **pilot** is a small trial to validate the experiment
  before selecting the formal limits.

Use the PyTorch implementation from the [imported source](../baseline/NablaFuzz/README.md)
at [b65693b00229c34e4f193e7f25ef70bb7f17ae5c](https://github.com/ise-uiuc/NablaFuzz/tree/b65693b00229c34e4f193e7f25ef70bb7f17ae5c).
The [paper](https://arxiv.org/abs/2302.04351) describes the method. The
[repository guide](../docs/pseudocode_and_architecture/NablaFuzz/README.md)
traces the actual Python entry points. Keep this source unchanged.

## FR-1 — Native baseline and compatibility

A **port** adapts the tool to changed library interfaces. Use only the host
processor (CPU), with no graphics processor (GPU). The [batch driver](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L83-L144)
launches one process per API with an 800-second timeout and does not forward
its device option. No cross-device comparison or GPU allocation belongs to
this experiment.

| Environment | Required evidence |
| --- | --- |
| Original on PyTorch 1.11.0 CPU | Follow the [upstream requirements](../baseline/NablaFuzz/requirements.txt). Compare the untouched tool with the adapter observing the same cases without representation changes. |
| Comparison on PyTorch 2.15.0 CPU | Use the same reviewed compatibility changes on both sides, with identical Python, PyTorch build, libraries, hardware and numerical settings. Compare the port alone and through the observing adapter. |

Record the port's code revision, patch, environment and deviations.
Check imports, generated names
shared across Python execution scopes, AD helpers and the removed
`check_sparse_nnz` argument in [NDCheck](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L323-L345).
Verify behavior on ordinary tensors and explicitly report unsupported
sparse tensors (those storing only selected elements).
Do not treat an argument error as a derivative failure.

Before formal runs, compare API inputs, actual calls, outputs, derivatives,
exceptions, early returns, first- and second-order classifications and filter
decisions within each build. Exercise normal and failed cases. Require zero
unexplained adapter differences and a reviewed explanation for any changed
port semantics. An unverified port blocks formal claims. Never pool versions
or compare an original 1.11.0 run against Mirage on 2.15.0.

## FR-2 — Generation and native execution

1. Read the sorted API names and source records from the imported MongoDB
   database, which stores prior API calls. Follow [testAPI](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L158-L185):
   sample a record, apply native mutation, then generate a program. Preserve
   the generator's input size limit of 1,024 tensor elements and its float
   candidate policy. Record attempts even when generation fails.
2. Freeze the actual source. Keep the database snapshot identity, chosen
   records and arguments, generation index, generated function and input
   code, concrete values or verified reconstruction data, object sharing,
   module state, non-tensor arguments and random states. Assign a stable
   `corpus_id` including API, repetition, generation index and a digest
   (content fingerprint). Track equivalent concrete inputs separately from
   repeated draws. Isolate generated programs with resource limits and no
   access to credentials or unrelated files.
3. Preserve the [native test order](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L24-L95).
   Run directly up to ten times to check stability and NaNs (undefined
   numeric values). Compare reverse and forward AD status and values against
   direct execution. When both pass, compare their Jacobians. Preserve early
   exits and numerical checks for each remaining passing direction.
4. Only a first-order pair of passes enters the [second test](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L209-L265).
   It [draws another seed](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L821-L841),
   generates inputs again and tests the function returned by `Grad`.
   Give this material its own identity under the parent case. Preserve the
   original gate on each side. Never treat regenerated inputs as the original
   point. A mutation applies there only if independently validated for those
   inputs. Record loss of eligibility without claiming mutation coverage.
5. Preserve the [native post-run filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L265)
   on all applicable reverse-versus-forward and AD-versus-numerical gradient
   candidates of both orders. Keep before and after counts for NaNs, precision
   loss and instability near the input. The script calls `Filter(fn, ...)`
   even on second-order files. Verify a second-order finding separately with
   the actual gradient function. A filter pass alone cannot establish a bug.

## FR-3 — Adapter interface

A **slot** is the path to a tensor in the actual arguments. The **primary**
is the tensor selected for change. A **group** contains it and all slots
sharing its storage. A **recipe** saves the operations, parameters and
group placement required to reconstruct a specific variant. Use the
[engine types](representation_mutation_engine.md#fr-1--mutation-interface)
and the [oracle types](oracle.md#fr-1--comparison-interface). A case is one
original or one eligible variant including all its native checks.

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

The adapter owns the execution order and calls the RO on eligible captured
pairs. The scheduler only assigns work and provides recovery storage.
`mutation=False` disables only Mirage representation changes. Keep the
native generator's `mutate=True`, its classifications and its call order.
A failed integration must retain the last verified evidence separately from
the target outcome.

## FR-4 — Preserve the representation through input copying

The [native helper](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L240-L345)
clones each input. A clone may pack a slice into adjacent memory, lose its
offset or split shared storage. An API may therefore receive an ordinary
tensor even after a successful search.

1. On the native path capture the actual arguments to the generated
   function and to the target, including method receivers and module calls.
   Resolve the original slots after native preparation. Exclude ambiguous
   bindings and groups the adapter cannot replace as a whole.
2. Search once per source, device and primary. Use the [engine's recipe](representation_mutation_engine.md#fr-4--reconstruction-and-recovery)
   for each eligible group. In the isolated process temporarily bind
   `helper_torch.CopyInputs` for this variant. Keep the original helper
   for unchanged inputs. Never replace tensor cloning globally.
3. Let native copying and requested type conversion finish. Before enabling
   gradients on the replacement, build the group on **fresh** storage with
   no gradient history. Restore the saved offsets, strides, views, delayed
   sign and conjugate flags, repeated objects and required sharing. Use
   current logical values, including any deliberate perturbation. Enable
   gradients according to the native mode. Restore all bindings in a
   `finally` block, including on early return and error.
4. At each target call verify values, shape, element type, device, sharing
   and [representation key](coverage_and_deduplication.md#fr-2--representation-deduplication).
   Record the state after reconstruction and the state at entry. Verify
   the actual representation difference from the corresponding reference.
   Compare the actual logical directions and random draws where relevant.
   Identical seeds alone cannot establish equality. Observe without changing
   arguments at the call boundary. Overwriting the input there can erase
   derivative information or numerical perturbations.

| Mode | Additional checks |
| --- | --- |
| Direct (`DirectInv`) | Reconstruct independently on each repeat. Preserve the original gradient flags. |
| Reverse AD (`RevInv`) | Use separate fresh groups for the value and Jacobian calls. Bind distinct input variables independently, including unchanged inputs. |
| Forward AD (`FwdInv`) | A dual tensor carries a value and a direction of change (tangent). Reconstruct before `make_dual`. Preserve the tangent and check the value's representation through every derivative call. |
| Numerical (`NDCheck`) | Preserve higher precision and both sides of each numerical perturbation. Check layout relative to the converted inputs. Exclude unsupported overlap from numerical evidence. |
| Second order and filtering | Bind the actual generated program and current inputs. Validate the representation again, including any neighboring values used by the filter. |

The [stability filter](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L94-L127)
computes a nearby input with `tensor.clone() + delta`. It calls `CopyInputs`
for the value but passes that nearby input directly to
`get_numerical_jacobian`. Inspect the calls inside this helper too. Preserve
the native filter result if its layout changes or cannot be verified.
Exclude that result as evidence of stability under the changed
representation and request independent review.

The generated function may itself introduce a view, a tensor interpreting
another tensor's storage. Record it on both sides. Only credit
a change that survives at entry and can be attributed to the recipe.
If it disappears, record `representation_lost` for that mode. If the
expected state cannot be established, skip that comparison with a reason.
Preserve every other valid observation. Never silently substitute a contiguous
copy. Capture the helper returns before the native driver reduces them to
labels. This includes the actual Jacobians from [get_jacobians](../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L2237-L2366).
Keep native classifications intact even when coordinate alignment explains a
difference during review.

## FR-5 — Attribute a finding to the checks that saw it

Keep the raw native result for each order, the post-run filter decision and
the [RO decisions](oracle.md#fr-2--pair-selection-and-execution) separately.
A **suspect** is an unexplained discrepancy eligible for review.
A **pair** matches a mutant with an observed, eligible reference for one
mode at one point. Use the source's native observation when qualified.
Record the exact reference ID and any fallback. Missing observations skip
only affected checks. Include each native result once even if several
mutants share a reference.

- **RO-Value** compares returned values within direct, reverse and forward
  execution separately. **RO-Jacobian** compares first derivatives within
  reverse and forward AD separately. Capture both from native executions.
  No additional target call, differentiation or second-order RO is scheduled.
- Native checks on verified mutants measure what changing representation
  adds on its own. Preserve results from calls that lost the change in
  operational totals. Exclude them from claims about that change. Require
  evidence for every contributing call of the claimed check.
- Follow [numerical decisions](oracle.md#fr-3--numerical-decisions) and
  [review](oracle.md#fr-4--review-and-attribution). Count independent
  verified causes, retain all
  detecting modes and report overlaps and losses as well as additions.
  Audit filtered results, including finite discrepancies. Never classify
  the remaining unreviewed cases as false positives.

## FR-6 — Reproducible comparisons

Freeze a plan before looking at results. Include the API list, database
snapshot, versions, resource limits, timeout, source order, sampling rules,
search settings, review criteria, audit sample and comparison budgets.
Use [Parallel Execution](parallel_execution.md) for inclusive API ranges,
isolated processes, summary files and restart behavior. Run **five**
independent repetitions with seeds 42, 43, 44, 45 and 46. Pair by API and
seed. Keep generation, program execution and search randomness separate.
In particular, running a mutant must not advance the next source's generator.
Record actual source identities and any departures from pairing.

### End-to-end comparison

Measure two independent workflows on **every** listed API on the same
2.15.0 CPU build. One runs the native port alone. The other runs it on
originals and guided mutants with both RO comparisons. Both start with
NablaFuzz generation, use the same logging rules and admit at most 1,000
generation attempts per API and seed. Keep the native checks and gate on
second-order testing intact. Use the shallow search settings below for the
integrated workflow. After each source run its eligible primaries in order
before advancing to the next source. Keep unfinished work visible.

Use the upstream 800-second limit per API for this comparison on both
sides. Count initialization and generation within it. Measure the post-run
filter separately and include it in total workflow cost. A pilot must check
how many sources the integrated workflow reaches under this limit. If the
limit prevents useful comparison, register a separate equal-time study
before collecting results. Keep the original limit's results separate.

### Controlled comparison on identical sources

For each API and seed freeze up to the first 100 distinct materialized
sources from the same ordered generation stream of up to 1,000 attempts.
Determine distinctness from the program, concrete arguments and initial
state, ignoring draw indices. Preserve failed and duplicate draw counts and
shortfalls. Select without looking at verdicts. Describe input size, finite
values, element type, differentiability and supported modes. Include large
and unstable cases in their own reported groups when present.

For each source, freeze the second-order program, inputs and random state
on the first eligible draw. Reuse this material for all eligible sides,
strategies and budgets in this controlled study. Keep the native first-order
gate independent on each side. If only one side qualifies or the second
inputs cannot be matched, retain its native outcome and exclude the
unpaired result from representation-only attribution. In the end-to-end
study keep native draws and report them as part of the whole workflow.

Run the originals first so that all selected sources receive attention.
Then visit one eligible primary per source in source order, repeating until
all are visited. Finish each primary's search and feedback before advancing.
Use matching per-item safety limits set in the pilot for this study. Record
incomplete searches. Compare these sets of results from **one** captured
execution per strategy and budget. The rows describe which findings to
include, so they cannot supply timings for independently running each row.

| Included checks | Question answered |
| --- | --- |
| Native on originals | What did NablaFuzz detect on these inputs? |
| Native on originals and mutants | Which additional defects did native AD checks detect on changed representations? |
| Previous native checks plus RO-Value | What does comparing outputs add? |
| Same native checks plus RO-Jacobian | What does comparing derivatives add? |
| Same native checks plus both | Which findings are shared, exclusive or still undetected? |

### Search configurations

A **path** is an ordered sequence of transformations. A **branch choice**
tries one step of reverse construction toward a tensor that can produce
the target values. Pass `max_length=5` explicitly. Apply the
[engine's charging rules](representation_mutation_engine.md#fr-3--search-and-retention).
The limits bound work. A single path can yield several cases.

| Study | Sources | Paths per primary | Branch choices per path |
| --- | --- | ---: | ---: |
| Shallow | All admitted sources | 16 | 8 |
| Deep | Preselected 5% of controlled sources | 256 | 32 |

For each API and seed, draw the deep sample without replacement using an
independent recorded seed. Round 5% to the nearest integer, half up. Record
zero allocations and realized fractions. Restart from empty search state
and report the same subset's shallow outcomes alongside the deep run.
Do not add the deep results to the main totals.

**Coverage** records which transformations were reached during construction
and application. A path's **suffix** consists of its final steps. Bandit
uses outcomes from paths with shared suffixes to choose future paths.
**Guided** uses the [Path Explorer](path_explorer.md) to learn from earlier
outcomes and break ties using coverage. **Random** samples unseen paths
uniformly. The main study uses Guided on every API. On a sample fixed
before testing, pair Random and Guided for all five seeds. Group APIs by
input size and available AD modes from the pilot, record the group boundaries,
sample sizes, selection seeds and selected IDs, and include every nonempty
group. Keep corpus, order, resources, vocabulary, parameter policy and
budgets identical. Reset learning between API items, strategies and studies.

| Strategy | `strategy` | `guided` | `suffix_depth` | `coverage_guidance` |
| --- | --- | --- | --- | --- |
| Guided | `bandit` | true | `adaptive` | true |
| Random | `random` | false | unused | unused |

Defer Greedy, Bandit with fixed suffix depth 1, 2 or full path, and adaptive
Bandit without coverage guidance. Revisit them in a separate study if the
paired results indicate a reproducible detection or cost difference that
needs explanation.

## Research questions and required reporting

Report per-seed results, paired differences, medians, ranges and the union
of distinct confirmed causes. Show the full API list and the common
eligible subset with denominators. Trace attempts through generated sources,
reached targets, eligible primaries, constructed groups, retained keys,
verified arrivals and completed comparisons by mode. Distinguish no input,
unsupported, skipped, timed out, crashed and integration failures.

1. **Effectiveness.** How many defects does each workflow expose? Separate
   rediscoveries from new findings, and list causes found by both or only
   one. Include raw differences, post-filter counts, grouped suspects,
   review outcomes and time to first detection. Report zero new defects
   explicitly when applicable.
2. **Oracle contribution.** On the frozen sources report set differences
   and intersections for all five rows, by mode and order. Show how often
   mutations survive copying, reach AD and support each comparison. Separate
   unsupported checks from agreement.
3. **Representation properties.** For each property or combination, divide
   disagreements by eligible verified comparisons within API, element type
   and mode. Include nonstandard and zero strides, offset, overlapping
   views, delayed sign or conjugation and channels-last storage (channel
   elements adjacent). Report associations and sample sizes. Properties
   can overlap, so the totals need not add up.
4. **Efficiency.** Report full cost and matched cost separately. For each
   API and seed compare chronological results under equal target-call
   limits and separately under equal elapsed-time limits fixed in advance.
   Count actual calls inside repeats, Jacobian computations, numerical
   checks, gradient functions and filtering. A Jacobian can require many
   calls. Include partial work in cost. Count only evidence complete by the
   cutoff, without skipping expensive cases or crediting later filter
   results early. Mark missing or uncertain pairs unavailable. Report
   reached sources, paths, new keys and classes, engine coverage, verified
   cases per CPU-hour, allocated and consumed CPU-hours, wall time, bytes
   written and retained, and costs by phase. Account for generation,
   logging, recovery, verification and review explicitly. Report the
   strategy sample separately. Coverage alone cannot establish detection.

## Example and acceptance criteria

For `torch.square` on a CPU tensor with values `[1, 3, 5, 7, 9]`, use
`torch.arange(12, dtype=torch.float64)[1:10:2]` as the changed representation.
A plain clone can produce stride 1 and offset 0. Require stride 2 and offset
1 at the target for the mutant. Both sides return `[1, 9, 25, 49, 81]`
and a diagonal Jacobian with entries `[2, 6, 10, 14, 18]` in both modes.
Expect all five comparisons to pass. Replay a retained example without
regenerating inputs or searching again.

| Requirement | Evidence for acceptance |
| --- | --- |
| FR-1–2 | Check both builds against their own native results. Exercise a crash, unstable repeats, NaNs, skipped inputs, a failed numerical check and the two-pass gate. Verify the actual second program and all four filter directories. |
| FR-3–4 | Observe all ten stable direct calls on fresh storage, the reverse and forward derivative calls, numerical perturbations and filter calls. A forced contiguous copy at entry records loss. Failed injection leaves native bindings and the next case intact. |
| FR-4–5 | Test repeated arguments, shared views, deferred flags and multiple outputs. For an expanded zero-stride input retain verified reverse evidence even when a forward or numerical check is unavailable. Count no extra calls when enabling RO. |
| FR-2, FR-5 | Give two sides different second-order inputs or let only one side reach the gate. Preserve native findings without crediting the change in representation. |
| FR-4 | Force layout loss only on a filter neighbor's numerical call. Keep the filter label and flag the missing stability evidence. |
| FR-5 | In a comparator test, alter both captured mutant Jacobians after native testing. Only RO-Jacobian flags the injected change. In a live run preserve any native numerical detections too. |
| FR-6 | With 100 distinct sources select five for depth. Confirm 16/8 and 256/32 separately. Match order, seeds, calls and initial learning state across CPU ranges in uninterrupted runs. Include an API with no inputs and a timeout. Mark incomplete work separately. |
