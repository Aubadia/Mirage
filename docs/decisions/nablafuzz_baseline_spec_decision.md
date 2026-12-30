# Specify the NablaFuzz comparison and CPU execution

## Request

The user approved a repository specification change on `feat/NablaFuzz` at
`acaf637e`. Retire the Centaur milestone, extract its shared contracts and
make NablaFuzz the first comparison baseline. Keep the other existing
specifications intact except for broken dependencies and contradictions.
Only Parallel Execution needs a broad rewrite. Define unfamiliar terms before
use. No runner, CLI implementation, dependency change or experiment is in scope.

## Inherited evidence

- [Repository instructions](../../AGENTS.md) require separate component
  contracts, a decision log, independent review and human approval. The
  Notion search for Mirage and NablaFuzz found no matching specifications.
  The new documents are review drafts. No Notion edits or implementation
  approval are implied.
- [Original design at acaf637e](https://github.com/Aubadia/Mirage/blob/acaf637e/specs/milestone.md)
  supplies the engine, group reconstruction, replay and comparison invariants.
  Keep the storage and search semantics in the existing component specifications.
- The [paper](https://arxiv.org/abs/2302.04351) and [import record](nablafuzz_decision.md)
  identify the reference implementation. Follow the imported PyTorch entry
  points when their behavior differs from help text. Compare on CPU only.
- The [previous experiment](https://github.com/Aubadia/Mirage/blob/8568bdf0/docs/milestone_rq.md)
  motivated wider input coverage, retaining derivative evidence and grouping
  repeated symptoms. The reviewed observations in job 1070719 include 9,309
  CELU observations for one historical defect. On 2.15.0 the first confirmed
  logdet hits inspected in the saved journals were at paths 88 and 113 for
  adaptive and random search respectively, counting from one within a primary.
  These observations motivate a deep sample. They do not predict new results.

## User decisions

- Use NablaFuzz generation on both sides, verify the original on CPU 1.11.0
  and compare the same validated CPU port on 2.15.0. This supersedes the
  proposed CUDA port. Reuse native outputs and Jacobians instead of scheduling
  separate gradient executions.
- Compare complete workflows and matched inputs. Use five repetitions,
  1,000 generation attempts per API, up to 100 controlled sources, 16 paths
  with 8 branch choices and a separate 5% deep sample at 256 and 32.
  Compare Random and guided adaptive search first. Defer the other five
  strategies.
- Use inclusive API ranges, independent CPU processes and NablaFuzz summaries.
  The user chose one compact case record and representative reproductions
  after reviewing the risks of duplicating program files and sharing temporary
  files. Keep two progress snapshots. Put persistence in Parallel Execution.

## Contract decisions

- Preserve the engine's public result and full active search evidence. A
  compact permanent success record is safe only after the adapter consumes
  the result and commits the required counts and reconstruction data.
- Pair observations within an AD mode by their logical input and output
  coordinates. A CPU probe using the imported `get_jacobians` on
  `(x+2y, 3x+4y)` returned reverse blocks [1,2,3,4] and forward blocks
  [1,3,2,4]. Positional comparisons across the two lists can mislead.
  Keep the native classification available for audit. Use the upstream
  tensor tolerances for comparable finite entries to isolate the new
  comparison dimension. This may miss small differences.

## Baseline design decisions

- [NablaFuzz](../../specs/nabla_fuzz.md) defines the proposed
  `NablaFuzzAdapter` and connects `torch_test.py`, `torch_adtest.py`,
  `helper_torch.py`, `gradcheck.py` and `torch-diff-filter.py`. Native
  outputs and derivatives suffice for comparison. Extra executions would
  change cost and introduce different derivative inputs. Keep all native
  checks, including the separately generated second-order program.
- In the CPU slice probe, cloning converted stride 2 and offset 1 to
  stride 1 and offset 0. Reconstruct the selected group on fresh storage
  after copying and before differentiation. Check every relevant call
  at entry. Replacing arguments at the target can discard the direction
  being differentiated or a numerical perturbation. Exclude lost layouts
  per observation. This can narrow the population supporting a comparison.
- Use the native 800-second API limit for the timed comparison. Apply the
  shallow budget to that integration and record sources left untested.
  Measure filtering separately and include it in total cost. Reserve
  source-first scheduling and deeper searches for controlled attribution.
  Results derived from a shared run cannot establish independent runtimes.
- Use consecutive seeds 42–46. Choose the first distinct controlled inputs
  in generator order and round each API's 5% deep allocation half up.
  Small APIs may have no deep cases. Report the resulting coverage. Freeze
  the strategy sample by size and AD support before comparing outcomes.
  The pilot must still set the group sizes, safety limits and analysis
  budgets. The 2.15.0 port needs independent validation.

## Parallel execution decisions

- [Parallel Execution](../../specs/parallel_execution.md) specifies
  `mirage nabla-fuzz --api-start I --api-end J` with both endpoints included.
  Number from 1 to match upstream progress reporting. The list can be frozen
  with `--list-apis`. Its content, the plan and the item identity survive
  repartitioning. A new unconfigured root runs the native CPU baseline.
  Both comparison workflows need a prepared plan. The actual installed
  `mirage:main` remains a placeholder.
- Each range needs a private working directory and per-item ownership.
  Concurrent writers would race over `temp.py`, reset filter summaries or
  mix native counts. Keep 37 native fields and raw tuples. Count cases from
  stable IDs since one pair of different labels can increment two columns.
  Filter every applicable program in isolation before selecting category
  representatives. This saves permanent space but needs temporary capacity.
- Treat the two checkpoints as recovery data. Keep the bounded journal and
  active validated groups until committed, including work needed by the
  preceding checkpoint. Compact success records share reconstruction data.
  An audit sample and representative evidence guard against grouping distinct
  failures and against unreproducible program files.

## Retire the milestone

- Remove `specs/milestone.md` with the new Parallel Execution contract.
  The two old links into its environment and crash-recovery sections would
  otherwise break. Git retains the prior design. Redirect only dependent
  clauses of Architecture and Path Explorer. The Registry's single wording
  change makes its gradient variables part of native differentiation.
  Its active-group checkpoint obligation remains. No search algorithm,
  coverage definition, tensor state or transformation rule changed.
- The artifact audit found upstream sources, database material and the
  NablaFuzz guide in use. There were no superseded campaign outputs to
  remove. Keep all historical evidence. No code, package, tests, baseline
  files or generated experiment artifacts are part of this change.

## Verification

The existing environment lacked pytest. `uv run --no-sync pytest tests`
could not start it. With a temporary uv overlay of the locked testing
packages, all 11 existing tests passed before the spec changes. The first
staged tree passed repository checks, link and anchor checks and Python
syntax checks on the two new interface blocks.
