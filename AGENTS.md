# Mirage Agent Instructions

## Project Scope

Mirage is a **software testing research project**. It studies whether deep learning frameworks produce consistent outputs and gradients when tensor representations change but logical values stay the same. The research focuses on numerical correctness, test coverage and reproducibility. Cybersecurity research and attacks on other people or their systems are outside the project's scope.

### What a test does

For example, a test calls `torch.matmul(x, w)` with a contiguous matrix `x` of shape `(2, 3)` and stride `(3, 1)`. It then calls the same function with a matrix that has the same entries and shape but stride `(1, 2)`, keeping `w` unchanged. The test verifies the actual inputs at the call boundary and compares the products and, when applicable, the gradients with respect to both matrices.

The [milestone](specs/milestone.md) uses Centaur's saved test cases and two complementary comparisons. Centaur compares CPU and CUDA results. Mirage compares tensor representations on the same device. Each comparison stays within one PyTorch build.

### Terminology used in the code and specifications

| Term | Meaning in Mirage |
| --- | --- |
| Target API | A framework function or method executed inside a test worker, such as `torch.matmul`. |
| Probe and reachability | The test program's `probe` function calls the API. Execution evidence shows whether the call occurred and which tensors reached it. |
| Fuzzing and mutation | Generate or vary test inputs. A representation mutation changes properties such as strides, storage offsets or view layout while preserving logical values and required aliases. |
| Path and coverage | A path is an ordered sequence of tensor transformations. Coverage counts the operations and combinations actually observed during construction and forward execution. |
| Oracle | A comparison rule for recorded outputs, gradients or execution outcomes. |
| Crash and replay | Record a failed test execution and its context. Replay reconstructs a selected case from saved inputs and parameters in a compatible environment. |

### Execution boundaries

Run tests on local fixtures or authorized compute resources. Slurm schedules workers on allocated CPUs and GPUs. Keep generated programs isolated, enforce resource limits and restrict their access to the test inputs and files they need. Keep credentials and unrelated data outside the test environment.

Record a discrepancy as a suspect until reproduction and review establish its cause. Distinguish framework behavior from invalid inputs, unsupported operations, numerical variation, integration errors and resource failures. A worker exit alone cannot establish a framework defect.

### Local and Slurm execution

Before running compute-intensive work, check for Slurm with `command -v sbatch` and the environment variables `SLURM_CLUSTER_NAME` and `SLURM_JOB_ID`. Check for `sbatch` even on login nodes where no job ID is set.

- **On Nano4 or any other Slurm system, submit all compute-intensive work with `sbatch`.** This includes CPU-only workloads, full test suites, GPU tests, corpus preparation, benchmarks, pilots and campaigns. Never run these directly on a login node or launch them with an interactive `srun`. Inside a submitted batch job, run the workload directly or use `srun` for job steps.
- Lightweight work such as editing files, inspecting Git changes, checking syntax and monitoring jobs can run directly. If Slurm is detected but submission fails or `sbatch` is unavailable, report the blocker and keep heavy work off the login node.
- On a local machine without Slurm, run tasks directly within the available CPU, memory and GPU limits.

Use [scripts/nano4.sbatch](scripts/nano4.sbatch) with an absolute frozen campaign directory for execution or `--cli COMMAND` for preparation, reporting and replay as described in the [Nano4 runbook](docs/milestone.md). For other workloads, save the following template as a batch script, insert the workload and submit it from the repository root with `sbatch <script>`. These defaults are for Nano4. Adjust resources to the workload and use the site's account and partition on other clusters.

```bash
#!/bin/bash
#SBATCH --account=ACD115198
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00

source "$HOME/.bashrc"
set -eo pipefail
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)

finish() {
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish EXIT

cd "${SLURM_SUBMIT_DIR:?Submit from the Mirage repository root}"
# Insert the workload here.
```

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| Program Generator | Generate test programs for a target API from its documentation and other available evidence. Generate and validate inputs, verify that the program reaches the target API, and save valid programs and inputs for replay. |
| Representation Mutation Engine | Explore ordered paths over chosen sets of transformations. Construct inputs with the same logical values and a different representation. Preserve the original inputs and required alias relationships, deduplicate paths and representations, and measure construction and forward coverage separately. |
| Oracle | Run the same test program on a semantically valid reference input and on the mutated input. Compare the required forward and backward observations, handle execution failures, and record unexplained discrepancies as suspects. |

Read [the architecture specification](specs/architecture.md) and the relevant component specifications before changing component boundaries or shared interfaces. Keep components independently testable and use approved interfaces for cross-component data. Keep search policies, coverage definitions, numerical comparison policies, and service configuration in the relevant specifications.

## Spec-Anchored Development

Spec-Anchored is a form of Spec-Driven Development (SDD) that uses the approved specifications as the shared source of truth for engineers and agents. Before development, agree on requirements, design, and expected behavior. During development, the agent implements the approved specifications while engineers review, make decisions, and verify the work. After development, keep the specifications and code in sync through reviewed changes.

Maintain one specification per component in both Notion and the repository. Use the component name as the Notion page title and store the corresponding file directly under `specs/` as `specs/<component_name>.md`. Use lowercase names with underscores, as in [Path Explorer](specs/path_explorer.md). A specification may cover multiple implementation files.

The headings **Requirements** and **Design** are optional. When either heading appears, interpret that section according to the corresponding definition below. If either or both headings are absent, read the specification as written. Do not flag a missing heading as a gap or require the content to be split into separate sections.

- **Requirements** define the component's purpose, observable behavior, and acceptance criteria. Give functional requirements stable IDs such as `FR-1`. Document public interfaces with type annotations and docstrings, including preconditions, return values, and expected exceptions where applicable. Include relevant constraints, invariants, and an end-to-end example.
- **Design** describes the technical approach and execution flow. Link design decisions to the applicable requirement IDs. Include data structures, algorithms, internal interfaces, and dependencies where they clarify the implementation.
- **Humans author and approve specifications.** Agents may review human-authored drafts and flag gaps or inconsistencies.
- **Before each implementation task**, verify that every affected component has a file at `specs/<component_name>.md`, that it has passed human review, and that it matches the approved specification in Notion. Report any missing, unreviewed, or conflicting specifications and identify the affected behavior and files. Resolve these issues through human review before implementing the affected behavior.

## Minimal Change and Scope Control

- Make the smallest sufficient change necessary to satisfy the user's request.
- Treat the requested scope as a strict boundary, not a suggestion.
- Preserve existing content, structure, terminology, formatting, interfaces, and behavior unless changing them is necessary for the requested task.
- Do not rewrite entire files when localized edits are sufficient.
- Do not perform unsolicited refactoring, renaming, reformatting, cleanup, or architectural changes.
- Do not modify unrelated files or sections, even if you identify potential improvements. Report such improvements separately.
- For documentation and academic writing, preserve the original wording and organization of all unaffected sections.
- If satisfying the request requires substantial changes beyond the original scope, explain why and obtain explicit approval before proceeding.
- Before completing the task, inspect the diff and revert any unnecessary changes introduced by the current task. Preserve pre-existing user changes.
- Record nontrivial assumptions, decisions, and deviations in the corresponding `[TaskName]_decision.md`.

Every changed line must have a clear justification directly related to the user's request.

## Experiment Artifact Lifecycle Management

- Maintain a single authoritative version of the experimental implementation, configuration, and corresponding results.
- After modifying the implementation, experimental methodology, configuration, or evaluation protocol, audit all existing experimental artifacts for consistency with the current version.
- Proactively identify and remove obsolete or redundant experimental artifacts, including outdated results, logs, checkpoints, intermediate files, temporary scripts, and generated reports, when they satisfy all of the following conditions:
  - They are no longer consistent with the current experimental implementation or methodology, or have been superseded by equivalent validated artifacts.
  - They are no longer referenced by active experiments, analysis scripts, reports, or documentation.
  - They are not required for reproducibility, historical comparisons, regression testing, or future experiments.
- Do not retain obsolete artifacts merely for archival purposes unless explicitly requested.
- Before deletion, verify artifact dependencies and ensure that no active or pending experiment relies on them. If an artifact's future usefulness cannot be confidently determined, ask for clarification before deleting it.
- Record all cleanup decisions in the corresponding `[TaskName]_decision.md`, including:
  - Which artifacts were removed.
  - Why they were considered obsolete or redundant.
  - How their lack of remaining dependencies was verified.
- Perform this audit and cleanup as part of task completion, rather than waiting for an explicit cleanup request.

## Task decisions and completion

For **every user-requested implementation or modification**, create and maintain `docs/decisions/[TaskName]_decision.md`. Replace `[TaskName]` with a descriptive task name. Start the log when work begins and update it as evidence, scope, and implementation change.

- Separate explicit user requirements, inherited decisions (cite their source), and newly introduced assumptions or independent decisions.
- Document all material assumptions, independent decisions, design changes, and deviations from the original requirements. For each decision explain the rationale, consequences, and affected components or workflows. Record what superseded a decision if it changed.
- Keep the log synchronized with the final implementation, including actual entry points and verification results. Report unresolved assumptions and decisions requiring user confirmation to the user.

### One canonical implementation

When optimizing, improving, or refactoring, modify the current implementation by default. Avoid permanent parallel copies such as `v1`, `v2`, and `v3`. Temporary implementations are permitted for development, experimentation, and evaluation.

Use stable names that describe the component or its behavior across code, public interfaces, configuration, specifications, documentation, and operational workflows. Keep temporary experiment IDs, optimization rounds, internal version labels, and codenames out of canonical names and defaults.

- Once a final implementation is selected, consolidate it into one canonical implementation. Remove obsolete implementations, redundant configurations, temporary names and entry points, and stale references. Preserve historical implementations through Git history.
- Update every affected caller, experiment runner, script, configuration, test, and document. Check actual imports, command resolution, defaults, and overrides. Verify that someone unfamiliar with the experiments can configure, run, document, and explain the canonical implementation. A missing or invalid selection must never silently run an obsolete implementation.
- Keep explicitly required experimental baselines and ablations. Name each by its purpose or how it differs from the canonical implementation and document how to select it.
- In user-facing communication, reports, and decision logs, describe experiments by purpose, workload, and relevant settings. Include historical labels only when needed to locate or distinguish evidence.
- Preserve original artifacts, execution records, and evidence references without renaming or rewriting them for consistency. Retain identifiers needed for reproducibility, including framework versions, requirement IDs, Git revisions, and job IDs.
- If existing decisions and experimental evidence do not determine the intended implementation, ask the user before selecting or removing one.

### Completion checks

Before declaring the task complete, verify all four items and record concrete evidence in the decision log and completion report.

1. Check functional correctness with relevant unit and end-to-end tests.
2. Match the final behavior against the original user requirements and disclose any deviations.
3. Trace and exercise affected downstream workflows and execution entry points, including default, explicit, and invalid selections where applicable.
4. Compare the decision and assumption log with the final diff, configuration, and observed behavior. Resolve discrepancies and identify any pending confirmations.

Give commands, observed outcomes, and relevant paths or job IDs. Identify skipped or unavailable checks and their impact. Plans, prior reasoning, and expected behavior alone do not establish completion.

## Git Commit Policy

### Atomic Commits

- Automatically create a Git commit whenever a small, logically complete unit of work is finished, without waiting for explicit user approval.
- Do not postpone all commits until the entire task is completed.
- Each commit must represent a single coherent change and be independently understandable and reviewable.
- Separate unrelated changes into different commits.
- Before committing, review the staged diff and run relevant tests or validation checks.
- Do not commit incomplete implementations, temporary debugging code, obsolete experimental artifacts, or unrelated user changes.
- Do not amend, squash, or rewrite existing commits unless explicitly requested.
- Do not push commits to a remote repository unless explicitly requested.

### Commit Message Convention

All commit messages must follow the format:

`<type>(<optional-scope>): <description>`

Supported commit types:

- `feat`: Introduce new functionality.
- `fix`: Fix bugs or incorrect behavior.
- `perf`: Improve performance or resource efficiency.
- `refactor`: Restructure code without changing intended behavior.
- `test`: Add or modify tests.
- `docs`: Add or update documentation.
- `style`: Apply formatting changes without affecting behavior.
- `build`: Modify build systems or dependencies.
- `ci`: Modify CI/CD configurations or workflows.
- `chore`: Perform repository maintenance or housekeeping.
- `revert`: Revert a previous commit.

Commit messages must:

- Be written in English.
- Use the imperative mood.
- Be concise, specific, and descriptive.
- Avoid vague descriptions such as `update code`, `fix issues`, or `make improvements`.
- Include a commit body when the motivation, design decision, or behavioral change requires additional explanation.

### Commit Granularity

For multi-step tasks, commit incrementally after each independently meaningful change. Do not combine implementation, optimization, testing, documentation, and repository cleanup into a single commit when they can be separated logically.

At the end of each task, report the commits created, including their short commit hashes and commit messages, along with any uncommitted changes or outstanding validation issues.

## Development Workflow

1. **Confirm specifications and scope.** Read the approved component specifications, shared interfaces, existing implementation, and tests. Identify the affected requirements and state the planned changes, files, and checks before editing. Obtain approval for scope expansion, including changes to shared contracts, dependencies, or repository configuration.
2. **Write unit and end-to-end tests before implementation.** Follow the [Testing](#testing) requirements for coverage, input selection, and expected results.
3. **Validate and freeze the test baseline.** Verify the test baseline against the approved specifications before implementation and follow the test change rules below.
4. **Implement against the fixed baseline.** Follow the approved design and iterate on the implementation until all tests pass. Preserve behavior outside the approved scope. Use descriptive names, type annotations on public interfaces, and comments that explain invariants or research-specific decisions.
5. **Refactor and rerun the tests.** Simplify syntax and remove redundant checks while preserving observable behavior and public interfaces. Rerun the suite after refactoring.
6. **Review in a fresh agent session.** Have the reviewer use the approved specifications, tests, and implementation diff to check behavior, coverage, and design compliance. Address findings within the approved scope and rerun the affected checks.
7. **Obtain final human review before merging.** Report the requirements covered, actual test results, skipped or unavailable checks, and unresolved findings. Route specification changes through human review and keep the approved Notion and repository versions synchronized with the code.

## Testing

Write both unit tests and end-to-end (E2E) tests for the affected behavior before implementation. Map each test to the component, requirement ID, and acceptance criterion in the approved specification under `specs/`. Derive expected results and failure conditions from those criteria.

- **Unit tests** exercise a component's public behavior in isolation. Check the relevant inputs, outputs, errors, and invariants. For a mutation, check the exact transformation set, execution order, logical value preservation, representation difference, original inputs, and required alias relationships.
- **E2E tests** exercise an affected workflow through its public entry point. For a complete Mirage case, verify program and input validation, the observed mutation, and the Oracle's comparison result. Include failure outcomes required by the specification and verify saved records or replay when they are part of the acceptance criteria.
- **Input space partitioning** starts with the dimensions and constraints in the requirements. Identify valid and invalid equivalence classes by expected behavior and select representative inputs from each relevant class. Add edge cases at boundaries and exceptional conditions. For tensors, use relevant dimensions such as shape, dtype, device, layout, and aliasing, and cover combinations when the requirements depend on their interaction.
- **Baseline review** checks the selected cases, expected results, and assertions against the acceptance criteria. Run the new tests before implementation and verify that any expected failures come from missing behavior.
- **Changes to existing tests** are permitted when a test contradicts approved expectations or conflicts with approved new behavior. Document the justification and verify the changes against the approved specifications. Otherwise, extend coverage by adding tests. Apply this rule to removals and to changes in assertions, fixtures, tolerances, and configuration that affect existing test behavior.
- **Execution and reporting** use the repository's configured test tools. Run the unit and E2E suites after implementation and again after refactoring. Report the commands, actual outcomes, and any checks skipped or blocked by an unavailable GPU, framework, or LLM endpoint.

## Research Correctness

- Generated programs expose `build` to construct the target API's inputs and `probe` to call the target API. Validate the inputs and use execution evidence to establish reachability, including the relevant backward path when required. Run generated code in an isolated environment with resource limits and without access to credentials or unrelated files.
- Check the actual representation at the API boundary. Verify logical values, the primary tensor's representation difference, and the original group's state and alias relationships. Record the ordered path, concrete parameters and each attempt. Derive construction and forward coverage from their own execution evidence without joining steps across retries.
- Prefer a contiguous reference input when applicable. Apply the selected metamorphic relation or numerical oracle only when its preconditions, input relation where applicable, and observation requirements hold. Compare corresponding forward and backward observations with the specified tolerances and nondeterminism policy.
- Record invalid or unsupported cases, expected exceptions, crashes, inapplicable comparisons, and suspected correctness failures with their evidence. Reproduce and verify an unexplained discrepancy before reporting a confirmed framework defect.
- Save the program, inputs or reconstruction data, ordered transformations, observed representation states, relevant RNG state and execution settings, framework version, device, dtype, observations, and oracle result as needed for replay. Replay uses saved experiment material without another LLM call. Base coverage and verdicts on recorded evidence.

## Repository and Validation

- Mirage uses a Python `src` layout. Read [`pyproject.toml`](pyproject.toml) and [`.python-version`](.python-version) for the environment. The configured CLI resolves `mirage:main` through `src/mirage/__init__.py`.
- Keep generated experiment outputs and credentials out of source changes.
