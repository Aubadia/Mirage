# Mirage Architecture

Mirage tests whether changing a tensor's representation while preserving logical values changes API behavior.

## 1. From a target API to a verdict

**Input** — A target API and evidence about how to invoke it.

**Output** — A verdict and the evidence needed to replay each comparison.

```mermaid
flowchart TD
    api["Target API"] --> gen["1. Program Generator<br/>Validate a test case"]
    gen --> prog["Program P<br/>build and probe"]
    gen --> orig["Original inputs A"]
    orig --> mut["2. Representation Mutation Engine<br/>Keep new representations"]
    mut --> variants["Validated inputs B1, B2, ..."]
    prog --> oracle["3. Oracle<br/>Compare reference and variant"]
    orig -->|"Prepare reference"| oracle
    variants --> oracle
    oracle --> pass["Pass"]
    oracle --> suspect["Suspect"]
    oracle --> other["Inapplicable or error"]
    classDef component fill:#e7f0ff,stroke:#285994,color:#102f50
    class gen,mut,oracle component
```

The Program Generator verifies that `probe` reaches the API using inputs from `build`, then saves both program and inputs. The engine mutates one **primary tensor** at a time. `A` and `B` denote the primary before and after mutation, or the full input groups at the program boundary, including related views.

For `torch.matmul(A, W)`, replace `A` of shape `(2, 3)` and stride `(3, 1)` with equal-valued `B` of stride `(1, 2)`. Keep the program and independent compatible matrix `W` fixed. The Oracle passes matching observations, flags unexplained differences as suspects and records evidence for errors or inapplicable comparisons. Reproduce suspects before claiming a defect.

## 2. Exploring one primary tensor

**Input** — The original input group, the selected primary, allowed transformations, strategy, seed and budgets.

**Output** — Retained input groups, execution records and a coverage report for this primary.

```mermaid
flowchart TD
    start["State Model<br/>Inspect inputs and aliases"]
    init["Path Explorer<br/>Register original key and class"]
    more{"Budget left and<br/>unseen paths?"}
    choose["Path Explorer<br/>Choose one ordered path"]
    run["Transformation Registry<br/>Search all branches within budget"]
    record["Coverage and Deduplication<br/>Record path once, classify each candidate"]
    learn["Path Explorer<br/>Learn one class set on normal completion"]
    save["Engine<br/>Keep every new key and its group"]
    done["Return groups, replay records and report"]

    start --> init --> more
    more -->|Yes| choose --> run
    run -->|"One result, zero or more groups"| record --> learn --> save
    save --> more
    more -->|No| done
    classDef explorer fill:#e7f0ff,stroke:#285994,color:#102f50
    classDef registry fill:#fff1d6,stroke:#a96814,color:#522e04
    classDef coverage fill:#dff6ea,stroke:#267554,color:#0e4932
    classDef state fill:#f1e8ff,stroke:#7653ae,color:#442568
    class init,choose,learn explorer
    class run registry
    class record coverage
    class start state
```

Group slots by storage and coalesce repeated objects. Use a fresh explorer and tracker per case, device and primary. Validate and replay the whole group, preserving unrelated inputs. Record exclusions before search.

The Explorer defaults to a maximum length of 3. [NablaFuzz](nabla_fuzz.md#search-configurations) sets the upper bound of 5. Default budgets are 256 paths per primary and 32 backward choices per path. Charge each issued path once. Retain each **new key** for eligibility checks, even within a known class. Count **new classes** for discovery and report all observed classes together to the strategy. A crash preserves validated groups and coverage but excludes the path from learning.

## 3. How one path preserves values

**Input** — A primary `A`, its references and a forward path, here `NARROW → TRANSPOSE`.

**Output** — One `ExecutionResult` with the ordered validated groups, concrete parameters, traces and termination reason.

```mermaid
flowchart TD
    a["A · Original values"] --> back
    back["1. Construct preimage C<br/>TRANSPOSE then NARROW"]
    prep["2. Prepare source<br/>C′ = C.contiguous()"]
    fwd["3. Execute forward<br/>NARROW then TRANSPOSE"]
    check["4. Rebuild views<br/>Inspect and validate B"]
    save["Save this group and its parameters"]
    retry{"More choices<br/>within budget?"}
    done["Return all validated groups<br/>and execution evidence"]

    back -->|Complete| prep --> fwd --> check
    back -->|Infeasible| retry
    check -->|Valid| save --> retry
    check -->|Rejected| retry
    retry -->|Yes, backtrack| back
    retry -->|No| done
    classDef backward fill:#e7f0ff,stroke:#285994,color:#102f50
    classDef forward fill:#dff6ea,stroke:#267554,color:#0e4932
    class back backward
    class fwd,save forward
```

Backward construction selects forward parameters. On infeasibility the Registry retries the nearest remaining choice. A crash ends the path. Trace only reached steps.

For `TRANSPOSE(0, 1)`, slashes separate logical rows. Storage shows physical order.

| Stage | Logical rows | Shape | Stride | Storage |
| --- | --- | --- | --- | --- |
| Original A | `1 2 3 / 4 5 6` | `(2, 3)` | `(3, 1)` | `1 2 3 4 5 6` |
| Preimage C | `1 4 / 2 5 / 3 6` | `(3, 2)` | `(1, 3)` | `1 2 3 4 5 6` |
| Prepared C′ | `1 4 / 2 5 / 3 6` | `(3, 2)` | `(2, 1)` | `1 4 2 5 3 6` |
| Result B | `1 2 3 / 4 5 6` | `(2, 3)` | `(1, 2)` | `1 4 2 5 3 6` |

Two transposes restore the rows while the intervening contiguous copy changes storage order. The Registry validates the group. The Oracle verifies its representation at the target inside `probe`.

## 4. Who calls whom

**Input** — One eligible group and the primary's search configuration.

**Output** — One report per issued path and one retention decision per validated candidate.

```mermaid
sequenceDiagram
    participant M as Engine
    participant E as Explorer
    participant R as Registry
    participant S as State Model
    participant C as Coverage
    M->>S: Inspect original group
    S-->>M: Original states and relationships
    M->>E: Initialize for primary A
    E->>C: register_original(state)
    loop While budget and paths remain
        M->>E: next_path()
        E->>C: Read unseen counts and coverage
        C-->>E: Search evidence
        E-->>M: Ordered path
        M->>R: execute_path(A, path, references=refs, parameter_budget=P)
        loop Until exhaustion or interruption
            R->>R: Try next branch in DFS order
            opt Candidate group reconstructed
                R->>S: Inspect candidate group
                S-->>R: States and relationships
                R->>R: Validate values, aliases and key
            end
        end
        R-->>M: ExecutionResult with all candidates
        M->>E: report(result)
        E->>C: Read seen classes, then record_path(result)
        C-->>E: Key and class decisions in attempt order
        E->>E: strategy.observe once, skip learning if interrupted
        E-->>M: All new-key groups
    end
```

The engine and tracker reuse the Registry's final states in `ExecutionResult.candidates`. The Explorer never runs transformations. Its strategy can only read the tracker. When `next_path()` returns `None`, stop without another report.

## Shared Contracts

Keep shared declarations and pure representation functions in a module that imports no engine components. Each linked specification defines its contracts.

| Contract | Defined by | Consumers and purpose |
| --- | --- | --- |
| `RepresentationState`, `TensorRelationship` | [State Model FR-1](tensor_representation_state_model.md#fr-1--representation-state-inspection) | Registry validates states. Explorer derives context. Coverage fingerprints states. |
| `TransformationType`, `PathSpec`, `Path` | [State Model FR-2 and FR-3](tensor_representation_state_model.md#fr-2--transformation-vocabulary) | Explorer chooses a set and ordering. Registry and Coverage use the same forward indices. |
| `PathParams`, `ExecutionPhase`, `StepRecord`, `AttemptRecord`, `FailureInfo`, `Termination`, `ValidatedCandidate`, `ExecutionResult` | [Registry FR-1](transformation_registry.md#fr-1--execute-path) | Engine saves groups and replay evidence. Explorer and Coverage consume the result. |
| `representation_key`, `representation_class`, `RepresentationRecord` | [Coverage FR-2](coverage_and_deduplication.md#fr-2--representation-deduplication) | Pure key calculation shared with Registry. The tracker owns per-primary novelty. |
| `CoverageRequirement`, `PhaseCoverage`, `PathStatistics`, `CoverageReport` | [Coverage FR-3](coverage_and_deduplication.md#fr-3--coverage-report) | Explorer reads forward requirements. Engine exports both phases. |
| `CoverageView`, `TargetContext`, `TargetProposal`, `GuidanceDecision`, `Observation` | [Path Explorer FR-1](path_explorer.md#fr-1--generate-target) | Strategies propose paths and learn from committed results. |
| `ObservationError` | [Path Explorer FR-3](path_explorer.md#fr-3--report-result) | The engine recovers retained groups if strategy feedback fails after commit. |
| `TensorPath`, `MutationConfig`, `MutationResult` | [Engine FR-1](representation_mutation_engine.md#fr-1--mutation-interface) | Adapter passes all slots and one primary. Engine returns groups, replay records and search evidence. |
| `TestCase`, `MutationCase`, `TestResult` | [NablaFuzz FR-3](nabla_fuzz.md#fr-3--adapter-interface) | Adapter binds a frozen source to one group and records native and representation results. |
| `DeviceExecutionResult`, `ComparisonRequest`, `RepresentationResult` | [Oracle FR-1](oracle.md#fr-1--comparison-interface) | Adapter supplies eligible observations from the same device and differentiation mode. Oracle compares snapshots. |

## Oracle boundary and replay

1. [NablaFuzz](nabla_fuzz.md#fr-2--generation-and-native-execution) maps source generation and input materialization to `build` and the target call to `probe`. The Adapter verifies each eligible group at that call [after copying](nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying).
2. Match device, program, logical inputs, aliases, random state and settings. Prefer a compatible contiguous reference. Record any fallback to a qualified original with a different key. Skip unverified pairs.
3. Preserve native gradient settings. Rebuild independent variables on gradient-free storage, retaining views and aliases. Repeated objects share one variable. The [Oracle](oracle.md#fr-2--pair-selection-and-execution) compares captured outputs and first derivatives separately within each mode without extra gradient runs. Registry validation requires exact logical equality.
4. Save the program, corpus ID, inputs, slots, path, attempt, parameters, source or reconstruction data, group descriptors, states, settings, seeds, framework and device versions, dtype, [observations or replay data](parallel_execution.md#fr-4--retain-compact-results-and-reproducible-exceptions) and verdicts. Replay directly without an LLM, strategy sampling or parameter search. Recheck values, states and aliases outside search counts.

**Acceptance example.** With gradients enabled, let `x = [1., 2., 3., 4.]` and `y` share the slice `x[1:3]`. For independent API variables and unit upstream gradient, `x.sum() + y.sum()` gives gradients `[1, 1, 1, 1]` and `[1, 1]`. Differentiating through the slice would double-count its contribution to `x`. In `probe(x, x)` one variable receives twos. Replay must reproduce both identity and observations.
