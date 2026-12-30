# Mirage Architecture

Mirage asks whether a target API behaves consistently when its inputs keep their logical values but change their tensor representation. The four figures follow one case from test generation to the calls inside the mutation engine.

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

The Program Generator verifies that `probe` reaches the API with the inputs from `build`. It saves the program and inputs. The engine selects one **primary tensor** at a time. Below, `A` and `B` denote that tensor before and after mutation. At the program boundary each stands for the complete input collection, including any views that must change together.

For example, in `torch.matmul(A, W)`, let `A` have shape `(2, 3)` and let `W` be an independent compatible matrix. The engine can supply `B` with the same entries and stride `(1, 2)` in place of `A` with stride `(3, 1)`. The Oracle uses the same program and the same `W` in both runs. A new representation qualifies for testing. The Oracle reports a pass when the required observations agree, a suspect for an unexplained discrepancy, or an inapplicable comparison or execution error with evidence. A suspect needs reproduction before anyone can claim a framework defect.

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

The engine drives this loop. It groups named input positions by storage and coalesces repeated references to the same object. A fresh explorer and tracker serve each original case, device and distinct primary. Other members of its group participate in validation and replay. Unrelated groups retain their original semantics. Preflight exclusions are recorded before path selection.

The Explorer defaults to maximum length 3, and the [NablaFuzz experiment](nabla_fuzz.md#search-configurations) uses 5, the common upper bound. Default budgets allow 256 paths per primary and 32 backward choices per path. Each issued path costs one path slot. A path can produce several keys from the same class. Each **new key** retains a group for API eligibility checks. The number of **new classes** measures discovery. The strategy sees all observed classes together. A crash keeps prior validated groups and coverage but excludes that path from learning.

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

Each step of backward construction chooses parameters for a forward operation. An infeasible branch at any stage goes directly to the retry decision. The Registry resumes at the nearest remaining choice. An unexpected crash ends the path. Only reached steps appear in the trace.

To see why preparation matters, take the single-step path `TRANSPOSE(0, 1)`. Rows are separated by a slash. Storage lists show physical order.

| Stage | Logical rows | Shape | Stride | Storage |
| --- | --- | --- | --- | --- |
| Original A | `1 2 3 / 4 5 6` | `(2, 3)` | `(3, 1)` | `1 2 3 4 5 6` |
| Preimage C | `1 4 / 2 5 / 3 6` | `(3, 2)` | `(1, 3)` | `1 2 3 4 5 6` |
| Prepared C′ | `1 4 / 2 5 / 3 6` | `(3, 2)` | `(2, 1)` | `1 4 2 5 3 6` |
| Result B | `1 2 3 / 4 5 6` | `(2, 3)` | `(1, 2)` | `1 4 2 5 3 6` |

The two transposes restore the logical rows. The contiguous copy between them changes the storage order. The Registry validates the final input group. The Oracle checks that the validated representation reaches the target call inside `probe`.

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

The Registry supplies each inspected final state in `ExecutionResult.candidates`. The engine and tracker reuse it. The explorer never runs transformations. Its strategy has read-only access to the tracker. When `next_path()` returns `None`, the engine stops without reporting another path.

## Shared Contracts

Put shared declarations and pure representation functions in a common module that imports none of the engine components. Each specification below owns the semantics of its contracts. Explorer and Coverage can then use the same types without a circular import.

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

1. In the [NablaFuzz experiment](nabla_fuzz.md#fr-2--generation-and-native-execution), source generation and input materialization fill the role of `build` and the original target invocation fills the role of `probe`. The Adapter checks that each eligible group reaches that call intact [after native input copying](nabla_fuzz.md#fr-4--preserve-the-representation-through-input-copying).
2. For each same-device comparison prefer a compatible contiguous reference, otherwise use a qualified original with a different key and record the fallback. Match logical inputs, alias relations, program, RNG and execution settings within each pair. Skip comparisons with unverified preconditions.
3. Preserve NablaFuzz's native gradient settings. Rebuild independent variables on gradient-free storage, preserving views and sibling aliases. Repeated occurrences of one object share one variable. Reuse observed outputs and first derivatives within each mode without scheduling extra gradient executions. Keep value and derivative verdicts separate. The [Oracle policy](oracle.md#fr-2--pair-selection-and-execution) defines numerical comparison and skips. Registry validation always uses exact logical equality.
4. Save the program, corpus identity, original inputs and slots, ordered path and selected attempt, parameters, source or reconstruction data, group descriptors, observed states, settings, seeds, framework and device versions, dtype, [observation or replay data](parallel_execution.md#fr-4--retain-compact-results-and-reproducible-exceptions) and verdicts. Replay the selected group directly without an LLM, strategy sampling or parameter search. Recheck values, states and aliases. Keep replay separate from search counts.

**Acceptance example.** For floating inputs with gradients enabled and a unit upstream gradient, take `x = [1., 2., 3., 4.]` and `y` sharing the slice `x[1:3]`. Then the probe `x.sum() + y.sum()` has input gradients `[1, 1, 1, 1]` and `[1, 1]` for independent API variables sharing storage. Differentiating through the creation of `y` would count its contribution again in `x`. For `probe(x, x)` using the same sum expression, the one variable receives twos. A replay must reproduce the corresponding identity pattern and observations.
