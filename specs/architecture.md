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
    run["Transformation Registry<br/>Build and validate B"]
    record["Coverage and Deduplication<br/>Record attempts and state"]
    learn["Path Explorer<br/>Update strategy once"]
    keep{"Successful result<br/>with a new key?"}
    save["Engine<br/>Keep group and replay data"]
    done["Return groups and coverage report"]

    start --> init --> more
    more -->|Yes| choose --> run
    run -->|"One ExecutionResult"| record --> learn --> keep
    keep -->|Yes| save --> more
    keep -->|No| more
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

The engine drives this loop. It groups named input positions by storage and coalesces repeated references to the same object. Each distinct primary gets its own explorer and tracker. Other members of its group participate in validation and replay. Unrelated groups retain their original semantics. Preflight exclusions are recorded before path selection.

The default experiment permits 256 paths per primary and 32 backward parameter branches per path. The explorer defaults to length 3 and supports lengths through 5. A failed path spends one path slot. A successful path can return a key already found by another path. The tracker still records that execution. A new **key** decides retention, while the number of new **classes** measures the strategy's objective.

## 3. How one path preserves values

**Input** — A primary `A`, its references and a forward path, here `NARROW → TRANSPOSE`.

**Output** — The first valid group and concrete parameters, or structured failure evidence.

```mermaid
flowchart TD
    a["A • original values"]
    back["1. Backward construction<br/>TRANSPOSE then NARROW"]
    prep["2. Source preparation<br/>C′ = C.contiguous()"]
    fwd["3. Forward execution<br/>NARROW then TRANSPOSE"]
    check["4. Rebuild related views<br/>Inspect and validate B"]
    valid{"Valid result?"}
    retry{"Another branch<br/>within budget?"}
    ok["Return B, its state and the trace"]
    fail["Return failure and the trace"]
    a --> back --> prep --> fwd --> check --> valid
    valid -->|Yes| ok
    valid -->|No| retry
    retry -->|Yes| back
    retry -->|No| fail
    classDef backward fill:#e7f0ff,stroke:#285994,color:#102f50
    classDef forward fill:#dff6ea,stroke:#267554,color:#0e4932
    class back backward
    class fwd forward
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

**Output** — One report per issued path and one retention decision per report.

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
    E->>C: Register A
    loop While budget and paths remain
        M->>E: next_path()
        E->>C: Read unseen counts and coverage
        C-->>E: Search evidence
        E-->>M: Ordered path
        M->>R: execute_path(A, path, references=refs)
        loop Until valid or search ends
            R->>R: Construct and run candidate
            opt Candidate group reconstructed
                R->>S: Inspect candidate group
                S-->>R: States and relationships
                R->>R: Validate values, aliases and key
            end
        end
        R-->>M: ExecutionResult
        M->>E: report(result)
        E->>C: record_path(result)
        opt Successful path
            E->>C: add_representation(state, path)
            C-->>E: New key? New class?
        end
        E->>E: strategy.observe once
        E-->>M: Keep or discard
    end
```

The Registry supplies the inspected final state in `ExecutionResult`. The engine and tracker reuse that state. The explorer never runs transformations. Its strategy has read-only access to the tracker. When `next_path()` returns `None`, the engine stops without reporting another path.

## Shared Contracts

Put shared declarations and pure representation functions in a common module that imports none of the engine components. Each specification below owns the semantics of its contracts. Explorer and Coverage can then use the same types without a circular import.

| Contract | Defined by | Consumers and purpose |
| --- | --- | --- |
| `RepresentationState`, `TensorRelationship` | [State Model FR-1](tensor_representation_state_model.md#fr-1--representation-state-inspection) | Registry validates states. Explorer derives context. Coverage fingerprints states. |
| `TransformationType`, `PathSpec`, `Path` | [State Model FR-2 and FR-3](tensor_representation_state_model.md#fr-2--transformation-vocabulary) | Explorer chooses a set and ordering. Registry and Coverage use the same forward indices. |
| `PathParams`, `ExecutionPhase`, `StepRecord`, `AttemptRecord`, `FailureInfo`, `PathOutcome`, `ExecutionResult` | [Registry FR-1](transformation_registry.md#fr-1--execute-path) | Engine saves groups and replay evidence. Explorer and Coverage consume the result. |
| `representation_key`, `representation_class`, `RepresentationRecord` | [Coverage FR-2](coverage_and_deduplication.md#fr-2--representation-deduplication) | Pure key calculation shared with Registry. The tracker owns per-primary novelty. |
| `CoverageRequirement`, `PhaseCoverage`, `CoverageReport` | [Coverage FR-3](coverage_and_deduplication.md#fr-3--coverage-report) | Explorer reads forward requirements. Engine exports both phases. |
| `CoverageView`, `TargetContext`, `TargetProposal`, `Observation` | [Path Explorer FR-1](path_explorer.md#fr-1--generate-target) | Strategies propose paths and learn from committed results. |

## Oracle boundary and replay

1. Prepare independent reference and mutated runs from the saved inputs, using an equivalent contiguous reference where possible. Preserve the logical values, named argument structure, `requires_grad` flags and required alias relations. A reference that breaks a required view relation is inapplicable. Confirm that the final inputs reach the target API with the validated representations. Any intervening change invalidates the comparison.
2. Match program, upstream gradients, RNG state and execution settings. For backward cases, make each distinct differentiable input an independent autograd variable at the API boundary. Rebuild sibling views on shared, gradient-free storage before enabling gradients. Repeated occurrences of one object refer to one variable. Preserve view status when preparing a run. Mark cases requiring an incompatible construction graph or leaf status inapplicable.
3. Compare corresponding forward observations and vector-Jacobian products with respect to the API inputs using [`torch.autograd.grad`](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html). For differentiable inputs use `allow_unused=True` and `materialize_grads=False` to distinguish unused gradients from zero tensors. Apply the selected Oracle's numerical and nondeterminism policies. Mutation validation uses exact logical equality independently of these policies.
4. Save program, original group and slot identities, actual prepared source or reconstruction data, ordered path and parameters, group reconstruction descriptors, observed states, attempts, settings, seeds, framework version, device, dtype, observations and verdict. Replay reconstructs the group and runs the saved parameters directly without an LLM, strategy sampling or parameter search. Recheck values, states and aliases before interpreting a discrepancy. Keep replay separate from search counts.

**Acceptance example.** For floating inputs with gradients enabled, take `x = [1., 2., 3., 4.]` and `y` sharing the slice `x[1:3]`. Then the probe `x.sum() + y.sum()` has input gradients `[1, 1, 1, 1]` and `[1, 1]` for independent API variables sharing storage. Differentiating through the creation of `y` would count its contribution again in `x`. For `probe(x, x)` using the same sum expression, the one variable receives twos. A replay must reproduce the corresponding identity pattern and observations.
