# Explain the NablaFuzz PyTorch implementation

## Request

Write a readable architecture diagram and high-level pseudocode in docs/pseudocode_and_architecture/NablaFuzz for PyTorch, including the database, experiments, storage, records, results and acceleration. Define unfamiliar terms before use.

## Scope and approach

AGENTS.md and CONTRIBUTING.md require a task log, scoped changes, validation and local commits. The subtree import log identifies upstream b65693b0. This is a reading guide to that snapshot. No Mirage component, baseline source, configuration or experiment is changed.

Use Traditional Chinese and linked Markdown pages so a reader can follow one example from the overview to data generation, comparisons and experiment outputs. Use diagrams in Markdown and trace actual entry points where help text or unused helpers suggest other behavior. Verify claims against source and bundled data without executing generated programs.

## Evidence and review

- README.md follows torch_test.py into torch_adtest.py and the separate torch-diff-filter.py. The guide uses a real torch.abs record and marks the numerical outcome as hypothetical. The bundled results lack raw runs, so the guide distinguishes attempts, logged events, filter outcomes and the authors' confirmed issue counts.
- Independent source review checked all four pages. Corrections include the first eligible output used for backward, normalized edit similarity, the exact STATUS merge and the boundary of the SKIP exception handler.
- Python struct inspection of dump/torch verified 1,094 target collections, 25,287 call records, four auxiliary collection counts and the three examples. Python csv found 60 distinct issue URLs with Count totaling 77. Python ast checks matched the example flags to all three parsers and the 37-column log layout to ResType. The guide describes default, explicit and rejected flags and traces output through filtering. bash -n passed for the examples.
- A local link and line-range check covered 82 links. Mermaid parsed all three flowcharts using the local VS Code bundle and a temporary jsdom installation outside the repository. These are syntax checks, not browser layout tests. git diff --cached --check and python3 scripts/repository_checks.py staged passed. The change is confined to the guide and this log.
- No executable changes, data cleanup or new experiments. Mirage unit and E2E tests, MongoDB restoration and PyTorch experiments were not run. No measured speedup or runtime reproduction is claimed. No open decisions.
