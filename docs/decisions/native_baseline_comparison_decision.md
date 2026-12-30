# Pair each baseline in its native environment

- **Request.** Compare each baseline with and without Mirage on its own
  framework version. This supersedes the [two-build comparison](nablafuzz_baseline_spec_decision.md)
  and its compatibility work.
- **Inherited settings.** NablaFuzz [pins PyTorch 1.11.0](../../baseline/NablaFuzz/requirements.txt).
  Keep CPU execution, native generation and checks, paired budgets, repetitions
  and controlled comparisons.
- **Scope.** Change only [NablaFuzz](../../specs/nabla_fuzz.md) FR-1, the
  FR-6 comparison and their acceptance criteria. Keep the adapter fidelity
  check so instrumentation cannot explain an observed gain. The development
  environment stays separate. Running Mirage with the upstream dependencies
  still needs validation before experiments.

## Verification

- Independent review and a comparison with `90962cf1` confirmed the
  upstream pin, both configurations, unchanged budgets and no remaining
  upgrade references in the nine specs. All 95 local links resolved.
- `git diff --check` and `python3 scripts/repository_checks.py staged`
  passed. The [temporary uv command](nablafuzz_baseline_spec_decision.md#verification)
  passed all 11 existing entry point and repository tests. No baseline
  experiment ran. Source, dependencies, historical evidence and artifacts
  are unchanged.
