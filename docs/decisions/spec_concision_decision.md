# Shorten the NablaFuzz specifications

- **Request.** Remove redundant wording from the existing specifications.
  The proposed two-stage workflow stays out of this edit.
- **Inherited constraints.** Keep the [baseline decisions](nablafuzz_baseline_spec_decision.md)
  and the user's earlier limits on unrelated specifications. At `07eb1bb1`,
  `wc -w specs/*.md` counted 22,190 words across nine files.
- **Editorial choice.** Focus on the four drafts. Keep definitions near first
  use and link to the component that owns each repeated rule. Keep examples
  that test distinct outcomes, requirement IDs, public interfaces and commands.
  No change to code, experiment settings, evidence or approved behavior.

## Review and checks

- The four edited files went from 9,603 to 7,120 words. The five other
  specifications are unchanged. Independent review caught omissions in
  second-order eligibility, repeated draws, adapter checks, filter isolation
  and snapshot validation. Restored those details and upstream comparison.
- Against `07eb1bb1`, all headings, fenced blocks and acceptance row IDs
  match. A local scan checked 96 links and parsed three Python interfaces.
  The unchanged shell example passed `bash -n`, simulated success and failure,
  and a partition check for 40,000 API and CPU counts.
- `git diff --check` and `python3 scripts/repository_checks.py staged` passed.
  The [temporary uv test command](nablafuzz_baseline_spec_decision.md#verification)
  passed all 11 existing tests before and after review. These cover the
  installed entry point and repository rules. No experiment ran and no
  artifact needed removal.
