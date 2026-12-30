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
