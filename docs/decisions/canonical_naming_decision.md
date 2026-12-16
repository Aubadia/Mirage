# Canonical naming

## User request

Integrate the approved naming guidance into the existing One canonical implementation section of AGENTS.md without duplicating rules.

## Inherited decisions

AGENTS.md already requires consolidation, caller verification, selectable baselines and ablations, and preservation of history. Its Task decisions and completion section requires this record.

## Editorial choices

Extend the cleanup and verification bullets so that naming is checked during consolidation. Distinguish names used in active workflows from evidence references so that readers can understand the implementation without losing traceability. This change applies to agent instructions only. Historical files and runtime behavior remain unchanged.

## Verification

- `git diff --check` passed. A Python comparison with `git show HEAD:AGENTS.md` confirmed unchanged headings and unchanged text outside the requested section.
- Reviewed `git diff -- AGENTS.md` against the request and this log. The section covers canonical names, communication, baseline selection and historical references. No pending decisions or deviations.
- `git status --short` showed the instructions, this log and the pre-existing untracked milestone decision log. No runtime entry points, configuration or selection behavior changed, so unit and end-to-end tests do not apply.
