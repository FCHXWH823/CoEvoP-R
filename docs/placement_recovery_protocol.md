# Placement recovery and replay policy

Protocol decision for new experiments. This is not a reclassification of historical
results or a statement that all of these checks already exist in the evaluator.

## Recovery is not convergence

Keep DREAMPlace's own divergence protection enabled with the same parameters for
every arm. A rollback marker means a recovery branch ran. It does not establish
convergence, a crash, or even that the state handed to legalization is precisely
the saved snapshot. In the Gate 0 implementation, the branch copies the saved
coordinates and then invokes a descent step before checking the outer-loop exit.
The saved iterate is selected by density overflow, not by timing or routed quality.

Use two separate decisions:

| Observation | Solver outcome | Eligible for final-placement quality comparison? |
| --- | --- | --- |
| Rollback marker alone (current synthetic G7/F18) | Recovery reported; not converged | No: output unverified |
| Recovery plus all required stage records, clean process exit, and verified final handoff | Completed with recovery; not converged | Yes, if the matched reference also qualifies |
| Divergence guard with no recovery, missing required stage, timeout, invalid handoff, or non-finite measurement | Failed or incomplete, with specific reason | No; keep artifacts and count the attempt |

For a verified final handoff, require the configured legalization and detailed
placement to finish, the emitted DEF to pass legality, fixed terminals to retain
their input coordinates, no hard-macro overlap, and finite metrics remeasured
from that DEF. Never pair a final DEF with a pre-recovery GP metric. Search-only
DEFs cannot satisfy this final-stage contract. A budget-cap exit is also not a
certificate of convergence.

Report assigned attempts, qualified outputs, recovery events, failures, and valid
pairs per arm/design/seed. Show the primary comparison on qualified pairs and a
sensitivity comparison excluding pairs where either arm recovered. A missing
baseline is not a win for the candidate. A recovered placement with a legal DEF
is not evidence of clean routing.

## Best-iterate override

**Off for the primary experiment.** This refers to an *additional* policy that
always chooses a previously saved iterate at stage end, not the built-in recovery
above. Do not choose between final and best iterates after examining routing.
Any future ablation must specify the snapshot criterion and measurement instant
beforehand and apply them identically to native and every candidate. Measure the
resulting legal DEF, not the selected iteration's historical log row.

## Evaluation identity and first validation

Preserve generation events independently of program identity. Use the parent
actually supplied by the runner, verified against the saved prompt, not the
model's declaration. A legacy objective ID alone is not a physical cache key:
include the executed score, state and net policies, and the named component
expressions read by those policies. Also match input design, placement stage,
backend configuration, stopping/recovery policy and seed. Keep legacy IDs for
provenance rather than rewriting them.

Before enabling measurement reuse, repeat the normal control and suspect
candidates under the new stopping protocol at the same seed in fresh processes.
Do not use the old zero-threshold result as one of those repeats. Separate
same-seed repeatability from between-seed sensitivity and from population ranks.
Keep unstable measurements as evidence but do not reuse or promote them while
unresolved. A failure rate and the number of independent measurements must remain
visible even when identical programs are proposed more than once.
