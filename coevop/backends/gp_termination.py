"""Interpret outer GP stage exits; inner-loop exits and warnings are not convergence.

Recovery protocol (docs/placement_recovery_protocol.md): DREAMPlace's own
rollback restores a density-overflow-selected snapshot and stops the stage.
A rollback exit is recorded as ``completed_with_recovery``. It is neither a
convergence certificate nor a failure by itself; the caller must verify the
final handoff before the placement may enter a quality comparison.
"""
from __future__ import annotations

import re


STAGE_EXIT = re.compile(
    r"COEVOP_GP_STAGE stage=(\d+)/(\d+) outer=(\d+)/(\d+) reason=([a-z_]+)"
)
RECOVERED = "completed_with_recovery"
_CLEAN_EXITS = {"converged", "regions_done", "cap"}


def placement_completion(metrics: dict, requested: int, completed: int, *, require_stage_exits: bool = False) -> tuple[bool, str]:
    stages = metrics.get("gp_stage_exits", [])
    if not stages:
        if require_stage_exits:
            return False, "missing_stage_observer"
        ok = requested <= 0 or completed >= requested
        return ok, "legacy_count_only" if ok else "unverified_short_run"
    total = len(stages)
    recovered = False
    for i, (index, count, outer, cap, reason) in enumerate(stages, start=1):
        if (index != i or count != total or not 0 < outer <= cap
                or (requested > 0 and cap != requested)):
            return False, "incomplete_stage_record"
        if reason == "divergence_guard":
            return False, reason
        if reason == "rollback":
            recovered = True
            continue
        if reason not in _CLEAN_EXITS or (reason == "cap" and outer != cap):
            return False, "invalid_stage_exit"
    if completed <= 0:
        return False, "missing_iterations"
    if recovered:
        return True, RECOVERED
    return True, "normal_early_stop" if any(s[2] < s[3] for s in stages) else "cap_reached"
