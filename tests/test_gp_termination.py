import pytest
from types import SimpleNamespace

from coevop.backends.dreamplace import parse_dreamplace_log
from coevop.backends.gp_termination import placement_completion
from coevop.eval.tier2_dreamplace import _result_from_run


@pytest.mark.parametrize("reason,ok", [
    ("converged", True), ("regions_done", True), ("rollback", True),
    ("divergence_guard", False), ("cap", False), ("unknown", False),
])
def test_short_stage_exit(tmp_path, reason, ok):
    path = tmp_path / "dreamplace.log"
    path.write_text("COEVOP_GP_STAGE stage=1/2 outer=1000/1000 reason=cap\n"
                    f"COEVOP_GP_STAGE stage=2/2 outer=115/1000 reason={reason}\n")
    assert placement_completion(parse_dreamplace_log(path), 1000, 1115)[0] == ok


def test_complete_short_mixed_size():
    rows = [[1, 2, 110, 1000, "converged"], [2, 2, 130, 1000, "converged"]]
    assert placement_completion({"gp_stage_exits": rows}, 1000, 240) == (True, "normal_early_stop")
    assert not placement_completion({"gp_stage_exits": rows[:1]}, 1000, 110)[0]
    assert not placement_completion({}, 1000, 240)[0]


@pytest.mark.parametrize("code,with_def,stage", [
    (0, True, None), (-9, True, "timeout"), (1, True, "placement_iter"),
    (0, False, "output_artifact"),
])
def test_early_completion_does_not_override_failure(tmp_path, code, with_def, stage):
    if with_def:
        (tmp_path / "results").mkdir()
        (tmp_path / "results/placed.def").touch()
    run = SimpleNamespace(returncode=code, config_path=None, log_path=None,
                          metrics={"last": {"hpwl": 42, "overflow": 0.09},
                                   "global_place_iterations_completed": 120,
                                   "gp_stage_exits": [[1, 1, 120, 1000, "converged"]]})
    result = _result_from_run(design="test", objective_id="default", seed=1000,
                              run_dir=tmp_path, run=run, runtime_seconds=0,
                              tool_versions={}, require_def_output=True, requested_iterations=1000)
    assert result.failure_stage == stage
    assert result.status == ("success" if stage is None else "failed")


LG = "[INFO   ] legalization takes 1.234 seconds\n"
DP = "[INFO   ] detailed placement takes 5.678 seconds\n"
MACRO_LG = "[INFO   ] Macro legalization takes 2.37 ms\n"


@pytest.mark.parametrize("log,def_text,stage", [
    (LG + DP, "DESIGN x ;\n", None),
    ("", "DESIGN x ;\n", "recovery_unverified"),        # flags alone are not evidence
    (MACRO_LG + DP, "DESIGN x ;\n", "recovery_unverified"),  # macro LG is not full LG
    (LG, "DESIGN x ;\n", "recovery_unverified"),
    (LG + DP, "", "recovery_unverified"),                # empty DEF
])
def test_recovery_needs_final_stage(tmp_path, log, def_text, stage):
    (tmp_path / "results").mkdir()
    (tmp_path / "results/placed.def").write_text(def_text)
    (tmp_path / "dreamplace.log").write_text(log)
    run = SimpleNamespace(returncode=0, config_path=None, log_path=str(tmp_path / "dreamplace.log"),
                          metrics={"last": {"hpwl": 42, "overflow": 0.09},
                                   "global_place_iterations_completed": 700,
                                   "gp_stage_exits": [[1, 2, 400, 1000, "converged"],
                                                      [2, 2, 300, 1000, "rollback"]]})
    result = _result_from_run(design="test", objective_id="default", seed=1000,
                              run_dir=tmp_path, run=run, runtime_seconds=0,
                              tool_versions={}, require_def_output=True, requested_iterations=1000)
    assert result.metrics["gp_completion_reason"] == "completed_with_recovery"
    assert result.failure_stage == stage
