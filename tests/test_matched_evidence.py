import json
from pathlib import Path

import pytest

from coevop.backends.gp_termination import placement_completion
from coevop.eval.openevolve_tier2 import (
    _check_scoring_protocol, _routed_feedback_prompt_view, _rows_with_primary_baseline,
)
from coevop.eval.ranking import classify_result
from coevop.eval.tier2_dreamplace import load_panel


@pytest.mark.parametrize("panel_name", ["chipbench_controller_search", "chipbench_controller_final",
                                        "asap7_controller_final", "iccad2015_superblue_final_notiming"])
def test_scoring_panels_require_verified_stop(panel_name):
    panel = load_panel(Path(__file__).resolve().parents[1] / "configs/shared_panels" / (panel_name + ".toml"))
    assert panel.stop_overflow == 0.1 and panel.require_stage_exits
    assert placement_completion({}, 1000, 1700, require_stage_exits=True) == (False, "missing_stage_observer")


def test_failed_native_cannot_supply_or_preserve_deltas():
    rows = [dict(design="vga", seed=1000, hpwl=10, overflow=.05, objective_id="default", status="failed"),
            dict(design="vga", seed=1000, hpwl=8, overflow=.04, objective_id="child", status="success",
                 hpwl_delta_pct=-20, native_default_hpwl_delta_pct=-20)]
    _, child = _rows_with_primary_baseline(rows, primary_baseline="default")
    assert child["hpwl"] == 8 and child["hpwl_delta_pct"] is None
    assert child["native_default_hpwl_delta_pct"] is None
    assert classify_result(child) == "unpaired_reference"


def test_resume_does_not_overwrite_legacy_evidence(tmp_path):
    policy = {"panels": [{"stop_overflow": 0.1, "require_stage_exits": True}]}
    path = tmp_path / "scoring_iteration_policy.json"
    old = '{"panels":[{"stop_overflow":0}]}'
    path.write_text(old)
    with pytest.raises(ValueError, match="new run directory"):
        _check_scoring_protocol(tmp_path, policy)
    assert path.read_text() == old
    path.write_text(json.dumps(policy))
    _check_scoring_protocol(tmp_path, policy)


def test_failed_round_does_not_evict_measured_tradeoff():
    def record(iteration, program, row):
        return {"iteration": iteration, "pairing_version": 1, "baseline_objective_id": "default",
                "evidence": [{"program_id": program, "post_route_result_count": 1,
                              "post_route_success_count": int(row["status"] == "success"),
                              "per_design_routed_evidence": [{"design":"toy","seed":1000, **row}]}]}
    good = record(60, "A", dict(pair_status="matched", metrics_stage="final_route", status="success",
                                wns_gain_ns=2, tns_gain_ns=-1284, baseline_drc_count=0, drc_count=3))
    bad = record(140, "B", dict(pair_status="candidate_partial", status="partial",
                                failure_stage="timeout", metrics_stage="partial_grt"))
    view = _routed_feedback_prompt_view({"rounds":[good,bad]})
    last, = view["last_matched_by_design_seed"]
    failure, = view["last_failed_by_design_seed"]
    assert all(s in last for s in ["route_round=60", "program=A", "WNS=+2", "TNS=-1284", "zero reference"])
    assert all(s in failure for s in ["route_round=140", "program=B", "partial_grt", "timeout"])
