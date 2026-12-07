# DREAMPlace Integration

CoEvoP&R keeps DREAMPlace as an external dependency. The integration patch binds a validated `typed_policy_v1` objective to the placement runtime and records the resulting optimization trajectory.

Apply the integration through the artifact command.

```bash
python3 -m coevop.cli dreamplace-status
python3 -m coevop.cli dreamplace-apply-patch
python3 -m coevop.cli dreamplace-status
```

The final status must report `placeobj_patch_applied: true`.

## Base commit and order

The patches are generated against DREAMPlace commit `644c547e75819ee05640c3f88114f66f9b0f88da`, the upstream `master` branch of 19 February 2026, with its submodules checked out. Each patch is the diff from the state left by the patch before it, so the series applies only in the following order.

```text
modern_toolchain_compat.patch
custom_objective_placeobj.patch
timing_name_normalization.patch
timing_pin_alias_enhancement.patch
timing_node_names_interface.patch
timing_driver_root.patch
timing_driver_pin_order.patch
timing_high_degree_guard.patch
timing_net_weighting_robustness.patch
numpy2_compat.patch
```

`dreamplace-apply-source-patches` applies this series to a source checkout before the build. It verifies the commit and the files first, skips patches that are already present, and reverses its own changes if a patch fails.

## Runtime boundary

`custom_objective_placeobj.patch` adds the following capabilities.

- Raw differentiable wirelength, density, routing, and pin-pressure terms
- Typed density, smoothing, routing, and pin schedules
- Density-state coupling to the objective and placer preconditioner
- Bounded smoothing control around the DREAMPlace base gamma
- Optional per-net weighting from timing criticality, span, and fanout
- Finite-value and gradient checks
- Named component, state, coefficient, HPWL, overflow, and gradient traces

Native DREAMPlace remains the matched reference when no objective program is supplied. The `dreamplace_controller_native_identity` preset verifies the typed objective execution path.

## Timing support

The timing patches adapt the bundled OpenTimer interface to flattened ChiPBench collateral and robust per-net updates.

```text
timing_name_normalization.patch
timing_pin_alias_enhancement.patch
timing_node_names_interface.patch
timing_driver_root.patch
timing_driver_pin_order.patch
timing_high_degree_guard.patch
timing_net_weighting_robustness.patch
```

The platform prepares run-local Verilog and SDC files and records every normalization in the timing run directory. Timing evidence is admitted only when WNS and TNS are finite and the configured net-coverage threshold is satisfied.

## Compatibility patches

For official scoring panels with `require_stage_exits = true`, apply the required logging-only
`gp_stage_termination.patch` after the controller patches in a private
DREAMPlace tree (`patch -p1 < /path/to/gp_stage_termination.patch`, from
the parent of `dreamplace/NonLinearPlace.py`). No C++ rebuild is needed.
The evaluator checks the exit of **every outer GP stage**. A normal early
exit is valid even below the configured cap; rollback/divergence is
reported separately and is not counted as convergence. A cap exit is
budget completion, not proof of convergence. For uninstrumented legacy
logs the previous count-based check remains; short logs are not guessed
to be successful. Official panels instead reject uninstrumented runs regardless
of iteration count. Use a fresh experiment directory after changing stopping
policy; do not resume old zero-threshold evaluations into a new archive.
Process failures and missing required DEFs still fail.

`numpy2_compat.patch` supports NumPy 2.x installations. `modern_toolchain_compat.patch` lets the source build with CUDA 12 and current PyTorch headers, and it keeps the OpenTimer unit-test programs out of the default build. Support for newer GPU architectures and for movable macro blocks is already part of the base commit.
