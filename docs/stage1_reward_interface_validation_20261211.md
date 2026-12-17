# Stage-1 reward and RL-interface validation (2026-12-11)

## Reward changes

Only reward shaping and metric reporting changed. PID gains/limits, action
bounds, visual observations, the 900-step horizon (27 simulated seconds),
initial perturbations, speed envelopes and success criteria are unchanged.

The narrow Gaussian speed score was replaced by

```
r_speed = 0.5 * (2 * g * v * v_ref - v²) / max(v_ref, 0.10)²
```

Here `v` is closing speed toward the instantaneous goal, `v_ref` is the existing
distance-based reference and `g` is the existing attitude/lateral-speed gate.
For `g=1`, far-field scores at speeds 0, .15, .25, .35, .58 m/s are approximately
0, .225, .338, .421, .500. Rest scores zero for any gate. For positive closing
speed, losing alignment cannot improve this score. When the gate closes,
motion incurs a quadratic cost; at zero reference the optimum is rest. The
0.10 m/s normalization floor prevents a singular terminal cost.

Added fixed-docking-axis lateral position shaping:

```
w = clamp((0.80 - goal_error) / (0.80 - 0.05), 0, 1)
r_lateral_position = -0.15 * (1 + 2*w) * lateral_position_error²
```

The term is continuous and becomes three times stronger near the goal. It is
included in total reward, episode accumulation, info dictionaries and the
`stage1_reward/lateral_position` training metric. Existing progress, attitude,
camera, overspeed, terminal damping, precision and success rewards remain.
Returns from old and new reward definitions are not directly comparable.

## Tests

Fast regression tests: **24 passed** (21 reward tests and 3 interface-audit
tests). They cover broad low-speed feedback, reverse/overspeed preference,
safety gating, finite terminal gradients, lateral shaping continuity, real
action clamping/local pose mapping, arm/gripper commands, detecting extra PID
setpoint updates, detecting substep interpolation and missing PID substeps.

```bash
PYTHONPATH=src python -m pytest -q \
  src/test/test_stage1_reward_shaping.py \
  src/test/test_stage1_rl_interface.py
```

## Full visual integration test

`src/test/stage1_rl_interface_test.py` uses actual `build_stage1_env`, reset and
`env.step()` with the training BatchRenderer and visual observations enabled.
It does not override PID gains, initial state, horizon, action bounds, physical
arm control or success criteria. Its privileged-goal PD stand-in matches the
old benchmark's default stepwise gains; it is not a learned visual policy.

The audit checks one target update per control step and a fixed setpoint for
all ten PID substeps, observes saturation on every substep and checks reward
sum/accumulation/info consistency. CSV and JSON report interface conformance,
terminal task success, strict envelope compliance and saturation separately.
Saturation diagnostics retain the old benchmark limits: at most 10% saturated
control steps and at most 10 consecutive saturated control steps. Envelope
metrics use the RL task's instantaneous goal direction, not a claim of
fixed-axis axial-envelope certification.

Run on the training server (Spaceman_env activated, from repository root):

```bash
python src/test/stage1_rl_interface_test.py \
  --output-dir /tmp/stage1_rl_interface_10m
```

Outputs: `trajectory.csv`, `summary.json`. Exit 0 means all checks passed;
exit 1 means the interface passed but feasibility/strict criteria did not;
exit 2 means a Python runtime/assertion error. Native renderer crashes can
instead return signal exit codes. `--max-control-steps 3` is available only
for smoke checks and does not change the task horizon or establish feasibility.

Local full-run status: **blocked before the episode**, not passed or failed
on task performance. The local GPU was identified by Genesis as Quadro P1000
(3.94 GB). After matching the training BatchRenderer configuration, Madrona's
Vulkan initialization aborted with:

```
dt.createDevice(...): ERROR_FEATURE_NOT_PRESENT
/project/src/render/vk/backend.cpp:946
exit code 134
```

There is consequently no valid local 10 m trajectory or terminal success
result. Visual observations were not disabled to bypass this blocker. Run the
same test on the training server before treating the current RL interface as
verified feasible. Even a stand-in PD failure would not prove that every RL
policy is infeasible; it would also not be evidence that the interface passed
the task merely because the older interpolated trajectory test did.
