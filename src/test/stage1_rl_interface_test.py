"""10 m Stage-1 feasibility check through the unchanged RL env.step interface.

Always enables visual observations. No teleport, PID override, arm fixture,
substep target interpolation or relaxed success criteria. The deterministic
PD stand-in uses privileged goal state: this is not a trained visual policy.
Interface conformance and task/envelope feasibility are reported separately.

Run from the repo root:
  python src/test/stage1_rl_interface_test.py --output-dir /tmp/stage1_rl_interface
Exit codes: 0 = full success, 1 = interface passed but task/envelope failed,
2 = interface assertion/runtime error (with a traceback).
"""

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import genesis as gs

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from configs.configs import SCENE_SETTINGS  # noqa: E402
from tasks.RL_task_parallel import TaskStatus  # noqa: E402
from tasks.RL_task_parallel_stage1 import (  # noqa: E402
    _distance_interpolated_limit,
    build_stage1_env,
)
from utils.utils import as_rotation_matrix  # noqa: E402


def stand_in_action(task):
    """Same default local PD heuristic as the old benchmark's stepwise mode."""
    pos, quat = task._get_base_pose()
    position = task.reward_desired_base_position
    goal_quat = task.reward_desired_base_quat
    local = lambda vec: task._world_vector_to_base_local(vec, quat)
    translation = local(position - pos) - 1.2 * local(task.base_linear_velocity)
    error_quat = task._quaternion_multiply_wxyz(
        task._quaternion_conjugate_wxyz(quat), goal_quat
    )
    rotation = task._quaternion_to_rotation_vector_wxyz(error_quat)
    rotation = rotation - local(task.base_angular_velocity)
    return torch.cat((translation, rotation), dim=-1)


class InterfaceAudit:
    """Read-only observers around the real PID; never change commands/state."""

    def __init__(self, task):
        self.task = task
        self.pid = task.satellite_manipulator.pid
        self.original_update = self.pid.update_setpoint
        self.original_step = self.pid.step
        self.pid.update_setpoint = self.observe_update
        self.pid.step = self.observe_step

    def begin(self, raw_action):
        task = self.task
        self.clipped = torch.clamp(
            torch.as_tensor(raw_action, device=task.device, dtype=task.datatype),
            min=task.base_relative_action_low, max=task.base_relative_action_high,
        )
        pos, quat = task._get_base_pose()
        rotation = as_rotation_matrix(quat, order="wxyz")
        self.expected_pos = pos + (rotation @ self.clipped[:, :3, None]).squeeze(-1)
        self.expected_quat = task._quaternion_multiply_wxyz(
            quat, task._rotation_vector_to_quaternion_wxyz(self.clipped[:, 3:])
        )
        self.expected_setpoint = task._root_target_to_pid_link_setpoint(
            self.expected_pos, self.expected_quat
        ).clone()
        self.updates = self.substeps = self.saturated = 0

    def observe_update(self, setpoint):
        self.updates += 1
        torch.testing.assert_close(setpoint, self.expected_setpoint)
        return self.original_update(setpoint)

    def observe_step(self):
        torch.testing.assert_close(self.pid.setpoint, self.expected_setpoint)
        result = self.original_step()
        self.substeps += 1
        output = self.pid.input_reference()
        assert output is not None, "PID disabled or not stepped"
        vector = torch.cat((output["position"], output["orientation"]), dim=-1)
        saturated = False
        for i, (lower, upper) in enumerate(self.pid.output_limits):
            value = float(vector.reshape(-1, 6)[0, i])
            assert math.isfinite(value) and lower - 1e-3 <= value <= upper + 1e-3
            saturated |= value <= 0.999 * lower or value >= 0.999 * upper
        self.saturated += int(saturated)
        return result

    def finish(self):
        assert self.updates == 1, f"Expected one PID target update, got {self.updates}"
        assert self.substeps == self.task.base_control_decimation
        torch.testing.assert_close(self.task.last_action_tensor, self.clipped)
        torch.testing.assert_close(self.task.base_target_position_command, self.expected_pos)
        torch.testing.assert_close(self.task.base_target_quat_command, self.expected_quat)

    def close(self):
        self.pid.update_setpoint = self.original_update
        self.pid.step = self.original_step


def scalar(tensor):
    return float(tensor.reshape(-1)[0].item())


def metrics(task):
    return {
        "goal_error_m": scalar(task.dock_pos_error),
        "lateral_error_m": scalar(task.dock_lateral_position_error),
        "attitude_error_deg": math.degrees(scalar(task.dock_attitude_error)),
        "speed_m_s": scalar(task.base_linear_speed),
        "closing_speed_m_s": scalar(task.closing_speed),
        "desired_speed_m_s": scalar(task.desired_closing_speed),
        "lateral_speed_m_s": scalar(task.lateral_speed),
        "angular_speed_rad_s": scalar(task.base_angular_speed),
        "hold_steps": int(scalar(task.base_goal_hold_count)),
    }


def validate_observation(obs):
    assert isinstance(obs, dict) and "image" in obs, "Visual observation must stay enabled"
    assert obs["state"].shape == (1, 19)
    assert obs["image"].shape == (1, 3, 84, 84)
    assert np.isfinite(obs["state"]).all() and np.isfinite(obs["image"]).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-control-steps", type=int, default=None,
                        help="Optional shorter smoke run; never changes the task horizon.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/stage1_rl_interface"))
    args = parser.parse_args()
    if args.max_control_steps is not None and args.max_control_steps < 1:
        parser.error("--max-control-steps must be positive")
    # Match the training entry point (the scene dictionary defaults to None).
    SCENE_SETTINGS["renderer"] = gs.renderers.BatchRenderer(use_rasterizer=True)
    SCENE_SETTINGS["show_viewer"] = False
    env = build_stage1_env(num_envs=1, enable_visual_obs=True,
                           target_position_noise=False, enable_camera_recording=False)
    audit = None
    try:
        obs, _ = env.reset(seed=0)
        validate_observation(obs)
        assert np.any(obs["image"] != 0), "Camera returned only zeros at reset"
        task = env.task
        assert task.debug_fixed_base_action is None
        assert tuple(env.single_action_space.shape) == (6,)
        pid = task.satellite_manipulator.pid
        start_pos, _ = task._get_base_pose()
        grasp_pos, _ = task._get_target_grasp_pose()
        config = {
            "visual_obs": True, "policy": "stepwise_PD_privileged_goal",
            "start_standoff_m": task.stage1_start_standoff,
            "actual_start_grasp_range_m": scalar(torch.norm(start_pos - grasp_pos, dim=-1)),
            "initial_goal_error_m": scalar(task.dock_pos_error),
            "start_lateral_offset_m": task.stage1_start_lateral_offset,
            "start_vertical_offset_m": task.stage1_start_vertical_offset,
            "start_attitude_offset_deg": task.stage1_start_attitude_offset_deg,
            "control_dt_s": task.control_dt, "horizon_steps": task.max_steps,
            "substeps": task.base_control_decimation, "pid_dt_s": pid.dt,
            "action_low": env.single_action_space.low.tolist(),
            "action_high": env.single_action_space.high.tolist(),
            "pid_P": pid.Kp.cpu().tolist(), "pid_D": pid.Kd.cpu().tolist(),
            "pid_I": pid.Ki.cpu().tolist(), "pid_output_limits": pid.output_limits,
            "goal_band_m": task.base_goal_band,
            "axial_position_band_m": task.base_axial_position_band,
            "lateral_position_band_m": task.base_lateral_position_band,
            "attitude_band_rad": task.base_attitude_band,
            "stop_speed_m_s": task.base_stop_speed_threshold,
            "stop_axial_speed_m_s": task.base_stop_axial_speed_threshold,
            "stop_lateral_speed_m_s": task.base_stop_lateral_speed_threshold,
            "stop_angular_speed_rad_s": task.base_stop_angular_speed_threshold,
            "success_hold_steps": task.success_hold_steps,
        }
        print("[RL_INTERFACE] config=" + json.dumps(config), flush=True)
        audit = InterfaceAudit(task)
        rows = []
        reward_sums = {name: 0.0 for name in task._stage1_reward_attr_names()}
        terminated = truncated = np.array([False])
        limit = min(task.max_steps, args.max_control_steps or task.max_steps)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "trajectory.csv").open("w", newline="") as stream:
            writer = None
            for step in range(1, limit + 1):
                raw = stand_in_action(task).detach().cpu().numpy().astype(np.float32)
                audit.begin(raw)
                old_count = task.step_count
                obs, reward, terminated, truncated, info = env.step(raw)
                assert task.status != TaskStatus.FAILED, "Task swallowed a step exception"
                assert task.step_count == old_count + 1
                audit.finish()
                validate_observation(obs)
                assert np.isfinite(reward).all()
                # Every registered reward must contribute once and be reported.
                expected = sum(scalar(getattr(task, name)) for name in task._stage1_reward_attr_names())
                assert np.isclose(float(reward[0]), expected, atol=1e-4)
                assert "reward_lateral_position" in info[0]
                for name in reward_sums:
                    reward_sums[name] += scalar(getattr(task, name))
                    assert np.isclose(info[0][f"episode_{name}"], reward_sums[name],
                                      rtol=1e-4, atol=1e-4)
                attitude_limit = _distance_interpolated_limit(task.dock_pos_error, (
                    (0.05, 0.030), (0.10, math.radians(2)), (0.33, math.radians(5)),
                    (1.50, math.radians(10)), (3.00, math.radians(20))))
                violation = (
                    scalar(task.closing_speed.abs()) > scalar(task.hard_closing_speed_cap) + 1e-4
                    or scalar(task.lateral_speed) > scalar(task.lateral_speed_limit) + 1e-4
                    or scalar(task.base_angular_speed) > scalar(task.angular_speed_limit) + 1e-4
                    or scalar(task.dock_attitude_error) > scalar(attitude_limit) + 1e-4
                )
                row = {"step": step, "sim_time_s": step * task.control_dt, **metrics(task),
                       "reward": float(reward[0]), "reward_speed": scalar(task.reward_speed),
                       "reward_lateral_position": scalar(task.reward_lateral_position),
                       "gate": scalar(task.speed_tracking_gate),
                       "translation_action_clipped": bool(torch.any(
                           torch.abs(torch.as_tensor(raw, device=task.device)[:, :3])
                           > task.base_relative_action_high[:3])),
                       "saturated_substeps": audit.saturated,
                       "envelope_violation": bool(violation)}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                if step == 1 or (args.log_every > 0 and step % args.log_every == 0):
                    print("[RL_INTERFACE] " + json.dumps(row), flush=True)
                if terminated[0] or truncated[0]:
                    break
        success = bool(task.is_success()[0])
        violations = sum(row["envelope_violation"] for row in rows)
        consecutive = maximum_consecutive = 0
        for row in rows:
            consecutive = consecutive + 1 if row["saturated_substeps"] else 0
            maximum_consecutive = max(maximum_consecutive, consecutive)
        saturation_fraction = sum(bool(row["saturated_substeps"]) for row in rows) / len(rows)
        saturation_pass = saturation_fraction <= 0.10 and maximum_consecutive <= 10
        summary = {
            "config": config, "interface_pass": True, "task_success": success,
            "strict_envelope_pass": violations == 0,
            "full_pass": success and violations == 0 and saturation_pass,
            "saturation_pass": saturation_pass,
            "saturated_control_step_fraction": saturation_fraction,
            "max_consecutive_saturated_control_steps": maximum_consecutive,
            "failure": bool(task.is_failure()[0]), "truncated": bool(truncated[0]),
            "short_smoke_only": len(rows) < task.max_steps and not terminated[0],
            "executed_steps": len(rows), "simulation_time_s": len(rows) * task.control_dt,
            "peak_closing_speed_m_s": max(row["closing_speed_m_s"] for row in rows),
            "max_hold_steps": max(row["hold_steps"] for row in rows),
            "envelope_violation_steps": violations,
            "saturated_substep_fraction": sum(row["saturated_substeps"] for row in rows)
                / (len(rows) * task.base_control_decimation),
            "final": rows[-1],
            "interpretation": "Stand-in failure is not a proof that every RL policy is infeasible.",
        }
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[RL_INTERFACE] summary=" + json.dumps(summary), flush=True)
        return 0 if summary["full_pass"] else 1
    finally:
        if audit is not None:
            audit.close()
        env.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
