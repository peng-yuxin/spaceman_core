# 输入：基座相机图像、基座6自由度位姿、基座线/角速度
# 输出：以当前基座原点为中心的局部6自由度目标位姿增量（3维平移 + 3维姿态）
# 用PID控制基座到达由局部增量转换出的世界目标位姿（位置 + 姿态）

"""Stage-1 batched RL task: move the satellite manipulator base to target.

The stage-1 policy commands a 6-DoF base motion in the current base frame: a
3-D position offset plus a 3-D attitude increment (rotation vector). The
low-level base PID moves the base toward the resulting world target pose, while
arm joints are held at the initial pose throughout the episode.

The desired base pose extends the legacy planar Stage-1 target into 6 DoF:

* x/y: ``grasp_point_xy + dock_dir_xy * base_goal_threshold``
* z: the base height from the original scene configuration
* attitude: the base attitude from the original scene configuration

so the policy must converge in both translation and rotation.
"""

import os
import sys
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

current_file_path = Path(__file__).resolve().parent
sys.path.append(str(current_file_path.parent))

from tasks.RL_task_parallel import (  # noqa: E402
    PPO,
    ParallelRLTask,
    TaskStatus,
    VecEnv,
    VecEnvStepReturn,
    VecMonitor,
    _as_batched_tensor,
    disable_scene_camera_recording,
    gym,
    resolve_training_device,
    spaces,
)
from utils.utils import as_rotation_matrix  # noqa: E402


def _slow_zone_proximity_weight(
    goal_error: torch.Tensor,
    slow_zone_radius: float,
    goal_band_radius: float,
) -> torch.Tensor:
    """Ramp continuously from zero at the slow-zone edge to one at the goal band."""
    ramp_width = max(float(slow_zone_radius) - float(goal_band_radius), 1e-6)
    return torch.clamp(
        (float(slow_zone_radius) - goal_error) / ramp_width,
        min=0.0,
        max=1.0,
    )


def _goal_precision_reward(
    goal_error: torch.Tensor,
    precision_radius: float,
    goal_band_radius: float,
    reward_scale: float,
) -> torch.Tensor:
    """Give a monotonic final-position signal without changing far approach.

    The normalized closeness is zero at ``precision_radius`` and reaches one
    at the goal band (then continues slightly above one inside the band).  It
    is multiplied by the same smooth proximity gate, so the policy gets a
    useful gradient through the common ``5--10 cm`` deadband without creating
    a negative reward wall that would discourage entering the precision zone.
    """
    proximity = _slow_zone_proximity_weight(
        goal_error, precision_radius, goal_band_radius
    )
    normalized_closeness = torch.clamp(
        (float(precision_radius) - goal_error)
        / max(float(precision_radius) - float(goal_band_radius), 1e-6),
        min=0.0,
        max=1.5,
    )
    return float(reward_scale) * proximity * normalized_closeness


def _desired_closing_speed(
    goal_error: torch.Tensor,
    speed_gain: float,
    cruise_speed: float = 0.58,
    slow_zone_radius: float = 0.33,
    goal_band_radius: float = 0.05,
    braking_accel: float = 0.10,
    precision_speed: float = 0.08,
    terminal_braking_accel: float = 0.10,
) -> torch.Tensor:
    """Nominal range-rate profile validated by the long-range PID test.

    ``slow_zone_radius`` is the end of the main braking segment (0.33 m), not
    its start.  The kinematic square-root curve starts braking at about 2 m,
    reaches the 0.08 m/s precision speed at 0.33 m, then continuously brakes
    to zero over the final 3.2 cm.  ``speed_gain`` and ``goal_band_radius`` are
    retained for compatibility with earlier checkpoints/configuration code.
    """
    del speed_gain, goal_band_radius
    error = torch.clamp(goal_error, min=0.0)
    cruise_speed = float(cruise_speed)
    braking_accel = float(braking_accel)
    precision_speed = float(precision_speed)
    brake_end_error = float(slow_zone_radius)
    terminal_braking_accel = float(terminal_braking_accel)
    brake_start_error = brake_end_error + (
        cruise_speed**2 - precision_speed**2
    ) / (2.0 * braking_accel)
    final_brake_start_error = precision_speed**2 / (
        2.0 * terminal_braking_accel
    )
    terminal_speed = torch.sqrt(
        torch.clamp(2.0 * terminal_braking_accel * error, min=0.0)
    )
    main_braking_speed = torch.sqrt(
        torch.clamp(
            precision_speed**2
            + 2.0 * braking_accel * (error - brake_end_error),
            min=0.0,
        )
    )
    return torch.where(
        error < final_brake_start_error,
        terminal_speed,
        torch.where(
            error < brake_end_error,
            torch.full_like(error, precision_speed),
            torch.where(
                error < brake_start_error,
                torch.clamp(main_braking_speed, max=cruise_speed),
                torch.full_like(error, cruise_speed),
            ),
        ),
    )


def _closing_speed_hard_cap(goal_error: torch.Tensor) -> torch.Tensor:
    """Hard axial envelope: 0.60 m/s cruise, 0.15 m/s² main braking."""
    return _desired_closing_speed(
        goal_error,
        speed_gain=0.0,
        cruise_speed=0.60,
        slow_zone_radius=0.33,
        braking_accel=0.15,
        precision_speed=0.10,
        terminal_braking_accel=0.10,
    )


def _distance_interpolated_limit(
    goal_error: torch.Tensor,
    knots: Sequence[tuple[float, float]],
) -> torch.Tensor:
    """Linearly interpolate a distance-dependent scalar corridor."""
    result = torch.full_like(goal_error, float(knots[-1][1]))
    result = torch.where(
        goal_error <= float(knots[0][0]),
        torch.full_like(goal_error, float(knots[0][1])),
        result,
    )
    for (lower_x, lower_y), (upper_x, upper_y) in zip(knots, knots[1:]):
        fraction = torch.clamp(
            (goal_error - float(lower_x)) / max(float(upper_x - lower_x), 1e-6),
            min=0.0,
            max=1.0,
        )
        interpolated = float(lower_y) + fraction * float(upper_y - lower_y)
        in_segment = (goal_error > float(lower_x)) & (
            goal_error <= float(upper_x)
        )
        result = torch.where(in_segment, interpolated, result)
    return result


def _speed_tracking_gate(
    attitude_error: torch.Tensor,
    lateral_speed: torch.Tensor,
    attitude_limit: torch.Tensor,
    lateral_speed_limit: torch.Tensor,
) -> torch.Tensor:
    """Smoothly remove the high-speed incentive when alignment is poor."""
    attitude_ratio = attitude_error / torch.clamp(attitude_limit, min=1e-6)
    lateral_ratio = lateral_speed / torch.clamp(lateral_speed_limit, min=1e-6)
    attitude_gate = torch.clamp(1.0 - attitude_ratio.square(), min=0.0, max=1.0)
    lateral_gate = torch.clamp(1.0 - lateral_ratio.square(), min=0.0, max=1.0)
    return attitude_gate * lateral_gate


def _first_goal_band_entry(
    entered_goal_band: torch.Tensor,
    previously_entered_goal_band: torch.Tensor,
) -> torch.Tensor:
    """Allow the sparse entry bonus at most once in each episode."""
    return entered_goal_band & (~previously_entered_goal_band)


def _dense_speed_tracking_reward(
    closing_speed: torch.Tensor,
    desired_speed: torch.Tensor,
    gate: torch.Tensor,
    reward_scale: float = 0.5,
    normalization_floor: float = 0.10,
) -> torch.Tensor:
    """Broad quadratic score relative to rest, with a safety-gated optimum.

    r = scale * (2*g*v*v_ref - v**2) / max(v_ref, floor)**2.
    Rest always scores zero; reducing the gate cannot improve the score for
    forward motion. With a closed gate, all motion is penalized rather than
    letting the policy evade a tracking penalty by losing alignment. The
    floor keeps terminal gradients finite; overspeed costs remain separate.
    """
    normalizer = torch.clamp(desired_speed, min=float(normalization_floor))
    return float(reward_scale) * (
        2.0 * gate * closing_speed * desired_speed - closing_speed.square()
    ) / normalizer.square()


def _lateral_position_reward(
    lateral_error: torch.Tensor,
    goal_error: torch.Tensor,
    reward_scale: float = 0.15,
    near_goal_multiplier: float = 3.0,
    slow_zone_radius: float = 0.80,
    goal_band_radius: float = 0.05,
) -> torch.Tensor:
    """Guide position onto the fixed docking axis, continuously stronger nearby."""
    proximity = _slow_zone_proximity_weight(
        goal_error, slow_zone_radius, goal_band_radius
    )
    weight = 1.0 + (float(near_goal_multiplier) - 1.0) * proximity
    return -float(reward_scale) * weight * lateral_error.square()


def _camera_shaping_reward(
    camera_visible: torch.Tensor,
    camera_center_error: torch.Tensor,
    center_reward_scale: float,
    edge_penalty_scale: float,
    out_of_view_penalty: float,
) -> torch.Tensor:
    """Give a bounded, continuous incentive to keep the target in view.

    ``camera_center_error`` is zero at the image centre and one at the edge
    of the view (values outside the view are clamped by the metric update).
    Keeping this term small and bounded prevents a lost camera target from
    overwhelming the distance and pose rewards over a long episode.
    """
    visible = camera_visible.to(dtype=camera_center_error.dtype)
    edge_error = torch.clamp(camera_center_error, min=0.0, max=1.0)
    visible_reward = visible * (
        float(center_reward_scale) * (1.0 - edge_error)
        - float(edge_penalty_scale) * edge_error.square()
    )
    return visible_reward - (~camera_visible).to(camera_center_error.dtype) * float(
        out_of_view_penalty
    )


class ParallelStage1BaseTask(ParallelRLTask):
    """Batched stage-1 task for base-only target alignment."""

    def __init__(
        self,
        target_asset_name: str | None = None,
        satellite_manipulator_id: str | None = None,
        target_satellite_id: str | None = None,
        scene_id: str = "starlink_franka_capture",
        scene_selection_seed: int | None = None,
        num_envs: int = 1,
        env_spacing=None,
        n_envs_per_row=None,
        center_envs_at_origin: bool = None,
        enable_visual_obs: bool = True,
        image_shape: Sequence[int] = (3, 84, 84),
        normalize_images: bool = False,
        enable_target_relative_obs: Optional[bool] = None,
        target_position_noise: bool | None = None,
        target_position_noise_range=None,
        timing_profile: bool = False,
        timing_profile_interval: int = 100,
        enable_camera_recording: bool = True,
    ):
        super().__init__(
            target_asset_name=target_asset_name,
            satellite_manipulator_id=satellite_manipulator_id,
            target_satellite_id=target_satellite_id,
            scene_id=scene_id,
            scene_selection_seed=scene_selection_seed,
            num_envs=num_envs,
            env_spacing=env_spacing,
            n_envs_per_row=n_envs_per_row,
            center_envs_at_origin=center_envs_at_origin,
            enable_visual_obs=enable_visual_obs,
            image_shape=image_shape,
            normalize_images=normalize_images,
            target_position_noise=target_position_noise,
            target_position_noise_range=target_position_noise_range,
        )
        if not enable_camera_recording:
            self.scene_spec = disable_scene_camera_recording(self.scene_spec)
        self.task_name = "RL_task_parallel_stage1"
        self.enable_target_relative_obs = (not self.enable_visual_obs) and (
            True if enable_target_relative_obs is None else bool(enable_target_relative_obs)
        )
        self.configure_timing_profile(timing_profile, timing_profile_interval)

        self.base_control_decimation = 10
        self.control_dt = self.control_dt * self.base_control_decimation
        # Match the validated 10 m envelope run: 900 policy steps at 30 ms is
        # 27 s, including enough margin for the final one-second stable hold.
        self.max_steps = 900
        self.base_goal_threshold = 1.1
        self.reward_base_goal_threshold = None
        self.base_goal_band = 0.05
        self.base_axial_position_band = 0.04
        self.base_lateral_position_band = 0.03
        self.base_attitude_band = 0.03
        self.base_stop_speed_threshold = 0.025
        self.base_stop_axial_speed_threshold = 0.020
        self.base_stop_lateral_speed_threshold = 0.010
        self.base_stop_angular_speed_threshold = 0.010
        self.success_hold_steps = 34
        self.base_goal_hold_count = None
        self.target_dock_dir_local = torch.tensor(
            [-1.0, 0.0, 0.0], dtype=self.datatype, device=self.device
        )
        self.desired_base_position = None
        self.desired_base_quat = None
        self.reward_desired_base_position = None
        self.reward_desired_base_quat = None
        self.dock_pos_error = None
        self.dock_attitude_error = None
        self.base_attitude_error_vector = None
        self.base_linear_velocity = None
        self.base_angular_velocity = None
        self.base_linear_speed = None
        self.base_angular_speed = None
        self.desired_closing_speed = None
        self.hard_closing_speed_cap = None
        self.closing_speed = None
        self.closing_speed_overspeed = None
        self.lateral_speed = None
        self.lateral_speed_limit = None
        self.angular_speed_limit = None
        self.speed_tracking_gate = None
        self.dock_axial_position_error = None
        self.dock_lateral_position_error = None
        self.base_axial_speed = None
        self.base_lateral_speed = None
        self.base_to_target_dir_nominal = None
        self.episode_start_base_quat = None
        self.env_failed = None

        # Fixed long-range start copied from stage1_pid_long_range_test.py.
        self.stage1_start_standoff = 10.0
        self.stage1_start_lateral_offset = 0.75
        self.stage1_start_vertical_offset = 0.50
        self.stage1_start_attitude_offset_deg = (8.0, -10.0, 12.0)
        self.nominal_base_pos = None
        self.nominal_base_quat = None

        self.base_goal_error_progress_reward_scale = 60.0
        self.base_goal_error_penalty_scale = 0.15
        self.base_attitude_error_progress_reward_scale = 30.0
        # Keep the final attitude correction visible after the translational
        # progress term has saturated.  The previous value let the policy stop
        # a few degrees off-axis while still collecting a positive return.
        self.base_attitude_error_penalty_scale = 0.9
        self.base_closing_speed_gain = 0.5
        self.base_cruise_speed = 0.58
        self.base_guidance_braking_accel = 0.10
        self.base_guidance_precision_speed = 0.08
        self.base_envelope_brake_end_error = 0.33
        self.base_terminal_braking_accel = 0.10
        self.closing_speed_tracking_reward_scale = 0.5
        self.closing_speed_tracking_normalization_floor = 0.10
        self.closing_speed_overspeed_penalty_scale = 40.0
        self.lateral_position_penalty_scale = 0.15
        self.lateral_position_near_goal_multiplier = 3.0
        self.lateral_speed_penalty_scale = 0.5
        self.lateral_overspeed_penalty_scale = 10.0
        self.near_goal_speed_penalty_scale = 12.0
        self.base_angular_speed_penalty_scale = 0.05
        self.angular_overspeed_penalty_scale = 10.0
        self.base_action_penalty_scale = 2e-3
        self.base_slow_zone_radius = 0.80
        self.base_precision_attitude_radius = 0.15
        self.pose_precision_reward_scale = 6.0
        # Keep a monotonic position-precision signal active through the final
        # 0.20 m.  This prevents the policy from preferring a stopped pose just
        # outside the 5 cm success band because the speed penalties dominate.
        self.goal_precision_radius = 0.20
        self.goal_precision_reward_scale = 6.0
        self.base_target_position_progress_reward_scale = 0.5
        self.base_target_attitude_progress_reward_scale = 1.0
        self.slow_zone_target_to_goal_penalty_scale = 0.6
        self.slow_zone_target_attitude_penalty_scale = 1.5
        self.away_speed_penalty_scale = 2.0
        self.slow_zone_away_speed_penalty_scale = 5.0
        self.goal_band_entry_bonus = 60.0
        self.goal_band_leave_penalty = 30.0
        self.goal_band_hold_bonus = 4.0
        self.stable_hold_bonus = 12.0
        self.success_bonus = 400.0
        self.too_close_penalty_scale = 20.0
        # The nominal docking error is about 8.9 m at the 10 m reset, so the
        # failure boundary must remain outside the initial-state support.
        self.base_runaway_distance_threshold = 12.0
        self.base_runaway_speed_threshold = 1.2
        self.base_runaway_angular_speed_threshold = 1.5
        self.base_attitude_failure_threshold = 0.9
        self.failure_penalty = 200.0
        # Camera shaping is deliberately bounded and much smaller than the
        # distance/pose terms.  A binary -2 reward accumulated for hundreds of
        # steps previously dominated the episode and encouraged degenerate
        # policies after the target left the image.
        self.camera_center_reward_scale = 0.1
        self.camera_edge_penalty_scale = 0.05
        self.camera_out_of_view_penalty = 0.15
        self.camera_visible = None
        self.camera_center_error = None
        self.camera_horizontal_tangent = None
        self.camera_vertical_tangent = None
        self.prev_base_goal_error = None
        self.prev_base_attitude_error = None
        self.prev_in_goal_band = None

        # 6-DoF base action: [dx, dy, dz, droll, dpitch, dyaw] in the current
        # base frame (meters for translation, radians for rotation).
        self.base_action_dim = 6
        self.base_translation_action_limit = 0.3
        self.base_rotation_action_limit = 0.2
        self.base_relative_action_low = torch.tensor(
            [
                -self.base_translation_action_limit,
                -self.base_translation_action_limit,
                -self.base_translation_action_limit,
                -self.base_rotation_action_limit,
                -self.base_rotation_action_limit,
                -self.base_rotation_action_limit,
            ],
            dtype=self.datatype,
            device=self.device,
        )
        self.base_relative_action_high = torch.tensor(
            [
                self.base_translation_action_limit,
                self.base_translation_action_limit,
                self.base_translation_action_limit,
                self.base_rotation_action_limit,
                self.base_rotation_action_limit,
                self.base_rotation_action_limit,
            ],
            dtype=self.datatype,
            device=self.device,
        )
        self.base_target_offset_command = None
        self.base_target_position_command = None
        self.base_target_quat_command = None
        self.prev_base_target_position_command = None
        self.prev_base_target_quat_command = None
        self.debug_pid_trace = True
        self.debug_pid_trace_env_idx = 0
        self.debug_pid_trace_interval = 50
        fixed_action = os.environ.get("STAGE1_DEBUG_FIXED_ACTION", "").strip()
        self.debug_fixed_base_action = None
        if fixed_action:
            try:
                values = [float(item) for item in fixed_action.split(",")]
            except ValueError as exc:
                raise ValueError(
                    "STAGE1_DEBUG_FIXED_ACTION should be formatted as "
                    "'dx,dy,dz,droll,dpitch,dyaw', "
                    f"got {fixed_action!r}"
                ) from exc
            if len(values) != 6:
                raise ValueError(
                    "STAGE1_DEBUG_FIXED_ACTION should contain exactly six values, "
                    f"got {fixed_action!r}"
                )
            self.debug_fixed_base_action = torch.tensor(
                values, dtype=self.datatype, device=self.device
            )

            print(
                "[STAGE1_DEBUG] overriding policy base action with "
                f"{self.debug_fixed_base_action.detach().cpu().tolist()}",
                flush=True,
            )
        self.episode_start_base_pos = None
        self.prev_base_quat = None
        self.last_step_reward = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )

        # Per-step reward components and per-episode reward sums. These mirror
        # the stage-2 bookkeeping so TensorBoard can show the contribution of
        # every reward term (see ``Stage1MetricsCallback`` in the trainer).
        zero_reward = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )
        for reward_attr in self._stage1_reward_attr_names():
            setattr(self, reward_attr, zero_reward.clone())
        self.episode_reward_sums = {
            reward_attr: zero_reward.clone()
            for reward_attr in self._stage1_reward_attr_names()
        }
        # Per-episode summary (min/max) metrics, reset whenever an env resets.
        self.ever_in_goal_band = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.episode_min_dock_pos_error = torch.full(
            (self.num_envs,), float("inf"), dtype=self.datatype, device=self.device
        )
        self.episode_min_base_alignment_error = torch.full(
            (self.num_envs,), float("inf"), dtype=self.datatype, device=self.device
        )
        self.episode_min_attitude_error_deg = torch.full(
            (self.num_envs,), float("inf"), dtype=self.datatype, device=self.device
        )
        self.episode_max_hold_count = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )
        self.episode_camera_visible_steps = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )
        self.episode_camera_sample_count = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )
        self.episode_max_camera_center_error = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )

    def _zero_stage1_image_observation(self) -> torch.Tensor:
        return self._zero_image_observation()

    @staticmethod
    def _stage1_reward_attr_names() -> tuple[str, ...]:
        return (
            "reward_goal_progress",
            "reward_attitude_progress",
            "reward_goal_error",
            "reward_attitude_error",
            "reward_camera_out_of_view",
            "reward_slow_zone_error",
            "reward_near_goal_speed",
            "reward_speed",
            "reward_overspeed",
            "reward_terminal_speed",
            "reward_lateral_speed",
            "reward_lateral_position",
            "reward_angular_speed",
            "reward_away_speed",
            "reward_too_close",
            "reward_goal_band_entry",
            "reward_goal_band_leave",
            "reward_goal_band_hold",
            "reward_pose_precision",
            "reward_goal_precision",
            "reward_stable_hold",
            "reward_action",
            "reward_target_position",
            "reward_target_attitude",
            "reward_slow_zone_target",
            "reward_success",
            "reward_failure",
            "reward_time",
        )

    def _fixed_stage1_start_pose(
        self, grasp_pos: torch.Tensor, base_pos: torch.Tensor, base_quat: torch.Tensor
    ):
        """Return the fixed off-axis 10 m start used by the PID feasibility run."""
        radial_dir = base_pos - grasp_pos
        radial_dir = radial_dir / torch.clamp(
            torch.norm(radial_dir, dim=-1, keepdim=True), min=1e-8
        )
        world_up = torch.tensor(
            [0.0, 0.0, 1.0], dtype=self.datatype, device=self.device
        ).expand_as(radial_dir)
        lateral_dir = torch.cross(world_up, radial_dir, dim=-1)
        lateral_norm = torch.norm(lateral_dir, dim=-1, keepdim=True)
        fallback = torch.tensor(
            [0.0, 1.0, 0.0], dtype=self.datatype, device=self.device
        ).expand_as(radial_dir)
        lateral_dir = torch.where(lateral_norm > 1e-6, lateral_dir, fallback)
        lateral_dir = lateral_dir / torch.clamp(
            torch.norm(lateral_dir, dim=-1, keepdim=True), min=1e-8
        )
        vertical_dir = torch.cross(radial_dir, lateral_dir, dim=-1)
        transverse_sq = (
            self.stage1_start_lateral_offset**2
            + self.stage1_start_vertical_offset**2
        )
        radial_distance = math.sqrt(self.stage1_start_standoff**2 - transverse_sq)
        start_pos = (
            grasp_pos
            + radial_dir * radial_distance
            + lateral_dir * self.stage1_start_lateral_offset
            + vertical_dir * self.stage1_start_vertical_offset
        )
        attitude_offset = torch.tensor(
            self.stage1_start_attitude_offset_deg,
            dtype=self.datatype,
            device=self.device,
        ).view(1, 3).expand(base_pos.shape[0], -1) * (math.pi / 180.0)
        start_quat = self._quaternion_multiply_wxyz(
            base_quat, self._rotation_vector_to_quaternion_wxyz(attitude_offset)
        )
        return start_pos, start_quat

    def state_observation_dim(self) -> int:
        """Dimension of the flat state vector produced by ``_update_io_tensors``."""
        if self.enable_visual_obs:
            # base pose (3 + 4) + linear velocity (3) + angular velocity (3)
            # + last 6-DoF action (6)
            return 7 + 3 + 3 + self.base_action_dim
        # local position error (3) + distance (1) + attitude error (3)
        # + local linear velocity (3) + local angular velocity (3)
        # + last 6-DoF action (6)
        return 3 + 1 + 3 + 3 + 3 + self.base_action_dim

    def _capture_base_image_observation(self) -> Optional[torch.Tensor]:
        if not self.enable_visual_obs:
            return None
        return self._capture_named_visual_observation("rl_base_camera")

    # ------------------------------------------------------------------
    # Quaternion helpers (all quaternions use the [qw, qx, qy, qz] order)
    # ------------------------------------------------------------------
    def _quaternion_multiply_wxyz(
        self, q1: torch.Tensor, q2: torch.Tensor
    ) -> torch.Tensor:
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
        quat = torch.stack(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dim=-1,
        )
        return self._normalize_quaternion_wxyz(quat)

    def _quaternion_conjugate_wxyz(self, quat: torch.Tensor) -> torch.Tensor:
        conjugate = quat.clone()
        conjugate[..., 1:] = -conjugate[..., 1:]
        return conjugate

    def _normalize_quaternion_wxyz(self, quat: torch.Tensor) -> torch.Tensor:
        norm = torch.clamp(torch.norm(quat, dim=-1, keepdim=True), min=1e-8)
        return quat / norm

    def _rotation_vector_to_quaternion_wxyz(
        self, rotation_vector: torch.Tensor
    ) -> torch.Tensor:
        angle = torch.norm(rotation_vector, dim=-1, keepdim=True)
        half_angle = 0.5 * angle
        sin_half = torch.sin(half_angle)
        scale = torch.where(
            angle > 1e-8,
            sin_half / torch.clamp(angle, min=1e-8),
            torch.full_like(angle, 0.5),
        )
        quat = torch.cat(
            [torch.cos(half_angle), rotation_vector * scale],
            dim=-1,
        )
        return self._normalize_quaternion_wxyz(quat)

    def _quaternion_to_rotation_vector_wxyz(
        self, quat: torch.Tensor
    ) -> torch.Tensor:
        quat = self._normalize_quaternion_wxyz(quat)
        # Keep the shortest arc so the error stays on [0, pi].
        quat = torch.where(quat[..., :1] < 0.0, -quat, quat)
        vector = quat[..., 1:]
        vector_norm = torch.norm(vector, dim=-1, keepdim=True)
        angle = 2.0 * torch.atan2(
            vector_norm.squeeze(-1),
            quat[..., 0],
        ).unsqueeze(-1)
        scale = torch.where(
            vector_norm > 1e-8,
            angle / torch.clamp(vector_norm, min=1e-8),
            torch.zeros_like(vector_norm),
        )
        return vector * scale

    def _minimal_rotation_between_vectors_wxyz(
        self, start_dir: torch.Tensor, end_dir: torch.Tensor
    ) -> torch.Tensor:
        """Quaternion rotating ``start_dir`` onto ``end_dir`` by the shortest arc."""
        start_dir = start_dir / torch.clamp(
            torch.norm(start_dir, dim=-1, keepdim=True), min=1e-8
        )
        end_dir = end_dir / torch.clamp(
            torch.norm(end_dir, dim=-1, keepdim=True), min=1e-8
        )
        cos_angle = torch.sum(start_dir * end_dir, dim=-1, keepdim=True)
        cross = torch.cross(start_dir, end_dir, dim=-1)
        quat = torch.cat([1.0 + cos_angle, cross], dim=-1)

        # Antiparallel directions: pick any axis perpendicular to start_dir.
        helper = torch.where(
            torch.abs(start_dir[..., 0:1]) > 0.9,
            torch.tensor([0.0, 1.0, 0.0], dtype=self.datatype, device=self.device).expand_as(start_dir),
            torch.tensor([1.0, 0.0, 0.0], dtype=self.datatype, device=self.device).expand_as(start_dir),
        )
        fallback_axis = torch.cross(start_dir, helper, dim=-1)
        fallback_axis = fallback_axis / torch.clamp(
            torch.norm(fallback_axis, dim=-1, keepdim=True), min=1e-8
        )
        fallback = torch.cat([torch.zeros_like(cos_angle), fallback_axis], dim=-1)
        quat = torch.where(cos_angle <= -1.0 + 1e-6, fallback, quat)
        return self._normalize_quaternion_wxyz(quat)

    def _world_vector_to_base_local(
        self, world_vector: torch.Tensor, base_quat: torch.Tensor
    ) -> torch.Tensor:
        base_rot = as_rotation_matrix(base_quat, order="wxyz")
        return torch.matmul(
            base_rot.transpose(-1, -2), world_vector.unsqueeze(-1)
        ).squeeze(-1)

    def _update_base_motion_metrics(
        self, base_pos: torch.Tensor, base_quat: torch.Tensor
    ):
        if self.prev_base_pos is None or self.prev_base_quat is None:
            self.prev_base_pos = base_pos.detach().clone()
            self.prev_base_quat = base_quat.detach().clone()
            self.base_linear_velocity = torch.zeros(
                (self.num_envs, 3), dtype=self.datatype, device=self.device
            )
            self.base_angular_velocity = torch.zeros(
                (self.num_envs, 3), dtype=self.datatype, device=self.device
            )
            self.base_linear_speed = torch.zeros(
                self.num_envs, dtype=self.datatype, device=self.device
            )
            self.base_angular_speed = torch.zeros(
                self.num_envs, dtype=self.datatype, device=self.device
            )
            return

        self.base_linear_velocity = (base_pos - self.prev_base_pos) / self.control_dt
        # omega_world = 2 * vec(q_current * q_previous^-1) / dt
        delta_quat = self._quaternion_multiply_wxyz(
            base_quat,
            self._quaternion_conjugate_wxyz(self.prev_base_quat),
        )
        self.base_angular_velocity = (
            2.0 * self._quaternion_to_rotation_vector_wxyz(delta_quat) / self.control_dt
        )
        self.base_linear_speed = torch.norm(self.base_linear_velocity, dim=-1)
        self.base_angular_speed = torch.norm(self.base_angular_velocity, dim=-1)
        self.prev_base_pos = base_pos.detach().clone()
        self.prev_base_quat = base_quat.detach().clone()

    def _sample_target_reset_noise(self, env_count: int):
        return super()._sample_target_reset_noise(env_count)

    def _compute_desired_base_pose(
        self,
        grasp_point_pos: torch.Tensor,
        grasp_point_quat: torch.Tensor,
        goal_distance: Optional[float] = None,
    ):
        if goal_distance is None:
            goal_distance = self.base_goal_threshold
        target_rot = as_rotation_matrix(grasp_point_quat, order="wxyz")
        dock_dir_world = torch.matmul(
            target_rot, self.target_dock_dir_local.view(3, 1)
        ).squeeze(-1)
        dock_dir_xy = dock_dir_world[:, :2]
        dock_dir_xy = dock_dir_xy / torch.clamp(
            torch.norm(dock_dir_xy, dim=-1, keepdim=True),
            min=1e-6,
        )
        nominal_pos = self.nominal_base_pos
        if nominal_pos is None:
            nominal_pos = self._get_base_pose()[0]
        desired_position = nominal_pos.detach().clone()
        desired_position[:, :2] = (
            grasp_point_pos[:, :2] + dock_dir_xy * float(goal_distance)
        )
        desired_quat = (
            self.nominal_base_quat.detach().clone()
            if self.nominal_base_quat is not None
            else self._get_base_pose()[1].detach().clone()
        )
        return desired_position, desired_quat

    def _update_camera_visibility_metrics(self, target_pos: torch.Tensor):
        """Project the target point into the square base-camera view frustum."""
        camera_cfg = self.satellite_manipulator_spec.camera.base
        if camera_cfg.mount_link is None:
            raise RuntimeError("Stage-1 base camera requires a mount link")
        mount_link = self.satellite_manipulator.robot.get_link(camera_cfg.mount_link)
        mount_pos = _as_batched_tensor(
            mount_link.get_pos(), device=self.device, dtype=self.datatype, expected_last_dim=3
        )
        mount_quat = _as_batched_tensor(
            mount_link.get_quat(), device=self.device, dtype=self.datatype, expected_last_dim=4
        )
        mount_rot = as_rotation_matrix(mount_quat, order="wxyz")

        def local_to_world(offset):
            local = torch.as_tensor(
                offset, dtype=self.datatype, device=self.device
            ).view(1, 3).expand(self.num_envs, -1)
            return mount_pos + torch.matmul(mount_rot, local.unsqueeze(-1)).squeeze(-1)

        camera_pos = local_to_world(camera_cfg.position_offset)
        camera_lookat = local_to_world(camera_cfg.lookat_offset)
        forward = camera_lookat - camera_pos
        forward = forward / torch.clamp(torch.norm(forward, dim=-1, keepdim=True), min=1e-8)
        up_offset = torch.as_tensor(
            camera_cfg.up_offset, dtype=self.datatype, device=self.device
        ).view(1, 3).expand(self.num_envs, -1)
        # calculate_camera_pose() treats up_offset as a direction vector, not
        # as a point relative to the mount-link origin. Match the renderer.
        up_hint = torch.matmul(mount_rot, up_offset.unsqueeze(-1)).squeeze(-1)
        right = torch.cross(forward, up_hint, dim=-1)
        right = right / torch.clamp(torch.norm(right, dim=-1, keepdim=True), min=1e-8)
        up = torch.cross(right, forward, dim=-1)

        target_vec = target_pos - camera_pos
        depth = torch.sum(target_vec * forward, dim=-1)
        safe_depth = torch.clamp(depth, min=1e-6)
        horizontal_tangent = torch.sum(target_vec * right, dim=-1) / safe_depth
        vertical_tangent = torch.sum(target_vec * up, dim=-1) / safe_depth
        tan_half_fov = math.tan(
            math.radians(float(camera_cfg.camera["fov"]) * 0.5)
        )
        visible = (
            (depth > 0.0)
            & (torch.abs(horizontal_tangent) <= tan_half_fov)
            & (torch.abs(vertical_tangent) <= tan_half_fov)
        )
        normalized_radius = torch.sqrt(
            horizontal_tangent.square() + vertical_tangent.square()
        ) / tan_half_fov
        self.camera_visible = visible
        self.camera_center_error = torch.clamp(normalized_radius, min=0.0, max=2.0)
        self.camera_horizontal_tangent = horizontal_tangent
        self.camera_vertical_tangent = vertical_tangent

    def _build_non_visual_state_observation(
        self,
        base_pos: torch.Tensor,
        base_quat: torch.Tensor,
        last_target_offset_command: torch.Tensor,
    ) -> torch.Tensor:
        dock_target_offset_world = self.desired_base_position - base_pos
        dock_target_offset_local = self._world_vector_to_base_local(
            dock_target_offset_world, base_quat
        )
        dock_target_distance = torch.norm(
            dock_target_offset_local, dim=-1, keepdim=True
        )
        base_linear_velocity_local = self._world_vector_to_base_local(
            self.base_linear_velocity, base_quat
        )
        base_angular_velocity_local = self._world_vector_to_base_local(
            self.base_angular_velocity, base_quat
        )
        # Attitude error as a rotation vector (expressed in the desired frame).
        attitude_error_quat = self._quaternion_multiply_wxyz(
            self._quaternion_conjugate_wxyz(self.desired_base_quat),
            base_quat,
        )
        attitude_error_vector = self._quaternion_to_rotation_vector_wxyz(
            attitude_error_quat
        )

        return torch.cat(
            [
                dock_target_offset_local,
                dock_target_distance,
                attitude_error_vector,
                base_linear_velocity_local,
                base_angular_velocity_local,
                last_target_offset_command,
            ],
            dim=-1,
        )

    def _update_goal_hold_count(self):
        if self.base_goal_hold_count is None:
            self.base_goal_hold_count = torch.zeros(
                self.num_envs, dtype=torch.int32, device=self.device
            )

        if self.dock_pos_error is None:
            return

        stable_goal_mask = (
            (self.dock_pos_error <= self.base_goal_band)
            & (self.dock_axial_position_error <= self.base_axial_position_band)
            & (self.dock_lateral_position_error <= self.base_lateral_position_band)
            & (self.dock_attitude_error <= self.base_attitude_band)
            & (self.base_linear_speed <= self.base_stop_speed_threshold)
            & (self.base_axial_speed <= self.base_stop_axial_speed_threshold)
            & (self.base_lateral_speed <= self.base_stop_lateral_speed_threshold)
            & (self.base_angular_speed <= self.base_stop_angular_speed_threshold)
        )
        self.base_goal_hold_count = torch.where(
            stable_goal_mask,
            self.base_goal_hold_count + 1,
            torch.zeros_like(self.base_goal_hold_count),
        )

    def _update_io_tensors(self):
        grasp_point_pos, grasp_point_quat = self._get_target_grasp_pose()
        self._sync_grasp_point_marker(grasp_point_pos, grasp_point_quat)
        base_pos, base_quat = self._get_base_pose()
        joint_qpos = self.satellite_manipulator.robot.get_qpos(
            qs_idx_local=self.satellite_manipulator.motors_qs
        )
        joint_qpos = _as_batched_tensor(
            joint_qpos, device=self.device, dtype=self.datatype, expected_last_dim=6
        )

        self.base_satellite_pose = torch.cat([base_pos, base_quat], dim=-1).to(
            dtype=self.datatype, device=self.device
        )
        self.target_grasp_pose = torch.cat([grasp_point_pos, grasp_point_quat], dim=-1).to(
            dtype=self.datatype, device=self.device
        )
        self.arm_joint_positions = joint_qpos.reshape(self.num_envs, -1)
        self.base_position = base_pos.to(dtype=self.datatype, device=self.device)
        # Bookkeeping required by the shared RLTask.initialize path (it stores a
        # planar reference for stage-2/full-task buffers). Stage-1 logic below
        # only ever uses the full 3-D pose.
        self.base_planar_position = self.base_position[:, :2]

        # The nominal base->target bearing defines the attitude the policy has
        # to hold; capture it from the reset pose the first time we run.
        if self.episode_start_base_quat is None:
            self.episode_start_base_quat = base_quat.detach().clone()
        if self.base_to_target_dir_nominal is None:
            nominal_bearing = grasp_point_pos - base_pos
            self.base_to_target_dir_nominal = nominal_bearing / torch.clamp(
                torch.norm(nominal_bearing, dim=-1, keepdim=True), min=1e-8
            )

        self._update_base_motion_metrics(base_pos, base_quat)
        if self.base_linear_velocity is None:
            self.base_linear_velocity = torch.zeros(
                (self.num_envs, 3), dtype=self.datatype, device=self.device
            )
            self.base_angular_velocity = torch.zeros(
                (self.num_envs, 3), dtype=self.datatype, device=self.device
            )
            self.base_linear_speed = torch.zeros(
                self.num_envs, dtype=self.datatype, device=self.device
            )
            self.base_angular_speed = torch.zeros(
                self.num_envs, dtype=self.datatype, device=self.device
            )

        last_target_offset_command = (
            self.base_target_offset_command
            if self.base_target_offset_command is not None
            else torch.zeros((self.num_envs, 6), dtype=self.datatype, device=self.device)
        )
        self.desired_base_position, self.desired_base_quat = self._compute_desired_base_pose(
            grasp_point_pos, grasp_point_quat
        )
        reward_goal_distance = (
            self.base_goal_threshold
            if self.reward_base_goal_threshold is None
            else self.reward_base_goal_threshold
        )
        (
            self.reward_desired_base_position,
            self.reward_desired_base_quat,
        ) = self._compute_desired_base_pose(
            grasp_point_pos,
            grasp_point_quat,
            goal_distance=reward_goal_distance,
        )

        if self.enable_visual_obs:
            self.state_observation = torch.cat(
                [
                    self.base_satellite_pose,
                    self.base_linear_velocity,
                    self.base_angular_velocity,
                    last_target_offset_command,
                ],
                dim=-1,
            )
            self.base_image_observation = self._capture_base_image_observation()
            self.image_observation = self.base_image_observation
            self.wrist_image_observation = None
            self.observation = {
                "state": self.state_observation,
                "image": self.base_image_observation,
            }
        else:
            self.state_observation = self._build_non_visual_state_observation(
                base_pos,
                base_quat,
                last_target_offset_command,
            )
            self.base_image_observation = None
            self.image_observation = None
            self.wrist_image_observation = None
            self.observation = self.state_observation

        self.action = (
            self.base_target_offset_command
            if self.base_target_offset_command is not None
            else torch.zeros((self.num_envs, 6), dtype=self.datatype, device=self.device)
        )
        self.base_alignment_error = torch.norm(
            grasp_point_pos - self.base_position, dim=-1
        )
        self.dock_pos_error = torch.norm(
            self.base_position - self.reward_desired_base_position,
            dim=-1,
        )
        dock_error_vector = self.reward_desired_base_position - self.base_position
        approach_axis = self.base_to_target_dir_nominal
        signed_axial_position_error = torch.sum(
            dock_error_vector * approach_axis, dim=-1
        )
        lateral_position_error_vector = dock_error_vector - (
            signed_axial_position_error.unsqueeze(-1) * approach_axis
        )
        self.dock_axial_position_error = torch.abs(signed_axial_position_error)
        self.dock_lateral_position_error = torch.norm(
            lateral_position_error_vector, dim=-1
        )
        signed_axial_speed = torch.sum(
            self.base_linear_velocity * approach_axis, dim=-1
        )
        lateral_velocity = self.base_linear_velocity - (
            signed_axial_speed.unsqueeze(-1) * approach_axis
        )
        self.base_axial_speed = torch.abs(signed_axial_speed)
        self.base_lateral_speed = torch.norm(lateral_velocity, dim=-1)
        self._compute_base_attitude_error()
        self._update_camera_visibility_metrics(grasp_point_pos)

        # Keep these populated for inherited reset/debug helpers.
        self.tcp_pose = torch.zeros((self.num_envs, 7), dtype=self.datatype, device=self.device)
        self.tcp_to_grasp_error = self.dock_pos_error.detach().clone()
        self.approach_alignment = torch.ones(
            self.num_envs, dtype=self.datatype, device=self.device
        )

        self._update_goal_hold_count()
        in_goal_band_np = (
            (self.dock_pos_error <= self.base_goal_band)
            & (self.dock_attitude_error <= self.base_attitude_band)
        ).detach().cpu().numpy()
        self.phase = np.where(
            in_goal_band_np,
            "base_hold",
            "base_approach",
        ).astype(object)

    def initialize(self) -> bool:
        result = super().initialize()
        if result:
            # Preserve the original scene pose as the fixed docking goal, then
            # replace the reset pose with the validated off-axis 10 m start.
            self.nominal_base_pos = self.initial_base_pos.detach().clone()
            self.nominal_base_quat = self.initial_base_quat.detach().clone()
            grasp_pos, _ = self._get_target_grasp_pose()
            fixed_pos, fixed_quat = self._fixed_stage1_start_pose(
                grasp_pos, self.nominal_base_pos, self.nominal_base_quat
            )
            self.initial_base_pos = fixed_pos.detach().clone()
            self.initial_base_quat = fixed_quat.detach().clone()
            self.satellite_manipulator.robot.set_qpos(
                torch.cat([fixed_pos, fixed_quat], dim=-1),
                qs_idx_local=list(range(7)),
                zero_velocity=True,
            )
            self.satellite_manipulator.update_state()
            self.prev_base_pos = fixed_pos.detach().clone()
            self.prev_base_quat = fixed_quat.detach().clone()

            # ParallelRLTask.initialize() creates the legacy planar command
            # buffer with shape (num_envs, 2). Replace it before rebuilding the
            # first Stage-1 observation; otherwise reset() returns a stale
            # 15-D state once even though the declared space is 19-D.
            self.base_target_offset_command = torch.zeros(
                (self.num_envs, self.base_action_dim),
                dtype=self.datatype,
                device=self.device,
            )
            self.last_action_tensor = self.base_target_offset_command.detach().clone()
            self._update_io_tensors()
            if self.state_observation.shape[-1] != self.state_observation_dim():
                raise RuntimeError(
                    "Stage-1 state observation dimension mismatch after initialization: "
                    f"got {self.state_observation.shape[-1]}, "
                    f"expected {self.state_observation_dim()}"
                )

            # The PID feasibility run showed that the stock arm servo permits
            # visible drift under base acceleration. Use the same physical
            # high-authority fixture here; no kinematic qpos writes occur while
            # stepping, so the free-floating base dynamics remain intact.
            fixture_dofs = list(self.satellite_manipulator.motors_dof) + list(
                self.satellite_manipulator.fingers_dof
            )
            self.satellite_manipulator.robot.set_dofs_kp(
                [20000.0] * len(fixture_dofs), dofs_idx_local=fixture_dofs
            )
            self.satellite_manipulator.robot.set_dofs_kv(
                [2000.0] * len(fixture_dofs), dofs_idx_local=fixture_dofs
            )
            self.satellite_manipulator.robot.set_dofs_force_range(
                [-1000.0] * len(fixture_dofs),
                [1000.0] * len(fixture_dofs),
                dofs_idx_local=fixture_dofs,
            )
            self.base_goal_hold_count = torch.zeros(
                self.num_envs, dtype=torch.int32, device=self.device
            )
            self.prev_base_alignment_error = self.base_alignment_error.detach().clone()
            self.prev_base_goal_error = self.dock_pos_error.detach().clone()
            self.prev_base_attitude_error = self.dock_attitude_error.detach().clone()
            self.prev_in_goal_band = (
                (self.dock_pos_error <= self.base_goal_band)
                & (self.dock_attitude_error <= self.base_attitude_band)
            ).detach().clone()
            self.last_action_tensor.zero_()
            self.base_target_offset_command.zero_()
            self.base_target_position_command = self.base_position.detach().clone()
            self.base_target_quat_command = self._get_base_pose()[1].detach().clone()
            self.prev_base_target_position_command = (
                self.base_target_position_command.detach().clone()
            )
            self.episode_start_base_pos = self._get_base_pose()[0].detach().clone()
            self.episode_start_base_quat = self._get_base_pose()[1].detach().clone()
            nominal_bearing = (
                self._get_target_grasp_pose()[0] - self.episode_start_base_pos
            )
            self.base_to_target_dir_nominal = nominal_bearing / torch.clamp(
                torch.norm(nominal_bearing, dim=-1, keepdim=True), min=1e-8
            )
            self.env_failed = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.last_step_reward = torch.zeros(
                self.num_envs, dtype=self.datatype, device=self.device
            )
            self._reset_stage1_episode_metrics()
        return result

    def _reset_stage1_episode_metrics(self, env_ids=None):
        """Clear per-episode reward sums and summary metrics."""
        for reward_attr in self._stage1_reward_attr_names():
            sums = self.episode_reward_sums[reward_attr]
            if env_ids is None:
                sums.zero_()
            else:
                sums[env_ids] = 0.0

        if env_ids is None:
            self.ever_in_goal_band.fill_(False)
            self.episode_min_dock_pos_error.fill_(float("inf"))
            self.episode_min_base_alignment_error.fill_(float("inf"))
            self.episode_min_attitude_error_deg.fill_(float("inf"))
            self.episode_max_hold_count.zero_()
            self.episode_camera_visible_steps.zero_()
            self.episode_camera_sample_count.zero_()
            self.episode_max_camera_center_error.zero_()
            return

        self.ever_in_goal_band[env_ids] = False
        self.episode_min_dock_pos_error[env_ids] = float("inf")
        self.episode_min_base_alignment_error[env_ids] = float("inf")
        self.episode_min_attitude_error_deg[env_ids] = float("inf")
        self.episode_max_hold_count[env_ids] = 0.0
        self.episode_camera_visible_steps[env_ids] = 0.0
        self.episode_camera_sample_count[env_ids] = 0.0
        self.episode_max_camera_center_error[env_ids] = 0.0

    def _compute_base_attitude_error(self):
        """Attitude error between the current base pose and the desired one.

        Returns the shortest-arc rotation vector (in the desired frame) that
        takes the desired attitude to the current attitude, together with its
        magnitude in radians.
        """
        desired_quat = (
            self.reward_desired_base_quat
            if self.reward_desired_base_quat is not None
            else self.desired_base_quat
        )
        if desired_quat is None:
            zeros = torch.zeros((self.num_envs, 3), dtype=self.datatype, device=self.device)
            self.base_attitude_error_vector = zeros
            self.dock_attitude_error = torch.zeros(
                self.num_envs, dtype=self.datatype, device=self.device
            )
            return self.base_attitude_error_vector, self.dock_attitude_error

        _, base_quat = self._get_base_pose()
        error_quat = self._quaternion_multiply_wxyz(
            self._quaternion_conjugate_wxyz(desired_quat),
            base_quat,
        )
        error_vector = self._quaternion_to_rotation_vector_wxyz(error_quat)
        self.base_attitude_error_vector = error_vector.detach().clone()
        self.dock_attitude_error = torch.norm(error_vector, dim=-1)
        return self.base_attitude_error_vector, self.dock_attitude_error

    def _action_to_base_target_offset(self, action: torch.Tensor) -> torch.Tensor:
        return torch.clamp(
            action,
            min=self.base_relative_action_low,
            max=self.base_relative_action_high,
        )

    def _current_pid_pose_setpoint(self) -> torch.Tensor:
        base_pos, base_quat = self._get_base_pose()
        base_euler = self.satellite_manipulator.pid.quaternion_to_euler(base_quat)
        return torch.cat([base_pos, base_euler], dim=-1)

    def _base_local_offset_to_world(self, local_offset: torch.Tensor) -> torch.Tensor:
        """Rotate a base-frame offset into the world frame."""
        base_pos, base_quat = self._get_base_pose()
        base_rot = as_rotation_matrix(base_quat, order="wxyz")
        world_offset = torch.matmul(
            base_rot, local_offset.unsqueeze(-1)
        ).squeeze(-1)
        return base_pos + world_offset

    def _apply_base_action(self, local_offset_action: torch.Tensor):
        if not hasattr(self.satellite_manipulator, "pid"):
            raise RuntimeError("Stage-1 base pose control requires a base PID backend.")

        local_offset_action = _as_batched_tensor(
            local_offset_action, device=self.device, dtype=self.datatype, expected_last_dim=6
        )
        target_offset_command = self._action_to_base_target_offset(local_offset_action)
        local_translation = target_offset_command[:, :3]
        local_rotation = target_offset_command[:, 3:]

        root_pos, root_quat = self._get_base_pose()
        target_root_pos = self._base_local_offset_to_world(local_translation)
        # Body-frame attitude increment: target = current * delta(action).
        target_root_quat = self._quaternion_multiply_wxyz(
            root_quat,
            self._rotation_vector_to_quaternion_wxyz(local_rotation),
        )
        setpoint = self._root_target_to_pid_link_setpoint(target_root_pos, target_root_quat)

        if hasattr(self.satellite_manipulator, "set_pid_enabled"):
            self.satellite_manipulator.set_pid_enabled(True)
        self.satellite_manipulator.pid.update_setpoint(setpoint)

        self.prev_base_target_position_command = (
            self.base_target_position_command.detach().clone()
            if self.base_target_position_command is not None
            else target_root_pos.detach().clone()
        )
        self.prev_base_target_quat_command = (
            self.base_target_quat_command.detach().clone()
            if self.base_target_quat_command is not None
            else target_root_quat.detach().clone()
        )
        self.base_target_offset_command = target_offset_command.detach().clone()
        self.base_target_position_command = target_root_pos.detach().clone()
        self.base_target_quat_command = target_root_quat.detach().clone()

    def _print_pid_trace(self):
        if not self.debug_pid_trace:
            return
        if self.debug_pid_trace_interval > 1 and self.step_count % self.debug_pid_trace_interval != 0:
            return
        if not hasattr(self.satellite_manipulator, "pid"):
            return

        env_idx = min(int(self.debug_pid_trace_env_idx), self.num_envs - 1)
        pid = self.satellite_manipulator.pid
        root_base_pos, root_base_quat = self._get_base_pose()
        setpoint = _as_batched_tensor(
            pid.setpoint, device=self.device, dtype=self.datatype, expected_last_dim=6
        )
        current_pos = _as_batched_tensor(
            getattr(pid, "_current_position", torch.zeros(3, device=self.device, dtype=self.datatype)),
            device=self.device,
            dtype=self.datatype,
            expected_last_dim=3,
        )
        current_orien = _as_batched_tensor(
            getattr(pid, "_current_orientation", torch.zeros(3, device=self.device, dtype=self.datatype)),
            device=self.device,
            dtype=self.datatype,
            expected_last_dim=3,
        )

        control_output = pid.input_reference()
        force = None
        torque = None
        if isinstance(control_output, dict):
            if control_output.get("position") is not None:
                force = _as_batched_tensor(
                    control_output["position"],
                    device=self.device,
                    dtype=self.datatype,
                    expected_last_dim=3,
                )
            if control_output.get("orientation") is not None:
                torque = _as_batched_tensor(
                    control_output["orientation"],
                    device=self.device,
                    dtype=self.datatype,
                    expected_last_dim=3,
                )

        pid_error = setpoint[:, :3] - current_pos
        pid_attitude_error = setpoint[:, 3:] - current_orien
        episode_delta_xyz = None
        if self.episode_start_base_pos is not None:
            episode_delta_xyz = root_base_pos - self.episode_start_base_pos

        def sample(tensor):
            if tensor is None:
                return None
            return [round(float(v), 5) for v in tensor[env_idx].detach().cpu().tolist()]

        print(
            "[STAGE1_PID_TRACE]",
            f"step={self.step_count}",
            f"env_step={int(self.env_step_count[env_idx].item()) if self.env_step_count is not None else 'NA'}",
            f"env={env_idx}",
            f"action_local_dxyz_drpy={sample(self.base_target_offset_command)}",
            f"target_root_world_xyz={sample(self.base_target_position_command)}",
            f"target_root_world_quat={sample(self.base_target_quat_command)}",
            f"root_base_xyz={sample(root_base_pos)}",
            f"episode_root_delta_xyz={sample(episode_delta_xyz)}",
            f"base_linear_vel={sample(self.base_linear_velocity)}",
            f"base_angular_vel={sample(self.base_angular_velocity)}",
            f"base_linear_speed={round(float(self.base_linear_speed[env_idx].item()), 6) if self.base_linear_speed is not None else 'NA'}",
            f"base_angular_speed={round(float(self.base_angular_speed[env_idx].item()), 6) if self.base_angular_speed is not None else 'NA'}",
            f"dock_pos_error={round(float(self.dock_pos_error[env_idx].item()), 6) if self.dock_pos_error is not None else 'NA'}",
            f"dock_attitude_error={round(float(self.dock_attitude_error[env_idx].item()), 6) if self.dock_attitude_error is not None else 'NA'}",
            f"pid_link_setpoint_xyzrpy={sample(setpoint)}",
            f"pid_current_xyz={sample(current_pos)}",
            f"pid_error_xyz={sample(pid_error)}",
            f"pid_current_rpy={sample(current_orien)}",
            f"pid_error_rpy={sample(pid_attitude_error)}",
            f"pid_force={sample(force)}",
            f"pid_torque={sample(torque)}",
            f"apply_link={self.satellite_manipulator.params['base']}",
            flush=True,
        )

    def apply_rl_action(self, action: torch.Tensor):
        action = _as_batched_tensor(
            action, device=self.device, dtype=self.datatype, expected_last_dim=6
        )
        if self.debug_fixed_base_action is not None:
            action = self.debug_fixed_base_action.unsqueeze(0).repeat(self.num_envs, 1)
        if action.shape[0] != self.num_envs:
            raise ValueError(
                f"Stage-1 action should have shape ({self.num_envs}, 6), got {tuple(action.shape)}"
            )

        target_offset_action = self._action_to_base_target_offset(action)
        self.last_action_tensor = target_offset_action.detach().clone()
        self._apply_base_action(target_offset_action)

        if self.joint_reference is not None:
            self.satellite_manipulator.control_joint_pos(self.joint_reference)
        self.last_gripper_command = torch.full(
            (self.num_envs,),
            self.gripper_open_value,
            dtype=self.datatype,
            device=self.device,
        )
        self.satellite_manipulator.control_gripper(self.last_gripper_command)

    def reward(self) -> torch.Tensor:
        if self.dock_pos_error is None or self.base_alignment_error is None:
            return torch.zeros(self.num_envs, dtype=self.datatype, device=self.device)

        goal_error = self.dock_pos_error
        attitude_error = self.dock_attitude_error
        in_goal_band = (goal_error <= self.base_goal_band) & (
            attitude_error <= self.base_attitude_band
        )
        slow_zone_weight = _slow_zone_proximity_weight(
            goal_error,
            self.base_slow_zone_radius,
            self.base_goal_band,
        )
        attitude_precision_weight = _slow_zone_proximity_weight(
            attitude_error,
            self.base_precision_attitude_radius,
            self.base_attitude_band,
        )

        if self.prev_base_goal_error is None:
            goal_error_progress = torch.zeros_like(goal_error)
        else:
            goal_error_progress = self.prev_base_goal_error - goal_error
        if self.prev_base_attitude_error is None:
            attitude_error_progress = torch.zeros_like(attitude_error)
        else:
            attitude_error_progress = self.prev_base_attitude_error - attitude_error
        self.prev_base_goal_error = goal_error.detach().clone()
        self.prev_base_attitude_error = attitude_error.detach().clone()
        self.prev_base_alignment_error = self.base_alignment_error.detach().clone()

        zero_reward = torch.zeros_like(goal_error)

        self.reward_goal_progress = (
            self.base_goal_error_progress_reward_scale * goal_error_progress
        )
        self.reward_attitude_progress = (
            self.base_attitude_error_progress_reward_scale * attitude_error_progress
        )
        self.reward_goal_error = -self.base_goal_error_penalty_scale * goal_error
        self.reward_attitude_error = (
            -self.base_attitude_error_penalty_scale * attitude_error
        )
        if self.camera_visible is None:
            self.reward_camera_out_of_view = zero_reward.clone()
        else:
            self.reward_camera_out_of_view = _camera_shaping_reward(
                self.camera_visible,
                self.camera_center_error,
                self.camera_center_reward_scale,
                self.camera_edge_penalty_scale,
                self.camera_out_of_view_penalty,
            )
        # The previous -4 * goal_error term switched on abruptly at 0.30 m and
        # made stopping just outside the slow zone better than entering it.
        # Keep this legacy metric at zero so existing TensorBoard dashboards
        # remain compatible without reintroducing that reward discontinuity.
        self.reward_slow_zone_error = zero_reward.clone()

        self.reward_near_goal_speed = zero_reward.clone()
        self.reward_speed = zero_reward.clone()
        self.reward_overspeed = zero_reward.clone()
        self.reward_terminal_speed = zero_reward.clone()
        self.reward_lateral_speed = zero_reward.clone()
        self.reward_lateral_position = _lateral_position_reward(
            self.dock_lateral_position_error,
            goal_error,
            self.lateral_position_penalty_scale,
            self.lateral_position_near_goal_multiplier,
            self.base_slow_zone_radius,
            self.base_goal_band,
        )
        self.desired_closing_speed = _desired_closing_speed(
            goal_error,
            self.base_closing_speed_gain,
            self.base_cruise_speed,
            slow_zone_radius=self.base_envelope_brake_end_error,
            goal_band_radius=self.base_goal_band,
            braking_accel=self.base_guidance_braking_accel,
            precision_speed=self.base_guidance_precision_speed,
            terminal_braking_accel=self.base_terminal_braking_accel,
        )
        self.hard_closing_speed_cap = _closing_speed_hard_cap(goal_error)
        self.lateral_speed_limit = _distance_interpolated_limit(
            goal_error,
            (
                (0.05, 0.010),
                (0.10, 0.020),
                (0.33, 0.050),
                (1.50, 0.080),
                (3.00, 0.150),
            ),
        )
        attitude_limit = _distance_interpolated_limit(
            goal_error,
            (
                (0.05, 0.030),
                (0.10, math.radians(2.0)),
                (0.33, math.radians(5.0)),
                (1.50, math.radians(10.0)),
                (3.00, math.radians(20.0)),
            ),
        )
        self.angular_speed_limit = _distance_interpolated_limit(
            goal_error,
            (
                (0.05, 0.010),
                (0.10, 0.015),
                (0.33, 0.050),
                (1.50, 0.080),
                (3.00, 0.120),
            ),
        )
        self.closing_speed = zero_reward.clone()
        self.closing_speed_overspeed = zero_reward.clone()
        self.lateral_speed = zero_reward.clone()
        self.speed_tracking_gate = zero_reward.clone()
        self.reward_away_speed = zero_reward.clone()
        if self.base_linear_velocity is not None:
            reward_goal_position = (
                self.reward_desired_base_position
                if self.reward_desired_base_position is not None
                else self.desired_base_position
            )
            goal_vec = reward_goal_position - self.base_position
            goal_dir = goal_vec / torch.clamp(goal_error.unsqueeze(-1), min=1e-6)
            self.closing_speed = torch.sum(
                self.base_linear_velocity * goal_dir,
                dim=-1,
            )
            lateral_velocity = self.base_linear_velocity - (
                self.closing_speed.unsqueeze(-1) * goal_dir
            )
            self.lateral_speed = torch.norm(lateral_velocity, dim=-1)
            self.speed_tracking_gate = _speed_tracking_gate(
                attitude_error,
                self.lateral_speed,
                attitude_limit,
                self.lateral_speed_limit,
            )
            self.reward_speed = _dense_speed_tracking_reward(
                self.closing_speed,
                self.desired_closing_speed,
                self.speed_tracking_gate,
                self.closing_speed_tracking_reward_scale,
                self.closing_speed_tracking_normalization_floor,
            )
            self.closing_speed_overspeed = torch.clamp(
                self.closing_speed - self.hard_closing_speed_cap,
                min=0.0,
            )
            self.reward_overspeed = -(
                self.closing_speed_overspeed_penalty_scale
                * self.closing_speed_overspeed.square()
            )
            lateral_overspeed = torch.clamp(
                self.lateral_speed - self.lateral_speed_limit,
                min=0.0,
            )
            self.reward_lateral_speed = -(
                self.lateral_speed_penalty_scale * self.lateral_speed.square()
                + self.lateral_overspeed_penalty_scale
                * lateral_overspeed.square()
            )

            away_speed = torch.clamp(-self.closing_speed, min=0.0)
            self.reward_away_speed = -self.away_speed_penalty_scale * away_speed
            self.reward_away_speed = self.reward_away_speed - (
                self.slow_zone_away_speed_penalty_scale
                * slow_zone_weight
                * away_speed
            )

        if self.base_linear_speed is not None:
            # Squared terminal damping is deliberately mild at the nominal
            # 0.08 m/s precision speed, but becomes decisive as the reference
            # reaches zero.  This avoids recreating the old "stop outside the
            # goal band" local optimum caused by a large linear speed cost.
            self.reward_terminal_speed = -(
                self.near_goal_speed_penalty_scale
                * slow_zone_weight
                * self.base_linear_speed.square()
            )

        self.reward_angular_speed = zero_reward.clone()
        if self.base_angular_speed is not None:
            angular_overspeed = torch.clamp(
                self.base_angular_speed - self.angular_speed_limit,
                min=0.0,
            )
            self.reward_angular_speed = -(
                self.base_angular_speed_penalty_scale * self.base_angular_speed
                + self.angular_overspeed_penalty_scale
                * angular_overspeed.square()
            )

        reward_goal_threshold = (
            self.base_goal_threshold
            if self.reward_base_goal_threshold is None
            else self.reward_base_goal_threshold
        )
        too_close_error = torch.clamp(
            (float(reward_goal_threshold) - self.base_goal_band)
            - self.base_alignment_error,
            min=0.0,
        )
        self.reward_too_close = -self.too_close_penalty_scale * too_close_error

        if self.prev_in_goal_band is None:
            entered_goal_band = in_goal_band
            left_goal_band = torch.zeros_like(in_goal_band)
        else:
            entered_goal_band = in_goal_band & (~self.prev_in_goal_band)
            left_goal_band = (~in_goal_band) & self.prev_in_goal_band

        previously_entered_goal_band = (
            self.ever_in_goal_band
            if self.ever_in_goal_band is not None
            else torch.zeros_like(in_goal_band)
        )
        first_goal_band_entry = _first_goal_band_entry(
            entered_goal_band,
            previously_entered_goal_band,
        )
        self.reward_goal_band_entry = torch.where(
            first_goal_band_entry,
            torch.full_like(zero_reward, self.goal_band_entry_bonus),
            zero_reward,
        )
        self.reward_goal_band_leave = -torch.where(
            left_goal_band,
            torch.full_like(zero_reward, self.goal_band_leave_penalty),
            zero_reward,
        )

        stopped_in_goal = (
            in_goal_band
            & (self.dock_axial_position_error <= self.base_axial_position_band)
            & (self.dock_lateral_position_error <= self.base_lateral_position_band)
            & (self.base_linear_speed <= self.base_stop_speed_threshold)
            & (self.base_axial_speed <= self.base_stop_axial_speed_threshold)
            & (self.base_lateral_speed <= self.base_stop_lateral_speed_threshold)
            & (self.base_angular_speed <= self.base_stop_angular_speed_threshold)
        )
        self.reward_goal_band_hold = torch.where(
            in_goal_band,
            torch.full_like(zero_reward, self.goal_band_hold_bonus),
            zero_reward,
        )
        self.reward_pose_precision = (
            self.pose_precision_reward_scale
            * slow_zone_weight
            * attitude_precision_weight
        )
        self.reward_goal_precision = _goal_precision_reward(
            goal_error,
            self.goal_precision_radius,
            self.base_goal_band,
            self.goal_precision_reward_scale,
        )
        self.reward_stable_hold = torch.where(
            stopped_in_goal,
            torch.full_like(zero_reward, self.stable_hold_bonus),
            zero_reward,
        )

        self.prev_in_goal_band = in_goal_band.detach().clone()
        if self.ever_in_goal_band is None:
            self.ever_in_goal_band = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        self.ever_in_goal_band = (
            self.ever_in_goal_band | in_goal_band.detach().clone()
        )

        if self.last_action_tensor is not None:
            target_pos = (
                self.base_target_position_command
                if self.base_target_position_command is not None
                else self.base_position
            )
            target_pos_jump = torch.zeros_like(self.base_alignment_error)
            if self.prev_base_target_position_command is not None:
                target_pos_jump = torch.norm(
                    target_pos - self.prev_base_target_position_command,
                    dim=-1,
                )
            target_attitude_jump = torch.zeros_like(target_pos_jump)
            if (
                self.base_target_quat_command is not None
                and self.prev_base_target_quat_command is not None
            ):
                jump_quat = self._quaternion_multiply_wxyz(
                    self._quaternion_conjugate_wxyz(
                        self.prev_base_target_quat_command
                    ),
                    self.base_target_quat_command,
                )
                target_attitude_jump = torch.norm(
                    self._quaternion_to_rotation_vector_wxyz(jump_quat), dim=-1
                )
            target_jump = target_pos_jump + target_attitude_jump
            target_to_goal = torch.norm(
                target_pos
                - (
                    self.reward_desired_base_position
                    if self.reward_desired_base_position is not None
                    else self.desired_base_position
                ),
                dim=-1,
            )
            target_attitude_to_goal = torch.zeros_like(target_to_goal)
            if self.base_target_quat_command is not None:
                reward_desired_quat = (
                    self.reward_desired_base_quat
                    if self.reward_desired_base_quat is not None
                    else self.desired_base_quat
                )
                target_error_quat = self._quaternion_multiply_wxyz(
                    self._quaternion_conjugate_wxyz(reward_desired_quat),
                    self.base_target_quat_command,
                )
                target_attitude_to_goal = torch.norm(
                    self._quaternion_to_rotation_vector_wxyz(target_error_quat),
                    dim=-1,
                )
            self.reward_action = -self.base_action_penalty_scale * target_jump
            # Reward whether the commanded PID target improves on the current
            # pose, avoiding the large unavoidable baseline at a distant start.
            self.reward_target_position = (
                self.base_target_position_progress_reward_scale
                * (goal_error - target_to_goal)
            )
            self.reward_target_attitude = (
                self.base_target_attitude_progress_reward_scale
                * (attitude_error - target_attitude_to_goal)
            )
            # Once the base is inside the braking zone, explicitly prefer a
            # commanded PID attitude that is close to the docking attitude.
            # The progress term alone becomes nearly indifferent when the
            # current attitude has already plateaued a few degrees away.
            self.reward_target_attitude = self.reward_target_attitude - (
                self.slow_zone_target_attitude_penalty_scale
                * slow_zone_weight
                * target_attitude_to_goal
            )
            self.reward_slow_zone_target = -(
                self.slow_zone_target_to_goal_penalty_scale
                * slow_zone_weight
                * target_to_goal
            )
        else:
            self.reward_action = zero_reward.clone()
            self.reward_target_position = zero_reward.clone()
            self.reward_target_attitude = zero_reward.clone()
            self.reward_slow_zone_target = zero_reward.clone()

        self.reward_success = torch.where(
            self.is_success(),
            torch.full_like(zero_reward, self.success_bonus),
            zero_reward,
        )
        self.reward_failure = -torch.where(
            self.is_failure(),
            torch.full_like(zero_reward, self.failure_penalty),
            zero_reward,
        )
        self.reward_time = -torch.where(
            self.is_success(),
            zero_reward,
            torch.full_like(zero_reward, self.time_penalty),
        )

        reward = (
            self.reward_goal_progress
            + self.reward_attitude_progress
            + self.reward_goal_error
            + self.reward_attitude_error
            + self.reward_camera_out_of_view
            + self.reward_slow_zone_error
            + self.reward_speed
            + self.reward_overspeed
            + self.reward_terminal_speed
            + self.reward_lateral_speed
            + self.reward_lateral_position
            + self.reward_angular_speed
            + self.reward_away_speed
            + self.reward_too_close
            + self.reward_goal_band_entry
            + self.reward_goal_band_leave
            + self.reward_goal_band_hold
            + self.reward_pose_precision
            + self.reward_goal_precision
            + self.reward_stable_hold
            + self.reward_near_goal_speed
            + self.reward_action
            + self.reward_target_position
            + self.reward_target_attitude
            + self.reward_slow_zone_target
            + self.reward_success
            + self.reward_failure
            + self.reward_time
        )

        for reward_attr in self._stage1_reward_attr_names():
            self.episode_reward_sums[reward_attr] += getattr(self, reward_attr)
        self._update_episode_summaries()

        return reward.to(dtype=self.datatype, device=self.device)

    def _update_episode_summaries(self):
        """Track best-so-far metrics for the episode currently in progress.

        Mirrors the stage-2 summary bookkeeping: the trainer reads these keys
        from ``get_info`` when an episode finishes, so TensorBoard shows the
        per-episode extrema instead of a noisy per-step value.
        """
        if self.dock_pos_error is not None:
            self.episode_min_dock_pos_error = torch.minimum(
                self.episode_min_dock_pos_error, self.dock_pos_error
            )
        if self.base_alignment_error is not None:
            self.episode_min_base_alignment_error = torch.minimum(
                self.episode_min_base_alignment_error, self.base_alignment_error
            )
        if self.dock_attitude_error is not None:
            self.episode_min_attitude_error_deg = torch.minimum(
                self.episode_min_attitude_error_deg,
                torch.rad2deg(self.dock_attitude_error),
            )
        if self.base_goal_hold_count is not None:
            self.episode_max_hold_count = torch.maximum(
                self.episode_max_hold_count,
                self.base_goal_hold_count.to(dtype=self.datatype),
            )
        if self.camera_visible is not None:
            self.episode_camera_visible_steps += self.camera_visible.to(self.datatype)
            self.episode_camera_sample_count += 1.0
        if self.camera_center_error is not None:
            self.episode_max_camera_center_error = torch.maximum(
                self.episode_max_camera_center_error, self.camera_center_error
            )

    def step(self, dt: float = None, action: Optional[torch.Tensor] = None) -> bool:
        if self.status != TaskStatus.RUNNING:
            return False

        timing_started = self._timing_start() if self.timing_profile else None
        try:
            if action is not None:
                self.apply_rl_action(action)
            else:
                if self.joint_reference is not None:
                    self.satellite_manipulator.control_joint_pos(self.joint_reference)
                self.satellite_manipulator.control_gripper(self.last_gripper_command)
            if timing_started is not None:
                timing_started = self._timing_lap("action", timing_started)

            if timing_started is None:
                for decimation_idx in range(self.base_control_decimation):
                    self.satellite_manipulator.step()
                    if decimation_idx == 0:
                        self._print_pid_trace()
                    self.target_object.step()
                    self.gsim.step()
            else:
                for decimation_idx in range(self.base_control_decimation):
                    self.satellite_manipulator.step()
                    if decimation_idx == 0:
                        self._print_pid_trace()
                    timing_started = self._timing_lap(
                        "manipulator_step", timing_started
                    )
                    self.target_object.step()
                    timing_started = self._timing_lap("target_step", timing_started)
                    self.gsim.step()
                    timing_started = self._timing_lap("genesis_step", timing_started)
            self._update_io_tensors()
            if timing_started is not None:
                timing_started = self._timing_lap(
                    "state_observation", timing_started
                )

            reward = self.reward()
            self.last_step_reward = reward.detach().clone()
            self.total_reward = self.total_reward + reward
            self.step_count += 1
            self.env_step_count += 1
            self.env_episode_return += reward

            success_mask = self.is_success()
            failure_mask = self.is_failure()
            self.success = success_mask
            self.env_failed = failure_mask.detach().clone()
            truncated_mask = self.env_step_count >= self.max_steps
            terminated_mask = success_mask | failure_mask
            self.env_done = terminated_mask.detach().clone()
            self.env_truncated = truncated_mask.detach().clone()
            self.last_done_mask = self.env_done.detach().clone()
            self.last_truncated_mask = self.env_truncated.detach().clone()
            if timing_started is not None:
                timing_started = self._timing_lap(
                    "reward_termination", timing_started
                )

            all_success = bool(torch.all(success_mask).item())
            if all_success:
                if timing_started is not None:
                    self._timing_lap("status_checks", timing_started)
                self.status = TaskStatus.SUCCEED
                return False

            all_truncated = bool(torch.all(truncated_mask).item())
            if all_truncated:
                if timing_started is not None:
                    self._timing_lap("status_checks", timing_started)
                self.status = TaskStatus.COMPLETED
                return False

            all_terminated = bool(torch.all(terminated_mask).item())
            if timing_started is not None:
                self._timing_lap("status_checks", timing_started)
            if all_terminated:
                self.status = TaskStatus.COMPLETED
                return False

            return True
        except Exception as e:
            self.logger.error(f"Stage-1 step error: {e}")
            self.status = TaskStatus.FAILED
            return False

    def is_success(self):
        if self.dock_pos_error is None or self.base_goal_hold_count is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        in_goal_band = (
            (self.dock_pos_error <= self.base_goal_band)
            & (self.dock_axial_position_error <= self.base_axial_position_band)
            & (self.dock_lateral_position_error <= self.base_lateral_position_band)
            & (self.dock_attitude_error <= self.base_attitude_band)
        )
        return (
            in_goal_band
            & (self.base_linear_speed <= self.base_stop_speed_threshold)
            & (self.base_axial_speed <= self.base_stop_axial_speed_threshold)
            & (self.base_lateral_speed <= self.base_stop_lateral_speed_threshold)
            & (self.base_angular_speed <= self.base_stop_angular_speed_threshold)
            & (self.base_goal_hold_count >= self.success_hold_steps)
        )

    def is_failure(self):
        if self.dock_pos_error is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        runaway = self.dock_pos_error > self.base_runaway_distance_threshold
        if self.base_linear_speed is not None:
            runaway = runaway | (
                self.base_linear_speed > self.base_runaway_speed_threshold
            )
        if self.base_angular_speed is not None:
            runaway = runaway | (
                self.base_angular_speed > self.base_runaway_angular_speed_threshold
            )

        attitude_failure = (
            self.dock_attitude_error is not None
            and self.base_attitude_failure_threshold is not None
        )
        if attitude_failure:
            attitude_failure = (
                self.dock_attitude_error > self.base_attitude_failure_threshold
            )
        else:
            attitude_failure = torch.zeros_like(runaway)
        return runaway | attitude_failure

    def reset_done_envs(self, env_ids=None) -> bool:
        # The inherited reset writes the planar projection into the base target
        # command buffers. Stage-1 stores full 6-DoF commands there, so hide
        # them from the parent and restore them afterwards.
        stashed_commands = (
            self.base_target_offset_command,
            self.base_target_position_command,
            self.prev_base_target_position_command,
        )
        self.base_target_offset_command = None
        self.base_target_position_command = None
        self.prev_base_target_position_command = None
        try:
            result = super().reset_done_envs(env_ids=env_ids)
        finally:
            (
                self.base_target_offset_command,
                self.base_target_position_command,
                self.prev_base_target_position_command,
            ) = stashed_commands
        if result:
            if env_ids is None:
                env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            else:
                env_ids = torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)
            if self.base_goal_hold_count is not None and env_ids.numel() > 0:
                self.base_goal_hold_count[env_ids] = 0
            if self.prev_base_alignment_error is not None and env_ids.numel() > 0:
                self.prev_base_alignment_error[env_ids] = self.base_alignment_error[env_ids]
            if self.prev_base_goal_error is not None and env_ids.numel() > 0:
                self.prev_base_goal_error[env_ids] = self.dock_pos_error[env_ids]
            if self.prev_base_attitude_error is not None and env_ids.numel() > 0:
                self.prev_base_attitude_error[env_ids] = self.dock_attitude_error[env_ids]
            if self.prev_in_goal_band is not None and env_ids.numel() > 0:
                self.prev_in_goal_band[env_ids] = (
                    (self.dock_pos_error[env_ids] <= self.base_goal_band)
                    & (self.dock_attitude_error[env_ids] <= self.base_attitude_band)
                )
            if self.last_action_tensor is not None and env_ids.numel() > 0:
                self.last_action_tensor[env_ids] = 0.0
            if self.base_target_offset_command is not None and env_ids.numel() > 0:
                self.base_target_offset_command[env_ids] = 0.0
            if self.base_target_position_command is not None and env_ids.numel() > 0:
                self.base_target_position_command[env_ids] = self.base_position[env_ids]
            if self.prev_base_target_position_command is not None and env_ids.numel() > 0:
                self.prev_base_target_position_command[env_ids] = self.base_position[env_ids]
            if self.base_target_quat_command is not None and env_ids.numel() > 0:
                self.base_target_quat_command[env_ids] = self._get_base_pose()[1][env_ids]
            if self.prev_base_target_quat_command is not None and env_ids.numel() > 0:
                self.prev_base_target_quat_command[env_ids] = self._get_base_pose()[1][env_ids]
            if self.episode_start_base_pos is not None and env_ids.numel() > 0:
                self.episode_start_base_pos[env_ids] = self._get_base_pose()[0][env_ids].detach().clone()
            if self.episode_start_base_quat is not None and env_ids.numel() > 0:
                self.episode_start_base_quat[env_ids] = self._get_base_pose()[1][env_ids].detach().clone()
            if self.base_to_target_dir_nominal is not None and env_ids.numel() > 0:
                nominal_bearing = (
                    self._get_target_grasp_pose()[0][env_ids]
                    - self._get_base_pose()[0][env_ids]
                )
                self.base_to_target_dir_nominal[env_ids] = nominal_bearing / torch.clamp(
                    torch.norm(nominal_bearing, dim=-1, keepdim=True), min=1e-8
                )
            if self.last_step_reward is not None and env_ids.numel() > 0:
                self.last_step_reward[env_ids] = 0.0
            if self.base_attitude_error_vector is not None and env_ids.numel() > 0:
                self.base_attitude_error_vector[env_ids] = 0.0
            if self.base_linear_velocity is not None and env_ids.numel() > 0:
                self.base_linear_velocity[env_ids] = 0.0
            if self.base_angular_velocity is not None and env_ids.numel() > 0:
                self.base_angular_velocity[env_ids] = 0.0
            if self.prev_base_pos is not None and env_ids.numel() > 0:
                self.prev_base_pos[env_ids] = self._get_base_pose()[0][env_ids]
            if self.prev_base_quat is not None and env_ids.numel() > 0:
                self.prev_base_quat[env_ids] = self._get_base_pose()[1][env_ids]
            if self.env_failed is not None and env_ids.numel() > 0:
                self.env_failed[env_ids] = False
            if env_ids.numel() > 0:
                self._reset_stage1_episode_metrics(env_ids)
        return result

    def get_info(self) -> List[Dict[str, Any]]:
        reward_desired = (
            self.reward_desired_base_position
            if self.reward_desired_base_position is not None
            else self.desired_base_position
        )
        zeros = torch.zeros(
            self.num_envs, dtype=self.datatype, device=self.device
        )
        zeros_xyz = torch.zeros(
            (self.num_envs, 3), dtype=self.datatype, device=self.device
        )
        dock_attitude_error = (
            self.dock_attitude_error
            if self.dock_attitude_error is not None
            else zeros
        )
        base_attitude_error = (
            self.base_attitude_error_vector
            if self.base_attitude_error_vector is not None
            else zeros_xyz
        )
        base_linear_velocity = (
            self.base_linear_velocity
            if self.base_linear_velocity is not None
            else zeros_xyz
        )

        columns = [
            ("base_alignment_error", self.base_alignment_error),
            ("dock_pos_error", self.dock_pos_error),
            ("desired_base_x", reward_desired[:, 0]),
            ("desired_base_y", reward_desired[:, 1]),
            ("desired_base_z", reward_desired[:, 2]),
            ("policy_desired_base_x", self.desired_base_position[:, 0]),
            ("policy_desired_base_y", self.desired_base_position[:, 1]),
            ("policy_desired_base_z", self.desired_base_position[:, 2]),
            ("base_linear_speed", self.base_linear_speed),
            ("base_angular_speed", self.base_angular_speed),
            ("base_axial_speed", self.base_axial_speed),
            ("base_lateral_speed", self.base_lateral_speed),
            ("dock_axial_position_error", self.dock_axial_position_error),
            ("dock_lateral_position_error", self.dock_lateral_position_error),
            (
                "desired_closing_speed",
                self.desired_closing_speed
                if self.desired_closing_speed is not None
                else zeros,
            ),
            (
                "closing_speed",
                self.closing_speed if self.closing_speed is not None else zeros,
            ),
            (
                "hard_closing_speed_cap",
                self.hard_closing_speed_cap
                if self.hard_closing_speed_cap is not None
                else zeros,
            ),
            (
                "closing_speed_overspeed",
                self.closing_speed_overspeed
                if self.closing_speed_overspeed is not None
                else zeros,
            ),
            (
                "lateral_speed",
                self.lateral_speed if self.lateral_speed is not None else zeros,
            ),
            (
                "lateral_speed_limit",
                self.lateral_speed_limit
                if self.lateral_speed_limit is not None
                else zeros,
            ),
            (
                "angular_speed_limit",
                self.angular_speed_limit
                if self.angular_speed_limit is not None
                else zeros,
            ),
            (
                "speed_tracking_gate",
                self.speed_tracking_gate
                if self.speed_tracking_gate is not None
                else zeros,
            ),
            ("dock_attitude_error", dock_attitude_error),
            ("dock_attitude_error_deg", torch.rad2deg(dock_attitude_error)),
            (
                "base_goal_hold_count",
                self.base_goal_hold_count
                if self.base_goal_hold_count is not None
                else zeros,
            ),
            ("ever_in_goal_band", self.ever_in_goal_band),
            ("camera_visible", self.camera_visible),
            ("camera_center_error", self.camera_center_error),
            ("base_attitude_error_x", base_attitude_error[:, 0]),
            ("base_attitude_error_y", base_attitude_error[:, 1]),
            ("base_attitude_error_z", base_attitude_error[:, 2]),
            ("base_linear_velocity_x", base_linear_velocity[:, 0]),
            ("base_linear_velocity_y", base_linear_velocity[:, 1]),
            ("base_linear_velocity_z", base_linear_velocity[:, 2]),
            ("failure", self.env_failed if self.env_failed is not None else zeros),
            ("success", self.success),
            ("episode_min_dock_pos_error", self.episode_min_dock_pos_error),
            (
                "episode_min_base_alignment_error",
                self.episode_min_base_alignment_error,
            ),
            (
                "episode_min_attitude_error_deg",
                self.episode_min_attitude_error_deg,
            ),
            ("episode_max_hold_count", self.episode_max_hold_count),
            (
                "episode_camera_visible_fraction",
                self.episode_camera_visible_steps
                / torch.clamp(self.episode_camera_sample_count, min=1.0),
            ),
            (
                "episode_max_camera_center_error",
                self.episode_max_camera_center_error,
            ),
        ]
        reward_attrs = self._stage1_reward_attr_names()
        columns.extend(
            (reward_attr, getattr(self, reward_attr))
            for reward_attr in reward_attrs
        )
        columns.extend(
            (
                f"episode_{reward_attr}",
                self.episode_reward_sums[reward_attr],
            )
            for reward_attr in reward_attrs
        )

        # One device transfer replaces thousands of scalar .item() calls while
        # preserving the exact per-environment info dictionaries.
        column_names = [name for name, _ in columns]
        values_cpu = (
            torch.stack(
                [value.to(dtype=self.datatype) for _, value in columns], dim=-1
            )
            .detach()
            .cpu()
            .numpy()
        )
        bool_keys = {"ever_in_goal_band", "camera_visible", "failure", "success"}
        int_keys = {"base_goal_hold_count"}
        base_goal_distance = float(self.base_goal_threshold)
        reward_goal_distance = float(
            self.base_goal_threshold
            if self.reward_base_goal_threshold is None
            else self.reward_base_goal_threshold
        )

        infos: List[Dict[str, Any]] = []
        for env_idx, row in enumerate(values_cpu):
            info = {
                name: (
                    bool(row[column_idx])
                    if name in bool_keys
                    else int(row[column_idx])
                    if name in int_keys
                    else float(row[column_idx])
                )
                for column_idx, name in enumerate(column_names)
            }
            info.update(
                {
                    "phase": str(self.phase[env_idx]),
                    "stage1_base_goal_distance": base_goal_distance,
                    "stage1_reward_goal_distance": reward_goal_distance,
                }
            )
            infos.append(info)
        return infos


if gym is not None and spaces is not None:

    class ParallelStage1BaseEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(
            self,
            target_asset_name: str = "starlink",
            satellite_manipulator_id: str = "franka_merge",
            target_satellite_id: str | None = None,
            num_envs: int = 4,
            env_spacing=None,
            n_envs_per_row=None,
            center_envs_at_origin: bool = None,
            enable_visual_obs: bool = True,
            image_shape: Sequence[int] = (3, 84, 84),
            normalize_images: bool = False,
            enable_target_relative_obs: Optional[bool] = None,
            target_position_noise: bool = False,
            target_position_noise_range=(0.03, 0.03, 0.02),
            timing_profile: bool = False,
            timing_profile_interval: int = 100,
            enable_camera_recording: bool = True,
        ):
            super().__init__()
            self.task = ParallelStage1BaseTask(
                target_asset_name=target_asset_name,
                satellite_manipulator_id=satellite_manipulator_id,
                target_satellite_id=target_satellite_id,
                num_envs=num_envs,
                env_spacing=env_spacing,
                n_envs_per_row=n_envs_per_row,
                center_envs_at_origin=center_envs_at_origin,
                enable_visual_obs=enable_visual_obs,
                image_shape=image_shape,
                normalize_images=normalize_images,
                enable_target_relative_obs=enable_target_relative_obs,
                target_position_noise=target_position_noise,
                target_position_noise_range=target_position_noise_range,
                timing_profile=timing_profile,
                timing_profile_interval=timing_profile_interval,
                enable_camera_recording=enable_camera_recording,
            )
            self.num_envs = self.task.num_envs
            self.state_dim = self.task.state_observation_dim()
            self.action_dim = self.task.base_action_dim

            if self.task.enable_visual_obs:
                image_low = 0.0 if self.task.normalize_images else 0
                image_high = 1.0 if self.task.normalize_images else 255
                image_dtype = np.float32 if self.task.normalize_images else np.uint8
                self.single_observation_space = spaces.Dict(
                    {
                        "state": spaces.Box(
                            low=-float("inf"),
                            high=float("inf"),
                            shape=(self.state_dim,),
                            dtype=np.float32,
                        ),
                        "image": spaces.Box(
                            low=image_low,
                            high=image_high,
                            shape=tuple(self.task.image_shape),
                            dtype=image_dtype,
                        ),
                    }
                )
                self.observation_space = spaces.Dict(
                    {
                        "state": spaces.Box(
                            low=-float("inf"),
                            high=float("inf"),
                            shape=(self.num_envs, self.state_dim),
                            dtype=np.float32,
                        ),
                        "image": spaces.Box(
                            low=image_low,
                            high=image_high,
                            shape=(self.num_envs, *tuple(self.task.image_shape)),
                            dtype=image_dtype,
                        ),
                    }
                )
            else:
                self.single_observation_space = spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(self.state_dim,),
                    dtype=np.float32,
                )
                self.observation_space = spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(self.num_envs, self.state_dim),
                    dtype=np.float32,
                )

            action_low = (
                self.task.base_relative_action_low.detach().cpu().numpy().astype(np.float32)
            )
            action_high = (
                self.task.base_relative_action_high.detach().cpu().numpy().astype(np.float32)
            )
            self.single_action_space = spaces.Box(
                low=action_low,
                high=action_high,
                shape=(self.action_dim,),
                dtype=np.float32,
            )
            self.action_space = spaces.Box(
                low=np.repeat(action_low[None, :], self.num_envs, axis=0),
                high=np.repeat(action_high[None, :], self.num_envs, axis=0),
                shape=(self.num_envs, self.action_dim),
                dtype=np.float32,
            )

        def _get_obs(self):
            if self.task.enable_visual_obs:
                image_obs = self.task.base_image_observation
                if image_obs is None:
                    image_obs = self.task._zero_stage1_image_observation()
                image_obs = image_obs.detach().cpu().numpy()
                if self.task.normalize_images:
                    image_obs = image_obs.astype(np.float32)
                return {
                    "state": self.task.state_observation.detach().cpu().numpy().astype(np.float32),
                    "image": image_obs,
                }
            return self.task.observation.detach().cpu().numpy().astype(np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if self.task.status == TaskStatus.NOT_STARTED:
                if not self.task.initialize():
                    raise RuntimeError("ParallelStage1BaseTask initialize failed during env reset")
            else:
                if not self.task.reset():
                    raise RuntimeError("ParallelStage1BaseTask reset failed during env reset")
            return self._get_obs(), {}

        def step(self, action):
            action = np.asarray(action, dtype=np.float32)
            self.task.step(action=action)
            timing_started = (
                self.task._timing_start() if self.task.timing_profile else None
            )
            obs = self._get_obs()
            if timing_started is not None:
                timing_started = self.task._timing_lap(
                    "obs_to_cpu", timing_started
                )
            reward = self.task.last_step_reward.detach().cpu().numpy().astype(np.float32)
            terminated = self.task.get_done_mask().detach().cpu().numpy().astype(bool)
            truncated = self.task.get_truncated_mask().detach().cpu().numpy().astype(bool)
            if timing_started is not None:
                timing_started = self.task._timing_lap(
                    "result_to_cpu", timing_started
                )
            info = self.task.get_info()
            if timing_started is not None:
                self.task._timing_lap("info", timing_started)
            return obs, reward, terminated, truncated, info

        def close(self):
            self.task.stop()


if VecEnv is not None and VecEnvStepReturn is not None:

    class BatchedGenesisStage1VecEnv(VecEnv):
        """SB3-compatible VecEnv wrapper over one batched Genesis stage-1 scene."""

        def __init__(
            self,
            target_asset_name: str = "starlink",
            satellite_manipulator_id: str = "franka_merge",
            target_satellite_id: str | None = None,
            num_envs: int = 4,
            env_spacing=None,
            n_envs_per_row=None,
            center_envs_at_origin: bool = None,
            enable_visual_obs: bool = True,
            image_shape: Sequence[int] = (3, 84, 84),
            normalize_images: bool = False,
            enable_target_relative_obs: Optional[bool] = None,
            target_position_noise: bool = False,
            target_position_noise_range=(0.03, 0.03, 0.02),
            timing_profile: bool = False,
            timing_profile_interval: int = 100,
            enable_camera_recording: bool = True,
        ):
            self.env = ParallelStage1BaseEnv(
                target_asset_name=target_asset_name,
                satellite_manipulator_id=satellite_manipulator_id,
                target_satellite_id=target_satellite_id,
                num_envs=num_envs,
                env_spacing=env_spacing,
                n_envs_per_row=n_envs_per_row,
                center_envs_at_origin=center_envs_at_origin,
                enable_visual_obs=enable_visual_obs,
                image_shape=image_shape,
                normalize_images=normalize_images,
                enable_target_relative_obs=enable_target_relative_obs,
                target_position_noise=target_position_noise,
                target_position_noise_range=target_position_noise_range,
                timing_profile=timing_profile,
                timing_profile_interval=timing_profile_interval,
                enable_camera_recording=enable_camera_recording,
            )
            super().__init__(
                num_envs=self.env.num_envs,
                observation_space=self.env.single_observation_space,
                action_space=self.env.single_action_space,
            )
            self._pending_actions = None
            self.reset_infos = [{} for _ in range(self.num_envs)]

        def reset(self):
            obs, reset_info = self.env.reset()
            self.reset_infos = [dict(reset_info) for _ in range(self.num_envs)]
            return obs

        def step_async(self, actions: np.ndarray) -> None:
            self._pending_actions = actions

        def step_wait(self) -> VecEnvStepReturn:
            if self._pending_actions is None:
                raise RuntimeError("step_async must be called before step_wait")
            obs, rewards, terminated, truncated, infos = self.env.step(self._pending_actions)
            timing_started = (
                self.env.task._timing_start()
                if self.env.task.timing_profile
                else None
            )
            dones = np.logical_or(terminated, truncated)
            done_indices = np.flatnonzero(dones)
            for idx, done in enumerate(dones):
                if done:
                    infos[idx] = dict(infos[idx])
                    if isinstance(obs, dict):
                        infos[idx]["terminal_observation"] = {
                            key: value[idx].copy() for key, value in obs.items()
                        }
                    else:
                        infos[idx]["terminal_observation"] = obs[idx].copy()
                    infos[idx]["TimeLimit.truncated"] = bool(
                        truncated[idx] and not terminated[idx]
                    )
            if done_indices.size > 0:
                if not self.env.task.reset_done_envs(done_indices.tolist()):
                    raise RuntimeError("ParallelStage1BaseTask partial reset failed")
                obs = self.env._get_obs()
            self._pending_actions = None
            if timing_started is not None:
                self.env.task._timing_lap("vecenv_postprocess", timing_started)
                self.env.task._timing_finish_step()
            return obs, rewards, dones, infos

        def close(self) -> None:
            self.env.close()

        def get_attr(self, attr_name, indices=None):
            indices = self._get_indices(indices)
            value = getattr(self.env.task, attr_name)
            return [value for _ in indices]

        def set_attr(self, attr_name, value, indices=None) -> None:
            indices = self._get_indices(indices)
            if len(indices) != self.num_envs:
                raise NotImplementedError(
                    "BatchedGenesisStage1VecEnv only supports setting attributes for all envs."
                )
            setattr(self.env.task, attr_name, value)

        def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
            indices = self._get_indices(indices)
            method = getattr(self.env, method_name)
            result = method(*method_args, **method_kwargs)
            return [result for _ in indices]

        def env_is_wrapped(self, wrapper_class, indices=None):
            indices = self._get_indices(indices)
            return [False for _ in indices]


def build_stage1_env(
    target_asset: str = "starlink",
    satellite_manipulator_id: str = "franka_merge",
    target_satellite_id: str | None = None,
    num_envs: int = 4,
    env_spacing=None,
    n_envs_per_row=None,
    center_envs_at_origin: bool = None,
    enable_visual_obs: bool = True,
    image_shape: Sequence[int] = (3, 84, 84),
    normalize_images: bool = False,
    enable_target_relative_obs: Optional[bool] = None,
    target_position_noise: bool = False,
    target_position_noise_range=(0.03, 0.03, 0.02),
    timing_profile: bool = False,
    timing_profile_interval: int = 100,
    enable_camera_recording: bool = True,
):
    if gym is None or spaces is None:
        raise ImportError("gymnasium is not installed. Please install gymnasium first.")
    return ParallelStage1BaseEnv(
        target_asset_name=target_asset,
        satellite_manipulator_id=satellite_manipulator_id,
        target_satellite_id=target_satellite_id,
        num_envs=num_envs,
        env_spacing=env_spacing,
        n_envs_per_row=n_envs_per_row,
        center_envs_at_origin=center_envs_at_origin,
        enable_visual_obs=enable_visual_obs,
        image_shape=image_shape,
        normalize_images=normalize_images,
        enable_target_relative_obs=enable_target_relative_obs,
        target_position_noise=target_position_noise,
        target_position_noise_range=target_position_noise_range,
        timing_profile=timing_profile,
        timing_profile_interval=timing_profile_interval,
        enable_camera_recording=enable_camera_recording,
    )


def make_stage1_vec_env(
    num_envs: int = 4,
    target_asset: str | None = None,
    satellite_manipulator_id: str | None = None,
    target_satellite_id: str | None = None,
    scene_id: str = "starlink_franka_capture",
    scene_selection_seed: int | None = None,
    env_spacing=None,
    n_envs_per_row=None,
    center_envs_at_origin: bool = None,
    enable_visual_obs: bool = True,
    image_shape: Sequence[int] = (3, 84, 84),
    normalize_images: bool = False,
    enable_target_relative_obs: Optional[bool] = None,
    target_position_noise: bool | None = None,
    target_position_noise_range=None,
    timing_profile: bool = False,
    timing_profile_interval: int = 100,
    enable_camera_recording: bool = True,
):
    if VecEnv is None or VecMonitor is None:
        raise ImportError("stable_baselines3 vectorized env utilities are not installed.")
    from configs.scene_registry import resolve_scene_assets
    scene_spec, satellite_manipulator_id, target_satellite_id = resolve_scene_assets(
        scene_id,
        seed=scene_selection_seed,
        satellite_manipulator_id=satellite_manipulator_id,
        target_satellite_id=target_satellite_id or target_asset,
    )
    if target_position_noise is None:
        target_position_noise = scene_spec.target_position_noise
    if target_position_noise_range is None:
        target_position_noise_range = scene_spec.target_position_noise_range
    vec_env = BatchedGenesisStage1VecEnv(
        target_asset_name=target_satellite_id,
        satellite_manipulator_id=satellite_manipulator_id,
        target_satellite_id=target_satellite_id,
        num_envs=num_envs,
        env_spacing=env_spacing,
        n_envs_per_row=n_envs_per_row,
        center_envs_at_origin=center_envs_at_origin,
        enable_visual_obs=enable_visual_obs,
        image_shape=image_shape,
        normalize_images=normalize_images,
        enable_target_relative_obs=enable_target_relative_obs,
        target_position_noise=target_position_noise,
        target_position_noise_range=target_position_noise_range,
        timing_profile=timing_profile,
        timing_profile_interval=timing_profile_interval,
        enable_camera_recording=enable_camera_recording,
    )
    return VecMonitor(vec_env)


def train_stage1_ppo(
    total_timesteps: int = 100_000,
    model_path: str = "ppo_satellite_stage1_base",
    num_envs: int = 4,
    learning_rate: float = 3e-4,
    n_steps: int = 1024,
    batch_size: int = 256,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.0,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    seed: int = 42,
    device: str = "auto",
    target_asset: str = "starlink",
    satellite_manipulator_id: str = "franka_merge",
    target_satellite_id: str | None = None,
    env_spacing=None,
    n_envs_per_row=None,
    center_envs_at_origin: bool = None,
    enable_visual_obs: bool = True,
    image_shape: Sequence[int] = (3, 84, 84),
    normalize_images: bool = False,
    enable_target_relative_obs: Optional[bool] = None,
    policy: str = "MultiInputPolicy",
    policy_kwargs=None,
):
    if PPO is None:
        raise ImportError(
            "stable_baselines3 is not installed. Please install stable-baselines3 first."
        )

    training_device = resolve_training_device(device)
    env = make_stage1_vec_env(
        num_envs=num_envs,
        target_asset=target_asset,
        satellite_manipulator_id=satellite_manipulator_id,
        target_satellite_id=target_satellite_id,
        env_spacing=env_spacing,
        n_envs_per_row=n_envs_per_row,
        center_envs_at_origin=center_envs_at_origin,
        enable_visual_obs=enable_visual_obs,
        image_shape=image_shape,
        normalize_images=normalize_images,
        enable_target_relative_obs=enable_target_relative_obs,
    )
    if not enable_visual_obs:
        policy = "MlpPolicy"

    model = PPO(
        policy=policy,
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        verbose=1,
        seed=seed,
        device=training_device,
        policy_kwargs=policy_kwargs,
    )
    print(f"Using stage-1 PPO training device: {training_device}")
    print(f"Using Genesis batched scene count: {num_envs}")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    model.save(model_path)
    env.close()
    return model


__all__ = [
    "ParallelStage1BaseTask",
    "ParallelStage1BaseEnv",
    "BatchedGenesisStage1VecEnv",
    "build_stage1_env",
    "make_stage1_vec_env",
    "train_stage1_ppo",
]
