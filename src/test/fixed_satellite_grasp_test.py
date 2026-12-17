"""Fixed-base, kinematic capture check for a registered satellite pair.

This is deliberately a *kinematic inspection* rather than a dynamics or task
success test. The two satellite bodies are fixed at the same positions used by
``registered_asset_pair_viewer_test.py``. The registered site frame identifies
both the collar axis and its radial surface normal. Candidate hand frames put
one finger outside and two inside the collar, and approach along the collar
axis. The complete waypoint IK plan is solved before visible motion. Joint
playback then uses rate-limited, eased samples, with fresh collision queries
before accepting each frame. This is kinematic playback: no scene.step() or
uncalibrated linkage dynamics.
Self-collision is disabled to match the registered pair viewer; collisions
between the manipulator and target remain enabled by default.

The Starlink hand has three coupled fingers.  The test never drives follower
joints independently: ``control.py`` produces the seven physical joint values
from one opening command. The one-outside/two-inside arrangement remains a
hypothesis, not a verified grasp. Playback stops before the first colliding
sample during approach. During closure, pure finger-target contacts are
recorded and retained so the commanded close motion is visible; because this
is kinematic playback, contact-force grasp success is not claimed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from functools import lru_cache

import numpy as np

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from asset_pair_api import catalog, make_scene_plan  # noqa: E402
from configs.registry import build_genesis_asset, registry  # noqa: E402


VIEWER_TARGET_POSITION = (-6.0, 0.0, 1.5)
VIEWER_MANIPULATOR_POSITION = (4.0, 0.0, 0.0)
ARM_JOINTS = [
    "starlink_space_manipulator_Shoulder_link_1_yaw",
    "starlink_space_manipulator_Upper_arm_Link_1_roll",
    "starlink_space_manipulator_Mid_arm_Link_1_roll",
    "starlink_space_manipulator_Upper_wrist_Link_1_yaw",
    "starlink_space_manipulator_Upper_wrist_Link_2_roll",
    "starlink__space_manipulator_2F-Body_Link_yaw",
]
GRIPPER_JOINTS = [
    "three_finger_joint_1", "three_rod_joint_1",
    "three_finger_joint_2", "three_rod_joint_2",
    "three_finger_joint_3", "three_rod_joint_3",
    "three_slider_joint",
]
LINKS_TO_RECORD = [
    "starlink_space_manipulator_base_link",
    "starlink_space_manipulator_Shoulder_link_1",
    "starlink_space_manipulator_Upper_arm_Link_1",
    "starlink_space_manipulator_Mid_arm_Link_1",
    "starlink_space_manipulator_Upper_wrist_Link_1",
    "starlink_space_manipulator_Upper_wrist_Link_2",
    "starlink__space_manipulator_2F-Body_Link",
    "three_adapter", "three_hand", "three_slider",
    "three_finger_1", "three_rod_1",
    "three_finger_2", "three_rod_2",
    "three_finger_3", "three_rod_3",
]
# Open-hand distal representatives in the three_hand frame. Each is the mean
# of vertices in the final 10 mm of its visual STL, plus the URDF joint origin.
FINGER_TIPS_LOCAL_OPEN = {
    "three_finger_1": np.array([0.012369499508131023, -0.17219607833455854, 0.361153737974637]),
    "three_finger_2": np.array([-0.15531092833761268, 0.07538573860159694, 0.361153737974637]),
    "three_finger_3": np.array([0.14294142928442082, 0.09681033935822668, 0.361153737974637]),
}


def _rotation_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _site_in_world(plan: dict, target_position: np.ndarray) -> dict:
    """Transform the catalog body-space site using the target spawn pose."""
    row = catalog()["satellites"][plan["target_satellite"]]["grasp_sites"][0]
    from scipy.spatial.transform import Rotation

    euler = plan["target_pose"]["euler_deg"]
    spawn_rotation = Rotation.from_euler("xyz", euler, degrees=True)
    body_q = np.asarray(row["quaternion"], dtype=float)
    body_rotation = Rotation.from_quat([body_q[1], body_q[2], body_q[3], body_q[0]])
    world_rotation = spawn_rotation * body_rotation
    world_q_xyzw = world_rotation.as_quat()
    world_q = np.array([world_q_xyzw[3], *world_q_xyzw[:3]])
    normal = spawn_rotation.apply(np.asarray(row["normal"], dtype=float))
    return {
        "id": row["id"],
        "position_m": (spawn_rotation.apply(np.asarray(row["position"], dtype=float)) + target_position).tolist(),
        "normal": (normal / np.linalg.norm(normal)).tolist(),
        "quaternion_wxyz": world_q.tolist(),
        "source": row.get("source", ""),
    }


def _wxyz(rotation) -> list[float]:
    xyzw = rotation.as_quat()
    return [float(xyzw[3]), *map(float, xyzw[:3])]


def _grasp_pose_candidates(site: dict, initial_tcp: np.ndarray,
                           pregrasp_distance: float) -> list[dict]:
    """Build collar-axis hand poses for each outside-finger/approach choice."""
    from scipy.spatial.transform import Rotation

    site_rotation = Rotation.from_quat(np.asarray(site["quaternion_wxyz"])[[1, 2, 3, 0]])
    site_axes = site_rotation.as_matrix()
    surface_normal = np.asarray(site["normal"], dtype=float)
    surface_normal /= np.linalg.norm(surface_normal)
    collar_axis = site_axes[:, 1]
    collar_axis /= np.linalg.norm(collar_axis)
    tangent = site_axes[:, 0]
    position = np.asarray(site["position_m"], dtype=float)
    candidates = []
    for approach_sign in (1.0, -1.0):
        approach = approach_sign * collar_axis
        # Hand +Z approaches the collar. Hand -Y is radially outward before
        # the exact finger anchor is aligned with that direction.
        base = np.column_stack((approach_sign * tangent, -surface_normal, approach))
        for outside, tip in FINGER_TIPS_LOCAL_OPEN.items():
            tip_angle = math.atan2(tip[1], tip[0])
            roll = -math.pi / 2 - tip_angle
            rotation = Rotation.from_matrix(base) * Rotation.from_rotvec([0.0, 0.0, roll])
            rotated_tips = {
                name: rotation.apply(value)
                for name, value in FINGER_TIPS_LOCAL_OPEN.items()
            }
            projections = {
                name: float(np.dot(value, surface_normal))
                for name, value in rotated_tips.items()
            }
            inside = [name for name in FINGER_TIPS_LOCAL_OPEN if name != outside]
            pregrasp = position - approach * pregrasp_distance
            candidates.append({
                "id": f"axis_{'positive' if approach_sign > 0 else 'negative'}__{outside}_outside",
                "approach_direction": approach.tolist(),
                "collar_axis": collar_axis.tolist(),
                "surface_normal": surface_normal.tolist(),
                "quaternion_wxyz": _wxyz(rotation),
                "outside": [outside],
                "inside": inside,
                "open_fingertip_surface_projections_m": projections,
                "pregrasp_distance_from_initial_tcp_m": float(np.linalg.norm(pregrasp - initial_tcp)),
            })
    return sorted(candidates, key=lambda row: row["pregrasp_distance_from_initial_tcp_m"])


def make_trajectory(site: dict, *, pregrasp_distance: float, insertion_distance: float,
                    approach_steps: int, insertion_steps: int, close_steps: int,
                    max_tcp_step: float = 0.025, grasp_pose: dict | None = None) -> list[dict]:
    """Generate approach/insert/close TCP waypoints along the selected axis."""
    p = np.asarray(site["position_m"], dtype=float)
    if grasp_pose is None:
        approach = -np.asarray(site["normal"], dtype=float)
        q = site["quaternion_wxyz"]
    else:
        approach = np.asarray(grasp_pose["approach_direction"], dtype=float)
        q = grasp_pose["quaternion_wxyz"]
    approach /= np.linalg.norm(approach)
    pregrasp = p - approach * pregrasp_distance
    insertion = p - approach * insertion_distance
    points: list[dict] = [{
        "phase": "pregrasp", "waypoint": 0,
        "tcp_position_m": pregrasp.tolist(),
        "tcp_quaternion_wxyz": list(q), "opening": 1.0,
    }]
    for phase, start, end, count, opening in (
        ("approach", pregrasp, insertion, approach_steps, 1.0),
        ("insert", insertion, p, insertion_steps, 1.0),
        ("close", p, p, close_steps, 0.0),
    ):
        count = max(1, int(count), math.ceil(float(np.linalg.norm(end - start)) / max_tcp_step))
        for i in range(count):
            alpha = (i + 1) / count
            points.append({
                "phase": phase, "waypoint": len(points),
                "tcp_position_m": (start * (1 - alpha) + end * alpha).tolist(),
                "tcp_quaternion_wxyz": list(q), "opening": 1.0 - alpha if phase == "close" else opening,
            })
    return points


def _finger_assignment(grasp_pose: dict | None = None) -> dict:
    """Keep the proposed assignment separate from verified geometry/contact."""
    return {
        "strategy": "one_outer_two_inner_candidate_not_validated",
        "outside": None if grasp_pose is None else grasp_pose["outside"],
        "inside": None if grasp_pose is None else grasp_pose["inside"],
        "basis": "Selected from open-hand CAD fingertip projections; contact clearance remains unvalidated.",
    }


@lru_cache(maxsize=1)
def _gripper_controller():
    import importlib.util

    control_path = PROJECT_SRC / "assets/registered_library/arms/starlink_sldasm9/control.py"
    spec = importlib.util.spec_from_file_location("starlink_three_finger_control", control_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load gripper coupling: {control_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.commands


def _gripper_commands(opening: float) -> dict[str, float]:
    return {str(k): float(v) for k, v in _gripper_controller()(float(opening)).items()}


def _as_list(value) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value, dtype=float).reshape(-1).tolist()


def _collision_snapshot(manipulator, target) -> dict:
    """Fresh narrow-phase queries; no stale scene.step() contacts or forces."""
    owners = {}
    for entity, role in ((manipulator, "manipulator"), (target, "target")):
        for link in entity.links:
            for geom in link.geoms:
                owners[int(geom.idx)] = (role, link.name)
    pairs = []
    for a, b in np.asarray(manipulator.detect_collision()).reshape(-1, 2):
        role_a, name_a = owners[int(a)]
        role_b, name_b = owners[int(b)]
        finger_target = (
            role_a == "target" and role_b == "manipulator" and name_b in FINGER_LINKS
        ) or (
            role_b == "target" and role_a == "manipulator" and name_a in FINGER_LINKS
        )
        pairs.append({"geom_ids": [int(a), int(b)],
                      "links": [f"{role_a}/{name_a}", f"{role_b}/{name_b}"],
                      "finger_target": finger_target})
    return {"total": len(pairs), "pairs": pairs,
            "finger_contacts": sum(pair["finger_target"] for pair in pairs)}


FINGER_LINKS = ("three_finger_1", "three_finger_2", "three_finger_3")


def _finger_target_only(collision: dict) -> bool:
    pairs = collision.get("pairs", [])
    return bool(pairs) and all(pair.get("finger_target", False) for pair in pairs)


def _accept_kinematic_sample(phase: str, collision: dict) -> tuple[bool, str]:
    """Allow expected finger contact while closing, reject every other hit."""
    if not collision.get("total", 0):
        return True, "clear"
    if phase == "close" and _finger_target_only(collision):
        return True, "closure_finger_contact"
    return False, "finger_contact" if _finger_target_only(collision) else "collision"


def _marker_pose(site: dict, height: float = 0.008) -> dict:
    """Disc bottom is 2 mm above the surface; local +Z is the surface normal."""
    from scipy.spatial.transform import Rotation

    normal = np.asarray(site["normal"], dtype=float)
    normal /= np.linalg.norm(normal)
    rotation, _ = Rotation.align_vectors(normal[None], np.array([[0.0, 0.0, 1.0]]))
    xyzw = rotation.as_quat()
    return {"position_m": (np.asarray(site["position_m"]) + normal * (height / 2 + 0.002)).tolist(),
            "quaternion_wxyz": [xyzw[3], *xyzw[:3]],
            "radius_m": 0.06, "height_m": height, "collision": False}


def _pose_error(actual_position, actual_quat, desired_position, desired_quat) -> tuple[float, float]:
    a = np.asarray(actual_quat, dtype=float)
    b = np.asarray(desired_quat, dtype=float)
    cosine = np.clip(abs(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))), 0.0, 1.0)
    return (float(np.linalg.norm(np.asarray(actual_position) - desired_position)),
            float(2 * np.arccos(cosine)))


def _transit_trajectory(position, quat, pregrasp: dict, max_tcp_step: float) -> list[dict]:
    """Start at the actual initial TCP, not at the first solved pregrasp pose."""
    from scipy.spatial.transform import Rotation, Slerp

    target = np.asarray(pregrasp["tcp_position_m"])
    target_q = np.asarray(pregrasp["tcp_quaternion_wxyz"])
    _, angle = _pose_error(position, quat, position, target_q)
    count = max(1, math.ceil(np.linalg.norm(target - position) / max_tcp_step),
                math.ceil(angle / np.deg2rad(3)))
    rotations = Rotation.from_quat(np.asarray([quat, target_q])[:, [1, 2, 3, 0]])
    alphas = np.linspace(0, 1, count + 1)[1:]
    quats = Slerp([0, 1], rotations)(alphas).as_quat()[:, [3, 0, 1, 2]]
    return [{"phase": "transit", "tcp_position_m": (position + a * (target - position)).tolist(),
             "tcp_quaternion_wxyz": q.tolist(), "opening": 1.0}
            for a, q in zip(alphas, quats)]


def _joint_frames(start_q, end_q, start_opening, end_opening, arm_q_indices,
                  gripper_q_indices, *, dt, joint_speed, opening_speed, min_steps):
    """Quintic easing with bounded speed; followers always follow the CAD curve."""
    start_q, end_q = np.asarray(start_q), np.asarray(end_q)
    delta = end_q[arm_q_indices] - start_q[arm_q_indices]
    # max derivative of 10a^3-15a^4+6a^5 is 1.875.
    count = max(min_steps, 1, math.ceil(1.875 * np.max(np.abs(delta)) / (joint_speed * dt)),
                math.ceil(1.875 * abs(end_opening - start_opening) / (opening_speed * dt)))
    for step in range(1, count + 1):
        a = step / count
        blend = a**3 * (10 + a * (-15 + 6 * a))
        q = start_q.copy()
        q[arm_q_indices] += blend * delta
        opening = start_opening + blend * (end_opening - start_opening)
        commands = _gripper_commands(opening)
        q[gripper_q_indices] = [commands[name] for name in GRIPPER_JOINTS]
        yield q, opening


def _solve_waypoint(manipulator, qpos, wp, arm_dofs, arm_q_indices, tcp_local,
                    position_tolerance, rotation_tolerance, *, max_samples=1):
    import torch

    hand = manipulator.get_link("three_hand")
    solution = manipulator.inverse_kinematics(
        link=hand, pos=torch.tensor(wp["tcp_position_m"], dtype=torch.float32),
        quat=torch.tensor(wp["tcp_quaternion_wxyz"], dtype=torch.float32),
        local_point=torch.tensor(tcp_local, dtype=torch.float32),
        init_qpos=torch.tensor(qpos, dtype=torch.float32),
        dofs_idx_local=arm_dofs, max_samples=max_samples, max_solver_iters=100,
        damping=0.03, max_step_size=0.08, rot_mask=[True, True, True],
    )
    solved = np.asarray(_as_list(solution))
    if solved.shape != qpos.shape or not np.isfinite(solved).all():
        raise ValueError("IK returned an invalid joint configuration")
    candidate = qpos.copy()
    candidate[arm_q_indices] = solved[arm_q_indices]
    positions, quats = manipulator.forward_kinematics(
        torch.tensor(candidate, dtype=torch.float32), links_idx_local=[hand.idx_local])
    hand_quat = _as_list(quats)[:4]
    tcp = np.asarray(_as_list(positions)[:3]) + _rotation_wxyz(hand_quat) @ tcp_local
    position_error, rotation_error = _pose_error(
        tcp, hand_quat, wp["tcp_position_m"], wp["tcp_quaternion_wxyz"])
    if position_error > position_tolerance or rotation_error > rotation_tolerance:
        raise ValueError(f"IK rejected: TCP error={position_error:.6f} m, "
                         f"orientation error={np.rad2deg(rotation_error):.3f} deg")
    return candidate


def _plan_joint_waypoints(manipulator, initial_qpos, trajectory, arm_dofs,
                          arm_q_indices, tcp_local, position_tolerance,
                          rotation_tolerance, *, first_samples=24,
                          retry_samples=8) -> list[np.ndarray]:
    """Solve the complete motion before playback so IK cannot cause twitching."""
    qpos = np.asarray(initial_qpos, dtype=float).copy()
    planned = []
    for index, waypoint in enumerate(trajectory):
        if waypoint["phase"] != "close":
            try:
                qpos = _solve_waypoint(
                    manipulator, qpos, waypoint, arm_dofs, arm_q_indices, tcp_local,
                    position_tolerance, rotation_tolerance,
                    max_samples=first_samples if index == 0 else 1,
                )
            except ValueError:
                if index == 0 or retry_samples <= 1:
                    raise
                qpos = _solve_waypoint(
                    manipulator, qpos, waypoint, arm_dofs, arm_q_indices, tcp_local,
                    position_tolerance, rotation_tolerance,
                    max_samples=retry_samples,
                )
        planned.append(qpos.copy())
    return planned


def _select_grasp_plan(manipulator, qpos, site, initial_tcp, arm_dofs,
                       arm_q_indices, tcp_local, args, rotation_tolerance):
    """Select the lowest-motion complete IK path among geometric candidates."""
    attempts = []
    feasible = []
    candidates = _grasp_pose_candidates(site, initial_tcp, args.pregrasp_distance)
    for candidate in candidates:
        trajectory = make_trajectory(
            site, pregrasp_distance=args.pregrasp_distance,
            insertion_distance=args.insertion_distance,
            approach_steps=args.approach_steps,
            insertion_steps=args.insertion_steps,
            close_steps=args.close_steps,
            max_tcp_step=args.max_tcp_step,
            grasp_pose=candidate,
        )
        try:
            planned = _plan_joint_waypoints(
                manipulator, qpos, trajectory, arm_dofs, arm_q_indices,
                tcp_local, args.tcp_tolerance, rotation_tolerance,
            )
        except ValueError as exc:
            attempts.append({"candidate_id": candidate["id"], "status": "ik_failure",
                             "reason": str(exc)})
            continue
        arm_states = np.asarray([qpos[arm_q_indices], *[q[arm_q_indices] for q in planned]])
        motion = float(np.sum(np.linalg.norm(np.diff(arm_states, axis=0), axis=1)))
        attempts.append({"candidate_id": candidate["id"], "status": "feasible",
                         "joint_motion_rad": motion})
        feasible.append((motion, candidate, trajectory, planned))
    if not feasible:
        summary = "; ".join(
            f"{row['candidate_id']}: {row.get('reason', row['status'])}"
            for row in attempts
        )
        raise ValueError(f"No collar-axis grasp candidate has a complete IK path: {summary}")
    _, candidate, trajectory, planned = min(feasible, key=lambda row: row[0])
    return candidate, trajectory, planned, attempts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target-satellite", default="station_target")
    p.add_argument("--satellite-manipulator", default="station_carrier__starlink_sldasm9")
    p.add_argument("--allow-partial", action="store_true", help="Allow inspection-only partial assets.")
    p.add_argument("--target-position", type=lambda s: tuple(map(float, s.split(","))), default=VIEWER_TARGET_POSITION)
    p.add_argument("--manipulator-position", type=lambda s: tuple(map(float, s.split(","))), default=VIEWER_MANIPULATOR_POSITION)
    p.add_argument("--approach-steps", type=int, default=8)
    p.add_argument("--insertion-steps", type=int, default=6)
    p.add_argument("--close-steps", type=int, default=6)
    p.add_argument("--motion-steps", type=int, default=8,
                   help="Minimum frames per waypoint; speed limits can add more.")
    p.add_argument("--dt", type=float, default=0.02, help="Trajectory sample period in seconds.")
    p.add_argument("--joint-speed", type=float, default=0.35, help="Maximum arm joint speed in rad/s.")
    p.add_argument("--opening-speed", type=float, default=0.3, help="Maximum opening-command change per second.")
    p.add_argument("--max-tcp-step", type=float, default=0.025, help="Maximum spacing of Cartesian IK waypoints in metres.")
    p.add_argument("--pregrasp-distance", type=float, default=0.35)
    p.add_argument("--insertion-distance", type=float, default=0.06)
    p.add_argument("--tcp-tolerance", type=float, default=0.005)
    p.add_argument("--rotation-tolerance-deg", type=float, default=5.0)
    p.add_argument("--geometry-view", choices=("visual", "collision"), default="visual",
                   help="Choose the rendered geometry; collision checks remain enabled in either view.")
    p.add_argument("--show-collision-models", dest="geometry_view", action="store_const", const="collision",
                   help="Compatibility alias for --geometry-view collision.")
    p.add_argument("--disable-collision-check", action="store_true",
                   help="Explicit unsafe visual-only inspection; no collision-free claim.")
    p.add_argument("--no-viewer", action="store_true")
    p.add_argument("--viewer-step-delay", type=float, default=None,
                   help="Seconds between motion frames; defaults to --dt.")
    p.add_argument("--hold-viewer", dest="hold_viewer", action="store_true", default=True,
                   help="Keep the viewer open after the run (default for interactive inspection).")
    p.add_argument("--exit-after-run", dest="hold_viewer", action="store_false",
                   help="Close the viewer immediately after writing the report.")
    p.add_argument("--output", type=Path, default=Path("artifacts/fixed_satellite_grasp_test.json"))
    return p


def main() -> int:
    args = build_parser().parse_args()
    for name in ("dt", "joint_speed", "opening_speed", "max_tcp_step", "tcp_tolerance", "rotation_tolerance_deg"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be finite and positive")
    if not 0 <= args.insertion_distance <= args.pregrasp_distance:
        raise SystemExit("Require 0 <= insertion-distance <= pregrasp-distance")
    if args.viewer_step_delay is not None and (not math.isfinite(args.viewer_step_delay) or args.viewer_step_delay < 0):
        raise SystemExit("--viewer-step-delay must be finite and nonnegative")
    if args.satellite_manipulator != "station_carrier__starlink_sldasm9":
        raise SystemExit("This first implementation targets station_carrier__starlink_sldasm9; add another pair explicitly later.")
    pair = registry.get(args.satellite_manipulator)
    carrier = pair.carrier_variant_id or "station_carrier"
    tcp_local = np.asarray(pair.tcp.position, dtype=float)
    # Use the same YAML Euler poses as the registered viewer, while replacing
    # only the two world positions with the viewer's fixed layout.
    plan = make_scene_plan(
        carrier, "starlink_sldasm9", args.target_satellite,
        allow_partial=args.allow_partial,
        carrier_euler_deg=tuple(pair.morph.pose.euler),
        target_euler_deg=tuple(registry.get(args.target_satellite).morph.pose.euler),
    )
    target_position = np.asarray(args.target_position, dtype=float)
    manipulator_position = np.asarray(args.manipulator_position, dtype=float)
    site = _site_in_world(plan, target_position)
    # Keep the requested viewer positions; do not silently move either body to
    # manufacture reachability. The distance below is from the carrier origin.
    viewer_separation = float(np.linalg.norm(target_position - manipulator_position))
    target_reach_distance = float(np.linalg.norm(np.asarray(site["position_m"]) - manipulator_position))

    import torch
    import genesis as gs

    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/spaceman_xdg_cache")
    gs.init(backend=gs.cpu, logging_level="warning")
    collision_enabled = not args.disable_collision_check
    collision_mesh_view = args.geometry_view == "collision"
    scene = gs.Scene(show_viewer=not args.no_viewer, show_FPS=False,
                     sim_options=gs.options.SimOptions(dt=args.dt, gravity=(0, 0, 0)),
                     # Match the viewer's self-collision setting without
                     # disabling manipulator-to-target collision detection.
                     rigid_options=gs.options.RigidOptions(
                         enable_collision=True, enable_self_collision=False),
                     viewer_options=gs.options.ViewerOptions(camera_pos=(0, -12, 6), camera_lookat=(-1, 0, 1), camera_fov=45))
    target_spec = registry.get(args.target_satellite)
    target = scene.add_entity(**build_genesis_asset(target_spec, pos=target_position.tolist(),
                                                     euler=plan["target_pose"]["euler_deg"], fixed=True,
                                                     collision=collision_enabled or collision_mesh_view),
                              vis_mode=args.geometry_view, name="fixed_grasp_target")
    manipulator = scene.add_entity(**build_genesis_asset(pair, pos=manipulator_position.tolist(),
                                                          euler=plan["carrier_pose"]["euler_deg"], fixed=True,
                                                          collision=collision_enabled or collision_mesh_view),
                                   vis_mode=args.geometry_view, name="fixed_grasp_manipulator")
    marker_pose = _marker_pose(site)
    marker = scene.add_entity(
        morph=gs.morphs.Cylinder(
            pos=marker_pose["position_m"], radius=marker_pose["radius_m"],
            height=marker_pose["height_m"], fixed=True,
            collision=False, visualization=True,
        ),
        material=gs.materials.Rigid(gravity_compensation=1.0),
        surface=gs.surfaces.Plastic(color=(1.0, 0.12, 0.05, 1.0)),
        name="fixed_grasp_site_disc",
    )
    print(f"[FIXED_SATELLITE_GRASP] Building scene: target_collision={collision_enabled}, "
          "self_collision=False", flush=True)
    scene.build()
    marker.set_pos(torch.tensor(marker_pose["position_m"], dtype=torch.float32), zero_velocity=True)
    marker.set_quat(torch.tensor(marker_pose["quaternion_wxyz"], dtype=torch.float32), zero_velocity=True)

    arm_dofs = [manipulator.get_joint(n).dof_idx_local for n in ARM_JOINTS]
    arm_q_indices = [manipulator.get_joint(n).q_idx_local for n in ARM_JOINTS]
    gripper_q_indices = [manipulator.get_joint(n).q_idx_local for n in GRIPPER_JOINTS]
    qpos = np.asarray(_as_list(manipulator.get_qpos()))
    commands = _gripper_commands(1.0)
    qpos[gripper_q_indices] = [commands[n] for n in GRIPPER_JOINTS]
    manipulator.set_qpos(torch.tensor(qpos, dtype=torch.float32), zero_velocity=True)
    link_records: list[dict] = []
    rows: list[dict] = []
    contact_trace: list[dict] = []
    trajectory: list[dict] = []
    planned_qpos: list[np.ndarray] = []
    grasp_pose = None
    grasp_pose_attempts: list[dict] = []
    closure_contact_frames = 0
    first_closure_contact_opening = None
    ik_failures = 0
    status = "planning"
    stop_reason = None
    opening = 1.0
    frame = 0
    delay = args.dt if args.viewer_step_delay is None else args.viewer_step_delay
    rotation_tolerance = np.deg2rad(args.rotation_tolerance_deg)

    def refresh():
        # Kinematic inspection: no scene.step(), which would integrate an
        # uncalibrated linkage and fight the next explicitly assigned pose.
        if not args.no_viewer:
            scene.visualizer.update(force=True)

    def record(phase, waypoint):
        hand = manipulator.get_link("three_hand")
        hand_quat = _as_list(hand.get_quat())[:4]
        actual_tcp = np.asarray(_as_list(hand.get_pos())[:3]) + _rotation_wxyz(hand_quat) @ tcp_local
        row = {"frame": frame, "time_s": frame * args.dt, "phase": phase,
               "waypoint": waypoint, "opening": opening,
               "tcp_position_m": actual_tcp.tolist(), "tcp_quaternion_wxyz": hand_quat,
               "joint_positions": {name: float(qpos[manipulator.get_joint(name).q_idx_local])
                                   for name in ARM_JOINTS + GRIPPER_JOINTS}}
        rows.append(row)
        for name in LINKS_TO_RECORD:
            link = manipulator.get_link(name)
            link_records.append({"frame": frame, "time_s": frame * args.dt,
                                 "phase": phase, "waypoint": waypoint, "link": name,
                                 "position_m": _as_list(link.get_pos())[:3],
                                 "quaternion_wxyz": _as_list(link.get_quat())[:4]})
        return actual_tcp, hand_quat

    initial_tcp, initial_quat = record("initial", -1)
    refresh()
    try:
        initial_collision = _collision_snapshot(manipulator, target) if collision_enabled else {"total": 0}
        contact_trace.append({"phase": "initial", "frame": 0, **initial_collision})
        if initial_collision["total"]:
            status = "initial_collision"
            stop_reason = "Initial geometry is already in collision; no arm movement attempted."
        else:
            print("[FIXED_SATELLITE_GRASP] Planning collar-axis candidates and complete IK path...",
                  flush=True)
            grasp_pose, trajectory, planned_qpos, grasp_pose_attempts = _select_grasp_plan(
                manipulator, qpos, site, initial_tcp, arm_dofs, arm_q_indices,
                tcp_local, args, rotation_tolerance,
            )
            print(f"[FIXED_SATELLITE_GRASP] Selected {grasp_pose['id']}; "
                  f"playing {len(trajectory)} waypoints gradually.", flush=True)
            status = "running"
            for wp, q_target in zip(trajectory, planned_qpos):
                if not args.no_viewer and not scene.viewer.is_alive():
                    status, stop_reason = "viewer_closed", "Viewer closed before trajectory completion."
                    break
                for q_frame, opening_frame in _joint_frames(
                    qpos, q_target, opening, wp["opening"], arm_q_indices, gripper_q_indices,
                    dt=args.dt, joint_speed=args.joint_speed, opening_speed=args.opening_speed,
                    min_steps=args.motion_steps,
                ):
                    manipulator.set_qpos(torch.tensor(q_frame, dtype=torch.float32), zero_velocity=True)
                    try:
                        collision = _collision_snapshot(manipulator, target) if collision_enabled else {"total": 0}
                    except Exception:
                        manipulator.set_qpos(torch.tensor(qpos, dtype=torch.float32), zero_velocity=True)
                        raise
                    contact_trace.append({"phase": wp["phase"], "waypoint": wp["waypoint"],
                                          "attempted_frame": frame + 1, **collision})
                    accept_sample, collision_action = _accept_kinematic_sample(wp["phase"], collision)
                    contact_trace[-1]["action"] = collision_action
                    if not accept_sample:
                        # The candidate was queried but is never rendered/accepted.
                        manipulator.set_qpos(torch.tensor(qpos, dtype=torch.float32), zero_velocity=True)
                        status = "finger_contact_stop" if collision_action == "finger_contact" else "collision_stop"
                        stop_reason = "Collision candidate rejected; retained previous non-colliding sample."
                        break
                    if collision_action == "closure_finger_contact":
                        closure_contact_frames += 1
                        if first_closure_contact_opening is None:
                            first_closure_contact_opening = float(opening_frame)
                    qpos, opening = q_frame.copy(), opening_frame
                    frame += 1
                    record(wp["phase"], wp["waypoint"])
                    refresh()
                    if not args.no_viewer and delay > 0:
                        time.sleep(delay)
                if status != "running":
                    break
                position_error, rotation_error = _pose_error(
                    rows[-1]["tcp_position_m"], rows[-1]["tcp_quaternion_wxyz"],
                    wp["tcp_position_m"], wp["tcp_quaternion_wxyz"])
                rows[-1].update(tcp_error_m=position_error, rotation_error_deg=float(np.rad2deg(rotation_error)))
            if status == "running":
                if collision_enabled and closure_contact_frames:
                    status = "kinematic_closure_completed_with_finger_contact"
                else:
                    status = "kinematic_path_completed" if collision_enabled else "unchecked_kinematic_path_completed"
    except ValueError as exc:
        ik_failures += 1
        status, stop_reason = "ik_or_reachability_failure", str(exc)
    except Exception as exc:
        status, stop_reason = "inspection_error", f"{type(exc).__name__}: {exc}"
    refresh()

    result = {
        "status": status, "stop_reason": stop_reason,
        "pair_id": args.satellite_manipulator, "target_satellite": args.target_satellite,
        "fixed_bases": True, "target_position_m": target_position.tolist(), "manipulator_position_m": manipulator_position.tolist(),
        "viewer_position_source": "registered_asset_pair_viewer_test.py defaults or explicit CLI overrides",
        "target_grasp_site": site, "finger_assignment": _finger_assignment(grasp_pose),
        "selected_grasp_pose": grasp_pose,
        "grasp_pose_attempts": grasp_pose_attempts,
        "grasp_marker": marker_pose,
        "tcp_local_on_three_hand_m": tcp_local.tolist(), "tcp_tolerance_m": args.tcp_tolerance,
        "rotation_tolerance_deg": args.rotation_tolerance_deg,
        "trajectory": trajectory,
        "viewer_separation_m": viewer_separation, "target_distance_from_initial_base_m": target_reach_distance,
        "trajectory_waypoints": len(trajectory), "ik_failures": ik_failures,
        "collision_check_enabled": collision_enabled,
        "geometry_view": args.geometry_view,
        "self_collision_enabled": False,
        "physics_integration": False, "grasp_success_verified": False,
        "closure_completed": bool(opening <= 1e-9),
        "final_opening": float(opening),
        "closure_contact_frames": closure_contact_frames,
        "first_closure_contact_opening": first_closure_contact_opening,
        "closure_contact_policy": "accept_finger_target_pairs_during_close_reject_all_other_collisions",
        "motion_limits": {"dt_s": args.dt, "arm_joint_speed_rad_s": args.joint_speed,
                          "opening_speed_per_s": args.opening_speed, "max_tcp_waypoint_step_m": args.max_tcp_step},
        "frames": rows,
        "contact_trace": contact_trace,
        "link_poses": link_records,
        "notes": [
            "Target and carrier roots are fixed; no free-floating dynamics or contact success is claimed.",
            "Self-collision is disabled as in the registered pair viewer; arm-to-carrier and arm self-intersections are not checked.",
            "The registered station grasp site and selected hand pose are not contact validated.",
            "The hand approaches along the collar axis; its outside finger is selected from open-hand CAD fingertip positions.",
            "All waypoint IK is solved before visible playback, preventing solver retries from twitching the hand.",
            "Collision detection checks discrete samples, not a continuous swept volume.",
            "During closure, finger-target collision pairs are retained so the close command finishes; other collisions stop playback.",
            "Closure is kinematic and may overlap collision meshes after contact; no contact-force grasp is claimed.",
            "The fixed viewer layout is preserved; candidate selection does not move either satellite body.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k: result[k] for k in ("status", "pair_id", "target_satellite", "trajectory_waypoints", "ik_failures", "target_distance_from_initial_base_m")}, indent=2), flush=True)
    if stop_reason:
        print(stop_reason, flush=True)
    # Reports are persisted before the optional viewer hold.  Holding refreshes
    # graphics only; it cannot let unactuated joints drift after the test.
    if not args.no_viewer and args.hold_viewer:
        while scene.viewer is not None and scene.viewer.is_alive():
            scene.visualizer.update(force=True)
            time.sleep(max(0.01, delay))
    return 0 if status in (
        "kinematic_path_completed", "unchecked_kinematic_path_completed",
        "kinematic_closure_completed_with_finger_contact", "finger_contact_stop",
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
