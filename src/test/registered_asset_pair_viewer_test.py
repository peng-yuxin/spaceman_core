"""Inspect any registered satellite/arm combination in the Genesis viewer.

The script intentionally creates no task, controller, sensor, or camera. It
exercises only the registered catalog -> YAML registry -> scene build path.
The default viewer layout is compact; ``--auto-layout`` uses catalog bounds.

Examples:

    python src/test/registered_asset_pair_viewer_test.py
    python src/test/registered_asset_pair_viewer_test.py \
        --carrier-satellite satellite_17 --arm airbus_vispa \
        --target-satellite gps
    python src/test/registered_asset_pair_viewer_test.py \
        --satellite-manipulator gps__airbus_vispa
    python src/test/registered_asset_pair_viewer_test.py --random --seed 42
    python src/test/registered_asset_pair_viewer_test.py --random --seed 42 \
        --auto-layout
    python src/test/registered_asset_pair_viewer_test.py --list-assets
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from configs.registry import build_genesis_asset, registry  # noqa: E402
from configs.schema import SatelliteManipulatorSpec, SatelliteSpec  # noqa: E402
DEFAULT_TARGET_SATELLITE = "artificial2"
DEFAULT_CARRIER_SATELLITE = "artificial2"
DEFAULT_ARM = "starlink_sldasm9"
DEFAULT_TARGET_POSITION = (-6, 0.0, 1.5)
DEFAULT_MANIPULATOR_POSITION = (4.0, 0.0, 0.0)
DEFAULT_VIEWER_POSITION = (-1.5, -3.5, 2.0)
DEFAULT_VIEWER_LOOKAT = (-0.75, 0.0, 0.45)


def parse_vec3(value: str) -> tuple[float, float, float]:
    values = tuple(float(item.strip()) for item in value.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated values")
    return values


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect any registered satellite and arm combination."
    )
    parser.add_argument("--target-satellite")
    parser.add_argument("--carrier-satellite")
    parser.add_argument("--arm")
    parser.add_argument(
        "--scene-plan",
        type=Path,
        help="JSON from asset_pair_api.py plan; applies safe poses and named joints.",
    )
    parser.add_argument(
        "--satellite-manipulator",
        help="Legacy pair ID; mutually exclusive with --carrier-satellite/--arm.",
    )
    parser.add_argument("--random", action="store_true", help="Seeded random selection.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--auto-layout",
        action="store_true",
        help="Use conservative catalog-bounds spacing instead of compact defaults.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow incomplete inspection assets such as satellite_6.",
    )
    parser.add_argument(
        "--show-collision-models",
        action="store_true",
        help=(
            "Render Genesis collision geometry for both entities instead of "
            "their visual meshes. Viewer-only inspection mode."
        ),
    )
    parser.add_argument("--list-assets", action="store_true")
    parser.add_argument(
        "--target-position",
        type=parse_vec3,
        default=None,
    )
    parser.add_argument(
        "--manipulator-position",
        type=parse_vec3,
        default=None,
    )
    parser.add_argument("--target-euler", type=parse_vec3)
    parser.add_argument("--manipulator-euler", type=parse_vec3)
    parser.add_argument("--viewer-position", type=parse_vec3)
    parser.add_argument("--viewer-lookat", type=parse_vec3)
    parser.add_argument("--viewer-fov", type=float)
    parser.add_argument(
        "--light-preset",
        default="left",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Build headlessly for automated smoke checks.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Stop after this many simulation steps; 0 runs until viewer close.",
    )
    parser.add_argument("--sleep", type=float, default=0.01)
    return parser


def available_assets() -> dict[str, object]:
    from asset_pair_api import catalog

    data = catalog()
    partial = sorted(
        asset_id
        for asset_id, row in data["satellites"].items()
        if not row["inspection_eligible"]
    )
    return {
        "satellites": sorted(data["satellites"]),
        "partial_satellites": partial,
        "arms": sorted(data["arms"]),
        "pairs": sorted(data["pairs"]),
    }


def resolve_scene_plan(args: argparse.Namespace) -> dict[str, object]:
    from asset_pair_api import catalog, make_scene_plan, resolve_specs

    selectors = (
        args.target_satellite,
        args.carrier_satellite,
        args.arm,
        args.satellite_manipulator,
    )
    if args.scene_plan:
        if args.random or any(value is not None for value in selectors):
            raise ValueError("--scene-plan cannot be combined with asset selectors")
        plan = json.loads(args.scene_plan.read_text(encoding="utf-8"))
        resolve_specs(plan)
        return plan

    if args.random and any(value is not None for value in selectors):
        raise ValueError("--random cannot be combined with explicit asset selectors")
    if args.satellite_manipulator and (
        args.carrier_satellite is not None or args.arm is not None
    ):
        raise ValueError(
            "--satellite-manipulator cannot be combined with "
            "--carrier-satellite or --arm"
        )

    carrier = args.carrier_satellite
    arm = args.arm
    target = args.target_satellite
    if args.satellite_manipulator:
        try:
            pair = catalog()["pairs"][args.satellite_manipulator]
        except KeyError as exc:
            raise ValueError(
                f"Unknown registered pair {args.satellite_manipulator!r}"
            ) from exc
        carrier = pair.get("carrier_variant", pair.get("satellite"))
        arm = pair["arm"]
    elif not args.random:
        carrier = carrier or DEFAULT_CARRIER_SATELLITE
        arm = arm or DEFAULT_ARM
    if not args.random:
        target = target or DEFAULT_TARGET_SATELLITE

    # The viewer deliberately places the two entities at its own separated
    # positions, but their orientation should come from the registered YAML
    # asset by default.  An explicit CLI Euler value remains an override.
    # For seeded random selection, make one provider-neutral plan first so we
    # know which concrete assets were selected before reading their YAML poses.
    if args.random:
        preliminary = make_scene_plan(
            seed=args.seed,
            allow_partial=args.allow_partial,
        )
        carrier = preliminary["carrier_satellite"]
        arm = preliminary["arm"]
        target = preliminary["target_satellite"]

    pair_id = f"{carrier}__{arm}"
    carrier_yaml_euler = tuple(registry.get(pair_id).morph.pose.euler)
    target_yaml_euler = tuple(registry.get(target).morph.pose.euler)

    plan = make_scene_plan(
        carrier,
        arm,
        target,
        seed=args.seed,
        allow_partial=args.allow_partial,
        carrier_euler_deg=args.manipulator_euler or carrier_yaml_euler,
        target_euler_deg=args.target_euler or target_yaml_euler,
    )
    auto_camera = plan["camera"]
    plan["_viewer_layout"] = {
        "mode": "auto_bounds" if args.auto_layout else "compact",
        "carrier_position_m": list(
            args.manipulator_position
            or (
                plan["carrier_pose"]["position_m"]
                if args.auto_layout
                else DEFAULT_MANIPULATOR_POSITION
            )
        ),
        "target_position_m": list(
            args.target_position
            or (
                plan["target_pose"]["position_m"]
                if args.auto_layout
                else DEFAULT_TARGET_POSITION
            )
        ),
        "camera_position_m": list(
            auto_camera["position_m"]
            if args.auto_layout
            else DEFAULT_VIEWER_POSITION
        ),
        "camera_lookat_m": list(
            auto_camera["lookat_m"]
            if args.auto_layout
            else DEFAULT_VIEWER_LOOKAT
        ),
        "camera_fov_deg": auto_camera["fov_deg"] if args.auto_layout else 45.0,
    }
    return plan


def resolve_asset_specs(
    target_id: str, manipulator_id: str
) -> tuple[SatelliteSpec, SatelliteManipulatorSpec]:
    target = registry.get(target_id)
    manipulator = registry.get(manipulator_id)
    if type(target) is not SatelliteSpec:
        raise TypeError(
            f"{target_id!r} must be a standalone satellite; "
            f"got kind={target.kind!r}"
        )
    if not isinstance(manipulator, SatelliteManipulatorSpec):
        raise TypeError(
            f"{manipulator_id!r} must be a satellite_manipulator; "
            f"got kind={manipulator.kind!r}"
        )
    return target, manipulator


def configure_scene(args: argparse.Namespace) -> None:
    import genesis as gs
    from configs.configs import (
        APP_SETTINGS,
        EARTH_BACKGROUND_SETTINGS,
        LIGHT_SETTINGS,
        SCENE_SETTINGS,
        SPACE_BACKGROUND_SETTINGS,
        TPV_CAM_SETTINGS,
    )

    presets = LIGHT_SETTINGS.get("presets", {})
    if args.light_preset not in presets:
        raise ValueError(
            f"Unknown light preset {args.light_preset!r}; "
            f"available: {sorted(presets)}"
        )

    APP_SETTINGS["logging_level"] = "warning"
    SCENE_SETTINGS["renderer"] = None
    SCENE_SETTINGS["show_viewer"] = not args.no_viewer
    if args.no_viewer:
        os.environ.pop("PYOPENGL_PLATFORM", None)
        APP_SETTINGS["backend"] = gs.cpu
        SPACE_BACKGROUND_SETTINGS["enable"] = False
        EARTH_BACKGROUND_SETTINGS["enable"] = False
        # Upstream with_camera() tests key presence, not enable_recording.
        # Remove the camera for a true display-free loading test.
        TPV_CAM_SETTINGS.pop("camera", None)
    SCENE_SETTINGS["viewer_options"] = gs.options.ViewerOptions(
        camera_pos=args.viewer_position,
        camera_lookat=args.viewer_lookat,
        camera_fov=float(args.viewer_fov),
    )
    TPV_CAM_SETTINGS["enable_recording"] = False


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.list_assets:
        print(json.dumps(available_assets(), indent=2))
        return
    try:
        plan = resolve_scene_plan(args)
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Asset selection failed: {exc}") from exc

    args.target_satellite = plan["target_satellite"]
    args.satellite_manipulator = plan["pair_id"]
    layout = plan.get("_viewer_layout") or {
        "mode": "scene_plan",
        "carrier_position_m": plan["carrier_pose"]["position_m"],
        "target_position_m": plan["target_pose"]["position_m"],
        "camera_position_m": plan["camera"]["position_m"],
        "camera_lookat_m": plan["camera"]["lookat_m"],
        "camera_fov_deg": plan["camera"]["fov_deg"],
    }
    args.target_position = layout["target_position_m"]
    args.manipulator_position = layout["carrier_position_m"]
    args.viewer_position = args.viewer_position or layout["camera_position_m"]
    args.viewer_lookat = args.viewer_lookat or layout["camera_lookat_m"]
    args.viewer_fov = args.viewer_fov or layout["camera_fov_deg"]
    if args.no_viewer and args.steps <= 0:
        args.steps = 2

    target_spec, manipulator_spec = resolve_asset_specs(
        args.target_satellite, args.satellite_manipulator
    )
    configure_scene(args)

    from envs.genesis_env import GenesisSim

    sim = GenesisSim(num_envs=1, light_preset=args.light_preset)
    target = sim.scene.add_entity(
        **build_genesis_asset(
            target_spec,
            pos=args.target_position,
            euler=plan["target_pose"]["euler_deg"],
            fixed=True,
            collision=bool(args.show_collision_models),
        ),
        vis_mode="collision" if args.show_collision_models else "visual",
        name=f"registry_test_target_{args.target_satellite}",
    )
    manipulator = sim.scene.add_entity(
        **build_genesis_asset(
            manipulator_spec,
            pos=args.manipulator_position,
            euler=plan["carrier_pose"]["euler_deg"],
            fixed=True,
            collision=bool(args.show_collision_models),
        ),
        vis_mode="collision" if args.show_collision_models else "visual",
        name=f"registry_test_manipulator_{args.satellite_manipulator}",
    )

    sim.start()
    from asset_pair_api import apply_initial_pose

    apply_initial_pose({"carrier": manipulator}, plan)
    target_qpos = target.get_qpos().detach().clone()
    manipulator_qpos = manipulator.get_qpos().detach().clone()
    print(
        "[REGISTERED_ASSET_PAIR] Scene built successfully: "
        f"target={args.target_satellite} at {tuple(args.target_position)}, "
        f"satellite_manipulator={args.satellite_manipulator} "
        f"at {tuple(args.manipulator_position)}, layout={layout['mode']}, "
        f"geometry={'COLLISION' if args.show_collision_models else 'VISUAL'}.",
        flush=True,
    )
    if not args.no_viewer:
        print("[REGISTERED_ASSET_PAIR] Close the viewer or press Ctrl+C to exit.")

    step = 0
    try:
        while args.steps <= 0 or step < args.steps:
            if not args.no_viewer and (
                sim.viewer is None or not sim.viewer.is_alive()
            ):
                break
            target.set_qpos(target_qpos, zero_velocity=True)
            manipulator.set_qpos(manipulator_qpos, zero_velocity=True)
            sim.step()
            step += 1
            if args.sleep > 0.0:
                time.sleep(args.sleep)
    except KeyboardInterrupt:
        print("\n[REGISTERED_ASSET_PAIR] Interrupted by user.", flush=True)


if __name__ == "__main__":
    main()
