"""YAML loaders for simulation asset specifications."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from configs.schema import (
    CameraSpec,
    CameraChannelSpec,
    GripperCouplingSpec,
    GripperSpec,
    GraspSiteSpec,
    IKSpec,
    JointControlSpec,
    MaterialSpec,
    ManipulatorSpec,
    ManipulatorReferencePoseSpec,
    MountSiteSpec,
    MorphSpec,
    PIDSpec,
    PoseSpec,
    SatelliteManipulatorSpec,
    SatelliteCapabilitiesSpec,
    SatelliteSpec,
    TCPSpec,
)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge YAML mappings without mutating either input."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_yaml_with_extends(
    config_path: Path,
    loading: tuple[Path, ...] = (),
    component_paths: Mapping[str, Path] | None = None,
) -> Mapping[str, Any]:
    config_path = config_path.resolve()
    if config_path in loading:
        chain = " -> ".join(str(path) for path in (*loading, config_path))
        raise ValueError(f"Circular asset config inheritance: {chain}")
    with config_path.open("r", encoding="utf-8") as stream:
        raw = _mapping(yaml.safe_load(stream), str(config_path))
    parent_value = raw.get("extends")
    if parent_value is not None:
        parent_path = Path(str(parent_value))
        if not parent_path.is_absolute():
            parent_path = config_path.parent / parent_path
        parent = _load_yaml_with_extends(
            parent_path, (*loading, config_path), component_paths
        )
        override = {key: value for key, value in raw.items() if key != "extends"}
        raw = _deep_merge(parent, override)

    components = _mapping(raw.get("components", {}), "components")
    carrier_id = str(components.get("carrier", "")).strip()
    legacy_satellite_id = str(components.get("satellite", "")).strip()
    if carrier_id and legacy_satellite_id and carrier_id != legacy_satellite_id:
        raise ValueError(
            "components.carrier and legacy components.satellite must agree"
        )
    carrier_id = carrier_id or legacy_satellite_id
    if carrier_id:
        satellite_path = _component_path(
            config_path, carrier_id, component_paths
        )
        satellite_raw = _load_yaml_with_extends(
            satellite_path, (*loading, config_path), component_paths
        )
        if satellite_raw.get("kind") != "satellite":
            raise ValueError(f"Component {carrier_id!r} must have kind 'satellite'")
    manipulator_id = str(components.get("manipulator", "")).strip()
    if manipulator_id:
        manipulator_path = _component_path(
            config_path, manipulator_id, component_paths
        )
        manipulator_raw = _load_yaml_with_extends(
            manipulator_path, (*loading, config_path), component_paths
        )
        if manipulator_raw.get("kind") != "manipulator":
            raise ValueError(
                f"Component {manipulator_id!r} must have kind 'manipulator'"
            )
        inherited = deepcopy({
            key: manipulator_raw[key]
            for key in ("material", "manipulator", "pid", "cameras")
            if key in manipulator_raw
        })
        inherited_gripper = inherited.get("manipulator", {}).get("gripper", {})
        inherited_coupling = inherited_gripper.get("coupling", {})
        if inherited_coupling:
            coupling_path = Path(str(inherited_coupling.get("kinematics", "")))
            if not coupling_path.is_absolute():
                arm_urdf = Path(str(manipulator_raw.get("urdf", "")))
                if not arm_urdf.is_absolute():
                    arm_urdf = manipulator_path.parent / arm_urdf
                inherited_coupling["kinematics"] = str(
                    (arm_urdf.resolve().parent / coupling_path).resolve()
                )
        raw = _deep_merge(inherited, raw)
    return raw


def _component_path(
    config_path: Path,
    component_id: str,
    component_paths: Mapping[str, Path] | None,
) -> Path:
    if component_paths is not None:
        try:
            return component_paths[component_id]
        except KeyError as exc:
            raise ValueError(
                f"Unknown component {component_id!r} referenced by {config_path}"
            ) from exc
    return config_path.parent / f"{component_id}.yaml"


def _mapping(data: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return data


def _tuple(data: Any, field_name: str) -> tuple[Any, ...]:
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"{field_name} must be a list")
    return tuple(data)


def _boolean(data: Any, field_name: str) -> bool:
    if type(data) is not bool:
        raise ValueError(f"{field_name} must be true or false")
    return data


def load_asset_spec(
    path: str | Path,
    *,
    component_paths: Mapping[str, Path] | None = None,
) -> SatelliteSpec | ManipulatorSpec | SatelliteManipulatorSpec:
    config_path = Path(path).resolve()
    raw = _load_yaml_with_extends(
        config_path, component_paths=component_paths
    )

    asset_id = str(raw.get("id", "")).strip()
    urdf_value = Path(str(raw.get("urdf", "")))
    urdf = urdf_value if urdf_value.is_absolute() else (config_path.parent / urdf_value)
    urdf = urdf.resolve()

    links = _mapping(raw.get("links", {}), "links")
    morph_raw = _mapping(raw.get("morph", {}), "morph")
    spawn = _mapping(morph_raw.get("spawn", {}), "morph.spawn")
    material_raw = _mapping(raw.get("material", {}), "material")

    grasp_sites = []
    for index, item in enumerate(raw.get("grasp_sites", [])):
        grasp = _mapping(item, f"grasp_sites[{index}]")
        grasp_sites.append(
            GraspSiteSpec(
                site_id=str(grasp.get("id", "")),
                link=str(grasp.get("link", "")),
                position=_tuple(grasp.get("position", ()), "grasp position"),
                quaternion=_tuple(
                    grasp.get("quaternion", (1.0, 0.0, 0.0, 0.0)),
                    "grasp quaternion",
                ),
                marker_offset=_tuple(
                    grasp.get("marker_offset", (0.0, 0.0, 0.0)),
                    "grasp marker offset",
                ),
            )
        )

    known_keys = {
        "id", "kind", "urdf", "links", "morph", "material", "pid",
        "cameras", "grasp_sites", "mount_site", "parameters", "manipulator",
        "components", "family_id", "variant_id", "capabilities",
    }
    unknown = sorted(set(raw) - known_keys)
    if unknown:
        raise ValueError(f"Unknown top-level fields in {config_path}: {unknown}")

    common = dict(
        asset_id=asset_id,
        kind=str(raw.get("kind", "")),
        urdf=urdf,
        base_link=str(links.get("base", "")),
        morph=MorphSpec(
            pose=PoseSpec(
                position=_tuple(spawn.get("position", (0.0, 0.0, 0.0)), "spawn.position"),
                euler=_tuple(spawn.get("euler", (0.0, 0.0, 0.0)), "spawn.euler"),
            ),
            scale=float(morph_raw.get("scale", 1.0)),
            fixed=bool(morph_raw.get("fixed", False)),
            collision=bool(morph_raw.get("collision", True)),
            visualization=bool(morph_raw.get("visualization", True)),
            merge_fixed_links=morph_raw.get("merge_fixed_links"),
            links_to_keep=tuple(morph_raw.get("links_to_keep", ())),
            convexify=bool(morph_raw.get("convexify", False)),
            decompose_object_error_threshold=morph_raw.get(
                "decompose_object_error_threshold"
            ),
            coacd=dict(morph_raw.get("coacd", {})),
        ),
        material=MaterialSpec(
            gravity_compensation=float(material_raw.get("gravity_compensation", 1.0))
        ),
        pid=_load_pid(raw.get("pid", {})),
        camera=_load_cameras(asset_id, raw.get("cameras", {})),
        grasp_sites=tuple(grasp_sites),
        parameters={
            **dict(_mapping(raw.get("parameters", {}), "parameters")),
            **({"components": dict(raw["components"])} if raw.get("components") else {}),
        },
    )
    kind = str(raw.get("kind", ""))
    if kind != "satellite" and grasp_sites:
        raise ValueError(f"Asset kind {kind!r} must not define satellite grasp_sites")
    if kind != "satellite" and raw.get("mount_site") is not None:
        raise ValueError(f"Asset kind {kind!r} must not define a satellite mount_site")
    if kind != "satellite" and any(
        key in raw for key in ("family_id", "variant_id", "capabilities")
    ):
        raise ValueError(
            f"Asset kind {kind!r} must not define satellite role metadata"
        )
    mount_site = None
    if kind == "satellite" and raw.get("mount_site") is not None:
        mount_raw = _mapping(raw["mount_site"], "mount_site")
        mount_site = MountSiteSpec(
            link=str(mount_raw.get("link", "")),
            position=_tuple(mount_raw.get("position", ()), "mount_site.position"),
            euler=_tuple(
                mount_raw.get("euler", (0.0, 0.0, 0.0)), "mount_site.euler"
            ),
        )
    if kind == "satellite":
        capabilities_raw = _mapping(raw.get("capabilities", {}), "capabilities")
        unknown_capabilities = sorted(
            set(capabilities_raw) - {"can_be_grasped", "can_host_manipulator"}
        )
        if unknown_capabilities:
            raise ValueError(
                f"Unknown satellite capabilities in {config_path}: "
                f"{unknown_capabilities}"
            )
        return SatelliteSpec(
            **common,
            family_id=str(raw.get("family_id", asset_id)).strip(),
            variant_id=str(raw.get("variant_id", asset_id)).strip(),
            capabilities=SatelliteCapabilitiesSpec(
                can_be_grasped=_boolean(
                    capabilities_raw.get("can_be_grasped", True),
                    "capabilities.can_be_grasped",
                ),
                can_host_manipulator=_boolean(
                    capabilities_raw.get("can_host_manipulator", True),
                    "capabilities.can_host_manipulator",
                ),
            ),
            mount_site=mount_site,
        )
    if kind not in {"manipulator", "satellite_manipulator"}:
        raise ValueError(
            f"Unsupported asset kind {kind!r}; expected 'satellite', "
            "'manipulator', or 'satellite_manipulator'"
        )

    manipulator = _mapping(raw.get("manipulator", {}), "manipulator")
    arm_joints = _tuple(manipulator.get("arm_joints", ()), "manipulator.arm_joints")
    gripper_raw = _mapping(manipulator.get("gripper", {}), "manipulator.gripper")
    gripper_joints = _tuple(
        gripper_raw.get("joint_names", ()), "manipulator.gripper.joint_names"
    )
    control_raw = _mapping(manipulator.get("control", {}), "manipulator.control")
    ik_raw = _mapping(manipulator.get("ik", {}), "manipulator.ik")
    tcp_raw = _mapping(manipulator.get("tcp", {}), "manipulator.tcp")
    reference_raw = _mapping(
        manipulator.get("reference_pose", {}), "manipulator.reference_pose"
    )
    coupling_raw = _mapping(
        gripper_raw.get("coupling", {}), "manipulator.gripper.coupling"
    )
    coupling = None
    if coupling_raw:
        coupling_path = Path(str(coupling_raw.get("kinematics", "")))
        if not coupling_path.is_absolute():
            # Coupling data belongs to the URDF asset, so resolving it beside
            # the URDF also works when a satellite-manipulator YAML inherits
            # this gripper block from its standalone manipulator component.
            coupling_path = urdf.parent / coupling_path
        coupling = GripperCouplingSpec(
            coupling_type=str(coupling_raw.get("type", "")),
            kinematics=coupling_path.resolve(),
            logical_dofs=int(coupling_raw.get("logical_dofs", 1)),
        )
    manipulator_common = dict(
        **common,
        manipulator_base_link=str(manipulator.get("base_link", "")),
        end_effector_link=str(manipulator.get("end_effector_link", "")),
        pid_apply_link=manipulator.get("pid_apply_link"),
        arm_joint_names=tuple(str(name) for name in arm_joints),
        control=JointControlSpec(
            initial_dofs=_tuple(control_raw.get("initial_dofs", ()), "initial_dofs"),
            kp=_tuple(control_raw.get("kp", ()), "control.kp"),
            kv=_tuple(control_raw.get("kv", ()), "control.kv"),
            force_min=_tuple(control_raw.get("force_min", ()), "control.force_min"),
            force_max=_tuple(control_raw.get("force_max", ()), "control.force_max"),
        ),
        ik=IKSpec(
            smooth_factor=float(ik_raw.get("smooth_factor", 0.0)),
            max_joint_change=float(ik_raw.get("max_joint_change", 0.0)),
        ),
        tcp=TCPSpec(
            link=str(tcp_raw.get("link", "")),
            position=_tuple(tcp_raw.get("position", ()), "manipulator.tcp.position"),
            quaternion=_tuple(
                tcp_raw.get("quaternion", (1.0, 0.0, 0.0, 0.0)),
                "manipulator.tcp.quaternion",
            ),
        ),
        reference_pose=ManipulatorReferencePoseSpec(
            link=str(reference_raw.get("link", "")),
            joint=str(reference_raw.get("joint", "")),
            position=_tuple(
                reference_raw.get("position", ()),
                "manipulator.reference_pose.position",
            ),
            quaternion=_tuple(
                reference_raw.get("quaternion", ()),
                "manipulator.reference_pose.quaternion",
            ),
        ),
        gripper=GripperSpec(
            joint_names=tuple(str(name) for name in gripper_joints),
            revolute=_tuple(gripper_raw.get("revolute", ()), "gripper.revolute"),
            open_position=float(gripper_raw.get("open_position", 0.0)),
            closed_position=float(gripper_raw.get("closed_position", 0.0)),
            force_scale=float(gripper_raw.get("force_scale", 1.0)),
            contact_links=tuple(gripper_raw.get("contact_links", ())),
            coupling=coupling,
        ),
    )
    if kind == "manipulator":
        return ManipulatorSpec(**manipulator_common)
    components = _mapping(raw.get("components", {}), "components")
    carrier_variant_id = str(
        components.get("carrier", components.get("satellite", ""))
    ).strip()
    return SatelliteManipulatorSpec(
        **manipulator_common,
        carrier_variant_id=carrier_variant_id or None,
    )


def _load_pid(data: Any) -> PIDSpec:
    raw = _mapping(data, "pid")
    return PIDSpec(
        enabled=bool(raw.get("enable_pid", False)),
        p=_tuple(raw.get("P", ()), "pid.P"),
        i=_tuple(raw.get("I", ()), "pid.I"),
        d=_tuple(raw.get("D", ()), "pid.D"),
        setpoint=_tuple(raw.get("setpoint", ()), "pid.setpoint"),
        dt=float(raw.get("dt", 0.01)),
        limits=_tuple(raw.get("limits", ()), "pid.limits"),
    )


def _load_cameras(asset_id: str, data: Any) -> CameraSpec:
    raw = _mapping(data, "cameras")
    return CameraSpec(
        name=str(raw.get("name", asset_id)),
        wrist=_load_camera_channel(raw.get("wrist", {}), "cameras.wrist"),
        base=_load_camera_channel(raw.get("base", {}), "cameras.base"),
    )


def _load_camera_channel(data: Any, field_name: str) -> CameraChannelSpec:
    raw = _mapping(data, field_name)
    runtime_fields = {
        "enabled", "recording_enabled", "episodes_per_video",
        "image_effects", "rl_observation",
    }
    misplaced = sorted(runtime_fields.intersection(raw))
    if misplaced:
        raise ValueError(
            f"{field_name} contains scene-owned fields {misplaced}; "
            "move them to the scene YAML cameras section"
        )
    return CameraChannelSpec(
        camera=dict(_mapping(raw.get("camera", {}), f"{field_name}.camera")),
        mount_link=raw.get("mount_link"),
        position_offset=_tuple(
            raw.get("position_offset", (0.0, 0.0, 0.0)),
            f"{field_name}.position_offset",
        ),
        lookat_offset=_tuple(
            raw.get("lookat_offset", (1.0, 0.0, 0.0)),
            f"{field_name}.lookat_offset",
        ),
        up_offset=_tuple(
            raw.get("up_offset", (0.0, 0.0, 1.0)),
            f"{field_name}.up_offset",
        ),
    )
