"""Reduced kinematic couplings for mechanically linked grippers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch


class ThreeFingerLinkageCoupling:
    """Map one normalized opening command to the seven CAD linkage joints.

    The rods and common slider are kinematic followers.  This deliberately
    models configuration geometry, not closed-loop force transmission.
    """

    joint_names = (
        "three_finger_joint_1",
        "three_rod_joint_1",
        "three_finger_joint_2",
        "three_rod_joint_2",
        "three_finger_joint_3",
        "three_rod_joint_3",
        "three_slider_joint",
    )

    def __init__(
        self,
        kinematics_path: str | Path,
        *,
        open_finger_angle: float = 0.0,
        closed_finger_angle: float = -0.85,
    ) -> None:
        self.kinematics_path = Path(kinematics_path).resolve()
        with self.kinematics_path.open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        jaws = metadata.get("jaws", ())
        if len(jaws) != 3:
            raise ValueError("three-finger linkage metadata must define three jaws")

        self.open_finger_angle = float(open_finger_angle)
        self.closed_finger_angle = float(closed_finger_angle)
        self.max_slider_mismatch = float(
            metadata.get("max_slider_mismatch_m", 1e-4)
        )
        self._jaws = tuple(
            {
                key: tuple(float(value) for value in jaw[key])
                for key in ("P", "B", "Q", "axis")
            }
            | {"length": float(jaw["length"])}
            for jaw in jaws
        )

    @staticmethod
    def _rotate(
        vector: torch.Tensor,
        axis: torch.Tensor,
        angle: torch.Tensor,
    ) -> torch.Tensor:
        cosine = torch.cos(angle).unsqueeze(-1)
        sine = torch.sin(angle).unsqueeze(-1)
        cross = torch.linalg.cross(axis.expand_as(vector), vector, dim=-1)
        dot = torch.sum(axis * vector, dim=-1, keepdim=True)
        return vector * cosine + cross * sine + axis * dot * (1.0 - cosine)

    def targets(self, opening) -> torch.Tensor:
        """Return joint targets for scalar or one-dimensional ``opening``.

        ``opening=1`` is fully open and ``opening=0`` is provisionally closed.
        """
        if isinstance(opening, torch.Tensor):
            command = opening
            if not command.is_floating_point():
                command = command.to(dtype=torch.get_default_dtype())
        else:
            command = torch.as_tensor(opening, dtype=torch.get_default_dtype())
        scalar_input = command.dim() == 0
        if scalar_input:
            command = command.reshape(1)
        elif command.dim() != 1:
            raise ValueError(
                f"opening must be a scalar or shape [N], got {tuple(command.shape)}"
            )
        # CPU validation gives callers useful errors.  Avoid device-to-host
        # synchronization in batched GPU control; policies already emit a
        # bounded action, and clamping protects against small overshoots.
        if command.device.type == "cpu":
            if not bool(torch.isfinite(command).all().item()):
                raise ValueError("opening must contain only finite values")
            if bool(((command < 0.0) | (command > 1.0)).any().item()):
                raise ValueError("opening must be within [0, 1]")
        else:
            command = torch.clamp(command, min=0.0, max=1.0)

        finger_angle = self.closed_finger_angle + command * (
            self.open_finger_angle - self.closed_finger_angle
        )
        rod_targets = []
        slider_shifts = []
        for jaw in self._jaws:
            point_p = command.new_tensor(jaw["P"])
            point_b = command.new_tensor(jaw["B"])
            point_q = command.new_tensor(jaw["Q"])
            axis = command.new_tensor(jaw["axis"])
            initial = (point_b - point_p).expand(command.shape[0], -1)
            rotated_b = point_p + self._rotate(initial, axis, finger_angle)

            planar_delta = rotated_b[:, :2] - point_q[:2]
            radicand = jaw["length"] ** 2 - torch.sum(planar_delta**2, dim=-1)
            root = torch.sqrt(torch.clamp(radicand, min=0.0))
            sign = math.copysign(1.0, jaw["Q"][2] - jaw["B"][2])
            shift = rotated_b[:, 2] + sign * root - point_q[2]
            slider_shifts.append(shift)

            target_q = point_q.expand(command.shape[0], -1).clone()
            target_q[:, 2] += shift
            initial_rod = point_q - point_b
            current_rod = target_q - rotated_b
            initial_rod = initial_rod - axis * torch.dot(initial_rod, axis)
            current_rod = current_rod - torch.sum(
                current_rod * axis, dim=-1, keepdim=True
            ) * axis
            cross = torch.linalg.cross(
                initial_rod.expand_as(current_rod), current_rod, dim=-1
            )
            sine = torch.sum(axis * cross, dim=-1)
            cosine = torch.sum(initial_rod * current_rod, dim=-1)
            absolute_rod_angle = torch.atan2(sine, cosine)
            rod_targets.append(absolute_rod_angle - finger_angle)

        shifts = torch.stack(slider_shifts, dim=-1)
        slider = shifts.mean(dim=-1)

        targets = torch.stack(
            (
                finger_angle,
                rod_targets[0],
                finger_angle,
                rod_targets[1],
                finger_angle,
                rod_targets[2],
                slider,
            ),
            dim=-1,
        )
        return targets[0] if scalar_input else targets

    def opening_from_finger_angle(self, finger_angle: torch.Tensor) -> torch.Tensor:
        span = self.open_finger_angle - self.closed_finger_angle
        if abs(span) < 1e-12:
            raise ValueError("open and closed finger angles must differ")
        return torch.clamp(
            (finger_angle - self.closed_finger_angle) / span,
            min=0.0,
            max=1.0,
        )
