"""The hopper vehicle: one set of numbers shared by the analytic and the PhysX model.

Geometry, mass and inertia come from ``assets/rocket/hopper_lunar.xml`` (a 1.63 kg
hopper steered only by a two-axis gimballed engine; it has no reaction-control jets).
Thrust and gimbal limits are not in that file; they are the values the first version
of this study used.

Two parameter sets exist:

* ``HopperSpecs()`` - the geometry exactly as drawn in the XML: the thrust point is
  0.25 m below the centre of mass and the nozzle swings +/-25 deg (the joint range).
* ``HopperSpecs.paper_v1()`` - what the first paper flew: a 0.85 m lever arm and a
  +/-12 deg gimbal limit. Kept so the new LunarSim backends can be checked against
  the old results.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HopperSpecs:
    mass_kg: float = 1.63
    inertia_diag_kg_m2: tuple[float, float, float] = (0.025, 0.025, 0.008)

    thrust_max_n: float = 30.0
    gimbal_max_deg: float = 25.0
    lever_arm_m: float = 0.25          # thrust point below the centre of mass, along body -Z

    # collision geometry in the body frame (origin = centre of mass), before scaling
    body_radius_m: float = 0.06
    body_bottom_z_m: float = -0.150
    body_top_z_m: float = 0.445
    foot_radius_m: float = 0.025
    foot_span_radius_m: float = 0.40
    foot_z_m: float = -0.355
    geometry_scale: float = 1.0

    @classmethod
    def paper_v1(cls) -> "HopperSpecs":
        return cls(gimbal_max_deg=12.0, lever_arm_m=0.85)

    def with_mass(self, mass_kg: float) -> "HopperSpecs":
        """Same vehicle with a different mass; inertia scales with it."""
        k = float(mass_kg) / self.mass_kg
        return replace(self, mass_kg=float(mass_kg),
                       inertia_diag_kg_m2=tuple(k * i for i in self.inertia_diag_kg_m2))

    @property
    def rest_height_m(self) -> float:
        """Height of the centre of mass above flat ground when standing on its feet."""
        return (self.foot_radius_m - self.foot_z_m) * self.geometry_scale

    @property
    def gimbal_max_rad(self) -> float:
        return float(np.deg2rad(self.gimbal_max_deg))

    def hover_throttle(self, gravity_m_s2: float) -> float:
        return float(np.clip(self.mass_kg * gravity_m_s2 / self.thrust_max_n, 0.0, 1.0))

    def as_configs(self, gravity_m_s2: float) -> dict[str, dict[str, Any]]:
        """The nested dict the controller and the scenario generators read."""
        return {
            "sim": {"gravity_mps2": float(gravity_m_s2)},
            "rocket": {
                "mass_kg": self.mass_kg,
                "thrust": {
                    "max_newtons": self.thrust_max_n,
                    "max_gimbal_deg": self.gimbal_max_deg,
                    "lever_arm_m": self.lever_arm_m,
                },
            },
        }


def thrust_direction(gimbal_x: float, gimbal_y: float, gimbal_max_rad: float) -> np.ndarray:
    """Unit thrust vector for a normalised gimbal command, mostly along +Z."""
    gx = float(np.clip(gimbal_x, -1.0, 1.0)) * gimbal_max_rad
    gy = float(np.clip(gimbal_y, -1.0, 1.0)) * gimbal_max_rad
    d = np.array([np.sin(gx), np.sin(gy), np.cos(gx) * np.cos(gy)], dtype=np.float64)
    return d / max(float(np.linalg.norm(d)), 1e-9)


def euler_xyz_deg_to_quat_wxyz(euler_deg) -> np.ndarray:
    roll, pitch, yaw = np.deg2rad(np.asarray(euler_deg, dtype=np.float64))
    cr, sr = np.cos(roll / 2.0), np.sin(roll / 2.0)
    cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
    cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)
