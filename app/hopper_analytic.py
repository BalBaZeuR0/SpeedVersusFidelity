"""Analytic hopper: a point mass whose thrust direction is the gimbal command.

This is the fast surrogate of the study. It has no rotational state: the gimbal
command sets the thrust direction in the world frame directly, and the reported
attitude is simply "aligned with the thrust". The surface it flies over is a LunarSim
terrain tile.
"""

from __future__ import annotations

import numpy as np

from app.hopper import HopperSpecs, euler_xyz_deg_to_quat_wxyz, thrust_direction
from app.lunarsim_terrain import ground_height
from app.sim_types import RocketKinematicState


class HopperAnalyticAdapter:
    kind = "analytic"

    def __init__(self, specs: HopperSpecs, tile, dt: float, gravity_m_s2: float = 1.62):
        self.specs = specs
        self.tile = tile
        self.dt = float(dt)
        self.gravity = float(gravity_m_s2)
        self.target_xy = np.zeros(2)
        self.position = np.zeros(3)
        self.velocity = np.zeros(3)
        self.quaternion_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
        self.angular_velocity = np.zeros(3)
        self._action = np.zeros(3)

    def set_initial_condition(self, position, euler_deg, target_xy) -> None:
        self.position = np.asarray(position, dtype=np.float64).copy()
        self.velocity = np.zeros(3)
        self.quaternion_wxyz = euler_xyz_deg_to_quat_wxyz(euler_deg)
        self.angular_velocity = np.zeros(3)
        self.target_xy = np.asarray(target_xy, dtype=np.float64)[:2].copy()
        self._action = np.zeros(3)

    def step(self, action) -> RocketKinematicState:
        s = self.specs
        a = np.zeros(3)
        action = np.asarray(action, dtype=np.float64).ravel()
        a[: min(3, action.size)] = action[:3]
        throttle = float(np.clip(a[0], 0.0, 1.0))
        direction = thrust_direction(a[1], a[2], s.gimbal_max_rad)

        acc = direction * (s.thrust_max_n * throttle / s.mass_kg)
        acc[2] -= self.gravity
        self.velocity = self.velocity + acc * self.dt
        self.position = self.position + self.velocity * self.dt

        q_prev = self.quaternion_wxyz
        self.quaternion_wxyz = _direction_to_quat(direction)
        self.angular_velocity = _quat_finite_diff_omega(q_prev, self.quaternion_wxyz, self.dt)
        self._action = a

        floor = ground_height(self.tile, self.position[0], self.position[1]) + s.rest_height_m
        if self.position[2] < floor:
            self.position[2] = floor
        return self.current_state()

    def current_state(self) -> RocketKinematicState:
        s = self.specs
        ground = ground_height(self.tile, self.position[0], self.position[1])
        altitude = max(0.0, float(self.position[2]) - ground)
        tx, ty = self.target_xy
        a = self._action
        return RocketKinematicState(
            position=self.position.copy(),
            target_position=np.array([tx, ty, ground_height(self.tile, tx, ty)]),
            linear_velocity=self.velocity.copy(),
            quaternion_wxyz=self.quaternion_wxyz.copy(),
            angular_velocity=self.angular_velocity.copy(),
            altitude_to_ground=altitude,
            main_thrust=float(np.clip(a[0], 0.0, 1.0)),
            gimbal_x=float(np.clip(a[1], -1.0, 1.0)),
            gimbal_y=float(np.clip(a[2], -1.0, 1.0)),
            in_contact=bool(altitude <= s.rest_height_m + 0.02),
        )

    def close(self) -> None:
        pass


def _direction_to_quat(direction: np.ndarray) -> np.ndarray:
    """Minimal rotation taking world +Z onto ``direction`` (wxyz)."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, d), -1.0, 1.0))
    if dot > 0.9999:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = np.cross(z, d)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    half = 0.5 * float(np.arccos(dot))
    return np.array([np.cos(half), *(axis * np.sin(half))])


def _quat_finite_diff_omega(q_prev: np.ndarray, q_curr: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity (rad/s) between two successive wxyz quaternions."""
    qp = q_prev / max(float(np.linalg.norm(q_prev)), 1e-12)
    qc = q_curr / max(float(np.linalg.norm(q_curr)), 1e-12)
    w0, x0, y0, z0 = qc
    w1, x1, y1, z1 = qp[0], -qp[1], -qp[2], -qp[3]
    rel = np.array([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ])
    if rel[0] < 0.0:
        rel = -rel
    angle = 2.0 * float(np.arccos(np.clip(rel[0], -1.0, 1.0)))
    axis_norm = float(np.linalg.norm(rel[1:4]))
    if axis_norm < 1e-9 or dt <= 0.0:
        return np.zeros(3)
    return rel[1:4] / axis_norm * (angle / dt)
