"""State records both hopper models return, so the controller and the logger never
need to know which model produced them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RocketKinematicState:
    position: np.ndarray            # world frame, m (centre of mass)
    target_position: np.ndarray     # landing target on the surface, m
    linear_velocity: np.ndarray     # world frame, m/s
    quaternion_wxyz: np.ndarray     # body -> world
    angular_velocity: np.ndarray    # world frame, rad/s
    altitude_to_ground: float       # centre of mass above the surface under it, m
    main_thrust: float
    gimbal_x: float
    gimbal_y: float
    in_contact: bool = False
