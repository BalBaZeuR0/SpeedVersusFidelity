"""PhysX hopper: one rigid body in a LunarSim Isaac Sim scene.

The scene is built the way LunarSim builds its own lander scene (``isaacsim.core``
``World``, LunarSim's heightfield collider and regolith contact material); only the
vehicle is ours. The engine is modelled as a wrench on the body: the gimballed thrust
vector acts in the body frame at the thrust point, ``lever_arm_m`` below the centre of
mass, so a gimbal deflection produces a real turning moment.

``SimulationApp`` must already be running when this module's class is constructed.
"""

from __future__ import annotations

import numpy as np

from app.hopper import HopperSpecs, euler_xyz_deg_to_quat_wxyz, thrust_direction
from app.lunarsim_terrain import ground_height
from app.sim_types import RocketKinematicState

HOPPER_PATH = "/World/Hopper"
TERRAIN_PATH = "/World/Terrain"


def author_hopper(stage, prim_path: str, specs: HopperSpecs) -> None:
    """Author the hopper rigid body: mass properties, a body cylinder and four feet."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    k = specs.geometry_scale
    root = UsdGeom.Xform.Define(stage, prim_path).GetPrim()

    height = (specs.body_top_z_m - specs.body_bottom_z_m) * k
    body = UsdGeom.Cylinder.Define(stage, f"{prim_path}/Body")
    body.CreateRadiusAttr(specs.body_radius_m * k)
    body.CreateHeightAttr(height)
    body.CreateAxisAttr("Z")
    body.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.75, 0.78)])
    UsdGeom.Xformable(body.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(0.0, 0.0, specs.body_bottom_z_m * k + height / 2.0))
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())

    for n, az_deg in enumerate((0.0, 180.0, 90.0, 270.0)):
        az = np.deg2rad(az_deg)
        fx = specs.foot_span_radius_m * k * np.cos(az)
        fy = specs.foot_span_radius_m * k * np.sin(az)
        fz = specs.foot_z_m * k
        foot = UsdGeom.Sphere.Define(stage, f"{prim_path}/Foot{n + 1}")
        foot.CreateRadiusAttr(specs.foot_radius_m * k)
        foot.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.85, 0.2)])
        UsdGeom.Xformable(foot.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(fx, fy, fz))
        UsdPhysics.CollisionAPI.Apply(foot.GetPrim())

        # leg strut: drawn only, the feet carry the contact
        leg = UsdGeom.BasisCurves.Define(stage, f"{prim_path}/Leg{n + 1}")
        leg.CreateTypeAttr("linear")
        leg.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, -0.005 * k), Gf.Vec3f(fx, fy, fz)])
        leg.CreateCurveVertexCountsAttr([2])
        leg.CreateWidthsAttr([0.024 * k, 0.024 * k])
        leg.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.2, 0.2)])

    UsdPhysics.RigidBodyAPI.Apply(root)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr(specs.mass_kg)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*specs.inertia_diag_kg_m2))
    # pin the centre of mass to the body origin; PhysX would otherwise derive it from
    # the collision shapes and silently change the thrust lever arm.
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))

    physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
    # vacuum: PhysX's default angular damping (0.05 1/s) is not physical here
    physx_body.CreateLinearDampingAttr(0.0)
    physx_body.CreateAngularDampingAttr(0.0)
    # fast descents against a triangle-mesh collider tunnel without this (LunarSim note)
    physx_body.CreateEnableSpeculativeCCDAttr(True)


class HopperPhysxAdapter:
    kind = "physx"

    def __init__(self, specs: HopperSpecs, tile, dt: float, gravity_m_s2: float = 1.62,
                 substeps: int = 1, six_dof: bool = True, settle_step: bool = False):
        self.specs = specs
        self.tile = tile
        self.dt = float(dt)
        self.gravity = float(gravity_m_s2)
        self.substeps = max(1, int(substeps))
        self.six_dof = bool(six_dof)
        # the first version of this study stepped the world once after writing the
        # initial pose; that lets gravity act for one step before the first action.
        self.settle_step = bool(settle_step)
        self.target_xy = np.zeros(2)
        self._action = np.zeros(3)
        self._build_scene()

    def _build_scene(self) -> None:
        from pxr import Gf, UsdPhysics, UsdShade
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim

        from lunarsim.adapters.isaac.heightfield import (
            add_heightfield_collision, apply_regolith_physics_material)

        physics_dt = self.dt / self.substeps
        self.world = World(stage_units_in_meters=1.0, physics_prim_path="/World/PhysicsScene",
                           physics_dt=physics_dt, rendering_dt=physics_dt)
        stage = self.world.stage
        scene = UsdPhysics.Scene.Get(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(self.gravity)

        regolith = apply_regolith_physics_material(stage, "/World/PhysicsMaterials/Regolith")
        add_heightfield_collision(stage, TERRAIN_PATH, self.tile)
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(TERRAIN_PATH)).Bind(
            regolith, materialPurpose="physics")

        author_hopper(stage, HOPPER_PATH, self.specs)
        for name in ("Body", "Foot1", "Foot2", "Foot3", "Foot4"):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{HOPPER_PATH}/{name}")).Bind(
                regolith, materialPurpose="physics")

        self.world.reset()
        self.body = RigidPrim(HOPPER_PATH)
        self.body.initialize()

    def set_initial_condition(self, position, euler_deg, target_xy) -> None:
        pos = np.asarray(position, dtype=np.float32).reshape(1, 3)
        quat = euler_xyz_deg_to_quat_wxyz(euler_deg).astype(np.float32).reshape(1, 4)
        self.body.set_world_poses(positions=pos, orientations=quat)
        self.body.set_velocities(np.zeros((1, 6), dtype=np.float32))
        self.target_xy = np.asarray(target_xy, dtype=np.float64)[:2].copy()
        self._action = np.zeros(3)
        if self.settle_step:
            self.world.step(render=False)

    def step(self, action) -> RocketKinematicState:
        s = self.specs
        a = np.zeros(3)
        action = np.asarray(action, dtype=np.float64).ravel()
        a[: min(3, action.size)] = action[:3]
        throttle = float(np.clip(a[0], 0.0, 1.0))
        force = thrust_direction(a[1], a[2], s.gimbal_max_rad) * (s.thrust_max_n * throttle)
        if self.six_dof:
            torque = np.cross(np.array([0.0, 0.0, -s.lever_arm_m]), force)
            is_global = False          # body frame: PhysX rotates the wrench by the attitude
        else:
            torque = np.zeros(3)       # ablation: world-frame force at the centre of mass
            is_global = True
        f = force.astype(np.float32).reshape(1, 3)
        t = torque.astype(np.float32).reshape(1, 3)
        for _ in range(self.substeps):
            self.body.apply_forces_and_torques_at_pos(forces=f, torques=t, is_global=is_global)
            self.world.step(render=False)
        self._action = a
        return self.current_state()

    def current_state(self) -> RocketKinematicState:
        s = self.specs
        pos, quat = self.body.get_world_poses()
        pos = np.asarray(pos, dtype=np.float64).reshape(-1)[:3]
        quat = np.asarray(quat, dtype=np.float64).reshape(-1)[:4]
        vel = np.asarray(self.body.get_linear_velocities(), dtype=np.float64).reshape(-1)[:3]
        omega = np.asarray(self.body.get_angular_velocities(), dtype=np.float64).reshape(-1)[:3]
        ground = ground_height(self.tile, pos[0], pos[1])
        altitude = max(0.0, float(pos[2]) - ground)
        tx, ty = self.target_xy
        a = self._action
        return RocketKinematicState(
            position=pos,
            target_position=np.array([tx, ty, ground_height(self.tile, tx, ty)]),
            linear_velocity=vel,
            quaternion_wxyz=quat,
            angular_velocity=omega,
            altitude_to_ground=altitude,
            main_thrust=float(np.clip(a[0], 0.0, 1.0)),
            gimbal_x=float(np.clip(a[1], -1.0, 1.0)),
            gimbal_y=float(np.clip(a[2], -1.0, 1.0)),
            in_contact=bool(altitude <= s.rest_height_m + 0.02),
        )

    def close(self) -> None:
        pass
