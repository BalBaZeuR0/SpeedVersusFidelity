"""Run one scenario through one hopper model and log the trajectory.

This is the measurement core of the analytic-vs-PhysX speed/accuracy study.

Design decisions:

* The two models are driven **directly** (``adapter.step``), with no reward or
  observation code in the loop, so the only moving part is the physics integration and
  the speed number is a clean per-step dynamics cost.
* The initial condition is **forced identical**: ``--emit-init`` draws one canonical
  start (position, attitude, landing target) and both models are set to it.
* Both models fly over the same LunarSim terrain tile (``--terrain``, ``--terrain-seed``).
* One process = one model. The PhysX model needs ``SimulationApp`` booted before any
  Isaac import, so it is booted here when ``--adapter physx``.

Output: an ``.npz`` trajectory per (scenario, repeat, adapter) under ``--out-dir`` plus
a JSON sidecar with run metadata.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.adapter_fidelity_scenarios import (
    build_action_sequence,
    hover_throttle,
    rollout_scripted_descent,
)
from app.hopper import HopperSpecs
from app.lunarsim_terrain import TERRAIN_KINDS, ground_height, make_tile

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAVITY_M_S2 = 1.62


# --------------------------------------------------------------------------- setup


def git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def build_specs(args: argparse.Namespace) -> HopperSpecs:
    specs = HopperSpecs.paper_v1() if args.specs == "paper_v1" else HopperSpecs()
    if args.mass_kg is not None:
        specs = specs.with_mass(args.mass_kg)
    return specs


def build_tile(args: argparse.Namespace):
    return make_tile(args.terrain, seed=int(args.terrain_seed), size_m=float(args.terrain_size_m))


def build_analytic(specs: HopperSpecs, tile, dt: float):
    from app.hopper_analytic import HopperAnalyticAdapter

    return HopperAnalyticAdapter(specs, tile, dt, GRAVITY_M_S2)


def build_physx(specs: HopperSpecs, tile, dt: float, args: argparse.Namespace):
    # SimulationApp must exist before any isaac import.
    from isaacsim import SimulationApp

    # nothing is rendered in a measurement run; skipping the renderer cuts startup + VRAM.
    app = SimulationApp({"headless": not args.gui, "renderer": "None",
                         "disable_viewport_updates": True})
    from app.hopper_physx import HopperPhysxAdapter

    adapter = HopperPhysxAdapter(specs, tile, dt, GRAVITY_M_S2, substeps=int(args.substeps),
                                 six_dof=not args.no_six_dof, settle_step=bool(args.settle_step))
    return adapter, app


def load_init(args: argparse.Namespace):
    """(position, euler_deg, target_xy) from an init JSON written by --emit-init.

    Init files of the first version of this study are accepted too: there the landing
    target sits inside ``reset_sample``.
    """
    payload = json.loads(Path(args.init_json).read_text())
    pos = np.asarray(payload["position"], dtype=np.float64)
    euler = np.asarray(payload["euler_deg"], dtype=np.float64)
    if "target_xy" in payload:
        target = np.asarray(payload["target_xy"], dtype=np.float64)
    else:
        target = np.asarray(payload["reset_sample"]["target_position"], dtype=np.float64)[:2]
    return pos, euler, target


# ----------------------------------------------------------------------- run loop


def emit_init(args: argparse.Namespace) -> int:
    """Draw the canonical initial condition for ``--seed`` and write it as JSON.

    Both models are later set to exactly this state via ``--init-json``.
    """
    tile = build_tile(args)
    rng = np.random.default_rng(int(args.seed))
    half = 0.5 * float(tile.size_m)
    reach = max(0.0, half - float(args.terrain_margin_m))
    target = rng.uniform(-reach, reach, size=2)
    xy = target + rng.uniform(-float(args.xy_offset_m), float(args.xy_offset_m), size=2)
    alt_lo, alt_hi = (float(v) for v in args.altitude_range_m)
    altitude = float(rng.uniform(alt_lo, alt_hi)) if alt_hi > alt_lo else alt_lo
    tilt = float(args.init_tilt_range_deg)
    euler = [float(rng.uniform(-tilt, tilt)), float(rng.uniform(-tilt, tilt)),
             float(rng.uniform(-180.0, 180.0))]
    # The analytic model carries no heading state, so by default the drawn heading is
    # clamped; pass a negative clamp to keep the full +/-180 deg draw.
    if args.init_yaw_deg is not None:
        euler[2] = float(args.init_yaw_deg)
    elif float(args.init_yaw_clamp_deg) >= 0.0:
        euler[2] = float(np.clip(euler[2], -args.init_yaw_clamp_deg, args.init_yaw_clamp_deg))
    pos = [float(xy[0]), float(xy[1]), ground_height(tile, xy[0], xy[1]) + altitude]
    payload = {
        "position": pos,
        "euler_deg": euler,
        "target_xy": [float(target[0]), float(target[1])],
        "altitude_m": altitude,
        "seed": int(args.seed),
        "terrain": {"kind": args.terrain, "seed": int(args.terrain_seed),
                    "size_m": float(args.terrain_size_m)},
    }
    out = Path(args.emit_init)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"[fidelity] wrote canonical init -> {out} pos={pos} altitude={altitude:.2f} m", flush=True)
    return 0


def emit_actions(args: argparse.Namespace) -> int:
    """Fly the scripted PD descent on the analytic model and dump the applied actions.

    The resulting open-loop sequence is what scenario S6 replays through *both* models.
    """
    specs = build_specs(args)
    adapter = build_analytic(specs, build_tile(args), args.effective_dt)
    pos, euler, target = load_init(args)
    adapter.set_initial_condition(pos, euler, target)
    horizon = int(args.horizon)
    actions = rollout_scripted_descent(adapter, specs.as_configs(GRAVITY_M_S2), horizon)
    out = Path(args.emit_actions)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "actions": np.asarray(actions, dtype=np.float64).tolist(),
        "scenario": "s6_scripted_descent",
        "horizon": horizon,
        "seed": int(args.seed),
        "target_xy": np.asarray(target, dtype=np.float64).tolist(),
    }, indent=2))
    print(f"[fidelity] wrote scripted-descent actions -> {out}", flush=True)
    return 0


def run(args: argparse.Namespace) -> int:
    specs = build_specs(args)
    configs = specs.as_configs(GRAVITY_M_S2)
    horizon = int(args.horizon)
    closed_loop = bool(args.closed_loop)

    controller = None
    init_tilt_deg = np.zeros(3)
    if closed_loop:
        from app.adapter_fidelity_controller import (
            CLOSED_LOOP_INIT_TILT_DEG,
            CLOSED_LOOP_SCENARIOS,
            DescentController,
        )

        if args.scenario not in CLOSED_LOOP_SCENARIOS:
            raise KeyError(f"unknown closed-loop scenario {args.scenario!r}; "
                           f"known: {sorted(CLOSED_LOOP_SCENARIOS)}")
        # PhysX gets the over-damped PD inner loop; the analytic model (and the
        # no-six-dof ablation, which has no rotational dynamics to damp) get the
        # feed-forward pointing law.
        inner_law = "pd" if (args.adapter == "physx" and not args.no_six_dof) else "ff"
        controller = DescentController(configs, CLOSED_LOOP_SCENARIOS[args.scenario],
                                       inner_law=inner_law)
        init_tilt_deg = np.asarray(CLOSED_LOOP_INIT_TILT_DEG.get(args.scenario, (0.0, 0.0, 0.0)))
        actions = np.zeros((horizon, 3), dtype=np.float32)  # filled in the loop
    else:
        actions = build_action_sequence(
            args.scenario, horizon, configs,
            seed=int(args.action_seed), actions_json=args.actions_json,
        )

    if not args.init_json:
        raise SystemExit("--init-json is required (write one with --emit-init)")
    init_pos, init_euler, target_xy = load_init(args)

    tile = build_tile(args)
    kind = args.adapter
    app = None
    if kind == "analytic":
        adapter = build_analytic(specs, tile, args.effective_dt)
    else:
        adapter, app = build_physx(specs, tile, args.effective_dt, args)

    adapter.set_initial_condition(init_pos, init_euler + init_tilt_deg, target_xy)
    state = adapter.current_state()
    init_sync_err = float(np.linalg.norm(np.asarray(state.position) - init_pos))

    rows = np.zeros(
        horizon,
        dtype=[
            ("step", "i4"), ("t", "f8"),
            ("px", "f8"), ("py", "f8"), ("pz", "f8"),
            ("vx", "f8"), ("vy", "f8"), ("vz", "f8"),
            ("qw", "f8"), ("qx", "f8"), ("qy", "f8"), ("qz", "f8"),
            ("wx", "f8"), ("wy", "f8"), ("wz", "f8"),
            ("altitude", "f8"), ("leg_contact", "i4"),
            ("throttle", "f8"), ("gimbal_x", "f8"), ("gimbal_y", "f8"),
            ("wall_ns", "i8"),
        ],
    )

    warmup = int(args.warmup)
    t_wall0 = time.perf_counter_ns()
    for i in range(horizon):
        if closed_loop:
            a = np.asarray(controller(state), dtype=np.float32)
            actions[i] = a
        else:
            a = actions[i]
        c0 = time.perf_counter_ns()
        state = adapter.step(a.astype(np.float32))
        c1 = time.perf_counter_ns()
        pos = np.asarray(state.position, dtype=np.float64)
        vel = np.asarray(state.linear_velocity, dtype=np.float64)
        quat = np.asarray(state.quaternion_wxyz, dtype=np.float64)
        omega = np.asarray(state.angular_velocity, dtype=np.float64)
        rows[i] = (
            i, (i + 1) * args.effective_dt,
            pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
            quat[0], quat[1], quat[2], quat[3],
            omega[0], omega[1], omega[2],
            float(state.altitude_to_ground),
            int(bool(state.in_contact)),
            float(a[0]), float(a[1]), float(a[2]),
            c1 - c0,
        )
    t_wall1 = time.perf_counter_ns()

    steady = rows[warmup:]
    total_s = (t_wall1 - t_wall0) / 1e9
    step_ns_steady = steady["wall_ns"].astype(np.float64)
    meta = {
        "scenario": args.scenario,
        "adapter": kind,
        "closed_loop": closed_loop,
        "repeat": int(args.repeat),
        "seed": int(args.seed),
        "action_seed": int(args.action_seed),
        "horizon": horizon,
        "warmup": warmup,
        "effective_dt": float(args.effective_dt),
        "hover_throttle": hover_throttle(configs),
        "git_commit": git_commit(REPO_ROOT),
        "isaac_sim": _isaac_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "vehicle": {"specs": args.specs, "mass_kg": specs.mass_kg,
                    "gimbal_max_deg": specs.gimbal_max_deg, "lever_arm_m": specs.lever_arm_m,
                    "geometry_scale": specs.geometry_scale},
        "terrain": {"kind": args.terrain, "seed": int(args.terrain_seed),
                    "size_m": float(args.terrain_size_m)},
        "physx": {"substeps": int(args.substeps), "six_dof": not args.no_six_dof,
                  "settle_step": bool(args.settle_step)},
        "init_condition": {"position": init_pos.tolist(), "euler_deg": init_euler.tolist(),
                           "target_xy": np.asarray(target_xy).tolist()},
        "init_sync_error": {"pos_after_force": init_sync_err},
        "speed": {
            "wall_clock_total_s": total_s,
            "step_per_s_overall": horizon / total_s,
            "step_per_s_steady_median": 1e9 / float(np.median(step_ns_steady)),
            "step_per_s_steady_iqr": [
                1e9 / float(np.percentile(step_ns_steady, 75)),
                1e9 / float(np.percentile(step_ns_steady, 25)),
            ],
            "rt_factor_steady_median": (1e9 / float(np.median(step_ns_steady))) * float(args.effective_dt),
        },
    }

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.scenario}__r{int(args.repeat):02d}__{kind}"
    np.savez_compressed(out_dir / f"{stem}.npz", rows=rows)
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    print(f"[fidelity] {stem}: {meta['speed']['step_per_s_steady_median']:.1f} step/s "
          f"(rt x{meta['speed']['rt_factor_steady_median']:.2f}), "
          f"init_sync_err={init_sync_err:.5f} m", flush=True)

    if app is not None and not args.skip_close:
        try:
            app.close()
        except Exception:
            pass
    return 0


def _isaac_version() -> str:
    try:
        import isaacsim  # type: ignore

        return getattr(isaacsim, "__version__", "unknown")
    except Exception:
        return "n/a"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", choices=("analytic", "physx"), default="analytic")
    p.add_argument("--scenario", default="s1_hover")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234, help="seed of the canonical initial condition")
    p.add_argument("--action-seed", type=int, default=0, help="seed for stochastic scenarios (S5)")
    p.add_argument("--horizon", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--effective-dt", type=float, default=1.0 / 60.0)
    p.add_argument("--out-dir", default="outputs/adapter_fidelity")

    v = p.add_argument_group("vehicle")
    v.add_argument("--specs", choices=("xml", "paper_v1"), default="xml",
                   help="xml: geometry as drawn in hopper_lunar.xml; paper_v1: the first paper's "
                        "lever arm, gimbal limit and collision scale")
    v.add_argument("--mass-kg", type=float, default=None, help="override the vehicle mass")

    t = p.add_argument_group("terrain (LunarSim)")
    t.add_argument("--terrain", choices=TERRAIN_KINDS, default="flat")
    t.add_argument("--terrain-seed", type=int, default=0)
    t.add_argument("--terrain-size-m", type=float, default=80.0)

    i = p.add_argument_group("initial condition")
    i.add_argument("--init-json", default=None, help="initial condition written by --emit-init")
    i.add_argument("--emit-init", default=None,
                   help="instead of running: write the canonical init JSON for --seed and exit")
    i.add_argument("--altitude-range-m", type=float, nargs=2, default=(25.0, 25.0),
                   metavar=("LOW", "HIGH"), help="emit-init: start altitude is drawn from this range")
    i.add_argument("--xy-offset-m", type=float, default=6.0,
                   help="emit-init: start is within +/- this of the landing target in x and y")
    i.add_argument("--terrain-margin-m", type=float, default=20.0,
                   help="emit-init: keep the landing target this far from the tile edge")
    i.add_argument("--init-tilt-range-deg", type=float, default=5.0,
                   help="emit-init: initial roll and pitch are drawn within +/- this")
    i.add_argument("--init-yaw-clamp-deg", type=float, default=30.0,
                   help="emit-init: clamp the drawn initial heading to +/- this (deg); "
                        "negative keeps the uniform [-180, 180] draw")
    i.add_argument("--init-yaw-deg", type=float, default=None,
                   help="emit-init: set the initial heading to exactly this (deg)")

    x = p.add_argument_group("physx")
    x.add_argument("--substeps", type=int, default=1, help="PhysX steps per control step")
    x.add_argument("--no-six-dof", action="store_true",
                   help="ablation: world-frame thrust at the centre of mass, no gimbal moment")
    x.add_argument("--settle-step", action="store_true",
                   help="step the world once after writing the initial pose, as the first "
                        "version of this study did")
    x.add_argument("--gui", action="store_true", help="run with a window (debug only)")
    x.add_argument("--skip-close", action="store_true")

    p.add_argument("--emit-actions", default=None,
                   help="instead of running: fly the scripted PD descent (analytic) and write "
                        "the S6 replay action sequence to this path, then exit")
    p.add_argument("--actions-json", default=None,
                   help="replay a pre-emitted action sequence (required for scenario s6_scripted_descent)")
    p.add_argument("--closed-loop", action="store_true",
                   help="run the shared DescentController in the loop (scenario names a mission "
                        "variant from adapter_fidelity_controller.CLOSED_LOOP_SCENARIOS)")
    return p.parse_args(argv)


if __name__ == "__main__":
    _args = parse_args()
    if _args.emit_init:
        raise SystemExit(emit_init(_args))
    if _args.emit_actions:
        raise SystemExit(emit_actions(_args))
    raise SystemExit(run(_args))
