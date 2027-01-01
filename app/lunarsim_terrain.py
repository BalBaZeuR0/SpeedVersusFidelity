"""Lunar surface tiles from LunarSim, shared by both hopper models.

LunarSim (github.com/GulogluHaktan/LunarSim) generates the terrain; this module only
picks a tile and answers "how high is the ground at (x, y)". Both models ask the same
function, and that function returns the height of the triangle mesh PhysX collides
with, so "altitude" means the same thing on both sides.
"""

from __future__ import annotations

import numpy as np

TERRAIN_KINDS = ("flat", "procedural")


def make_tile(kind: str = "flat", seed: int = 0, size_m: float = 80.0, res_m: float = 0.5):
    """A LunarSim ``Tile``.

    ``flat``        level ground at z = 0 (model checks; isolates the vehicle dynamics)
    ``procedural``  LunarSim's synthetic lunar surface: hills, craters, no rocks
    """
    from lunarsim.core.terrain.config import TerrainConfig
    from lunarsim.core.terrain.generate import generate_tile
    from lunarsim.core.terrain.rocks import RockField

    if kind not in TERRAIN_KINDS:
        raise ValueError(f"unknown terrain kind {kind!r}; known: {TERRAIN_KINDS}")
    cfg = TerrainConfig(
        mode="fine", size_m=float(size_m), res_m=float(res_m), seed=int(seed),
        coarse_source="procedural",
        hills={"amplitude_m": [0.3, 3.0], "wavelength_m": [30, 150], "hurst": [0.6, 0.85]},
        craters={"count_scale": [0.5, 2.0], "d_min_m": 0.3, "d_max_m": min(40.0, size_m / 2.0),
                 "b": [2.0, 3.0], "depth_ratio": [0.05, 0.2], "age": [0, 1]},
        rocks={"density_scale": 0, "d_max_m": 0.0},
        roi={"sigma_m": 100, "centers": None},
        curvature=False,
    )
    tile = generate_tile(cfg)
    if kind == "flat":
        tile.height = np.zeros_like(tile.height)
        empty = np.zeros(0, dtype=np.float64)
        tile.rocks = RockField(empty, empty.copy(), empty.copy())
    return tile


def ground_height(tile, x: float, y: float) -> float:
    """Height of the collision surface under (x, y): barycentric interpolation on the
    same triangulation ``lunarsim.adapters.isaac.heightfield`` authors."""
    h = tile.height
    n = h.shape[0]
    center = (n - 1) / 2.0
    fi = float(np.clip(x / tile.res_m + center, 0.0, n - 1.0))
    fj = float(np.clip(y / tile.res_m + center, 0.0, n - 1.0))
    i0 = min(int(fi), n - 2)
    j0 = min(int(fj), n - 2)
    a, b = fi - i0, fj - j0
    h00, h10 = float(h[i0, j0]), float(h[i0 + 1, j0])
    h01, h11 = float(h[i0, j0 + 1]), float(h[i0 + 1, j0 + 1])
    if a >= b:
        return h00 + (h10 - h00) * a + (h11 - h10) * b
    return h00 + (h01 - h00) * b + (h11 - h01) * a
