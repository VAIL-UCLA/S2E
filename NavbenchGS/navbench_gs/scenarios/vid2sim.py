"""Vid2Sim scenarios: coordinate frames, start/goal poses and spawn heights.

Frames
------
Every file under ``vid2sim_raw/<id>/`` (``point_cloud.ply``, ``tsdf_fusion*.ply``,
``tsdf_fusion_post.usd``) and ``vid2sim_torch/<id>/position.pt`` is stored in the
**scene frame**: the OpenCV frame of the first capture camera (x right, y down,
z forward), metric scale.

``vid2sim_starting_ending_position.json`` is given in the **world frame** used by
NavBench-GS / the S2E paper evaluation (Isaac Sim, z up)::

    world = (x_scene, z_scene, -y_scene)

i.e. a fixed -90 deg rotation about x (quaternion wxyz ``(0.7071, -0.7071, 0, 0)``),
with no translation or scale, identical for every scene. ``start_x/start_y`` and
``target_x/target_y`` are world x/y used as-is (do **not** negate y). The robot
starts facing the goal (in the paper setup this is +y, yaw = +90 deg).

Height
------
The JSON has no z. ``tsdf_fusion_post`` keeps walls, cars and vegetation but
mostly no road surface, so ray-casting the start->goal line onto the TSDF mesh
misses the ground. The road is in the Gaussians: :func:`ground_height` takes a
low percentile of the opaque Gaussian centres around a point. Road height varies
by scene (about 0 to -6.5 m below the capture camera).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

# scene (OpenCV, y down) -> world (z up): world = R @ scene
SCENE_TO_WORLD_ROT = np.array(
    [[1.0, 0.0, 0.0],
     [0.0, 0.0, 1.0],
     [0.0, -1.0, 0.0]]
)
# Same rotation as a (w, x, y, z) quaternion: -90 deg about x.
SCENE_TO_WORLD_QUAT_WXYZ = (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0)

POSITIONS_JSON = "vid2sim_starting_ending_position.json"
TSDF_MESH_USD = "tsdf_fusion_post.usd"


def scene_to_world(points: np.ndarray) -> np.ndarray:
    """Map (..., 3) points from the scene frame to the world frame."""
    return np.asarray(points) @ SCENE_TO_WORLD_ROT.T


def world_to_scene(points: np.ndarray) -> np.ndarray:
    """Map (..., 3) points from the world frame to the scene frame."""
    return np.asarray(points) @ SCENE_TO_WORLD_ROT


def scene_key(scene_id: int | str) -> str:
    """``0`` / ``"0"`` / ``"0000"`` -> ``"0000"`` (directory name)."""
    return f"{int(scene_id):04d}"


def load_start_goal(data_root: str, scene_id: int | str) -> tuple[np.ndarray, np.ndarray]:
    """Start and goal (x, y) in the world frame, straight from the JSON."""
    with open(os.path.join(data_root, POSITIONS_JSON)) as f:
        positions = json.load(f)
    key = str(int(scene_id))
    if key not in positions:
        raise KeyError(f"scene {scene_id} not in {POSITIONS_JSON}; have {sorted(positions, key=int)}")
    p = positions[key]
    start = np.array([p["start_x"], p["start_y"]], dtype=np.float64)
    goal = np.array([p["target_x"], p["target_y"]], dtype=np.float64)
    return start, goal


def load_gaussians_world(data_root: str, scene_id: int | str, min_opacity: float = 0.3) -> np.ndarray:
    """(N, 3) world-frame centres of Gaussians with opacity >= ``min_opacity``."""
    import torch

    d = os.path.join(data_root, "vid2sim_torch", scene_key(scene_id))
    pos = torch.load(os.path.join(d, "position.pt"), map_location="cpu").float().numpy().reshape(-1, 3)
    opa = torch.load(os.path.join(d, "opacity.pt"), map_location="cpu").float().numpy().reshape(-1)
    if opa.min() < 0.0 or opa.max() > 1.0:  # stored as logits
        opa = 1.0 / (1.0 + np.exp(-opa))
    return scene_to_world(pos[opa >= min_opacity])


def ground_height(gaussians_world: np.ndarray, xy, radius: float = 2.0,
                  percentile: float = 10.0, min_points: int = 30) -> float:
    """Road height (world z) at ``xy``: a low percentile of Gaussian z within ``radius``.

    Returns NaN if fewer than ``min_points`` Gaussians fall inside the disc.
    """
    xy = np.asarray(xy, dtype=np.float64)
    sel = np.linalg.norm(gaussians_world[:, :2] - xy, axis=1) < radius
    if sel.sum() < min_points:
        return float("nan")
    return float(np.percentile(gaussians_world[sel, 2], percentile))


def check_path(road_gaussians: np.ndarray, solid_gaussians: np.ndarray, start_xy, goal_xy,
               step: float = 0.5, half_width: float = 0.35,
               body_z: tuple[float, float] = (0.4, 1.2), min_hits: int = 20) -> tuple[float, float]:
    """Sanity-check a straight start->goal path against the Gaussians (world frame).

    Samples the segment every ``step`` metres and returns
    ``(road_fraction, blocked_fraction)``: the share of samples with a road surface
    underneath, and the share where more than ``min_hits`` ``solid_gaussians`` sit
    within ``half_width`` of the path at robot-body height (``body_z`` above the road).
    In the correct frame every released scene has road_fraction >= 0.9 and
    blocked_fraction <= 0.1; mirrored or y-negated frames fail several scenes.
    """
    s = np.asarray(start_xy, dtype=np.float64)
    t = np.asarray(goal_xy, dtype=np.float64)
    length = float(np.linalg.norm(t - s))
    d = (t - s) / length
    n = max(2, int(length / step) + 1)
    road = blocked = 0
    for a in np.linspace(0.0, 1.0, n):
        q = s + a * (t - s)
        z = ground_height(road_gaussians, q)
        if not math.isfinite(z):
            continue
        road += 1
        rel = solid_gaussians[:, :2] - q
        along = rel @ d
        lateral = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        hz = solid_gaussians[:, 2] - z
        hits = (np.abs(along) < step / 2) & (lateral < half_width) & (hz > body_z[0]) & (hz < body_z[1])
        blocked += int(hits.sum() > min_hits)
    return road / n, blocked / n


@dataclass
class Vid2SimScenario:
    scene_id: str
    start: np.ndarray       # (3,) world, z = road height at start
    goal: np.ndarray        # (3,) world, z = road height at goal
    yaw: float              # heading start -> goal (rad, world frame)
    mesh_usd: str           # tsdf_fusion_post.usd (scene frame; apply SCENE_TO_WORLD_QUAT_WXYZ)
    gaussians_dir: str      # vid2sim_torch/<id> (scene frame)


def load_scenario(data_root: str, scene_id: int | str) -> Vid2SimScenario:
    """Start/goal poses in the world frame, with z from the Gaussian road surface."""
    key = scene_key(scene_id)
    start_xy, goal_xy = load_start_goal(data_root, scene_id)
    g = load_gaussians_world(data_root, scene_id)

    def road_z(xy):
        # Road Gaussians can be sparse: widen the search once before giving up.
        z = ground_height(g, xy, radius=2.0)
        return z if math.isfinite(z) else ground_height(g, xy, radius=4.0)

    zs, zg = road_z(start_xy), road_z(goal_xy)
    # Fall back to the other endpoint, then to the paper's flat ground at z = 0.
    zs = zs if math.isfinite(zs) else (zg if math.isfinite(zg) else 0.0)
    zg = zg if math.isfinite(zg) else zs
    d = goal_xy - start_xy
    return Vid2SimScenario(
        scene_id=key,
        start=np.array([*start_xy, zs]),
        goal=np.array([*goal_xy, zg]),
        yaw=math.atan2(d[1], d[0]),
        mesh_usd=os.path.join(data_root, "vid2sim_raw", key, TSDF_MESH_USD),
        gaussians_dir=os.path.join(data_root, "vid2sim_torch", key),
    )
