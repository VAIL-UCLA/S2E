"""Start/goal positions against the released scenes (GitHub issue #4).

Needs the dataset (``python NavbenchGS/scripts/download_scenarios.py``); skipped otherwise.
Point ``NAVBENCHGS_DATA_PATH`` at it if it is not in ``data/NavBenchGS``.
"""
import functools
import json
import math
import os

import numpy as np
import pytest

from navbench_gs.scenarios.vid2sim import (
    POSITIONS_JSON,
    check_path,
    load_gaussians_world,
    load_scenario,
    load_start_goal,
    path_road_heights,
)

DATA_ROOT = os.environ.get("NAVBENCHGS_DATA_PATH", os.path.join("data", "NavBenchGS"))
pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(DATA_ROOT, POSITIONS_JSON)),
    reason=f"NavBench-GS dataset not found at {DATA_ROOT}",
)
SCENE_IDS = (
    sorted(json.load(open(os.path.join(DATA_ROOT, POSITIONS_JSON))), key=int)
    if os.path.isfile(os.path.join(DATA_ROOT, POSITIONS_JSON)) else []
)


@functools.lru_cache(maxsize=None)
def _gaussians(scene_id):
    return load_gaussians_world(DATA_ROOT, scene_id, 0.3), load_gaussians_world(DATA_ROOT, scene_id, 0.5)


@pytest.mark.parametrize("scene_id", SCENE_IDS)
def test_start_goal_path_is_on_open_road(scene_id):
    road, solid = _gaussians(scene_id)
    start, goal = load_start_goal(DATA_ROOT, scene_id)
    road_frac, blocked_frac = check_path(road, solid, start, goal)
    assert road_frac >= 0.9, f"no road under {100 * (1 - road_frac):.0f}% of the path"
    assert blocked_frac <= 0.1, f"obstacles on {100 * blocked_frac:.0f}% of the path"


@pytest.mark.parametrize("scene_id", SCENE_IDS)
def test_start_and_goal_heights_found(scene_id):
    sc = load_scenario(DATA_ROOT, scene_id)
    for name, p in (("start", sc.start), ("goal", sc.goal)):
        assert math.isfinite(p[2]) and -8.0 < p[2] < 1.0, f"{name} z = {p[2]:.2f}"
        assert p[2] != 0.0, "fell back to z = 0: no road Gaussians on the path"


@pytest.mark.parametrize("scene_id", SCENE_IDS)
def test_start_and_goal_sit_on_the_local_road(scene_id):
    """Compare with the median Gaussian height right at the start / goal, near the road 1 m further in."""
    g = _gaussians(scene_id)[0]
    points, _ = path_road_heights(g, *load_start_goal(DATA_ROOT, scene_id))
    measured = 0
    for name, p, inner in (("start", points[0], points[2]), ("goal", points[-1], points[-3])):
        near = g[np.linalg.norm(g[:, :2] - p[:2], axis=1) < 0.75, 2]
        near = near[np.abs(near - inner[2]) < 0.75]
        if len(near) < 10:  # too sparse to measure independently
            continue
        measured += 1
        assert abs(p[2] - np.median(near)) < 0.35, f"{name} z = {p[2]:.2f}, road = {np.median(near):.2f}"
    if not measured:
        pytest.skip("too few Gaussians right at the start and goal")


@pytest.mark.parametrize("scene_id", SCENE_IDS)
def test_road_height_is_continuous(scene_id):
    """No jumps onto tree canopy or facades between samples 0.5 m apart."""
    points, _ = path_road_heights(_gaussians(scene_id)[0], *load_start_goal(DATA_ROOT, scene_id))
    assert np.abs(np.diff(points[:, 2])).max() < 0.6


def test_wrong_frames_are_rejected():
    """Negative control: the check must fail for the mirrored / y-negated conventions."""
    def failures(transform):
        n = 0
        for sid in SCENE_IDS:
            road, solid = _gaussians(sid)
            s, g = load_start_goal(DATA_ROOT, sid)
            pts, s, g = transform(road, solid, s, g)
            r, b = check_path(*pts, s, g)
            n += (r < 0.9) or (b > 0.1)
        return n

    flip_x = np.array([-1.0, 1.0, 1.0])
    mirrored = lambda r, o, s, g: ((r * flip_x, o * flip_x), s, g)
    y_negated = lambda r, o, s, g: ((r, o), s * [1, -1], g * [1, -1])
    assert failures(mirrored) >= 3
    assert failures(y_negated) >= 3
