"""Scene-frame <-> world-frame transform and road heights (no dataset needed). See GitHub issue #4."""
import math

import numpy as np
import pytest

from navbench_gs.scenarios.vid2sim import (
    SCENE_TO_WORLD_QUAT_WXYZ,
    SCENE_TO_WORLD_ROT,
    ground_height,
    path_road_heights,
    scene_to_world,
    world_to_scene,
)


def _quat_to_matrix(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def test_rotation_is_proper():
    assert np.allclose(SCENE_TO_WORLD_ROT @ SCENE_TO_WORLD_ROT.T, np.eye(3))
    assert math.isclose(np.linalg.det(SCENE_TO_WORLD_ROT), 1.0)


def test_quaternion_matches_matrix():
    assert np.allclose(_quat_to_matrix(*SCENE_TO_WORLD_QUAT_WXYZ), SCENE_TO_WORLD_ROT)


def test_camera_axes_map_to_world():
    # OpenCV camera: x right, y down, z forward  ->  world: x right, z up, y forward
    assert np.allclose(scene_to_world([1, 0, 0]), [1, 0, 0])
    assert np.allclose(scene_to_world([0, 1, 0]), [0, 0, -1])
    assert np.allclose(scene_to_world([0, 0, 1]), [0, 1, 0])


def test_roundtrip():
    p = np.random.default_rng(0).normal(size=(100, 3)) * 20
    assert np.allclose(world_to_scene(scene_to_world(p)), p)


def _sloped_road(rng, n=20_000):
    """A road along +y climbing 10 %: z = 0.1 * y - 3."""
    xy = rng.uniform([-4, -5], [4, 25], size=(n, 2))
    return np.c_[xy, 0.1 * xy[:, 1] - 3 + rng.normal(scale=0.02, size=n)]


def test_road_height_ignores_canopy_at_the_goal():
    rng = np.random.default_rng(0)
    road = _sloped_road(rng)
    at_goal = road[:, 1] > 17
    road = np.r_[road[~at_goal], road[at_goal][::10]]  # sparse road, dense canopy above it
    canopy = rng.uniform([-4, 17, 2], [4, 25, 5], size=(40_000, 3))
    g = np.r_[road, canopy]
    assert ground_height(g, (0, 20)) > 1.0  # the plain percentile lands on the canopy
    points, on_road = path_road_heights(g, (0, 0), (0, 20))
    assert on_road.all()
    assert np.allclose(points[:, 2], 0.1 * points[:, 1] - 3, atol=0.3)


def test_road_height_bridges_gaps():
    road = _sloped_road(np.random.default_rng(0))
    road = road[(road[:, 1] < 8) | (road[:, 1] > 14)]
    points, on_road = path_road_heights(road, (0, 0), (0, 20))
    assert not on_road.all() and on_road[[0, -1]].all()
    assert np.allclose(points[:, 2], 0.1 * points[:, 1] - 3, atol=0.3)


def test_road_height_is_nan_without_road():
    points, on_road = path_road_heights(np.zeros((0, 3)), (0, 0), (0, 20))
    assert np.isnan(points[:, 2]).all() and not on_road.any()


def test_add_scene_mesh_applies_the_same_transform(tmp_path):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    from navbench_gs.scenarios.usd import add_scene_mesh

    # A stand-in for tsdf_fusion_post.usd: Xform/geometry/mesh with identity ops.
    asset = str(tmp_path / "mesh.usd")
    src = Usd.Stage.CreateNew(asset)
    root = UsdGeom.Xform.Define(src, "/tsdf_fusion_post")
    src.SetDefaultPrim(root.GetPrim())
    pts = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 10.0], [0.0, -1.0, 0.0]])
    mesh = UsdGeom.Mesh.Define(src, "/tsdf_fusion_post/geometry/mesh")
    mesh.CreatePointsAttr([tuple(p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    src.Save()

    stage = Usd.Stage.CreateInMemory()
    sibling = UsdGeom.Mesh.Define(stage, "/World/SceneMesh2/mesh").GetPrim()
    add_scene_mesh(stage, asset, "/World/SceneMesh", translate=(1.0, 2.0, 3.0))
    m = stage.GetPrimAtPath("/World/SceneMesh/geometry/mesh")
    xf = np.array(UsdGeom.Xformable(m).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    world = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3]  # USD matrices act on row vectors
    assert np.allclose(world, scene_to_world(pts) + [1.0, 2.0, 3.0])
    assert m.HasAPI(UsdPhysics.CollisionAPI)
    assert not sibling.HasAPI(UsdPhysics.CollisionAPI)  # only the scene's own prims are touched
