"""Scene-frame <-> world-frame transform (no dataset needed). See GitHub issue #4."""
import math

import numpy as np
import pytest

from navbench_gs.scenarios.vid2sim import (
    SCENE_TO_WORLD_QUAT_WXYZ,
    SCENE_TO_WORLD_ROT,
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
    add_scene_mesh(stage, asset, "/World/SceneMesh", translate=(1.0, 2.0, 3.0))
    m = stage.GetPrimAtPath("/World/SceneMesh/geometry/mesh")
    xf = np.array(UsdGeom.Xformable(m).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    world = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3]  # USD matrices act on row vectors
    assert np.allclose(world, scene_to_world(pts) + [1.0, 2.0, 3.0])
    assert m.HasAPI(UsdPhysics.CollisionAPI)
