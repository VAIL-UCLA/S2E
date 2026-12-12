"""Place vid2sim scene assets on a USD stage in the NavBench-GS world frame.

Only needs ``pxr`` (works inside Isaac Sim, or with ``pip install usd-core``).
"""
from __future__ import annotations

from navbench_gs.scenarios.vid2sim import SCENE_TO_WORLD_QUAT_WXYZ


def add_scene_mesh(stage, mesh_usd: str, prim_path: str = "/World/SceneMesh",
                   translate=(0.0, 0.0, 0.0), collision: bool = True, visible: bool = True):
    """Reference ``tsdf_fusion_post.usd`` and rotate it from the scene frame into the world frame.

    ``translate`` shifts the whole scene (e.g. to an env origin); start/goal from
    :func:`navbench_gs.scenarios.vid2sim.load_scenario` must be shifted by the same amount.
    The TSDF mesh has little road surface; add a ground plane through ``start`` and ``goal``
    for the robot to drive on. The road is sloped in many scenes (``Vid2SimScenario.slope``),
    so a horizontal plane at the start's road height does not follow it.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(mesh_usd)

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    D = UsdGeom.XformOp.PrecisionDouble  # the asset authors double-precision ops
    w, x, y, z = SCENE_TO_WORLD_QUAT_WXYZ
    xform.AddTranslateOp(precision=D).Set(Gf.Vec3d(*translate))
    xform.AddOrientOp(precision=D).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    xform.AddScaleOp(precision=D).Set(Gf.Vec3d(1.0, 1.0, 1.0))

    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            api = UsdPhysics.CollisionAPI.Apply(p)
            api.CreateCollisionEnabledAttr().Set(collision)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Set(False)

    if not visible:
        UsdGeom.Imageable(prim).MakeInvisible()
    return prim
