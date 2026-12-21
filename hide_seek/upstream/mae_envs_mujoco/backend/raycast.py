"""Raycast implementation for the official mujoco backend.

Replicates the semantics of mujoco_py.functions.mj_ray so that
the existing `raycast` helper in mujoco_worldgen.util.geometry
can work against the official bindings.
"""
import ctypes
from typing import Optional, Tuple

import mujoco
import numpy as np


def official_raycast(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom1_id: Optional[int] = None,
    geom2_id: Optional[int] = None,
    pt1: Optional[np.ndarray] = None,
    pt2: Optional[np.ndarray] = None,
    geom_group: Optional[np.ndarray] = None,
) -> Tuple[float, Optional[int]]:
    """Cast a ray through the MuJoCo scene.

    Parameters
    ----------
    model, data : mujoco objects
    geom1_id : int | None
        Origin geom id. If given, pt1 is derived from geom position.
    geom2_id : int | None
        Target geom id. If given, pt2 is derived from geom position.
    pt1, pt2 : np.ndarray | None
        Explicit 3D points. One of (geom1_id, pt1) and one
        of (geom2_id, pt2) must be provided.
    geom_group : np.ndarray | None
        5-element uint8 array of geom group visibility flags.

    Returns
    -------
    dist : float
        Distance to intersection, or -1 if no hit.
    collision_geom : int | None
        Geom id that was hit, or None.
    """
    assert (geom1_id is None) != (pt1 is None), \
        "geom1_id or pt1 must be specified"
    assert (geom2_id is None) != (pt2 is None), \
        "geom2_id or pt2 must be specified"

    if geom1_id is not None:
        pt1 = data.geom_xpos[geom1_id].copy()
        body1 = model.geom_bodyid[geom1_id]
    else:
        body1 = model.ngeom  # exclude nothing

    if geom2_id is not None:
        pt2 = data.geom_xpos[geom2_id].copy()

    ray_vec = pt2 - pt1
    norm = np.linalg.norm(ray_vec)
    if norm < 1e-12:
        return -1.0, None
    ray_vec = ray_vec / norm

    if geom_group is None:
        geom_group = np.array([1, 1, 1, 1, 1], dtype=np.uint8)

    collision_geom_id = ctypes.c_int(0)
    dist = mujoco.mj_ray(
        model, data,
        pt1.astype(np.float64),
        ray_vec.astype(np.float64),
        geom_group,
        np.array([[0]], dtype=np.uint8),  # flg_static
        body1,
        ctypes.addressof(collision_geom_id),
    )
    hit = collision_geom_id.value if collision_geom_id.value >= 0 else None
    return dist, hit
