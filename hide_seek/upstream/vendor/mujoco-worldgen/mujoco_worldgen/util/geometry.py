import numpy as np
from ctypes import c_int, addressof
from math import sqrt

def _get_raw_model_data(sim):
    """Extract raw MjModel/MjData from sim, handling proxy wrappers."""
    model = getattr(sim, 'model', None)
    data = getattr(sim, 'data', None)
    if model is not None and hasattr(model, '_model'):
        model = model._model
    if data is not None and hasattr(data, '_data'):
        data = data._data
    return model, data


def raycast(sim, geom1_id=None, geom2_id=None, pt1=None, pt2=None, geom_group=None):
    '''
        Given a mujoco sim, from a geom to a geom, point to a point
        Args:
            sim: Mujoco sim object
            geom1 (int), id of geom ray originates from
            geom2 (int), id of geom ray points to
            p1 (np.ndarray[3]): 3D point ray originates from
            p2 (np.ndarray[3]): 3D point ray points to
            geom_group: one-hot list determining which of the five geom groups
                        should be visible to the raycast
    '''
    assert (geom1_id is None) != (pt1 is None), "geom1_id or p1 must be specified"
    assert (geom2_id is None) != (pt2 is None), "geom2_id or p2 must be specified"
    if geom1_id is not None:
        pt1 = sim.data.geom_xpos[geom1_id]
        body1 = sim.model.geom_bodyid[geom1_id]
    else:
        body1 = np.max(sim.model.geom_bodyid) + 1
    if geom2_id is not None:
        pt2 = sim.data.geom_xpos[geom2_id]

    ray_direction = pt2 - pt1
    ray_direction /= sqrt(ray_direction[0] ** 2 + ray_direction[1] ** 2 + ray_direction[2] ** 2)

    if geom_group is not None:
        geom_group = np.array(geom_group).astype(np.uint8)
    else:
        geom_group = np.array([1, 1, 1, 1, 1]).astype(np.uint8)

    model, data = _get_raw_model_data(sim)
    geomid_out = np.zeros(1, dtype=np.int32)

    # Try official mujoco bindings first
    try:
        import mujoco
        # Pad geom_group to 6 elements (official API requires length 6)
        gg = np.zeros(6, dtype=np.uint8)
        gg[:len(geom_group)] = geom_group
        dist = mujoco.mj_ray(model, data,
                             pt1.astype(np.float64),
                             ray_direction.astype(np.float64),
                             gg,
                             1,
                             int(body1),
                             geomid_out)
        collision_geom = int(geomid_out[0]) if geomid_out[0] >= 0 else None
        return dist, collision_geom
    except ImportError:
        import ctypes
        c_arr = (ctypes.c_int*1)(0)
        from mujoco_py import functions
        dist = functions.mj_ray(model, data,
                                pt1, ray_direction, geom_group,
                                np.array([[0]]).astype(np.uint8),
                                body1, ctypes.addressof(c_arr))
        collision_geom = c_arr[0] if c_arr[0] != -1 else None
        return dist, collision_geom

    # Unreachable if mujoco-py succeeded
    return -1.0, None
