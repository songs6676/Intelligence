"""Build a static MuJoCo topology for each family of maps."""
from pathlib import Path
import os
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from quadrant import Arena, reset
from recurrent import torch

os.environ.setdefault("WARP_CACHE_PATH", str(Path(__file__).parent / ".source" / "warp-cache"))
import warp as wp
import mujoco_warp as mjw
from mujoco_warp._src.types import vec6


def wall_slots(map_kind):
    return {'quadrant': 4, 'rooms': 6}[map_kind]


def template(map_kind='quadrant'):
    # Each seed fills all wall slots in its respective template.
    slots = wall_slots(map_kind)
    first = 6 + slots
    a = Arena(quadrant=True, map_kind=map_kind)
    try:
        reset(a, 3 if map_kind == 'quadrant' else 1, False)
        assert len(a.walls) == slots
        root = ET.fromstring(a.env.unwrapped.sim.model_xml)
        assert a.env.grab_radius == a.locks.lock_radius == .25 and not a.env.grab_exclusive
        equality = root.find("equality")
        equality.clear()
        for i in range(4):
            for j in ("moveable_box0", "moveable_box1", "ramp0:ramp"):
                ET.SubElement(equality, "weld", body1=f"agent{i}:particle", body2=j, active="false")
        m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        assert m.nv == m.nq == 28 and m.nu == 12 and m.neq == 12
        assert np.array_equal(m.geom_bodyid[first-1:], first+np.r_[np.repeat(np.arange(4),3),4,5,6])
        assert np.array_equal(m.eq_obj2id, first+np.tile([4,5,6],4))
        assert np.array_equal(m.jnt_bodyid,first+np.repeat(np.arange(7),4))
        # jnt_limited is shared. The per-world range switches from effectively
        # unbounded to [current position, current position] on a new lock.
        m.jnt_limited[16:24] = True
        m.jnt_range[16:24] = [-1.e6,1.e6]
        # A ramp pressed into a corner can generate several almost redundant
        # constraint rows. In f32 the Newton solve occasionally became singular.
        # Use a single convex CCD contact instead of changing task friction.
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
        return m
    finally:
        a.env.close()


def create(count, map_kind='quadrant'):
    if not torch.cuda.is_available():
        raise RuntimeError('MuJoCo Warp training requires CUDA')
    cpu = template(map_kind)
    fields = ('geom_size','geom_aabb','geom_rbound','body_pos','jnt_range','eq_data')
    m = mjw.put_model(cpu, batch_sizes={field:count for field in fields})
    d = mjw.make_data(cpu, nworld=count, nconmax=48, njmax=192)
    return m,d


class Rays:
    def __init__(self,n,first=10):
        # 30 horizontal lidar rays + 3 other agents, 2 boxes and 1 ramp per observer.
        self.origin=wp.empty((n,144),dtype=wp.vec3)
        self.direction=wp.empty_like(self.origin)
        self.normal=wp.empty_like(self.origin)
        self.dist=wp.empty((n,144),dtype=float)
        self.ids=wp.empty((n,144),dtype=int)
        self.excluded=wp.array(np.repeat(np.arange(first,first+4),36),dtype=int)

    def cast(self,m,d):
        mjw.rays(m,d,self.origin,self.direction,vec6(-1,-1,-1,-1,-1,-1),
                 True,self.excluded,self.dist,self.ids,self.normal)
