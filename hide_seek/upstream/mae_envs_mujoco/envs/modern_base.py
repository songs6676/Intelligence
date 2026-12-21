"""Modern multi-agent Base environment backed by official mujoco.

Wraps `mujoco_worldgen.WorldBuilder` for world generation but uses
`MujocoBackend` (official `mujoco` bindings) for simulation instead
of the unmaintained `mujoco-py`.
"""
import logging
from collections import OrderedDict
from typing import Any

import mujoco
import numpy as np

from mujoco_worldgen import Floor, WorldBuilder, WorldParams, Env
from mae_envs_mujoco.backend.mujoco import MujocoBackend
from mae_envs_mujoco.backend.xml_builder import extract_xml_from_worldbuilder

logger = logging.getLogger(__name__)


class ModernBase(Env):
    """Multi-agent Base environment using official mujoco backend.

    Behaves identically to `mae_envs.envs.base.Base` from the outside
    (same module/wrapper stack), but replaces `mujoco_py.MjSim` with
    `MujocoBackend`.
    """

    def __init__(self, horizon=250, n_substeps=5, n_agents=2,
                 floor_size=6., grid_size=30,
                 action_lims=(-1.0, 1.0), deterministic_mode=False,
                 **kwargs):
        super().__init__(get_sim=self._get_sim,
                         get_obs=self._get_obs,
                         action_space=tuple(action_lims),
                         horizon=horizon,
                         deterministic_mode=deterministic_mode)
        self.n_agents = n_agents
        self.metadata = {}
        self.metadata['n_actors'] = n_agents
        self.horizon = horizon
        self.n_substeps = n_substeps
        if not isinstance(floor_size, (tuple, list, np.ndarray)):
            self.floor_size_dist = [floor_size, floor_size]
        else:
            self.floor_size_dist = list(floor_size)
        self.grid_size = grid_size
        self.kwargs = kwargs
        self.placement_grid = np.zeros((grid_size, grid_size))
        self.modules = []

    def add_module(self, module):
        self.modules.append(module)

    def _get_obs(self, sim):
        """Loop through modules, call observation_step, merge results."""
        obs = {}
        for module in self.modules:
            obs.update(module.observation_step(self, sim))
        return obs

    # ── World generation + backend creation ──────────────────────

    def _get_sim(self, seed):
        """Generate world via WorldBuilder, then create MujocoBackend.

        Mirrors `mae_envs.envs.base.Base._get_sim` but replaces the
        `builder.get_sim()` → `MjSim` path with XML extraction →
        `MujocoBackend`.
        """
        self.floor_size = np.random.uniform(
            self.floor_size_dist[0], self.floor_size_dist[1])
        self.metadata['floor_size'] = self.floor_size

        world_params = WorldParams(
            size=(self.floor_size, self.floor_size, 2.5),
            num_substeps=self.n_substeps)

        # Retry loop — worldgen placement may fail
        successful_placement = False
        failures = 0
        while not successful_placement:
            if (failures + 1) % 10 == 0:
                logger.warning(
                    f"Failed {failures} times in creating environment")

            builder = WorldBuilder(world_params, seed)
            floor = Floor()
            builder.append(floor)

            self.placement_grid = np.zeros((self.grid_size, self.grid_size))

            successful_placement = np.all([
                module.build_world_step(self, floor, self.floor_size)
                for module in self.modules
            ])
            failures += 1

        # Finalize worldgen — same steps as WorldBuilder.get_sim()
        builder.placements = OrderedDict()
        builder.placements["top"] = {"origin": np.zeros(3),
                                      "size": world_params.size}
        name_indexes = OrderedDict()
        builder.to_names(name_indexes)
        builder.compile(builder.random_state, world_params=world_params)
        builder.set_absolute_position((0, 0, 0))

        xml_str, xinit_dict = extract_xml_from_worldbuilder(builder)

        # Create the official mujoco backend
        backend = MujocoBackend(xml_str, n_substeps=self.n_substeps)

        # Apply xinit (set initial joint positions)
        for name, value in xinit_dict.items():
            backend.data.set_joint_qpos(name, value)
        # Choose the starting heading before computing any visibility masks.
        for i, angle in enumerate(getattr(self, 'spawn_angles', ())):
            backend.data.set_joint_qpos(f'agent{i}:rz', angle)

        # EQ_WELD mocap fixup (mirrors WorldBuilder.get_sim)
        _m = backend._m
        if _m.nmocap > 0 and _m.eq_data is not None:
            for i in range(_m.eq_data.shape[0]):
                if _m.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:
                    _m.eq_data[i, :] = np.array(
                        [0., 0., 0., 1., 0., 0., 0.])

        # udd_callbacks from worldgen
        udd_callbacks = builder.to_udd_callback() or []
        if len(udd_callbacks) > 0:
            def merged_udd_callback(sim):
                ret = {}
                for cb in udd_callbacks:
                    ret.update(cb(sim))
                return ret
            backend.udd_callback = merged_udd_callback

        # Run module modify_sim_step
        self._backend = backend
        for module in self.modules:
            module.modify_sim_step(self, backend)

        # Post-process: ensure qpos/qvel idx arrays are proper int lists.
        for module in self.modules:
            for attr in dir(module):
                if attr.endswith(('_qpos_idxs', '_qvel_idxs')):
                    val = getattr(module, attr, None)
                    if val is not None and hasattr(val, '__iter__'):
                        parts = [np.array(v, dtype=int).ravel().tolist() for v in val]
                        logger.info(f"{type(module).__name__}.{attr}: lens={[len(p) for p in parts]}")
                        # Build a true object array of plain Python lists
                        fixed = np.empty(len(parts), dtype=object)
                        for i, p in enumerate(parts):
                            fixed[i] = p
                        setattr(module, attr, fixed)

        return backend
