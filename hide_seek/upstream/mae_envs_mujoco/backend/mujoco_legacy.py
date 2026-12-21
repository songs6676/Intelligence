"""Legacy MujocoPyBackend — wraps an existing mujoco-py MjSim instance.

This adapter exists during migration only. It forwards all calls
to the underlying MjSim so that no behavior changes are introduced
when the backend interface is first wired in.
"""
from typing import Any, Optional

import numpy as np

from mae_envs_mujoco.backend.interface import SimulationBackend


class LegacyMujocoPyBackend(SimulationBackend):
    """Wraps a `mujoco_py.MjSim` and exposes the SimulationBackend contract."""

    _name2id_methods = {
        "body":     "body_name2id",
        "geom":     "geom_name2id",
        "site":     "site_name2id",
        "joint":    "joint_name2id",
        "actuator": "actuator_name2id",
    }

    def __init__(self, sim: Any, mujoco_py_module: Any = None):
        """
        Parameters
        ----------
        sim : mujoco_py.MjSim
            An already-constructed MjSim from the legacy code path.
        mujoco_py_module : module
            Reference to `mujoco_py` (avoids import inside module).
        """
        self._sim = sim
        self._mujoco_py = mujoco_py_module
        if self._mujoco_py is None:
            import mujoco_py as _mp
            self._mujoco_py = _mp

    # ── model / data passthrough ──────────────────────────────────

    @property
    def model(self):
        return self._sim.model

    @property
    def data(self):
        return self._sim.data

    # ── simulation control ──────────────────────────────────────────

    def reset(self) -> None:
        self._sim.reset()

    def forward(self) -> None:
        self._sim.forward()

    def step(self) -> None:
        self._sim.step()

    def get_state(self) -> Any:
        return self._sim.get_state()

    def set_state(self, state: Any) -> None:
        self._sim.set_state(state)
        self._sim.forward()

    # ── name lookup ────────────────────────────────────────────────

    def name2id(self, obj_type: str, name: str) -> int:
        method_name = self._name2id_methods[obj_type]
        return getattr(self._sim.model, method_name)(name)

    # ── render ─────────────────────────────────────────────────────

    def render(self, width: int = 480, height: int = 480,
               camera_name: Optional[str] = None) -> np.ndarray:
        if camera_name is not None:
            return self._sim.render(width, height, camera_name=camera_name)
        return self._sim.render(width, height)

    def close(self) -> None:
        pass
