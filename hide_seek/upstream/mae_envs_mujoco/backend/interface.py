"""Abstract interface for MuJoCo simulation backends.

Any backend must expose model arrays, data arrays, and the core
physics stepping methods that Hide-and-Seek wrappers depend on.
"""
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class SimulationBackend(ABC):
    """Minimal simulation contract for multi-agent environments.

    The interface mirrors the mujoco-py `MjSim` contract just enough
    that existing modules and wrappers can operate with either the
    legacy `mujoco-py` or the official `mujoco` bindings.

    Properties
    ----------
    model : object
        Accessor for model arrays (name2id lookups, body/geom/site
        attributes, joint and actuator metadata). Must support
        attribute-style access to np.ndarray members.
    data : object
        Accessor for data arrays (qpos, qvel, xpos, ctrl, etc.).
        Must support attribute-style access to np.ndarray members.
    """

    @property
    @abstractmethod
    def model(self) -> Any:
        """Model arrays accessor (name2id, geometry, kinematics)."""
        ...

    @property
    @abstractmethod
    def data(self) -> Any:
        """Data arrays accessor (qpos, qvel, positions, controls)."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset simulation data to model defaults."""
        ...

    @abstractmethod
    def forward(self) -> None:
        """Forward kinematics / dynamics (no integration)."""
        ...

    @abstractmethod
    def step(self) -> None:
        """Advance simulation one physics step."""
        ...

    @abstractmethod
    def get_state(self) -> Any:
        """Capture current simulation state (qpos + qvel + custom).

        Returns an opaque state object that can be passed to `set_state`.
        """
        ...

    @abstractmethod
    def set_state(self, state: Any) -> None:
        """Restore simulation to a previously captured state."""
        ...

    @abstractmethod
    def name2id(self, obj_type: str, name: str) -> int:
        """Resolve a MuJoCo name to an integer id.

        Parameters
        ----------
        obj_type : {'body', 'geom', 'site', 'joint', 'actuator'}
        name : str
            Entity name (e.g. 'agent0:particle').

        Returns
        -------
        int
            Integer index usable with model/data arrays.
        """
        ...

    @abstractmethod
    def render(self, width: int = 480, height: int = 480,
               camera_name: Optional[str] = None) -> np.ndarray:
        """Offscreen RGB rendering.

        Returns
        -------
        np.ndarray
            Shape (height, width, 3), dtype uint8.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Release rendering resources."""
        ...
