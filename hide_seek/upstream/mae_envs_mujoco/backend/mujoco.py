"""Official MuJoCo backend using the `mujoco` Python bindings.

Builds MjModel from XML, creates MjData, and exposes the same
contract as LegacyMujocoPyBackend so existing wrappers can work
without changes.
"""
import ctypes
import logging
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from mae_envs_mujoco.backend.interface import SimulationBackend

logger = logging.getLogger(__name__)


# ── Proxy wrappers — route mujoco-py style access to official API ──

class _ModelProxy:
    """Proxy that provides mujoco-py style attribute and method access.

    Official mujoco stores arrays as e.g. `model.body_name`.  This
    proxy adds the legacy `*_name2id` lookup methods and a handful of
    convenience helpers that the mae_envs / mujoco_worldgen code relies
    upon.
    """

    _kind_map = {  # Used by name2id lookups
        "body":     "BODY",
        "geom":     "GEOM",
        "site":     "SITE",
        "joint":    "JOINT",
        "actuator": "ACTUATOR",
    }

    _name_attrs = {  # (adr_attr, count_attr) for name list reconstruction
        "body_names":     ("name_bodyadr", "nbody"),
        "geom_names":     ("name_geomadr", "ngeom"),
        "joint_names":    ("name_jntadr",  "njnt"),
        "site_names":     ("name_siteadr", "nsite"),
        "actuator_names": ("name_actuatoradr", "nu"),
    }

    # mujoco-py → official mujoco attribute renames
    _attr_renames = {
        "eq_active": "eq_active0",
    }

    def __init__(self, model: mujoco.MjModel):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_name_cache", {})

    @property
    def _m(self) -> mujoco.MjModel:
        return object.__getattribute__(self, "_model")

    def _build_name_list(self, list_name: str):
        """Reconstruct a mujoco-py style name list from the flat names buffer."""
        cache = object.__getattribute__(self, "_name_cache")
        if list_name in cache:
            return cache[list_name]
        adr_attr, count_attr = self._name_attrs[list_name]
        addrs = getattr(self._m, adr_attr)
        count = getattr(self._m, count_attr)
        if count == 0:
            result = []
        else:
            names_bytes = self._m.names
            result = []
            for i in range(count):
                start = addrs[i]
                end = names_bytes.find(b'\x00', start)
                result.append(names_bytes[start:end].decode())
        cache[list_name] = result
        return result

    # ── name2id lookups ────────────────────────────────────────────

    def _name2id(self, kind: str, name: str) -> int:
        mjobj = getattr(mujoco.mjtObj, f"mjOBJ_{kind}")
        return mujoco.mj_name2id(self._m, mjobj, name)

    # ── mujoco-py specific convenience methods ─────────────────────

    def get_joint_qpos_addr(self, joint_name: str):
        """Return the qpos address range for a named joint.

        Returns (start, exclusive_end) — matching mujoco-py convention.
        """
        jid = self._name2id("JOINT", joint_name)
        if jid < 0:
            return None
        adr = self._m.jnt_qposadr[jid]
        # For free joints qposadr gives start; size is 7 (3 pos + 4 quat)
        # For hinge/slide it's 1
        if self._m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            return (adr, adr + 7)
        return (adr, adr + 1)

    def get_joint_qvel_addr(self, joint_name: str):
        """Return the qvel address range for a named joint.

        Returns (start, exclusive_end) — matching mujoco-py convention.
        """
        jid = self._name2id("JOINT", joint_name)
        if jid < 0:
            return None
        adr = self._m.jnt_dofadr[jid]
        if self._m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            return (adr, adr + 6)
        return (adr, adr + 1)

    def get_xml(self) -> str:
        """Reconstruct XML from the model (best-effort)."""
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False, mode="w") as f:
            pass
        try:
            mujoco.mj_saveLastXML(f.name)
            with open(f.name) as fh:
                return fh.read()
        finally:
            os.unlink(f.name)

    def get_mjb(self):
        """Return model binary (not supported in open-source MuJoCo)."""
        raise NotImplementedError("get_mjb not available in official mujoco bindings")

    def body_id2name(self, body_id: int) -> str:
        """Return body name for id."""
        return self._build_name_list("body_names")[body_id]

    # ── name list passthrough (mujoco-py compat) ────────────────

    def __getattr__(self, name: str) -> Any:
        # name list properties: body_names, geom_names, joint_names, etc.
        if name in self._name_attrs:
            return self._build_name_list(name)
        model = self._m
        # name2id lookups (e.g. model.body_name2id, model.geom_name2id)
        if name.endswith("_name2id"):
            kind = name[:-len("_name2id")]
            mj_kind = self._kind_map.get(kind, kind.upper())
            def _name2id(n: str) -> int:
                return self._name2id(mj_kind, n)
            return _name2id
        # attribute renames (mujoco-py → official)
        if name in self._attr_renames:
            return getattr(model, self._attr_renames[name])
        return getattr(model, name)


class _DataProxy:
    """Proxy for mujoco MjData that adds mujoco-py convenience methods."""

    def __init__(self, data: mujoco.MjData, model_proxy: _ModelProxy):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_model_proxy", model_proxy)

    @property
    def _d(self) -> mujoco.MjData:
        return object.__getattribute__(self, "_data")

    @property
    def _mp(self) -> _ModelProxy:
        return object.__getattribute__(self, "_model_proxy")

    # ── mujoco-py convenience methods ─────────────────────────────

    def set_joint_qpos(self, name: str, value: np.ndarray):
        """Set joint qpos by name (mujoco-py compat)."""
        addr = self._mp.get_joint_qpos_addr(name)
        if addr is None:
            raise KeyError(f"Joint '{name}' not found")
        start, end = addr
        self._d.qpos[start:end] = np.asarray(value).ravel()[:end-start]

    def get_site_xpos(self, name: str) -> np.ndarray:
        """Return site xpos by name (mujoco-py compat)."""
        sid = self._mp._name2id("SITE", name)
        return self._d.site_xpos[sid].copy()

    # ── generic attribute passthrough ─────────────────────────────

    # mujoco-py → official mujoco data attribute renames
    _data_renames = {
        "body_xpos": "xpos",
        "body_xquat": "xquat",
        "body_xmat": "xmat",
    }

    def __getattr__(self, name: str) -> Any:
        if name in self._data_renames:
            return getattr(self._d, self._data_renames[name])
        return getattr(self._d, name)


# ── State snapshot ────────────────────────────────────────────────

class _State:
    """Serialisable simulation state snapshot (qpos, qvel, time, mocap)."""

    def __init__(self, data: mujoco.MjData):
        self.qpos = data.qpos.copy()
        self.qvel = data.qvel.copy()
        self.time = data.time
        self.mocap_pos = data.mocap_pos.copy() if data.mocap_pos is not None else None
        self.mocap_quat = data.mocap_quat.copy() if data.mocap_quat is not None else None
        self.ctrl = data.ctrl.copy() if data.ctrl is not None else None
        self.act = data.act.copy() if data.act is not None else None


# ── Backend ────────────────────────────────────────────────────────

class MujocoBackend(SimulationBackend):
    """Official MuJoCo backend.

    Parameters
    ----------
    model_xml : str
        MuJoCo MJCF XML string.
    n_substeps : int
        Number of physics steps per environment step.
    render_width : int
        Default offscreen render width (pixels).
    render_height : int
        Default offscreen render height (pixels).
    """

    _obj_type_map = {
        "body":     "BODY",
        "geom":     "GEOM",
        "site":     "SITE",
        "joint":    "JOINT",
        "actuator": "ACTUATOR",
    }

    def __init__(self, model_xml: str, n_substeps: int = 15,
                 render_width: int = 640, render_height: int = 480):
        self.model_xml = model_xml  # Source for the batched training template.
        self._m = mujoco.MjModel.from_xml_string(model_xml)
        self._d = mujoco.MjData(self._m)
        self.nsubsteps = n_substeps  # compat with mujoco-py MjSim
        self.udd_callback = None     # compat

        # Set offscreen framebuffer to support requested resolution
        self._m.vis.global_.offwidth = max(render_width, self._m.vis.global_.offwidth)
        self._m.vis.global_.offheight = max(render_height, self._m.vis.global_.offheight)

        self._model_proxy = _ModelProxy(self._m)
        self._data_proxy = _DataProxy(self._d, self._model_proxy)
        self._render_width = render_width
        self._render_height = render_height
        self._renderer: Any = None
        self._scene: Any = None
        self._camera: Any = None

    # ── properties ─────────────────────────────────────────────────

    @property
    def model(self):
        return self._model_proxy

    @property
    def data(self):
        return self._data_proxy

    # ── simulation control ──────────────────────────────────────────

    def reset(self) -> None:
        mujoco.mj_resetData(self._m, self._d)

    def forward(self) -> None:
        if self.udd_callback is not None:
            self.udd_callback(self)
        mujoco.mj_forward(self._m, self._d)

    def step(self) -> None:
        mujoco.mj_step(self._m, self._d, nstep=self.nsubsteps)

    def get_state(self) -> _State:
        return _State(self._d)

    def set_state(self, state: _State) -> None:
        self._d.qpos[:] = state.qpos
        self._d.qvel[:] = state.qvel
        self._d.time = state.time
        if state.mocap_pos is not None and self._d.mocap_pos is not None:
            self._d.mocap_pos[:] = state.mocap_pos
        if state.mocap_quat is not None and self._d.mocap_quat is not None:
            self._d.mocap_quat[:] = state.mocap_quat
        if state.ctrl is not None and self._d.ctrl is not None:
            self._d.ctrl[:] = state.ctrl
        if state.act is not None and self._d.act is not None:
            self._d.act[:] = state.act
        self.forward()

    # ── name lookup ────────────────────────────────────────────────

    def name2id(self, obj_type: str, name: str) -> int:
        kind = self._obj_type_map[obj_type]
        mjobj = getattr(mujoco.mjtObj, f"mjOBJ_{kind}")
        return mujoco.mj_name2id(self._m, mjobj, name)

    # ── render ─────────────────────────────────────────────────────

    def _ensure_renderer(self):
        if self._renderer is not None:
            return
        self._renderer = mujoco.Renderer(
            self._m, self._render_height, self._render_width)
        self._scene = mujoco.MjvScene(self._m, maxgeom=10000)
        self._camera = mujoco.MjvCamera()
        # 俯视相机：看向场景中心，能看到完整 6x6 区域
        self._camera.lookat[:] = [3.0, 3.0, 0.5]
        self._camera.distance = 12.0
        self._camera.azimuth = 45.0
        self._camera.elevation = -30.0

    def render(self, width: int = 480, height: int = 480,
               camera_name: Optional[str] = None) -> np.ndarray:
        self._ensure_renderer()
        if width != self._render_width or height != self._render_height:
            self._render_width = width
            self._render_height = height
            self._renderer.close()
            self._renderer = None
            self._ensure_renderer()
        self._renderer.update_scene(self._d, self._camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
