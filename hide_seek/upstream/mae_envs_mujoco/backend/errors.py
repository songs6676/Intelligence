"""Unified simulation exceptions for backend-switchable environments."""


class SimulationError(Exception):
    """Raised when the MuJoCo simulation encounters a recoverable error.

    Backends translate backend-specific exception types into this
    single type so that wrapper code (e.g. `DiscardMujocoExceptionEpisodes`)
    does not need per-backend import branches.
    """
    pass


def translate_mujoco_error(exc: Exception) -> SimulationError:
    """Wrap a backend-specific exception as SimulationError."""
    return SimulationError(str(exc))
