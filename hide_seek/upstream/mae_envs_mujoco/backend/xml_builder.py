"""Extract MuJoCo XML from WorldBuilder without creating MjSim.

WorldBuilder.to_xml_dict + unparse_dict produces valid MJCF XML.
We capture this independently of get_sim() so the official backend
can construct MjModel directly.
"""
from typing import Any, Dict, Tuple


def extract_xml_from_worldbuilder(builder: Any) -> Tuple[str, Dict[str, Any]]:
    """Extract MJCF XML string and xinit dict from a compiled WorldBuilder.

    Parameters
    ----------
    builder : mujoco_worldgen.WorldBuilder
        Must already have `compile()` and `set_absolute_position()` called.

    Returns
    -------
    xml_str : str
        Complete MJCF XML.
    xinit_dict : dict
        Mapping of joint names to initial qpos values.
    """
    from mujoco_worldgen.parser import unparse_dict

    xml_dict = builder.to_xml_dict()
    xinit_dict = builder.to_xinit()
    xml_str = unparse_dict(xml_dict)
    return xml_str, xinit_dict
