"""DM100-R 3D v7.0: Flight-Certified ISO C++20 Reusable Launch Vehicle Simulator & Benchmark.

Uses PEP 562 lazy module attributes so importing `dm100_3d` inside an isolated flight-software
process (`dm100_3d.sil_bridge` / `dm100_fsw_node`) NEVER pulls in `mujoco` or plant modules.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "7.0.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DM100Full6DOFEnv": ("dm100_3d.gym_env", "DM100Full6DOFEnv"),
    "DM100LandingEnv": ("dm100_3d.gym_env", "DM100LandingEnv"),
    "DM100VehicleConfig": ("dm100_3d.config", "DM100VehicleConfig"),
    "GncV2Config": ("dm100_3d.config", "GncV2Config"),
    "GymEnvConfig": ("dm100_3d.gym_env", "GymEnvConfig"),
    "MlpPolicy3D": ("dm100_3d.rl.mlp_policy", "MlpPolicy3D"),
    "PhysicsV2Config": ("dm100_3d.config", "PhysicsV2Config"),
    "Scenario3D": ("dm100_3d.sim_3d", "Scenario3D"),
    "SimConfig3D": ("dm100_3d.sim_3d", "SimConfig3D"),
    "active_backend_name": ("dm100_3d._backend", "active_backend_name"),
    "build_terminal_rl_obs": ("dm100_3d.rl.mlp_policy", "build_terminal_rl_obs"),
    "get_cpp_backend": ("dm100_3d._backend", "get_cpp_backend"),
    "run_flight_3d": ("dm100_3d.sim_3d", "run_flight_3d"),
}

__all__ = [
    "DM100Full6DOFEnv",
    "DM100LandingEnv",
    "DM100VehicleConfig",
    "GncV2Config",
    "GymEnvConfig",
    "MlpPolicy3D",
    "PhysicsV2Config",
    "Scenario3D",
    "SimConfig3D",
    "__version__",
    "active_backend_name",
    "build_terminal_rl_obs",
    "get_cpp_backend",
    "run_flight_3d",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val
