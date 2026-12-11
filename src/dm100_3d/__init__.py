"""DM100-R 3D v7.0: Flight-Certified ISO C++20 Reusable Launch Vehicle Simulator & Benchmark."""

from __future__ import annotations

from dm100_3d._backend import active_backend_name, get_cpp_backend
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.gym_env import DM100Full6DOFEnv, DM100LandingEnv, GymEnvConfig
from dm100_3d.rl.mlp_policy import MlpPolicy3D, build_terminal_rl_obs
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d

__version__ = "7.0.0"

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
