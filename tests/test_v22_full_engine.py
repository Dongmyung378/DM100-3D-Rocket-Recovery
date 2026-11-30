"""Tier-1 unit, parity, and SIL-isolation tests for DM100 3D v2.2.0 full C++20 engine."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from dm100_3d._backend import (
    active_backend_name,
    backend_override,
    cpp_module_available,
    get_cpp_backend,
    use_cpp_full_engine,
)
from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
    mass_properties_3d,
)
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fsw_library_source_has_zero_plant_or_mujoco_dependencies() -> None:
    """Compile-time SIL audit: dm100_fsw headers/sources must never touch MuJoCo or Plant."""
    fsw_files = [
        *sorted((REPO_ROOT / "cpp" / "include" / "dm100" / "abi").glob("*.hpp")),
        *sorted((REPO_ROOT / "cpp" / "include" / "dm100" / "fsw").glob("*.hpp")),
        REPO_ROOT / "cpp" / "src" / "fsw_lib.cpp",
    ]
    assert len(fsw_files) >= 6
    forbidden_tokens = ("#include <mujoco", "mjModel", "mjData", "mj_step", "dm100/plant/")
    for path in fsw_files:
        code_lines = [
            line.split("//", 1)[0] for line in path.read_text(encoding="utf-8").splitlines()
        ]
        code_text = "\n".join(code_lines)
        for tok in forbidden_tokens:
            assert tok not in code_text, (
                f"Forbidden Plant/MuJoCo token {tok!r} found in FSW file {path}"
            )


def test_backend_selector_v22_modes() -> None:
    """Verify DM100_BACKEND supports auto, cpp_full, cpp, cpp_kernels, and python."""
    with backend_override("python") as name:
        assert name == "python"
        assert active_backend_name() == "python"
        assert get_cpp_backend() is None
        assert not use_cpp_full_engine()

    if cpp_module_available():
        with backend_override("cpp_kernels") as name:
            assert name == "cpp_kernels"
            assert get_cpp_backend() is not None
            assert not use_cpp_full_engine()

        with backend_override("cpp_full") as name:
            assert name == "cpp_full"
            assert get_cpp_backend() is not None
            assert use_cpp_full_engine()

        with backend_override("auto") as name:
            assert name == "cpp"
            assert get_cpp_backend() is not None
            assert use_cpp_full_engine()


@pytest.mark.skipif(not cpp_module_available(), reason="C++20 _dm100_cpp extension unavailable")
def test_v22_abi_and_mujoco_bridge_versions() -> None:
    """Verify compiled FSW ABI and runtime MuJoCo dynamic C-API bridge handshake."""
    with backend_override("cpp_full"):
        cpp = get_cpp_backend()
        assert cpp is not None
        assert cpp.fsw_abi_version() >= 220
        assert cpp.mujoco_bridge_version() == mujoco.mj_version()


@pytest.mark.skipif(not cpp_module_available(), reason="C++20 _dm100_cpp extension unavailable")
@pytest.mark.parametrize("dual_tank", [False, True])
@pytest.mark.parametrize("upper_attached", [True, False])
def test_mass_properties_3d_cpp_bit_exact(dual_tank: bool, upper_attached: bool) -> None:
    """C++20 ABI mass_properties_3d_cpp matches Python mass_properties_3d to <1e-13."""
    veh = DM100VehicleConfig()
    pv2 = PhysicsV2Config.full_v2()
    total_mass = 99_500.0 if upper_attached else 19_200.0
    gear_ext = 0.0 if upper_attached else 0.75
    rcs_prop = 240.0 if dual_tank else None

    mp_py = mass_properties_3d(
        total_mass,
        gear_ext,
        vehicle=veh,
        upper_attached=upper_attached,
        airframe_mass_offset_kg=120.0,
        inertia_scale=1.03,
        inertia_roll_scale=0.97,
        dual_tank=dual_tank,
        rcs_propellant_kg=rcs_prop,
        dual_tank_geom=pv2.dual_tank_geometry if dual_tank else None,
    )
    with backend_override("cpp_full"):
        cpp = get_cpp_backend()
        assert cpp is not None
        res = cpp.mass_properties_3d_cpp(
            total_mass,
            gear_ext,
            veh,
            upper_attached,
            120.0,
            1.03,
            0.97,
            dual_tank,
            rcs_prop,
        )
    assert abs(res[0] - mp_py.total_mass_kg) <= 1e-12
    assert abs(res[1] - mp_py.cg_station_m) <= 1e-13
    for i in range(3):
        assert abs(res[2][i] - mp_py.inertia_diag_kg_m2[i]) <= 1e-9
    assert abs(res[3] - mp_py.fuel_height_m) <= 1e-13


@pytest.mark.skipif(not cpp_module_available(), reason="C++20 _dm100_cpp extension unavailable")
@pytest.mark.parametrize(
    ("v2_enabled", "strict_isolation"),
    [(False, False), (True, False), (True, True)],
)
def test_short_horizon_closed_loop_parity_three_backends(
    v2_enabled: bool, strict_isolation: bool
) -> None:
    """3-second closed-loop liftoff parity across cpp_full, cpp_kernels, and python (<1e-12 m)."""
    pv2 = PhysicsV2Config.full_v2() if v2_enabled else PhysicsV2Config()
    gv2 = GncV2Config.full_v2() if v2_enabled else GncV2Config()
    scen = Scenario3D(
        sensors=SensorConfig3D(
            gyro_bias_deg_s=(0.04, -0.03, 0.02),
            accel_bias_m_s2=(0.02, -0.015, 0.01),
            observation_delay_steps=1,
            action_delay_steps=1,
        )
    )
    cfg = SimConfig3D(
        deadline_s=3.0,
        record_replay=True,
        physics_v2=pv2,
        gnc_v2=gv2,
        strict_fsw_isolation=strict_isolation,
    )

    with backend_override("cpp_full"):
        s_full, f_full = run_flight_3d(scen, sim_config=cfg)
    with backend_override("cpp_kernels"):
        s_kern, f_kern = run_flight_3d(scen, sim_config=cfg)
    with backend_override("python"):
        s_py, f_py = run_flight_3d(scen, sim_config=cfg)

    assert len(f_full) == len(f_kern) == len(f_py) > 100
    assert s_full["outcome"] == s_kern["outcome"] == s_py["outcome"]

    for ref_label, f_ref in (("cpp_kernels", f_kern), ("python", f_py)):
        p_full = np.asarray([fr.pos_enu_m for fr in f_full], dtype=float)
        p_ref = np.asarray([fr.pos_enu_m for fr in f_ref], dtype=float)
        v_full = np.asarray([fr.vel_enu_m_s for fr in f_full], dtype=float)
        v_ref = np.asarray([fr.vel_enu_m_s for fr in f_ref], dtype=float)
        q_full = np.asarray([fr.quat_wxyz for fr in f_full], dtype=float)
        q_ref = np.asarray([fr.quat_wxyz for fr in f_ref], dtype=float)
        thr_full = np.asarray([fr.throttle for fr in f_full], dtype=float)
        thr_ref = np.asarray([fr.throttle for fr in f_ref], dtype=float)
        assert np.max(np.abs(p_full - p_ref)) < 1e-12, f"pos mismatch vs {ref_label}"
        assert np.max(np.abs(v_full - v_ref)) < 1e-12, f"vel mismatch vs {ref_label}"
        assert np.max(np.abs(q_full - q_ref)) < 1e-13, f"quat mismatch vs {ref_label}"
        assert np.max(np.abs(thr_full - thr_ref)) < 1e-13, f"throttle mismatch vs {ref_label}"
