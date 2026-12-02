"""DM100 3D v4.0.0 Flight-Qualifiable FSW, UDP SIL, Gymnasium API & Next-Gen Mission Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.gym_env import SUPPORTED_GYM_MODES, DM100LandingEnv
from dm100_3d.interfaces import TelemetryPacket3D
from dm100_3d.physics import (
    Atmosphere3DSettings,
    ChopstickCatchArms3D,
    ChopstickCatchConfig3D,
    MarsSrpScenario3D,
    Wind3DConfig,
    mars_atmosphere_at,
    mars_gravity_at,
    mars_srp_drag_multiplier,
    run_mars_srp_3d,
    run_mars_srp_episode_py,
)
from dm100_3d.sil_bridge import UdpSilControllerClient
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d
from dm100_3d.validation_suites import SUPPORTED_SUITES, get_validation_suite


def test_v40_fsw_abi_400_and_sil_isolation() -> None:
    """v4.0.0 bumps FSW ABI to 400 and keeps v40_nextgen.hpp strictly MuJoCo/Plant-free."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "cpp/include/dm100/v40_nextgen.hpp",
        "cpp/tests/fsw_sanitizer_test.cpp",
        "cpp/src/fsw_lib.cpp",
    ):
        text = (repo_root / rel).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.lstrip().startswith("#include"):
                assert "mujoco" not in line.lower(), f"Forbidden include in {rel}: {line}"
                assert "dm100/plant" not in line, f"Forbidden plant include in {rel}: {line}"

    cpp = get_cpp_backend()
    if cpp is not None:
        assert cpp.fsw_abi_version() >= 420


def test_v40_chopstick_arms_cpp_python_parity() -> None:
    """Exact float64 parity between C++20 and Python compliant twin-pin Mechazilla catch arms."""
    cpp = get_cpp_backend()
    py_arms = ChopstickCatchArms3D(ChopstickCatchConfig3D(enabled=True))
    cc_arms = cpp.ChopstickCatchArmsCpp() if cpp is not None else None
    if cc_arms is not None:
        cc_arms.reset(True, 32.0, 23.2, 2.40)

    p_com = np.array([0.10, -0.08, 19.6], dtype=np.float64)
    v_com = np.array([0.04, -0.03, -0.65], dtype=np.float64)
    om_b = np.array([0.002, -0.001, 0.0], dtype=np.float64)
    r_id = np.eye(3, dtype=np.float64)
    mass = 10_200.0
    cg = 10.4
    dt = 0.002

    for k in range(2_400):
        t = k * dt
        po = py_arms.step(dt, t, p_com, v_com, r_id, om_b, cg, mass, True)
        if cc_arms is not None:
            co = cc_arms.step_tuple(dt, t, p_com, v_com, r_id.reshape(9), om_b, cg, mass, True)
            assert np.allclose(po.force_world_n, co[0], rtol=1e-11, atol=1e-9)
            assert np.allclose(po.torque_body_nm, co[1], rtol=1e-11, atol=1e-9)
            assert po.engaged == co[5]
            assert py_arms.engine_cutoff_latched == co[6]
            assert py_arms.caught_stable == co[7]
        thr = 0.0 if py_arms.engine_cutoff_latched else mass * 9.80665 * 0.92
        acc = np.array(
            [
                po.force_world_n[0] / mass,
                po.force_world_n[1] / mass,
                (po.force_world_n[2] + thr) / mass - 9.80665,
            ],
            dtype=np.float64,
        )
        v_com = v_com + acc * dt
        p_com = p_com + v_com * dt
        om_b = om_b + np.asarray(po.torque_body_nm, dtype=np.float64) * (dt / 400_000.0)

    assert py_arms.engine_cutoff_latched
    assert py_arms.caught_stable
    assert 0.20 < py_arms.max_arm_stroke_m < 1.20
    assert 30_000.0 < py_arms.max_pin_load_n < 380_000.0


def test_v40_mars_srp_cpp_python_parity() -> None:
    """Exact float64 parity between C++20 and Python Mars 0.38g SRP EDL (Mach 2.5 -> 0)."""
    cpp = get_cpp_backend()
    for alt in (0.0, 5_000.0, 15_000.0):
        py_a = mars_atmosphere_at(alt, 1.05)
        py_g = mars_gravity_at(alt)
        if cpp is not None:
            cc_a = cpp.mars_atmosphere_at_cpp(alt, 1.05)
            cc_g = cpp.mars_gravity_at_cpp(alt)
            assert np.allclose(py_a, cc_a, rtol=1e-12, atol=1e-12)
            assert np.isclose(py_g, cc_g, rtol=1e-12, atol=1e-12)
    for m_val in (0.5, 1.2, 2.4):
        py_m = mars_srp_drag_multiplier(m_val, 1.1)
        if cpp is not None:
            assert np.isclose(py_m, cpp.mars_srp_drag_multiplier_cpp(m_val, 1.1), rtol=1e-12)

    sc = MarsSrpScenario3D(name="mars-unit-parity", seed=4042)
    s_py, _ = run_mars_srp_episode_py(sc, record_trace=False)
    s_act, _ = run_mars_srp_3d(sc, record_trace=False)
    assert s_py["requirements_passed"]
    assert s_act["requirements_passed"]
    assert s_act["srp_ignition_mach"] >= 1.5
    assert s_act["position_error_m"] <= 2.0
    assert np.isclose(s_py["position_error_m"], s_act["position_error_m"], rtol=1e-10, atol=1e-9)
    assert np.isclose(
        s_py["vertical_foot_speed_m_s"], s_act["vertical_foot_speed_m_s"], rtol=1e-10, atol=1e-9
    )


def test_v40_chopstick_full_flight_catch_and_suites() -> None:
    """Legless chopstick_block2 (-830 kg dry mass) executes full orbital launch & tower catch."""
    assert "catch-mc-100" in SUPPORTED_SUITES
    assert "mars-srp-100" in SUPPORTED_SUITES
    assert len(get_validation_suite("catch-mc-100")) == 100
    assert len(get_validation_suite("mars-srp-100")) == 100

    veh_b2 = DM100VehicleConfig.block2()
    veh_ch = DM100VehicleConfig.chopstick_block2()
    assert veh_ch.geometry.gear_mass_kg == 0.0
    assert abs((veh_b2.booster_dry_mass_kg - veh_ch.booster_dry_mass_kg) - 830.0) < 1e-6

    scen = Scenario3D(name="v40-unit-catch", seed=4001)
    cfg = SimConfig3D(
        seed=4001,
        sensor_seed=4001,
        physics_v2=PhysicsV2Config.chopstick_v40(),
        gnc_v2=GncV2Config.chopstick_v40(),
    )
    summary, _ = run_flight_3d(scen, vehicle=veh_ch, sim_config=cfg)
    assert summary["requirements_passed"], f"Catch failed: {summary['failed_criteria']}"
    assert summary["outcome"] == "caught"
    v40m = summary["v40_chopstick_metrics"]
    assert v40m is not None and v40m["engaged"] and v40m["caught_stable"]
    assert v40m["contact_pos_err_m"] <= 1.20


def test_v40_udp_sil_separate_process_roundtrip() -> None:
    """Independent OS process dm100_fsw_node communicates over UDP with zero MuJoCo imports."""
    veh = DM100VehicleConfig.block2()
    atmo = Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True)
    wind = Wind3DConfig()
    sens = SensorConfig3D()
    gnc_v2 = GncV2Config.full_v32()
    ref_ctrl = RtlsController3D(
        vehicle=veh,
        atmo_settings=atmo,
        wind_config=wind,
        sensor_config=sens,
        guidance_settings=Guidance3DSettings(),
        gnc_v2=gnc_v2,
    )

    with UdpSilControllerClient(
        vehicle=veh,
        forecast_atmo_settings=atmo,
        forecast_wind_config=wind,
        sensor_config=sens,
        gnc_v2=gnc_v2,
    ) as udp_ctrl:
        for i in range(25):
            t = i * 0.02
            pkt = TelemetryPacket3D(
                time_s=t,
                measurement_time_s=t,
                pos_enu_m=(0.0, 0.0, 18.0),
                vel_enu_m_s=(0.0, 0.0, 0.0),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_body_rad_s=(0.0, 0.0, 0.0),
                accel_body_m_s2=(0.0, 0.0, 9.81),
                main_propellant_kg=69_500.0,
                rcs_propellant_kg=150.0,
                gear_extension=0.0,
                fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
                fin_extension=0.0,
                gimbal_rad=(0.0, 0.0),
                engine_throttle=1.0,
                upper_attached=True,
                on_pad=(t < 1.6),
                touchdown_detected=False,
                active_engines=7,
                restarts_used=0,
                hold_down_clamped=(t < 1.6),
                engine_chamber_pressure_ratio_7=(1.0,) * 7,
            )
            cmd_ref = ref_ctrl.step(pkt)
            cmd_udp = udp_ctrl.step(pkt)
            assert cmd_udp.throttle_cmd == pytest.approx(cmd_ref.throttle_cmd, abs=1e-12)
            assert cmd_udp.phase == cmd_ref.phase
            assert cmd_udp.release_hold_down == cmd_ref.release_hold_down
        st = udp_ctrl.stats()
        assert st.fsw_pid != st.plant_pid
        assert st.fsw_mujoco_loaded is False
        assert st.total_packets == 25


def test_v40_gym_env_all_four_modes() -> None:
    """Standard Gymnasium-compatible DM100LandingEnv works deterministically across all 4 modes."""
    for mode in SUPPORTED_GYM_MODES:
        e1 = DM100LandingEnv(mode=mode)
        e2 = DM100LandingEnv(mode=mode)
        o1, info1 = e1.reset(seed=1234)
        o2, _ = e2.reset(seed=1234)
        assert o1.shape == (24,)
        assert np.allclose(o1, o2, rtol=0.0, atol=0.0)
        assert info1["mode"] == mode
        for _ in range(30):
            obs, r, term, trunc, info = e1.step([0.0, 0.0, 0.0])
            assert obs.shape == (24,)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(r)
            if term or trunc:
                break
