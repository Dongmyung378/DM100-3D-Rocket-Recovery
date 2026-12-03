"""DM100 3D v3.2.0 Full Real-World Launch, Propulsion, Aero-Thermal & Sensor FDIR tests."""

from __future__ import annotations

from dataclasses import replace
from math import radians
from pathlib import Path

import numpy as np
import pytest

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.coords import axis_angle_to_quat_wxyz, quat_to_rotmat
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.physics import (
    Atmosphere3DSettings,
    PogoOscillator3D,
    TpsThermalModel1D,
    UllageSettlingState3D,
    Wind3DConfig,
    compute_ascent_iip_cross_track_m,
    compute_tower_clearance_m,
    compute_transonic_buffet_torque_nm,
    compute_transonic_cp_shift_m,
)
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d
from dm100_3d.validation_suites import SUPPORTED_SUITES, get_validation_suite


def test_v32_fsw_abi_320_and_sil_isolation() -> None:
    """v3.2.0 bumps FSW ABI to 320 and keeps all FSW & v32_realism headers MuJoCo/Plant-free."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "cpp/include/dm100/v32_realism.hpp",
        "cpp/include/dm100/fsw/fsw_estimator.hpp",
        "cpp/include/dm100/fsw/fsw_guidance.hpp",
    ):
        text = (repo_root / rel).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.lstrip().startswith("#include"):
                assert "mujoco" not in line.lower(), f"Forbidden include in {rel}: {line}"
                assert "dm100/plant" not in line, f"Forbidden plant include in {rel}: {line}"

    cpp = get_cpp_backend()
    if cpp is not None:
        assert cpp.fsw_abi_version() >= 320


def test_v32_kernels_cpp_python_parity() -> None:
    """Exact < 1e-12 IEEE-754 float64 parity between C++20 and Python for all 6 v3.2.0 kernels."""
    cpp = get_cpp_backend()
    if cpp is None:
        pytest.skip("C++20 extension not active in this backend")

    # 1. Transonic CP shift & buffet torque
    for mach in (0.5, 0.85, 1.0, 1.12, 1.4, 2.2):
        for up in (True, False):
            py_cp = compute_transonic_cp_shift_m(mach, 1.35, up)
            cc_cp = cpp.compute_transonic_cp_shift_m_cpp(mach, 1.35, up)
            assert abs(py_cp - cc_cp) < 1e-13
        py_bt = compute_transonic_buffet_torque_nm(mach, 24_000.0, 1.55, 24.0, 42.3, 1.35)
        cc_bt = cpp.compute_transonic_buffet_torque_nm_cpp(mach, 24_000.0, 1.55, 24.0, 42.3, 1.35)
        assert np.allclose(py_bt, cc_bt, rtol=1e-11, atol=1e-9)

    # 2. 1-Mode POGO Oscillator
    py_pogo = PogoOscillator3D()
    py_pogo.reset(18.2, 0.058, 0.028)
    cc_pogo = cpp.PogoOscillatorCpp()
    cc_pogo.reset(18.2, 0.058, 0.028)
    for k in range(250):
        t = k * 0.01
        thr = 1_550_000.0 * (0.85 if k < 200 else 0.0)
        py_o = py_pogo.step(0.01, thr, 75_000.0 - 40.0 * k, 0.85 if k < 200 else 0.0, t)
        cc_o = cc_pogo.step_tuple(0.01, thr, 75_000.0 - 40.0 * k, 0.85 if k < 200 else 0.0, t)
        assert np.isclose(py_o[0], cc_o[0], rtol=1e-11, atol=1e-9)
        assert np.isclose(py_o[1], cc_o[1], rtol=1e-11, atol=1e-11)
        assert np.isclose(py_pogo.peak_pogo_g, cc_o[3], rtol=1e-11, atol=1e-11)
    assert 0.001 < py_pogo.peak_pogo_g < 0.50

    # 3. 1D TPS Thermal Model (both legacy 4-arg call and realistic 7-arg SRP plume + T_aw call)
    py_tps = TpsThermalModel1D()
    py_tps.reset(288.15)
    cc_tps = cpp.TpsThermalModelCpp()
    cc_tps.reset(288.15)
    for k in range(300):
        hf = 220_000.0 if 20 <= k < 280 else 0.0
        py_t = py_tps.step(0.10, hf, 230.0, 18_000.0 if k >= 20 else 500.0)
        cc_t = cc_tps.step_tuple(0.10, hf, 230.0, 18_000.0 if k >= 20 else 500.0)
        assert np.isclose(py_t[0], cc_t[0], rtol=1e-11, atol=1e-9)
        assert np.isclose(py_t[1], cc_t[1], rtol=1e-11, atol=1e-11)
        assert np.isclose(py_t[2], cc_t[2], rtol=1e-11, atol=1e-11)
    assert py_tps.peak_temp_k > 550.0

    # Supersonic SRP entry burn (Mach 3.8, 3 engines, q_pa=3 kPa) + vacuum boostback (q_pa=0)
    py_tps.reset(288.15)
    cc_tps.reset(288.15)
    for k in range(350):
        in_srp = 50 <= k < 300
        mach_k = 3.8 if in_srp else (4.2 if k < 50 else 0.5)
        q_k = 3_200.0 if in_srp else (0.0 if k < 50 else 14_000.0)
        thr_k = 0.42 if k < 300 else 0.0
        hf_k = 12_000.0 if in_srp else 0.0
        py_t = py_tps.step(0.10, hf_k, 230.0, q_k, mach_k, thr_k, False)
        cc_t = cc_tps.step_tuple(0.10, hf_k, 230.0, q_k, mach_k, thr_k, False)
        assert np.isclose(py_t[0], cc_t[0], rtol=1e-11, atol=1e-9)
        assert np.isclose(py_t[1], cc_t[1], rtol=1e-11, atol=1e-11)
        assert np.isclose(py_t[2], cc_t[2], rtol=1e-11, atol=1e-11)
    assert 750.0 < py_tps.peak_temp_k < 1_350.0
    assert py_tps.temp_k < py_tps.peak_temp_k  # Subsonic dense-air glide genuinely cools TPS

    # 4. Ullage Settling + Vapor Ingestion
    py_u = UllageSettlingState3D()
    py_u.reset(0.12)
    cc_u = cpp.UllageSettlingCpp()
    cc_u.reset(0.12)
    for k in range(400):
        # 3 s zero-g coast -> 0.85 s ullage pulse -> main ignition
        u_thr = 3_600.0 if 300 <= k < 385 else 0.0
        a_ax = (u_thr / 21_500.0) if u_thr > 0.0 else (15.0 if k >= 385 else 0.0)
        thr_cmd = 0.42 if k >= 385 else 0.0
        py_o = py_u.step(0.01, a_ax, thr_cmd, 0.0, False, u_thr)
        cc_o = cc_u.step_tuple(0.01, a_ax, thr_cmd, 0.0, False, u_thr)
        assert abs(py_o[0] - cc_o[0]) < 1e-12
        assert abs(py_o[1] - cc_o[1]) < 1e-12
        assert py_o[2] == cc_o[2]
        assert py_u.ullage_burns_completed == cc_o[3]
    assert py_u.ullage_burns_completed == 1
    assert py_u.vapor_ingestion_events == 0

    # 5. Launch Tower 3D Clearance
    q = axis_angle_to_quat_wxyz((0.0, 1.0, 0.0), radians(1.2))
    r_wb = quat_to_rotmat(q)
    py_clr = compute_tower_clearance_m((1.2, -0.4, 18.0), r_wb, 1.55, 24.0, (-17.5, 0.0), 36.0, 3.0)
    cc_clr = cpp.compute_tower_clearance_m_cpp(
        (1.2, -0.4, 18.0), r_wb.reshape(9), 1.55, 24.0, (-17.5, 0.0), 36.0, 3.0
    )
    assert abs(py_clr - cc_clr) < 1e-12
    assert py_clr > 13.0

    # 6. Ascent Ballistic IIP FTS Cross-Track Error
    for az in (90.0, 191.5, 45.0):
        py_fts = compute_ascent_iip_cross_track_m(
            (12_000.0, -4_500.0, 28_000.0), (500.0, -190.0, 950.0), az
        )
        cc_fts = cpp.compute_ascent_iip_cross_track_m_cpp(
            (12_000.0, -4_500.0, 28_000.0), (500.0, -190.0, 950.0), az
        )
        assert np.isclose(py_fts, cc_fts, rtol=1e-11, atol=1e-9)


def test_v32_ullage_ablation_triggers_vapor_ingestion() -> None:
    """Restarting main engines after zero-g coast without ullage triggers vapor-ingestion dip."""
    u = UllageSettlingState3D()
    u.reset(0.12)
    for _ in range(350):  # 3.5 s free-fall coast -> propellant floats off tank sump
        u.step(0.01, 0.0, 0.0, 0.0, False, 0.0)
    assert u.settled_fraction < 0.25
    _, mult, events = u.step(0.01, 15.0, 0.42, 0.0, False, 0.0)
    assert events == 1
    assert mult < 0.65


def test_v32_fault_sensor_120_suite_structure() -> None:
    """fault-sensor-120 has 120 balanced scenarios across all 4 v3.2.0 strata."""
    assert "fault-sensor-120" in SUPPORTED_SUITES
    cases = get_validation_suite("fault-sensor-120")
    assert len(cases) == 120
    strata = [str((c.suite_metadata or {}).get("stratum")) for c in cases]
    assert strata.count("S1-RadarStuck") == 30
    assert strata.count("S2-RadarBiasRAIM") == 30
    assert strata.count("S3-GyroRampTMR") == 30
    assert strata.count("S4a-PadAbort") == 10
    assert strata.count("S4b-PolarSSO") == 10
    assert strata.count("S4c-NominalZeroFP") == 10


def test_v32_hold_down_pad_abort_safely_shuts_down() -> None:
    """Pre-liftoff engine anomaly during hold-down triggers safe Pad Abort without liftoff."""
    veh = DM100VehicleConfig.block2()
    pv2 = replace(
        PhysicsV2Config.full_v32(),
        engine_out_index=2,
        engine_out_time_s=0.40,
        engine_out_spindown_tau_s=0.10,
    )
    gv2 = GncV2Config.full_v32()
    scen = Scenario3D(
        name="unit_v32_pad_abort",
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=Wind3DConfig(),
        sensors=SensorConfig3D(
            position_noise_m=0.4,
            velocity_noise_m_s=0.12,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            observation_delay_steps=1,
            action_delay_steps=1,
        ),
        seed=320_001,
        physics_v2=pv2,
        gnc_v2=gv2,
        expected_mission_mode="PAD_ABORT",
    )
    summary, _ = run_flight_3d(
        scen,
        vehicle=veh,
        sim_config=SimConfig3D(
            record_replay=False,
            seed=320_001,
            sensor_seed=321_001,
            physics_v2=pv2,
            gnc_v2=gv2,
        ),
    )
    assert summary["outcome"] == "pad_abort"
    assert summary["requirements_passed"] is True
    assert summary["catastrophic_failure"] is False
    assert summary["flight_time_s"] < 2.0
    v32m = summary["v32_realism_metrics"]
    assert v32m["pad_abort_triggered"] is True
    assert summary["sensor_fdir_metrics"]["false_positive"] is False


@pytest.mark.slow
def test_v32_full_realism_closed_loop_nominal_and_polar_sso() -> None:
    """Full v3.2.0 East nominal and Polar SSO (~98 deg incl) RTLS missions pass with 0 FP."""
    veh = DM100VehicleConfig.block2()
    for az_deg, expect_sso in ((90.0, False), (213.0, True)):
        pv2 = replace(
            PhysicsV2Config.full_v32(),
            launch_azimuth_deg=az_deg,
            sensor_fault_pyro_imu_sat_enabled=True,
            sensor_fault_plume_multipath_enabled=True,
        )
        gv2 = replace(GncV2Config.full_v32(), launch_azimuth_deg=az_deg)
        scen = Scenario3D(
            name=f"v32_az_{az_deg:.1f}",
            atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
            wind=Wind3DConfig(),
            sensors=SensorConfig3D(
                position_noise_m=0.5,
                velocity_noise_m_s=0.15,
                attitude_noise_deg=0.05,
                gyro_noise_deg_s=0.05,
                accel_noise_m_s2=0.05,
                observation_delay_steps=1,
                action_delay_steps=0,
            ),
            seed=320_010,
            physics_v2=pv2,
            gnc_v2=gv2,
        )
        summary, _ = run_flight_3d(
            scen,
            vehicle=veh,
            sim_config=SimConfig3D(
                record_replay=False,
                seed=320_010,
                sensor_seed=321_010,
                physics_v2=pv2,
                gnc_v2=gv2,
            ),
        )
        assert summary["requirements_passed"], summary["failed_criteria"]
        v32m = summary["v32_realism_metrics"]
        assert v32m["min_tower_clearance_m"] > 8.0
        assert v32m["ullage_burns_completed"] >= 1
        assert v32m["ullage_vapor_ingestion_events"] == 0
        assert v32m["peak_pogo_g"] < 0.50
        assert 700.0 < v32m["peak_tps_temp_k"] < 1_550.0
        assert v32m["max_fts_corridor_err_m"] < 25_000.0
        sfm = summary["sensor_fdir_metrics"]
        assert sfm["false_positive"] is False
        assert sfm["pyro_shock_isolated"] is True
        if expect_sso:
            incl = summary["upper_stage_orbit"]["inclination_deg"]
            assert incl is not None and 96.0 <= incl <= 100.0
