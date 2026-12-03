"""Verification suite for DM100-R flagship vehicle spec, Stage 2 physics, CSI gate, and UDP SIL."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.gnc.stability_analysis import verify_dm100_r_csi_gate
from dm100_3d.physics.orbit_3d import evaluate_upper_stage_orbit_3d
from dm100_3d.sil_bridge import UdpSilControllerClient, locate_native_fsw_daemon
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def test_dm100_r_mass_budget_and_block2_non_regression() -> None:
    """DM100-R holds exact 100,000 kg GLOW while legacy Block 2 stays frozen."""
    v = DM100VehicleConfig.dm100_r()
    assert v.vehicle_name == "DM100-R"
    assert v.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert v.booster_dry_mass_kg == pytest.approx(6_650.0, abs=1e-9)
    assert v.booster_wet_mass_kg == pytest.approx(76_000.0, abs=1e-9)
    assert v.upper_stage.total_mass_kg == pytest.approx(24_000.0, abs=1e-9)
    assert v.geometry.engine_mass_kg == pytest.approx(1_330.0)
    assert v.geometry.airframe_mass_kg == pytest.approx(3_770.0)
    assert v.geometry.gear_mass_kg == pytest.approx(950.0)
    assert v.fins.mass_kg == pytest.approx(600.0)
    assert v.geometry.upper_length_m == pytest.approx(9.2)
    assert v.propellant.main_propellant_kg == pytest.approx(69_230.0)
    assert v.propellant.rcs_propellant_kg == pytest.approx(120.0)
    assert v.propulsion.sea_level_isp_s == pytest.approx(332.0)
    assert v.upper_stage.dry_mass_kg == pytest.approx(1_450.0)
    assert v.upper_stage.fairing_mass_kg == pytest.approx(220.0)
    assert v.upper_stage.fairing_jettison_alt_m == pytest.approx(110_000.0)
    assert v.upper_stage.propellant_mass_kg == pytest.approx(20_830.0)
    assert v.upper_stage.payload_mass_kg == pytest.approx(1_500.0)
    assert v.upper_stage.vacuum_isp_s == pytest.approx(380.0)
    assert v.upper_stage.use_peg_guidance is True
    assert v.upper_stage.max_axial_g == pytest.approx(4.5)
    assert v.upper_stage.deorbit_dv_m_s == pytest.approx(180.0)

    # Legacy Block 2 preset must remain strictly untouched for non-regression
    b2 = DM100VehicleConfig.block2()
    assert b2.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert b2.upper_stage.payload_mass_kg == pytest.approx(1_800.0)
    assert b2.upper_stage.vacuum_isp_s == pytest.approx(395.0)
    assert b2.upper_stage.fairing_mass_kg == pytest.approx(0.0)
    assert b2.upper_stage.use_peg_guidance is False
    assert b2.upper_stage.deorbit_dv_m_s == pytest.approx(0.0)


def test_dm100_r_12_regime_csi_bode_gate() -> None:
    """All 12 DM100-R CSI Bode regimes pass GM>=6 dB, PM>=35 deg, Flex1/2<=-10 dB."""
    reports = verify_dm100_r_csi_gate()
    assert len(reports) == 12
    for rep in reports:
        assert rep.passed, (
            f"DM100-R CSI failed on {rep.name}: GM={rep.worst_gm_db:.2f} dB, "
            f"PM={rep.worst_pm_deg:.1f} deg, F1={rep.worst_flex1_peak_db:.2f} dB"
        )
        assert rep.worst_gm_db >= 6.0
        assert rep.worst_pm_deg >= 35.0
        assert rep.worst_flex1_peak_db <= -10.0
        assert rep.worst_flex2_peak_db <= -10.0


def test_dm100_r_stage2_fairing_peg_deorbit_and_axial_g_cap() -> None:
    """Stage 2 J2 orbit solver enforces 110 km fairing jettison, <=4.5g, and deorbit reserve."""
    veh = DM100VehicleConfig.dm100_r()
    res = evaluate_upper_stage_orbit_3d(
        pos_sep_enu_m=(42_000.0, 0.0, 58_000.0),
        vel_sep_enu_m_s=(1_280.0, 0.0, 1_020.0),
        latitude_deg=37.0,
        settings=veh.upper_stage,
        use_wgs84_j2=True,
    )
    assert res.orbit_inserted is True
    assert res.fairing_jettisoned is True
    assert res.deorbit_propellant_kg > 70.0
    assert res.upper_propellant_remaining_kg > res.deorbit_propellant_kg
    assert res.peak_axial_g is not None
    assert res.peak_axial_g <= 4.501
    assert res.mean_radius_altitude_km is not None
    assert abs(res.mean_radius_altitude_km - 700.0) <= 5.0
    assert res.mean_eccentricity is not None
    assert res.mean_eccentricity < 0.005


def test_dm100_r_closed_loop_rtls_and_wet_asds_cpp_python_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DM100-R RTLS and Wet ASDS SS3 pass all criteria with bit-exact C++20<->Python parity."""
    veh = DM100VehicleConfig.dm100_r()
    cases = (
        (
            "rtls",
            PhysicsV2Config.full_v32(),
            GncV2Config.full_v32(),
            101,
        ),
        (
            "wet_asds_ss3",
            replace(
                PhysicsV2Config.asds_wet_v31(),
                tps_thermal_enabled=True,
                transonic_cp_jump_enabled=True,
            ),
            GncV2Config.asds_wet_v31(),
            201,
        ),
    )
    for tag, p2, g2, seed in cases:
        scen = Scenario3D(name=f"test-dm100r-{tag}", seed=seed)
        scfg = SimConfig3D(seed=seed, sensor_seed=seed + 1000, physics_v2=p2, gnc_v2=g2)

        monkeypatch.setenv("DM100_BACKEND", "cpp_full")
        s_cpp, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)

        monkeypatch.setenv("DM100_BACKEND", "python")
        s_py, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)

        assert s_cpp["requirements_passed"] is True, f"{tag} failed: {s_cpp['failed_criteria']}"
        assert s_py["requirements_passed"] is True, f"{tag} py failed: {s_py['failed_criteria']}"

        # Practical fuel & thermal margins
        s1_used_pct = 100.0 * (1.0 - s_cpp["main_remaining_kg"] / veh.propellant.main_propellant_kg)
        rcs_used_pct = 100.0 * (1.0 - s_cpp["rcs_remaining_kg"] / veh.propellant.rcs_propellant_kg)
        assert s1_used_pct <= 95.0, f"{tag} S1 main used {s1_used_pct:.2f}% > 95%"
        assert rcs_used_pct <= 95.0, f"{tag} RCS used {rcs_used_pct:.2f}% > 95%"

        u = s_cpp["upper_stage_orbit"]
        assert u is not None
        assert u["orbit_inserted"] is True
        assert u["fairing_jettisoned"] is True
        assert u["upper_propellant_remaining_kg"] > u["deorbit_propellant_kg"]
        assert u["peak_axial_g"] <= 4.501

        tps_cpp = float(s_cpp["v32_realism_metrics"]["peak_tps_temp_k"])
        tps_py = float(s_py["v32_realism_metrics"]["peak_tps_temp_k"])
        assert 650.0 < tps_cpp < 1_550.0

        # Exact C++20 <-> Python parity
        assert abs(s_cpp["position_error_m"] - s_py["position_error_m"]) < 1e-6
        assert abs(tps_cpp - tps_py) < 1e-6
        assert (
            abs(
                s_cpp["peak_angular_acceleration_deg_s2"] - s_py["peak_angular_acceleration_deg_s2"]
            )
            < 1e-6
        )


def test_dm100_r_native_cpp_udp_sil_daemon() -> None:
    """Native C++20 dm100_fsw_daemon handles DM100-R DM42 init and lands cleanly over UDP."""
    if locate_native_fsw_daemon() is None:
        pytest.skip("Native C++20 dm100_fsw_daemon binary not built")
    prev_backend = os.environ.get("DM100_BACKEND")
    os.environ["DM100_BACKEND"] = "cpp_full"
    try:
        veh = DM100VehicleConfig.dm100_r()
        scen = Scenario3D(name="test-dm100r-udp-sil", seed=401)
        p2 = PhysicsV2Config.full_v32()
        g2 = GncV2Config.full_v32()
        with UdpSilControllerClient(
            vehicle=veh,
            forecast_atmo_settings=scen.atmosphere,
            forecast_wind_config=scen.wind,
            sensor_config=scen.sensors,
            gnc_v2=g2,
            backend="native_cpp",
        ) as sil_ctrl:
            summary, _ = run_flight_3d(
                scen,
                vehicle=veh,
                sim_config=SimConfig3D(seed=401, sensor_seed=1401, physics_v2=p2, gnc_v2=g2),
                controller=sil_ctrl,
            )
            stats = sil_ctrl.stats()
        assert stats.native_cpp_daemon is True
        assert stats.fsw_mujoco_loaded is False
        assert stats.wire_protocol == "DM42_BINARY"
        assert summary["requirements_passed"] is True, summary["failed_criteria"]
        assert summary["position_error_m"] < 0.1
        assert summary["upper_stage_orbit"]["orbit_inserted"] is True
        assert summary["upper_stage_orbit"]["fairing_jettisoned"] is True
    finally:
        if prev_backend is None:
            os.environ.pop("DM100_BACKEND", None)
        else:
            os.environ["DM100_BACKEND"] = prev_backend
