"""Verification suite for DM100-R flagship vehicle spec, Stage 2 physics, CSI gate, and UDP SIL."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dm100_3d._backend import active_backend_name, backend_override, cpp_module_available
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.gnc.stability_analysis import verify_dm100_r_csi_gate
from dm100_3d.physics import (
    CryoTankThermo3D,
    MultiZoneTpsModel3D,
    RcsPwmActuator3D,
    compute_ground_hotgas_density_ratio,
    compute_leg_deploy_aero_3d,
    compute_liftoff_iop_3d,
    compute_real_gas_stagnation,
    compute_saha_plasma_freq_hz,
    compute_summerfield_sideload_3d,
    init_stage2_plume_state_3d,
    step_stage2_plume_impingement_3d,
)
from dm100_3d.physics.orbit_3d import evaluate_upper_stage_orbit_3d
from dm100_3d.sil_bridge import UdpSilControllerClient, locate_native_fsw_daemon
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def test_dm100_r_mass_budget_and_block2_non_regression() -> None:
    """DM100-R v6.0 holds exact 100,000 kg GLOW dual-payload while Block 2 stays frozen."""
    v = DM100VehicleConfig.dm100_r()
    assert v.vehicle_name == "DM100-R"
    assert v.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert v.booster_dry_mass_kg == pytest.approx(6_650.0, abs=1e-9)
    assert v.booster_wet_mass_kg == pytest.approx(73_930.0, abs=1e-9)
    assert v.upper_stage.total_mass_kg == pytest.approx(26_070.0, abs=1e-9)
    assert v.geometry.engine_mass_kg == pytest.approx(1_330.0)
    assert v.geometry.airframe_mass_kg == pytest.approx(3_770.0)
    assert v.geometry.gear_mass_kg == pytest.approx(950.0)
    assert v.fins.mass_kg == pytest.approx(600.0)
    assert v.geometry.upper_length_m == pytest.approx(9.5)
    assert v.propellant.main_propellant_kg == pytest.approx(67_140.0)
    assert v.propellant.rcs_propellant_kg == pytest.approx(140.0)
    assert v.propulsion.sea_level_isp_s == pytest.approx(332.0)
    assert v.upper_stage.dry_mass_kg == pytest.approx(1_550.0)
    assert v.upper_stage.fairing_mass_kg == pytest.approx(220.0)
    assert v.upper_stage.fairing_jettison_alt_m == pytest.approx(110_000.0)
    assert v.upper_stage.propellant_mass_kg == pytest.approx(22_600.0)
    assert v.upper_stage.payload_mass_kg == pytest.approx(1_700.0)
    assert v.upper_stage.vacuum_thrust_n == pytest.approx(265_000.0)
    assert v.upper_stage.vacuum_isp_s == pytest.approx(380.0)
    assert v.upper_stage.use_peg_guidance is True
    assert v.upper_stage.max_axial_g == pytest.approx(4.5)
    assert v.upper_stage.deorbit_dv_m_s == pytest.approx(180.0)
    assert v.upper_stage.separation_rel_speed_m_s == pytest.approx(2.2)
    assert v.upper_stage.ignition_coast_s == pytest.approx(4.8)
    assert v.upper_stage.stage2_plume_impingement_enabled is True
    assert v.use_v43_hoverslam_sep is True
    assert v.use_v50_full_thermo_tvc is True
    assert v.use_v60_core_physics is True

    # v6.0 Ocean ASDS preset: exact 100,000 kg GLOW with 2,100 kg payload (+23.5%)
    va = DM100VehicleConfig.dm100_r_asds()
    assert va.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert va.upper_stage.payload_mass_kg == pytest.approx(2_100.0)
    assert va.propellant.main_propellant_kg == pytest.approx(66_740.0)

    # Archived v5.3.0 baseline preserved for controlled A/B comparison
    v53 = DM100VehicleConfig.dm100_r_v53()
    assert v53.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert v53.upper_stage.payload_mass_kg == pytest.approx(1_500.0)
    assert v53.use_v60_core_physics is False

    # Legacy Block 2 preset must remain strictly untouched for non-regression
    b2 = DM100VehicleConfig.block2()
    assert b2.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert b2.upper_stage.payload_mass_kg == pytest.approx(1_800.0)
    assert b2.upper_stage.vacuum_isp_s == pytest.approx(395.0)
    assert b2.upper_stage.fairing_mass_kg == pytest.approx(0.0)
    assert b2.upper_stage.use_peg_guidance is False
    assert b2.upper_stage.deorbit_dv_m_s == pytest.approx(0.0)
    assert b2.upper_stage.separation_rel_speed_m_s == pytest.approx(0.5)
    assert b2.upper_stage.ignition_coast_s == pytest.approx(4.0)
    assert b2.upper_stage.stage2_plume_impingement_enabled is False
    assert b2.use_v43_hoverslam_sep is False
    assert b2.use_v50_full_thermo_tvc is False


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


def _assert_dm100r_flight_margins(
    tag: str, summary: dict[str, object], veh: DM100VehicleConfig
) -> None:
    assert summary["requirements_passed"] is True, f"{tag} failed: {summary['failed_criteria']}"
    s1_rem = float(summary["main_remaining_kg"])  # type: ignore[arg-type]
    rcs_rem = float(summary["rcs_remaining_kg"])  # type: ignore[arg-type]
    s1_used_pct = 100.0 * (1.0 - s1_rem / veh.propellant.main_propellant_kg)
    rcs_used_pct = 100.0 * (1.0 - rcs_rem / veh.propellant.rcs_propellant_kg)
    s1_max_pct = 97.5 if veh.use_v60_core_physics else 95.0
    assert s1_used_pct <= s1_max_pct, f"{tag} S1 main used {s1_used_pct:.2f}% > {s1_max_pct:.1f}%"
    assert rcs_used_pct <= 95.0, f"{tag} RCS used {rcs_used_pct:.2f}% > 95%"

    u = summary["upper_stage_orbit"]
    assert isinstance(u, dict)
    assert u["orbit_inserted"] is True
    assert u["fairing_jettisoned"] is True
    assert float(u["upper_propellant_remaining_kg"]) > float(u["deorbit_propellant_kg"])
    assert float(u["peak_axial_g"]) <= 4.501

    v32m = summary["v32_realism_metrics"]
    assert isinstance(v32m, dict)
    tps_k = float(v32m["peak_tps_temp_k"])
    assert 650.0 < tps_k < 1_550.0


def test_dm100_r_closed_loop_rtls_and_wet_asds_cpp_python_parity() -> None:
    """DM100-R RTLS & Wet ASDS SS3 pass all margins + genuine C++20<->Python float64 parity."""
    veh = DM100VehicleConfig.dm100_r()
    cases = (
        ("rtls", PhysicsV2Config.full_v32(), GncV2Config.full_v32(), 101),
        (
            "wet_asds_ss3",
            replace(
                PhysicsV2Config.dm100r_asds_wet_v51(),
                transonic_cp_jump_enabled=True,
            ),
            GncV2Config.dm100r_asds_wet_v51(),
            201,
        ),
    )
    active = active_backend_name()
    has_cpp = cpp_module_available()

    for tag, p2, g2, seed in cases:
        scen = Scenario3D(name=f"test-dm100r-{tag}", seed=seed)
        scfg = SimConfig3D(seed=seed, sensor_seed=seed + 1000, physics_v2=p2, gnc_v2=g2)

        if has_cpp:
            with backend_override("cpp_full"):
                s_cpp, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)
            _assert_dm100r_flight_margins(f"{tag}[cpp_full]", s_cpp, veh)
        else:
            s_cpp = None

        # Run genuine pure-Python closed-loop flight during the pure-Python CI pass
        # (RTLS in fast CI to stay well under CI budget; Wet ASDS parity covered in slow test).
        if active == "python" and (tag == "rtls" or not has_cpp):
            with backend_override("python"):
                s_py, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)
            _assert_dm100r_flight_margins(f"{tag}[python]", s_py, veh)
            if s_cpp is not None:
                assert abs(s_cpp["position_error_m"] - s_py["position_error_m"]) < 5e-6
                assert (
                    abs(
                        float(s_cpp["v32_realism_metrics"]["peak_tps_temp_k"])
                        - float(s_py["v32_realism_metrics"]["peak_tps_temp_k"])
                    )
                    < 1e-6
                )
                assert (
                    abs(
                        s_cpp["peak_angular_acceleration_deg_s2"]
                        - s_py["peak_angular_acceleration_deg_s2"]
                    )
                    < 1e-6
                )


@pytest.mark.slow
def test_dm100_r_wet_asds_full_cpp_python_parity_slow() -> None:
    """Full pure-Python vs C++20 closed-loop parity on DM100-R Wet ASDS SS3."""
    if not cpp_module_available():
        pytest.skip("C++20 extension not built")
    veh = DM100VehicleConfig.dm100_r()
    p2 = replace(
        PhysicsV2Config.dm100r_asds_wet_v51(),
        transonic_cp_jump_enabled=True,
    )
    g2 = GncV2Config.dm100r_asds_wet_v51()
    scen = Scenario3D(name="test-dm100r-wet-asds-parity", seed=201)
    scfg = SimConfig3D(seed=201, sensor_seed=1201, physics_v2=p2, gnc_v2=g2)
    with backend_override("cpp_full"):
        s_cpp, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)
    with backend_override("python"):
        s_py, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)
    _assert_dm100r_flight_margins("wet_asds[cpp_full]", s_cpp, veh)
    _assert_dm100r_flight_margins("wet_asds[python]", s_py, veh)
    assert s_cpp["asds_metrics"]["octagrabber_engaged"] is True
    assert s_py["asds_metrics"]["octagrabber_engaged"] is True
    assert (
        abs(
            float(s_cpp["asds_metrics"]["octagrabber_engage_time_s"])
            - float(s_py["asds_metrics"]["octagrabber_engage_time_s"])
        )
        <= 0.0025
    )
    assert abs(s_cpp["position_error_m"] - s_py["position_error_m"]) < 5e-6
    assert float(s_cpp["v32_realism_metrics"]["peak_tps_temp_k"]) == pytest.approx(
        float(s_py["v32_realism_metrics"]["peak_tps_temp_k"]), rel=1e-6
    )


def test_dm100_r_native_cpp_udp_sil_daemon() -> None:
    """Native C++20 dm100_fsw_daemon handles DM100-R DM42 init and lands cleanly over UDP."""
    if locate_native_fsw_daemon() is None:
        pytest.skip("Native C++20 dm100_fsw_daemon binary not built")
    if not cpp_module_available():
        pytest.skip("C++20 extension not built")
    with backend_override("cpp_full"):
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
        assert float(summary["upper_stage_orbit"]["sep_clearance_at_s2_ignition_m"]) >= 10.0
        assert 0.0 < float(summary["upper_stage_orbit"]["peak_stage2_plume_force_n"]) < 15_000.0


def test_dm100_r_v43_hoverslam_late_legs_and_stage2_plume_parity() -> None:
    """v4.3.0 DM100-R hoverslam, late leg deploy, >=10 m S2 gap, and C++<->Py parity."""
    veh = DM100VehicleConfig.dm100_r()
    scen = Scenario3D(name="test-dm100r-v43-hoverslam", seed=101)
    p2 = PhysicsV2Config.full_v32()
    g2 = GncV2Config.full_v32()

    # Run with replay recording to verify crisp hoverslam duration, high 1-engine throttle,
    # late leg deployment (<60 m), >=10 m Stage 2 separation clearance, and bounded plume load.
    s_rec, frames = run_flight_3d(
        scen,
        vehicle=veh,
        sim_config=SimConfig3D(
            record_replay=True,
            seed=101,
            sensor_seed=1101,
            physics_v2=p2,
            gnc_v2=g2,
        ),
    )
    _assert_dm100r_flight_margins("v43_rec", s_rec, veh)
    lb = [fr for fr in frames if fr.phase == "landing_burn"]
    assert len(lb) > 100
    lb_dur_s = float(lb[-1].time_s) - float(lb[0].time_s)
    assert 14.0 <= lb_dur_s <= 26.5, (
        f"Expected crisp ~650 m Falcon 9 3->1 hoverslam burn <=26.5 s, got {lb_dur_s:.2f} s"
    )
    # v5.1.0 Lifting-body Aero Glide AoA & live TPS / crush-core replay telemetry
    gl = [fr for fr in frames if fr.phase == "aero_glide"]
    assert gl, "Expected aero_glide frames"
    gl_max_aoa = max(float(fr.alpha_deg) for fr in gl)
    assert gl_max_aoa >= 3.5, (
        f"Expected lifting-body glide lean >=3.5 deg, got {gl_max_aoa:.2f} deg"
    )
    assert any(fr.tps_temp_k is not None and float(fr.tps_temp_k) > 600.0 for fr in frames)
    assert any(fr.leg_plastic_crush_m is not None for fr in frames)
    z_ign_m = float(lb[0].base_pos_enu_m[2])
    assert 550.0 <= z_ign_m <= 800.0, (
        f"Expected ~650 m ground-proximity landing ignition, got {z_ign_m:.1f} m"
    )
    peak_3e_frac = max(
        (float(fr.throttle) * (7.0 / 3.0) for fr in lb if int(fr.active_engines) == 3),
        default=0.0,
    )
    assert peak_3e_frac >= 0.50, (
        f"Expected strong 3-engine punch >=50% per engine, got {peak_3e_frac * 100:.1f}%"
    )
    # Verify monotonic zero-hover, zero-redrop descent above 15 m AGL & flush Stage 2 sep
    min_vdown_gt15 = min(
        -float(fr.vel_enu_m_s[2]) for fr in lb if float(fr.base_pos_enu_m[2]) > 15.0
    )
    assert min_vdown_gt15 >= 2.0, (
        f"Expected zero-hover monotonic descent >=2 m/s, got {min_vdown_gt15:.2f} m/s"
    )
    min_vd_so_far = 1e9
    max_redrop = 0.0
    for fr in lb:
        z_fr = float(fr.base_pos_enu_m[2])
        if 8.0 < z_fr < 60.0:
            vd_fr = -float(fr.vel_enu_m_s[2])
            if vd_fr < min_vd_so_far:
                min_vd_so_far = vd_fr
            if vd_fr - min_vd_so_far > max_redrop:
                max_redrop = vd_fr - min_vd_so_far
    assert max_redrop <= 0.5, (
        f"Expected zero-redrop monotonic descent <=0.5 m/s, got {max_redrop:.2f}"
    )
    first_sep = next(
        fr for fr in frames if not fr.upper_attached and fr.upper_pos_enu_m is not None
    )
    sep_dx = float(first_sep.upper_pos_enu_m[0]) - float(first_sep.base_pos_enu_m[0])
    sep_dy = float(first_sep.upper_pos_enu_m[1]) - float(first_sep.base_pos_enu_m[1])
    sep_dz = float(first_sep.upper_pos_enu_m[2]) - float(first_sep.base_pos_enu_m[2])
    sep_dist = (sep_dx * sep_dx + sep_dy * sep_dy + sep_dz * sep_dz) ** 0.5
    assert 27.8 <= sep_dist <= 28.25, (
        f"Expected flush 28.0 m Stage 2 separation (0 mm jump), got {sep_dist:.3f} m"
    )
    peak_1e_frac = max(
        (float(fr.throttle) * 7.0 for fr in lb if int(fr.active_engines) == 1),
        default=0.0,
    )
    assert peak_1e_frac >= 0.72, f"Expected high-throttle 1E >=72%, got {peak_1e_frac * 100:.1f}%"

    # Legs must stay stowed until low altitude (<65 m AGL) and lock >=0.99 before touchdown
    high_alt_gear = [float(fr.gear_extension) for fr in lb if float(fr.base_pos_enu_m[2]) > 65.0]
    assert high_alt_gear and max(high_alt_gear) == 0.0, "Legs deployed too early above 65 m AGL"
    assert float(lb[-1].gear_extension) >= 0.99, "Legs not locked before touchdown"

    # Upgraded Stage 2 cold separation (2.2 m/s, 4.8 s coast) + vacuum plume impingement
    u_rec = s_rec["upper_stage_orbit"]
    gap_m = float(u_rec["sep_clearance_at_s2_ignition_m"])
    plume_n = float(u_rec["peak_stage2_plume_force_n"])
    assert gap_m >= 10.0, f"Expected >=10 m S2 ignition clearance, got {gap_m:.2f} m"
    assert 100.0 < plume_n < 15_000.0, f"Unexpected S2 plume impingement force: {plume_n:.1f} N"
    assert float(u_rec["ignition_coast_s"]) == pytest.approx(4.8)
    assert float(u_rec["burn1_duration_s"]) > 100.0

    # Verify strict C++20 <-> Python float64 parity on separation clearance & plume impingement
    if cpp_module_available():
        scfg = SimConfig3D(seed=101, sensor_seed=1101, physics_v2=p2, gnc_v2=g2)
        with backend_override("cpp_full"):
            s_cpp, _ = run_flight_3d(scen, vehicle=veh, sim_config=scfg)
        u_cpp = s_cpp["upper_stage_orbit"]
        assert abs(float(u_cpp["sep_clearance_at_s2_ignition_m"]) - gap_m) < 1e-6
        assert abs(float(u_cpp["peak_stage2_plume_force_n"]) - plume_n) < 1e-3
        assert abs(float(s_cpp["position_error_m"]) - float(s_rec["position_error_m"])) < 5e-6


def test_dm100_r_v50_full_thermo_pwm_rcs_and_leg_aero_units() -> None:
    """Unit verification for all DM100-R v5.0.0 actuation, aero, and 5-zone thermo kernels."""
    # 1. Dual-bank 1 kHz PWM solenoid RCS (55 kN*m main, 12 kN*m vernier, 280/80 N*m MIB)
    pwm = RcsPwmActuator3D()
    pwm.reset(55_000.0, 12_000.0)
    # Below MIB deadband -> zero torque and zero pulse
    t_dead = pwm.step(0.002, (120.0, -90.0, 40.0), 0, 10, 100.0, True)
    assert t_dead == (0.0, 0.0, 0.0)
    assert pwm.pulse_count == 0
    # Sustained step command -> solenoid valve lags smoothly toward 55 kN*m cap
    for k in range(200):
        t_out = pwm.step(0.002, (80_000.0, 0.0, 20_000.0), k % 10, 10, 100.0, True)
    assert 50_000.0 <= t_out[0] <= 55_000.1
    assert 11_000.0 <= t_out[2] <= 12_000.1
    assert pwm.pulse_count > 0

    # 2. 4-leg deployment aerodynamics (drag opposes motion and scales with extension)
    eye3 = np.eye(3, dtype=np.float64)
    f_stowed, _, d_stowed = compute_leg_deploy_aero_3d(
        (5.0, 0.0, -25.0), eye3, 1.225, 0.0, 7.5, False
    )
    assert d_stowed == 0.0 and f_stowed == (0.0, 0.0, 0.0)
    f_dep, tau_dep, d_dep = compute_leg_deploy_aero_3d(
        (5.0, 0.0, -25.0), eye3, 1.225, 1.0, 7.5, False
    )
    assert d_dep > 1_000.0
    assert f_dep[2] > 0.0  # upward drag opposing downward descent
    assert f_dep[0] < 0.0  # opposes +X crossflow
    assert abs(tau_dep[1]) > 100.0

    # 3. Real-gas stagnation gamma_eff(T0) & Saha plasma frequency
    g_sub, t0_sub, p0_sub = compute_real_gas_stagnation(0.5, 288.15, 101_325.0)
    assert g_sub == pytest.approx(1.40, abs=1e-6)
    assert t0_sub > 288.15 and p0_sub > 101_325.0
    g_hyp, t0_hyp, p0_hyp = compute_real_gas_stagnation(7.5, 240.0, 120.0)
    assert 1.25 <= g_hyp < 1.38  # vibrational/dissociating real-gas softening
    assert t0_hyp > 2_000.0 and p0_hyp > 120.0
    f_p, n_e, _ = compute_saha_plasma_freq_hz(7.5, 240.0, 120.0)
    assert f_p > 1e6 and n_e > 1e10

    # 4. Ground hot-gas density drop, liftoff IOP pulse & Summerfield nozzle side-load
    rho_far = compute_ground_hotgas_density_ratio(25.0, 0.14, 288.15, False)
    rho_near = compute_ground_hotgas_density_ratio(2.0, 0.14, 288.15, False)
    assert rho_far == 1.0
    assert 0.55 <= rho_near <= 0.85

    f_iop, tau_iop, mag_iop = compute_liftoff_iop_3d(0.08, 3.0, 1.0, 12.0, 0.0, eye3, True, False)
    assert mag_iop > 1_000.0 and (abs(tau_iop[0]) + abs(tau_iop[1])) > 1_000.0
    _, _, mag_iop_late = compute_liftoff_iop_3d(2.0, 60.0, 1.0, 12.0, 0.0, eye3, True, False)
    assert mag_iop_late == 0.0

    _, tau_sum, mag_sum = compute_summerfield_sideload_3d(
        1.2, 101_325.0, 220_000.0, 0.05, 1, 7.5, 0.0, eye3
    )
    assert mag_sum > 500.0 and (abs(tau_sum[0]) + abs(tau_sum[1])) > 2_000.0

    # 5. Non-isothermal cryo ullage expansion & boil-off + 5-zone TPS
    cryo = CryoTankThermo3D()
    cryo.reset(290.0)
    for _ in range(200):
        t_ull, dm_b = cryo.step(0.1, 40_000.0, 500.0, 0.2, 20.0, 340.0, 91.0, 822.0, False)
    assert 215.0 <= t_ull < 290.0
    assert cryo.total_boiloff_kg > 0.5 and dm_b > 0.0

    tps5 = MultiZoneTpsModel3D()
    tps5.reset(288.15)
    for _ in range(100):
        t_base, hl_mj, f_sc = tps5.step(
            0.1, 120_000.0, 240.0, 1_500.0, 14_000.0, 3.2, 0.35, False, 1.0, 5.0, 60_000.0
        )
    assert t_base > 350.0 and hl_mj > 1.0 and 0.95 <= f_sc <= 1.0
    assert tps5.peak_nozzle_k > 350.0
    assert tps5.peak_fin_le_k > 350.0
    assert tps5.peak_interstage_k > 310.0
    assert tps5.peak_tank_wall_k > 290.0

    # 6. Coupled Stage 2 PEG separation plume heating (co-moving Stage 1 & Stage 2)
    st_s2 = init_stage2_plume_state_3d((0.0, 0.0, 62_015.0), (1_300.0, 0.0, 900.0), 20_830.0)
    p_s1 = np.array([0.0, 0.0, 62_000.0], dtype=np.float64)
    v_s1 = np.array([1_298.5, 0.0, 898.2], dtype=np.float64)
    for _ in range(600):
        v_s1[2] -= 9.61 * 0.01
        p_s1 = p_s1 + v_s1 * 0.01
        step_stage2_plume_impingement_3d(
            st_s2,
            dt_s=0.01,
            booster_pos_com_enu_m=p_s1,
            booster_rot_wb=eye3,
            booster_cg_station_m=8.0,
            body_length_m=24.0,
            body_radius_m=1.45,
            ignition_coast_s=4.8,
            vacuum_thrust_n=320_000.0,
            vacuum_isp_s=380.0,
            dry_mass_kg=1_450.0,
            payload_mass_kg=1_500.0,
            fairing_mass_kg=220.0,
            fairing_jettison_alt_m=110_000.0,
            latitude_deg=37.0,
            use_wgs84_j2=True,
            use_v50_peg=True,
        )
    assert st_s2.has_clearance_at_ign
    assert st_s2.peak_heat_flux_w_m2 > 5_000.0


def test_dm100_r_v50_full_flight_thermo_telemetry_and_ascent_opt() -> None:
    """DM100-R v5.0.0 full closed-loop flight produces complete 5-zone thermo & ascent margins."""
    veh = DM100VehicleConfig.dm100_r()
    scen = Scenario3D(name="test-dm100r-v50-thermo", seed=101)
    p2 = PhysicsV2Config.full_v32()
    g2 = GncV2Config.full_v32()
    s, _ = run_flight_3d(
        scen,
        vehicle=veh,
        sim_config=SimConfig3D(seed=101, sensor_seed=1101, physics_v2=p2, gnc_v2=g2),
    )
    _assert_dm100r_flight_margins("v50_thermo", s, veh)
    v32 = s["v32_realism_metrics"]
    assert 600.0 < float(v32["peak_tps_temp_k"]) < 1_550.0
    assert 500.0 < float(v32["peak_tps_nozzle_k"]) < 1_450.0
    assert 295.0 < float(v32["peak_tps_fin_le_k"]) < 1_200.0
    assert 295.0 < float(v32["peak_tps_interstage_k"]) < 1_000.0
    assert 295.0 < float(v32["peak_tps_tank_wall_k"]) < 900.0
    assert 15.0 < float(v32["total_cryo_boiloff_kg"]) < 80.0
    assert 215.0 <= float(v32["min_ullage_temp_k"]) < 260.0
    assert float(v32["total_chilldown_bleed_kg"]) == pytest.approx(42.0)
    assert float(v32["peak_iop_force_n"]) > 5_000.0
    assert float(v32["peak_summerfield_sideload_n"]) > 500.0
    assert float(v32["peak_s2_plume_heat_w_m2"]) > 5_000.0
    assert 0.55 < float(v32["min_ground_rho_ratio"]) < 0.90
    assert float(v32["peak_leg_aero_drag_n"]) > 20.0
    assert int(v32["rcs_pwm_pulse_count"]) > 100
    assert float(s["upper_stage_orbit"]["upper_propellant_remaining_kg"]) > 500.0


def test_dm100_r_v51_ballistic_asds_octagrabber_and_replay_telemetry() -> None:
    """v5.1.0 ballistic 288 km ASDS achieves zero-hover descent, Octagrabber capture & telemetry."""
    veh = DM100VehicleConfig.dm100_r()
    scen = Scenario3D(name="test-dm100r-v51-asds-og", seed=201)
    p2 = PhysicsV2Config.dm100r_asds_wet_v51(sea_state=3, wave_seed=201)
    g2 = GncV2Config.dm100r_asds_wet_v51()
    s, frames = run_flight_3d(
        scen,
        vehicle=veh,
        sim_config=SimConfig3D(
            record_replay=True,
            seed=201,
            sensor_seed=1201,
            physics_v2=p2,
            gnc_v2=g2,
        ),
    )
    _assert_dm100r_flight_margins("v51_asds_og", s, veh)
    assert s["asds_metrics"]["anchor_xy_m"] == [288_000.0, -4_400.0]
    assert s["asds_metrics"]["octagrabber_engaged"] is True
    assert (
        float(s["asds_metrics"]["octagrabber_engage_time_s"]) >= float(s["touchdown_time_s"]) + 1.8
    )
    assert any(fr.octagrabber_engaged is True for fr in frames)
    assert any(fr.leg_plastic_crush_m is not None for fr in frames)
    assert any(fr.tps_temp_k is not None and float(fr.tps_temp_k) > 550.0 for fr in frames)
    lb = [fr for fr in frames if fr.phase == "landing_burn"]
    assert lb
    min_vdown_gt15 = min(
        -float(fr.vel_enu_m_s[2])
        for fr in lb
        if fr.base_pos_enu_m is not None
        and fr.deck_pos_enu_m is not None
        and (float(fr.base_pos_enu_m[2]) - float(fr.deck_pos_enu_m[2])) > 15.0
    )
    assert min_vdown_gt15 >= 2.0, (
        f"Expected zero-hover ASDS descent >=2.0 m/s above 15 m AGL, got {min_vdown_gt15:.2f} m/s"
    )
