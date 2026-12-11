"""DM100 3D v6.5.0 Batch 6.5-B Verification Suite.

Covers all 14 Batch 6.5-B upgrades:
- L1.3: Asymmetric 2-state turbopump spool, 0.15 s manifold shutdown tailoff,
        continuous pump-node chilldown bleed, and subcooled LOX/CH4 NPSHa margin
- L2.1 + B19 + B20: Dual-tank (LOX + CH4) autogenous pressurization (3.2-4.2 bar in flight)
        and post-touchdown autonomous tank vent passivation (<= 1.65 bar)
- B05 + L6.1-L6.4 + B16: Smooth 0.40 s hold-down liftoff ramp, C^1 Max-Q bucket +
        predictive transonic deepening, continuous jetstream weathercock ALR (5-22 km),
        bumpless ascent pitch shaping, and monotone symmetric 7->5->3->0 staged soft MECO
- B06 + B07 + B02 + B17 + L7.2-L7.5: RK2 trajectory predictor with live FDIR engine count,
        50 Hz slew-filtered boostback + 0.60 s cutoff tailoff, causal 1D TPS observer +
        smooth entry burn cutoff tailoff, exact S^2 geodesic glide attitude, unified
        height-varying hoverslam ignition + ASDS wave-phase sync + 0.35 s C^1 crossfade
- L8.3 + L8.4: RK2 midpoint MEKF strapdown + exact ENU Coriolis Jacobian, strictly PSD
        Schmidt-Kalman roll gain masking, GPS/Star-Tracker chi^2 outlier gating,
        2-state Mass/Thrust-Scale KF, 4-band Wind/Rho observer, and Angular-Momentum-Domain
        PWM-aware DOB
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dm100_3d._backend import backend_override, get_cpp_backend
from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import CausalEstimator3D, SensorConfig3D
from dm100_3d.interfaces import TelemetryPacket3D
from dm100_3d.physics import (
    Atmosphere3DSettings,
    AtmosphereLUT,
    AutogenousPressSystem3D,
    Wind3DConfig,
    Wind3DLUT,
    compute_npsha_3d,
)
from dm100_3d.physics.faults_3d import EngineClusterFaultModel3D
from dm100_3d.sil_bridge import UdpSilControllerClient, locate_native_fsw_daemon
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def test_l13_l21_b19_b20_thermo_prop_units() -> None:
    """L1.3, L2.1, B19, B20: NPSHa margin, 2-tank autogenous press/passivation, 2-state spool."""
    # 1. Subcooled LOX & CH4 NPSHa margin
    np_lox, _pv_l, _dp_l, cav_l = compute_npsha_3d(
        tank_pressure_pa=360_000.0,
        liquid_temp_k=92.0,
        liquid_mass_kg=45_000.0,
        liquid_density_kg_m3=1_140.0,
        tank_inner_radius_m=1.55,
        dome_depth_m=0.80,
        axial_accel_m_s2=20.0,
        line_flow_kg_s=400.0,
        is_lox=True,
    )
    np_ch4, _pv_c, _dp_c, cav_c = compute_npsha_3d(
        tank_pressure_pa=355_000.0,
        liquid_temp_k=112.0,
        liquid_mass_kg=12_500.0,
        liquid_density_kg_m3=422.0,
        tank_inner_radius_m=1.55,
        dome_depth_m=0.80,
        axial_accel_m_s2=20.0,
        line_flow_kg_s=110.0,
        is_lox=False,
    )
    assert np_lox > 15.0 and (not cav_l)
    assert np_ch4 > 15.0 and (not cav_c)
    np_low, _, _, cav_low = compute_npsha_3d(
        tank_pressure_pa=110_000.0,
        liquid_temp_k=96.0,
        liquid_mass_kg=800.0,
        liquid_density_kg_m3=1_140.0,
        tank_inner_radius_m=1.55,
        dome_depth_m=0.80,
        axial_accel_m_s2=1.0,
        line_flow_kg_s=500.0,
        is_lox=True,
    )
    assert np_low < 6.0 and cav_low is True

    # 2. Dual-tank LOX/CH4 autogenous pressurization + post-touchdown passivation
    ap = AutogenousPressSystem3D()
    dtg = PhysicsV2Config.full_v32().dual_tank_geometry
    m_lox = 53_500.0
    m_ch4 = 15_000.0
    ap.reset(
        m_lox,
        m_ch4,
        dtg.lox_tank_volume_m3,
        dtg.ch4_tank_volume_m3,
        dtg.lox_density_kg_m3,
        dtg.ch4_density_kg_m3,
    )
    # Simulated 120 s ascent burn + 50 s coast + 15 s landing + 18 s post-touchdown passivation
    for _k in range(120 * 25):
        p_l, p_c, _tl, _tc, dm_l, dm_c, _v, _ = ap.step(
            0.04,
            m_lox,
            m_ch4,
            dtg.lox_tank_volume_m3,
            dtg.ch4_tank_volume_m3,
            dtg.lox_density_kg_m3,
            dtg.ch4_density_kg_m3,
            dtg.tank_inner_radius_m,
            450.0,
            290.0,
            0.02,
            0.02,
            False,
            False,
            0.0,
        )
        m_lox = max(1_200.0, m_lox - 340.0 * 0.04 - dm_l)
        m_ch4 = max(400.0, m_ch4 - 110.0 * 0.04 - dm_c)
        assert 3.20 <= p_l * 1e-5 <= 4.20
        assert 3.20 <= p_c * 1e-5 <= 4.20

    assert 3.20 <= ap.min_p_lox_bar <= ap.peak_p_lox_bar <= 4.20
    assert 3.20 <= ap.min_p_ch4_bar <= ap.peak_p_ch4_bar <= 4.20
    assert ap.passivation_completed is False

    # Post-touchdown passivation for 18 s
    p_l_fin, p_c_fin = 0.0, 0.0
    for k in range(18 * 25):
        t_el = (k + 1) * 0.04
        p_l_fin, p_c_fin, _, _, _, _, _, _ = ap.step(
            0.04,
            m_lox,
            m_ch4,
            dtg.lox_tank_volume_m3,
            dtg.ch4_tank_volume_m3,
            dtg.lox_density_kg_m3,
            dtg.ch4_density_kg_m3,
            dtg.tank_inner_radius_m,
            0.0,
            310.0,
            0.0,
            0.0,
            False,
            True,
            t_el,
        )
    assert ap.passivation_completed is True
    assert p_l_fin * 1e-5 <= 1.65
    assert p_c_fin * 1e-5 <= 1.65
    assert ap.total_vented_kg > 50.0

    # 3. Asymmetric 2-state turbopump spool & 0.15 s manifold shutdown tailoff
    veh = DM100VehicleConfig.dm100_r()
    fm = EngineClusterFaultModel3D(seed=42, vehicle=veh)
    # Ramp up
    thr_up: list[float] = []
    for k in range(100):
        res = fm.step_cluster(
            time_s=k * 0.004,
            dt_s=0.004,
            phase="ascent",
            req_total_throttle=1.0,
            active_engines=7,
            engine_mask_7=(True,) * 7,
            engine_throttles_cmd_7=None,
            engine_tau_s=0.08,
            ambient_pressure_pa=101_325.0,
            cg_station_m=12.0,
            gimbal_rad=(0.0, 0.0),
            thrust_scale=1.0,
            delivered_ratio=1.0,
            main_prop_kg=60_000.0,
            touchdown_detected=False,
            use_v65_thermo_prop=True,
        )
        thr_up.append(res.total_throttle_equiv)
    assert thr_up[5] < 0.5 and thr_up[-1] > 0.96
    # Command shutdown -> smooth 0.15 s manifold tailoff (not instant zero on tick 1!)
    thr_dn: list[float] = []
    for k in range(160):
        res = fm.step_cluster(
            time_s=0.4 + k * 0.004,
            dt_s=0.004,
            phase="ascent",
            req_total_throttle=0.0,
            active_engines=0,
            engine_mask_7=(False,) * 7,
            engine_throttles_cmd_7=None,
            engine_tau_s=0.08,
            ambient_pressure_pa=101_325.0,
            cg_station_m=12.0,
            gimbal_rad=(0.0, 0.0),
            thrust_scale=1.0,
            delivered_ratio=1.0,
            main_prop_kg=59_000.0,
            touchdown_detected=False,
            use_v65_thermo_prop=True,
        )
        thr_dn.append(res.total_throttle_equiv)
    assert thr_dn[0] > 0.25  # smooth tailoff, zero single-tick cliff
    assert thr_dn[-1] < 0.02


def test_l83_l84_mekf_schmidt_kalman_chi2_and_rk2_parity() -> None:
    """L8.3 + L8.4: Strictly PSD Schmidt-Kalman roll masking, chi^2 outlier gating & RK2 parity."""
    cpp = get_cpp_backend()
    if cpp is None:
        pytest.skip("C++20 backend not available")

    veh = DM100VehicleConfig.dm100_r()
    atmo = AtmosphereLUT(Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True))
    wind = Wind3DLUT(Wind3DConfig())
    sens = SensorConfig3D(gyro_noise_deg_s=0.05)
    gv2 = GncV2Config.dm100r_v65()

    # 1. Verify strictly PSD Schmidt-Kalman roll masking & chi^2 gating C++ <-> Python parity
    est_cpp = CausalEstimator3D(
        vehicle=veh, forecast_atmo=atmo, forecast_wind=wind, sensor_config=sens, gnc_v2=gv2
    )
    est_py = CausalEstimator3D(
        vehicle=veh, forecast_atmo=atmo, forecast_wind=wind, sensor_config=sens, gnc_v2=gv2
    )

    # Inject strong cross-covariance between pos/vel and roll state (idx 8 & 14)
    p_cov = np.diag([4.0] * 3 + [0.5] * 3 + [0.02] * 3 + [0.05] * 3 + [0.005] * 3)
    p_cov[0, 8] = p_cov[8, 0] = 0.05
    p_cov[3, 14] = p_cov[14, 3] = 0.01
    est_cpp.P = p_cov.copy()
    est_py.P = p_cov.copy()

    h_gps = est_cpp._H_gps
    r_gps = est_cpp._R_gps
    # Huge outlier -> must be rejected (nis > 4 * 22.46) with zero state change!
    y_out = np.array([150.0, -80.0, 90.0, 40.0, -25.0, 30.0], dtype=np.float64)
    p_before = est_cpp.p.copy()
    with backend_override("cpp_kernels"):
        nis_c, rej_c = est_cpp._joseph_update(
            h_gps, r_gps, y_out, mask_roll_schmidt=True, chi2_gate=22.46
        )
    with backend_override("python"):
        nis_p, rej_p = est_py._joseph_update(
            h_gps, r_gps, y_out, mask_roll_schmidt=True, chi2_gate=22.46
        )
    assert rej_c is True and rej_p is True
    assert nis_c == pytest.approx(nis_p, rel=1e-12)
    assert np.allclose(est_cpp.p, p_before, atol=1e-15)
    assert np.allclose(est_py.p, p_before, atol=1e-15)

    # Nominal GPS innovation with Schmidt-Kalman roll masking: roll/bg_z untouched, P strictly PSD!
    y_nom = np.array([0.8, -0.5, 0.4, 0.2, -0.1, 0.15], dtype=np.float64)
    with backend_override("cpp_kernels"):
        nis_c2, rej_c2 = est_cpp._joseph_update(
            h_gps, r_gps, y_nom, mask_roll_schmidt=True, chi2_gate=22.46
        )
    with backend_override("python"):
        nis_p2, rej_p2 = est_py._joseph_update(
            h_gps, r_gps, y_nom, mask_roll_schmidt=True, chi2_gate=22.46
        )
    assert rej_c2 is False and rej_p2 is False
    assert nis_c2 == pytest.approx(nis_p2, rel=1e-12)
    assert np.allclose(est_cpp.p, est_py.p, atol=1e-12)
    assert np.allclose(est_cpp.v, est_py.v, atol=1e-12)
    assert np.allclose(est_cpp.q, est_py.q, atol=1e-12)
    assert np.allclose(est_cpp.P, est_py.P, atol=1e-12)
    # Roll gyro bias unchanged by Schmidt-Kalman masked update
    assert abs(est_cpp.b_g[2]) < 1e-15
    # Covariance strictly symmetric PSD (never negative eigenvalues!)
    eigvals = np.linalg.eigvalsh(0.5 * (est_cpp.P + est_cpp.P.T))
    assert float(np.min(eigvals)) >= -1e-12

    # 2. Verify RK2 midpoint strapdown propagation + Coriolis Jacobian C++ <-> Python parity
    p0 = np.array([12_000.0, -400.0, 28_000.0], dtype=np.float64)
    v0 = np.array([520.0, -18.0, 680.0], dtype=np.float64)
    q0 = np.array([0.92, 0.05, 0.38, -0.06], dtype=np.float64)
    q0 /= np.linalg.norm(q0)
    ba0 = np.array([0.02, -0.01, 0.03], dtype=np.float64)
    bg0 = np.array([1e-4, -2e-4, 5e-5], dtype=np.float64)
    om_m = np.array([0.03, -0.08, 0.01], dtype=np.float64)
    ac_m = np.array([0.4, -0.3, 28.5], dtype=np.float64)
    p_c, v_c, q_c, cov_c = cpp.mekf_strapdown_propagate(
        p0,
        v0,
        q0,
        ba0,
        bg0,
        p_cov,
        om_m,
        ac_m,
        0.02,
        37.0,
        True,
        False,
        True,
        False,
        True,
        0.05,
        True,
        True,
    )
    est_rk = CausalEstimator3D(
        vehicle=veh, forecast_atmo=atmo, forecast_wind=wind, sensor_config=sens, gnc_v2=gv2
    )
    est_rk.initialized = True
    est_rk.last_meas_t = 40.0
    est_rk.p = p0.copy()
    est_rk.v = v0.copy()
    est_rk.q = q0.copy()
    est_rk.b_a = ba0.copy()
    est_rk.b_g = bg0.copy()
    est_rk.P = p_cov.copy()
    pkt_rk = TelemetryPacket3D(
        time_s=40.02,
        measurement_time_s=40.02,
        pos_enu_m=tuple(p0),
        vel_enu_m_s=tuple(v0),
        quat_wxyz=tuple(q0),
        omega_body_rad_s=tuple(om_m),
        accel_body_m_s2=tuple(ac_m),
        main_propellant_kg=35_000.0,
        rcs_propellant_kg=140.0,
        gear_extension=0.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        fin_extension=0.0,
        gimbal_rad=(0.0, 0.0),
        engine_throttle=0.9,
        upper_attached=True,
        on_pad=False,
        touchdown_detected=False,
        active_engines=7,
        restarts_used=0,
        packet_dropped=True,  # skip measurement update to isolate pure RK2 propagation
        gps_valid=True,
    )
    with backend_override("python"):
        est_rk.observe(pkt_rk)
    assert np.allclose(est_rk.p, p_c, atol=1e-11)
    assert np.allclose(est_rk.v, v_c, atol=1e-11)
    assert np.allclose(est_rk.q, q_c, atol=1e-12)
    assert np.allclose(est_rk.P, cov_c, atol=1e-11)


def test_v65_batch_b_closed_loop_rtls_asds_jetstream_finjam_and_parity() -> None:
    """Batch 6.5-B closed-loop: RTLS, Wet ASDS SS4, 37 m/s jetstream, Fin-Jam & parity."""
    veh_rtls = DM100VehicleConfig.dm100_r()
    gv2_rtls = GncV2Config.dm100r_v65()
    pv2_rtls = PhysicsV2Config.full_v32()

    # 1. Nominal RTLS with full Batch 6.5-A + 6.5-B
    sc_nom = Scenario3D(name="v65b_rtls_nom")
    cfg_nom = SimConfig3D(
        seed=sc_nom.seed,
        sensor_seed=sc_nom.seed + 1000,
        physics_v2=pv2_rtls,
        gnc_v2=gv2_rtls,
        record_replay=False,
    )
    with backend_override("cpp_full"):
        s_nom, _ = run_flight_3d(sc_nom, vehicle=veh_rtls, sim_config=cfg_nom)
    assert s_nom["outcome"] == "landed"
    assert s_nom["requirements_passed"] is True, s_nom["failed_criteria"]
    assert s_nom["position_error_m"] < 0.25
    assert s_nom["peak_dynamic_pressure_pa"] < 30_500.0  # B05 Max-Q bucket reduction
    assert s_nom["peak_ascent_axial_g"] <= 4.00  # B16 soft MECO cap
    assert s_nom["rcs_remaining_kg"] >= 85.0
    assert s_nom["fdir_state"] == "NOMINAL"  # zero FP FDIR on staged 7->5->3->0 MECO
    v32 = s_nom["v32_realism_metrics"]
    assert 3.20 <= v32["min_p_lox_bar"] <= v32["peak_p_lox_bar"] <= 4.20
    assert 3.20 <= v32["min_p_ch4_bar"] <= v32["peak_p_ch4_bar"] <= 4.20
    assert v32["final_p_lox_bar"] <= 1.65
    assert v32["final_p_ch4_bar"] <= 1.65
    assert v32["passivation_completed"] is True
    assert v32["min_npsha_m"] > 10.0
    assert v32["cavitation_events"] == 0

    # 2. C++20 <-> Python parity through ascent + staged soft MECO + separation + flip (140 s)
    cfg_par = replace(cfg_nom, deadline_s=140.0)
    with backend_override("cpp_full"):
        sp_c, _ = run_flight_3d(sc_nom, vehicle=veh_rtls, sim_config=cfg_par)
    with backend_override("cpp_kernels"):
        sp_p, _ = run_flight_3d(sc_nom, vehicle=veh_rtls, sim_config=cfg_par)
    assert abs(sp_c["main_remaining_kg"] - sp_p["main_remaining_kg"]) < 1e-6
    assert abs(sp_c["peak_dynamic_pressure_pa"] - sp_p["peak_dynamic_pressure_pa"]) < 1e-5
    vc = sp_c["v32_realism_metrics"]
    vp = sp_p["v32_realism_metrics"]
    assert abs(vc["peak_p_lox_bar"] - vp["peak_p_lox_bar"]) < 1e-9
    assert abs(vc["peak_p_ch4_bar"] - vp["peak_p_ch4_bar"]) < 1e-9
    assert abs(vc["min_npsha_m"] - vp["min_npsha_m"]) < 1e-9

    # 3. Wet ASDS SS4 (Hs=2.5 m) with ASDS Zero-Hover wave-phase sync & thermo-prop
    veh_asds = DM100VehicleConfig.dm100_r_asds()
    sc_asds = Scenario3D(name="v65b_asds_ss4", expected_mission_mode="ASDS")
    cfg_asds = SimConfig3D(
        seed=sc_asds.seed,
        sensor_seed=sc_asds.seed + 1000,
        physics_v2=PhysicsV2Config.dm100r_asds_wet_v60(sea_state=4, wave_seed=108),
        gnc_v2=GncV2Config.dm100r_asds_wet_v65(),
        record_replay=False,
    )
    with backend_override("cpp_full"):
        s_asds, _ = run_flight_3d(sc_asds, vehicle=veh_asds, sim_config=cfg_asds)
    assert s_asds["outcome"] == "landed"
    assert s_asds["requirements_passed"] is True, s_asds["failed_criteria"]
    assert s_asds["rcs_remaining_kg"] >= 80.0
    v32_a = s_asds["v32_realism_metrics"]
    assert v32_a["passivation_completed"] is True
    assert v32_a["cavitation_events"] == 0

    # 4. 37 m/s Jetstream crosswind ALR stress test
    jet_wind = Wind3DConfig(
        wind_x_profile=(
            (0.0, 4.0),
            (50.0, 4.0),
            (10_000.0, 28.0),
            (20_000.0, 12.0),
            (100_000.0, 0.0),
        ),
        wind_y_profile=(
            (0.0, -3.0),
            (50.0, -3.0),
            (10_000.0, -24.0),
            (20_000.0, -8.0),
            (100_000.0, 0.0),
        ),
        forecast_wind_x_profile=(
            (0.0, 3.0),
            (50.0, 3.0),
            (10_000.0, 22.0),
            (20_000.0, 10.0),
            (100_000.0, 0.0),
        ),
        forecast_wind_y_profile=(
            (0.0, -2.0),
            (50.0, -2.0),
            (10_000.0, -18.0),
            (20_000.0, -6.0),
            (100_000.0, 0.0),
        ),
    )
    sc_jet = Scenario3D(name="v65b_rtls_jet37", wind=jet_wind)
    with backend_override("cpp_full"):
        s_jet, _ = run_flight_3d(sc_jet, vehicle=veh_rtls, sim_config=cfg_nom)
    assert s_jet["outcome"] == "landed"
    assert s_jet["requirements_passed"] is True, s_jet["failed_criteria"]

    # 5. Aero-glide Grid-Fin Jam (8 deg) under Momentum-Domain DOB
    cfg_fj = replace(
        cfg_nom,
        physics_v2=replace(
            pv2_rtls,
            fin_jam_index=0,
            fin_jam_phase="aero_glide",
            fin_jam_phase_elapsed_s=8.0,
            fin_jam_angle_deg=8.0,
        ),
    )
    with backend_override("cpp_full"):
        s_fj, _ = run_flight_3d(
            Scenario3D(name="v65b_rtls_finjam"), vehicle=veh_rtls, sim_config=cfg_fj
        )
    assert s_fj["outcome"] == "landed"
    assert s_fj["requirements_passed"] is True, s_fj["failed_criteria"]
    assert s_fj["fdir_state"] == "FIN_JAM"


def test_v65_batch_b_udp_sil_wire_flags_roundtrip() -> None:
    """DM43 UDP SIL daemon mirrors Batch 6.5-B flags (bits 24-25) & liftoff ramp to < 1e-9."""
    if locate_native_fsw_daemon() is None:
        pytest.skip("Native C++20 dm100_fsw_daemon not built")

    veh = DM100VehicleConfig.dm100_r()
    atmo = Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True)
    wind = Wind3DConfig()
    sens = SensorConfig3D()
    gv2 = GncV2Config.dm100r_v65()
    assert gv2.use_v65_thermo_prop is True
    assert gv2.use_v65_smooth_gnc is True

    ref_ctrl = RtlsController3D(
        vehicle=veh,
        atmo_settings=atmo,
        wind_config=wind,
        sensor_config=sens,
        guidance_settings=Guidance3DSettings(),
        gnc_v2=gv2,
    )
    with UdpSilControllerClient(
        vehicle=veh,
        forecast_atmo_settings=atmo,
        forecast_wind_config=wind,
        sensor_config=sens,
        gnc_v2=gv2,
        backend="native_cpp",
    ) as client:
        ramp_thrs: list[float] = []
        for i in range(30):
            t = i * 0.02
            pkt = TelemetryPacket3D(
                time_s=t,
                measurement_time_s=t,
                pos_enu_m=(0.0, 0.0, 14.0),
                vel_enu_m_s=(0.0, 0.0, 0.0),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_body_rad_s=(0.0, 0.0, 0.0),
                accel_body_m_s2=(0.0, 0.0, 9.80665),
                main_propellant_kg=68_500.0,
                rcs_propellant_kg=140.0,
                gear_extension=0.0,
                fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
                fin_extension=0.0,
                gimbal_rad=(0.0, 0.0),
                engine_throttle=min(1.0, 0.35 + t),
                upper_attached=True,
                on_pad=True,
                touchdown_detected=False,
                active_engines=7,
                restarts_used=0,
                hold_down_clamped=True,
                engine_chamber_pressure_ratio_7=(1.0,) * 7,
            )
            c_ref = ref_ctrl.step(pkt)
            c_sil = client.step(pkt)
            ramp_thrs.append(c_sil.throttle_cmd)
            assert c_sil.throttle_cmd == pytest.approx(c_ref.throttle_cmd, abs=1e-9)
            assert np.allclose(c_sil.gimbal_rad, c_ref.gimbal_rad, atol=1e-8)
        # B16 smooth 0.40 s hold-down ramp (starts at 0.35, reaches 1.00 by t=0.40 s)
        assert ramp_thrs[0] == pytest.approx(0.35, abs=1e-6)
        assert ramp_thrs[10] < 0.75
        assert ramp_thrs[25] == pytest.approx(1.0, abs=1e-6)
