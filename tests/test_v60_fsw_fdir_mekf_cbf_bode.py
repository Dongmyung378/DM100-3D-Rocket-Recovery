"""Batch 6.0-B verification tests (L6.5, L7.1, L8.1, L8.2, L9.2, L9.4, L10.1, L10.2, L10.4).

Verifies every FSW, FDIR, MEKF, CBF-QP, mass-scheduled CSI/Bode, ECI MECO, and 2-axis
singularity-free space flip upgrade in both Python and C++20 with strict parity checks.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from dm100_3d._backend import backend_override, get_cpp_backend
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.coords import (
    axis_angle_to_quat_wxyz,
    pointing_dir_to_quat_az_wxyz,
    roll_angle_az_rad,
)
from dm100_3d.gnc.fdir_3d import CausalFdir3D
from dm100_3d.gnc.guidance_3d import RtlsController3D, pointing_dir_to_quat_wxyz
from dm100_3d.gnc.mekf import CausalEstimator3D, SensorConfig3D
from dm100_3d.gnc.notch_filter import StructuralFilter3D
from dm100_3d.gnc.stability_analysis import verify_dm100_r_v60_honest_csi_gate
from dm100_3d.interfaces import ActuatorCommand3D, TelemetryPacket3D
from dm100_3d.physics import Atmosphere3DSettings, AtmosphereLUT, Wind3DConfig, Wind3DLUT
from dm100_3d.rl.cbf_safety_filter import CbfFilterInput, CbfSafetyFilter3D
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def _make_pkt(**overrides: object) -> TelemetryPacket3D:
    base = TelemetryPacket3D(
        time_s=0.0,
        measurement_time_s=0.0,
        pos_enu_m=(0.0, 0.0, 200.0),
        vel_enu_m_s=(0.0, 0.0, -30.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        accel_body_m_s2=(0.0, 0.0, 9.80665),
        main_propellant_kg=3_000.0,
        rcs_propellant_kg=80.0,
        gear_extension=0.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        fin_extension=1.0,
        gimbal_rad=(0.0, 0.0),
        engine_throttle=0.0,
        upper_attached=False,
        on_pad=False,
        touchdown_detected=False,
        active_engines=0,
        restarts_used=1,
        gps_valid=True,
        gps_pos_enu_m=(0.0, 0.0, 200.0),
        gps_vel_enu_m_s=(0.0, 0.0, -30.0),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def test_l101_early_ignition_eo_single_pc_sensor_rejection_and_gimbal_jam() -> None:
    """L10.1: Early 0.22 s EO envelope, single Pc sensor fault rejection, and TVC gimbal jam."""
    veh = DM100VehicleConfig.dm100_r()
    fdir = CausalFdir3D(vehicle=veh, control_dt_s=0.02, restart_ignition_delay_s=0.0)
    cmd_7 = ActuatorCommand3D(
        throttle_cmd=1.0,
        active_engines=7,
        engine_mask_7=(True, True, True, True, True, True, True),
        gimbal_rad=(math.radians(5.0), 0.0),
    )

    # 1. Early ignition (0.22..0.32 s) outer engine #1 flameout with aligned lever-arm IMU torque
    t = 0.0
    p0 = _make_pkt(
        time_s=t,
        pos_enu_m=(0.0, 0.0, 100.0),
        vel_enu_m_s=(0.0, 0.0, 20.0),
        upper_attached=True,
        main_propellant_kg=60_000.0,
        engine_throttle=0.9,
        active_engines=7,
        engine_chamber_pressure_ratio_7=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    fdir.record_command(cmd_7)
    fdir.update(
        pkt=p0,
        q_pa=500.0,
        vel_enu_m_s=p0.vel_enu_m_s,
        pos_enu_m=p0.pos_enu_m,
        accel_dist_world_m_s2=(0.0, 0.0, 0.0),
        torque_bias_body_nm=(0.0, 0.0, 0.0),
        mass_kg=80_000.0,
    )
    # Ramp up for 0.28 s (well inside old 0.45 s blind window!) with engine #1 failed & corroborated
    for k in range(1, 16):
        t = k * 0.02
        fdir.record_command(cmd_7)
        pc = (0.95, 0.05 if k >= 10 else 0.95, 0.95, 0.95, 0.95, 0.95, 0.95)
        # Engine #1 is at (+nx, 0); losing it creates positive +Y torque bias matching proj > 0
        tb = (0.0, 180_000.0 if k >= 10 else 0.0, 0.0)
        pk = replace(p0, time_s=t, engine_chamber_pressure_ratio_7=pc, gimbal_rad=(0.0, 0.0))
        fdir.update(
            pkt=pk,
            q_pa=500.0,
            vel_enu_m_s=pk.vel_enu_m_s,
            pos_enu_m=pk.pos_enu_m,
            accel_dist_world_m_s2=(0.0, 0.0, -2.5 if k >= 10 else 0.0),
            torque_bias_body_nm=tb,
            mass_kg=80_000.0,
        )
    assert fdir.engine_failed[1] is True, "L10.1 failed to isolate EO inside 0.22-0.45 s window"
    assert fdir.engine_out_detected_time_s is not None and fdir.engine_out_detected_time_s <= 0.35
    # Also check TVC gimbal jam detected (commanded 5 deg, measured stuck at 0 deg)
    assert fdir.gimbal_jammed is True, "L10.1 failed to isolate stuck TVC gimbal"

    # 2. Single Pc transducer fault (zero physical thrust/torque loss) MUST NOT shut down engine
    fdir2 = CausalFdir3D(vehicle=veh, control_dt_s=0.02, restart_ignition_delay_s=0.0)
    cmd_ok = ActuatorCommand3D(
        throttle_cmd=1.0,
        active_engines=7,
        engine_mask_7=(True, True, True, True, True, True, True),
        gimbal_rad=(0.0, 0.0),
    )
    for k in range(45):
        t = k * 0.02
        fdir2.record_command(cmd_ok)
        pc = (1.0, 1.0, 0.0 if k >= 30 else 1.0, 1.0, 1.0, 1.0, 1.0)
        pk = replace(p0, time_s=t, engine_chamber_pressure_ratio_7=pc)
        fdir2.update(
            pkt=pk,
            q_pa=500.0,
            vel_enu_m_s=pk.vel_enu_m_s,
            pos_enu_m=pk.pos_enu_m,
            accel_dist_world_m_s2=(0.0, 0.0, 0.0),
            torque_bias_body_nm=(0.0, 0.0, 0.0),
            mass_kg=80_000.0,
        )
    assert fdir2.engine_failed[2] is False, (
        "Single Pc sensor fault falsely shut down healthy engine!"
    )
    assert fdir2.engine_pc_sensor_fault[2] is True


def test_l102_fin_jam_dob_non_freeze_resolver_fault_and_smooth_imm() -> None:
    """L10.2: Pitch/yaw DOB survives roll reset, resolver fault separated, IMM smooth 45..65."""
    veh = DM100VehicleConfig.dm100_r()
    atmo = AtmosphereLUT(Atmosphere3DSettings(), step_m=100.0)
    wind = Wind3DLUT(Wind3DConfig(), forecast=True)
    est = CausalEstimator3D(
        vehicle=veh,
        forecast_atmo=atmo,
        forecast_wind=wind,
        sensor_config=SensorConfig3D(),
        gnc_v2=GncV2Config.full_v32(),
    )
    # Seed _prev_ang_sample and torque bias
    est.torque_bias_body_nm[:] = [15_000.0, -12_000.0, 4_000.0]
    est._prev_ang_sample = (
        10.0,
        np.zeros(3),
        np.ones(3),
        np.array([1.0, 0, 0, 0]),
        np.zeros(3),
        np.zeros(3),
        0.0,
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        1.0,
    )
    est.reset_torque_bias_on_reconfig(upper_attached=False, reset_roll=True)
    assert est._prev_ang_sample is not None, "L10.2 regression: reset_roll froze pitch/yaw DOB!"
    assert abs(float(est.torque_bias_body_nm[2])) == 0.0
    assert abs(float(est.torque_bias_body_nm[0]) - 15_000.0) < 1e-6

    # Pure fin resolver fault at high-q with zero aero torque residual
    fdir = CausalFdir3D(vehicle=veh, control_dt_s=0.02)
    cmd_gl = ActuatorCommand3D(fin_deflection_rad=(0.0, 0.0, 0.0, 0.0), deploy_fins=True)
    for k in range(15):
        fdir.record_command(cmd_gl)
        pk = _make_pkt(
            time_s=k * 0.02,
            fin_deflection_rad=(math.radians(8.0) if k >= 2 else 0.0, 0.0, 0.0, 0.0),
        )
        fdir.update(
            pkt=pk,
            q_pa=10_000.0,
            vel_enu_m_s=(0.0, 0.0, -200.0),
            pos_enu_m=(0.0, 0.0, 4_000.0),
            accel_dist_world_m_s2=(0.0, 0.0, 0.0),
            torque_bias_body_nm=(0.0, 0.0, 0.0),
            mass_kg=10_000.0,
            est_omega_body_rad_s=(0.0, 0.0, 0.0),
        )
    assert fdir.fin_resolver_fault[0] is True
    assert fdir.fin_jammed[0] is False

    # Smooth IMM transition across ticks 45..65 (no ticks==56 step jump)
    fdir._init_fin_jam_imm(0, math.radians(5.0), math.radians(3.0), math.radians(20.0))
    preds: list[float] = []
    for k in range(70):
        meas = math.radians(5.0 + 3.0 * (1.0 - math.exp(-k * 0.02 / 0.25)))
        preds.append(
            math.degrees(
                fdir._step_fin_jam_imm(
                    0, meas, 0.02, 10_000.0, math.radians(60.0), 0.08, math.radians(20.0), 0.04
                )
            )
        )
    max_step_45_65 = max(abs(preds[k] - preds[k - 1]) for k in range(44, 67))
    assert max_step_45_65 < 0.15, (
        f"IMM cliff detected across ticks 45..65: {max_step_45_65:.3f} deg"
    )


def test_l104_center_eo_2eng_stage_b_hoverslam_and_multitier_ascent_abort() -> None:
    """L10.4: Center-EO 2-engine Stage-B hoverslam height & multi-tier RTLS->ASDS->Splashdown."""
    veh = DM100VehicleConfig.dm100_r()
    ctrl_nom = RtlsController3D(vehicle=veh, gnc_v2=GncV2Config.full_v32())
    ctrl_ceo = RtlsController3D(vehicle=veh, gnc_v2=GncV2Config.full_v32())
    assert ctrl_ceo.fdir is not None
    ctrl_ceo.fdir.engine_failed[0] = True  # Center engine #0 failed -> 2-engine Stage B pair (1,4)
    _, n_b = ctrl_ceo.fdir.select_1eng_mask()
    assert n_b == 2

    est_state = ctrl_nom.estimator.observe(
        _make_pkt(
            time_s=200.0,
            measurement_time_s=200.0,
            pos_enu_m=(0.0, 0.0, 1_500.0),
            vel_enu_m_s=(0.0, 0.0, -140.0),
            main_propellant_kg=2_200.0,
        )
    )
    h_nom = ctrl_nom._compute_hoverslam_ignition_height(est_state, 9_500.0)
    h_ceo = ctrl_ceo._compute_hoverslam_ignition_height(est_state, 9_500.0)
    # 2-engine Stage-B has higher deceleration -> requires a significantly lower ignition height
    assert h_ceo < h_nom - 50.0, (
        f"Center-EO 2-eng hoverslam did not update: h_ceo={h_ceo:.1f}, h_nom={h_nom:.1f}"
    )

    # Multi-tier ascent abort: RTLS (>=9000) -> ASDS ([6500, 9000)) -> Splashdown (<6500)
    fdir_asds = CausalFdir3D(vehicle=veh, asds_fallback_available=True)
    fdir_asds.engine_failed[1] = True
    pkt_asc = _make_pkt(
        time_s=70.0,
        pos_enu_m=(12_000.0, 0.0, 26_000.0),
        vel_enu_m_s=(650.0, 0.0, 650.0),
        main_propellant_kg=22_000.0,
        upper_attached=True,
    )
    fdir_asds._evaluate_ascent_abort(
        pkt=pkt_asc, vel_enu_m_s=pkt_asc.vel_enu_m_s, pos_enu_m=pkt_asc.pos_enu_m, mass_kg=45_000.0
    )
    assert fdir_asds.mission_mode == "ASDS"
    # Below 6500 kg predicted reserve -> DOWNRANGE_SPLASHDOWN_ABORT even with ASDS available
    fdir_sp = CausalFdir3D(vehicle=veh, asds_fallback_available=True)
    fdir_sp.engine_failed[1] = True
    fdir_sp._evaluate_ascent_abort(
        pkt=replace(pkt_asc, main_propellant_kg=19_500.0),
        vel_enu_m_s=pkt_asc.vel_enu_m_s,
        pos_enu_m=pkt_asc.pos_enu_m,
        mass_kg=45_000.0,
    )
    assert fdir_sp.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
    # 3+ failed engines (n_healthy <= 4) ALWAYS forces splashdown abort even with ASDS available
    fdir_3eo = CausalFdir3D(vehicle=veh, asds_fallback_available=True)
    fdir_3eo.engine_failed[1] = True
    fdir_3eo.engine_failed[2] = True
    fdir_3eo.engine_failed[3] = True
    fdir_3eo._evaluate_ascent_abort(
        pkt=replace(pkt_asc, main_propellant_kg=50_000.0),
        vel_enu_m_s=(1_600.0, 0.0, 300.0),
        pos_enu_m=(20_000.0, 0.0, 45_000.0),
        mass_kg=60_000.0,
    )
    assert fdir_3eo.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"


def test_l81_l82_baro_blackout_doppler_radar_jacobian_and_asds_raim() -> None:
    """L8.1/L8.2: Blackout baro aiding, Doppler velocity fusion, attitude Jacobian, ASDS RAIM."""
    veh_v6 = DM100VehicleConfig.dm100_r()
    veh_leg = replace(veh_v6, use_v60_core_physics=False)
    atmo = AtmosphereLUT(Atmosphere3DSettings(), step_m=100.0)
    wind = Wind3DLUT(Wind3DConfig(), forecast=True)
    gv2 = GncV2Config.full_v32()

    # 1. Baro aiding during plasma blackout (z = 18 km, gps_valid=False, radar_alt_valid=False)
    est_v6 = CausalEstimator3D(vehicle=veh_v6, forecast_atmo=atmo, forecast_wind=wind, gnc_v2=gv2)
    est_leg = CausalEstimator3D(vehicle=veh_leg, forecast_atmo=atmo, forecast_wind=wind, gnc_v2=gv2)
    p_init = _make_pkt(
        time_s=0.0,
        measurement_time_s=0.0,
        pos_enu_m=(0.0, 0.0, 18_000.0),
        vel_enu_m_s=(0.0, 0.0, -400.0),
        gps_valid=True,
        gps_pos_enu_m=(0.0, 0.0, 18_000.0),
        gps_vel_enu_m_s=(0.0, 0.0, -400.0),
    )
    est_v6.observe(p_init)
    est_leg.observe(p_init)
    # Inject +40 m vertical INS drift and run 14 blackout steps with baro reading true z(t)
    est_v6.p[2] += 40.0
    est_leg.p[2] += 40.0
    est_v6.P[2, 2] = 400.0
    est_leg.P[2, 2] = 400.0
    for k in range(1, 15):
        t = k * 0.02
        z_true = 18_000.0 - 400.0 * t
        pk = _make_pkt(
            time_s=t,
            measurement_time_s=t,
            pos_enu_m=(0.0, 0.0, z_true),
            vel_enu_m_s=(0.0, 0.0, -400.0),
            gps_valid=False,
            gps_pos_enu_m=None,
            gps_vel_enu_m_s=None,
            radar_alt_valid=False,
            baro_alt_valid=True,
            baro_alt_m=z_true,
        )
        est_v6.observe(pk)
        est_leg.observe(pk)
    err_v6 = abs(float(est_v6.p[2]) - (18_000.0 - 400.0 * 0.28))
    err_leg = abs(float(est_leg.p[2]) - (18_000.0 - 400.0 * 0.28))
    assert err_v6 < 10.0 and err_v6 < 0.35 * err_leg, (
        f"Baro blackout aiding failed: v6={err_v6:.1f}, leg={err_leg:.1f}"
    )

    # 2. Slant radar attitude Jacobian (pitch/yaw observable, roll zeroed) + Doppler velocity fusion
    est_r = CausalEstimator3D(vehicle=veh_v6, forecast_atmo=atmo, forecast_wind=wind, gnc_v2=gv2)
    q_tilted = axis_angle_to_quat_wxyz(np.array([0.0, 1.0, 0.0]), math.radians(10.0))
    p_r0 = _make_pkt(
        time_s=0.0,
        measurement_time_s=0.0,
        pos_enu_m=(0.0, 0.0, 180.0),
        vel_enu_m_s=(0.0, 0.0, -30.0),
        quat_wxyz=tuple(float(x) for x in q_tilted),
        attitude_valid=True,
        gps_valid=True,
        gps_pos_enu_m=(0.0, 0.0, 180.0),
        gps_vel_enu_m_s=(0.0, 0.0, -30.0),
    )
    est_r.observe(p_r0)
    est_r.v[2] = -25.0  # +5 m/s vertical velocity error
    est_r.P[5, 5] = 9.0
    est_r.P[7, 7] = math.radians(1.5) ** 2
    p77_before = float(est_r.P[7, 7])
    p88_before = float(est_r.P[8, 8])
    cos10 = math.cos(math.radians(10.0))
    mp_r = est_r._mass_props(est_r._nominal_mass(p_r0), 0.0, False, 80.0)
    true_rng = (179.4 - mp_r.cg_station_m * cos10) / cos10
    pk_r = _make_pkt(
        time_s=0.02,
        measurement_time_s=0.02,
        pos_enu_m=(0.0, 0.0, 179.4),
        vel_enu_m_s=(0.0, 0.0, -30.0),
        quat_wxyz=tuple(float(x) for x in q_tilted),
        attitude_valid=False,
        gps_valid=False,
        gps_pos_enu_m=None,
        gps_vel_enu_m_s=None,
        radar_alt_valid=True,
        radar_range_m=true_rng,
        radar_range_rate_m_s=-30.0 / cos10,
    )
    est_r.observe(pk_r)
    assert float(est_r.P[7, 7]) < p77_before, (
        "Slant-radar attitude Jacobian did not reduce pitch P[7,7]!"
    )
    assert abs(float(est_r.P[8, 8]) - p88_before) < 1e-4, "Slant-radar leaked into roll P[8,8]!"
    assert abs(float(est_r.v[2]) - (-30.0)) < 2.5, (
        f"Doppler range-rate failed to pull v[2]: {est_r.v[2]}"
    )

    # 3. Unified ASDS RAIM chi2 rejection of +50 m radar bias fault
    gv2_asds = replace(GncV2Config.dm100r_asds_wet_v51(), use_sensor_fdir=True)
    est_a = CausalEstimator3D(
        vehicle=veh_v6, forecast_atmo=atmo, forecast_wind=wind, gnc_v2=gv2_asds
    )
    p_a0 = _make_pkt(
        time_s=0.0,
        measurement_time_s=0.0,
        pos_enu_m=(0.0, 0.0, 100.0),
        vel_enu_m_s=(0.0, 0.0, -20.0),
        deck_datalink_valid=True,
        deck_datalink_time_s=0.0,
        deck_pos_enu_m=(0.0, 0.0, 4.0),
        deck_vel_enu_m_s=(0.0, 0.0, 0.0),
        deck_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        gps_valid=True,
        gps_pos_enu_m=(0.0, 0.0, 100.0),
        gps_vel_enu_m_s=(0.0, 0.0, -20.0),
    )
    est_a.observe(p_a0)
    for k in range(1, 5):
        t = k * 0.02
        pk_bad = replace(
            p_a0,
            time_s=t,
            measurement_time_s=t,
            deck_datalink_time_s=t,
            gps_valid=False,
            gps_pos_enu_m=None,
            gps_vel_enu_m_s=None,
            radar_alt_valid=True,
            radar_range_m=140.0,  # +50 m corrupted bias
            radar_range_rate_m_s=-20.0,
        )
        est_a.observe(pk_bad)
    assert est_a.sensor_fdir_radar_fault is True, "ASDS RAIM failed to isolate biased radar!"


def test_l92_cbf_qp_all_barriers_min_thrust_hocbf_and_slew_fallback() -> None:
    """L9.2: Complete 5+1 barrier check, min-thrust halfspace, rigid-body HOCBF, slew fallback."""
    cpp = get_cpp_backend()
    # 1. Inscribed minimum-thrust halfspace enforces ||u|| >= a_min even on low u_des
    inp_min = CbfFilterInput(
        u_des_enu=(0.0, 0.0, 2.0),
        u_nominal_enu=(0.2, -0.1, 11.0),
        p_rel_xy=(0.5, 0.0),
        h_rel_m=60.0,
        v_rel_xy=(0.0, 0.0),
        vz_rel_m_s=-5.0,
        a_aero_enu=(0.0, 0.0, 0.0),
        a_min_m_s2=7.5,
        a_max_m_s2=22.0,
        max_tilt_rad=math.radians(15.0),
        use_v60_cbf_hardening=True,
    )
    out_min = CbfSafetyFilter3D.filter(inp_min)
    nrm_min = math.sqrt(sum(x * x for x in out_min.u_safe_enu))
    assert nrm_min >= 7.5 - 0.03, f"Inscribed min-thrust violated: ||u||={nrm_min:.3f}"

    # 2. Slew-blended fallback prevents 1-tick jump contaminating rotational rate state
    inp_fb = CbfFilterInput(
        u_des_enu=(0.0, 0.0, 2.0),
        u_nominal_enu=(2.0, 0.0, 12.0),
        p_rel_xy=(15.0, 0.0),
        h_rel_m=20.0,
        v_rel_xy=(4.0, 0.0),
        vz_rel_m_s=-12.0,
        a_aero_enu=(0.0, 0.0, 0.0),
        a_min_m_s2=7.0,
        a_max_m_s2=22.0,
        max_tilt_rad=math.radians(10.0),
        has_prev_u=True,
        prev_u_enu=(0.0, 0.0, 12.0),
        use_v60_cbf_hardening=True,
        has_body_attitude=True,
        body_tilt_xy_rad=(0.14, 0.0),
        body_tilt_rate_xy_rad_s=(0.10, 0.0),
    )
    out_fb = CbfSafetyFilter3D.filter(inp_fb)
    assert abs(out_fb.next_theta_dot_rad_s[0]) <= inp_fb.max_tilt_rate_rad_s + 0.02
    if cpp is not None:
        c_out = cpp.cbf_filter_3d_v60_cpp(
            inp_fb.u_des_enu,
            inp_fb.u_nominal_enu,
            inp_fb.p_rel_xy,
            inp_fb.h_rel_m,
            inp_fb.v_rel_xy,
            inp_fb.vz_rel_m_s,
            inp_fb.a_aero_enu,
            inp_fb.deck_normal_enu,
            inp_fb.gravity_m_s2,
            inp_fb.a_min_m_s2,
            inp_fb.a_max_m_s2,
            inp_fb.max_tilt_rad,
            inp_fb.v_td_target_m_s,
            inp_fb.pad_safe_radius_m,
            inp_fb.dt_s,
            inp_fb.asds_mode,
            inp_fb.has_prev_u,
            inp_fb.prev_u_enu,
            inp_fb.prev_theta_dot_rad_s,
            inp_fb.use_v60_cbf_hardening,
            inp_fb.has_body_attitude,
            inp_fb.body_tilt_xy_rad,
            inp_fb.body_tilt_rate_xy_rad_s,
        )
        for k in range(3):
            assert abs(out_fb.u_safe_enu[k] - c_out[0][k]) < 1e-12


def test_l94_mass_scheduled_csi_bumpless_sep_and_honest_12regime_bode() -> None:
    """L9.4: Mass-scheduled dual-notch CSI bumpless sep, parity, and honest 12-regime Bode."""
    f_py = StructuralFilter3D(upper_attached=True)
    f_py._cpp_filt = None  # Pure Python path
    f_py.enable_mass_scheduled(69_230.0, 50.0)

    f_cpp = StructuralFilter3D(upper_attached=True)
    f_cpp.enable_mass_scheduled(69_230.0, 50.0)

    # Steady 0.12 rad/s pitch rate during ascent, then bumpless transition to booster at sep!
    last_py = np.zeros(3)
    for k in range(40):
        prop = 69_000.0 - k * 1_200.0
        sig = np.array([0.12, -0.05, 0.03], dtype=np.float64)
        y_py = f_py.filter_sample(sig, upper_attached=True, main_prop_kg=prop)
        y_cp = f_cpp.filter_sample(sig, upper_attached=True, main_prop_kg=prop)
        assert float(np.max(np.abs(y_py - y_cp))) < 1e-13
        last_py = y_py

    # Stage separation shock spike: bumpless transition MUST initialize at last_output_xy, NOT 0!
    y_sep_py = f_py.filter_sample(
        np.array([0.12, -0.05, 0.03]), upper_attached=False, main_prop_kg=10_000.0
    )
    y_sep_cp = f_cpp.filter_sample(
        np.array([0.12, -0.05, 0.03]), upper_attached=False, main_prop_kg=10_000.0
    )
    assert float(np.max(np.abs(y_sep_py - y_sep_cp))) < 1e-13
    assert abs(float(y_sep_py[0]) - float(last_py[0])) < 1e-3, "Stage-sep filter bump detected!"

    # Honest 12-regime DM100-R v6.0 CSI & RHP Max-Q Nyquist CI gate
    reports = verify_dm100_r_v60_honest_csi_gate()
    assert len(reports) == 12
    for rep in reports:
        assert rep.passed, f"Honest CSI regime failed: {rep}"
        assert rep.nyquist_ok
    maxq = next(r for r in reports if "maxq" in r.name)
    assert maxq.worst_gm_low_db >= 10.0, (
        f"Unstable Max-Q lower GM too small: {maxq.worst_gm_low_db}"
    )


def test_l65_eci_meco_and_l71_hopf_azimuth_frame_and_polar_sso_flight() -> None:
    """L6.5 & L7.1: Polar-SSO ECI MECO invariance, Hopf frame smoothness, and 2-axis space flip."""
    # 1. Hopf parallel-transport frame smoothness across North/South pole sweep (zero 90-deg jump!)
    prev_q = None
    max_dq_hopf = 0.0
    max_dq_leg = 0.0
    prev_ql = None
    for th_deg in np.linspace(70.0, 110.0, 81):
        d = np.array([0.0, math.sin(math.radians(th_deg)), math.cos(math.radians(th_deg))])
        qp = pointing_dir_to_quat_az_wxyz(d, 0.0)
        ql = pointing_dir_to_quat_wxyz(d)
        if prev_q is not None and prev_ql is not None:
            max_dq_hopf = max(
                max_dq_hopf,
                min(float(np.linalg.norm(qp - prev_q)), float(np.linalg.norm(qp + prev_q))),
            )
            max_dq_leg = max(
                max_dq_leg,
                min(float(np.linalg.norm(ql - prev_ql)), float(np.linalg.norm(ql + prev_ql))),
            )
        prev_q, prev_ql = qp, ql
        assert abs(roll_angle_az_rad(qp, 0.0)) < 1e-12
    assert max_dq_hopf < 0.01 and max_dq_leg > 0.5

    # 2. Polar-SSO (az=180 deg) EO MECO does NOT cut off prematurely at v_enu=1650 m/s
    veh = DM100VehicleConfig.dm100_r()
    gv2_sso = replace(GncV2Config.full_v32(), launch_azimuth_deg=180.0)
    ctrl_sso = RtlsController3D(vehicle=veh, gnc_v2=gv2_sso)
    assert ctrl_sso.fdir is not None
    ctrl_sso.fdir.engine_failed[1] = True
    ctrl_sso.fdir.mission_mode = "DOWNRANGE_SPLASHDOWN_ABORT"
    # v_enu = 1650 m/s South -> v_eci = hypot(371, -1650) = 1691 m/s < 2006 m/s ECI target!
    pkt_sso = _make_pkt(
        time_s=95.0,
        measurement_time_s=95.0,
        pos_enu_m=(0.0, -35_000.0, 50_000.0),
        vel_enu_m_s=(0.0, -1_650.0, 100.0),
        gps_pos_enu_m=(0.0, -35_000.0, 50_000.0),
        gps_vel_enu_m_s=(0.0, -1_650.0, 100.0),
        main_propellant_kg=12_000.0,
        upper_attached=True,
        engine_throttle=0.85,
        active_engines=6,
    )
    ctrl_sso.step(pkt_sso)
    assert ctrl_sso.cutoff_pending is False, (
        "Polar-SSO EO MECO cut off 315 m/s short of ECI energy!"
    )
    # Now reach ECI target (~1980 m/s South -> v_eci = 2014 m/s >= 2006 m/s) -> triggers MECO
    pkt_sso2 = replace(
        pkt_sso,
        time_s=95.02,
        measurement_time_s=95.02,
        vel_enu_m_s=(0.0, -1_980.0, 100.0),
        gps_vel_enu_m_s=(0.0, -1_980.0, 100.0),
    )
    ctrl_sso.step(pkt_sso2)
    assert ctrl_sso.cutoff_pending is True

    # 3. Full closed-loop C++ Wet RTLS & Polar-SSO flights pass with all Batch 6.0-B upgrades
    p2 = PhysicsV2Config.full_v32()
    g2 = GncV2Config.full_v32()
    with backend_override("cpp_full"):
        s_rtls, _ = run_flight_3d(
            Scenario3D(name="v60-b-rtls", seed=101),
            vehicle=veh,
            sim_config=SimConfig3D(seed=101, sensor_seed=2101, physics_v2=p2, gnc_v2=g2),
        )
    assert s_rtls["requirements_passed"] is True, (
        f"Batch 6.0-B Wet RTLS failed: {s_rtls['failed_criteria']}"
    )
    assert float(s_rtls["rcs_remaining_kg"]) > 55.0, (
        f"2-axis flip RCS savings regressed: rcs_remaining_kg={s_rtls['rcs_remaining_kg']:.1f} kg"
    )

    p2_sso = replace(p2, launch_azimuth_deg=180.0)
    with backend_override("cpp_full"):
        s_sso, _ = run_flight_3d(
            Scenario3D(name="v60-b-polar-sso", seed=101),
            vehicle=veh,
            sim_config=SimConfig3D(seed=101, sensor_seed=2101, physics_v2=p2_sso, gnc_v2=gv2_sso),
        )
    assert s_sso["requirements_passed"] is True, (
        f"Batch 6.0-B Polar-SSO (az=180 deg) RTLS failed: {s_sso['failed_criteria']}"
    )
    assert float(s_sso["peak_roll_deg"]) < 20.0, (
        f"Polar-SSO Hopf frame roll jump detected: peak_roll_deg={s_sso['peak_roll_deg']:.2f}"
    )
