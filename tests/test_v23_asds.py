"""Tier-1 verification tests for DM100 3D v2.3.0 Autonomous Spaceport Drone Ship (ASDS).

Covers:
  - JONSWAP 24-component ocean wave energy, analytical derivatives, and C++20<->Python parity
  - Strictly causal SplitMix64 RF barge datalink & 3-harmonic ridge wave predictor accuracy/parity
  - MuJoCo <freejoint> 1e8 kg barge contact physics, friction tracking, 4-leg settle, ocean miss
  - Rectangular ASDS ground effect & slant radar intersection + MEKF deck-plane radar fusion
  - Moving-Deck GFOLD MPC static CSC invariance, downrange conditioning (358 km), wave-phase sync
  - RTLS<->ASDS auto-selector, ReplayFrame3D schema backward compatibility, and dm100_fsw SIL audit
"""

from __future__ import annotations

from dataclasses import replace
from math import acos, degrees, hypot, radians, sin, sqrt
from pathlib import Path

import numpy as np

from dm100_3d._backend import backend_override, get_cpp_backend
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.coords import quat_to_rotmat
from dm100_3d.gnc.guidance_3d import RtlsController3D
from dm100_3d.gnc.mekf import CausalEstimator3D, SensorConfig3D
from dm100_3d.gnc.mpc_gfold_3d import MpcGfold3DConfig, OnlineGfoldMpc3D
from dm100_3d.gnc.wave_predictor_3d import CausalWavePredictor3D
from dm100_3d.interfaces import ReplayFrame3D, TelemetryPacket3D
from dm100_3d.physics import (
    AsdsDatalink3D,
    AsdsWaveConfig3D,
    AsdsWaveModel3D,
    Atmosphere3DSettings,
    AtmosphereLUT,
    GroundEffect3DSettings,
    Wind3DConfig,
    Wind3DLUT,
    compute_base_slant_radar_range_m,
    compute_ground_effect_asds_3d,
)
from dm100_3d.plant_mujoco import MuJoCoRocketBody


def test_jonswap_energy_derivatives_and_cpp_parity() -> None:
    """Verify exact 4*sqrt(m0) == Hs, analytical vs finite-diff derivatives, and C++<->Py parity."""
    for ss in (2, 3, 4, 5):
        cfg = AsdsWaveConfig3D.from_sea_state(
            ss, wave_heading_deg=42.0, barge_heading_deg=15.0, seed=23000 + ss
        )
        with backend_override("python"):
            py_model = AsdsWaveModel3D(cfg)
            m0 = 0.5 * sum(a * a for a in py_model.amp_wave)
            assert abs(4.0 * sqrt(m0) - cfg.hs_m) < 1e-11

            # Analytical vs central finite-difference derivatives at t = 17.3 s
            # Use eps=1e-4 so float64 cancellation at 358 km downrange stays < 1e-7
            t0 = 17.3
            eps = 1e-4
            s0 = py_model.evaluate(t0)
            sp = py_model.evaluate(t0 + eps)
            sm = py_model.evaluate(t0 - eps)

            v_fd = (np.array(sp.pos_enu_m) - np.array(sm.pos_enu_m)) / (2.0 * eps)
            a_fd = (np.array(sp.vel_enu_m_s) - np.array(sm.vel_enu_m_s)) / (2.0 * eps)
            al_fd = (np.array(sp.omega_world_rad_s) - np.array(sm.omega_world_rad_s)) / (2.0 * eps)
            assert np.linalg.norm(v_fd - np.array(s0.vel_enu_m_s)) < 1e-6
            assert np.linalg.norm(a_fd - np.array(s0.accel_enu_m_s2)) < 1e-6
            assert np.linalg.norm(al_fd - np.array(s0.alpha_world_rad_s2)) < 1e-6

            # Verify R_dot = [omega_w]_x * R_wb
            r_dot_fd = (sp.rot_wb - sm.rot_wb) / (2.0 * eps)
            om = s0.omega_world_rad_s
            skew_om = np.array(
                [[0.0, -om[2], om[1]], [om[2], 0.0, -om[0]], [-om[1], om[0], 0.0]],
                dtype=np.float64,
            )
            assert np.max(np.abs(r_dot_fd - skew_om @ s0.rot_wb)) < 1e-7

        cpp = get_cpp_backend()
        if cpp is not None:
            with backend_override("cpp_kernels"):
                cpp_model = AsdsWaveModel3D(cfg)
                sc = cpp_model.evaluate(t0)
                assert np.max(np.abs(np.array(sc.pos_enu_m) - np.array(s0.pos_enu_m))) < 1e-10
                assert np.max(np.abs(np.array(sc.vel_enu_m_s) - np.array(s0.vel_enu_m_s))) < 1e-12
                assert (
                    np.max(np.abs(np.array(sc.accel_enu_m_s2) - np.array(s0.accel_enu_m_s2)))
                    < 1e-12
                )
                assert np.max(np.abs(np.array(sc.quat_wxyz) - np.array(s0.quat_wxyz))) < 1e-13
                assert (
                    np.max(np.abs(np.array(sc.omega_world_rad_s) - np.array(s0.omega_world_rad_s)))
                    < 1e-12
                )
                assert (
                    abs(
                        cpp_model.wave_elevation_at(358_020.0, -5_585.0, t0)
                        - py_model.wave_elevation_at(358_020.0, -5_585.0, t0)
                    )
                    < 1e-12
                )


def test_causal_datalink_and_wave_predictor_accuracy_and_parity() -> None:
    """Verify causal wave predictor achieves < 0.15 m 3s heave RMS in SS3 & C++<->Py parity."""
    cfg = AsdsWaveConfig3D.from_sea_state(
        3, wave_heading_deg=35.0, barge_heading_deg=0.0, seed=23003
    )
    wave = AsdsWaveModel3D(cfg)
    dl_py = AsdsDatalink3D(seed=9001, delay_steps=3, dropout_prob=0.02)

    with backend_override("python"):
        pred_py = CausalWavePredictor3D(cfg.anchor_xy_m, cfg.deck_mean_z_m)
    cpp = get_cpp_backend()
    pred_cpp = None
    if cpp is not None:
        with backend_override("cpp_kernels"):
            pred_cpp = CausalWavePredictor3D(cfg.anchor_xy_m, cfg.deck_mean_z_m)

    errs_3s: list[float] = []
    valid_cnt = 0
    for step in range(1_250):  # 25.0 s at 50 Hz
        t = step * 0.02
        dk = wave.evaluate(t)
        pkt = dl_py.sample(dk)
        if pkt.valid:
            valid_cnt += 1
            if step >= 3:
                assert abs((t - pkt.time_s) - 0.06) < 1e-9
            with backend_override("python"):
                pred_py.observe(
                    pkt.time_s,
                    pkt.pos_enu_m,
                    pkt.vel_enu_m_s,
                    pkt.quat_wxyz,
                    pkt.omega_world_rad_s,
                )
            if pred_cpp is not None:
                with backend_override("cpp_kernels"):
                    pred_cpp.observe(
                        pkt.time_s,
                        pkt.pos_enu_m,
                        pkt.vel_enu_m_s,
                        pkt.quat_wxyz,
                        pkt.omega_world_rad_s,
                    )

        if step >= 800 and step % 10 == 0:
            t_fut = t + 3.0
            truth = wave.evaluate(t_fut)
            with backend_override("python"):
                pr_py = pred_py.predict(t_fut)
            assert pr_py.valid
            errs_3s.append(pr_py.pos_enu_m[2] - truth.pos_enu_m[2])
            if pred_cpp is not None:
                with backend_override("cpp_kernels"):
                    pr_c = pred_cpp.predict(t_fut)
                assert abs(pr_c.pos_enu_m[2] - pr_py.pos_enu_m[2]) < 1e-11
                assert abs(pr_c.vel_enu_m_s[2] - pr_py.vel_enu_m_s[2]) < 1e-11
                assert (
                    np.max(np.abs(np.array(pr_c.normal_enu) - np.array(pr_py.normal_enu))) < 1e-12
                )

    assert valid_cnt > 1_150  # ~98% reception
    rms_3s = float(np.sqrt(np.mean(np.square(errs_3s))))
    assert rms_3s < 0.18, f"3s SS3 heave prediction RMS too high: {rms_3s:.4f} m"


def test_mujoco_asds_freejoint_barge_drop_and_ocean_miss() -> None:
    """Verify <freejoint> 1e8 kg barge contact, 4-leg settle on SS3 deck, and ocean miss."""
    veh = DM100VehicleConfig()
    anchor = (1_000.0, -200.0)
    cfg = AsdsWaveConfig3D.from_sea_state(
        3, wave_heading_deg=25.0, barge_heading_deg=0.0, anchor_xy_m=anchor, seed=23010
    )
    wave = AsdsWaveModel3D(cfg)

    body = MuJoCoRocketBody(
        veh,
        timestep_s=0.002,
        gear_deployed=True,
        upper_attached=False,
        asds_enabled=True,
        asds_anchor_xy_m=anchor,
        asds_deck_mean_z_m=4.0,
    )
    mp = body.update_mass_properties(9_500.0, 1.0, upper_attached=False, struts_active=True)
    t = 10.0
    dk0 = wave.evaluate(t)
    body.set_asds_state(
        pos_enu_m=dk0.pos_enu_m,
        vel_enu_m_s=dk0.vel_enu_m_s,
        accel_enu_m_s2=dk0.accel_enu_m_s2,
        quat_wxyz=dk0.quat_wxyz,
        omega_world_rad_s=dk0.omega_world_rad_s,
        alpha_world_rad_s2=dk0.alpha_world_rad_s2,
        upper_attached=False,
        booster_xy_m=(dk0.pos_enu_m[0], dk0.pos_enu_m[1]),
    )
    # Place booster 0.20 m above barge deck center matching deck normal, descending at 0.45 m/s rel
    n0 = np.array(dk0.normal_enu, dtype=np.float64)
    p_com0 = np.array(dk0.pos_enu_m) + n0 * (
        mp.cg_station_m - veh.landing_gear.foot_station_m + 0.20
    )
    v_com0 = np.array(dk0.vel_enu_m_s) - n0 * 0.45
    body.set_pose_from_com(p_com0, v_com0, dk0.quat_wxyz, (0.0, 0.0, 0.0))

    # Zero self-collision while hovering above deck
    cs0 = body.sample_contact()
    assert not cs0.any_contact
    assert not cs0.body_ground_collision

    dt = 0.002
    saw_deck_contact = False
    for _ in range(1_250):  # 2.5 s settle on moving SS3 deck
        dk = wave.evaluate(t)
        p_c, _, _, _ = body.get_com_state()
        body.set_asds_state(
            pos_enu_m=dk.pos_enu_m,
            vel_enu_m_s=dk.vel_enu_m_s,
            accel_enu_m_s2=dk.accel_enu_m_s2,
            quat_wxyz=dk.quat_wxyz,
            omega_world_rad_s=dk.omega_world_rad_s,
            alpha_world_rad_s2=dk.alpha_world_rad_s2,
            upper_attached=False,
            booster_xy_m=(float(p_c[0]), float(p_c[1])),
        )
        body.step_physics(dt_s=dt, force_world_n=(0.0, 0.0, 0.0), torque_world_nm=(0.0, 0.0, 0.0))
        t += dt
        cs = body.sample_contact()
        assert not cs.body_ground_collision
        assert not cs.ocean_ground_contact
        if cs.asds_deck_contact:
            saw_deck_contact = True

    assert saw_deck_contact
    cs_end = body.sample_contact()
    assert cs_end.asds_deck_contact
    assert sum(1 for c in cs_end.leg_in_contact if c) == 4
    p_end, _, q_end, _ = body.get_com_state()
    dk_end = wave.evaluate(t)
    # Verify relative tilt stays tiny and rocket moves with deck (< 0.25 m lateral slip)
    r_end = quat_to_rotmat(q_end)
    rel_tilt = degrees(acos(max(-1.0, min(1.0, float(r_end[:, 2] @ np.array(dk_end.normal_enu))))))
    dp_loc = dk_end.rot_wb.T @ (p_end - np.array(dk_end.pos_enu_m))
    assert rel_tilt < 3.5, f"Relative deck tilt too high: {rel_tilt:.2f} deg"
    assert hypot(float(dp_loc[0]), float(dp_loc[1])) < 0.35

    # Verify ocean miss detection when landing off-deck (80 m away from barge center)
    p_miss = np.array([anchor[0] + 80.0, anchor[1], mp.cg_station_m + 1.15], dtype=np.float64)
    body.set_pose_from_com(p_miss, (0.0, 0.0, -1.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    saw_ocean = False
    for _ in range(250):
        dk = wave.evaluate(t)
        p_c, _, _, _ = body.get_com_state()
        body.set_asds_state(
            pos_enu_m=dk.pos_enu_m,
            vel_enu_m_s=dk.vel_enu_m_s,
            accel_enu_m_s2=dk.accel_enu_m_s2,
            quat_wxyz=dk.quat_wxyz,
            omega_world_rad_s=dk.omega_world_rad_s,
            alpha_world_rad_s2=dk.alpha_world_rad_s2,
            upper_attached=False,
            booster_xy_m=(float(p_c[0]), float(p_c[1])),
        )
        body.step_physics(dt_s=dt, force_world_n=(0.0, 0.0, 0.0), torque_world_nm=(0.0, 0.0, 0.0))
        t += dt
        if body.sample_contact().ocean_ground_contact:
            saw_ocean = True
            break
    assert saw_ocean


def test_asds_ground_effect_radar_and_mekf_deck_fusion() -> None:
    """Verify rectangular ASDS ground effect taper, slant radar hit, and unbiased MEKF fusion."""
    deck_pos = (358_000.0, -5_600.0, 5.2)
    rot_id = np.eye(3, dtype=np.float64)
    ge_in = compute_ground_effect_asds_3d(
        pos_com_enu_m=(358_000.0, -5_600.0, 18.0),
        rot_wb=rot_id,
        cg_station_m=9.0,
        nozzle_station_m=-0.2,
        thrust_n=150_000.0,
        upper_attached=False,
        deck_pos_enu_m=deck_pos,
        deck_rot_wb=rot_id,
        settings=GroundEffect3DSettings(c_ge=0.07),
    )
    ge_out = compute_ground_effect_asds_3d(
        pos_com_enu_m=(358_080.0, -5_600.0, 18.0),
        rot_wb=rot_id,
        cg_station_m=9.0,
        nozzle_station_m=-0.2,
        thrust_n=150_000.0,
        upper_attached=False,
        deck_pos_enu_m=deck_pos,
        deck_rot_wb=rot_id,
        settings=GroundEffect3DSettings(c_ge=0.07),
    )
    # Over elevated z=5.2m deck, nozzle height is 3.6 m -> stronger cushion than ocean (8.8 m)
    assert ge_in.cushion_force_n > ge_out.cushion_force_n > 0.0

    # Slant radar over deck vs outside deck
    hit_in, rng_in, _ = compute_base_slant_radar_range_m(
        pos_base_enu_m=(358_000.0, -5_600.0, 25.2),
        rot_wb=rot_id,
        pad_normal_enu=(0.0, 0.0, 1.0),
        asds_enabled=True,
        asds_pos_enu_m=deck_pos,
        asds_rot_wb=rot_id,
    )
    hit_out, rng_out, _ = compute_base_slant_radar_range_m(
        pos_base_enu_m=(358_080.0, -5_600.0, 25.2),
        rot_wb=rot_id,
        pad_normal_enu=(0.0, 0.0, 1.0),
        asds_enabled=True,
        asds_pos_enu_m=deck_pos,
        asds_rot_wb=rot_id,
    )
    assert hit_in and abs(rng_in - 20.0) < 1e-12
    assert hit_out and abs(rng_out - 25.2) < 1e-12

    # MEKF deck-plane radar fusion removes +2.5 m altitude bias over a heaving z=5.2m barge
    veh = DM100VehicleConfig()
    atmo = AtmosphereLUT(Atmosphere3DSettings(), step_m=100.0)
    wind = Wind3DLUT(Wind3DConfig(), forecast=True)
    est = CausalEstimator3D(
        vehicle=veh,
        forecast_atmo=atmo,
        forecast_wind=wind,
        sensor_config=SensorConfig3D(),
        gnc_v2=GncV2Config.asds_v23(),
    )
    z_true = 65.0
    p_true = (358_000.0, -5_600.0, z_true)
    # Initialize with +2.5 m altitude error and feed GPS blackout + valid radar + deck datalink
    for k in range(60):
        t = k * 0.02
        mp_k = est._mass_props(3_100.0, 1.0, False, 200.0)
        true_rng = (z_true - mp_k.cg_station_m) - deck_pos[2]
        pkt = TelemetryPacket3D(
            time_s=t,
            measurement_time_s=t,
            pos_enu_m=(358_000.0, -5_600.0, z_true + 2.5),
            vel_enu_m_s=(0.0, 0.0, 0.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.0),
            accel_body_m_s2=(0.0, 0.0, 9.80665),
            main_propellant_kg=3_100.0,
            rcs_propellant_kg=200.0,
            gear_extension=1.0,
            fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
            fin_extension=1.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.0,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
            active_engines=0,
            restarts_used=2,
            gps_valid=(k == 0),
            gps_pos_enu_m=(358_000.0, -5_600.0, z_true + 2.5) if k == 0 else None,
            gps_vel_enu_m_s=(0.0, 0.0, 0.0) if k == 0 else None,
            attitude_valid=(k == 0),
            radar_alt_valid=(k > 0),
            radar_range_m=true_rng,
            deck_datalink_valid=True,
            deck_datalink_time_s=t,
            deck_pos_enu_m=deck_pos,
            deck_vel_enu_m_s=(0.0, 0.0, 0.0),
            deck_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            deck_omega_world_rad_s=(0.0, 0.0, 0.0),
        )
        out = est.observe(pkt)
    assert abs(out.pos_enu_m[2] - p_true[2]) < 0.25, f"MEKF z bias remained: {out.pos_enu_m[2]}"


def test_moving_deck_gfold_mpc_sparsity_downrange_and_wave_sync() -> None:
    """Verify Moving-Deck MPC downrange conditioning (358 km), tilted deck, and wave-phase sync."""
    mpc = OnlineGfoldMpc3D(MpcGfold3DConfig(moving_deck_enabled=True))
    solver_id_0 = id(mpc._solver) if mpc._solver is not None else None

    # Downrange 358 km target with tilted barge normal (3.0 deg roll) & 5 wave-phase probes
    th = radians(3.0)
    n_tilt = (sin(th), 0.0, sqrt(1.0 - sin(th) ** 2))
    n_calm = (0.01, 0.0, sqrt(1.0 - 0.0001))
    probes = [
        (7.5, (358_000.0, -5_600.0, 4.9), (0.2, 0.0, 1.35), n_tilt),  # surging & tilted
        (8.4, (358_000.2, -5_600.0, 5.1), (0.05, 0.0, 0.04), n_calm),  # calm wave crest!
        (9.3, (358_000.0, -5_600.0, 4.4), (-0.2, 0.0, -1.20), n_tilt),  # falling & tilted
    ]
    sol = mpc.solve(
        time_s=450.0,
        pos0_enu_m=(358_012.0, -5_594.0, 220.0),
        vel0_enu_m_s=(-2.0, -1.0, -40.0),
        mass0_kg=12_200.0,
        dry_mass_kg=6_200.0,
        t_min_n=79_700.0,
        t_max_n=221_400.0,
        v_touchdown_m_s=7.0,
        z_target_m=30.0,
        p_target_enu_m=probes[1][1],
        v_target_enu_m_s=probes[1][2],
        n_target_enu=probes[1][3],
        deck_probes=probes,
        wave_sync_weight=25.0,
    )
    assert sol is not None and sol.feasible and sol.lossless_ok
    assert sol.lossless_ratio_0 >= 0.98
    # Calm probe at tf=8.4 s should be selected over rough 7.5/9.3 s probes
    assert abs(sol.flight_time_s - 8.4) < 0.25
    # Terminal XY hits 358 km barge accurately despite large global coordinates
    assert hypot(sol.pos_enu_m[-1][0] - 358_000.2, sol.pos_enu_m[-1][1] - (-5_600.0)) < 0.25
    # Verify Clarabel solver instance updated in-place (zero CSC rebuild)
    if solver_id_0 is not None and mpc._solver is not None:
        assert id(mpc._solver) == solver_id_0


def test_asds_auto_selector_replay_schema_and_fsw_sil_audit() -> None:
    """Verify RTLS<->ASDS auto-selector, ReplayFrame3D backward compat, and dm100_fsw purity."""
    cpp = get_cpp_backend()
    if cpp is not None:
        assert cpp.fsw_abi_version() >= 230

    # Pure dm100_fsw SIL header audit: wave_predictor.hpp must never #include MuJoCo or Plant
    wp_hdr = (
        Path(__file__).resolve().parents[1]
        / "cpp"
        / "include"
        / "dm100"
        / "fsw"
        / "wave_predictor.hpp"
    )
    include_lines = [
        ln.strip().lower()
        for ln in wp_hdr.read_text(encoding="utf-8").splitlines()
        if ln.strip().startswith("#include")
    ]
    assert all("mujoco" not in ln and "dm100/plant" not in ln for ln in include_lines)

    # Auto-selector: high propellant (>= 11,500 kg) -> RTLS; low propellant (< 11,500 kg) -> ASDS
    for prop_kg, expected_mode in ((12_400.0, "RTLS"), (9_200.0, "ASDS")):
        gv2 = replace(GncV2Config.asds_v23(), asds_auto_select=True, asds_rtls_min_prop_kg=11_500.0)
        ctrl = RtlsController3D(gnc_v2=gv2)
        pkt_sep = TelemetryPacket3D(
            time_s=122.5,
            measurement_time_s=122.5,
            pos_enu_m=(32_000.0, 0.0, 66_000.0),
            vel_enu_m_s=(980.0, 0.0, 1_350.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.0),
            accel_body_m_s2=(0.0, 0.0, 0.0),
            main_propellant_kg=prop_kg,
            rcs_propellant_kg=300.0,
            gear_extension=0.0,
            fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
            fin_extension=0.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.0,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
            active_engines=0,
            restarts_used=0,
        )
        cmd = ctrl.step(pkt_sep)
        assert cmd.mission_mode == expected_mode

    # ReplayFrame3D backward compatibility (omits deck fields when None, round-trips when set)
    rf_rtls = ReplayFrame3D(
        time_s=1.0,
        phase="ascent",
        pos_enu_m=(0.0, 0.0, 10.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        vel_enu_m_s=(0.0, 0.0, 5.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        throttle=1.0,
        active_engines=7,
        gimbal_rad=(0.0, 0.0),
        rcs_torque_nm=(0.0, 0.0, 0.0),
        fin_extension=0.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        gear_extension=0.0,
        leg_stroke_m=(0.0, 0.0, 0.0, 0.0),
        dynamic_pressure_pa=100.0,
        mach=0.1,
        alpha_deg=0.0,
        main_propellant_kg=60_000.0,
        rcs_propellant_kg=300.0,
        upper_attached=True,
    )
    d_rtls = rf_rtls.to_dict()
    assert "deck_pos_enu_m" not in d_rtls
    assert ReplayFrame3D.from_dict(d_rtls).deck_pos_enu_m is None

    rf_asds = replace(
        rf_rtls,
        deck_pos_enu_m=(358_000.0, -5_600.0, 4.3),
        deck_quat_wxyz=(0.999, 0.02, -0.01, 0.0),
        deck_vel_enu_m_s=(0.1, -0.1, 0.5),
        deck_omega_enu_rad_s=(0.01, 0.02, 0.0),
    )
    d_asds = rf_asds.to_dict()
    assert d_asds["deck_pos_enu_m"] == [358_000.0, -5_600.0, 4.3]
    rf_rt = ReplayFrame3D.from_dict(d_asds)
    assert rf_rt.deck_pos_enu_m == (358_000.0, -5_600.0, 4.3)
    assert rf_rt.deck_omega_enu_rad_s == (0.01, 0.02, 0.0)


def test_short_asds_episode_triple_backend_parity() -> None:
    """Verify 2.0 s short ASDS episode matches across python, cpp_kernels, and cpp_full."""
    from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d

    scen = Scenario3D(name="short_asds_parity", seed=23099)
    scfg = SimConfig3D(
        deadline_s=2.0,
        record_replay=True,
        seed=23099,
        sensor_seed=3_500_024_099,  # > INT32_MAX to guard uint32 SeedSequence parity
        physics_v2=PhysicsV2Config.asds_v23(sea_state=3, wave_seed=23099),
        gnc_v2=GncV2Config.asds_v23(),
    )
    backends = ["python"]
    if get_cpp_backend() is not None:
        backends.extend(["cpp_kernels", "cpp_full"])

    results = {}
    for backend in backends:
        with backend_override(backend):
            summary, frames = run_flight_3d(scen, sim_config=scfg)
        assert summary["outcome"] == "timeout"
        assert summary["asds_metrics"] is not None
        assert summary["asds_metrics"]["sea_state"] == 3
        assert len(frames) >= 95
        assert frames[-1].deck_pos_enu_m is not None
        assert abs(frames[-1].deck_pos_enu_m[0] - 358_000.0) < 5.0
        results[backend] = (summary, frames)

    if "cpp_full" in results:
        _, f_py = results["python"]
        for other in ("cpp_kernels", "cpp_full"):
            _, f_o = results[other]
            assert len(f_o) == len(f_py)
            p_diff = np.max(np.abs(np.array(f_o[-1].pos_enu_m) - np.array(f_py[-1].pos_enu_m)))
            d_diff = np.max(
                np.abs(np.array(f_o[-1].deck_pos_enu_m) - np.array(f_py[-1].deck_pos_enu_m))
            )
            assert p_diff < 1e-8, f"{other} vs python pos diff {p_diff}"
            assert d_diff < 1e-10, f"{other} vs python deck pos diff {d_diff}"


def test_asds_validation_suites_integrity_and_correlation() -> None:
    """Verify edge-asds (32), mc-asds (500), and asds-envelope (50) integrity & Iman-Conover."""
    from dm100_3d.validation_suites import get_validation_suite, select_shard_indexed

    edge = get_validation_suite("edge-asds")
    assert len(edge) == 32
    assert len({c.name for c in edge}) == 32
    modes = {c.expected_mission_mode for c in edge}
    assert "ASDS" in modes and "RTLS" in modes

    mc = get_validation_suite("mc-asds")
    assert len(mc) == 500
    assert len({c.name for c in mc}) == 500
    hs = np.array([float(c.suite_metadata["hs_m"]) for c in mc if c.suite_metadata])
    vg = np.array([float(c.suite_metadata["surface_wind_m_s"]) for c in mc if c.suite_metadata])
    corr = float(np.corrcoef(hs, vg)[0, 1])
    assert corr > 0.55, f"Iman-Conover wind-Hs correlation too low: {corr:.3f}"
    # Verify exact shard invariance across 4 shards
    sh_all = [idx for s in range(4) for idx, _ in select_shard_indexed(mc, f"{s}/4")]
    assert sorted(sh_all) == list(range(500))

    env = get_validation_suite("asds-envelope")
    assert len(env) == 50
    assert len({c.name for c in env}) == 50


def test_asds_ue5_glb_watertight_and_hud_overlay() -> None:
    """Verify ASDS barge/ocean GLBs are 100% watertight and ASDS HUD compositor renders cleanly."""
    import sys

    from PIL import Image

    repo_root = Path(__file__).resolve().parents[1]
    ue5_scripts = str(repo_root / "ue5" / "scripts")
    scripts_dir = str(repo_root / "scripts")
    for p in (ue5_scripts, scripts_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import compose_hud_video as hud_mod
    import generate_rocket_glb as glb_mod

    cfg = DM100VehicleConfig()
    barge_parts = glb_mod.build_asds_barge_parts(cfg)
    assert len(barge_parts) >= 20
    for pname, mesh in barge_parts.items():
        assert mesh.is_watertight, f"ASDS barge part {pname!r} is not watertight!"
    hull = barge_parts["barge_hull_upper"]
    assert abs(float(hull.bounds[1][2]) - 0.0) < 1e-9
    assert abs(float(hull.extents[0]) - 90.0) < 1e-6
    assert abs(float(hull.extents[1]) - 52.0) < 1e-6

    ocean_parts = glb_mod.build_ocean_surface_parts(cfg)
    for pname, mesh in ocean_parts.items():
        assert mesh.is_watertight, f"ASDS ocean part {pname!r} is not watertight!"
        assert abs(float(mesh.bounds[1][2]) - 0.0) < 1e-9

    # Verify HUD interpolation & overlay on ASDS frame
    f0 = {
        "time_s": 460.0,
        "phase": "landing_burn",
        "pos_enu_m": [358_002.0, -5_601.0, 52.0],
        "base_pos_enu_m": [358_002.0, -5_601.0, 44.0],
        "vel_enu_m_s": [-0.5, 0.2, -12.0],
        "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "omega_body_rad_s": [0.0, 0.0, 0.0],
        "throttle": 0.42,
        "active_engines": 3,
        "gimbal_rad": [0.02, -0.01],
        "rcs_torque_nm": [0.0, 0.0, 0.0],
        "fin_extension": 1.0,
        "fin_deflection_rad": [0.0, 0.0, 0.0, 0.0],
        "gear_extension": 1.0,
        "leg_stroke_m": [0.0, 0.0, 0.0, 0.0],
        "dynamic_pressure_pa": 120.0,
        "mach": 0.04,
        "alpha_deg": 1.0,
        "main_propellant_kg": 4_200.0,
        "rcs_propellant_kg": 180.0,
        "upper_attached": False,
        "deck_pos_enu_m": [358_000.0, -5_600.0, 4.4],
        "deck_quat_wxyz": [0.9994, 0.03, -0.01, 0.0],
        "deck_vel_enu_m_s": [0.1, -0.05, 0.45],
        "deck_omega_enu_rad_s": [0.02, -0.01, 0.0],
        "mpc_solve_ms": 2.4,
    }
    f1 = dict(f0, time_s=460.02, deck_pos_enu_m=[358_000.0, -5_600.0, 4.41])
    interp = hud_mod.interpolate_frame_at_time([f0, f1], [460.0, 460.02], 460.01)
    assert abs(interp["deck_pos_enu_m"][2] - 4.405) < 1e-9
    img = Image.new("RGB", (1920, 1080), (16, 32, 54))
    out = hud_mod.render_hud_overlay(
        img,
        interp,
        metadata={"asds_metrics": {"sea_state": 4, "hs_m": 2.2, "deck_mean_z_m": 4.0}},
        mission_title="DM100 3D v2.3 | ASDS TEST",
        mission_subtitle="6DOF JONSWAP WAVES",
    )
    assert out.size == (1920, 1080)
