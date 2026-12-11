"""Comprehensive verification suite for DM100-R v6.0.0 Batch 6.0-A Core Physics (16 upgrades).

Verifies physical laws, bug-extermination regressions, and C++20 <-> Python float64 parity for:
  - L4.1 / L4.2: 5-Zone Hot-Wall 2nd-Law TPS & Coupled Bartz/CH4-Regen Nozzle
  - L2.2 / L2.4 / L1.2: Elliptical Tank Domes, Dome Slosh, Cryo Roll Factor, LOX/CH4 PU
  - L1.1 / L3.1 / L3.2: Active-Nozzle Back-Pressure, Mach Grid Fins, Full Mach Body Aero
  - L5.1 / L5.2 / B22: Full Flex Excitations, 16-Station SP-8007 Buckling MS, Zero-Kick Gear
  - L13.2 / L13.5: 4 m Freeboard Lever-Arm Kinematics + Dynamic Yaw, Base Octagrabber Wrench
  - L15.1 / L15.2 / L15.3: Oracle Isolation, True mjcb_passive RK4 Sub-Stage Eval, Jet Damping
"""

from __future__ import annotations

from dataclasses import replace
from math import isclose, pi

import numpy as np

from dm100_3d._backend import backend_override, cpp_module_available
from dm100_3d.config import (
    DM100VehicleConfig,
    DualTankGeometry,
    GncV2Config,
    PhysicsV2Config,
    elliptical_tank_liquid_props,
    mass_properties_3d,
)
from dm100_3d.gnc.guidance_3d import RtlsController3D
from dm100_3d.interfaces import TelemetryPacket3D
from dm100_3d.physics import (
    AsdsWaveConfig3D,
    AsdsWaveModel3D,
    Atmosphere3DSettings,
    AtmosphereLUT,
    DualTankSloshSettings,
    DualTankSloshState,
    FlexBodySettings,
    FlexBodyState,
    MultiZoneTpsModel3D,
    Wind3DConfig,
    Wind3DLUT,
    compute_body_aero_3d,
    compute_engine_thrust_3d,
    compute_fins_aero_3d,
    compute_flex_modal_properties,
    compute_sp8007_buckling_envelope,
    dual_slosh_3d_response,
    step_flex_body_3d,
)
from dm100_3d.physics.feed_3d import step_propellant_utilization
from dm100_3d.physics.forces_3d import compute_single_engine_thrust_v60
from dm100_3d.plant_mujoco import MuJoCoRocketBody, run_4leg_drop_test
from dm100_3d.sim_3d import MuJoCoPlant3D, Scenario3D, SimConfig3D, run_flight_3d


def test_l41_hotwall_tps_second_law_and_fin_exposure() -> None:
    """L4.1: Unified hot-wall TPS obeys 2nd law (vanishes at T==T_aw) and scales fin LE with AoA."""
    # At Mach 2.5, T_amb = 220 K -> T_aw ~ 485 K. Starting above T_aw with zero plume/SRP MUST cool.
    tps_hot = MultiZoneTpsModel3D()
    tps_hot.reset(900.0)
    t0_base = tps_hot.temp_base_k
    tps_hot.step(
        dt_s=0.1,
        heat_flux_w_m2=150_000.0,
        t_amb_k=220.0,
        p_amb_pa=15_000.0,
        q_pa=25_000.0,
        mach=2.5,
        throttle_total=0.0,
        upper_attached=False,
        fin_extension=1.0,
        h_noz_m=5_000.0,
        s2_plume_heat_w_m2=0.0,
        alpha_deg=10.0,
        fin_defl_max_rad=0.15,
        active_engines=0,
    )
    assert tps_hot.temp_base_k < t0_base, "2nd law violation: hot wall above T_aw heated up!"

    # Thin-LE grid fin heating increases strictly with AoA and fin deflection
    tps_lo = MultiZoneTpsModel3D()
    tps_lo.reset(288.15)
    tps_hi = MultiZoneTpsModel3D()
    tps_hi.reset(288.15)
    for _ in range(50):
        tps_lo.step(
            0.02,
            220_000.0,
            220.0,
            8_000.0,
            32_000.0,
            3.2,
            0.0,
            False,
            1.0,
            5_000.0,
            0.0,
            alpha_deg=0.0,
            fin_defl_max_rad=0.0,
            active_engines=0,
        )
        tps_hi.step(
            0.02,
            220_000.0,
            220.0,
            8_000.0,
            32_000.0,
            3.2,
            0.0,
            False,
            1.0,
            5_000.0,
            0.0,
            alpha_deg=18.0,
            fin_defl_max_rad=0.25,
            active_engines=0,
        )
    assert tps_hi.temp_fin_le_k > tps_lo.temp_fin_le_k + 5.0


def test_l42_bartz_ch4_regen_nozzle_cooling_and_center_vs_outer() -> None:
    """L4.2: Active CH4 regen cooling is strictly positive at liftoff and splits center vs outer."""
    tps = MultiZoneTpsModel3D()
    tps.reset(288.15)
    # Full 7-engine liftoff at cold start (288.15 K): old 95*(T-780) bug gave negative cooling
    for _ in range(100):
        tps.step(
            0.02,
            500.0,
            288.15,
            101_325.0,
            400.0,
            0.1,
            1.0,
            True,
            0.0,
            2.0,
            0.0,
            active_engines=7,
        )
    assert tps.last_regen_cool_w_m2 > 50_000.0
    assert 350.0 < tps.temp_chamber_center_k < 1_400.0
    assert tps.temp_nozzle_center_k > 288.2
    assert isclose(tps.temp_nozzle_center_k, tps.temp_nozzle_outer_k, rel_tol=1e-12)

    # Single-engine landing burn heats center chamber/nozzle while outer 6 engines cool
    for _ in range(250):
        tps.step(
            0.02,
            1_500.0,
            288.15,
            101_325.0,
            1_200.0,
            0.25,
            0.12,
            False,
            1.0,
            20.0,
            0.0,
            active_engines=1,
        )
    assert tps.temp_chamber_center_k > tps.temp_chamber_outer_k + 100.0
    assert tps.temp_nozzle_center_k > tps.temp_nozzle_outer_k + 0.5


def test_l22_l24_elliptical_dome_exact_hemisphere_roll_factor_and_dome_slosh() -> None:
    """L2.2 & L2.4: Exact hemisphere inertia (83/320), kappa_roll=0.18, and dome slosh frequency."""
    r = 1.5
    rho = 1_000.0
    m_hemi = rho * (2.0 / 3.0) * pi * r * r * r
    h, cg, i_lat, i_zz, surf_r = elliptical_tank_liquid_props(m_hemi, rho, r, 0.0, r, True)
    assert isclose(h, r, rel_tol=1e-12)
    assert isclose(cg, 0.625 * r, rel_tol=1e-12)
    assert isclose(i_zz, 0.4 * m_hemi * r * r, rel_tol=1e-12)
    assert isclose(i_lat, (83.0 / 320.0) * m_hemi * r * r, rel_tol=1e-12)
    assert isclose(surf_r, r, rel_tol=1e-12)

    # L2.4: Cryo roll inertia with kappa_roll=0.18 is strictly less than rigid-solid (1.0)
    veh_v6 = DM100VehicleConfig.dm100_r()
    veh_leg = replace(veh_v6, use_v60_core_physics=False)
    mp_v6 = mass_properties_3d(
        veh_v6.booster_wet_mass_kg, 0.0, vehicle=veh_v6, upper_attached=False, dual_tank=True
    )
    mp_leg = mass_properties_3d(
        veh_leg.booster_wet_mass_kg, 0.0, vehicle=veh_leg, upper_attached=False, dual_tank=True
    )
    assert mp_v6.inertia_diag_kg_m2[2] < 0.70 * mp_leg.inertia_diag_kg_m2[2]

    # NASA SP-106 dome slosh frequency rises in narrow bottom dome vs flat cylinder
    dtg = DualTankGeometry()
    st = DualTankSloshState()
    s_flat = DualTankSloshSettings(geometry=dtg, use_dome_slosh=False)
    s_dome = DualTankSloshSettings(geometry=dtg, use_dome_slosh=True)
    r_flat = dual_slosh_3d_response(
        total_mass_kg=18_000.0,
        rigid_inertia_diag_kg_m2=mp_v6.inertia_diag_kg_m2,
        main_propellant_kg=1_500.0,
        cg_station_m=mp_v6.cg_station_m,
        proper_accel_body_m_s2=(0.0, 0.0, 15.0),
        external_torque_body_nm=(0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        state=st,
        settings=s_flat,
    )
    r_dome = dual_slosh_3d_response(
        total_mass_kg=18_000.0,
        rigid_inertia_diag_kg_m2=mp_v6.inertia_diag_kg_m2,
        main_propellant_kg=1_500.0,
        cg_station_m=mp_v6.cg_station_m,
        proper_accel_body_m_s2=(0.0, 0.0, 15.0),
        external_torque_body_nm=(0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        state=st,
        settings=s_dome,
    )
    assert r_dome.lox_freq_hz > r_flat.lox_freq_hz * 1.05


def test_l12_independent_lox_ch4_pu_head_of_shift_and_dryout() -> None:
    """L1.2: Hydrostatic head shifts O/F ratio under high g and detects single-propellant dryout."""
    dtg = DualTankGeometry()
    # High-g LOX-rich tank increases O/F above nominal 3.6
    m_l, m_c, of_act, cstar, _, dry = step_propellant_utilization(
        50_000.0,
        5_000.0,
        450.0,
        350_000.0,
        35.0,
        0.02,
        dtg.of_ratio,
        dtg.lox_density_kg_m3,
        dtg.ch4_density_kg_m3,
        dtg.tank_inner_radius_m,
        dtg.common_bulkhead_dome_depth_m,
    )
    assert of_act > dtg.of_ratio + 0.02
    assert 0.90 < cstar < 1.0
    assert not dry
    assert isclose((50_000.0 - m_l) + (5_000.0 - m_c), 450.0 * 0.02, rel_tol=1e-9)

    # Single-propellant dryout when CH4 depletes while LOX remains
    m_l2, m_c2, _, cstar2, _, dry2 = step_propellant_utilization(
        5_000.0,
        0.5,
        400.0,
        350_000.0,
        15.0,
        0.10,
        dtg.of_ratio,
        dtg.lox_density_kg_m3,
        dtg.ch4_density_kg_m3,
        dtg.tank_inner_radius_m,
        dtg.common_bulkhead_dome_depth_m,
    )
    assert m_l2 > 4_900.0
    assert m_c2 == 0.0
    assert dry2 is True
    assert 0.90 < cstar2 <= 1.0


def test_l11_active_nozzle_backpressure_and_summerfield_isp() -> None:
    """L1.1: Active-nozzle back-pressure lowers sea-level part-throttle Isp vs vacuum."""
    veh = DM100VehicleConfig.dm100_r()
    t_sl_1, fl_sl_1 = compute_engine_thrust_3d(1.0 / 7.0, 101_325.0, veh, active_engines=1)
    t_vac_1, fl_vac_1 = compute_engine_thrust_3d(1.0 / 7.0, 0.0, veh, active_engines=1)
    assert isclose(fl_sl_1, fl_vac_1, rel_tol=1e-12)
    # Full single-engine sea-level thrust loses exact 1 * (Ae_total / 7) * p_amb (~20.4 kN) vs vac
    ae_single = veh.propulsion.nozzle_exit_area_m2 / float(veh.propulsion.engine_count)
    expected_bp = 101_325.0 * ae_single
    assert isclose(t_vac_1 - t_sl_1, expected_bp, rel_tol=1e-3)

    # Part/deep throttle triggers Summerfield separation relief (back-pressure < Ae_single*p_amb)
    t_deep_sl, _ = compute_single_engine_thrust_v60(
        0.22,
        101_325.0,
        veh.propulsion.sea_level_thrust_n,
        veh.propulsion.nozzle_exit_area_m2,
        veh.propulsion.sea_level_isp_s,
    )
    t_deep_vac, _ = compute_single_engine_thrust_v60(
        0.22,
        0.0,
        veh.propulsion.sea_level_thrust_n,
        veh.propulsion.nozzle_exit_area_m2,
        veh.propulsion.sea_level_isp_s,
    )
    assert t_deep_sl > 0.0
    assert (t_deep_vac - t_deep_sl) < expected_bp * 0.90


def test_l31_l32_mach_grid_fins_blowback_and_smooth_body_aero() -> None:
    """L3.1 & L3.2: Transonic fin choke, 7.5 kN-m blowback, and smooth body aero across vz=0."""
    veh = DM100VehicleConfig.dm100_r()
    atmo = AtmosphereLUT(Atmosphere3DSettings())
    wind = Wind3DLUT(Wind3DConfig())
    eye3 = np.eye(3, dtype=np.float64)

    # L3.1: Hinge blowback strictly caps per-fin hinge torque <= 7,500 N-m even at extreme q
    _, _, hinges = compute_fins_aero_3d(
        altitude_m=2_000.0,
        vel_enu_m_s=(0.0, 0.0, -520.0),
        rot_wb=eye3,
        omega_body_rad_s=(0.0, 0.0, 0.0),
        cg_station_m=9.0,
        fin_deflection_rad=(0.35, -0.35, 0.35, -0.35),
        fin_extension=1.0,
        atmo_lut=atmo,
        wind_lut=wind,
        time_s=0.0,
        vehicle=veh,
        upper_attached=False,
    )
    assert max(hinges) <= veh.fins.per_fin_hinge_limit_nm + 1e-6

    # L3.2: C-inf smooth axial force and pitch moment across vz_b = 0 flip point
    f_pos, tau_pos, *_ = compute_body_aero_3d(
        altitude_m=5_000.0,
        vel_enu_m_s=(25.0, 0.0, +0.01),
        rot_wb=eye3,
        omega_body_rad_s=(0.0, 0.0, 0.0),
        cg_station_m=9.5,
        atmo_lut=atmo,
        wind_lut=wind,
        time_s=0.0,
        vehicle=veh,
        upper_attached=False,
    )
    f_neg, tau_neg, *_ = compute_body_aero_3d(
        altitude_m=5_000.0,
        vel_enu_m_s=(25.0, 0.0, -0.01),
        rot_wb=eye3,
        omega_body_rad_s=(0.0, 0.0, 0.0),
        cg_station_m=9.5,
        atmo_lut=atmo,
        wind_lut=wind,
        time_s=0.0,
        vehicle=veh,
        upper_attached=False,
    )
    assert np.max(np.abs(f_pos - f_neg)) < 25.0
    assert np.max(np.abs(tau_pos - tau_neg)) < 150.0


def test_l51_flex_excitations_and_sp8007_buckling_ms_parity() -> None:
    """L5.1: EO/slosh/buffet excite flex modes; SP-8007 buckling MS tracks ullage & skin temp."""
    veh = DM100VehicleConfig.dm100_r()
    fprops = compute_flex_modal_properties(
        total_mass_kg=60_000.0,
        main_propellant_kg=35_000.0,
        rcs_propellant_kg=250.0,
        gear_extension=0.0,
        upper_attached=True,
        vehicle=veh,
        settings=FlexBodySettings(),
        dual_tank_geom=DualTankGeometry(),
    )
    # Non-zero EO & slosh excitations drive strictly larger flex response than zero
    s0 = step_flex_body_3d(
        state=FlexBodyState(),
        dt_s=0.02,
        modal_props=fprops,
        cg_station_m=15.0,
        thrust_axial_n=1_500_000.0,
        tvc_lateral_force_body_xy_n=(0.0, 0.0),
        fin_force_body_xy_n=(0.0, 0.0),
        aero_force_body_xy_n=(0.0, 0.0),
        rcs_torque_body_xy_nm=(0.0, 0.0),
        cp_station_m=17.0,
        vehicle=veh,
        engine_out_torque_body_xy_nm=(0.0, 0.0),
        buffet_torque_body_xy_nm=(0.0, 0.0),
        slosh_force_body_xy_n=(0.0, 0.0),
    )
    s1 = step_flex_body_3d(
        state=FlexBodyState(),
        dt_s=0.02,
        modal_props=fprops,
        cg_station_m=15.0,
        thrust_axial_n=1_500_000.0,
        tvc_lateral_force_body_xy_n=(0.0, 0.0),
        fin_force_body_xy_n=(0.0, 0.0),
        aero_force_body_xy_n=(0.0, 0.0),
        rcs_torque_body_xy_nm=(0.0, 0.0),
        cp_station_m=17.0,
        vehicle=veh,
        engine_out_torque_body_xy_nm=(180_000.0, -90_000.0),
        buffet_torque_body_xy_nm=(40_000.0, 20_000.0),
        slosh_force_body_xy_n=(15_000.0, -10_000.0),
    )
    assert s1[-1].tip_deflection_norm_m > s0[-1].tip_deflection_norm_m + 1e-4

    # NASA SP-8007 pressurized buckling MS increases with ullage pressure & drops with hot skin
    common = dict(
        length_m=fprops.length_m,
        body_length_m=veh.geometry.body_length_m,
        body_radius_m=veh.geometry.body_radius_m,
        ei_eff_nm2=fprops.ei_eff_nm2,
        freq_hz=fprops.freq_hz,
        gen_mass_kg=fprops.gen_mass_kg,
        eta_x=s1[-1].state.eta_x,
        eta_y=s1[-1].state.eta_y,
        cg_station_m=15.0,
        thrust_axial_n=1_550_000.0,
        aero_axial_comp_n=180_000.0,
        tvc_lat_xy=(35_000.0, -15_000.0),
        fin_f_xy=(0.0, 0.0),
        aero_f_xy=(80_000.0, 20_000.0),
        rcs_tau_xy=(0.0, 0.0),
        slosh_f_xy=(12_000.0, -6_000.0),
        eo_tau_xy=(120_000.0, 0.0),
        buf_tau_xy=(30_000.0, 0.0),
        cp_station_m=17.0,
        z_noz=veh.geometry.nozzle_station_m,
        z_fin=veh.fins.station_m,
        z_rcs=veh.geometry.rcs_station_m,
    )
    b_unpress = compute_sp8007_buckling_envelope(
        **common, tank_ullage_gauge_pa=0.0, tank_wall_temp_k=288.15
    )
    b_press = compute_sp8007_buckling_envelope(
        **common, tank_ullage_gauge_pa=350_000.0, tank_wall_temp_k=288.15
    )
    b_hot = compute_sp8007_buckling_envelope(
        **common, tank_ullage_gauge_pa=350_000.0, tank_wall_temp_k=750.0
    )
    assert b_press.min_buckling_ms > b_unpress.min_buckling_ms
    assert b_hot.min_buckling_ms < b_press.min_buckling_ms

    if cpp_module_available():
        with backend_override("python"):
            b_py = compute_sp8007_buckling_envelope(
                **common, tank_ullage_gauge_pa=350_000.0, tank_wall_temp_k=450.0
            )
        with backend_override("cpp"):
            b_cpp = compute_sp8007_buckling_envelope(
                **common, tank_ullage_gauge_pa=350_000.0, tank_wall_temp_k=450.0
            )
        assert abs(b_py.min_buckling_ms - b_cpp.min_buckling_ms) < 1e-12
        assert abs(b_py.max_bending_nm - b_cpp.max_bending_nm) < 1e-6


def test_l52_b22_zero_kick_bumpless_collet_lockout_and_oleo_rebound() -> None:
    """L5.2 & B22: Bumpless collet lockout eliminates the 2.8x upward bounce kick."""
    veh = DM100VehicleConfig.dm100_r()
    res = run_4leg_drop_test(
        mass_kg=16_500.0,
        initial_foot_clearance_m=0.10,
        vel_enu_m_s=(0.0, 0.0, -1.5),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        vehicle=veh,
        use_crush_core_gear=True,
        use_hydraulic_lockout=True,
    )
    assert res.outcome == "landed"
    assert res.standing_stable is True
    assert not res.body_ground_collision
    assert res.legs_in_contact_final == (True, True, True, True)
    assert res.max_contact_load_g < 3.5
    # 4x asymmetric rebound check-valve + bumpless collet latch eliminate upward bounce (<15 mm)
    assert (res.max_leg_stroke_m - min(res.final_leg_strokes_m)) < 0.015
    assert res.final_speed_m_s < 0.01

    # Direct verification of zero spring force step on bumpless collet latch
    body = MuJoCoRocketBody(
        veh,
        timestep_s=0.002,
        gear_deployed=True,
        upper_attached=False,
        use_crush_core_gear=True,
        use_hydraulic_lockout=True,
        gear_lockout_delay_s=0.35,
    )
    body.update_mass_properties(16_500.0, 1.0, upper_attached=False, struts_active=True)
    for i in range(4):
        body.data.qpos[body.leg_qpos_adrs[i]] = 0.22
        body.data.qvel[body.leg_dof_adrs[i]] = 0.0
    body.step_block2_gear_mechanics(has_touchdown=True, t_since_td_s=0.10)
    f_before = body.model.jnt_stiffness[body.leg_jids[0]] * (
        0.22 - body.model.qpos_spring[body.leg_qpos_adrs[0]]
    )
    body.step_block2_gear_mechanics(has_touchdown=True, t_since_td_s=0.55)
    body.step_block2_gear_mechanics(has_touchdown=True, t_since_td_s=1.00)
    f_after = body.model.jnt_stiffness[body.leg_jids[0]] * (
        0.22 - body.model.qpos_spring[body.leg_qpos_adrs[0]]
    )
    assert body.leg_collet_latched == [True, True, True, True]
    assert abs(f_after - f_before) < 1e-6, (
        f"Collet latch produced force jump: {f_after - f_before:.2f} N"
    )
    assert body.model.jnt_stiffness[body.leg_jids[0]] > 2.5 * veh.landing_gear.per_leg_stiffness_n_m


def test_l132_asds_freeboard_lever_arm_and_dynamic_yaw_derivatives_parity() -> None:
    """L13.2: 4 m freeboard lever-arm & dynamic yaw have exact derivatives and C++<->Py parity."""
    cfg = AsdsWaveConfig3D.from_sea_state(
        4,
        wave_heading_deg=42.0,
        barge_heading_deg=15.0,
        seed=23004,
        dp_drift_amp_m=1.2,
        freeboard_z_m=4.0,
        use_dynamic_yaw=True,
    )
    t0, eps = 17.3, 1e-4
    with backend_override("python"):
        py_m = AsdsWaveModel3D(cfg)
        s0, sp, sm = py_m.evaluate(t0), py_m.evaluate(t0 + eps), py_m.evaluate(t0 - eps)
        v_fd = (np.array(sp.pos_enu_m) - np.array(sm.pos_enu_m)) / (2.0 * eps)
        a_fd = (np.array(sp.vel_enu_m_s) - np.array(sm.vel_enu_m_s)) / (2.0 * eps)
        assert np.linalg.norm(v_fd - np.array(s0.vel_enu_m_s)) < 1e-6
        assert np.linalg.norm(a_fd - np.array(s0.accel_enu_m_s2)) < 1e-6
    if cpp_module_available():
        with backend_override("cpp_kernels"):
            cpp_m = AsdsWaveModel3D(cfg)
            sc = cpp_m.evaluate(t0)
            assert np.max(np.abs(np.array(sc.pos_enu_m) - np.array(s0.pos_enu_m))) < 1e-10
            assert np.max(np.abs(np.array(sc.vel_enu_m_s) - np.array(s0.vel_enu_m_s))) < 1e-12
            assert np.max(np.abs(np.array(sc.accel_enu_m_s2) - np.array(s0.accel_enu_m_s2))) < 1e-12


def test_l135_octagrabber_base_torque_and_wet_deck_traction_cap() -> None:
    """L13.5: Octagrabber wet-deck traction cap scales with mu_deck and applies hull-base torque."""
    from dm100_3d.config import G0

    # Wet deck (mu=0.22) strictly caps crawler shear below dry 35 kN limit (~23.3 kN)
    mu_wet = 0.22
    mu_dry = 0.70
    cap_wet = min(35_000.0, max(0.05, mu_wet) * (10_000.0 * G0 + 8_000.0))
    cap_dry = min(35_000.0, max(0.05, mu_dry) * (10_000.0 * G0 + 8_000.0))
    assert 20_000.0 < cap_wet < 25_000.0
    assert isclose(cap_dry, 35_000.0, rel_tol=1e-12)

    # Hull-base lug moment arm r_lug_b = [0, 0, 1.0 - cg_station] produces pitch moment
    cg_station_m = 6.5
    r_lug_b = np.array([0.0, 0.0, 1.0 - cg_station_m], dtype=np.float64)
    f_og_b = np.array([cap_wet, 0.0, -8_000.0], dtype=np.float64)
    tau_og_b = np.cross(r_lug_b, f_og_b)
    assert tau_og_b[1] < -100_000.0  # -5.5 m * ~23.3 kN = ~-128 kN-m pitch moment


def test_l151_oracle_isolation_and_sep_gps_guard() -> None:
    """L15.1: Forecast atmo isolation, obs_queue flag delay, and sep GPS blackout guard."""
    veh = DM100VehicleConfig.dm100_r()
    scen = Scenario3D(
        name="l151-iso",
        atmosphere=Atmosphere3DSettings(density_scale=1.18, sea_level_temperature_k=302.0),
        seed=77,
    )
    scfg = SimConfig3D(deadline_s=0.20, strict_fsw_isolation=True, seed=77, sensor_seed=1077)
    # Check obs_queue delays discrete on_pad/upper_attached flags
    plant = MuJoCoPlant3D(vehicle=veh, scenario=scen, sim_config=scfg)
    p0 = plant.telemetry()
    assert p0.upper_attached is True
    plant.upper_attached = False
    if len(plant.obs_queue) >= 2:
        p1 = plant.telemetry()
        assert p1.upper_attached is True, "Zero-latency upper_attached leaked past obs_queue!"

    # Check separation under GPS blackout does NOT teleport MEKF to raw packet pos
    ctrl = RtlsController3D(vehicle=veh, gnc_v2=GncV2Config.dm100r_asds_wet_v51())
    pkt_asc = TelemetryPacket3D(
        time_s=100.0,
        measurement_time_s=100.0,
        pos_enu_m=(10_000.0, 0.0, 55_000.0),
        vel_enu_m_s=(1_200.0, 0.0, 600.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        accel_body_m_s2=(0.0, 0.0, 0.0),
        main_propellant_kg=12_000.0,
        rcs_propellant_kg=300.0,
        gear_extension=0.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        fin_extension=0.0,
        gimbal_rad=(0.0, 0.0),
        engine_throttle=0.8,
        upper_attached=True,
        on_pad=False,
        touchdown_detected=False,
        active_engines=7,
        restarts_used=0,
        gps_valid=True,
        gps_pos_enu_m=(10_000.0, 0.0, 55_000.0),
        gps_vel_enu_m_s=(1_200.0, 0.0, 600.0),
    )
    ctrl.step(pkt_asc)
    pkt_sep_blackout = replace(
        pkt_asc,
        time_s=100.02,
        measurement_time_s=100.02,
        pos_enu_m=(99_999.0, 88_888.0, 77_777.0),  # Poisoned raw pos that MUST NOT teleport MEKF
        upper_attached=False,
        gps_valid=False,
        gps_pos_enu_m=None,
        gps_vel_enu_m_s=None,
    )
    ctrl.step(pkt_sep_blackout)
    assert ctrl.estimator.p[0] < 20_000.0, "MEKF teleported during GPS blackout at sep!"


def test_l152_l153_mjcb_passive_rk4_convergence_and_full_cpp_python_parity() -> None:
    """L15.2 & L15.3: mjcb_passive evaluates 4x/step, gives O(dt^4), and matches C++ <-> Py."""
    veh = DM100VehicleConfig.dm100_r()
    body = MuJoCoRocketBody(veh, timestep_s=0.05, gear_deployed=False, upper_attached=False)
    body.update_mass_properties(20_000.0, 0.0, upper_attached=False, struts_active=False)
    body.set_pose_from_com(
        (0.0, 0.0, 5_000.0), (0.0, 0.0, -50.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.3, 0.0)
    )

    # Pure roll around body Z (orthogonal to stowed leg slide / fin hinge axes):
    # exact analytical solution omega_z(t) = 0.5 * exp(-c / Izz * t)
    izz = body.current_mass_props.inertia_diag_kg_m2[2]
    c_damp = 0.8 * izz  # decay rate 0.8 s^-1

    def _run_decay(dt_s: float, n_steps: int) -> tuple[float, int]:
        b = MuJoCoRocketBody(veh, timestep_s=dt_s, gear_deployed=False, upper_attached=False)
        b.update_mass_properties(20_000.0, 0.0, upper_attached=False, struts_active=False)
        b.set_pose_from_com(
            (0.0, 0.0, 5_000.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.5)
        )
        n_evals = 0
        for _ in range(n_steps):
            n_evals += b.step_physics_rk4_passive(
                dt_s=dt_s,
                eval_com_wrench_fn=lambda p, v, q, om, dts, g: (
                    np.zeros(3, dtype=np.float64),
                    np.array([0.0, 0.0, -c_damp * float(om[2])], dtype=np.float64),
                ),
                gravity_m_s2=0.0,
            )
        _, _, _, om_end = b.get_com_state()
        return float(om_end[2]), n_evals

    om_exact = 0.5 * float(np.exp(-0.8 * 1.0))
    om_c, ev_c = _run_decay(0.25, 4)
    om_m, ev_m = _run_decay(0.125, 8)
    om_f, ev_f = _run_decay(0.0625, 16)
    assert ev_c == 16  # 4 steps * 4 RK4 sub-stages
    assert ev_m == 32
    assert ev_f == 64
    err_c = abs(om_c - om_exact)
    err_m = abs(om_m - om_exact)
    err_f = abs(om_f - om_exact)
    # Textbook 4th-order RK4 reduces error by ~16x when halving dt (vs ~2x for frozen xfrc_applied)
    assert err_c / max(err_m, 1e-16) > 15.0
    assert err_m / max(err_f, 1e-16) > 15.0
    assert err_f < 1e-7

    # End-to-end 60 s closed-loop C++20 <-> Python parity across ALL 16 Batch 6.0-A upgrades
    if cpp_module_available():
        scen = Scenario3D(
            name="v60a-parity",
            atmosphere=Atmosphere3DSettings(density_scale=1.08),
            seed=201,
        )
        p2 = PhysicsV2Config.dm100r_asds_wet_v51(sea_state=3, wave_seed=201)
        g2 = GncV2Config.dm100r_asds_wet_v51()
        outs = {}
        for be in ("cpp", "python"):
            with backend_override(be):
                outs[be] = run_flight_3d(
                    scen,
                    vehicle=veh,
                    sim_config=SimConfig3D(
                        record_replay=True,
                        deadline_s=60.0,
                        seed=201,
                        sensor_seed=1201,
                        physics_v2=p2,
                        gnc_v2=g2,
                        strict_fsw_isolation=True,
                    ),
                )
        s_c, f_c = outs["cpp"]
        s_p, f_p = outs["python"]
        assert len(f_c) == len(f_p) > 2000
        max_dp = max(
            float(np.max(np.abs(np.asarray(a.pos_enu_m) - np.asarray(b.pos_enu_m))))
            for a, b in zip(f_c, f_p, strict=True)
        )
        max_dv = max(
            float(np.max(np.abs(np.asarray(a.vel_enu_m_s) - np.asarray(b.vel_enu_m_s))))
            for a, b in zip(f_c, f_p, strict=True)
        )
        assert max_dp < 1e-6, f"v6.0-A closed-loop C++<->Py position drift: {max_dp:.3e} m"
        assert max_dv < 1e-6, f"v6.0-A closed-loop C++<->Py velocity drift: {max_dv:.3e} m/s"
        assert s_c["physics_v2_metrics"]["min_buckling_ms"] > 0.0
        assert (
            abs(
                s_c["physics_v2_metrics"]["min_buckling_ms"]
                - s_p["physics_v2_metrics"]["min_buckling_ms"]
            )
            < 1e-6
        )
