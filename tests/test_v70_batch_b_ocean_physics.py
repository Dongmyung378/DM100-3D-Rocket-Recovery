"""Milestone v7.0 Batch 7.0-B verification suite (15 upgrades).

Covers:
  - L13.1: 2D directional JONSWAP (64x16) + 16-comp bimodal swell + finite-depth TMA + 2nd Stokes.
  - L13.2: 6DOF free-floating Marmac-304 Cummins radiation barge + two-way impact/plume coupling.
  - L13.3: Wind/current/Newman drift + passive Kalman wave filter + 4x300 kW azimuth thruster DP
           + single-thruster fault mode.
  - L13.4: Stribeck wet-deck friction + hot-plume drying + live wave-elevation GE + 4-leg overhang.
  - B15:   Asymmetric supersonic ground vortex (h < 15 m) + strictly causal FSW feedforward.
  - L1.4:  NASA SP-8055 2-DOF Rubin coupled POGO (13->28 Hz mass sweep) + He suppressor.
  - L2.3:  2nd lateral slosh mode (xi_2=5.33144) + 3D Coriolis swirl + Miles discrete ring baffles.
  - L3.3:  Asymmetric AoA / 3-vs-1 engine SRP trim moment + LPM<->SPM bifurcation hysteresis.
  - L3.4:  4-individual landing-leg deployment aero dispersion + plume entrainment.
  - L4.3-L4.5: 2-node Al-Li 2195 inner wall (<= 440 K) + cork pyrolysis + 15-45 km base plume +
               crosswind/wet-ASDS evap cooling + Stage-2 cylindrical sidewall impingement.
  - L5.3-L5.4: A-frame inclined leg scrub & strut binding (< 1.0) + online Miner's rule fatigue
               + 1st elastic torsional mode (14-22 Hz).
"""

from __future__ import annotations

from math import isclose, radians, tan

import numpy as np
import pytest

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def _require_cpp() -> object:
    cpp = get_cpp_backend()
    if cpp is None or not hasattr(cpp, "BargeCummins6DofCpp"):
        pytest.skip("C++20 backend with v7.0 Batch 7.0-B bindings required")
    return cpp


@pytest.mark.req("REQ-OCN-001")
def test_l13_1_ocean_v2_tma_bimodal_swell_and_stokes2() -> None:
    cpp = _require_cpp()

    # Finite-depth dispersion & Kitaigorodskii TMA factor
    omega = 2.0 * np.pi / 10.0
    k_deep = cpp.asds_solve_dispersion_k(omega, 2_000.0)
    k_shallow = cpp.asds_solve_dispersion_k(omega, 15.0)
    assert k_shallow > k_deep * 1.15
    assert cpp.asds_tma_depth_factor(omega, 15.0) < 0.70
    assert isclose(cpp.asds_tma_depth_factor(omega, 500.0), 1.0, abs_tol=1e-9)

    # Legacy 24-comp vs v7.0 80-comp (64 directional wind-sea + 16 swell)
    w_leg = cpp.AsdsWaveModelCpp(
        True, 3, 1.25, 8.0, 3.3, 35.0, 0.0, (315_000.0, -5_600.0), 4.0, 45.0, 26.0, 1.75, 70131, 1.0
    )
    assert w_leg.n_comp == 24

    w_v70 = cpp.AsdsWaveModelCpp(
        True,
        4,
        2.20,
        8.5,
        3.3,
        35.0,
        0.0,
        (315_000.0, -5_600.0),
        4.0,
        45.0,
        26.0,
        1.75,
        70131,
        1.0,
        24.0,
        0.0,
        65.0,
        4.0,
        True,
        True,
        0.75,
        14.5,
        -50.0,
        45.0,
        True,
    )
    assert w_v70.n_comp == 80

    # Non-repeating irregular surface + positive 2nd-order Stokes crest skewness
    ts = np.linspace(0.0, 1_200.0, 4_801)
    etas = np.array([w_v70.wave_elevation_at(315_000.0, -5_600.0, float(t)) for t in ts])
    hs_emp = 4.0 * float(np.std(etas))
    assert hs_emp > 1.4
    skew = float(np.mean((etas - np.mean(etas)) ** 3) / (np.std(etas) ** 3 + 1e-12))
    assert skew > 0.02

    # Moving-barge horizontal wave phase coupling
    d0 = w_v70.evaluate_at_offset_tuple(125.0, 0.0, 0.0)
    d1 = w_v70.evaluate_at_offset_tuple(125.0, 35.0, -18.0)
    assert abs(d0[2] - d1[2]) > 0.05


@pytest.mark.req("REQ-OCN-001")
def test_l13_2_l13_3_barge_cummins_6dof_two_way_impact_and_dp_thruster_fault() -> None:
    cpp = _require_cpp()

    wave = cpp.AsdsWaveModelCpp(
        True,
        4,
        2.0,
        8.5,
        3.3,
        30.0,
        0.0,
        (315_000.0, -5_600.0),
        4.0,
        45.0,
        26.0,
        1.75,
        70132,
        1.0,
        22.0,
        0.0,
        65.0,
        4.0,
        True,
        True,
        0.45,
        14.0,
        -55.0,
        250.0,
        True,
    )

    # 1. Two-way rocket touchdown impact causes measurable heave dip & off-center heel
    b_nom = cpp.BargeCummins6DofCpp()
    b_nom.init_from_wave(wave, (0.45, -0.20), -1, True)
    b_imp = cpp.BargeCummins6DofCpp()
    b_imp.init_from_wave(wave, (0.45, -0.20), -1, True)

    dt = 0.02
    for k in range(300):
        t = k * dt
        b_nom.step_tuple(t, dt, wave, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, -4.0, 0.0))
        if 100 <= k < 160:
            # 650 kN downward impact at (18 m, 12 m) off-center -> torque r x F
            f_imp = (0.0, 0.0, -650_000.0)
            tau_imp = (12.0 * (-650_000.0), -18.0 * (-650_000.0), 0.0)
        else:
            f_imp = (0.0, 0.0, 0.0)
            tau_imp = (0.0, 0.0, 0.0)
        b_imp.step_tuple(t, dt, wave, f_imp, tau_imp, (10.0, -4.0, 0.0))

    d_imp = b_imp.diag_dict()
    assert d_imp["peak_impact_heave_dip_m"] > 0.005
    assert d_imp["peak_impact_heel_deg"] > 0.015
    assert d_imp["newman_wave_drift_n"] > 10_000.0

    # 2. DP station-keeping (4 healthy vs 1 failed thruster vs DP disabled)
    b_dp4 = cpp.BargeCummins6DofCpp()
    b_dp4.init_from_wave(wave, (0.60, -0.35), -1, True)
    b_dp3 = cpp.BargeCummins6DofCpp()
    b_dp3.init_from_wave(wave, (0.60, -0.35), 2, True)
    b_nodp = cpp.BargeCummins6DofCpp()
    b_nodp.init_from_wave(wave, (0.60, -0.35), -1, False)

    for k in range(3_000):  # 60 s ocean station-keeping
        t = k * dt
        w_env = (12.0, -5.0, 0.0)
        b_dp4.step_tuple(t, dt, wave, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), w_env)
        b_dp3.step_tuple(t, dt, wave, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), w_env)
        b_nodp.step_tuple(t, dt, wave, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), w_env)

    diag4 = b_dp4.diag_dict()
    diag3 = b_dp3.diag_dict()
    diag0 = b_nodp.diag_dict()
    assert diag4["dp_drift_m"] < 5.0
    assert diag3["dp_drift_m"] < 6.0
    assert diag0["dp_drift_m"] > diag4["dp_drift_m"] + 3.0
    assert diag3["thruster_force_n"][2] == 0.0
    assert diag4["dp_power_kw"] > 10.0
    assert diag3["dp_power_kw"] > diag4["dp_power_kw"]


def test_l13_4_stribeck_wet_deck_friction_and_plume_drying() -> None:
    cpp = _require_cpp()

    mu_0 = cpp.compute_stribeck_deck_friction_cpp(0.0, 0.40, 0.24, 0.18, 0.0)
    mu_mid = cpp.compute_stribeck_deck_friction_cpp(0.18, 0.40, 0.24, 0.18, 0.0)
    mu_fast = cpp.compute_stribeck_deck_friction_cpp(1.20, 0.40, 0.24, 0.18, 0.0)
    mu_dry = cpp.compute_stribeck_deck_friction_cpp(0.18, 0.40, 0.24, 0.18, 1.0)
    assert isclose(mu_0, 0.40, abs_tol=1e-9)
    assert mu_0 > mu_mid > mu_fast >= 0.239
    assert mu_dry > mu_mid + 0.05


@pytest.mark.req("REQ-GNC-005")
def test_b15_ground_vortex_disturbance_and_causal_fsw_ff() -> None:
    cpp = _require_cpp()

    rot_id = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    f_hi, _, q_hi, int_hi = cpp.compute_ground_vortex_3d_cpp(
        20.0, 220_000.0, (12.0, -4.0, -3.0), rot_id, 8.2, -0.2, 420.0, False
    )
    assert int_hi == 0.0 and q_hi == 0.0 and sum(abs(x) for x in f_hi) == 0.0

    f_lo, tau_lo, q_lo, int_lo = cpp.compute_ground_vortex_3d_cpp(
        4.0, 220_000.0, (12.0, -4.0, -3.0), rot_id, 8.2, -0.2, 420.0, False
    )
    assert int_lo > 0.15
    assert np.hypot(f_lo[0], f_lo[1]) > 500.0
    assert f_lo[2] < 0.0  # suckdown
    assert np.hypot(tau_lo[0], tau_lo[1]) > 1_000.0
    assert q_lo > 2_000.0

    f_ff = cpp.ground_vortex_nominal_comp_enu_cpp(4.0, 220_000.0, (12.0, -4.0, -3.0))
    # Mean FSW feedforward aligns with lateral vortex direction and suckdown sign
    assert f_ff[0] * f_lo[0] > 0.0
    assert f_ff[1] * f_lo[1] > 0.0
    assert f_ff[2] < 0.0


@pytest.mark.req("REQ-THM-003")
def test_l1_4_rubin_2dof_pogo_mass_sweep_and_he_suppressor() -> None:
    cpp = _require_cpp()

    p_acc = cpp.PogoOscillatorCpp()
    p_acc.reset(17.5, 0.045, 0.06, True, True)
    p_bare = cpp.PogoOscillatorCpp()
    p_bare.reset(17.5, 0.045, 0.06, True, False)

    dt = 0.005
    # Check structural frequency sweep across burnout mass (100 t -> 20 t)
    p_acc.step_tuple(dt, 1_550_000.0, 100_000.0, 1.0, 0.0)
    f_heavy = p_acc.last_struct_freq_hz
    # Drive near bare 19.5 Hz resonance (mass ~ 55 t -> f_str sweeps through 19.5 Hz)
    for k in range(1, 1_000):
        t = k * dt
        mass = max(20_000.0, 62_000.0 - 42.0 * k)
        thr = 0.94 + 0.06 * np.sin(2.0 * np.pi * 19.5 * t)
        p_acc.step_tuple(dt, 1_550_000.0 * thr, mass, thr, t)
        p_bare.step_tuple(dt, 1_550_000.0 * thr, mass, thr, t)
    f_light = p_acc.last_struct_freq_hz

    assert isclose(f_heavy, 13.0, abs_tol=0.2)
    assert f_light > 25.0
    _, _, _, peak_acc = p_acc.step_tuple(dt, 1_550_000.0, 20_000.0, 1.0, 5.0)
    _, _, _, peak_bare = p_bare.step_tuple(dt, 1_550_000.0, 20_000.0, 1.0, 5.0)
    assert peak_acc < 0.15
    assert peak_acc < peak_bare


def test_l2_3_dual_slosh_mode2_coriolis_swirl_and_miles_baffles() -> None:
    cpp = _require_cpp()

    # Miles discrete ring-baffle proximity modulation
    f_at_baffle = cpp.miles_discrete_baffle_factor_cpp(3.00)
    f_mid_gap = cpp.miles_discrete_baffle_factor_cpp(2.175)
    assert f_at_baffle > 1.35
    assert f_mid_gap < 0.95

    p = cpp.DualSloshParams()
    p.tank_inner_radius_m = 1.50
    p.lox_mass_fraction = 0.7826
    p.lox_density_kg_m3 = 1141.0
    p.ch4_density_kg_m3 = 422.0
    p.lox_bottom_m = 9.20
    p.ch4_bottom_m = 2.60
    p.ring_baffle_zeta0 = 0.08
    p.ring_baffle_kb = 0.08
    p.ring_baffle_eps_rad = 1e-3
    p.damping_scale = 1.0
    p.surface_tension_lox_n_m = 0.0132
    p.surface_tension_ch4_n_m = 0.014
    p.viscous_decay_rate_s_inv = 0.05
    p.zero_g_wall_drag_s_inv = 0.25
    p.wall_confinement_angle_rad = 0.75
    p.wall_confinement_radius_frac = 0.85
    p.wall_stiffness_s_inv2 = 60.0
    p.wall_damping_s_inv = 6.0
    p.wall_ramp_width_m = 0.12
    p.maximum_mode_force_n = 250_000.0
    p.min_pendulum_length_m = 0.25
    p.max_pendulum_length_m = 2.50
    p.dome_depth_m = 1.061

    lox_st = (0.18, -0.05, 0.20, 0.35)
    ch4_st = (-0.12, 0.09, -0.15, 0.25)
    p.use_v70_slosh_v2 = False
    out_leg = cpp.dual_slosh_3d_response(
        35_000.0,
        (1.2e6, 1.2e6, 4.5e4),
        20_000.0,
        9.5,
        (0.5, -0.3, 18.0),
        (0.0, 0.0, 0.0),
        (0.01, -0.01, 0.45),
        lox_st,
        ch4_st,
        p,
    )
    p.use_v70_slosh_v2 = True
    out_v70 = cpp.dual_slosh_3d_response(
        35_000.0,
        (1.2e6, 1.2e6, 4.5e4),
        20_000.0,
        9.5,
        (0.5, -0.3, 18.0),
        (0.0, 0.0, 0.0),
        (0.01, -0.01, 0.45),
        lox_st,
        ch4_st,
        p,
    )
    assert out_leg[0][2] == 0.0
    assert abs(out_v70[0][2]) > 5.0  # rotary Coriolis swirl roll torque

    # 2nd slosh mode frequency is ~1.7x 1st mode
    tau_m2, fxy_m2, f_m2 = cpp.step_slosh_mode2_v70_cpp(
        0.01, 20_000.0, 9.5, (1.2, -0.8, 18.0), 0.3, p, 40
    )
    assert f_m2 > out_v70[5] * 1.45
    assert np.hypot(fxy_m2[0], fxy_m2[1]) > 50.0
    assert np.hypot(tau_m2[0], tau_m2[1]) > 50.0


def test_l3_3_l3_4_asym_srp_hysteresis_and_4leg_deploy_aero() -> None:
    cpp = _require_cpp()

    # L3.3: LPM <-> SPM hysteresis at Ct ~ 2.3 (inside [1.9, 2.8] hysteresis band)
    s_ref = np.pi * (1.55**2)
    q_pa = 12_000.0
    thrust_hyst = 2.30 * q_pa * s_ref
    ct1, dm3, tau_asym, spm_from_lpm = cpp.eval_srp_asym_v70_cpp(
        2.4, -450.0, thrust_hyst, q_pa, 1.55, 0.01, (35.0, -20.0), 3, False
    )
    _, _, _, spm_from_spm = cpp.eval_srp_asym_v70_cpp(
        2.4, -450.0, thrust_hyst, q_pa, 1.55, 0.01, (35.0, -20.0), 3, True
    )
    _, dm1, _, _ = cpp.eval_srp_asym_v70_cpp(
        2.4, -450.0, thrust_hyst, q_pa, 1.55, 0.01, (35.0, -20.0), 1, False
    )
    assert isclose(ct1, 2.30, rel_tol=1e-3)
    assert spm_from_lpm is False and spm_from_spm is True  # true hysteresis
    assert dm3 < dm1  # 3-engine ring shields more drag than 1 center engine
    assert np.hypot(tau_asym[0], tau_asym[1]) > 300.0

    # L3.4: Asymmetric 4-leg deployment & plume entrainment
    rot_id = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    _, tau_sym, d_idle = cpp.compute_4leg_aero_v70_cpp(
        (4.0, -2.0, -45.0), rot_id, 1.225, 0.75, 8.2, False, (1.0, 1.0, 1.0, 1.0), 0.0
    )
    _, _, d_sym_thr = cpp.compute_4leg_aero_v70_cpp(
        (4.0, -2.0, -45.0), rot_id, 1.225, 0.75, 8.2, False, (1.0, 1.0, 1.0, 1.0), 0.25
    )
    _, tau_asym_l, _ = cpp.compute_4leg_aero_v70_cpp(
        (4.0, -2.0, -45.0), rot_id, 1.225, 0.75, 8.2, False, (1.0, 0.70, 1.0, 1.0), 0.25
    )
    assert abs(tau_asym_l[2]) > abs(tau_sym[2]) + 10.0
    assert d_sym_thr > d_idle * 1.10


@pytest.mark.req("REQ-THM-001")
def test_l4_3_l4_4_l4_5_2node_tps_pyrolysis_wet_evap_and_sidewall() -> None:
    cpp = _require_cpp()

    tps_dry = cpp.MultiZoneTpsModelCpp()
    tps_dry.reset(288.15)
    tps_wet = cpp.MultiZoneTpsModelCpp()
    tps_wet.reset(288.15)

    # Simulate hot entry + landing burn ground recirculation + S2 sidewall heating
    for _ in range(400):  # 20 s hot entry + S2 sidewall
        tps_dry.step_v70_tuple(
            0.05,
            85_000.0,
            240.0,
            2_500.0,
            26_000.0,
            3.2,
            0.42,
            False,
            1.0,
            25_000.0,
            25_000.0,
            10.0,
            0.12,
            3,
            True,
            0.0,
            False,
            18_000.0,
            0.0,
        )
        tps_wet.step_v70_tuple(
            0.05,
            85_000.0,
            240.0,
            2_500.0,
            26_000.0,
            3.2,
            0.42,
            False,
            1.0,
            25_000.0,
            25_000.0,
            10.0,
            0.12,
            3,
            True,
            0.0,
            False,
            18_000.0,
            0.0,
        )

    for _ in range(120):  # 6 s low-altitude landing burn w/ ground vortex
        out_dry = tps_dry.step_v70_tuple(
            0.05,
            5_000.0,
            288.15,
            101_325.0,
            500.0,
            0.1,
            0.14,
            False,
            1.0,
            3.5,
            0.0,
            0.0,
            0.0,
            1,
            True,
            0.0,
            False,
            0.0,
            25_000.0,
        )
        out_wet = tps_wet.step_v70_tuple(
            0.05,
            5_000.0,
            288.15,
            101_325.0,
            500.0,
            0.1,
            0.14,
            False,
            1.0,
            3.5,
            0.0,
            0.0,
            0.0,
            1,
            True,
            12.0,
            True,
            0.0,
            25_000.0,
        )

    t_base_dry, t_back_dry, t_tank_w, _, peak_inner_dry, pyro_mj = out_dry
    t_base_wet, _, _, _, _, _ = out_wet
    assert t_base_dry > 650.0
    assert pyro_mj > 0.0
    assert t_back_dry < t_base_dry - 200.0
    assert peak_inner_dry < 440.0
    assert t_base_wet < t_base_dry - 3.0  # crosswind + wet-ASDS evaporative cooling
    assert t_tank_w > 295.0  # Zone 5 heated by S2 sidewall + aero


@pytest.mark.req("REQ-STR-002")
def test_l5_3_l5_4_aframe_leg_binding_and_miner_fatigue_torsion() -> None:
    cpp = _require_cpp()

    scrub, moment, ratio = cpp.compute_aframe_leg_kinematics_and_binding_cpp(
        (0.45, 0.40, 0.35, 0.38), 160_000.0, 0.25, 0.35, 28.0, 5.4
    )
    assert isclose(scrub, 0.45 * tan(radians(28.0)), rel_tol=1e-6)
    assert moment > 10_000.0
    assert 0.0 < ratio < 0.90

    _, _, ratio_overload = cpp.compute_aframe_leg_kinematics_and_binding_cpp(
        (0.85, 0.80, 0.80, 0.80), 850_000.0, 2.2, 0.80, 28.0, 5.4
    )
    assert ratio_overload > 1.0

    ft = cpp.MinerFatigueTrackerCpp()
    ft.reset()
    for k in range(400):
        bm = 2.2e6 * (0.5 + 0.5 * np.sin(0.25 * k))
        ft.step(0.01, bm, 1.55, 0.05, 8_500.0 * np.sin(0.5 * k), 35_000.0, 1_150.0, 720.0)
    d_tot = ft.total_flight_damage_d()
    assert 0.004 < d_tot < 0.05
    assert ft.peak_torsion_deg > 0.001


@pytest.mark.req(
    "REQ-GNC-001",
    "REQ-GNC-002",
    "REQ-GNC-003",
    "REQ-GNC-004",
    "REQ-GNC-005",
    "REQ-THM-001",
    "REQ-THM-002",
    "REQ-THM-003",
    "REQ-STR-001",
    "REQ-STR-002",
    "REQ-OCN-001",
)
def test_v70_batch_b_closed_loop_rtls_and_wet_asds_flights() -> None:
    _require_cpp()

    # 1. Full v7.0 RTLS closed-loop flight
    veh_rtls = DM100VehicleConfig.dm100_r_v70()
    pv2_rtls = PhysicsV2Config.dm100r_v70()
    gv2_rtls = GncV2Config.dm100r_v70()
    cfg_rtls = SimConfig3D(
        physics_v2=pv2_rtls,
        gnc_v2=gv2_rtls,
        seed=70201,
        sensor_seed=70202,
        record_replay=False,
    )
    res_rtls, _ = run_flight_3d(
        scenario=Scenario3D(
            name="v70_batch_b_rtls", seed=70201, physics_v2=pv2_rtls, gnc_v2=gv2_rtls
        ),
        vehicle=veh_rtls,
        sim_config=cfg_rtls,
    )
    assert res_rtls["outcome"] == "landed", f"RTLS failed: {res_rtls['outcome']}"
    m_r = res_rtls["v70_physics_metrics"]
    assert m_r is not None
    assert m_r["peak_ali_inner_wall_k"] <= 440.0
    assert m_r["max_strut_binding_ratio"] < 1.0
    assert 0.004 <= m_r["flight_fatigue_damage_d"] < 0.05
    assert m_r["peak_slosh_mode2_freq_hz"] > 0.5
    assert res_rtls["v32_realism_metrics"]["peak_pogo_g"] < 0.25

    # 2. Full v7.0 Wet-ASDS Sea State 3 closed-loop flight (Cummins 6DOF barge + 4-thruster DP)
    veh_asds = DM100VehicleConfig.dm100_r_asds_v70()
    pv2_asds = PhysicsV2Config.dm100r_asds_wet_v70(sea_state=3, wave_seed=70301)
    gv2_asds = GncV2Config.dm100r_asds_wet_v70()
    cfg_asds = SimConfig3D(
        physics_v2=pv2_asds,
        gnc_v2=gv2_asds,
        seed=70301,
        sensor_seed=70302,
        record_replay=False,
    )
    res_asds, _ = run_flight_3d(
        scenario=Scenario3D(
            name="v70_batch_b_wet_asds", seed=70301, physics_v2=pv2_asds, gnc_v2=gv2_asds
        ),
        vehicle=veh_asds,
        sim_config=cfg_asds,
    )
    assert res_asds["outcome"] == "landed", f"Wet-ASDS failed: {res_asds['outcome']}"
    assert res_asds["asds_metrics"]["ocean_contact"] is False
    m_a = res_asds["v70_physics_metrics"]
    assert m_a is not None
    assert m_a["peak_ali_inner_wall_k"] <= 440.0
    assert m_a["max_strut_binding_ratio"] < 1.0
    assert 0.004 <= m_a["flight_fatigue_damage_d"] < 0.05
    assert m_a["barge_dp_drift_m"] < 10.0
    assert m_a["barge_dp_power_kw"] > 0.0
    assert m_a["barge_peak_impact_heave_dip_m"] > 0.0
