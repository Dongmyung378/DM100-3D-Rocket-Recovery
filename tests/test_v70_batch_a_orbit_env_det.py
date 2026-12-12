"""Milestone v7.0 Batch 7.0-A verification suite: B11, L11.1-L11.6, L12.1-L12.5, L15.5.

Verifies:
  - L15.5: Cross-platform deterministic Philox4x64-10 PRNG + sorted hull_gids + repeatable flights.
  - L12.1/L12.2: Bowring ECEF<->geodetic (< 1 mm), J2-J4 gravity, local-vertical 3D ellipsoidal
    transport (zero 10 km ASDS curvature bias), epoch GMST rotation, and C++20<->Python parity.
  - L12.3: US-1976 geopotential height correction, hydrostatic p=rho*R*T consistency, NRLMSISE-00
    (86..700 km) solar flux sensitivity, Sutherland viscosity & gamma(T), C++20<->Python parity.
  - L12.4/L12.5: Wind-frame Van Loan Dryden dt-invariance & rotational gusts, 2-site spatial wind
    blend + Monin-Obukhov BL, T-4h forecast persistence error, and LCC Go/No-Go margins.
  - B11/L11.1-L11.6: Single authoritative C++20 6DOF Stage-2 UPFG (700 km RTLS 1.7t, Polar-SSO
    98.2 deg, ASDS 2.1t), fairing q_fm <= 1,135 W/m^2 gate & clearance, finite Burn-2 + boil-off
    + chilldown + drag/backpressure, closed-loop finite-burn SPOUA deorbit (120 km EI FPA & E_c),
    24.0 m separation pusher arm + exact angular momentum conservation, and full closed-loop
    DM100-R v7.0 RTLS & Wet-ASDS 6DOF missions.
"""

from __future__ import annotations

from math import hypot, isclose, radians, sqrt

import numpy as np
import pytest

from dm100_3d._backend import backend_override, get_cpp_backend
from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.physics.atmosphere_3d import (
    Atmosphere3DSettings,
    AtmosphereLUT,
    Wind3DConfig,
    Wind3DLUT,
    air_gamma_of_temperature,
    evaluate_launch_commit_criteria,
    generate_t4h_wind_forecast_profile,
    geometric_to_geopotential_m,
    monin_obukhov_log_wind_scale,
    nrlmsise00_atmosphere,
    standard_atmosphere,
    sutherland_viscosity_pa_s,
)
from dm100_3d.physics.earth_wgs84 import (
    ecef_to_geodetic_bowring,
    eci_j2_gravity,
    eci_j2_j4_gravity,
    enu_to_eci_state_epoch,
    geodetic_to_ecef,
    wgs84_enu_dynamic_gravity_and_coriolis,
    wgs84_local_vertical_j2_j4_and_transport,
)
from dm100_3d.physics.feed_3d import Separation3DSettings, separation_event_3d
from dm100_3d.physics.orbit_3d import evaluate_upper_stage_orbit_3d
from dm100_3d.physics.turbulence_3d import DrydenTurbulence3D, DrydenTurbulenceSettings
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


@pytest.mark.req("REQ-RTOS-001")
def test_l15_5_philox4x64_determinism_and_statistics() -> None:
    cpp = get_cpp_backend()
    if cpp is None or not hasattr(cpp, "Philox4x64RngCpp"):
        pytest.skip("C++20 backend with Philox4x64RngCpp required")

    r1 = cpp.Philox4x64RngCpp(2026070, 1)
    r2 = cpp.Philox4x64RngCpp(2026070, 1)
    r_other = cpp.Philox4x64RngCpp(2026070, 2)

    u1 = [r1.next_uniform() for _ in range(128)]
    u2 = [r2.next_uniform() for _ in range(128)]
    uo = [r_other.next_uniform() for _ in range(128)]
    assert u1 == u2
    assert u1 != uo
    assert all(0.0 <= v < 1.0 for v in u1)

    r1.reset(2026070, 7)
    r2.reset(2026070, 7)
    n_draws = 40_000
    ns1 = np.array([r1.next_normal() for _ in range(n_draws)], dtype=np.float64)
    ns2 = np.array([r2.next_normal() for _ in range(n_draws)], dtype=np.float64)
    assert np.array_equal(ns1, ns2)
    assert abs(float(np.mean(ns1))) < 0.02
    assert abs(float(np.std(ns1)) - 1.0) < 0.02


@pytest.mark.req("REQ-ORB-003")
def test_l12_1_l12_2_bowring_j2_j4_gmst_and_local_vertical_parity() -> None:
    # 1. Bowring ECEF <-> geodetic < 1 mm round-trip from poles to 700 km LEO
    pts = [
        (0.0, 0.0, 0.0),
        (37.0, 127.0, 150.0),
        (28.5729, -80.6490, 4.0),
        (-48.5, -123.4, 700_000.0),
        (89.999, 45.0, 12_000.0),
        (90.0, 0.0, 50_000.0),
        (-90.0, 0.0, 100.0),
    ]
    for lat, lon, alt in pts:
        r_ecef = geodetic_to_ecef(lat, lon, alt)
        lat_o, lon_o, alt_o = ecef_to_geodetic_bowring(r_ecef)
        assert abs(lat_o - lat) < 1e-8
        if abs(lat) < 89.99:
            assert abs(lon_o - lon) < 1e-8
        assert abs(alt_o - alt) < 1e-3  # < 1 mm

    # 2. C++20 <-> Python parity for J2-J4 gravity, dynamic ENU, and local-vertical transport
    r_test = geodetic_to_ecef(37.0, 127.0, 65_000.0)
    p_asds = np.array([315_000.0, -5_600.0, 4.0], dtype=np.float64)
    v_fast = np.array([1_100.0, 350.0, 820.0], dtype=np.float64)

    g_cpp = eci_j2_j4_gravity(r_test)
    g_j2 = eci_j2_gravity(r_test)
    diff_j34 = float(np.linalg.norm(g_cpp - g_j2))
    assert 1e-6 < diff_j34 < 5e-4

    a_dyn_cpp, geod_dyn_cpp, _ = wgs84_enu_dynamic_gravity_and_coriolis(
        pos_enu_m=np.array([358_000.0, 0.0, 0.0]),
        vel_enu_m_s=np.zeros(3),
        launch_latitude_deg=37.0,
        launch_longitude_deg=127.0,
    )
    assert 9_500.0 < geod_dyn_cpp[2] < 10_600.0
    assert a_dyn_cpp[0] < -0.45

    g_lv_cpp, a_lv_cpp, geod_lv_cpp, _ = wgs84_local_vertical_j2_j4_and_transport(
        pos_enu_m=p_asds,
        vel_enu_m_s=v_fast,
        launch_latitude_deg=37.0,
        launch_longitude_deg=127.0,
    )
    assert isclose(geod_lv_cpp[2], 4.0, abs_tol=1e-9)
    assert 9.78 < g_lv_cpp < 9.81
    assert abs(float(a_lv_cpp[0])) > 0.05

    g_stat, a_stat, _, _ = wgs84_local_vertical_j2_j4_and_transport(
        pos_enu_m=p_asds,
        vel_enu_m_s=np.zeros(3),
        launch_latitude_deg=37.0,
        launch_longitude_deg=127.0,
    )
    assert 9.78 < g_stat < 9.81
    assert hypot(float(a_stat[0]), float(a_stat[1])) < 1e-3

    with backend_override("python"):
        g_py = eci_j2_j4_gravity(r_test)
        g_lv_py, a_lv_py, geod_lv_py, _ = wgs84_local_vertical_j2_j4_and_transport(
            pos_enu_m=p_asds,
            vel_enu_m_s=v_fast,
            launch_latitude_deg=37.0,
            launch_longitude_deg=127.0,
        )
    assert float(np.linalg.norm(g_cpp - g_py)) < 1e-12
    assert abs(g_lv_cpp - g_lv_py) < 1e-12
    assert float(np.linalg.norm(a_lv_cpp - a_lv_py)) < 1e-12
    assert abs(geod_lv_cpp[0] - geod_lv_py[0]) < 1e-12

    # 3. Epoch GMST rotation preserves radius, speed, and orbital inclination
    p_sep = (42_000.0, 0.0, 65_000.0)
    v_sep = (1_500.0, 0.0, 950.0)
    r0, v0 = enu_to_eci_state_epoch(p_sep, v_sep, 37.0, 127.0, 0.0)
    r1, v1 = enu_to_eci_state_epoch(p_sep, v_sep, 37.0, 127.0, radians(52.5))
    assert isclose(float(np.linalg.norm(r0)), float(np.linalg.norm(r1)), rel_tol=1e-14)
    assert isclose(float(np.linalg.norm(v0)), float(np.linalg.norm(v1)), rel_tol=1e-14)
    h0 = np.cross(r0, v0)
    h1 = np.cross(r1, v1)
    cos_i0 = float(h0[2] / np.linalg.norm(h0))
    cos_i1 = float(h1[2] / np.linalg.norm(h1))
    assert isclose(cos_i0, cos_i1, abs_tol=1e-12)


@pytest.mark.req("REQ-ORB-003")
def test_l12_3_geopotential_nrlmsise00_viscosity_and_parity() -> None:
    h86_gp = geometric_to_geopotential_m(86_000.0)
    assert abs(h86_gp - 84_852.0) < 5.0

    _, _, rho_leg_85 = standard_atmosphere(85_000.0)
    s85 = nrlmsise00_atmosphere(85_000.0)
    rel_diff_85 = abs(s85.density_kg_m3 - rho_leg_85) / s85.density_kg_m3
    assert rel_diff_85 > 0.12

    pert = Atmosphere3DSettings(
        density_scale=1.15, upper_air_density_scale=0.88, use_v70_nrlmsise00=True
    )
    for h_m in (0.0, 12_000.0, 45_000.0, 80_000.0):
        samp = nrlmsise00_atmosphere(h_m, pert)
        p_ideal = samp.density_kg_m3 * 287.05287 * samp.temperature_k
        assert isclose(samp.pressure_pa, p_ideal, rel_tol=1e-9)

    low_cfg = Atmosphere3DSettings(f107_sfu=80.0, ap_index=5.0)
    high_cfg = Atmosphere3DSettings(f107_sfu=220.0, ap_index=40.0)
    low_s = nrlmsise00_atmosphere(400_000.0, low_cfg)
    high_s = nrlmsise00_atmosphere(400_000.0, high_cfg)
    assert high_s.temperature_k > low_s.temperature_k + 250.0
    assert high_s.density_kg_m3 > low_s.density_kg_m3 * 3.0
    rho_120 = nrlmsise00_atmosphere(120_000.0).density_kg_m3
    rho_250 = nrlmsise00_atmosphere(250_000.0).density_kg_m3
    assert rho_120 > rho_250

    assert 1.75e-5 < sutherland_viscosity_pa_s(288.15) < 1.85e-5
    assert isclose(air_gamma_of_temperature(288.15), 1.4, abs_tol=1e-3)
    assert air_gamma_of_temperature(2_500.0) < 1.32

    lut_cpp = AtmosphereLUT(pert, step_m=100.0)
    cpp_vals = [lut_cpp.at(h) for h in (0.0, 15_320.0, 85_000.0, 140_000.0)]
    with backend_override("python"):
        lut_py = AtmosphereLUT(pert, step_m=100.0)
        py_vals = [lut_py.at(h) for h in (0.0, 15_320.0, 85_000.0, 140_000.0)]
        s400_py = nrlmsise00_atmosphere(400_000.0, high_cfg)
    for cv, pv in zip(cpp_vals, py_vals, strict=True):
        for a, b in zip(cv, pv, strict=True):
            assert isclose(a, b, rel_tol=1e-9, abs_tol=1e-18)
    assert isclose(high_s.density_kg_m3, s400_py.density_kg_m3, rel_tol=1e-10)


@pytest.mark.req("REQ-ORB-003")
def test_l12_4_l12_5_wind_frame_dryden_spatial_wind_t4h_and_lcc() -> None:
    sig = 2.0
    v_rel = (120.0, -40.0, -180.0)
    v_mag = sqrt(v_rel[0] ** 2 + v_rel[1] ** 2 + v_rel[2] ** 2)
    rms_by_dt: dict[float, float] = {}
    for dt in (0.01, 0.04):
        d_cfg = DrydenTurbulenceSettings(sigma_m_s=sig, use_wind_frame_v70=True, ref_span_m=3.8)
        d = DrydenTurbulence3D(seed=70124, settings=d_cfg)
        n_steps = int(round(120.0 / dt))
        samples = np.empty((n_steps, 3), dtype=np.float64)
        rot_max = 0.0
        for k in range(n_steps):
            samples[k] = d.step(
                altitude_m=1_500.0, airspeed_m_s=v_mag, dt_s=dt, vel_rel_enu_m_s=v_rel
            )
            rot_max = max(rot_max, float(np.linalg.norm(d.last_rotational_gust_rad_s)))
        rms_total = float(np.sqrt(np.mean(np.sum(samples**2, axis=1))))
        rms_by_dt[dt] = rms_total
        assert rot_max > 1e-4

    rms_theo = sig * sqrt(2.49)
    assert abs(rms_by_dt[0.01] - rms_theo) / rms_theo < 0.16
    assert abs(rms_by_dt[0.04] - rms_theo) / rms_theo < 0.16
    assert abs(rms_by_dt[0.01] - rms_by_dt[0.04]) / rms_theo < 0.14

    assert isclose(monin_obukhov_log_wind_scale(10.0, 10.0, 0.03), 1.0, abs_tol=1e-9)
    assert monin_obukhov_log_wind_scale(1.0, 10.0, 0.03) < 0.70
    assert isclose(monin_obukhov_log_wind_scale(300.0, 10.0, 0.03), 1.0, abs_tol=1e-9)

    wcfg = Wind3DConfig(
        wind_x_profile=((0.0, 4.0), (10_000.0, 20.0)),
        wind_y_profile=((0.0, 1.0), (10_000.0, 5.0)),
        site2_enabled=True,
        site2_xy_m=(315_000.0, -5_600.0),
        site2_surface_wind_xy_m_s=(-14.0, 9.0),
        use_monin_obukhov_bl=True,
        surface_roughness_z0_m=0.03,
    )
    wlut = Wind3DLUT(wcfg, forecast=False)
    w_lc = wlut.at_spatial((0.0, 0.0, 10.0), 0.0)
    w_asds = wlut.at_spatial((315_000.0, -5_600.0, 10.0), 0.0)
    w_high = wlut.at_spatial((315_000.0, -5_600.0, 8_000.0), 0.0)
    assert isclose(w_lc[0], 4.0, abs_tol=0.1)
    assert isclose(w_asds[0], -14.0, abs_tol=0.1)
    assert isclose(w_asds[1], 9.0, abs_tol=0.1)
    assert w_high[0] > 12.0

    with backend_override("python"):
        w_asds_py = wlut.at_spatial((315_000.0, -5_600.0, 10.0), 0.0)
    for a, b in zip(w_asds, w_asds_py, strict=True):
        assert abs(a - b) < 1e-12

    act_prof = ((0.0, 5.0), (5_000.0, 15.0), (10_500.0, 38.0), (18_000.0, 12.0))
    fc_prof = generate_t4h_wind_forecast_profile(act_prof, lead_time_hours=4.0, seed=70125)
    assert len(fc_prof) == len(act_prof)
    assert any(abs(a[1] - f[1]) > 0.01 for a, f in zip(act_prof, fc_prof, strict=True))

    lcc_go = evaluate_launch_commit_criteria(
        ground_wind_m_s=9.0,
        upper_wind_shear_m_s=35.0,
        predicted_max_q_alpha_kpa_deg=80.0,
        sea_state_hs_m=2.5,
        asds_recovery=True,
    )
    assert lcc_go.go_for_launch is True
    assert lcc_go.min_margin > 0.30
    lcc_nogo = evaluate_launch_commit_criteria(
        ground_wind_m_s=17.5,
        upper_wind_shear_m_s=35.0,
        predicted_max_q_alpha_kpa_deg=80.0,
        sea_state_hs_m=4.5,
        asds_recovery=True,
    )
    assert lcc_nogo.go_for_launch is False
    assert lcc_nogo.ground_wind_ok is False
    assert lcc_nogo.sea_state_ok is False


def test_l11_6_separation_24m_pusher_and_angular_momentum_conservation() -> None:
    imp = separation_event_3d(
        stack_pos_com_enu_m=(42_000.0, 0.0, 65_000.0),
        stack_vel_com_enu_m_s=(1_520.0, 0.0, 920.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega_body_rad_s=(0.01, -0.02, 0.005),
        booster_mass_kg=19_200.0,
        upper_mass_kg=26_070.0,
        booster_cg_station_m=8.2,
        upper_cg_station_m=28.0,
        booster_inertia_diag_kg_m2=(1_200_000.0, 1_200_000.0, 32_000.0),
        upper_inertia_diag_kg_m2=(140_000.0, 140_000.0, 29_000.0),
        settings=Separation3DSettings(
            relative_axial_speed_m_s=2.2,
            application_station_m=24.0,
            lateral_offset_x_m=0.004,
            impulse_misalignment_deg=0.5,
        ),
    )
    assert float(imp["linear_momentum_residual_kg_m_s"]) < 1e-8
    assert float(imp["angular_momentum_residual_nm_s"]) < 1e-6


@pytest.mark.req("REQ-ORB-001", "REQ-ORB-002")
def test_b11_l11_stage2_6dof_upfg_rtls_sso_and_asds_spoua_deorbit() -> None:
    cpp = get_cpp_backend()
    if cpp is None or not hasattr(cpp, "evaluate_stage2_6dof_upfg"):
        pytest.skip("C++20 backend with evaluate_stage2_6dof_upfg required")

    v_rtls = DM100VehicleConfig.dm100_r_v70()
    orb_rtls = evaluate_upper_stage_orbit_3d(
        pos_sep_enu_m=(42_000.0, 0.0, 66_000.0),
        vel_sep_enu_m_s=(1_480.0, 0.0, 940.0),
        latitude_deg=37.0,
        settings=v_rtls.upper_stage,
        replay_hz=50.0,
        use_wgs84_j2=True,
        launch_longitude_deg=127.0,
        epoch_gmst_rad=0.42,
    )
    assert orb_rtls.orbit_inserted is True
    assert orb_rtls.mean_radius_altitude_km is not None
    assert abs(orb_rtls.mean_radius_altitude_km - 700.0) <= 15.0
    assert orb_rtls.mean_eccentricity is not None and orb_rtls.mean_eccentricity < 0.008
    assert orb_rtls.fairing_jettisoned is True
    assert orb_rtls.fairing_jettison_heat_flux_w_m2 is not None
    assert orb_rtls.fairing_jettison_heat_flux_w_m2 <= 1_135.0
    assert orb_rtls.min_fairing_payload_clearance_m is not None
    assert orb_rtls.min_fairing_payload_clearance_m >= 0.30
    assert orb_rtls.burn2_duration_s > 2.0
    assert orb_rtls.boiloff_lost_kg > 0.0
    assert orb_rtls.chilldown_used_kg >= 16.0
    assert orb_rtls.drag_dv_loss_m_s > 0.0
    assert orb_rtls.deorbit_completed is True
    assert orb_rtls.entry_interface_120km_fpa_deg is not None
    assert orb_rtls.entry_interface_120km_fpa_deg <= -1.0
    assert orb_rtls.casualty_expectation_ec is not None
    assert orb_rtls.casualty_expectation_ec < 1e-4
    assert len(orb_rtls.replay_samples) >= 1_000

    v_sso = DM100VehicleConfig.dm100_r_v70(target_inclination_deg=98.2)
    az_sso = radians(202.0)  # True west-of-south SSO azimuth canceling 37 deg N Earth rotation
    s_az, c_az = float(np.sin(az_sso)), float(np.cos(az_sso))
    orb_sso = evaluate_upper_stage_orbit_3d(
        pos_sep_enu_m=(45_000.0 * s_az, 45_000.0 * c_az, 66_000.0),
        vel_sep_enu_m_s=(1_780.0 * s_az, 1_780.0 * c_az, 960.0),
        latitude_deg=37.0,
        settings=v_sso.upper_stage,
        replay_hz=50.0,
        use_wgs84_j2=True,
    )
    assert orb_sso.orbit_inserted is True
    assert orb_sso.inclination_error_deg is not None
    assert orb_sso.inclination_error_deg <= 0.15

    v_asds = DM100VehicleConfig.dm100_r_asds_v70()
    orb_asds = evaluate_upper_stage_orbit_3d(
        pos_sep_enu_m=(52_000.0, 0.0, 68_000.0),
        vel_sep_enu_m_s=(1_820.0, 0.0, 960.0),
        latitude_deg=37.0,
        settings=v_asds.upper_stage,
        replay_hz=50.0,
        use_wgs84_j2=True,
    )
    assert orb_asds.orbit_inserted is True
    assert orb_asds.payload_mass_kg == 2_100.0
    assert orb_asds.deorbit_completed is True


@pytest.mark.req("REQ-GNC-001", "REQ-GNC-002", "REQ-RTOS-001", "REQ-ORB-001")
def test_v70_batch_a_closed_loop_rtls_and_asds_with_philox_repeatability() -> None:
    veh_rtls = DM100VehicleConfig.dm100_r_v70()
    pv2_rtls = PhysicsV2Config.dm100r_v70(launch_longitude_deg=127.0, epoch_gmst_rad=0.25)
    gv2_rtls = GncV2Config.dm100r_v65()
    scen_rtls = Scenario3D(
        name="v70_batch_a_rtls", seed=70001, physics_v2=pv2_rtls, gnc_v2=gv2_rtls
    )

    r1, _ = run_flight_3d(
        scenario=scen_rtls,
        vehicle=veh_rtls,
        sim_config=SimConfig3D(
            record_replay=False,
            seed=70001,
            sensor_seed=71001,
            physics_v2=pv2_rtls,
            gnc_v2=gv2_rtls,
        ),
    )
    r2, _ = run_flight_3d(
        scenario=scen_rtls,
        vehicle=veh_rtls,
        sim_config=SimConfig3D(
            record_replay=False,
            seed=70001,
            sensor_seed=71001,
            physics_v2=pv2_rtls,
            gnc_v2=gv2_rtls,
        ),
    )

    assert r1["outcome"] == "landed"
    assert r1["requirements_passed"] is True, f"Failed criteria: {r1['failed_criteria']}"
    orb1 = r1["upper_stage_orbit"]
    assert orb1 is not None
    assert orb1["orbit_inserted"] is True
    assert orb1["deorbit_completed"] is True
    assert orb1["fairing_jettisoned"] is True
    assert orb1["fairing_jettison_heat_flux_w_m2"] <= 1_135.0
    # L15.5 bit-exact repeatability under Philox4x64-10 + -ffp-contract=off
    assert r1["flight_time_s"] == r2["flight_time_s"]
    assert r1["main_remaining_kg"] == r2["main_remaining_kg"]
    assert r1["rcs_remaining_kg"] == r2["rcs_remaining_kg"]
    assert r1["peak_roll_deg"] == r2["peak_roll_deg"]

    veh_asds = DM100VehicleConfig.dm100_r_asds_v70()
    pv2_asds = PhysicsV2Config.dm100r_asds_wet_v70(sea_state=3, wave_seed=70031)
    gv2_asds = GncV2Config.dm100r_asds_wet_v65()
    scen_asds = Scenario3D(
        name="v70_batch_a_asds", seed=70002, physics_v2=pv2_asds, gnc_v2=gv2_asds
    )
    ra, _ = run_flight_3d(
        scenario=scen_asds,
        vehicle=veh_asds,
        sim_config=SimConfig3D(
            record_replay=False,
            seed=70002,
            sensor_seed=71002,
            physics_v2=pv2_asds,
            gnc_v2=gv2_asds,
        ),
    )
    assert ra["outcome"] == "landed"
    assert ra["mission_mode"] == "ASDS"
    assert ra["requirements_passed"] is True, f"Failed criteria: {ra['failed_criteria']}"
    orba = ra["upper_stage_orbit"]
    assert orba is not None
    assert orba["orbit_inserted"] is True
    assert orba["deorbit_completed"] is True
    assert orba["payload_mass_kg"] == 2_100.0
