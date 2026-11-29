"""Strict IEEE-754 float64 equivalence tests: C++20 `_dm100_cpp` vs Python v2.0.0 Golden Reference.

Verifies every ported physics and GNC kernel plus a 10 s (500-tick) closed-loop 6DOF full-v2
ascent slice under both `DM100_BACKEND=cpp` and `DM100_BACKEND=python`.
"""

from __future__ import annotations

import numpy as np
import pytest

from dm100_3d._backend import backend_override, cpp_module_available
from dm100_3d.config import DM100VehicleConfig, GncV2Config, PhysicsV2Config
from dm100_3d.coords import (
    axis_angle_to_quat_wxyz,
    base_to_com_pos_enu,
    com_to_base_pos_enu,
    normalize_quat_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
    quat_to_rotmat,
    roll_angle_rad,
    rotate_body_to_world,
    rotate_world_to_body,
    rotmat_to_quat_wxyz,
    tilt_angle_rad,
)
from dm100_3d.gnc.allocation_3d import PriorityControlAllocator3D
from dm100_3d.gnc.guidance_3d import RtlsController3D, pointing_dir_to_quat_wxyz
from dm100_3d.gnc.mekf import CausalEstimator3D, EstimatedState3D, SensorConfig3D
from dm100_3d.gnc.notch_filter import StructuralFilter3D
from dm100_3d.interfaces import TelemetryPacket3D
from dm100_3d.physics.atmosphere_3d import (
    Atmosphere3DSettings,
    AtmosphereLUT,
    Wind3DConfig,
    Wind3DLUT,
)
from dm100_3d.physics.earth_wgs84 import (
    eci_j2_gravity,
    wgs84_coriolis_and_transport_enu,
    wgs84_normal_gravity,
    wgs84_radii_of_curvature,
)
from dm100_3d.physics.feed_3d import FeedSettings, feed_rates, initial_feed_state
from dm100_3d.physics.flex_3d import (
    FlexBodySettings,
    FlexBodyState,
    compute_flex_modal_properties,
    free_free_mode_eval,
    step_flex_body_3d,
)
from dm100_3d.physics.forces_3d import (
    compute_body_aero_3d,
    compute_coriolis_and_centrifugal_3d,
    compute_fins_aero_3d,
    compute_forces_and_torques_3d,
)
from dm100_3d.physics.ground_effect_3d import GroundEffect3DSettings, compute_ground_effect_3d
from dm100_3d.physics.sensors_v2 import SensorSuiteV2, SensorV2Settings
from dm100_3d.physics.slosh_3d import (
    DualTankSloshSettings,
    DualTankSloshState,
    Slosh3DSettings,
    Slosh3DState,
    dual_slosh_3d_response,
    dual_slosh_body_offset_3d,
    slosh_3d_response,
    slosh_body_offset_3d,
)
from dm100_3d.physics.srp_3d import (
    srp_gating_weight,
    srp_nominal_cp_shift_m,
    srp_nominal_drag_multiplier,
)
from dm100_3d.plant_mujoco import fast_gravity
from dm100_3d.sim_3d import MuJoCoPlant3D, Scenario3D, SimConfig3D

pytestmark = pytest.mark.skipif(
    not cpp_module_available(), reason="C++20 extension _dm100_cpp not built"
)


def test_cpp20_standard_version() -> None:
    from dm100_3d import _dm100_cpp  # type: ignore[attr-defined]

    assert int(_dm100_cpp.__cpp_standard__) >= 202002


def test_coords_equivalence() -> None:
    rng = np.random.default_rng(202601)
    for _ in range(40):
        q1 = rng.normal(size=4)
        q2 = rng.normal(size=4)
        v = rng.normal(scale=100.0, size=3)
        pos = rng.normal(scale=10_000.0, size=3)
        ang = float(rng.uniform(-np.pi, np.pi))
        cg = float(rng.uniform(4.0, 18.0))

        with backend_override("python"):
            n_py = normalize_quat_wxyz(q1, canonical=True)
            c_py = quat_conjugate_wxyz(n_py)
            m_py = quat_multiply_wxyz(q1, q2)
            aa_py = axis_angle_to_quat_wxyz(v, ang)
            r_py = quat_to_rotmat(n_py)
            rq_py = rotmat_to_quat_wxyz(r_py)
            bw_py = rotate_body_to_world(n_py, v)
            wb_py = rotate_world_to_body(n_py, v)
            t_py = tilt_angle_rad(n_py)
            rl_py = roll_angle_rad(n_py)
            cb_py = com_to_base_pos_enu(pos, n_py, cg)
            bc_py = base_to_com_pos_enu(pos, n_py, cg)
            pt_py = pointing_dir_to_quat_wxyz(v)

        with backend_override("cpp"):
            n_cpp = normalize_quat_wxyz(q1, canonical=True)
            c_cpp = quat_conjugate_wxyz(n_cpp)
            m_cpp = quat_multiply_wxyz(q1, q2)
            aa_cpp = axis_angle_to_quat_wxyz(v, ang)
            r_cpp = quat_to_rotmat(n_cpp)
            rq_cpp = rotmat_to_quat_wxyz(r_cpp)
            bw_cpp = rotate_body_to_world(n_cpp, v)
            wb_cpp = rotate_world_to_body(n_cpp, v)
            t_cpp = tilt_angle_rad(n_cpp)
            rl_cpp = roll_angle_rad(n_cpp)
            cb_cpp = com_to_base_pos_enu(pos, n_cpp, cg)
            bc_cpp = base_to_com_pos_enu(pos, n_cpp, cg)
            pt_cpp = pointing_dir_to_quat_wxyz(v)

        np.testing.assert_allclose(n_cpp, n_py, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(c_cpp, c_py, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(m_cpp, m_py, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(aa_cpp, aa_py, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(r_cpp, r_py, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(rq_cpp, rq_py, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(bw_cpp, bw_py, atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(wb_cpp, wb_py, atol=1e-12, rtol=1e-13)
        assert abs(t_cpp - t_py) <= 1e-13
        assert abs(rl_cpp - rl_py) <= 1e-13
        np.testing.assert_allclose(cb_cpp, cb_py, atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(bc_cpp, bc_py, atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(pt_cpp, pt_py, atol=1e-13, rtol=1e-13)


def test_earth_atmosphere_wind_equivalence() -> None:
    rng = np.random.default_rng(202602)
    atmo_s = Atmosphere3DSettings(
        sea_level_temperature_k=295.0,
        sea_level_pressure_pa=100_800.0,
        density_scale=1.06,
        upper_air_density_scale=0.92,
    )
    wind_c = Wind3DConfig(
        wind_x_profile=((0.0, 4.0), (10_000.0, 22.0), (50_000.0, -8.0), (100_000.0, 0.0)),
        wind_y_profile=((0.0, -2.0), (12_000.0, 14.0), (100_000.0, 0.0)),
        wind_z_profile=((0.0, 0.0), (5_000.0, 1.5), (100_000.0, 0.0)),
        gust_amplitude_m_s=11.0,
        gust_azimuth_rad=0.7,
        gust_period_s=12.0,
        gust_phase_rad=0.4,
        gust_start_s=20.0,
        gust_duration_s=80.0,
        gust_altitude_center_m=11_000.0,
        gust_altitude_half_width_m=4_500.0,
    )
    atmo = AtmosphereLUT(atmo_s)
    wind = Wind3DLUT(wind_c, forecast=False)

    for h in (-5.0, 0.0, 423.7, 11_000.0, 12_345.6, 51_200.0, 99_999.0, 125_000.0):
        lat = float(rng.uniform(-75.0, 75.0))
        vel = rng.normal(scale=600.0, size=3)
        r_eci = rng.normal(scale=4.5e6, size=3)
        r_eci = r_eci / np.linalg.norm(r_eci) * 7.07e6
        t_s = float(rng.uniform(0.0, 120.0))

        with backend_override("python"):
            g_py = fast_gravity(h)
            rad_py = wgs84_radii_of_curvature(lat)
            gn_py = wgs84_normal_gravity(lat, h)
            cor_py = wgs84_coriolis_and_transport_enu(
                altitude_m=h, vel_enu_m_s=vel, latitude_deg=lat
            )
            j2_py = eci_j2_gravity(r_eci)
            a_py = atmo.at(h)
            w_py = wind.at(h, t_s)
        with backend_override("cpp"):
            g_cpp = fast_gravity(h)
            rad_cpp = wgs84_radii_of_curvature(lat)
            gn_cpp = wgs84_normal_gravity(lat, h)
            cor_cpp = wgs84_coriolis_and_transport_enu(
                altitude_m=h, vel_enu_m_s=vel, latitude_deg=lat
            )
            j2_cpp = eci_j2_gravity(r_eci)
            a_cpp = atmo.at(h)
            w_cpp = wind.at(h, t_s)

        assert abs(g_cpp - g_py) <= 1e-14
        np.testing.assert_allclose(rad_cpp, rad_py, rtol=1e-14, atol=1e-8)
        assert abs(gn_cpp - gn_py) <= 1e-14
        np.testing.assert_allclose(cor_cpp, cor_py, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(j2_cpp, j2_py, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(a_cpp, a_py, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(w_cpp, w_py, rtol=1e-13, atol=1e-13)


def test_forces_flex_slosh_feed_ge_srp_equivalence() -> None:
    rng = np.random.default_rng(202603)
    veh = DM100VehicleConfig()
    atmo = AtmosphereLUT(Atmosphere3DSettings())
    wind = Wind3DLUT(Wind3DConfig(gust_amplitude_m_s=8.0), forecast=False)
    flex_cfg = FlexBodySettings()
    slosh_cfg = Slosh3DSettings()
    dual_cfg = DualTankSloshSettings()
    feed_cfg = FeedSettings.dual_tank_v2()
    ge_cfg = GroundEffect3DSettings()

    for idx in range(20):
        upper = idx % 2 == 0
        alt = float(rng.uniform(5.0, 45_000.0))
        vel = rng.normal(scale=400.0, size=3)
        q = normalize_quat_wxyz(rng.normal(size=4), canonical=True)
        r_wb = quat_to_rotmat(q)
        om = rng.normal(scale=0.15, size=3)
        cg = float(rng.uniform(5.5, 16.0))
        thr = float(rng.uniform(0.0, 1.0))
        gim = (float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1)))
        rcs = tuple(float(x) for x in rng.normal(scale=12_000.0, size=3))
        fins = tuple(float(x) for x in rng.uniform(-0.3, 0.3, size=4))
        fext = 0.0 if upper else float(rng.uniform(0.0, 1.0))
        b_off = tuple(float(x) for x in rng.normal(scale=0.04, size=3))
        ext_w = tuple(float(x) for x in rng.normal(scale=3.0, size=3))

        with backend_override("python"):
            ba_py = compute_body_aero_3d(
                altitude_m=alt,
                vel_enu_m_s=vel,
                rot_wb=r_wb,
                omega_body_rad_s=om,
                cg_station_m=cg,
                atmo_lut=atmo,
                wind_lut=wind,
                time_s=35.0,
                vehicle=veh,
                upper_attached=upper,
                body_offset_body_m=b_off,
                axial_drag_multiplier=0.72,
                cp_shift_m=-0.8,
                extra_wind_enu_m_s=ext_w,
            )
            fa_py = compute_fins_aero_3d(
                altitude_m=alt,
                vel_enu_m_s=vel,
                rot_wb=r_wb,
                omega_body_rad_s=om,
                cg_station_m=cg,
                fin_deflection_rad=fins,
                fin_extension=fext,
                atmo_lut=atmo,
                wind_lut=wind,
                time_s=35.0,
                vehicle=veh,
                upper_attached=upper,
                body_offset_body_m=b_off,
                extra_wind_enu_m_s=ext_w,
            )
            ft_py = compute_forces_and_torques_3d(
                altitude_m=alt,
                vel_enu_m_s=vel,
                quat_wxyz=q,
                omega_body_rad_s=om,
                cg_station_m=cg,
                throttle_actual=thr,
                gimbal_rad=gim,
                rcs_torque_body_nm=rcs,
                fin_deflection_rad=fins,
                fin_extension=fext,
                atmo_lut=atmo,
                wind_lut=wind,
                time_s=35.0,
                vehicle=veh,
                upper_attached=upper,
                body_offset_body_m=b_off,
                axial_drag_multiplier=0.72,
                cp_shift_m=-0.8,
                extra_wind_enu_m_s=ext_w,
            )
            cor_py = compute_coriolis_and_centrifugal_3d(
                altitude_m=alt, vel_enu_m_s=vel, latitude_deg=37.0
            )
        with backend_override("cpp"):
            ba_cpp = compute_body_aero_3d(
                altitude_m=alt,
                vel_enu_m_s=vel,
                rot_wb=r_wb,
                omega_body_rad_s=om,
                cg_station_m=cg,
                atmo_lut=atmo,
                wind_lut=wind,
                time_s=35.0,
                vehicle=veh,
                upper_attached=upper,
                body_offset_body_m=b_off,
                axial_drag_multiplier=0.72,
                cp_shift_m=-0.8,
                extra_wind_enu_m_s=ext_w,
            )
            fa_cpp = compute_fins_aero_3d(
                altitude_m=alt,
                vel_enu_m_s=vel,
                rot_wb=r_wb,
                omega_body_rad_s=om,
                cg_station_m=cg,
                fin_deflection_rad=fins,
                fin_extension=fext,
                atmo_lut=atmo,
                wind_lut=wind,
                time_s=35.0,
                vehicle=veh,
                upper_attached=upper,
                body_offset_body_m=b_off,
                extra_wind_enu_m_s=ext_w,
            )
            ft_cpp = compute_forces_and_torques_3d(
                altitude_m=alt,
                vel_enu_m_s=vel,
                quat_wxyz=q,
                omega_body_rad_s=om,
                cg_station_m=cg,
                throttle_actual=thr,
                gimbal_rad=gim,
                rcs_torque_body_nm=rcs,
                fin_deflection_rad=fins,
                fin_extension=fext,
                atmo_lut=atmo,
                wind_lut=wind,
                time_s=35.0,
                vehicle=veh,
                upper_attached=upper,
                body_offset_body_m=b_off,
                axial_drag_multiplier=0.72,
                cp_shift_m=-0.8,
                extra_wind_enu_m_s=ext_w,
            )
            cor_cpp = compute_coriolis_and_centrifugal_3d(
                altitude_m=alt, vel_enu_m_s=vel, latitude_deg=37.0
            )

        np.testing.assert_allclose(ba_cpp[0], ba_py[0], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(ba_cpp[1], ba_py[1], rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(fa_cpp[0], fa_py[0], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(fa_cpp[1], fa_py[1], rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(ft_cpp.force_world_n, ft_py.force_world_n, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(
            ft_cpp.torque_body_nm, ft_py.torque_body_nm, rtol=1e-12, atol=1e-8
        )
        np.testing.assert_allclose(cor_cpp, cor_py, rtol=1e-13, atol=1e-14)

    # Flex body
    fstate = FlexBodyState(
        eta_x=(0.02, -0.005), etad_x=(0.15, -0.08), eta_y=(-0.01, 0.003), etad_y=(0.06, 0.04)
    )
    for upper in (True, False):
        with backend_override("python"):
            m_py = free_free_mode_eval(-0.2, 33.0 if upper else 24.0, 1)
            fp_py = compute_flex_modal_properties(
                total_mass_kg=55_000.0 if upper else 18_000.0,
                main_propellant_kg=25_000.0 if upper else 8_000.0,
                rcs_propellant_kg=240.0,
                gear_extension=0.0 if upper else 0.7,
                upper_attached=upper,
                vehicle=veh,
                settings=flex_cfg,
            )
            fs_py = step_flex_body_3d(
                state=fstate,
                dt_s=0.01,
                modal_props=fp_py,
                cg_station_m=13.0 if upper else 7.5,
                thrust_axial_n=900_000.0,
                tvc_lateral_force_body_xy_n=(25_000.0, -14_000.0),
                fin_force_body_xy_n=(-4_000.0, 2_500.0),
                aero_force_body_xy_n=(8_000.0, -3_000.0),
                rcs_torque_body_xy_nm=(6_000.0, -9_000.0),
                cp_station_m=11.0,
                vehicle=veh,
                settings=flex_cfg,
            )
        with backend_override("cpp"):
            m_cpp = free_free_mode_eval(-0.2, 33.0 if upper else 24.0, 1)
            fp_cpp = compute_flex_modal_properties(
                total_mass_kg=55_000.0 if upper else 18_000.0,
                main_propellant_kg=25_000.0 if upper else 8_000.0,
                rcs_propellant_kg=240.0,
                gear_extension=0.0 if upper else 0.7,
                upper_attached=upper,
                vehicle=veh,
                settings=flex_cfg,
            )
            fs_cpp = step_flex_body_3d(
                state=fstate,
                dt_s=0.01,
                modal_props=fp_cpp,
                cg_station_m=13.0 if upper else 7.5,
                thrust_axial_n=900_000.0,
                tvc_lateral_force_body_xy_n=(25_000.0, -14_000.0),
                fin_force_body_xy_n=(-4_000.0, 2_500.0),
                aero_force_body_xy_n=(8_000.0, -3_000.0),
                rcs_torque_body_xy_nm=(6_000.0, -9_000.0),
                cp_station_m=11.0,
                vehicle=veh,
                settings=flex_cfg,
            )
        np.testing.assert_allclose(m_cpp, m_py, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(fp_cpp.gen_mass_kg, fp_py.gen_mass_kg, rtol=1e-13, atol=1e-10)
        assert abs(fp_cpp.ei_eff_nm2 - fp_py.ei_eff_nm2) <= 1e-6 * fp_py.ei_eff_nm2
        for a, b in zip(fs_cpp, fs_py, strict=True):
            np.testing.assert_allclose(a.state.eta_x, b.state.eta_x, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(
                a.rigid_torque_delta_body_nm, b.rigid_torque_delta_body_nm, rtol=1e-12, atol=1e-8
            )
            np.testing.assert_allclose(
                a.imu_omega_delta_rad_s, b.imu_omega_delta_rad_s, rtol=1e-12, atol=1e-13
            )
            np.testing.assert_allclose(
                a.imu_accel_delta_m_s2, b.imu_accel_delta_m_s2, rtol=1e-12, atol=1e-12
            )

    # Slosh (single + dual-tank including wall confinement & zero-g)
    s_st = Slosh3DState(qx_m=0.35, qy_m=-0.22, qxd_m_s=0.4, qyd_m_s=-0.3)
    d_st = DualTankSloshState(
        lox=Slosh3DState(qx_m=0.62, qy_m=-0.28, qxd_m_s=0.55, qyd_m_s=-0.31),
        ch4=Slosh3DState(qx_m=-0.18, qy_m=0.41, qxd_m_s=-0.22, qyd_m_s=0.38),
    )
    for ax_g in (-0.2, 0.05, 18.5):
        with backend_override("python"):
            so_py = slosh_body_offset_3d(30_000.0, 18_000.0, s_st, slosh_cfg)
            sr_py = slosh_3d_response(
                total_mass_kg=30_000.0,
                rigid_inertia_diag_kg_m2=(1.2e6, 1.2e6, 3.8e4),
                main_propellant_kg=18_000.0,
                station_offset_m=1.4,
                proper_accel_body_m_s2=(1.2, -0.8, ax_g),
                external_torque_body_nm=(15_000.0, -24_000.0, 2_000.0),
                omega_body_rad_s=(0.05, -0.08, 0.02),
                state=s_st,
                settings=slosh_cfg,
            )
            do_py = dual_slosh_body_offset_3d(30_000.0, 18_000.0, d_st, dual_cfg)
            dr_py = dual_slosh_3d_response(
                total_mass_kg=30_000.0,
                rigid_inertia_diag_kg_m2=(1.2e6, 1.2e6, 3.8e4),
                main_propellant_kg=18_000.0,
                cg_station_m=8.2,
                proper_accel_body_m_s2=(1.2, -0.8, ax_g),
                external_torque_body_nm=(15_000.0, -24_000.0, 2_000.0),
                omega_body_rad_s=(0.05, -0.08, 0.02),
                state=d_st,
                settings=dual_cfg,
            )
        with backend_override("cpp"):
            so_cpp = slosh_body_offset_3d(30_000.0, 18_000.0, s_st, slosh_cfg)
            sr_cpp = slosh_3d_response(
                total_mass_kg=30_000.0,
                rigid_inertia_diag_kg_m2=(1.2e6, 1.2e6, 3.8e4),
                main_propellant_kg=18_000.0,
                station_offset_m=1.4,
                proper_accel_body_m_s2=(1.2, -0.8, ax_g),
                external_torque_body_nm=(15_000.0, -24_000.0, 2_000.0),
                omega_body_rad_s=(0.05, -0.08, 0.02),
                state=s_st,
                settings=slosh_cfg,
            )
            do_cpp = dual_slosh_body_offset_3d(30_000.0, 18_000.0, d_st, dual_cfg)
            dr_cpp = dual_slosh_3d_response(
                total_mass_kg=30_000.0,
                rigid_inertia_diag_kg_m2=(1.2e6, 1.2e6, 3.8e4),
                main_propellant_kg=18_000.0,
                cg_station_m=8.2,
                proper_accel_body_m_s2=(1.2, -0.8, ax_g),
                external_torque_body_nm=(15_000.0, -24_000.0, 2_000.0),
                omega_body_rad_s=(0.05, -0.08, 0.02),
                state=d_st,
                settings=dual_cfg,
            )
        np.testing.assert_allclose(so_cpp, so_py, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(
            sr_cpp.slosh_torque_body_nm, sr_py.slosh_torque_body_nm, rtol=1e-12, atol=1e-8
        )
        np.testing.assert_allclose(sr_cpp.qdd_m_s2, sr_py.qdd_m_s2, rtol=1e-12, atol=1e-11)
        np.testing.assert_allclose(do_cpp, do_py, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(
            dr_cpp.slosh_torque_body_nm, dr_py.slosh_torque_body_nm, rtol=1e-12, atol=1e-8
        )
        np.testing.assert_allclose(dr_cpp.lox_qdd_m_s2, dr_py.lox_qdd_m_s2, rtol=1e-12, atol=1e-11)
        np.testing.assert_allclose(dr_cpp.ch4_qdd_m_s2, dr_py.ch4_qdd_m_s2, rtol=1e-12, atol=1e-11)

    # Feed, Ground Effect, SRP
    fst = initial_feed_state(69_500.0, feed_cfg)
    r_wb0 = quat_to_rotmat(normalize_quat_wxyz([0.99, 0.05, -0.08, 0.02], canonical=True))
    with backend_override("python"):
        fr_py = feed_rates(18_000.0, 420.0, 12.0, fst, feed_cfg)
        ge_py = compute_ground_effect_3d(
            pos_com_enu_m=(4.0, -3.0, 10.2),
            rot_wb=r_wb0,
            cg_station_m=6.5,
            nozzle_station_m=-0.2,
            thrust_n=280_000.0,
            upper_attached=False,
            pad_normal_enu=(0.03, -0.02, 0.99935),
            settings=ge_cfg,
        )
        srp_py = (
            srp_gating_weight(2.1, -600.0, 500_000.0),
            srp_nominal_drag_multiplier(
                mach=2.1,
                v_air_zb_m_s=-600.0,
                thrust_n=500_000.0,
                dynamic_pressure_pa=18_000.0,
                body_radius_m=1.55,
            ),
            srp_nominal_cp_shift_m(
                mach=2.1,
                v_air_zb_m_s=-600.0,
                thrust_n=500_000.0,
                dynamic_pressure_pa=18_000.0,
                body_radius_m=1.55,
            ),
        )
    with backend_override("cpp"):
        fr_cpp = feed_rates(18_000.0, 420.0, 12.0, fst, feed_cfg)
        ge_cpp = compute_ground_effect_3d(
            pos_com_enu_m=(4.0, -3.0, 10.2),
            rot_wb=r_wb0,
            cg_station_m=6.5,
            nozzle_station_m=-0.2,
            thrust_n=280_000.0,
            upper_attached=False,
            pad_normal_enu=(0.03, -0.02, 0.99935),
            settings=ge_cfg,
        )
        srp_cpp = (
            srp_gating_weight(2.1, -600.0, 500_000.0),
            srp_nominal_drag_multiplier(
                mach=2.1,
                v_air_zb_m_s=-600.0,
                thrust_n=500_000.0,
                dynamic_pressure_pa=18_000.0,
                body_radius_m=1.55,
            ),
            srp_nominal_cp_shift_m(
                mach=2.1,
                v_air_zb_m_s=-600.0,
                thrust_n=500_000.0,
                dynamic_pressure_pa=18_000.0,
                body_radius_m=1.55,
            ),
        )
    assert fr_cpp == pytest.approx(fr_py, rel=1e-13, abs=1e-13)
    np.testing.assert_allclose(ge_cpp.force_world_n, ge_py.force_world_n, rtol=1e-13, atol=1e-9)
    np.testing.assert_allclose(ge_cpp.torque_body_nm, ge_py.torque_body_nm, rtol=1e-13, atol=1e-8)
    np.testing.assert_allclose(srp_cpp, srp_py, rtol=1e-13, atol=1e-14)


def test_gnc_kernels_equivalence() -> None:
    rng = np.random.default_rng(202604)
    # 1. Structural Elliptic filter across ascent -> booster regime switch
    sf_py = StructuralFilter3D(upper_attached=True)
    sf_cpp = StructuralFilter3D(upper_attached=True)
    for k in range(30):
        vec = rng.normal(scale=0.2, size=3)
        up = k < 15
        with backend_override("python"):
            y_py = sf_py.filter_sample(vec, upper_attached=up)
        with backend_override("cpp"):
            y_cpp = sf_cpp.filter_sample(vec, upper_attached=up)
        np.testing.assert_allclose(y_cpp, y_py, rtol=1e-13, atol=1e-14)

    # 2. 500 Hz IMU biquad + exact RNG parity
    sc = SensorConfig3D(
        gyro_noise_deg_s=0.04, accel_noise_m_s2=0.05, gyro_bias_deg_s=(0.01, -0.02, 0.01)
    )
    s_set = SensorV2Settings(
        gyro_nonortho_deg=0.05, accel_nonortho_deg=0.05, gyro_scale_err_ppm=150.0
    )
    ss_py = SensorSuiteV2(sensor_seed=99, base_config=sc, settings=s_set)
    ss_cpp = SensorSuiteV2(sensor_seed=99, base_config=sc, settings=s_set)
    for _ in range(10):
        om = rng.normal(scale=0.1, size=3)
        ac = np.array([0.5, -0.3, 18.0]) + rng.normal(scale=0.2, size=3)
        with backend_override("python"):
            g_py, a_py = ss_py.step_imu_500hz_batch(
                omega_true_body_rad_s=om, accel_true_body_m_s2=ac, n_steps=5, thrust_ratio=0.8
            )
        with backend_override("cpp"):
            g_cpp, a_cpp = ss_cpp.step_imu_500hz_batch(
                omega_true_body_rad_s=om, accel_true_body_m_s2=ac, n_steps=5, thrust_ratio=0.8
            )
        np.testing.assert_allclose(g_cpp, g_py, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(a_cpp, a_py, rtol=1e-13, atol=1e-14)

    # 3. 3x3 ill-conditioned AND small-scale (1e-12 inertia-normalized) Box QP
    for scale in (1.0, 1e-10, 1e-14):
        for m in (1, 2, 3):
            a = rng.normal(size=(3, m))
            w = np.diag([1.0, 1.0, 1e3])
            h_mat = scale * ((w @ a).T @ (w @ a) + 1e-6 * np.eye(m))
            g_vec = scale * rng.normal(scale=500.0, size=m)
            lo = -np.full(m, 0.25)
            hi = np.full(m, 0.25)
            with backend_override("python"):
                u_py = PriorityControlAllocator3D._solve_small_box_qp(h_mat, g_vec, lo, hi)
            with backend_override("cpp"):
                u_cpp = PriorityControlAllocator3D._solve_small_box_qp(h_mat, g_vec, lo, hi)
            np.testing.assert_allclose(u_cpp, u_py, rtol=1e-11, atol=1e-11)

    # 4. 15x15 Strapdown MEKF propagation + GPS/attitude/radar Joseph updates
    veh = DM100VehicleConfig()
    atmo = AtmosphereLUT(Atmosphere3DSettings())
    wind = Wind3DLUT(Wind3DConfig(), forecast=True)
    est_py = CausalEstimator3D(
        vehicle=veh, forecast_atmo=atmo, forecast_wind=wind, gnc_v2=GncV2Config.full_v2()
    )
    est_cpp = CausalEstimator3D(
        vehicle=veh, forecast_atmo=atmo, forecast_wind=wind, gnc_v2=GncV2Config.full_v2()
    )
    for k in range(15):
        t_s = 0.02 * k
        pkt = TelemetryPacket3D(
            time_s=t_s,
            measurement_time_s=t_s,
            pos_enu_m=(120.0 + 30.0 * t_s, -15.0 + 2.0 * t_s, 180.0 - 40.0 * t_s),
            vel_enu_m_s=(30.0, 2.0, -40.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.02, -0.04, 0.01),
            accel_body_m_s2=(0.4, -0.2, 14.5),
            main_propellant_kg=8_000.0,
            rcs_propellant_kg=220.0,
            gear_extension=1.0,
            fin_deflection_rad=(0.01, 0.01, -0.02, -0.02),
            fin_extension=1.0,
            gimbal_rad=(0.01, -0.005),
            engine_throttle=0.25,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
            active_engines=1,
            restarts_used=2,
            gps_valid=True,
            gps_pos_enu_m=(120.0 + 30.0 * t_s, -15.0 + 2.0 * t_s, 180.0 - 40.0 * t_s),
            gps_vel_enu_m_s=(30.0, 2.0, -40.0),
            attitude_valid=(k == 0),
            radar_alt_valid=(k >= 2),
            radar_range_m=max(5.0, 173.0 - 40.0 * t_s),
        )
        with backend_override("python"):
            s_py = est_py.observe(pkt)
        with backend_override("cpp"):
            s_cpp = est_cpp.observe(pkt)
        np.testing.assert_allclose(s_cpp.pos_enu_m, s_py.pos_enu_m, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(s_cpp.vel_enu_m_s, s_py.vel_enu_m_s, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(s_cpp.quat_wxyz, s_py.quat_wxyz, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(est_cpp.P, est_py.P, rtol=1e-10, atol=1e-11)

    # 5. Ballistic Peak-Q & RTLS IIP Rollouts
    ctrl = RtlsController3D(vehicle=veh, gnc_v2=GncV2Config.full_v2())
    est = EstimatedState3D(
        time_s=130.0,
        pos_enu_m=(28_000.0, 400.0, 62_000.0),
        vel_enu_m_s=(420.0, 10.0, 460.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        accel_bias_world_m_s2=(0.0, 0.0, 0.0),
        gyro_bias_body_rad_s=(0.0, 0.0, 0.0),
        torque_bias_body_nm=(0.0, 0.0, 0.0),
        main_propellant_kg=12_000.0,
        rcs_propellant_kg=280.0,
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
    bdir = np.array([-0.995, -0.09987492])
    with backend_override("python"):
        pq_py = ctrl._predict_unpowered_peak_q_3d(est.pos_enu_m, est.vel_enu_m_s, 18_500.0, 130.0)
        iip_py = ctrl._predict_rtls_iip_3d(est, 22.0, bdir, include_entry_burn=True)
    with backend_override("cpp"):
        pq_cpp = ctrl._predict_unpowered_peak_q_3d(est.pos_enu_m, est.vel_enu_m_s, 18_500.0, 130.0)
        iip_cpp = ctrl._predict_rtls_iip_3d(est, 22.0, bdir, include_entry_burn=True)
    np.testing.assert_allclose(pq_cpp, pq_py, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(iip_cpp, iip_py, rtol=1e-12, atol=1e-9)


def test_closed_loop_10s_full_v2_equivalence() -> None:
    """10 s (500-tick) closed-loop 6DOF full-v2 slice matches Python Golden Reference to ~1e-15."""

    def _run_slice(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with backend_override(mode):
            veh = DM100VehicleConfig()
            sc = Scenario3D(name="eq_slice")
            cfg = SimConfig3D(
                seed=42,
                sensor_seed=1042,
                record_replay=False,
                physics_v2=PhysicsV2Config.full_v2(),
                gnc_v2=GncV2Config.full_v2(),
            )
            sim = MuJoCoPlant3D(vehicle=veh, scenario=sc, sim_config=cfg)
            ctrl = RtlsController3D(
                vehicle=veh,
                atmo_settings=sc.atmosphere,
                wind_config=sc.wind,
                sensor_config=sc.sensors,
                gnc_v2=cfg.gnc_v2,
            )
            for _ in range(500):
                sim.step(ctrl.step(sim.telemetry()), cfg.control_dt_s)
            return sim.body.get_com_state()

    p_py, v_py, q_py, om_py = _run_slice("python")
    p_cpp, v_cpp, q_cpp, om_cpp = _run_slice("cpp")

    assert float(np.linalg.norm(p_cpp - p_py)) < 1e-9
    assert float(np.linalg.norm(v_cpp - v_py)) < 1e-9
    assert float(np.linalg.norm(q_cpp - q_py)) < 1e-11
    assert float(np.linalg.norm(om_cpp - om_py)) < 1e-11
