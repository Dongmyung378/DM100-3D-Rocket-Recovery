"""Pure 3D external aerodynamics, 4-fin, 7-engine TVC, 3-axis RCS, and Coriolis forces.

Exact 2D Plane Equivalence guarantee:
  When `crosswind_y == 0`, `roll == 0`, `yaw == 0`, `gimbal_rad = (gamma_y, 0.0)`,
  `rcs_torque_nm = (0.0, tau_y, 0.0)`, and symmetric planar fin commands
  `fin_deflection_rad = (0.0, 0.0, delta_pitch, delta_pitch)`:
    - Body aero (Fx, Fz, Tau_y, q, mach, alpha_deg) matches DM100 2D `forces.py` identically.
    - 4-fin aero summed matches DM100 2D `compute_fin_aero` (Fx, Fz, Tau_y, hinge) identically.
    - Thrust, 2-axis TVC, and RCS match DM100 2D `compute_forces_and_torques` identically.
    - All out-of-plane components (Fy, Tau_x, Tau_z) are identically zero.
"""

from __future__ import annotations

from math import atan2, cos, degrees, exp, hypot, pi, radians, sin, sqrt, tanh
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dm100_3d._backend import _CPP_MOD, get_cpp_backend
from dm100_3d.config import (
    EARTH_RADIUS_M,
    G0,
    OMEGA_EARTH,
    R_AIR,
    SUTTON_GRAVES_EARTH_K,
    DM100VehicleConfig,
)
from dm100_3d.coords import quat_to_rotmat
from dm100_3d.interfaces import ForceTorqueSample3D
from dm100_3d.physics.atmosphere_3d import AtmosphereLUT, Wind3DLUT

_VEHICLE_FORCE_CACHE: dict[int, tuple[DM100VehicleConfig, Any]] = {}


def _vehicle_force_params_cpp(vehicle: DM100VehicleConfig) -> Any:
    key = id(vehicle)
    cached = _VEHICLE_FORCE_CACHE.get(key)
    if cached is not None and cached[0] is vehicle:
        return cached[1]
    assert _CPP_MOD is not None
    p = _CPP_MOD.VehicleForceParams()
    g = vehicle.geometry
    a = vehicle.aerodynamics
    pr = vehicle.propulsion
    f = vehicle.fins
    p.body_radius_m = float(g.body_radius_m)
    p.body_length_m = float(g.body_length_m)
    p.nozzle_station_m = float(g.nozzle_station_m)
    p.rcs_arm_m = float(g.rcs_arm_m)
    p.axial_cd_ascent = float(a.axial_cd_ascent)
    p.axial_cd_descent = float(a.axial_cd_descent)
    p.normal_cd = float(a.normal_cd)
    p.transonic_drag_rise = float(a.transonic_drag_rise)
    p.pressure_center_ascent_m = float(a.pressure_center_ascent_m)
    p.pressure_center_descent_m = float(a.pressure_center_descent_m)
    p.slender_lift_slope = float(a.slender_lift_slope)
    if hasattr(p, "ascent_slender_lift_slope"):
        p.ascent_slender_lift_slope = float(a.ascent_slender_lift_slope)
    p.rotation_damping = float(a.rotation_damping)
    p.roll_damping = float(a.roll_damping)
    p.sea_level_thrust_n = float(pr.sea_level_thrust_n)
    p.nozzle_exit_area_m2 = float(pr.nozzle_exit_area_m2)
    p.sea_level_isp_s = float(pr.sea_level_isp_s)
    p.rcs_isp_s = float(pr.rcs_isp_s)
    p.gimbal_limit_deg = float(pr.gimbal_limit_deg)
    p.fin_station_m = float(f.station_m)
    p.fin_radial_center_m = float(f.radial_center_m)
    p.fin_per_area_m2 = float(f.per_fin_area_m2)
    p.fin_control_max_alpha_deg = float(f.control_max_alpha_deg)
    p.fin_base_drag_coeff = float(f.base_drag_coefficient)
    p.fin_lift_slope_rad_inv = float(f.lift_slope_rad_inv)
    p.fin_max_lift_coeff = float(f.max_lift_coefficient)
    p.fin_induced_drag_factor = float(f.induced_drag_factor)
    p.fin_hinge_arm_m = float(f.hinge_arm_m)
    p.fin_hinge_limit_nm = float(f.per_fin_hinge_limit_nm)
    p.use_v60_core_physics = bool(vehicle.use_v60_core_physics)
    if len(_VEHICLE_FORCE_CACHE) > 64:
        _VEHICLE_FORCE_CACHE.clear()
    _VEHICLE_FORCE_CACHE[key] = (vehicle, p)
    return p


def compute_stagnation_heat_flux_w_m2(
    rho_kg_m3: float,
    speed_m_s: float,
    nose_radius_m: float = 1.55,
) -> float:
    """Sutton-Graves convective stagnation heat flux [W/m^2] for Earth entry."""
    if rho_kg_m3 <= 0.0 or speed_m_s <= 0.0:
        return 0.0
    return SUTTON_GRAVES_EARTH_K * sqrt(rho_kg_m3 / max(nose_radius_m, 0.1)) * (speed_m_s**3)


def _sstep(x: float) -> float:
    u = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
    return u * u * (3.0 - 2.0 * u)


def compute_single_engine_thrust_v60(
    per_eng_throttle: float,
    ambient_pressure_pa: float,
    sea_level_thrust_7_n: float,
    nozzle_exit_area_7_m2: float,
    sea_level_isp_s: float,
    thrust_scale: float = 1.0,
    delivered_ratio: float = 1.0,
) -> tuple[float, float]:
    """L1.1 Active-nozzle back-pressure & Summerfield separation-coupled single-engine thrust."""
    if per_eng_throttle <= 0.0 or delivered_ratio <= 0.0:
        return 0.0, 0.0
    th = max(0.0, min(1.2, float(per_eng_throttle)))
    f_sl_1 = sea_level_thrust_7_n / 7.0
    a_e_1 = nozzle_exit_area_7_m2 / 7.0
    f_vac_1 = (f_sl_1 + 101_325.0 * a_e_1) * thrust_scale
    dth = 1.0 - min(th, 1.0)
    eta_cstar = 1.0 - 0.015 * dth * dth
    p_e = 72_000.0 * th
    r_sep = p_e / max(ambient_pressure_pa, 100.0)
    s_sep = max(0.0, min(1.0, r_sep / 0.38))
    f_sep = s_sep * (0.55 + 0.45 * sqrt(s_sep))
    thrust_1 = max(
        0.0, (eta_cstar * th * f_vac_1 - ambient_pressure_pa * a_e_1 * f_sep) * delivered_ratio
    )
    flow_1 = th * (f_sl_1 * thrust_scale / (sea_level_isp_s * G0)) * delivered_ratio
    return thrust_1, flow_1


def compute_engine_thrust_3d(
    throttle_total: float,
    pressure_pa: float,
    vehicle: DM100VehicleConfig,
    *,
    thrust_scale: float = 1.0,
    active_engines: int = 7,
) -> tuple[float, float]:
    """Compute scalar (thrust_n, demanded_main_flow_kg_s) matching DM100 2D identically."""
    if throttle_total <= 0.0:
        return 0.0, 0.0
    p = vehicle.propulsion
    if vehicle.use_v60_core_physics:
        n_act = max(1, min(7, int(active_engines) if active_engines > 0 else 7))
        th_per = max(0.0, min(1.2, float(throttle_total) * (7.0 / float(n_act))))
        t1, fl1 = compute_single_engine_thrust_v60(
            th_per,
            pressure_pa,
            p.sea_level_thrust_n,
            p.nozzle_exit_area_m2,
            p.sea_level_isp_s,
            thrust_scale,
            1.0,
        )
        return float(n_act) * t1, float(n_act) * fl1
    thrust = (
        throttle_total
        * (p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101_325.0 - pressure_pa))
        * thrust_scale
    )
    flow = throttle_total * p.sea_level_thrust_n * thrust_scale / (p.sea_level_isp_s * G0)
    return thrust, flow


def compute_body_aero_3d(
    *,
    altitude_m: float,
    vel_enu_m_s: ArrayLike,
    rot_wb: NDArray[np.float64],
    omega_body_rad_s: ArrayLike,
    cg_station_m: float,
    atmo_lut: AtmosphereLUT,
    wind_lut: Wind3DLUT,
    time_s: float,
    vehicle: DM100VehicleConfig,
    drag_scale: float = 1.0,
    upper_attached: bool = False,
    body_offset_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axial_drag_multiplier: float = 1.0,
    cp_shift_m: float = 0.0,
    extra_wind_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
    throttle_for_base_drag: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, float, float, float]:
    """Compute 3D body aero (f_world_n, tau_body_nm, q_pa, heat_w_m2, mach, alpha_deg, phi_deg)."""
    cpp = get_cpp_backend()
    if cpp is not None and atmo_lut._cpp_lut is not None and wind_lut._cpp_lut is not None:
        return cpp.compute_body_aero_3d(
            float(altitude_m),
            vel_enu_m_s,
            rot_wb,
            omega_body_rad_s,
            float(cg_station_m),
            atmo_lut._cpp_lut,
            wind_lut._cpp_lut,
            float(time_s),
            _vehicle_force_params_cpp(vehicle),
            float(drag_scale),
            bool(upper_attached),
            body_offset_body_m,
            float(axial_drag_multiplier),
            float(cp_shift_m),
            extra_wind_enu_m_s,
            float(throttle_for_base_drag),
        )
    t_k, _, rho = atmo_lut.at(altitude_m)
    wx, wy, wz = wind_lut.at(altitude_m, time_s)
    if extra_wind_enu_m_s != (0.0, 0.0, 0.0):
        wx += float(extra_wind_enu_m_s[0])
        wy += float(extra_wind_enu_m_s[1])
        wz += float(extra_wind_enu_m_s[2])
    v_enu = np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3)
    v_rel_w = np.array([v_enu[0] - wx, v_enu[1] - wy, v_enu[2] - wz], dtype=np.float64)
    speed = float(np.linalg.norm(v_rel_w))
    q = 0.5 * rho * speed * speed
    heat_flux = compute_stagnation_heat_flux_w_m2(rho, speed, vehicle.geometry.body_radius_m)
    gamma_air = 1.4
    if vehicle.use_v60_core_physics and speed > 1e-9:
        m0 = speed / sqrt(1.4 * R_AIR * t_k)
        t0 = max(160.0, min(6_000.0, t_k * (1.0 + 0.2 * m0 * m0)))
        gamma_air = 1.40 - 0.14 * _sstep((t0 - 600.0) / 2_400.0)
    mach = speed / sqrt(gamma_air * R_AIR * t_k) if speed > 1e-9 else 0.0
    if speed <= 1e-9:
        z3 = np.zeros(3, dtype=np.float64)
        return z3, z3, 0.0, 0.0, 0.0, 0.0, 0.0

    v_rel_b = rot_wb.T @ v_rel_w
    vx_b, vy_b, vz_b = float(v_rel_b[0]), float(v_rel_b[1]), float(v_rel_b[2])
    v_perp = hypot(vx_b, vy_b)

    aero = vehicle.aerodynamics
    g = vehicle.geometry
    r = g.body_radius_m
    length = g.body_length_m
    axial_area = pi * r * r
    normal_area = 2.0 * r * length

    ascending_flow = vz_b >= 0.0 or upper_attached
    ox, oy, oz = body_offset_body_m
    rx, ry = ox, oy
    fx_b = 0.0
    fy_b = 0.0
    if vehicle.use_v60_core_physics:
        w_asc = 1.0 if upper_attached else (0.5 * (1.0 + tanh(vz_b / 12.0)))
        dm1 = (mach - 1.05) / 0.22
        dm_s = max(0.0, mach - 1.15)
        corr_asc = (
            1.0
            + 0.35 * exp(-(dm1 * dm1))
            + (0.12 + 0.14 / sqrt(1.0 + dm_s * dm_s)) * _sstep((mach - 0.95) / 0.45)
        )
        base_red = 1.0 - 0.38 * _sstep(throttle_for_base_drag / 0.30) * (
            1.0 - 0.50 * _sstep((mach - 2.0) / 2.5)
        )
        dm2 = (mach - 1.02) / 0.22
        corr_desc = 1.0 + 0.22 * exp(-(dm2 * dm2)) + 0.16 * _sstep((mach - 1.05) / 1.10)
        axial_cd_eff = (
            w_asc * (aero.axial_cd_ascent * corr_asc * base_red)
            + (1.0 - w_asc) * (aero.axial_cd_descent * corr_desc)
        ) * axial_drag_multiplier
        corr_norm = w_asc * corr_asc + (1.0 - w_asc) * corr_desc
        q_fac = -0.5 * rho * drag_scale
        fz_b = q_fac * axial_cd_eff * axial_area * abs(vz_b) * vz_b

        w_sup = _sstep((mach - 1.15) / 0.85)
        cp_sup_perm = w_asc * (-0.65 * w_sup) + (1.0 - w_asc) * (0.45 * w_sup)
        cp_fwd = (
            aero.pressure_center_ascent_m
            if upper_attached
            else min(aero.pressure_center_ascent_m, 0.5 * length)
        )
        cp_pot = (
            w_asc * cp_fwd
            + (1.0 - w_asc) * aero.pressure_center_descent_m
            + cp_shift_m
            + cp_sup_perm
        )
        cp_cross = 0.5 * length
        fx_cross = fy_cross = fx_pot = fy_pot = 0.0
        if v_perp > 1e-12:
            ux = vx_b / v_perp
            uy = vy_b / v_perp
            f_cross = q_fac * corr_norm * aero.normal_cd * normal_area * v_perp * v_perp
            fx_cross = f_cross * ux
            fy_cross = f_cross * uy
            c_n_slope = aero.ascent_slender_lift_slope if upper_attached else aero.slender_lift_slope
            if c_n_slope > 0.0:
                sin_a = v_perp / speed
                cos_a = abs(vz_b) / speed
                f_pot = (
                    q_fac
                    * corr_norm
                    * c_n_slope
                    * axial_area
                    * speed
                    * speed
                    * sin_a
                    * cos_a
                )
                fx_pot = f_pot * ux
                fy_pot = f_pot * uy
            fx_b = fx_cross + fx_pot
            fy_b = fy_cross + fy_pot
        rz_pot = (cp_pot - cg_station_m) + oz
        rz_cross = (cp_cross - cg_station_m) + oz
        tau_cp = np.array(
            [
                ry * fz_b - rz_pot * fy_pot - rz_cross * fy_cross,
                rz_pot * fx_pot + rz_cross * fx_cross - rx * fz_b,
                rx * fy_b - ry * fx_b,
            ],
            dtype=np.float64,
        )
    else:
        corr = 1.0 + aero.transonic_drag_rise * exp(-(((mach - 1.0) / 0.2) ** 2))
        axial_cd = aero.axial_cd_ascent if ascending_flow else aero.axial_cd_descent
        cp_fwd = (
            aero.pressure_center_ascent_m
            if upper_attached
            else min(aero.pressure_center_ascent_m, 0.5 * length)
        )
        cp_m = cp_fwd if ascending_flow else aero.pressure_center_descent_m
        if axial_drag_multiplier != 1.0:
            axial_cd *= axial_drag_multiplier
        if cp_shift_m != 0.0:
            cp_m += cp_shift_m

        scale = -0.5 * rho * corr * drag_scale
        fz_b = scale * axial_cd * axial_area * abs(vz_b) * vz_b

        if v_perp > 1e-12:
            f_perp = scale * aero.normal_cd * normal_area * v_perp * v_perp
            c_n_slope = aero.ascent_slender_lift_slope if upper_attached else aero.slender_lift_slope
            if c_n_slope > 0.0:
                sin_a = v_perp / speed
                cos_a = abs(vz_b) / speed
                f_perp += (
                    scale * c_n_slope * axial_area * speed * speed * sin_a * cos_a
                )
            ux = vx_b / v_perp
            uy = vy_b / v_perp
            fx_b = f_perp * ux
            fy_b = f_perp * uy
        rz = (cp_m - cg_station_m) + oz
        tau_cp = np.array(
            [
                ry * fz_b - rz * fy_b,
                rz * fx_b - rx * fz_b,
                rx * fy_b - ry * fx_b,
            ],
            dtype=np.float64,
        )

    f_body = np.array([fx_b, fy_b, fz_b], dtype=np.float64)
    f_world = rot_wb @ f_body

    # 3-axis aerodynamic rotational damping
    om = np.asarray(omega_body_rad_s, dtype=np.float64).reshape(3)
    damp_coeff = 0.5 * rho * drag_scale * normal_area * length * length * aero.rotation_damping
    roll_coeff = 0.5 * rho * drag_scale * (2.0 * pi * r * length) * r * r * aero.roll_damping
    tau_damp = np.array(
        [
            -damp_coeff * (speed + length * abs(float(om[0]))) * float(om[0]),
            -damp_coeff * (speed + length * abs(float(om[1]))) * float(om[1]),
            -roll_coeff * (speed + r * abs(float(om[2]))) * float(om[2]),
        ],
        dtype=np.float64,
    )
    tau_body = tau_cp + tau_damp

    # Signed alpha matches 2D sign in XZ plane when vy_b == 0; total_alpha >= 0 in 3D
    v_ax_ref = max(vz_b, 1e-9) if ascending_flow else max(-vz_b, 1e-9)
    alpha_tot_deg = degrees(atan2(v_perp, v_ax_ref))
    if abs(vy_b) < 1e-12 and vx_b < 0.0:
        alpha_tot_deg = -alpha_tot_deg
    aero_roll_deg = degrees(atan2(vy_b, vx_b)) if v_perp > 1e-9 else 0.0

    return f_world, tau_body, q, heat_flux, mach, alpha_tot_deg, aero_roll_deg


def compute_fins_aero_3d(
    *,
    altitude_m: float,
    vel_enu_m_s: ArrayLike,
    rot_wb: NDArray[np.float64],
    omega_body_rad_s: ArrayLike,
    cg_station_m: float,
    fin_deflection_rad: tuple[float, float, float, float],
    fin_extension: float,
    atmo_lut: AtmosphereLUT,
    wind_lut: Wind3DLUT,
    time_s: float,
    vehicle: DM100VehicleConfig,
    upper_attached: bool = False,
    drag_scale: float = 1.0,
    body_offset_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extra_wind_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[float, float, float, float]]:
    """Compute independent 4-grid-fin forces, body torques, and per-fin hinge moments.

    Fin indexing:
      0: +X fin (hinge +X) -> lift along +/-Y_b -> produces tau_x and +roll (tau_z)
      1: -X fin (hinge -X) -> lift along +/-Y_b -> produces tau_x and -roll (tau_z)
      2: +Y fin (hinge +Y) -> lift along +/-X_b -> produces tau_y (pitch) and -roll (tau_z)
      3: -Y fin (hinge -Y) -> lift along +/-X_b -> produces tau_y (pitch) and +roll (tau_z)

    Collective deflection (0, 0, delta, delta) in XZ plane matches 2D `compute_fin_aero` exactly.
    Differential deflection (+d_r, -d_r, -d_r, +d_r) yields pure roll torque about +z_b.
    """
    cpp = get_cpp_backend()
    if cpp is not None and atmo_lut._cpp_lut is not None and wind_lut._cpp_lut is not None:
        return cpp.compute_fins_aero_3d(
            float(altitude_m),
            vel_enu_m_s,
            rot_wb,
            omega_body_rad_s,
            float(cg_station_m),
            fin_deflection_rad,
            float(fin_extension),
            atmo_lut._cpp_lut,
            wind_lut._cpp_lut,
            float(time_s),
            _vehicle_force_params_cpp(vehicle),
            float(drag_scale),
            bool(upper_attached),
            body_offset_body_m,
            extra_wind_enu_m_s,
        )
    z3 = np.zeros(3, dtype=np.float64)
    if upper_attached or fin_extension <= 1e-9:
        return z3, z3, (0.0, 0.0, 0.0, 0.0)

    t_k, _, rho = atmo_lut.at(altitude_m)
    wx, wy, wz = wind_lut.at(altitude_m, time_s)
    if extra_wind_enu_m_s != (0.0, 0.0, 0.0):
        wx += float(extra_wind_enu_m_s[0])
        wy += float(extra_wind_enu_m_s[1])
        wz += float(extra_wind_enu_m_s[2])
    v_enu = np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3)
    v_rel_w = np.array([v_enu[0] - wx, v_enu[1] - wy, v_enu[2] - wz], dtype=np.float64)
    speed_cg = float(np.linalg.norm(v_rel_w))
    if speed_cg < 1e-6:
        return z3, z3, (0.0, 0.0, 0.0, 0.0)

    v_rel_b_cg = rot_wb.T @ v_rel_w
    om = np.asarray(omega_body_rad_s, dtype=np.float64).reshape(3)
    om_x, om_y, om_z = float(om[0]), float(om[1]), float(om[2])

    fins = vehicle.fins
    ox, oy, oz = body_offset_body_m
    arm_z = fins.station_m - cg_station_m + oz
    r_c = fins.radial_center_m
    area_fin = fins.per_fin_area_m2 * fin_extension
    max_a = radians(fins.control_max_alpha_deg)
    per_fin_cd0 = 0.5 * fins.base_drag_coefficient

    use_v60 = vehicle.use_v60_core_physics
    k_cn = 1.0
    k_cd0 = 1.0
    hinge_arm_eff = fins.hinge_arm_m
    hinge_lim_nm = float(fins.per_fin_hinge_limit_nm)
    v_perp_cg = hypot(float(v_rel_b_cg[0]), float(v_rel_b_cg[1]))
    alpha_body_deg = 0.0
    if use_v60:
        mach = speed_cg / sqrt(1.4 * R_AIR * t_k)
        dmc = (mach - 1.05) / 0.22
        k_choke = 1.0 - 0.48 * exp(-(dmc * dmc))
        dm_sup = max(0.0, mach - 1.35)
        k_sup = 1.0 / sqrt(1.0 + 0.42 * dm_sup * dm_sup)
        k_cn = max(0.28, min(1.05, k_choke * k_sup))
        dmd = (mach - 1.05) / 0.24
        k_cd0 = 1.0 + 1.60 * exp(-(dmd * dmd)) + 0.55 * _sstep((mach - 0.90) / 0.60)
        dmh = (mach - 1.02) / 0.20
        hinge_arm_eff = fins.hinge_arm_m * (
            1.0 - 0.55 * exp(-(dmh * dmh)) + 0.15 * _sstep((mach - 1.35) / 0.60)
        )
        alpha_body_deg = degrees(atan2(v_perp_cg, max(-float(v_rel_b_cg[2]), 1e-3)))

    fin_specs = (
        (np.array([r_c + ox, oy, arm_z]), np.array([0.0, 1.0, 0.0]), (1.0, 0.0)),
        (np.array([-r_c + ox, oy, arm_z]), np.array([0.0, 1.0, 0.0]), (-1.0, 0.0)),
        (np.array([ox, r_c + oy, arm_z]), np.array([1.0, 0.0, 0.0]), (0.0, 1.0)),
        (np.array([ox, -r_c + oy, arm_z]), np.array([1.0, 0.0, 0.0]), (0.0, -1.0)),
    )

    total_f_b = np.zeros(3, dtype=np.float64)
    total_tau_b = np.zeros(3, dtype=np.float64)
    hinges = [0.0, 0.0, 0.0, 0.0]

    for idx, (r_fin, lift_axis, rad_u) in enumerate(fin_specs):
        if use_v60:
            v_local_b = v_rel_b_cg + np.array(
                [
                    om_y * float(r_fin[2]) - om_z * float(r_fin[1]),
                    om_z * float(r_fin[0]) - om_x * float(r_fin[2]),
                    om_x * float(r_fin[1]) - om_y * float(r_fin[0]),
                ],
                dtype=np.float64,
            )
        else:
            v_local_b = v_rel_b_cg + np.array(
                [-om_z * float(r_fin[1]), om_z * float(r_fin[0]), 0.0],
                dtype=np.float64,
            )
        spd = float(np.linalg.norm(v_local_b))
        if spd < 1e-6:
            continue
        q_loc = 0.5 * rho * spd * spd
        q_shadow = 1.0
        ae_fac = 1.0
        if use_v60:
            if v_perp_cg > 1e-6:
                lee_proj = max(
                    0.0,
                    -(rad_u[0] * float(v_rel_b_cg[0]) + rad_u[1] * float(v_rel_b_cg[1]))
                    / v_perp_cg,
                )
                q_shadow = 1.0 - 0.35 * lee_proj * _sstep((alpha_body_deg - 4.0) / 14.0)
            ae_fac = max(0.68, min(1.0, 1.0 - 0.32 * (q_loc / 145_000.0)))
        v_lat = float(v_local_b @ lift_axis)
        v_ax = float(v_local_b[2])

        alpha_retro = atan2(v_lat, max(-v_ax, 1e-3)) if v_ax < 0.0 else 0.0
        alpha_eff = float(fin_deflection_rad[idx]) - alpha_retro
        if alpha_eff > max_a:
            alpha_eff = max_a
        elif alpha_eff < -max_a:
            alpha_eff = -max_a

        cl_cap = fins.max_lift_coefficient * k_cn
        cl = fins.lift_slope_rad_inv * k_cn * ae_fac * alpha_eff
        if cl > cl_cap:
            cl = cl_cap
        elif cl < -cl_cap:
            cl = -cl_cap

        lift = q_loc * q_shadow * area_fin * cl * drag_scale
        hinge_nm = abs(lift) * hinge_arm_eff
        if use_v60 and hinge_lim_nm > 1.0 and hinge_nm > hinge_lim_nm:
            bb = hinge_lim_nm / hinge_nm
            lift *= bb
            cl *= bb
            hinge_nm = hinge_lim_nm
        drag = (
            q_loc
            * q_shadow
            * area_fin
            * (per_fin_cd0 * k_cd0 + fins.induced_drag_factor * cl * cl)
            * drag_scale
        )

        in_plane_spd = hypot(v_lat, v_ax)
        if in_plane_spd > 1e-9:
            n_lat = -v_ax / in_plane_spd
            n_ax = v_lat / in_plane_spd
        else:
            n_lat, n_ax = 1.0, 0.0

        f_fin_b = lift * (n_lat * lift_axis + np.array([0.0, 0.0, n_ax])) - drag * (v_local_b / spd)
        total_f_b += f_fin_b
        total_tau_b += np.cross(r_fin, f_fin_b)
        hinges[idx] = hinge_nm

    total_f_world = rot_wb @ total_f_b
    return total_f_world, total_tau_b, (hinges[0], hinges[1], hinges[2], hinges[3])


def compute_coriolis_and_centrifugal_3d(
    *,
    altitude_m: float,
    vel_enu_m_s: ArrayLike,
    latitude_deg: float,
    coriolis_enabled: bool = True,
    planar_coriolis_only: bool = False,
) -> NDArray[np.float64]:
    """Return inertial correction acceleration [m/s^2] in ENU (Coriolis + spherical centrifugal)."""
    cpp = get_cpp_backend()
    if cpp is not None:
        return cpp.compute_coriolis_and_centrifugal_3d(
            float(altitude_m),
            vel_enu_m_s,
            float(latitude_deg),
            bool(coriolis_enabled),
            bool(planar_coriolis_only),
        )
    v = np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3)
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    r_orb = EARTH_RADIUS_M + max(float(altitude_m), 0.0)
    ax = 0.0
    ay = 0.0
    az = (vx * vx + vy * vy) / r_orb

    if coriolis_enabled:
        lat = radians(latitude_deg)
        om_y = OMEGA_EARTH * cos(lat)
        om_z = 0.0 if planar_coriolis_only else OMEGA_EARTH * sin(lat)
        # -2 * [0, om_y, om_z] x [vx, vy, vz]
        ax += -2.0 * (om_y * vz - om_z * vy)
        ay += -2.0 * (om_z * vx)
        az += 2.0 * (om_y * vx)

    return np.array([ax, ay, az], dtype=np.float64)


def compute_forces_and_torques_3d(
    *,
    altitude_m: float,
    vel_enu_m_s: ArrayLike,
    quat_wxyz: ArrayLike,
    omega_body_rad_s: ArrayLike,
    cg_station_m: float,
    throttle_actual: float,
    gimbal_rad: tuple[float, float],
    rcs_torque_body_nm: tuple[float, float, float],
    fin_deflection_rad: tuple[float, float, float, float],
    fin_extension: float,
    atmo_lut: AtmosphereLUT,
    wind_lut: Wind3DLUT,
    time_s: float,
    vehicle: DM100VehicleConfig,
    upper_attached: bool = False,
    thrust_scale: float = 1.0,
    drag_scale: float = 1.0,
    delivered_ratio: float = 1.0,
    body_offset_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axial_drag_multiplier: float = 1.0,
    cp_shift_m: float = 0.0,
    extra_wind_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
    active_engines: int = 7,
) -> ForceTorqueSample3D:
    """Evaluate all pure 3D external forces [N] (ENU world) and torques [N*m] (body frame)."""
    cpp = get_cpp_backend()
    if cpp is not None and atmo_lut._cpp_lut is not None and wind_lut._cpp_lut is not None:
        res = cpp.compute_forces_and_torques_3d(
            float(altitude_m),
            vel_enu_m_s,
            quat_wxyz,
            omega_body_rad_s,
            float(cg_station_m),
            float(throttle_actual),
            gimbal_rad,
            rcs_torque_body_nm,
            fin_deflection_rad,
            float(fin_extension),
            atmo_lut._cpp_lut,
            wind_lut._cpp_lut,
            float(time_s),
            _vehicle_force_params_cpp(vehicle),
            bool(upper_attached),
            float(thrust_scale),
            float(drag_scale),
            float(delivered_ratio),
            body_offset_body_m,
            float(axial_drag_multiplier),
            float(cp_shift_m),
            extra_wind_enu_m_s,
            int(active_engines),
        )
        return ForceTorqueSample3D(
            force_world_n=res[0],
            torque_body_nm=res[1],
            aero_force_world_n=res[2],
            aero_torque_body_nm=res[3],
            fin_force_world_n=res[4],
            fin_torque_body_nm=res[5],
            fin_hinge_nm=res[6],
            thrust_n=float(res[7]),
            main_flow_kg_s=float(res[8]),
            rcs_flow_kg_s=float(res[9]),
            dynamic_pressure_pa=float(res[10]),
            heat_flux_w_m2=float(res[11]),
            mach=float(res[12]),
            total_alpha_deg=float(res[13]),
            aero_roll_deg=float(res[14]),
        )
    rot_wb = quat_to_rotmat(quat_wxyz)
    _, pressure_pa, _ = atmo_lut.at(altitude_m)
    thrust, main_flow = compute_engine_thrust_3d(
        throttle_actual,
        pressure_pa,
        vehicle,
        thrust_scale=thrust_scale,
        active_engines=active_engines,
    )
    thrust *= delivered_ratio
    main_flow *= delivered_ratio

    # 3-axis RCS propellant flow (L1 torque demand divided by thruster arm * Isp * g0)
    rcs_vec = np.asarray(rcs_torque_body_nm, dtype=np.float64).reshape(3)
    rcs_arm_xy = vehicle.geometry.rcs_arm_m
    rcs_arm_roll = vehicle.geometry.body_radius_m
    rcs_flow = (
        (abs(float(rcs_vec[0])) + abs(float(rcs_vec[1]))) / rcs_arm_xy
        + abs(float(rcs_vec[2])) / rcs_arm_roll
    ) / (vehicle.propulsion.rcs_isp_s * G0)

    bf_w, btau_b, q_pa, heat_w_m2, mach, alpha_deg, aero_roll_deg = compute_body_aero_3d(
        altitude_m=altitude_m,
        vel_enu_m_s=vel_enu_m_s,
        rot_wb=rot_wb,
        omega_body_rad_s=omega_body_rad_s,
        cg_station_m=cg_station_m,
        atmo_lut=atmo_lut,
        wind_lut=wind_lut,
        time_s=time_s,
        vehicle=vehicle,
        drag_scale=drag_scale,
        upper_attached=upper_attached,
        body_offset_body_m=body_offset_body_m,
        axial_drag_multiplier=axial_drag_multiplier,
        cp_shift_m=cp_shift_m,
        extra_wind_enu_m_s=extra_wind_enu_m_s,
        throttle_for_base_drag=throttle_actual,
    )
    ff_w, ftau_b, hinges = compute_fins_aero_3d(
        altitude_m=altitude_m,
        vel_enu_m_s=vel_enu_m_s,
        rot_wb=rot_wb,
        omega_body_rad_s=omega_body_rad_s,
        cg_station_m=cg_station_m,
        fin_deflection_rad=fin_deflection_rad,
        fin_extension=fin_extension,
        atmo_lut=atmo_lut,
        wind_lut=wind_lut,
        time_s=time_s,
        vehicle=vehicle,
        upper_attached=upper_attached,
        drag_scale=drag_scale,
        body_offset_body_m=body_offset_body_m,
        extra_wind_enu_m_s=extra_wind_enu_m_s,
    )

    # 2-axis conical TVC: gimbal_rad = (gamma_pitch_y, gamma_yaw_x)
    g_lim = radians(vehicle.propulsion.gimbal_limit_deg)
    gy, gx = float(gimbal_rad[0]), float(gimbal_rad[1])
    g_mag = hypot(gy, gx)
    if g_mag > g_lim and g_mag > 1e-12:
        scale_g = g_lim / g_mag
        gy *= scale_g
        gx *= scale_g
        g_mag = g_lim

    if g_mag > 1e-12:
        s_g = sin(g_mag) / g_mag
        t_body = np.array([thrust * gy * s_g, thrust * gx * s_g, thrust * cos(g_mag)])
    else:
        t_body = np.array([0.0, 0.0, thrust], dtype=np.float64)

    t_world = rot_wb @ t_body
    ox, oy, oz = body_offset_body_m
    r_noz_b = np.array(
        [ox, oy, vehicle.geometry.nozzle_station_m - cg_station_m + oz], dtype=np.float64
    )
    tvc_tau_b = np.cross(r_noz_b, t_body)

    aero_f_w = bf_w + ff_w
    total_f_w = aero_f_w + t_world
    total_tau_b = tvc_tau_b + rcs_vec + btau_b + ftau_b

    return ForceTorqueSample3D(
        force_world_n=(float(total_f_w[0]), float(total_f_w[1]), float(total_f_w[2])),
        torque_body_nm=(float(total_tau_b[0]), float(total_tau_b[1]), float(total_tau_b[2])),
        aero_force_world_n=(float(aero_f_w[0]), float(aero_f_w[1]), float(aero_f_w[2])),
        aero_torque_body_nm=(float(btau_b[0]), float(btau_b[1]), float(btau_b[2])),
        fin_force_world_n=(float(ff_w[0]), float(ff_w[1]), float(ff_w[2])),
        fin_torque_body_nm=(float(ftau_b[0]), float(ftau_b[1]), float(ftau_b[2])),
        fin_hinge_nm=hinges,
        thrust_n=float(thrust),
        main_flow_kg_s=float(main_flow),
        rcs_flow_kg_s=float(rcs_flow),
        dynamic_pressure_pa=float(q_pa),
        heat_flux_w_m2=float(heat_w_m2),
        mach=float(mach),
        total_alpha_deg=float(alpha_deg),
        aero_roll_deg=float(aero_roll_deg),
    )
